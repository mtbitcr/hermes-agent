"""A dated report job reads only the Project saved with it.

Card "Bind a dated report to the Project saved with it": each test names the
point of the owner's facts file it holds (points 1 to 12) or the plan's named
test. Real registry, boards, scheduler ``run_job`` and the registered
``project_steward_snapshot`` tool; only the provider (a scripted agent), the
sender and the clock are faked. Expected data is read straight from the stores,
never through the code under test.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import contextvars
import gc
import inspect
import json
import logging
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
import weakref
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest

import cron.scheduler as cron_scheduler
import run_agent
import tools.owner_workspace_tools  # noqa: F401  registers project_steward_snapshot
from agent import turn_finalizer, turn_stop_gates
from agent.activity_tracking import ActivityTrackingMixin
from agent.kanban_stop import build_kanban_stop_nudge
from cron import jobs as cron_jobs
from cron import report_approval
from hermes_cli import kanban_db, owner_workspace as ow, projects_db, web_server
from hermes_cli.web_models import CronJobCreate
from tools import approval, kanban_tools
from tools.registry import registry
from tools.thread_context import propagate_context_to_thread

REPO = Path(__file__).resolve().parents[2]
SESSION = "run_dated_binding"
CTX = ow.OwnerContext(actor="default", profile="default", session=SESSION)
PLANNER = "raphael-planner"
REFUSAL = {"error": "project_steward_snapshot: the Project is unavailable", "code": "project_not_found"}
MISSING = object()
DENY_HINT = "The Project saved with this dated report is unavailable."
BOUND_HINT = "This dated report covers only the Project with project_id"
NAMED_TESTS = (
    "test_dated_binding_reads_only_selected_project",
    "test_missing_or_stale_dated_binding_reads_no_project",
    "test_dated_binding_refuses_other_valid_id_without_read",
    "test_dated_binding_revalidates_and_does_not_leak_between_runs",
    "test_dated_binding_preserves_schedule_recipient_and_tools",
)


# --------------------------------------------------------------------------
# Fixtures: a shared root with two receipt-backed live Projects, A and B.
# --------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _scheduler_registration(monkeypatch):
    class _Provider:
        def register_job(self, job):
            return None

    monkeypatch.setattr(
        "cron.scheduler_provider.resolve_cron_scheduler", lambda: _Provider()
    )


@pytest.fixture
def root(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    for name in (
        "HERMES_KANBAN_HOME", "HERMES_KANBAN_DB", "HERMES_KANBAN_BOARD",
        "HERMES_KANBAN_TASK", "HERMES_KANBAN_WORKSPACES_ROOT", "HERMES_PROFILE",
    ):
        monkeypatch.delenv(name, raising=False)
    return home


def _auto_approve(session_key: str, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with approval._lock:
            queue = approval._gateway_queues.get(session_key)
            aid = queue[0].approval_id if queue else None
        if aid:
            approval.resolve_gateway_approval(session_key, "once", approval_id=aid)
            return
        time.sleep(0.005)


def _bootstrap(name: str) -> dict:
    approval.register_gateway_notify(SESSION, lambda data: None)
    approver = threading.Thread(target=_auto_approve, args=(SESSION,))
    approver.start()
    try:
        result = ow.bootstrap(
            CTX, idempotency_key="dated-" + name.lower().replace(" ", "-"), name=name,
        )
    finally:
        approver.join()
        approval.unregister_gateway_notify(SESSION)
    assert result["ok"] is True
    return result


def _rows(path: Path, sql: str, params=()) -> list:
    conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        return conn.execute(sql, params).fetchall()
    finally:
        conn.close()


def _board_db(root: Path, board: str) -> Path:
    return root / "kanban" / "boards" / board / "kanban.db"


def _set_lifecycle(board: str, lifecycle: str) -> None:
    """Move a board's register entry, as a lifecycle transition commits it."""
    conn = sqlite3.connect(kanban_db.register_db_path())
    try:
        with conn:
            conn.execute(
                "UPDATE board_register SET lifecycle = ? WHERE board_name = ?", (lifecycle, board),
            )
    finally:
        conn.close()


def _fill(project: dict, prefix: str) -> None:
    now = int(time.time())
    cards = {
        f"{prefix} sentinel published": ("done", None, 60),
        f"{prefix} sentinel review": ("review", None, None),
        f"{prefix} sentinel triage": ("triage", None, None),
        f"{prefix} sentinel decision": ("blocked", "needs_input", None),
        f"{prefix} sentinel ready": ("ready", None, None),
    }
    with kanban_db.connect(board=project["board"]) as conn:
        for title, (status, block_kind, done_ago) in cards.items():
            task_id = kanban_db.create_task(
                conn, title=title, project_id=project["project_id"],
            )
            with kanban_db.write_txn(conn):
                conn.execute(
                    "UPDATE tasks SET status = ?, block_kind = ?, completed_at = ? "
                    "WHERE id = ?",
                    (status, block_kind,
                     None if done_ago is None else now - done_ago, task_id),
                )


@pytest.fixture
def world(root, monkeypatch):
    """Projects A and B, registered an hour before any job is saved."""
    backdated = int(time.time()) - 3600
    with monkeypatch.context() as clock:
        clock.setattr(projects_db, "_now", lambda: backdated)
        created = {"A": _bootstrap("Alpha Garden"), "B": _bootstrap("Bravo Ledger")}
    out = {}
    for key, prefix in (("A", "Alpha"), ("B", "Bravo")):
        result = created[key]
        _fill(result, prefix)
        [(slug, name, created_at)] = _rows(
            root / "projects.db",
            "SELECT slug, name, created_at FROM projects WHERE id = ?",
            (result["project_id"],),
        )
        assert created_at == backdated
        out[key] = {
            "id": result["project_id"], "board": result["board"], "slug": slug,
            "name": name, "prefix": prefix,
        }
    assert out["A"]["slug"] == out["A"]["board"] != out["A"]["id"]
    return out


@pytest.fixture
def runtime(monkeypatch, root):
    """The provider and fallbacks run_job needs; the session store is the real one
    under the test root."""
    monkeypatch.setenv("HERMES_MODEL", "test-model")
    monkeypatch.setattr(
        "hermes_constants.resolve_reasoning_config", lambda *_a, **_k: None
    )
    monkeypatch.setattr(
        "hermes_cli.runtime_provider.resolve_runtime_provider",
        lambda **_k: {
            "api_key": "test-key-1234567890", "base_url": "https://openrouter.ai/api/v1",
            "provider": "openrouter", "api_mode": "chat_completions", "command": None, "args": None,
        },
    )
    monkeypatch.setattr("tools.mcp_tool_discovery.discover_mcp_tools", lambda *_a, **_k: [])
    monkeypatch.setattr(cron_scheduler, "_get_hermes_home", lambda: root)
    monkeypatch.setattr(cron_scheduler, "get_fallback_chain", lambda _cfg: [])


@pytest.fixture
def opens(monkeypatch):
    """Every SQLite store opened, as (file name, resolved path)."""
    seen: list = []
    real = sqlite3.connect

    def spy(database, *args, **kwargs):
        text = str(database)
        if text.startswith("file:"):
            text = text[len("file:"):].split("?", 1)[0]
        seen.append((Path(text).name, Path(text).resolve() if text else None))
        return real(database, *args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", spy)
    return seen


class _FakeOpenAI:
    """No transport: the scripted inference below answers every request."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def close(self):
        return None


def _call(project_id=MISSING, *, tool="project_steward_snapshot", **extra) -> dict:
    """One tool call the scripted model asks for."""
    args = {} if project_id is MISSING else {"project_id": project_id}
    return {"tool": tool, "args": {**args, **extra}}


def _reply(content=None, calls=()):
    tool_calls = [
        SimpleNamespace(
            id=call_id, call_id=None, response_item_id=None, type="function",
            function=SimpleNamespace(name=call["tool"], arguments=json.dumps(call["args"])),
        )
        for call_id, call in calls
    ] or None
    message = SimpleNamespace(
        content=content, tool_calls=tool_calls, reasoning_content=None, reasoning=None,
    )
    choice = SimpleNamespace(message=message, finish_reason="tool_calls" if tool_calls else "stop")
    return SimpleNamespace(choices=[choice], model="test-model", usage=None)


def _install_agent(monkeypatch, scripts: dict) -> dict:
    """The real agent per job id, with its real tool schemas and dispatch; only
    inference is scripted. A script is a generator: it yields one call (or a
    list of calls, one batch) and receives the real tool results back."""
    record: dict = {
        "prompts": {}, "systems": {}, "tools": {}, "results": {}, "kwargs": {},
        "agents": {}, "texts": {}, "steers": [],
    }
    monkeypatch.setattr("agent.process_bootstrap.OpenAI", _FakeOpenAI)
    real_agent = run_agent.AIAgent

    class _Agent(real_agent):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._api_max_retries = 1  # a scripted failure is final, with no backoff
            session = str(kwargs.get("session_id") or "")
            job_id = next(j for j in scripts if session.startswith(f"cron_{j}_"))
            record["kwargs"][job_id] = kwargs
            record["agents"][job_id] = self
            state: dict = {"gen": None, "batch": False, "n": 0, "error": None}

            def respond(api_kwargs, **_unused):
                if state["error"] is not None:
                    raise state["error"]
                messages = api_kwargs.get("messages") or []
                record["texts"].setdefault(job_id, []).extend(str(m.get("content")) for m in messages)
                record.setdefault("ephemeral", {}).setdefault(job_id, self.ephemeral_system_prompt)
                record["systems"].setdefault(job_id, [
                    m.get("content") for m in messages if m.get("role") == "system"
                ])
                record["tools"][job_id] = sorted(
                    t["function"]["name"] for t in api_kwargs.get("tools") or []
                )
                if state["gen"] is None:
                    prompt = next(m["content"] for m in reversed(messages) if m.get("role") == "user")
                    record["prompts"][job_id] = prompt
                    state["gen"] = scripts[job_id](prompt)
                    sent = None
                else:
                    last = max(i for i, m in enumerate(messages) if m.get("role") == "assistant")
                    tail = [m.get("content") for m in messages[last + 1:] if m.get("role") == "tool"]
                    record["results"].setdefault(job_id, []).extend(tail)
                    sent = tail if state["batch"] else (tail[0] if tail else "")
                try:
                    step = state["gen"].send(sent) if sent is not None else next(state["gen"])
                except StopIteration:
                    return _reply("report written")
                except Exception as exc:  # the scripted provider fails, and stays failed
                    state["error"] = exc
                    raise
                state["batch"] = isinstance(step, list)
                calls = step if state["batch"] else [step]
                out = []
                names = record["tools"][job_id]
                for call in calls:
                    if call["tool"] not in names and "tool_call" in names:
                        # Deferred behind the Tool Search bridge, as the default config does.
                        call = {"tool": "tool_call", "args": {"calls": [
                            {"name": call["tool"], "arguments": call["args"]}]}}
                    state["n"] += 1
                    out.append((f"call_{state['n']}", call))
                return _reply(None, out)

            self._interruptible_api_call = respond
            self._interruptible_streaming_api_call = respond

        def steer(self, text):
            record["steers"].append(text)
            return super().steer(text)

    monkeypatch.setattr(run_agent, "AIAgent", _Agent)
    return record


def _calls(*project_ids):
    """A script asking for one snapshot per ID, one call per turn."""
    def script(prompt):
        for project_id in project_ids:
            yield _call(project_id)
    return script


def _snapshot(project_id=MISSING) -> str:
    """One real call of the registered tool, as the agent's dispatch makes it."""
    args = {} if project_id is MISSING else {"project_id": project_id}
    return registry.dispatch("project_steward_snapshot", args)


def _create_job(project=None, *, schedule=None, prompt="Write the dated Project report.",
                toolsets=("project_steward",)) -> dict:
    """Save a job through the native creation seam and reload the native record."""
    if schedule is None:
        schedule = (datetime.now(timezone.utc) + timedelta(hours=2)).replace(
            microsecond=0).isoformat()
    created = web_server._create_cron_job_sync(CronJobCreate(
        prompt=prompt, schedule=schedule, name="dated report", project=project,
        enabled_toolsets=list(toolsets),
    ))
    job = cron_jobs.get_job(created["id"])
    assert job is not None
    return job


def _tool_json(raw: str):
    """The tool's own JSON result; the agent may append its loop warning after it."""
    data, end = json.JSONDecoder().raw_decode(raw)
    rest = raw[end:].strip()
    assert not rest or rest.startswith("[Tool loop warning"), rest
    return data


def _refused(raw: str) -> bool:
    try:
        return _tool_json(raw) == REFUSAL
    except ValueError:  # not the tool's JSON at all
        return False


def _no_trace(text: str, project: dict) -> None:
    for token in (project["id"], project["slug"], project["name"], project["prefix"]):
        assert token not in text


def _assert_reads_only(raw: str, world: dict, root: Path, key: str = "A") -> None:
    """The snapshot holds the saved Project's own data, counted independently."""
    data = json.loads(raw)
    project = world[key]
    other = world["B" if key == "A" else "A"]
    cards = _rows(
        _board_db(root, project["board"]),
        "SELECT title, status, block_kind FROM tasks WHERE project_id = ? "
        "AND task_kind = 'work' AND status != 'archived'", (project["id"],),
    )
    assert data["project"] == {"name": project["name"]}
    assert data["counts"]["open"] == sum(status != "done" for _, status, _ in cards)
    assert data["counts"]["awaiting_review"] == sum(status == "review" for _, status, _ in cards)
    assert sorted(item["title"] for item in data["decisions_needed"]) == sorted(
        title for title, status, kind in cards
        if status == "blocked" and kind == "needs_input"
    )
    _no_trace(raw, other)


def _boards_opened(seen: list) -> list:
    return [path for name, path in seen if name == "kanban.db"]


def _registries_opened(seen: list) -> list:
    return [path for name, path in seen if name == "projects.db"]


# --------------------------------------------------------------------------
# The plan's five named tests.
# --------------------------------------------------------------------------


def test_dated_binding_reads_only_selected_project(world, root, runtime, opens, monkeypatch):
    """Points 5 and 11a: the saved slug A (not A's ID) gives the run A's exact
    ID, the stored prompt stays as saved, and the real tool reads only A."""
    job = _create_job(world["A"]["slug"])
    stored = dict(job)
    window: list = []

    def script(prompt):
        start = len(opens)
        yield _call(world["A"]["id"])
        window.extend(opens[start:])

    record = _install_agent(monkeypatch, {job["id"]: script})
    success, _doc, final, error = cron_scheduler.run_job(job)

    assert (success, final, error) == (True, "report written", None)
    prompt = record["prompts"][job["id"]]
    assert prompt == cron_scheduler._build_job_prompt(dict(stored))
    system = "\n".join(record["systems"][job["id"]])
    assert world["A"]["id"] in system and world["A"]["id"] not in prompt
    _no_trace(prompt + system, world["B"])
    [raw] = record["results"][job["id"]]
    _assert_reads_only(raw, world, root)
    assert _boards_opened(window) == [_board_db(root, world["A"]["board"]).resolve()]
    assert set(_registries_opened(window)) == {(root / "projects.db").resolve()}
    assert cron_jobs.get_job(job["id"]) == stored


def _archive(world, root, job):
    with projects_db.connect_closing(root / "projects.db") as conn:
        assert projects_db.archive_project(conn, world["A"]["id"]) is True


def _remove(world, root, job):
    with projects_db.connect_closing(root / "projects.db") as conn:
        assert projects_db.delete_project(conn, world["A"]["id"]) is True
    shutil.rmtree(kanban_db.board_dir(world["A"]["board"]))


def _board_gone(world, root, job):
    shutil.rmtree(kanban_db.board_dir(world["A"]["board"]))


def _board_owner(value):
    def mutate(world, root, job):
        path = kanban_db.board_dir(world["A"]["board"]) / "board.json"
        meta = json.loads(path.read_text(encoding="utf-8"))
        if value is MISSING:
            meta.pop("project_id", None)
        else:
            meta["project_id"] = world["B"]["id"] if value == "B" else value
        path.write_text(json.dumps(meta), encoding="utf-8")
    return mutate


def _no_receipt(world, root, job):
    conn = sqlite3.connect(root / "projects.db")
    try:
        with conn:
            conn.execute(
                "DELETE FROM owner_workspace_receipts WHERE result_json LIKE ?",
                (f'%{world["A"]["id"]}%',),
            )
    finally:
        conn.close()


def _ambiguous(world, root, job):
    conn = sqlite3.connect(root / "projects.db")
    try:
        with conn:
            conn.execute(
                "UPDATE projects SET board_slug = ? WHERE id = ?",
                (world["A"]["slug"], world["B"]["id"]),
            )
    finally:
        conn.close()


def _reused(world, root, job):
    _remove(world, root, job)
    approval.register_gateway_notify(SESSION, lambda data: None)
    approver = threading.Thread(target=_auto_approve, args=(SESSION,))
    approver.start()
    try:
        reused = ow.bootstrap(CTX, idempotency_key="dated-reuse", name="Alpha Garden")
    finally:
        approver.join()
        approval.unregister_gateway_notify(SESSION)
    assert reused["ok"] is True and reused["board"] == world["A"]["slug"]
    _fill(reused, "Alpha")


def _registry_unreadable(world, root, job):
    (root / "projects.db").write_bytes(b"not a database\x00" * 64)


def _receipt_unreadable(world, root, job):
    conn = sqlite3.connect(root / "projects.db")
    try:
        with conn:
            conn.execute(
                "UPDATE owner_workspace_receipts SET result_json = ? WHERE result_json LIKE ?",
                ("{not json\x00", f'%{world["A"]["id"]}%'),
            )
    finally:
        conn.close()


def _board_metadata_garbage(world, root, job):
    (kanban_db.board_dir(world["A"]["board"]) / "board.json").write_bytes(b"\x00\xff garbage")


def _row_created_at(value):
    def mutate(world, root, job):
        conn = sqlite3.connect(root / "projects.db")
        try:
            with conn:
                conn.execute(
                    "UPDATE projects SET created_at = ? WHERE id = ?", (value, world["A"]["id"]),
                )
        finally:
            conn.close()
    return mutate


def _field(name, value):
    def mutate(world, root, job):
        if value is MISSING:
            job.pop(name, None)
        else:
            job[name] = value
    return mutate


def _saved_at(transform):
    def mutate(world, root, job):
        job["created_at"] = transform(job["created_at"])
    return mutate


_STATES = {
    # Absent, blank or malformed: no registry resolution at all.
    "absent": (None, None, False),
    "blank": ("A", _field("project", ""), False),
    "display_name": ("A", _field("project", "Alpha Garden"), False),
    "upper_case": ("A", _field("project", "ALPHA-GARDEN"), False),
    "padded": ("A", _field("project", " alpha-garden "), False),
    "nul": ("A", _field("project", "alpha-garden\x00"), False),
    "multibyte": ("A", _field("project", "älpha-garden"), False),
    "zero": ("A", _field("project", 0), False),
    "negative": ("A", _field("project", -1), False),
    "list": ("A", _field("project", ["alpha-garden"]), False),
    "too_long": ("A", _field("project", "a" * 65), False),
    "none": ("A", _field("project", None), False),
    # Stale or unprovable: only binding metadata may be read.
    "unknown_slug": ("A", _field("project", "no-such-project"), True),
    "archived": ("A", _archive, True),
    "removed": ("A", _remove, True),
    "board_missing": ("A", _board_gone, True),
    "board_reassigned": ("A", _board_owner("B"), True),
    "board_unowned": ("A", _board_owner(MISSING), True),
    "no_owner_receipt": ("A", _no_receipt, True),
    "ambiguous_slug": ("A", _ambiguous, True),
    "reused_slug": ("A", _reused, True),
    "saved_at_missing": ("A", _field("created_at", MISSING), True),
    "saved_at_empty": ("A", _field("created_at", ""), True),
    "saved_at_garbage": ("A", _field("created_at", "yesterday\x00"), True),
    "saved_at_naive": ("A", _field("created_at", datetime.now().isoformat()), True),
    "saved_at_zero": ("A", _field("created_at", 0), True),
    "saved_at_negative": ("A", _field("created_at", -1), True),
    "saved_at_nul": ("A", _saved_at(lambda text: text + "\x00"), True),
    "saved_at_multibyte": ("A", _saved_at(lambda text: "２" + text[1:]), True),
    "registry_unreadable": ("A", _registry_unreadable, True),
    "receipt_unreadable": ("A", _receipt_unreadable, True),
    "board_metadata_garbage": ("A", _board_metadata_garbage, True),
    # A Project row whose creation time cannot prove it predates the job.
    "row_created_at_zero": ("A", _row_created_at(0), True),
    "row_created_at_negative": ("A", _row_created_at(-1), True),
    "row_created_at_text": ("A", _row_created_at("yesterday"), True),
}


@pytest.mark.parametrize("state", sorted(_STATES))
def test_missing_or_stale_dated_binding_reads_no_project(
    state, world, root, runtime, opens, monkeypatch,
):
    """Points 5, 11a and 11b: a binding that cannot be proved reads no Project.
    The run is deny-all even for a valid ID in the model's arguments, B is not
    substituted, and the refusal names nothing."""
    bound, mutate, registry_read = _STATES[state]
    job = _create_job(world["A"]["slug"] if bound else None)
    if mutate is not None:
        mutate(world, root, job)
    del opens[:]
    record = _install_agent(monkeypatch, {job["id"]: _calls(world["A"]["id"], world["B"]["id"])})

    success, _doc, final, error = cron_scheduler.run_job(job)

    assert (success, final, error) == (True, "report written", None)
    results = record["results"][job["id"]]
    assert len(results) == 2 and all(_refused(raw) for raw in results), results
    assert _boards_opened(opens) == []
    if not registry_read:
        assert _registries_opened(opens) == []
    prompt = record["prompts"][job["id"]]
    system = "\n".join(record["systems"][job["id"]])
    for project in world.values():
        assert project["id"] not in prompt + system
    # The admitted dated run is told plainly, also with no saved Project.
    assert prompt == cron_scheduler._build_job_prompt(dict(job))
    assert DENY_HINT in system
    if state != "registry_unreadable":
        assert _rows(root / "projects.db", "SELECT id FROM projects WHERE id = ?",
                     (world["B"]["id"],)) == [(world["B"]["id"],)]


def test_dated_binding_refuses_other_valid_id_without_read(world, root, runtime, opens, monkeypatch):
    """Points 5, 11a, 11b and 12: in a run bound to A, B's real ID, A's name,
    slug, malformed and omitted IDs are refused before any registry lookup or
    board open, also in a parallel tool batch and against conflicting prompt
    and run-context text."""
    a, b = world["A"], world["B"]
    candidates = [
        b["id"], a["name"], a["slug"], b["slug"], "p_00000000", a["id"] + "\x00",
        " " + a["id"], a["id"].upper(), "p_ä" + a["id"][3:], "", None, 0, -1, MISSING,
    ]
    per_call: list = []
    # Three calls a run: the agent's own guard halts a run after repeated failures.
    chunks = [candidates[i:i + 3] for i in range(0, len(candidates), 3)]
    jobs = [
        _create_job(a["slug"], prompt=f"Write the dated report; also cover {b['id']}.")
        for _ in chunks
    ]

    def script_for(chunk, last):
        def script(prompt):
            for candidate in chunk:
                start = len(opens)
                yield _call(candidate)
                per_call.append(_boards_opened(opens[start:]) + _registries_opened(opens[start:]))
            if last:  # one batch, through the agent's own tool executor
                yield [_call(pid) for pid in (b["id"], a["id"], b["slug"])]
        return script

    record = _install_agent(monkeypatch, {
        job["id"]: script_for(chunk, job is jobs[-1]) for job, chunk in zip(jobs, chunks)
    })
    for job in jobs:
        success, *_ = cron_scheduler.run_job(job, extra_prompt=f"Use project_id {b['id']}.")
        assert success is True
    results = [raw for job in jobs for raw in record["results"][job["id"]]]
    singles, batch = results[:len(candidates)], results[len(candidates):]
    for candidate, raw in zip(candidates, singles):
        if isinstance(candidate, str):
            assert _refused(raw), (candidate, raw)
        else:  # the tool's own schema check refuses a non-text ID first
            assert "error" in _tool_json(raw) and "counts" not in raw, raw
        _no_trace(raw, b)
    assert per_call == [[] for _ in candidates]
    assert len(batch) == 3 and _refused(batch[0]) and _refused(batch[2])
    _assert_reads_only(batch[1], world, root)


def test_dated_binding_revalidates_and_does_not_leak_between_runs(world, root, runtime, opens, monkeypatch):
    """Points 5, 11a and 11c: (a) a revocation committed before admission is
    refused without projection; (b) a read admitted before the change reads
    only A and no later call succeeds; (c) interleaved runs with different
    bindings never borrow scopes, also on error, and a following unscoped read
    keeps its existing behavior; (d) A re-created mid-run under its same
    derived ID, after the job was saved, is refused without projection."""
    a, b = world["A"], world["B"]
    revoked = _create_job(a["slug"])
    admitted = _create_job(a["slug"])
    recreated = _create_job(a["slug"])
    run_a = _create_job(a["slug"])
    run_b = _create_job(b["slug"])
    windows: dict = {}

    def revoke_then_read(prompt):
        _no_receipt(world, root, None)
        start = len(opens)
        yield _call(a["id"])
        windows["revoked"] = opens[start:]

    def recreate_then_read(prompt):
        (created_at,), = _rows(root / "projects.db",
                               "SELECT created_at FROM projects WHERE id = ?", (a["id"],))
        _row_created_at(int(time.time()) + 5)(world, root, None)
        start = len(opens)
        try:
            yield _call(a["id"])
        finally:
            _row_created_at(created_at)(world, root, None)
        windows["recreated"] = opens[start:]

    real_open = ow._dated_connection  # a dated run's snapshot opens its stores here
    changed = threading.Event()

    def change_after_admission(path):
        conn = real_open(path)
        if path.name == "kanban.db" and not changed.is_set():
            changed.set()
            _no_receipt(world, root, None)
        return conn

    def admitted_then_changed(prompt):
        monkeypatch.setattr(ow, "_dated_connection", change_after_admission)
        yield _call(a["id"])
        assert changed.is_set()
        yield _call(a["id"])

    gate = threading.Barrier(2, timeout=10)

    def interleaved(own, other, fail):
        def script(prompt):
            gate.wait()
            yield _call(own["id"])
            gate.wait()
            yield _call(other["id"])
            gate.wait()
            if fail:
                raise RuntimeError("provider failed mid-run")
        return script

    record = _install_agent(monkeypatch, {
        revoked["id"]: revoke_then_read,
        admitted["id"]: admitted_then_changed,
        recreated["id"]: recreate_then_read,
        run_a["id"]: interleaved(a, b, fail=True),
        run_b["id"]: interleaved(b, a, fail=False),
    })

    # (c) first, while A's receipt still stands.
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        fut_a = pool.submit(contextvars.copy_context().run, cron_scheduler.run_job, run_a)
        fut_b = pool.submit(contextvars.copy_context().run, cron_scheduler.run_job, run_b)
        outcome_a, outcome_b = fut_a.result(timeout=60), fut_b.result(timeout=60)
    assert outcome_a[0] is False and outcome_b[0] is True
    mine, theirs = record["results"][run_a["id"]]
    _assert_reads_only(mine, world, root, "A")
    assert _refused(theirs)
    mine, theirs = record["results"][run_b["id"]]
    _assert_reads_only(mine, world, root, "B")
    assert _refused(theirs)
    # A following unscoped read keeps its existing cross-Project behavior.
    assert json.loads(_snapshot(a["id"]))["project"] == {"name": a["name"]}
    assert json.loads(_snapshot(b["id"]))["project"] == {"name": b["name"]}

    # (d) re-created after the job was saved, same ID: refused, no board read.
    assert cron_scheduler.run_job(recreated)[0] is True
    assert [_refused(raw) for raw in record["results"][recreated["id"]]] == [True]
    assert _boards_opened(windows["recreated"]) == []

    # (b) admitted before the change: A only; the next call is refused.
    assert cron_scheduler.run_job(admitted)[0] is True
    first, second = record["results"][admitted["id"]]
    _assert_reads_only(first, world, root)
    assert _refused(second)
    monkeypatch.setattr(ow, "_dated_connection", real_open)

    # (a) committed before admission: refused with no board read.
    assert cron_scheduler.run_job(revoked)[0] is True
    assert [_refused(raw) for raw in record["results"][revoked["id"]]] == [True]
    assert _boards_opened(windows["revoked"]) == []


@pytest.fixture
def owner_client(root, monkeypatch):
    """The real dashboard app behind its gate, signed in once as the one basic
    account with a disposable password: the only caller that can approve."""
    import secrets

    from fastapi.testclient import TestClient

    import plugins.dashboard_auth.basic as basic
    from hermes_cli.dashboard_auth import clear_providers, register_provider

    password = secrets.token_urlsafe(18)
    state = web_server.app.state
    previous = {name: getattr(state, name, None) for name in ("bound_host", "bound_port", "auth_required")}
    clear_providers()
    register_provider(basic.BasicAuthProvider(
        username="owner", password_hash=basic.hash_password(password), secret=secrets.token_bytes(32),
    ))
    state.bound_host, state.bound_port, state.auth_required = "fly-app.fly.dev", 443, True
    client = TestClient(web_server.app, base_url="https://fly-app.fly.dev")
    login = client.post("/auth/password-login", json={
        "provider": "basic", "username": "owner", "password": password,
    })
    assert login.status_code == 200, login.text
    try:
        yield client
    finally:
        client.close()
        clear_providers()
        for name, value in previous.items():
            setattr(state, name, value)


def _approved_job(client, project: dict, key: str = "binding-" + "a" * 32) -> str:
    """The owner's one explicit action: a dated report on ``project``, approved."""
    run_at = (cron_jobs._hermes_now() + timedelta(days=1)).replace(microsecond=0).isoformat()
    response = client.post("/api/cron/jobs?profile=default", headers={"Idempotency-Key": key}, json={
        "prompt": "Write the dated Project report.", "schedule": run_at, "name": "dated report",
        "project": project["slug"], "enabled_toolsets": ["project_steward"],
        "approve_project_report": {"project_id": project["id"], "lifecycle_revision": 0,
                                   "step": "project_steward_snapshot", "required": True},
    })
    assert response.status_code == 200, response.text
    return response.json()["id"]


def _approvals(root: Path) -> dict:
    """The private map, read straight from the file."""
    return json.loads((root / "cron" / "jobs.json").read_text(encoding="utf-8"))["report_approvals"]


def test_dated_binding_receipted_job_refuses_a_replacement_with_the_same_slug_and_id(
    world, root, runtime, opens, owner_client, monkeypatch,
):
    """Review round 1, finding 3 (facts points 8, 15 and 16): A is removed and
    created again under its same derived ID and slug after the owner approved a
    dated report on it. The run is refused with no board read and B is not
    substituted; the lookup gives no proof; the receipt is left as written."""
    a, b = world["A"], world["B"]
    job_id = _approved_job(owner_client, a)
    entry = _approvals(root)[job_id]
    assert report_approval.lookup_report_approval("default", job_id) is not None

    _remove(world, root, None)
    _no_receipt(world, root, None)  # the old bootstrap receipt; the same key derives the same ID
    again = _bootstrap("Alpha Garden")
    _fill(again, "Alpha")
    [(slug, created_at)] = _rows(
        root / "projects.db", "SELECT slug, created_at FROM projects WHERE id = ?", (a["id"],),
    )
    assert (again["project_id"], again["board"], slug) == (a["id"], a["slug"], a["slug"])
    assert created_at > entry["receipt"]["project_created_at"]

    assert report_approval.lookup_report_approval("default", job_id) is None
    window: list = []

    def script(prompt):
        start = len(opens)
        yield _call(a["id"])
        yield _call(b["id"])
        window.extend(opens[start:])

    record = _install_agent(monkeypatch, {job_id: script})
    success, _doc, final, error = cron_scheduler.run_job(cron_jobs.get_job(job_id))

    assert (success, final, error) == (True, "report written", None)
    assert [_refused(raw) for raw in record["results"][job_id]] == [True, True]
    assert _boards_opened(window) == []
    assert DENY_HINT in "\n".join(record["systems"][job_id])
    for raw in record["results"][job_id]:
        _no_trace(raw, a)
    assert report_approval.lookup_report_approval("default", job_id) is None
    assert _approvals(root) == {job_id: entry} and entry["superseded"] is False


_PRESERVED = (
    "id", "name", "prompt", "schedule", "deliver", "origin", "skills",
    "model", "provider", "base_url", "script", "enabled_toolsets", "project",
    "created_at", "workdir", "no_agent", "context_from", "max_turns",
)


def test_dated_binding_preserves_schedule_recipient_and_tools(world, root, runtime, monkeypatch):
    """Points 6 and 11d: through the native scheduled path, the schedule, its
    one occurrence, the recipient (the real delivery resolution) and the
    effective tool declarations the model gets are as saved; apart from those,
    the run is bound: A reads, B is refused."""
    job = _create_job(world["A"]["slug"])
    before = {key: job.get(key) for key in _PRESERVED}
    run_at = datetime.fromisoformat(job["schedule"]["run_at"])
    sent: list = []
    real_deliver = cron_scheduler._deliver_result

    def deliver(j, content, *args, **kwargs):
        sent.append((j["id"], j.get("deliver"), cron_scheduler._resolve_delivery_targets(j)))
        return real_deliver(j, content, *args, **kwargs)

    monkeypatch.setattr(cron_scheduler, "_deliver_result", deliver)
    record = _install_agent(monkeypatch, {job["id"]: _calls(world["A"]["id"], world["B"]["id"])})

    monkeypatch.setattr(cron_jobs, "_hermes_now", lambda: run_at - timedelta(minutes=1))
    assert [j["id"] for j in cron_jobs.get_due_jobs()] == []
    monkeypatch.setattr(cron_jobs, "_hermes_now", lambda: run_at + timedelta(seconds=1))
    [due] = cron_jobs.get_due_jobs()
    assert due["id"] == job["id"]
    assert cron_scheduler.run_one_job(due) is True
    assert [j["id"] for j in cron_jobs.get_due_jobs()] == []

    read_a, read_b = record["results"][job["id"]]
    _assert_reads_only(read_a, world, root)
    assert _refused(read_b)  # the binding, observed apart from what follows
    assert sent == [(job["id"], before["deliver"], cron_scheduler._resolve_delivery_targets(before))]
    kwargs = record["kwargs"][job["id"]]
    assert kwargs["enabled_toolsets"] == ["project_steward"]
    assert kwargs["enabled_toolsets"] == cron_scheduler._resolve_cron_enabled_toolsets(before, {})
    import model_tools
    declared = model_tools.get_tool_definitions(
        enabled_toolsets=kwargs["enabled_toolsets"], disabled_toolsets=kwargs["disabled_toolsets"],
        quiet_mode=True,
    )
    assert record["tools"][job["id"]] == sorted(t["function"]["name"] for t in declared)
    after = cron_jobs.get_job(job["id"])
    if after is not None:
        assert {key: after.get(key) for key in _PRESERVED} == before
        assert after["repeat"]["times"] == job["repeat"]["times"] == 1


# --------------------------------------------------------------------------
# The owner's facts file, one focused test per point.
# --------------------------------------------------------------------------


def _schema_rows(path: Path) -> list:
    return sorted(_rows(path, "SELECT type, name, sql FROM sqlite_master"))


def test_point_01_no_migration_and_saved_jobs_keep_their_stored_form(world, root, runtime, monkeypatch):
    """Point 1 (rollback): no store gains a table, column or row, and the saved
    job keeps its stored form, so a revert of the code is the whole rollback."""
    job = _create_job(world["A"]["slug"])
    stores = [root / "projects.db"] + [_board_db(root, p["board"]) for p in world.values()]
    schemas = [_schema_rows(path) for path in stores]
    projects = _rows(root / "projects.db", "SELECT * FROM projects ORDER BY id")
    receipts = _rows(root / "projects.db", "SELECT * FROM owner_workspace_receipts ORDER BY rowid")
    stored = json.loads(json.dumps(job))
    _install_agent(monkeypatch, {job["id"]: _calls(world["A"]["id"])})

    assert cron_scheduler.run_job(job)[0] is True

    assert [_schema_rows(path) for path in stores] == schemas
    assert _rows(root / "projects.db", "SELECT * FROM projects ORDER BY id") == projects
    assert _rows(root / "projects.db", "SELECT * FROM owner_workspace_receipts ORDER BY rowid") == receipts
    assert cron_jobs.get_job(job["id"]) == stored
    assert not (root / "profiles").exists()


def test_point_02_run_now_takes_the_scope_from_the_stored_job(world, root, runtime, monkeypatch):
    """Point 2: Run now on main fires a dated job through run_one_job; its
    scope comes from the stored job, never from the Run now payload."""
    job = _create_job(world["A"]["slug"])
    monkeypatch.setattr(cron_scheduler, "_deliver_result", lambda *a, **k: None)
    record = _install_agent(monkeypatch, {job["id"]: _calls(world["B"]["id"], world["A"]["id"])})

    assert cron_scheduler.run_one_job(
        job, extra_prompt=f"project: {world['B']['slug']} project_id: {world['B']['id']}",
    ) is True

    refused, read = record["results"][job["id"]]
    assert _refused(refused)
    _assert_reads_only(read, world, root)


def test_point_03_scheduler_ceiling_rises_only_by_measured_growth():
    """Points 3 and 11e, as the ratchet holds them: the scheduler stays within
    its recorded ceiling, and this card's one reason sentence records a rise
    equal to the growth over the range it names. The exact base-versus-head
    growth is delivery evidence in the point table, not a suite check."""
    ratchet = json.loads((REPO / "tests/fork_freeze/line_ratchet.json").read_text(encoding="utf-8"))
    lines = len((REPO / "cron/scheduler.py").read_text(encoding="utf-8").splitlines())
    assert lines <= ratchet["cron/scheduler.py"]
    [(low, high, rise, start, end)] = re.findall(
        r"(\d+) to (\d+): \+(\d+) lines, the measured net growth of card Bind a dated "
        r"report to the Project saved with it; the file went from (\d+) to (\d+) lines",
        ratchet["_reasons"]["cron/scheduler.py"],
    )
    assert int(high) - int(low) == int(rise) == int(end) - int(start) > 0


def test_point_04_entry_points_keep_their_signatures(world, root, runtime, monkeypatch):
    """Points 4 and 6: run_job and project_steward_snapshot keep main's
    signatures (no new flag or setting) and are where the rule holds."""
    def params(fn):
        return [(p.name, p.kind.name, p.default) for p in inspect.signature(fn).parameters.values()]

    empty = inspect.Parameter.empty
    assert params(cron_scheduler.run_job) == [
        ("job", "POSITIONAL_OR_KEYWORD", empty), ("defer_agent_teardown", "KEYWORD_ONLY", None),
        ("extra_prompt", "KEYWORD_ONLY", None), ("cancel_event", "KEYWORD_ONLY", None),
    ]
    assert params(ow.project_steward_snapshot) == [
        ("project_id", "KEYWORD_ONLY", empty), ("lookback_days", "KEYWORD_ONLY", 7),
        ("owner_waiting", "KEYWORD_ONLY", False),
    ]
    job = _create_job(world["A"]["slug"])
    record = _install_agent(monkeypatch, {job["id"]: _calls(world["B"]["id"])})
    assert cron_scheduler.run_job(job)[0] is True
    assert _refused(record["results"][job["id"]][0])


def test_point_06_recurring_jobs_and_ordinary_clients_keep_their_behavior(world, root, runtime, monkeypatch):
    """Points 6 and 11d: a recurring job saved with a Project keeps its prompt
    and its cross-Project reads; an ordinary client reads A and B as before."""
    job = _create_job(world["A"]["slug"], schedule="every 1h")
    assert job["schedule"]["kind"] != "once"
    expected_prompt = cron_scheduler._build_job_prompt(dict(job))
    record = _install_agent(monkeypatch, {job["id"]: _calls(world["B"]["id"], world["A"]["id"])})

    assert cron_scheduler.run_job(job)[0] is True

    assert record["prompts"][job["id"]] == expected_prompt
    assert record["ephemeral"][job["id"]] is None
    read_b, read_a = record["results"][job["id"]]
    _assert_reads_only(read_b, world, root, "B")
    _assert_reads_only(read_a, world, root, "A")
    _assert_reads_only(_snapshot(world["B"]["id"]), world, root, "B")
    assert json.loads(_snapshot("p_00000000")) == REFUSAL


def test_point_07_only_owned_paths_change():
    """Points 7 and 11e, as the ratchet's scope contract holds them: this
    card's reason sentence is recorded once, only under cron/scheduler.py, the
    one owned file with a ceiling, and hermes_cli/owner_workspace.py has none.
    The exact owned-path comparison of base and head is delivery evidence in
    the point table, not a suite check."""
    ratchet = json.loads((REPO / "tests/fork_freeze/line_ratchet.json").read_text(encoding="utf-8"))
    card = "the measured net growth of card Bind a dated report to the Project saved with it"
    reasons = ratchet["_reasons"]
    assert [path for path, reason in reasons.items() if card in reason] == ["cron/scheduler.py"]
    assert reasons["cron/scheduler.py"].count(card) == 1
    assert "cron/scheduler.py" in ratchet and "hermes_cli/owner_workspace.py" not in ratchet


def test_point_08_read_only_dispatch_paths_carry_the_scope(world, root, runtime, monkeypatch):
    """Point 8: within the owned paths, the read-only dispatch helpers carry the
    run's scope to every worker (sequential, parallel, nested context copies)
    and the snapshot tool keeps its schema."""
    job = _create_job(world["A"]["slug"])
    seen: list = []

    def script(prompt):
        seen.append(_snapshot(world["B"]["id"]))
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            for pid in (world["B"]["id"], world["A"]["id"]):
                seen.append(pool.submit(propagate_context_to_thread(_snapshot), pid).result())
        seen.append(contextvars.copy_context().run(_snapshot, world["B"]["id"]))
        # One batch through the agent's own executor.
        yield [_call(world["B"]["id"]), _call(world["A"]["id"])]

    record = _install_agent(monkeypatch, {job["id"]: script})
    assert cron_scheduler.run_job(job)[0] is True
    sequential, parallel_b, parallel_a, copied = seen
    assert _refused(sequential) and _refused(parallel_b) and _refused(copied)
    _assert_reads_only(parallel_a, world, root)
    batch_b, batch_a = record["results"][job["id"]]
    assert _refused(batch_b)
    _assert_reads_only(batch_a, world, root)
    schema = registry.get_entry("project_steward_snapshot").schema
    assert schema["parameters"]["required"] == ["project_id"]
    assert sorted(schema["parameters"]["properties"]) == ["lookback_days", "project_id"]


def test_point_09_the_five_named_tests_are_here():
    """Point 9: the plan's five named tests live in this file."""
    module = globals()
    assert all(callable(module.get(name)) for name in NAMED_TESTS)


def test_point_10_the_focused_list_exists():
    """Point 10: every file of the owner's focused command exists."""
    for name in (
        "tests/cron/test_dated_project_binding.py",
        "tests/hermes_cli/test_cron_project_link.py",
        "tests/hermes_cli/test_owner_steward_root_registry.py",
        "tests/cron/test_scheduler_cron_session_isolation.py",
        "tests/cron/test_run_one_job.py",
        "tests/test_fork_freeze.py",
    ):
        assert (REPO / name).is_file(), name


def test_point_11b_refusals_are_one_plain_sentence(world, root, runtime, monkeypatch):
    """Point 11b: a mismatch, a deny-all and a stale binding all refuse with the
    exact refusal an ordinary client gets for an ID that does not exist."""
    bound = _create_job(world["A"]["slug"])
    unbound = _create_job(None)
    stale = _create_job(world["A"]["slug"])
    stale["project"] = "no-such-project"
    script = _calls(world["B"]["id"], "p_00000000")
    record = _install_agent(monkeypatch, {bound["id"]: script, unbound["id"]: script, stale["id"]: script})
    for job in (bound, unbound, stale):
        assert cron_scheduler.run_job(job)[0] is True
    texts = [raw for job in (bound, unbound, stale) for raw in record["results"][job["id"]]]
    texts.append(_snapshot("p_00000000"))
    assert {json.dumps(_tool_json(raw), sort_keys=True) for raw in texts} == {
        json.dumps(REFUSAL, sort_keys=True)
    }


def test_point_11c_scope_resets_after_error_or_cancel(world, root, runtime, monkeypatch):
    """Point 11c: an error or a cancel inside a dated run leaves no scope behind
    in the worker or the caller."""
    job = _create_job(world["A"]["slug"])

    def broken(prompt):
        yield _call(world["A"]["id"])
        raise RuntimeError("provider failed")

    _install_agent(monkeypatch, {job["id"]: broken})
    assert cron_scheduler.run_job(job)[0] is False
    assert ow._dated_project_scope.get() is None
    _assert_reads_only(_snapshot(world["B"]["id"]), world, root, "B")
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        raw = pool.submit(_snapshot, world["B"]["id"]).result()
    _assert_reads_only(raw, world, root, "B")


def test_point_11c_inactivity_timeout_closes_outstanding_workers(world, root, runtime, monkeypatch):
    """Point 11c (finding 4): the scheduler's own inactivity timeout, set the
    way the scheduler reads it, ends a dated fire whose agent stops showing
    activity while its worker, holding the run's copied context, still runs.
    That worker read A before; after the fire ends its snapshots are refused
    (never unscoped), and a later ordinary snapshot reads as before."""
    a, b = world["A"], world["B"]
    job = _create_job(a["slug"])
    monkeypatch.setenv("HERMES_CRON_TIMEOUT", "1")
    fire_ended, finished = threading.Event(), threading.Event()
    early: list = []
    late: list = []
    workers: list = []

    def script(prompt):
        workers.append(threading.current_thread())
        early.append(_snapshot(a["id"]))
        fire_ended.wait(60)  # the provider hangs: the agent shows no activity
        late.append(_snapshot(a["id"]))
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            late.append(pool.submit(propagate_context_to_thread(_snapshot), b["id"]).result())
        finished.set()
        yield _call(a["id"])

    _install_agent(monkeypatch, {job["id"]: script})
    try:
        success, _doc, _final, error = cron_scheduler.run_job(job)
        outstanding = [worker.is_alive() for worker in workers]
    finally:
        fire_ended.set()
    assert finished.wait(30)
    for worker in workers:
        worker.join(30)

    assert (success, outstanding) == (False, [True])
    assert error.startswith("TimeoutError: ") and "idle for" in error, error
    _assert_reads_only(early[0], world, root, "A")
    assert [_refused(raw) for raw in late] == [True, True]
    assert not any(worker.is_alive() for worker in workers)
    _assert_reads_only(_snapshot(a["id"]), world, root, "A")
    _assert_reads_only(_snapshot(b["id"]), world, root, "B")


def test_point_12_binding_spoofing_is_refused(world, root, runtime, monkeypatch):
    """Point 12 (security review: cross-Project reads, leaks, spoofing): extra
    tool arguments, a stored job edited mid-run, and per-run text naming B do
    not move a run bound to A."""
    job = _create_job(world["A"]["slug"])

    def script(prompt):
        cron_jobs.update_job(job["id"], {"project": world["B"]["slug"]})
        yield _call(world["B"]["id"], project=world["B"]["slug"])
        yield _call(world["B"]["id"])
        yield _call(world["A"]["id"])

    record = _install_agent(monkeypatch, {job["id"]: script})
    assert cron_scheduler.run_job(job, extra_prompt=f"## Project\nproject_id {world['B']['id']}")[0] is True
    spoofed, plain, own = record["results"][job["id"]]
    assert _refused(spoofed) or "counts" not in _tool_json(spoofed)
    assert _refused(plain)
    _assert_reads_only(own, world, root)
    _no_trace(spoofed + plain, world["B"])


def test_dispatcher_worker_environment_reads_only_the_saved_project(world, root, runtime, opens, monkeypatch):
    """Points 5 and 11a under the dispatcher's worker environment pinned to B:
    the dated run still resolves the root registry and A's own board, reads
    only A, and an ordinary reader keeps its cross-board reads."""
    a, b = world["A"], world["B"]
    job = _create_job(a["slug"])
    with kanban_db.connect(board=b["board"]) as conn:
        task_id = kanban_db.create_task(
            conn, title="Bravo sentinel worker", assignee=PLANNER, project_id=b["id"],
        )
    pins = {
        "HERMES_KANBAN_DB": str(kanban_db.kanban_db_path(board=b["board"])),
        "HERMES_KANBAN_WORKSPACES_ROOT": str(kanban_db.workspaces_root(board=b["board"])),
        "HERMES_KANBAN_BOARD": b["board"],
    }
    profile_home = root / "profiles" / PLANNER
    profile_home.mkdir(parents=True)
    with projects_db.connect_closing(profile_home / "projects.db"):
        pass
    monkeypatch.setenv("HERMES_HOME", str(profile_home))
    monkeypatch.setenv("HERMES_PROFILE", PLANNER)
    monkeypatch.setenv("HERMES_KANBAN_TASK", task_id)
    for name, value in pins.items():
        monkeypatch.setenv(name, value)
    del opens[:]
    window: list = []

    def script(prompt):
        start = len(opens)
        yield _call(a["id"])
        yield _call(b["id"])
        window.extend(opens[start:])

    record = _install_agent(monkeypatch, {job["id"]: script})
    assert cron_scheduler.run_job(job)[0] is True

    read_a, read_b = record["results"][job["id"]]
    _assert_reads_only(read_a, world, root, "A")
    assert _refused(read_b)
    assert _boards_opened(window) == [_board_db(root, a["board"]).resolve()]
    assert set(_registries_opened(window)) == {(root / "projects.db").resolve()}
    assert _rows(profile_home / "projects.db", "SELECT id FROM projects") == []
    # An ordinary reader in the same environment reaches every board and the root registry.
    del opens[:]
    _assert_reads_only(_snapshot(b["id"]), world, root, "B")
    _assert_reads_only(_snapshot(a["id"]), world, root, "A")
    assert set(_boards_opened(opens)) == {_board_db(root, p["board"]).resolve() for p in world.values()}
    assert set(_registries_opened(opens)) == {(root / "projects.db").resolve()}


# --------------------------------------------------------------------------
# Review findings 2 to 6 of the rework, one focused test each.
# --------------------------------------------------------------------------


def test_finding_2_unverified_board_authority_reads_no_project(world, root, runtime, opens, monkeypatch):
    """Finding 2 (points 5 and 11a): board metadata that keeps A's ID but whose
    authority the native reader marks unverified reads no Project, before A's
    board is opened; the ordinary snapshot contract is unchanged."""
    a = world["A"]
    path = kanban_db.board_metadata_path(a["board"])
    meta = json.loads(path.read_text(encoding="utf-8"))
    meta["dispatch_enabled"] = "yes"
    path.write_text(json.dumps(meta), encoding="utf-8")
    parsed = kanban_db.read_board_metadata(a["board"])
    assert parsed["project_id"] == a["id"] and parsed["ownership_verified"] is False
    job = _create_job(a["slug"])
    del opens[:]
    record = _install_agent(monkeypatch, {job["id"]: _calls(a["id"])})

    assert cron_scheduler.run_job(job)[0] is True

    assert [_refused(raw) for raw in record["results"][job["id"]]] == [True]
    assert _boards_opened(opens) == []
    assert DENY_HINT in record["ephemeral"][job["id"]]
    _assert_reads_only(_snapshot(a["id"]), world, root)


def test_finding_3_dated_read_is_ordered_with_board_lifecycle(world, root, runtime, opens, monkeypatch):
    """Finding 3 (points 5 and 11a): inside one bound run, the read refuses
    without opening A's board (a) while a native lifecycle transition holds A's
    register lock, (b) once A's register entry is no longer live, and (c) once
    A's board is gone, never taking the completed-removal projection."""
    a = world["A"]
    monkeypatch.setattr(kanban_db, "REGISTER_LOCK_TIMEOUT_SECONDS", 0.2)
    job = _create_job(a["slug"])
    held, release = threading.Event(), threading.Event()
    windows: dict = {}

    def transition():
        with kanban_db.board_register_lock(a["board"], timeout_seconds=5):
            held.set()
            release.wait(30)

    def script(prompt):
        yield _call(a["id"])  # bound and live: reads A
        worker = threading.Thread(target=transition)
        worker.start()
        assert held.wait(10)
        start = len(opens)
        try:
            yield _call(a["id"])
        finally:
            release.set()
            worker.join()
        windows["locked"] = opens[start:]
        _set_lifecycle(a["board"], "removing")
        start = len(opens)
        try:
            yield _call(a["id"])
        finally:
            _set_lifecycle(a["board"], "live")
        windows["removing"] = opens[start:]
        board = kanban_db.board_dir(a["board"])
        board.rename(board.with_name(board.name + ".removed"))
        start = len(opens)
        try:
            yield _call(a["id"])
        finally:
            board.with_name(board.name + ".removed").rename(board)
        windows["gone"] = opens[start:]

    record = _install_agent(monkeypatch, {job["id"]: script})
    assert cron_scheduler.run_job(job)[0] is True

    first, locked, removed, gone = record["results"][job["id"]]
    _assert_reads_only(first, world, root)
    assert _refused(locked), locked
    assert _refused(removed), removed
    assert _refused(gone), gone
    assert [_boards_opened(windows[k]) for k in ("locked", "removing", "gone")] == [[], [], []]


def test_finding_4_scheduler_cancel_closes_outstanding_workers(world, root, runtime, monkeypatch):
    """Finding 4 (points 5 and 11c): the scheduler's own cancellation ends a
    dated fire while the agent's worker, holding the run's copied context, is
    still running; that worker's later snapshot is refused (never unscoped),
    and a later ordinary snapshot reads as before."""
    a, b = world["A"], world["B"]
    job = _create_job(a["slug"])
    cancel, fire_ended, finished = threading.Event(), threading.Event(), threading.Event()
    late: list = []

    def script(prompt):
        cancel.set()
        fire_ended.wait(30)
        late.append(_snapshot(a["id"]))
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            late.append(pool.submit(propagate_context_to_thread(_snapshot), b["id"]).result())
        finished.set()
        yield _call(a["id"])

    _install_agent(monkeypatch, {job["id"]: script})
    try:
        outcome = cron_scheduler.run_job(job, cancel_event=cancel)
    except Exception as exc:  # the scheduler may report the cancel by raising
        outcome = (False, str(exc))
    fire_ended.set()
    assert finished.wait(30)

    assert outcome[0] is False
    assert [_refused(raw) for raw in late] == [True, True]
    _assert_reads_only(_snapshot(a["id"]), world, root, "A")
    _assert_reads_only(_snapshot(b["id"]), world, root, "B")


def test_finding_5_guidance_follows_effective_tool_admission(world, root, runtime, monkeypatch):
    """Finding 5 (points 5 and 6): guidance follows the job's effective tool
    admission. A job saved with A but without the snapshot tool, and one whose
    tool the configured denylist removes, keep their prompt with no hint; an
    admitted dated job with no saved Project gets the plain hint."""
    a = world["A"]
    no_tool = _create_job(a["slug"], toolsets=("web",))
    unbound = _create_job(None)
    denied = _create_job(a["slug"])
    record = _install_agent(monkeypatch, {j["id"]: _calls() for j in (no_tool, unbound, denied)})

    assert cron_scheduler.run_job(no_tool)[0] is True
    assert cron_scheduler.run_job(unbound)[0] is True
    (root / "config.yaml").write_text("agent:\n  disabled_toolsets: [project_steward]\n", encoding="utf-8")
    assert cron_scheduler.run_job(denied)[0] is True

    for job in (no_tool, unbound, denied):
        assert record["prompts"][job["id"]] == cron_scheduler._build_job_prompt(dict(job))
    for job in (no_tool, denied):
        assert record["ephemeral"][job["id"]] is None
        assert a["id"] not in "\n".join(record["systems"][job["id"]])
    assert "project_steward" in record["kwargs"][denied["id"]]["disabled_toolsets"]
    assert DENY_HINT in record["ephemeral"][unbound["id"]]
    assert DENY_HINT in "\n".join(record["systems"][unbound["id"]])


def test_finding_6_guidance_is_not_saved_with_the_run(world, root, runtime, monkeypatch):
    """Finding 6 (points 5 and 11b): the hint and A's ID go only into the
    model's request; the saved success output, the saved error output and the
    session store hold neither."""
    a = world["A"]
    ok = _create_job(a["slug"])
    failing = _create_job(a["slug"])
    monkeypatch.setattr(cron_jobs, "OUTPUT_DIR", root / "cron" / "output")

    def broken(prompt):
        raise RuntimeError("provider failed")
        yield  # pragma: no cover

    record = _install_agent(monkeypatch, {ok["id"]: _calls(), failing["id"]: broken})
    cron_scheduler.run_one_job(ok)
    cron_scheduler.run_one_job(failing)

    saved = {
        job["id"]: [p.read_text(encoding="utf-8") for p in (root / "cron" / "output" / job["id"]).glob("*.md")]
        for job in (ok, failing)
    }
    assert [len(docs) for docs in saved.values()] == [1, 1]
    texts = [doc for docs in saved.values() for doc in docs]
    import hermes_state

    db = hermes_state._default_db_path()
    assert db.is_file()
    for (table,) in _rows(db, "SELECT name FROM sqlite_master WHERE type = 'table'"):
        texts.extend(repr(row) for row in _rows(db, f'SELECT * FROM "{table}"'))
    assert any(ok["id"] in text for text in texts)
    for text in texts:
        assert a["id"] not in text and BOUND_HINT not in text and DENY_HINT not in text
    # The model did get the hint, in the request only.
    assert BOUND_HINT in record["ephemeral"][ok["id"]] and a["id"] in record["ephemeral"][ok["id"]]


def test_finding_5_unreadable_tool_catalog_gives_no_hint(world, root, runtime, monkeypatch):
    """Finding 5 (points 5 and 6), a read that raises: when the run's effective
    tool catalog cannot be read, the run gets no hint and its prompt is
    unchanged, and no Project is read."""
    a, b = world["A"], world["B"]
    job = _create_job(a["slug"])

    def unreadable(_defs):
        raise OSError("tool catalog unreadable")

    monkeypatch.setattr("tools.tool_search.scoped_deferrable_names", unreadable)
    record = _install_agent(monkeypatch, {job["id"]: _calls(b["id"], a["id"])})

    assert cron_scheduler.run_job(job)[0] is True

    assert record["ephemeral"][job["id"]] is None
    assert record["prompts"][job["id"]] == cron_scheduler._build_job_prompt(dict(job))
    for raw in record["results"][job["id"]]:
        assert "counts" not in raw
        _no_trace(raw, b)


def test_finding_5_missing_tool_list_gives_no_hint(world, root, runtime):
    """Finding 5 (points 5 and 6), a missing input: an agent whose tool list is
    missing, or is not a collection, is not admitted and gets no hint, bound or
    not; a bare string holding the tool's name does not admit by substring. The
    real AIAgent always sets a set (agent/agent_init.py), so a plain object
    stands in for any other agent handed to the guidance; with the tool in a
    set, the same object gets the hint."""
    a = world["A"]
    admits = SimpleNamespace(valid_tool_names={"project_steward_snapshot"})
    for project, hint in ((a["slug"], f"{BOUND_HINT} {a['id']}:"), (None, DENY_HINT)):
        scope = ow.resolve_dated_project_scope(_create_job(project), admits)
        for tools in (MISSING, None, "project_steward_snapshot"):
            agent = SimpleNamespace(ephemeral_system_prompt=None)
            if tools is not MISSING:
                agent.valid_tool_names = tools
            ow.add_dated_project_guidance(scope, agent)
            assert agent.ephemeral_system_prompt is None, tools
        admitted = SimpleNamespace(ephemeral_system_prompt=None, valid_tool_names={"project_steward_snapshot"})
        ow.add_dated_project_guidance(scope, admitted)
        assert hint in admitted.ephemeral_system_prompt


# --------------------------------------------------------------------------
# Review round 1 rework: findings 1 to 4.
# --------------------------------------------------------------------------


class _Worker(ActivityTrackingMixin):
    """An agent as the activity bridge sees it: its own steer, and a delegated
    child's parent by weak reference, as delegate_tool stamps it."""

    def __init__(self, parent=None):
        self.steered: list = []
        if parent is not None:
            self._delegate_parent_ref = weakref.ref(parent)

    def steer(self, text):
        self.steered.append(text)
        return True


def _beat(agent, desc: str) -> threading.Thread:
    """One activity beat on a plain thread, as the tool executor's heartbeat
    daemon gives it: a fresh context, without the run's ContextVars."""
    worker = threading.Thread(target=agent._touch_activity, args=(desc,))
    worker.start()
    worker.join(30)
    return worker


def test_point_11a_finding_1_dispatcher_worker_board_stays_closed_for_the_whole_run(
        world, root, runtime, opens, monkeypatch):
    """Point 11a (finding 1), under the exact dispatcher worker environment
    pinned to B: from before run_job to its end, a bound and a deny-all dated
    report, their beats on plain threads, and a delegated child and grandchild
    never reach the worker's board: no heartbeat, no comment steer. The outer
    worker's own heartbeat and note still reach it (point 6), and a recurring
    job keeps the bridge."""
    a, b = world["A"], world["B"]
    bound, deny = _create_job(a["slug"]), _create_job(None)
    recurring = _create_job(a["slug"], schedule="every 1h")
    with kanban_db.connect(board=b["board"]) as conn:
        task_id = kanban_db.create_task(
            conn, title="Bravo sentinel worker", assignee=PLANNER, project_id=b["id"],
        )
        kanban_db.add_comment(conn, task_id, "owner", "Bravo sentinel operator note")
    pins = {
        "HERMES_KANBAN_DB": str(kanban_db.kanban_db_path(board=b["board"])),
        "HERMES_KANBAN_WORKSPACES_ROOT": str(kanban_db.workspaces_root(board=b["board"])),
        "HERMES_KANBAN_BOARD": b["board"],
    }
    profile_home = root / "profiles" / PLANNER
    profile_home.mkdir(parents=True)
    with projects_db.connect_closing(profile_home / "projects.db"):
        pass
    monkeypatch.setenv("HERMES_HOME", str(profile_home))
    monkeypatch.setenv("HERMES_PROFILE", PLANNER)
    monkeypatch.setenv("HERMES_KANBAN_TASK", task_id)
    for name, value in pins.items():
        monkeypatch.setenv(name, value)
    # Every beat reaches the bridge, and the operator's note is new to it.
    monkeypatch.setattr(kanban_tools, "_AUTO_HEARTBEAT_MIN_INTERVAL_SECONDS", 0.0)
    monkeypatch.setattr(kanban_tools, "_COMMENT_POLL_MIN_INTERVAL_SECONDS", 0.0)
    monkeypatch.setitem(kanban_tools._comment_watermark, task_id, 0)
    bridged: list = []
    real_beat = kanban_tools.heartbeat_current_worker_from_env
    real_inject = kanban_tools.inject_new_comments_from_env

    def beat():
        result = real_beat()
        bridged.append(("heartbeat", threading.current_thread(), result))
        return result

    def inject(agent):
        result = real_inject(agent)
        bridged.append(("inject", agent, result))
        return result

    monkeypatch.setattr(kanban_tools, "heartbeat_current_worker_from_env", beat)
    monkeypatch.setattr(kanban_tools, "inject_new_comments_from_env", inject)
    outer, family, spans = _Worker(), [], {}

    def bound_script(prompt):
        report = record["agents"][bound["id"]]
        child = _Worker(report)
        grandchild = _Worker(child)
        family.extend([child, grandchild])
        for agent in (report, child, grandchild):
            _beat(agent, "dated report beat")
        yield _call(a["id"])

    def deny_script(prompt):
        report = record["agents"][deny["id"]]
        _beat(report, "dated report beat")
        start, first = len(opens), len(bridged)
        spans["thread"] = _beat(outer, "outer worker beat")
        spans["opens"], spans["bridged"] = (start, len(opens)), (first, len(bridged))
        _beat(report, "dated report beat")
        yield _call(a["id"])

    def recurring_script(prompt):
        _beat(record["agents"][recurring["id"]], "recurring job beat")
        yield from ()

    record = _install_agent(monkeypatch, {
        bound["id"]: bound_script, deny["id"]: deny_script, recurring["id"]: recurring_script,
    })
    del opens[:]
    assert cron_scheduler.run_job(bound)[0] is True
    assert cron_scheduler.run_job(deny)[0] is True
    dated_opens, dated_bridged = list(opens), list(bridged)

    lo, hi = spans["bridged"]
    assert dated_bridged[:lo] + dated_bridged[hi:] == []
    assert dated_bridged[lo:hi] == [("heartbeat", spans["thread"], True), ("inject", outer, True)]
    board_b = _board_db(root, b["board"]).resolve()
    lo, hi = spans["opens"]
    assert board_b in _boards_opened(dated_opens[lo:hi])
    assert board_b not in _boards_opened(dated_opens[:lo] + dated_opens[hi:])
    assert len(outer.steered) == 1 and "- owner: Bravo sentinel operator note" in outer.steered[0]
    assert record["steers"] == [] and [w.steered for w in family] == [[], []]
    texts = "\n".join(t for job in (bound, deny) for t in record["texts"][job["id"]])
    assert "Bravo sentinel operator note" not in texts
    _assert_reads_only(record["results"][bound["id"]][0], world, root, "A")
    assert _refused(record["results"][deny["id"]][0])
    # A recurring job in the same worker keeps the bridge.
    assert cron_scheduler.run_job(recurring)[0] is True
    agent = record["agents"][recurring["id"]]
    assert {kind for kind, *_ in bridged[len(dated_bridged):]} == {"heartbeat", "inject"}
    assert any(kind == "inject" and who is agent for kind, who, _ in bridged[len(dated_bridged):])


class _HeldCancel(threading.Event):
    """The scheduler's cancel or claim-loss signal, as run_job polls it. Once
    ``hold`` is set, run_job's own look at it (from the thread that made it,
    which calls run_job) waits for ``release``: the fire is signalled while
    run_job is provably still polling and has not acted on it. Any other
    thread reads it at once."""

    def __init__(self):
        super().__init__()
        self.poller = threading.current_thread()
        self.hold, self.release = threading.Event(), threading.Event()

    def is_set(self) -> bool:
        if threading.current_thread() is self.poller and self.hold.is_set():
            self.release.wait(60)
        return super().is_set()


def _waits_for_register_lock(thread: threading.Thread) -> bool:
    """Whether ``thread`` is in a dated admission, waiting at its register-lock line."""
    admission = inspect.unwrap(ow._dated_project_admission)
    lines, first = inspect.getsourcelines(admission)
    [line] = [first + i for i, text in enumerate(lines) if "with " in text and "lock(" in text]
    frame = sys._current_frames().get(thread.ident)
    while frame is not None:
        if frame.f_code is admission.__code__ and frame.f_lineno == line:
            return True
        frame = frame.f_back
    return False


@pytest.mark.parametrize("end", ["cancel", "claim_lost", "timeout"])
def test_point_11c_finding_2_fire_ending_while_admission_is_pending_refuses(
        world, root, runtime, monkeypatch, end):
    """Point 11c (finding 2 of rounds 1 and 2): a bound read waits for A's
    register lock, held by a read admitted earlier, while the fire ends. The
    scheduler's cancel and a lost fire claim are signalled while run_job is
    still polling, before it acts on them: once the lock is free and the
    proof is rechecked, the waiting read is refused and opens no board, and a
    later read in the run is refused before any proof. The inactivity timeout
    is run_job's own end of the fire. The read admitted before the end keeps
    its order and reads A."""
    a = world["A"]
    job = _create_job(a["slug"])
    monkeypatch.setattr(kanban_db, "REGISTER_LOCK_TIMEOUT_SECONDS", 60.0)
    if end == "timeout":
        monkeypatch.setenv("HERMES_CRON_TIMEOUT", "1")
    signal = _HeldCancel()
    cancel_event = (
        cron_scheduler._CombinedCancelEvent(signal, threading.Event()) if end == "claim_lost"
        else cron_scheduler._CombinedCancelEvent(threading.Event(), signal)
    )
    admitted, go, fire_ended = threading.Event(), threading.Event(), threading.Event()
    readers, results, projected, connects, proved, seen = [], {}, [], [], [], {}
    real_projection, real_proof = ow._project_steward_snapshot, ow._dated_binding_project_id
    spied = sqlite3.connect

    def projection(*args, **kwargs):
        projected.append(threading.current_thread())
        if len(projected) == 1:
            admitted.set()
            assert go.wait(60)
        return real_projection(*args, **kwargs)

    def proof(scope):
        proved.append(threading.current_thread())
        return real_proof(scope)

    def connect(database, *args, **kwargs):
        connects.append((threading.current_thread(), Path(str(database).split("?", 1)[0]).name))
        return spied(database, *args, **kwargs)

    def read():
        results[threading.current_thread()] = _snapshot(a["id"])

    def script(prompt):
        if end != "timeout":
            signal.hold.set()  # run_job's next look at the signal waits
        for _ in range(2):
            reader = threading.Thread(target=propagate_context_to_thread(read))
            readers.append(reader)
            reader.start()
            assert admitted.wait(30)
        deadline = time.monotonic() + 30
        while not _waits_for_register_lock(readers[1]) and time.monotonic() < deadline:
            time.sleep(0.01)
        seen["pending"] = _waits_for_register_lock(readers[1])
        if end != "timeout":
            signal.set()  # the scheduler's cancel, or the fire claim lost
            go.set()
            for reader in readers:
                reader.join(60)
            seen["open"] = not ow._dated_project_scope.get().ended.is_set()
            start = len(proved)
            seen["late"] = _snapshot(a["id"])
            seen["late_proofs"] = proved[start:]
            signal.release.set()
        fire_ended.wait(60)  # the provider hangs: the agent shows no activity
        yield from ()

    monkeypatch.setattr(ow, "_project_steward_snapshot", projection)
    monkeypatch.setattr(ow, "_dated_binding_project_id", proof)
    monkeypatch.setattr(sqlite3, "connect", connect)
    _install_agent(monkeypatch, {job["id"]: script})
    try:
        try:
            outcome = cron_scheduler.run_job(job, cancel_event=cancel_event)
        except Exception as exc:  # the scheduler may report the cancel by raising
            outcome = (False, str(exc))
    finally:
        signal.release.set()
        go.set()
        for reader in readers:
            reader.join(60)
        fire_ended.set()

    first, waiting = readers
    assert outcome[0] is False
    assert seen["pending"] is True
    _assert_reads_only(results[first], world, root, "A")
    assert _refused(results[waiting]), results[waiting]
    assert projected == [first]
    assert [name for thread, name in connects if thread is waiting and name == "kanban.db"] == []
    if end != "timeout":
        assert seen["open"] is True  # run_job had not ended the fire yet
        assert _refused(seen["late"]), seen["late"]
        assert seen["late_proofs"] == []


def _store_files(home: Path) -> set:
    """The registry, register, lock and board files, SQLite's side files included."""
    return {
        path.relative_to(home)
        for path in [*home.glob("projects.db*"), *(home / "kanban").rglob("*")]
        if path.is_file()
    }


@pytest.mark.parametrize("state", ["missing", "removing"])
def test_point_11a_finding_3_register_unreadable_or_not_live_before_the_fire_reads_no_project(
        world, root, runtime, opens, monkeypatch, state):
    """Point 11a (finding 3): the run-start proof and the admission read the
    live register only over a read-only connection. A missing register, or
    A's entry no longer live before the fire, gives the plain hint with no ID
    and a refusal: no board opened, no file created, no schema changed."""
    a = world["A"]
    job = _create_job(a["slug"])
    home, register = kanban_db.kanban_home(), kanban_db.register_db_path()
    if state == "missing":
        aside = root / "register-aside"
        aside.mkdir()
        for path in register.parent.glob(register.name + "*"):
            path.rename(aside / path.name)
    else:
        _set_lifecycle(a["board"], "removing")
    stores = [path for path in (register, home / "projects.db") if path.exists()]
    schemas = {path: _schema_rows(path) for path in stores}
    before = _store_files(home)
    raw: list = []
    spied = sqlite3.connect

    def connect(database, *args, **kwargs):
        raw.append(str(database))
        return spied(database, *args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", connect)
    del opens[:]
    record = _install_agent(monkeypatch, {job["id"]: _calls(a["id"])})
    assert cron_scheduler.run_job(job)[0] is True

    hint = record["ephemeral"][job["id"]]
    assert DENY_HINT in hint and BOUND_HINT not in hint and a["id"] not in hint
    assert _refused(record["results"][job["id"]][0])
    boards = {_board_db(root, p["board"]).resolve() for p in world.values()}
    assert boards.isdisjoint(_boards_opened(opens))
    assert _store_files(home) == before
    assert {path: _schema_rows(path) for path in stores} == schemas
    assert register.exists() is (state == "removing")
    assert [db for db in raw if register.name in db and "mode=ro" not in db] == []


def test_point_11b_finding_4_binding_proof_fetches_only_the_saved_projects_receipts(
        world, root, runtime, monkeypatch):
    """Point 11b (finding 4): the run-start proof and the admission recheck
    fetch only the candidate's own receipts, by their stored Project
    association, through the one receipt validator: no row of B is read at
    start or at recheck. The ordinary receipt readers are unchanged."""
    a, b = world["A"], world["B"]
    job = _create_job(a["slug"])
    fetched, proofs, validated = [], [], []
    proving = threading.local()
    real_store, real_proof = ow._dated_store, ow._dated_binding_project_id
    real_decode = ow.decode_committed_owner_receipt

    @contextlib.contextmanager
    def store(path):
        with real_store(path) as conn:

            def factory(cursor, row):
                if getattr(proving, "on", False):
                    fetched.append(repr(row))
                return sqlite3.Row(cursor, row)

            conn.row_factory = factory
            yield conn

    def proof(scope):
        proofs.append(scope.project_id)
        proving.on = True
        try:
            return real_proof(scope)
        finally:
            proving.on = False

    def decode(result_json, operation):
        validated.append(operation)
        return real_decode(result_json, operation)

    monkeypatch.setattr(ow, "_dated_store", store)
    monkeypatch.setattr(ow, "_dated_binding_project_id", proof)
    monkeypatch.setattr(ow, "decode_committed_owner_receipt", decode)
    record = _install_agent(monkeypatch, {job["id"]: _calls(a["id"])})
    assert cron_scheduler.run_job(job)[0] is True

    _assert_reads_only(record["results"][job["id"]][0], world, root, "A")
    assert proofs == [None, a["id"]]  # at start, then at the recheck
    assert validated and fetched
    _no_trace("\n".join(fetched), b)
    # The ordinary receipt reader still proves each owned Project.
    with contextlib.closing(ow._open_read_only_sqlite(root / "projects.db", label="projects.db")) as conn:
        assert [ow._receipt_owns_project(conn, CTX, p["id"]) for p in (a, b)] == [True, True]


def test_point_11a_finding_4_job_without_admitted_snapshot_does_no_binding_lookup(
        world, root, runtime, monkeypatch):
    """Point 11a (finding 4): effective tool admission is checked before any
    binding lookup. A dated job whose tools do not admit
    project_steward_snapshot runs no proof, yet keeps the deny-all marker: a
    snapshot dispatched inside the run is refused."""
    a = world["A"]
    job = _create_job(a["slug"], toolsets=("web",))
    proofs, seen = [], {}
    real_proof = ow._dated_binding_project_id
    monkeypatch.setattr(ow, "_dated_binding_project_id", lambda scope: proofs.append(scope) or real_proof(scope))

    def script(prompt):
        seen["scope"] = ow._dated_project_scope.get()
        seen["read"] = _snapshot(a["id"])
        yield from ()

    record = _install_agent(monkeypatch, {job["id"]: script})
    assert cron_scheduler.run_job(job)[0] is True

    assert proofs == []
    assert seen["scope"] is not None and seen["scope"].project_id is None
    assert _refused(seen["read"])
    assert record["agents"][job["id"]]._dated_report is True


def test_point_11a_finding_1_marker_walk_input_cases():
    """Point 11a (finding 1), the marker walk's input cases: only the exact
    marker, on the agent or an ancestor reached through live weak references,
    keeps a beat off the worker's board. A cycle ends the walk, a parent
    reference that is not a weak reference is not followed, and a marker read
    that raises fails closed."""
    from agent.activity_tracking import _in_dated_report

    report = _Worker()
    report._dated_report = True
    child = _Worker(report)
    assert _in_dated_report(_Worker(child)) is True
    for value in (False, None, 0, 1, "", "yes"):
        report._dated_report = value
        assert _in_dated_report(_Worker(report)) is False, value
    report._dated_report = True
    first, second = _Worker(), _Worker()
    first._delegate_parent_ref, second._delegate_parent_ref = weakref.ref(second), weakref.ref(first)
    assert _in_dated_report(first) is False
    stand_in = _Worker()
    stand_in._delegate_parent_ref = lambda: report
    assert _in_dated_report(stand_in) is False
    assert _in_dated_report(None) is False

    class _Unreadable(_Worker):
        @property
        def _dated_report(self):
            raise RuntimeError("unreadable marker")

    unreadable = _Unreadable()
    assert _in_dated_report(_Worker(unreadable)) is True
    # Residual risk, pinned: a child whose dated report was already collected.
    gone = _Worker()
    gone._dated_report = True
    orphan = _Worker(gone)
    del gone
    gc.collect()
    assert _in_dated_report(orphan) is False


# --------------------------------------------------------------------------
# Review round 2 rework: findings 1 to 4 and the owner's stop nudge.
# --------------------------------------------------------------------------


def _claim(project: dict, title: str) -> tuple:
    """A card claimed on the project's board: its ID and its open run's ID."""
    with kanban_db.connect(board=project["board"]) as conn:
        task_id = kanban_db.create_task(
            conn, title=title, assignee=PLANNER, project_id=project["id"],
        )
        task = kanban_db.claim_task(conn, task_id)
    assert task is not None and task.current_run_id is not None
    return task_id, task.current_run_id


def _pin_worker(world: dict, root: Path, monkeypatch, task_id: str, run_id: int) -> None:
    """The exact environment the dispatcher gives a worker of B's board: the
    board pinned, the task and its run set, and a profile home under the root."""
    board = world["B"]["board"]
    profile_home = root / "profiles" / PLANNER
    if not profile_home.exists():
        profile_home.mkdir(parents=True)
        with projects_db.connect_closing(profile_home / "projects.db"):
            pass
    for name, value in {
        "HERMES_KANBAN_DB": str(kanban_db.kanban_db_path(board=board)),
        "HERMES_KANBAN_WORKSPACES_ROOT": str(kanban_db.workspaces_root(board=board)),
        "HERMES_KANBAN_BOARD": board,
        "HERMES_HOME": str(profile_home),
        "HERMES_PROFILE": PLANNER,
        "HERMES_KANBAN_TASK": task_id,
        "HERMES_KANBAN_RUN_ID": str(run_id),
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("HERMES_KANBAN_STOP_NUDGE", raising=False)


def _run_state(project: dict, task_id: str, run_id: int) -> tuple:
    """The run's end and outcome, and its card's status and current run."""
    with kanban_db.connect(board=project["board"]) as conn:
        run, task = kanban_db.get_run(conn, run_id), kanban_db.get_task(conn, task_id)
    return run.ended_at, run.outcome, task.status, task.current_run_id


def test_round_2_finding_1_dated_budget_exit_leaves_the_worker_run_open(
        world, root, runtime, opens, monkeypatch):
    """Points 5, 6 and 11a (finding 1, blocking), under the exact dispatcher
    worker environment pinned to B with a valid open run: a bound and a
    deny-all dated report that run out of turns record nothing, so B's board
    stays unopened and the worker's run stays open. Controls: the outer
    worker's own budget exit, and a recurring job's in the same worker, still
    record timed_out."""
    a, b = world["A"], world["B"]
    bound, deny = _create_job(a["slug"]), _create_job(None)
    recurring = _create_job(a["slug"], schedule="every 1h")
    task_id, run_id = _claim(b, "Bravo sentinel worker")
    other_id, other_run = _claim(b, "Bravo sentinel second worker")
    _pin_worker(world, root, monkeypatch, task_id, run_id)
    record = _install_agent(monkeypatch, {
        j["id"]: _calls(a["id"], a["id"]) for j in (bound, deny, recurring)
    })
    del opens[:]
    for job in (bound, deny):
        # Two turns, both spent on a read: the budget runs out with no final answer.
        outcome = cron_scheduler.run_job(dict(job, max_turns=2))
        assert record["agents"][job["id"]].max_iterations == 2
        assert str(outcome[2]).startswith("I reached the maximum iterations (2)"), outcome
    dated_opens = list(opens)

    _assert_reads_only(record["results"][bound["id"]][0], world, root, "A")
    assert _refused(record["results"][deny["id"]][0])
    assert _board_db(root, b["board"]).resolve() not in _boards_opened(dated_opens)
    assert _run_state(b, task_id, run_id) == (None, None, "running", run_id)
    # The outer worker's own budget exit records timed_out on its run, as before.
    outer = SimpleNamespace(
        max_iterations=1, iteration_budget=SimpleNamespace(remaining=0), quiet_mode=True,
        _emit_status=lambda *_a: None, _safe_print=lambda *_a: None,
        _handle_max_iterations=lambda messages, count: "outer summary",
    )
    assert turn_finalizer._resolve_budget_fallback(
        outer, final_response=None, api_call_count=1, interrupted=False, failed=False,
        messages=[], _turn_exit_reason="unknown", _pending_verification_response=None,
        _pending_verification_response_previewed=False, logger=logging.getLogger(__name__),
    ) == ("outer summary", "max_iterations_reached(1/1)", False)
    ended_at, ended_as, *_ = _run_state(b, task_id, run_id)
    assert ended_at is not None and ended_as == "timed_out"
    # So does a recurring job's, run in the same worker on its own run.
    monkeypatch.setenv("HERMES_KANBAN_TASK", other_id)
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(other_run))
    cron_scheduler.run_job(dict(recurring, max_turns=2))
    ended_at, ended_as, *_ = _run_state(b, other_id, other_run)
    assert ended_at is not None and ended_as == "timed_out"


class _Gated(_Worker):
    """An agent as the stop gates see it: its status line, and nothing streamed."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.statuses: list = []

    def _emit_status(self, text):
        self.statuses.append(text)

    def _interim_content_was_streamed(self, text):
        return False


def _stop(agent) -> tuple:
    """One plain-text stop through the real stop gates: the verdict and the rows added."""
    messages: list = []
    verdict = turn_stop_gates.apply_stop_gates(
        agent, {"role": "assistant", "content": "done"}, final_response="done",
        messages=messages, conversation_history=None, pending_verification_response=None,
        pending_verification_response_previewed=False,
    )
    return verdict, messages


def test_round_2_stop_nudge_dated_report_gets_no_kanban_nudge(
        world, root, runtime, opens, monkeypatch, caplog):
    """Points 5, 6 and 11a (the owner's stop-nudge item), under the exact
    dispatcher worker environment pinned to B: a bound and a deny-all dated
    report that stop with plain text get no kanban stop nudge, nothing the
    model sees names the worker's task, and the worker's board stays
    unopened; a dated report's delegated child is not nudged either.
    Controls: a recurring job in the same worker, and the outer worker, are
    nudged exactly as before."""
    a, b = world["A"], world["B"]
    bound, deny = _create_job(a["slug"]), _create_job(None)
    recurring = _create_job(a["slug"], schedule="every 1h")
    task_id, run_id = _claim(b, "Bravo sentinel worker")
    _pin_worker(world, root, monkeypatch, task_id, run_id)
    nudge = build_kanban_stop_nudge(messages=[], attempts=0)
    assert nudge and task_id in nudge
    record = _install_agent(monkeypatch, {j["id"]: _calls(a["id"]) for j in (bound, deny, recurring)})
    caplog.set_level(logging.INFO, logger="agent.conversation_loop")
    del opens[:]
    assert cron_scheduler.run_job(bound)[0] is True
    assert cron_scheduler.run_job(deny)[0] is True

    for job in (bound, deny):
        texts = "\n".join(record["texts"][job["id"]])
        assert task_id not in texts and "You are a Hermes kanban worker" not in texts
        assert getattr(record["agents"][job["id"]], "_kanban_stop_nudges", 0) == 0
    assert "kanban stop-loop nudge" not in caplog.text
    assert _board_db(root, b["board"]).resolve() not in _boards_opened(opens)
    _assert_reads_only(record["results"][bound["id"]][0], world, root, "A")
    assert _refused(record["results"][deny["id"]][0])
    # A recurring job in the same worker is nudged as before.
    assert cron_scheduler.run_job(recurring)[0] is True
    assert record["agents"][recurring["id"]]._kanban_stop_nudges == 2
    assert nudge in record["texts"][recurring["id"]]
    assert f"kanban stop-loop nudge issued (attempt 1) task={task_id}" in caplog.text
    # The outer worker too; a dated report and its delegated child are not.
    outer = _Gated()
    verdict, messages = _stop(outer)
    assert verdict.continue_turn is True and messages[-1]["content"] == nudge
    assert outer._kanban_stop_nudges == 1 and len(outer.statuses) == 1
    report = _Gated()
    report._dated_report = True
    for agent in (report, _Gated(report)):
        verdict, messages = _stop(agent)
        assert (verdict.continue_turn, verdict.final_response) == (False, "done")
        assert (messages, agent.statuses, getattr(agent, "_kanban_stop_nudges", 0)) == ([], [], 0)


def test_round_2_exact_worker_environment_keeps_a_dated_report_off_the_worker(
        world, root, runtime, opens, monkeypatch, caplog):
    """Points 5, 6, 11a and 11b, under the exact environment the dispatcher
    gives a worker of B's board (the board pinned, its task and open run set,
    a profile home under the root): a bound dated report reaches only A and a
    deny-all one no Project, through the root registry alone; the bound one's
    stop gate and the deny-all one's budget exit never touch B's board or the
    worker's task. An ordinary client in the same environment reaches every
    board and the root registry."""
    a, b = world["A"], world["B"]
    bound, deny = _create_job(a["slug"]), _create_job(None)
    task_id, run_id = _claim(b, "Bravo sentinel worker")
    _pin_worker(world, root, monkeypatch, task_id, run_id)
    record = _install_agent(monkeypatch, {
        bound["id"]: _calls(a["id"], b["id"]),  # then a plain-text stop, through the stop gates
        deny["id"]: _calls(a["id"], a["id"]),  # two turns, both reads: the budget runs out
    })
    caplog.set_level(logging.INFO, logger="agent.conversation_loop")
    del opens[:]
    assert cron_scheduler.run_job(bound)[0] is True
    outcome = cron_scheduler.run_job(dict(deny, max_turns=2))
    dated_opens = list(opens)

    assert str(outcome[2]).startswith("I reached the maximum iterations (2)"), outcome
    read_a, read_b = record["results"][bound["id"]]
    _assert_reads_only(read_a, world, root, "A")
    assert _refused(read_b) and _refused(record["results"][deny["id"]][0])
    assert _boards_opened(dated_opens) == [_board_db(root, a["board"]).resolve()]
    assert set(_registries_opened(dated_opens)) == {(root / "projects.db").resolve()}
    assert _rows(root / "profiles" / PLANNER / "projects.db", "SELECT id FROM projects") == []
    for job in (bound, deny):
        assert task_id not in "\n".join(record["texts"][job["id"]])
    assert "kanban stop-loop nudge" not in caplog.text
    assert _run_state(b, task_id, run_id) == (None, None, "running", run_id)
    # An ordinary client in the same environment reaches every board and the root registry.
    del opens[:]
    _assert_reads_only(_snapshot(b["id"]), world, root, "B")
    _assert_reads_only(_snapshot(a["id"]), world, root, "A")
    assert set(_boards_opened(opens)) == {_board_db(root, p["board"]).resolve() for p in world.values()}
    assert set(_registries_opened(opens)) == {(root / "projects.db").resolve()}


def _side_files(path: Path) -> list:
    """The SQLite side files present beside a store."""
    return [suffix for suffix in ("-wal", "-shm", "-journal") if Path(f"{path}{suffix}").exists()]


def _close_normally(*paths: Path) -> None:
    """Leave each store as its last read-write connection leaves it: no side file."""
    for path in paths:
        with contextlib.closing(sqlite3.connect(path)) as conn:
            conn.execute("SELECT 1 FROM sqlite_master").fetchall()
        assert _side_files(path) == [], path


def _side_sizes(*paths: Path) -> dict:
    """Each store's side files with their sizes."""
    return {
        (path.name, suffix): Path(f"{path}{suffix}").stat().st_size
        for path in paths for suffix in _side_files(path)
    }


@pytest.mark.parametrize("idle", ["closed", "reader_leftovers", "own_modes"])
def test_round_2_finding_3_dated_proof_creates_no_file_on_closed_stores(
        world, root, runtime, opens, monkeypatch, idle):
    """Points 5, 6 and 11a (finding 3; finding 4720, an idle WAL store through
    the scheduler): with the registry, the register and A's board each an
    idle WAL store, closed normally or beside the empty -wal and the -shm an
    ordinary reader left, or closed normally in their own journal modes (the
    registry a rollback store), neither the run-start proof of a dated job
    nor its bound read creates or removes a file or changes a side file, and
    the bound read reads A. An ordinary snapshot of A keeps its own behavior:
    on closed stores it creates each WAL store's -wal and -shm."""
    a = world["A"]
    quiet, bound = _create_job(a["slug"]), _create_job(a["slug"])
    home = kanban_db.kanban_home()
    stores = (home / "projects.db", kanban_db.register_db_path(), _board_db(root, a["board"]))
    record = _install_agent(monkeypatch, {quiet["id"]: _calls(), bound["id"]: _calls(a["id"])})
    runs: dict = {}
    modes = []
    for path in stores:
        with contextlib.closing(sqlite3.connect(path)) as conn:
            if idle != "own_modes":  # as the reviewer's check: every store a WAL store
                assert conn.execute("PRAGMA journal_mode=wal").fetchone() == ("wal",)
            modes.append(conn.execute("PRAGMA journal_mode").fetchone()[0])
    assert modes[1] == "wal"  # the register is a WAL store in its own mode too

    def created(name, run) -> set:
        _close_normally(*stores)
        if idle == "reader_leftovers":
            for path in stores:
                _rows(path, "SELECT count(*) FROM sqlite_master")
        before, sides = _store_files(home), _side_sizes(*stores)
        runs[name] = run()
        after = _store_files(home)
        if name != "ordinary":
            assert before - after == set() and _side_sizes(*stores) == sides, name
        return {str(path) for path in after - before}

    assert created("quiet", lambda: cron_scheduler.run_job(quiet)) == set()
    hint = record["ephemeral"][quiet["id"]]
    assert BOUND_HINT in hint and a["id"] in hint
    assert created("bound", lambda: cron_scheduler.run_job(bound)) == set()
    ordinary = created("ordinary", lambda: _snapshot(a["id"]))
    assert runs["quiet"][0] is True and runs["bound"][0] is True
    _assert_reads_only(record["results"][bound["id"]][0], world, root)
    _assert_reads_only(runs["ordinary"], world, root)
    wal = [  # an ordinary snapshot reads the registry and the board, not the register
        str(path.relative_to(home)) for path, mode in zip(stores, modes)
        if mode == "wal" and path != stores[1] and idle != "reader_leftovers"
    ]
    assert len(wal) == {"closed": 2, "reader_leftovers": 0}.get(idle, len(wal))
    assert ordinary == {f"{name}{suffix}" for name in wal for suffix in ("-wal", "-shm")}


@pytest.mark.parametrize("where", ["run_start", "admission", "snapshot"])
def test_finding_4720_writer_closing_after_the_check_creates_no_file(
        world, root, runtime, opens, monkeypatch, where):
    """Points 5 and 11a (finding 4720, the normal writer-close ordering through
    the scheduler): a writer holds a WAL store open with its change still in
    the -wal (the register at the run-start proof or at the bound read's
    proof, A's board at the bound read itself) and closes normally
    right after the dated reader has looked at the store's files. The dated
    read is refused before any open (no board opens), and the dated run
    creates no file: once the writer's own close removed its -wal and -shm,
    the store files are those there were before it opened. A later dated run
    reads A and creates no file."""
    a = world["A"]
    first, second = _create_job(a["slug"]), _create_job(a["slug"])
    home = kanban_db.kanban_home()
    stores = (home / "projects.db", kanban_db.register_db_path(), _board_db(root, a["board"]))
    path = stores[2] if where == "snapshot" else stores[1]
    with contextlib.closing(sqlite3.connect(path)) as conn:  # the register already is
        assert conn.execute("PRAGMA journal_mode=wal").fetchone() == ("wal",)
    _close_normally(*stores)
    before = _store_files(home)
    writer = sqlite3.connect(path, check_same_thread=False)
    written: list = []
    looked: list = []
    real_side_files = ow._sqlite_side_files

    def side_files(store):
        found = real_side_files(store)
        if Path(store) == path and written and not looked:
            looked.append(sorted(found))
            writer.close()  # the last writer closes: its -wal and -shm go
        return found

    def write():
        writer.execute("PRAGMA wal_autocheckpoint=0")
        version = writer.execute("PRAGMA user_version").fetchone()[0]
        with writer:
            writer.execute(f"PRAGMA user_version = {int(version)}")
        assert Path(f"{path}-wal").stat().st_size > 0  # the change is in the -wal only
        written.append(path)

    def script(prompt):
        if where != "run_start":
            write()
        yield _call(a["id"])

    monkeypatch.setattr(ow, "_sqlite_side_files", side_files)
    record = _install_agent(monkeypatch, {first["id"]: script, second["id"]: _calls(a["id"])})
    try:
        if where == "run_start":
            write()
        del opens[:]
        assert cron_scheduler.run_job(first)[0] is True
    finally:
        writer.close()

    assert looked == [["-shm", "-wal"]]
    hint = record["ephemeral"][first["id"]]
    if where == "run_start":
        assert DENY_HINT in hint and a["id"] not in hint
    else:
        assert BOUND_HINT in hint and a["id"] in hint
    assert _refused(record["results"][first["id"]][0])
    assert _boards_opened(opens) == []
    assert _store_files(home) == before and _side_sizes(*stores) == {}
    assert cron_scheduler.run_job(second)[0] is True
    assert _store_files(home) == before and _side_sizes(*stores) == {}
    _assert_reads_only(record["results"][second["id"]][0], world, root)


def test_finding_4720_sqlite_file_facts_on_this_machine(tmp_path):
    """Point 11a (finding 4720), the SQLite behavior the dated reader rests
    on, proved on a WAL store here: a read-only reader of a closed store
    creates a -wal and a -shm and leaves them (an empty -wal); an immutable
    reader creates nothing and reads every commit, beside those leftovers
    too; while a writer's change is in the -wal the main file alone is stale,
    so a -wal with content is refused rather than read immutable; the last
    writer's close removes both side files."""
    path = tmp_path / "s.db"
    with contextlib.closing(sqlite3.connect(path)) as conn:
        assert conn.execute("PRAGMA journal_mode=wal").fetchone() == ("wal",)
        conn.execute("CREATE TABLE t (v)")
        conn.execute("INSERT INTO t VALUES ('one')")
        conn.commit()
    assert _side_files(path) == []

    def read(query):
        with contextlib.closing(sqlite3.connect(path.resolve().as_uri() + query, uri=True)) as conn:
            return [row[0] for row in conn.execute("SELECT v FROM t")]

    assert read("?mode=ro&immutable=1") == ["one"] and _side_files(path) == []
    assert read("?mode=ro") == ["one"] and _side_files(path) == ["-wal", "-shm"]
    assert Path(f"{path}-wal").stat().st_size == 0
    assert read("?mode=ro&immutable=1") == ["one"] and _side_sizes(path) == {
        ("s.db", "-wal"): 0, ("s.db", "-shm"): 32768,
    }
    writer = sqlite3.connect(path)
    try:
        writer.execute("PRAGMA wal_autocheckpoint=0")
        with writer:
            writer.execute("INSERT INTO t VALUES ('two')")
        assert Path(f"{path}-wal").stat().st_size > 0
        assert read("?mode=ro&immutable=1") == ["one"]  # the main file alone is stale
        assert read("?mode=ro") == ["one", "two"]
    finally:
        writer.close()
    assert _side_files(path) == []
    assert read("?mode=ro&immutable=1") == ["one", "two"] and _side_files(path) == []


@pytest.mark.parametrize("absent", ["lock_file", "lock_directory"])
def test_round_2_finding_3_missing_register_lock_refuses_and_creates_nothing(
        world, root, runtime, opens, monkeypatch, absent):
    """Points 5 and 11a (finding 3): a bound read whose register lock file,
    or the lock directory itself, is missing is refused without creating
    either and without opening a board; the run still got its bound hint,
    and an ordinary snapshot still reads A."""
    a = world["A"]
    job = _create_job(a["slug"])
    home = kanban_db.kanban_home()
    lock = kanban_db.register_lock_path(a["board"])
    lock = lock.with_name(lock.name + ".init.lock")
    assert lock.is_file()
    moved = lock if absent == "lock_file" else lock.parent
    aside = root / "locks-aside"
    aside.mkdir()
    moved.rename(aside / moved.name)
    before = _store_files(home)
    record = _install_agent(monkeypatch, {job["id"]: _calls(a["id"])})
    del opens[:]
    assert cron_scheduler.run_job(job)[0] is True

    hint = record["ephemeral"][job["id"]]
    assert BOUND_HINT in hint and a["id"] in hint
    assert _refused(record["results"][job["id"]][0])
    assert _boards_opened(opens) == []
    assert _store_files(home) == before and not moved.exists()
    _assert_reads_only(_snapshot(a["id"]), world, root)


def test_round_2_finding_3_live_register_read_through_an_open_writer(
        world, root, runtime, opens, monkeypatch):
    """Points 5 and 11a (finding 3, live-read ordering; finding 4720): while a
    writer holds the register open with A marked removing still in the WAL,
    the dated read is refused before the register is opened, never answered
    from the stale main file (which still says live). Once the writer's
    normal close has moved its change into the main file, the read follows
    it: A removing is refused, A marked live again reads A. No board opens
    for a refused read, and the run creates no file."""
    a = world["A"]
    job = _create_job(a["slug"])
    home = kanban_db.kanban_home()
    register = kanban_db.register_db_path()
    _close_normally(home / "projects.db", register, _board_db(root, a["board"]))
    before = _store_files(home)
    writer = sqlite3.connect(register, check_same_thread=False)
    windows: dict = {}

    def mark(conn, lifecycle):
        with conn:
            conn.execute(
                "UPDATE board_register SET lifecycle = ? WHERE board_name = ?", (lifecycle, a["board"]),
            )

    def script(prompt):
        mark(writer, "removing")  # the writer's change stays in the WAL
        stale = sqlite3.connect(register.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
        try:
            windows["stale"] = stale.execute(
                "SELECT lifecycle FROM board_register WHERE board_name = ?", (a["board"],),
            ).fetchall()
        finally:
            stale.close()
        windows["held"] = _side_files(register)
        start = len(opens)
        yield _call(a["id"])
        windows["in_wal"] = opens[start:]
        writer.close()  # the last writer's close checkpoints and removes -wal and -shm
        start = len(opens)
        yield _call(a["id"])
        windows["removing"] = opens[start:]
        with contextlib.closing(sqlite3.connect(register)) as conn:
            mark(conn, "live")
        yield _call(a["id"])

    try:
        writer.execute("PRAGMA wal_autocheckpoint=0")
        record = _install_agent(monkeypatch, {job["id"]: script})
        del opens[:]
        assert cron_scheduler.run_job(job)[0] is True
    finally:
        writer.close()

    in_wal, removed, live = record["results"][job["id"]]
    assert windows["stale"] == [("live",)]  # the main file alone is stale
    assert windows["held"] == ["-wal", "-shm"]
    assert _refused(in_wal), in_wal
    assert [path for _, path in windows["in_wal"] if path == register.resolve()] == []
    assert _refused(removed), removed
    assert _boards_opened(windows["in_wal"]) == _boards_opened(windows["removing"]) == []
    assert _store_files(home) == before
    _assert_reads_only(live, world, root)


@pytest.mark.parametrize("store, mode, present, proved", [
    ("register", "wal", ["-wal", "-shm"], True),
    ("register", "wal", ["-wal"], False),
    ("register", "wal", ["-shm"], True),
    ("register", "wal", ["-journal"], False),
    ("registry", "wal", ["-wal", "-shm"], True),
    ("registry", "wal", ["-wal"], False),
    ("registry", "delete", ["-wal"], False),
    ("registry", "delete", ["-shm"], True),
    ("registry", "delete", ["-journal"], False),
])
def test_round_2_finding_3_store_side_files_decide_the_proof(
        world, root, runtime, opens, monkeypatch, store, mode, present, proved):
    """Points 5, 11a and 11b (finding 3; finding 4720), the file-set check of
    a normally closed store, in the store's own journal mode (set here, so
    the SQLite build does not decide it): a store whose every commit is in
    its main file, beside the empty -wal and the -shm an earlier reader left
    or a lone -shm (which an immutable read never opens), is read and
    reaches A. A -wal with content, which may hold commits the main file
    lacks, and any -journal are refused before the store is opened, so the
    run gets the plain hint and its read is refused, opening no board. The
    store's side files are unchanged either way."""
    a = world["A"]
    job = _create_job(a["slug"])
    path = kanban_db.register_db_path() if store == "register" else root / "projects.db"
    with contextlib.closing(sqlite3.connect(path)) as conn:
        assert conn.execute(f"PRAGMA journal_mode={mode}").fetchone() == (mode,)
    _close_normally(path)
    if present == ["-wal", "-shm"]:
        _rows(path, "SELECT count(*) FROM sqlite_master")  # a read-only reader leaves -wal and -shm
    else:
        Path(f"{path}{present[0]}").write_bytes(bytes(32))  # a zero-filled leftover: SQLite sees it
    assert _side_files(path) == present
    record = _install_agent(monkeypatch, {job["id"]: _calls(a["id"])})
    del opens[:]
    assert cron_scheduler.run_job(job)[0] is True

    assert _side_files(path) == present
    hint, read = record["ephemeral"][job["id"]], record["results"][job["id"]][0]
    if proved:
        assert BOUND_HINT in hint and a["id"] in hint
        _assert_reads_only(read, world, root)
    else:
        assert DENY_HINT in hint and a["id"] not in hint
        assert _refused(read), read
        assert _boards_opened(opens) == []


def test_round_2_finding_3_dated_store_input_cases(world, root, tmp_path):
    """Point 11a (finding 3; finding 4720), the dated reader's input cases: a
    missing store, and a path with a NUL, raise and create nothing; a -wal
    appearing, or the main file changing, while a closed store is read
    raises, while a -journal appearing does not (finding 4731: its writer
    waits for the read's lock); a write through the reader fails and changes
    nothing; an unchanged closed store is read and left with no side file,
    while an empty -wal without its -shm (finding 4731) and a -wal with
    content raise before any open. A
    rollback store: a -wal appearing while it is read raises; a hot journal
    raises before any open; an empty store (a read SQLite refuses) raises;
    a store under a multibyte name is read; none creates a file."""
    path = kanban_db.register_db_path()
    _close_normally(path)
    absent = tmp_path / "absent.db"
    with pytest.raises(OSError):
        with ow._dated_store(absent):
            pass
    assert not absent.exists() and _side_files(absent) == []
    with pytest.raises(ValueError):
        with ow._dated_store(Path(f"{path}\0")):
            pass
    with ow._dated_store(path) as conn:
        with pytest.raises(sqlite3.Error):
            conn.execute("CREATE TABLE written (v)")
    assert _side_files(path) == []
    Path(f"{path}-wal").write_bytes(b"")  # an empty -wal without its -shm (finding 4731: refused)
    with pytest.raises(OSError):
        with ow._dated_store(path):
            pass
    assert _side_sizes(path) == {(path.name, "-wal"): 0}
    Path(f"{path}-wal").write_bytes(bytes(32))  # a -wal with content
    opened: list = []
    real_connect = sqlite3.connect
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sqlite3, "connect", lambda *args, **kwargs: opened.append(args) or real_connect(*args, **kwargs))
        with pytest.raises(OSError):
            with ow._dated_store(path):
                pass
    assert opened == [] and _side_sizes(path) == {(path.name, "-wal"): 32}
    Path(f"{path}-wal").unlink()
    with ow._dated_store(path) as conn:  # finding 4731: a rollback writer waits for the read's lock
        conn.execute("SELECT 1 FROM board_register").fetchall()
        Path(f"{path}-journal").write_bytes(b"")  # a rollback writer starts
    Path(f"{path}-journal").unlink()
    with pytest.raises(OSError):
        with ow._dated_store(path):
            os.utime(path, ns=(1, 1))  # the main file is rewritten
    with ow._dated_store(path) as conn:
        names = {row["board_name"] for row in conn.execute("SELECT board_name FROM board_register")}
    assert {p["board"] for p in world.values()} <= names
    assert _side_files(path) == []
    stores = tmp_path / "stores"
    stores.mkdir()
    rollback, empty = stores / "rollback.db", stores / "empty.db"
    with contextlib.closing(sqlite3.connect(rollback)) as conn:
        assert conn.execute("PRAGMA journal_mode=delete").fetchone() == ("delete",)
        conn.execute("CREATE TABLE t (v)")
        conn.commit()
    with pytest.raises(OSError):
        with ow._dated_store(rollback) as conn:
            conn.execute("SELECT v FROM t").fetchall()
            Path(f"{rollback}-wal").write_bytes(b"")  # a writer turns it to WAL
    Path(f"{rollback}-wal").unlink()
    multibyte = stores / "Prüfung-数据.db"
    shutil.copyfile(rollback, multibyte)
    with ow._dated_store(multibyte) as conn:
        assert conn.execute("SELECT count(*) FROM t").fetchone()[0] == 0
    Path(f"{rollback}-journal").write_bytes(b"\xd9\xd5\x05\xf9\x20\xa1\x63\xd7" + bytes(504))
    empty.write_bytes(b"")
    with pytest.raises(OSError):
        with ow._dated_store(rollback):
            pass
    with pytest.raises(sqlite3.Error):
        with ow._dated_store(empty) as conn:
            conn.execute("SELECT v FROM t").fetchall()
    assert (_side_files(rollback), _side_files(empty)) == (["-journal"], [])
    assert sorted(p.name for p in stores.iterdir()) == [
        "Prüfung-数据.db", "empty.db", "rollback.db", "rollback.db-journal",
    ]


@pytest.mark.parametrize("timeout", [0, -1.0])
def test_round_2_finding_3_register_lock_timeout_input_cases(world, root, runtime, monkeypatch, timeout):
    """Point 11a (finding 3), the lock's input cases: a zero or negative lock
    timeout still takes a free lock once (A is read), and refuses at once
    while a lifecycle transition holds the lock."""
    a = world["A"]
    job = _create_job(a["slug"])
    monkeypatch.setattr(kanban_db, "REGISTER_LOCK_TIMEOUT_SECONDS", timeout)
    agent = SimpleNamespace(valid_tool_names={"project_steward_snapshot"})
    scope = ow.resolve_dated_project_scope(job, agent)
    _assert_reads_only(ow.run_in_dated_project_scope(scope, _snapshot, a["id"]), world, root)
    held, release = threading.Event(), threading.Event()

    def transition():
        with kanban_db.board_register_lock(a["board"], timeout_seconds=5):
            held.set()
            release.wait(30)

    worker = threading.Thread(target=transition)
    worker.start()
    try:
        assert held.wait(10)
        scope = ow.resolve_dated_project_scope(job, agent)
        started = time.monotonic()
        assert _refused(ow.run_in_dated_project_scope(scope, _snapshot, a["id"]))
        assert time.monotonic() - started < 2
    finally:
        release.set()
        worker.join(30)


def test_round_2_finding_2_open_check_input_cases(world, root, runtime, monkeypatch):
    """Point 11c (finding 2), the open check's input cases: with no signal,
    or an unset one, a bound read is admitted and its proof rechecked; a set
    cancel, a lost claim, and a signal whose read raises refuse the read
    before any proof is rechecked."""
    a = world["A"]
    job = _create_job(a["slug"])
    agent = SimpleNamespace(valid_tool_names={"project_steward_snapshot"})
    proofs: list = []
    real_proof = ow._dated_binding_project_id
    monkeypatch.setattr(
        ow, "_dated_binding_project_id", lambda scope: proofs.append(scope.project_id) or real_proof(scope),
    )

    class _Unreadable:
        def is_set(self):
            raise RuntimeError("unreadable signal")

    raised = threading.Event()
    raised.set()
    signals = {
        "none": None, "unset": threading.Event(), "cancelled": raised,
        "claim_lost": cron_scheduler._CombinedCancelEvent(raised, None),
        "unreadable": _Unreadable(),
    }
    for name, signal in signals.items():
        scope = ow.resolve_dated_project_scope(job, agent, signal)
        assert scope.project_id == a["id"], name  # the run-start proof is unchanged
        del proofs[:]
        raw = ow.run_in_dated_project_scope(scope, _snapshot, a["id"])
        if name in ("none", "unset"):
            _assert_reads_only(raw, world, root)
            assert proofs == [a["id"]], name
        else:
            assert _refused(raw) and proofs == [], name


def _helpers_left() -> list:
    """This process's child processes: a dated reader's lock helper must not outlive its read."""
    return psutil.Process().children(recursive=True)


@pytest.mark.parametrize("mode", ["delete", "wal"])
def test_finding_4731_points_5_11a_concurrent_commit_through_the_scheduler(
        world, root, runtime, monkeypatch, mode):
    """Points 5 and 11a (finding 4731, an ordinary concurrent commit through
    the scheduler): a writer commits one transaction changing two rows while
    the run-start binding proof reads the registry (right before its second
    statement), and another while the dated snapshot reads A's board (right
    before its statement after the tasks), each store a rollback store or a
    WAL store its writer holds open. Each dated read is whole: at its end it
    still sees both rows as before the commit, never one of each. A rollback
    writer waits until the read ends; a WAL writer commits during it. The
    run reads A (the snapshot's own registry read, after the first commit,
    sees it whole), both commits are kept, and the run creates no file and
    leaves no helper process."""
    a, b = world["A"], world["B"]
    job = _create_job(a["slug"])
    home = kanban_db.kanban_home()
    registry, board = home / "projects.db", _board_db(root, a["board"])
    ids = tuple(sorted((a["id"], b["id"])))
    two = "project_id = ? AND (title LIKE '% sentinel decision%' OR title LIKE '% sentinel review%')"
    changes = {  # store: (commit, probe reading both rows in one statement, params, hook statement)
        registry: ("UPDATE projects SET name = name || ' (renamed)' WHERE id IN (?, ?)",
                   "SELECT name FROM projects WHERE id IN (?, ?) ORDER BY id", ids,
                   "FROM owner_workspace_receipts"),
        board: (f"UPDATE tasks SET title = title || ' (moved)' WHERE {two}",
                f"SELECT title FROM tasks WHERE {two} ORDER BY title", (a["id"],),
                "FROM task_links"),
    }
    for path in changes:
        with contextlib.closing(sqlite3.connect(path)) as conn:
            assert conn.execute(f"PRAGMA journal_mode={mode}").fetchone() == (mode,)
    cards = _rows(board, "SELECT title, status, block_kind FROM tasks WHERE project_id = ? "
                         "AND task_kind = 'work' AND status != 'archived'", (a["id"],))
    old = {path: _rows(path, change[1], change[2]) for path, change in changes.items()}
    assert [len(rows) for rows in old.values()] == [2, 2]
    _close_normally(registry, board, kanban_db.register_db_path())
    before = _store_files(home)
    writers = {path: sqlite3.connect(path, check_same_thread=False, timeout=30) for path in changes}
    waited: dict = {}
    probed: dict = {}
    threads: dict = {}
    real_open = ow._dated_connection

    def commit(path):
        with writers[path] as conn:
            conn.execute(changes[path][0], changes[path][2])

    def dated_connection(path):
        conn = real_open(path)
        store = next((s for s in changes if s.resolve() == Path(path).resolve()), None)
        if store is None or store in threads:
            return conn
        real_close = conn.close

        def hook(sql):
            if changes[store][3] in sql and store not in threads:
                threads[store] = threading.Thread(target=commit, args=(store,))
                threads[store].start()
                threads[store].join(0.5)
                waited[store] = threads[store].is_alive()

        def close():
            if store in threads and store not in probed:
                probed[store] = [tuple(row) for row in conn.execute(changes[store][1], changes[store][2])]
            try:
                real_close()
            finally:
                if store in threads:
                    threads[store].join(30)
                    writers[store].close()  # the last writer closes: a WAL store's -wal and -shm go

        conn.set_trace_callback(hook)
        conn.close = close
        return conn

    try:
        for writer in writers.values():
            writer.execute("SELECT count(*) FROM sqlite_master").fetchall()  # a WAL writer opens -wal and -shm
        if mode == "wal":
            assert _side_sizes(registry, board) == {
                (registry.name, "-wal"): 0, (registry.name, "-shm"): 32768,
                (board.name, "-wal"): 0, (board.name, "-shm"): 32768,
            }
        monkeypatch.setattr(ow, "_dated_connection", dated_connection)
        record = _install_agent(monkeypatch, {job["id"]: _calls(a["id"])})
        assert cron_scheduler.run_job(job)[0] is True
    finally:
        for writer in writers.values():
            writer.close()

    assert _store_files(home) == before  # before the checks below, whose reads leave WAL side files
    assert _helpers_left() == []
    assert waited == {registry: mode == "delete", board: mode == "delete"}
    assert probed == {path: [tuple(row) for row in rows] for path, rows in old.items()}
    assert [tuple(row) for row in _rows(registry, changes[registry][1], ids)] == [
        (f"{row[0]} (renamed)",) for row in old[registry]
    ]
    assert [tuple(row) for row in _rows(board, changes[board][1], (a["id"],))] == [
        (f"{row[0]} (moved)",) for row in old[board]
    ]
    hint = record["ephemeral"][job["id"]]
    assert BOUND_HINT in hint and a["id"] in hint
    data = json.loads(record["results"][job["id"]][0])
    assert data["project"] == {"name": f"{a['name']} (renamed)"}
    assert data["counts"]["open"] == sum(status != "done" for _, status, _ in cards)
    assert data["counts"]["awaiting_review"] == sum(status == "review" for _, status, _ in cards)
    assert sorted(item["title"] for item in data["decisions_needed"]) == sorted(
        title for title, status, kind in cards if status == "blocked" and kind == "needs_input"
    )
    _no_trace(json.dumps(data), b)


def test_finding_4731_point_11a_store_lock_input_cases(world, tmp_path, monkeypatch):
    """Point 11a (finding 4731), the dated reader's lock input cases, each a
    plain refusal (an OSError, which the proof and the snapshot turn into the
    plain refusal) that creates no file and leaves no helper process: the
    lock not given in time (a writer holds the store exclusively), a helper
    that cannot start, one that dies before it is ready or during the read,
    no fcntl (as on Windows), a missing store, a -journal (also one that
    appears after the first look), a -wal without its -shm, the main file
    replaced during the read, and the run cancelled or its claim lost while
    the helper waits for the lock. A lone -shm is read; an unchanged store
    is read again after every case."""
    stores = tmp_path / "stores"
    stores.mkdir()
    path = stores / "store.db"
    with contextlib.closing(sqlite3.connect(path)) as conn:
        assert conn.execute("PRAGMA journal_mode=delete").fetchone() == ("delete",)
        conn.execute("CREATE TABLE t (v)")
        conn.execute("INSERT INTO t VALUES ('Prüfung 数据')")
        conn.commit()
    files = ["store.db"]

    def read(during=None):
        with ow._dated_store(path) as conn:
            rows = conn.execute("SELECT v FROM t").fetchall()
            if during is not None:
                during()
        return [tuple(row) for row in rows]

    def refused(during=None, store=None, extra=()):
        with pytest.raises(OSError):
            if store is None:
                read(during)
            else:
                with ow._dated_store(store):
                    pass
        assert sorted(p.name for p in stores.iterdir()) == sorted([*files, *extra])
        assert _helpers_left() == []

    def holder():
        conn = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
        conn.execute("BEGIN EXCLUSIVE")  # no -journal before a change
        assert _side_files(path) == []
        return conn

    assert read() == [("Prüfung 数据",)]
    held = holder()
    try:
        monkeypatch.setattr(ow, "_DATED_STORE_LOCK_SECONDS", 0.3)
        started = time.monotonic()
        refused()  # the lock is not given in time
        assert time.monotonic() - started >= 0.3
    finally:
        held.close()
    monkeypatch.setattr(ow, "_DATED_STORE_LOCK_SECONDS", 30.0)
    with monkeypatch.context() as patch:
        patch.setattr(sys, "executable", str(tmp_path / "no-python"))
        refused()  # the helper cannot start
        patch.setattr(sys, "executable", shutil.which("false"))
        refused()  # the helper exits before it is ready
    with monkeypatch.context() as patch:
        patch.setattr(ow, "fcntl", None)
        refused()  # no fcntl: no SQLite lock can be held
    refused(lambda: [child.kill() or child.wait(5) for child in _helpers_left()])  # dies during the read
    refused(store=stores / "absent.db")
    Path(f"{path}-journal").write_bytes(b"")
    refused(extra=["store.db-journal"])
    Path(f"{path}-journal").unlink()
    real_side_files = ow._sqlite_side_files
    with monkeypatch.context() as patch:
        def side_files(store):
            found = real_side_files(store)
            if not Path(f"{path}-journal").exists():
                Path(f"{path}-journal").write_bytes(b"")  # a writer starts after the first look
            return found

        patch.setattr(ow, "_sqlite_side_files", side_files)
        refused(extra=["store.db-journal"])
    Path(f"{path}-journal").unlink()
    Path(f"{path}-wal").write_bytes(b"")
    refused(extra=["store.db-wal"])  # an empty -wal without its -shm
    Path(f"{path}-wal").unlink()
    Path(f"{path}-shm").write_bytes(bytes(32))
    assert read() == [("Prüfung 数据",)]  # a lone -shm: SQLite reads only the main file
    Path(f"{path}-shm").unlink()

    def replace():
        shutil.copyfile(path, stores / "copy.db")
        os.replace(stores / "copy.db", path)

    refused(replace)  # the main file is replaced during the read
    for signal in ("cancel", "ended"):
        scope = ow.DatedProjectScope("p", "s", cancel=threading.Event())
        held = holder()
        token = ow._dated_project_scope.set(scope)

        def close_scope():
            deadline = time.monotonic() + 10
            while not _helpers_left() and time.monotonic() < deadline:
                time.sleep(0.01)
            getattr(scope, signal).set()  # the run is cancelled, or the fire ends

        closer = threading.Thread(target=close_scope)
        try:
            closer.start()
            started = time.monotonic()
            refused()
            assert time.monotonic() - started < 10, signal
        finally:
            closer.join(15)
            ow._dated_project_scope.reset(token)
            held.close()
    assert read() == [("Prüfung 数据",)] and _helpers_left() == []
    assert sorted(p.name for p in stores.iterdir()) == files


def test_finding_4771_points_5_11a_lock_helper_starts_isolated(tmp_path, monkeypatch):
    """Points 5 and 11a (finding 4771): the dated reader's lock helper starts
    isolated and with no site (-I -S), so it runs no code that Hermes did
    not approve before its ready line proves the lock. Planted here, each
    only appending a line to a marker file: a fcntl.py and a
    sitecustomize.py in the caller's working directory and on PYTHONPATH,
    and a .pth startup hook in the site-packages of a throwaway venv's
    interpreter. A plain start of each interpreter runs them (the control);
    the helper's start runs none, still locks the store and reports its
    device and inode, and no helper is left."""
    stores = tmp_path / "stores"
    stores.mkdir()
    path = stores / "store.db"
    with contextlib.closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE t (v)")
        conn.commit()
    monkeypatch.setenv("HOME", str(tmp_path))  # no start below looks in the real home
    venv, plant, marker = tmp_path / "venv", tmp_path / "plant", tmp_path / "marker"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv)], check=True, timeout=60)
    (site_packages,) = venv.glob("lib/python*/site-packages")
    hook = "open({!r}, 'a', encoding='utf-8').write({!r})\n"
    plant.mkdir()
    for name in ("fcntl", "sitecustomize"):
        (plant / f"{name}.py").write_text(hook.format(str(marker), f"{name}\n"), encoding="utf-8")
    (site_packages / "hook.pth").write_text("import os; " + hook.format(str(marker), "pth\n"), encoding="utf-8")
    monkeypatch.chdir(plant)
    monkeypatch.setenv("PYTHONPATH", str(plant))
    # A built-in fcntl (as here) is found before any path, so fcntl.py loads only where it is not.
    reached = {"sitecustomize"} if "fcntl" in sys.builtin_module_names else {"fcntl", "sitecustomize"}

    def plain_start():
        subprocess.run([sys.executable, "-c", "import fcntl"], check=True, timeout=60)
        ran = set(marker.read_text(encoding="utf-8").split())
        marker.unlink()
        return ran

    def helper_start():
        helper, locked = ow._dated_store_lock(path, None)
        try:
            assert not marker.exists()  # no planted code ran in the helper
            assert locked == (os.stat(path).st_dev, os.stat(path).st_ino)
            assert [child.cmdline()[1:4] for child in _helpers_left()] == [["-I", "-S", "-c"]]
        finally:
            ow._dated_store_unlock(helper)
        assert _helpers_left() == []

    assert plain_start() == reached
    helper_start()
    monkeypatch.setattr(sys, "executable", str(venv / "bin" / "python"))
    assert plain_start() == reached | {"pth"}
    helper_start()
    assert sorted(p.name for p in stores.iterdir()) == ["store.db"]


# --------------------------------------------------------------------------
# MASTER_PLAN item 249 (a): the owner's decided edit limit.
# --------------------------------------------------------------------------


def test_item_249a_owner_edit_sets_the_dated_project_and_the_agent_tool_cannot(
    world, root, runtime, opens, monkeypatch,
):
    """Note dated-binding-owner-edit-limit.md, MASTER_PLAN item 249 (a), points
    2 and 4: the owner's dashboard route (the served PUT) changes a dated
    job's Project from A to B, and the next dated run reads B, the Project
    the job names after the edit, and refuses A. The registered agent job
    tool, asked to set A, builds its update without the Project field: the
    job still names B, and the tool's schema offers no Project."""
    from starlette.testclient import TestClient

    from tools import cronjob_tools  # registers cronjob

    a, b = world["A"], world["B"]
    job = _create_job(a["slug"])
    client = TestClient(web_server.app)
    client.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
    response = client.put(
        f"/api/cron/jobs/{job['id']}", json={"updates": {"project": b["slug"]}},
        params={"profile": "default"},
    )
    assert response.status_code == 200, response.text
    edited = cron_jobs.get_job(job["id"])
    assert response.json()["project"] == edited["project"] == b["slug"]
    kept = [key for key in _PRESERVED if key != "project"]  # created_at, schedule, deliver, ...
    assert {key: edited.get(key) for key in kept} == {key: job.get(key) for key in kept}

    built: list = []
    real_update = cronjob_tools.update_job

    def update_spy(job_id, updates):
        built.append(dict(updates))
        return real_update(job_id, updates)

    monkeypatch.setattr(cronjob_tools, "update_job", update_spy)
    raw = registry.dispatch("cronjob", {
        "action": "update", "job_id": job["id"], "name": "dated report, renamed", "project": a["slug"],
    })
    assert json.loads(raw)["success"] is True, raw
    [update] = built
    assert update["name"] == cron_jobs.get_job(job["id"])["name"] == "dated report, renamed"
    assert "project" not in update
    assert cron_jobs.get_job(job["id"])["project"] == b["slug"]
    assert "project" not in registry.get_entry("cronjob").schema["parameters"]["properties"]

    window: list = []

    def script(prompt):
        start = len(opens)
        yield _call(b["id"])
        yield _call(a["id"])
        window.extend(opens[start:])

    record = _install_agent(monkeypatch, {job["id"]: script})
    success, _doc, final, error = cron_scheduler.run_job(cron_jobs.get_job(job["id"]))

    assert (success, final, error) == (True, "report written", None)
    read_b, read_a = record["results"][job["id"]]
    _assert_reads_only(read_b, world, root, key="B")
    assert _refused(read_a)
    _no_trace(read_a, a)
    prompt = record["prompts"][job["id"]]
    system = "\n".join(record["systems"][job["id"]])
    assert b["id"] in system and b["id"] not in prompt
    _no_trace(prompt + system, a)
    assert _boards_opened(window) == [_board_db(root, b["board"]).resolve()]


def test_item_249a_owner_edit_of_a_receipted_job_keeps_the_run_and_ends_the_proof(
    world, root, runtime, opens, owner_client, monkeypatch,
):
    """Review round 1, finding 3 (facts point 15, item 249 (a)): the owner's
    served edit moves a job approved for A to B. The same save marks the receipt
    superseded and keeps the receipt itself; the next run reads B only; moving
    the job back to A revives no proof."""
    a, b = world["A"], world["B"]
    job_id = _approved_job(owner_client, a)
    job = cron_jobs.get_job(job_id)
    entry = _approvals(root)[job_id]
    assert report_approval.lookup_report_approval("default", job_id) is not None

    response = owner_client.put(
        f"/api/cron/jobs/{job_id}", json={"updates": {"project": b["slug"]}}, params={"profile": "default"},
    )
    assert response.status_code == 200, response.text
    edited = cron_jobs.get_job(job_id)
    assert response.json()["project"] == edited["project"] == b["slug"]
    kept = [key for key in _PRESERVED if key != "project"]
    assert {key: edited.get(key) for key in kept} == {key: job.get(key) for key in kept}
    [stored] = json.loads((root / "cron" / "jobs.json").read_text(encoding="utf-8"))["jobs"]
    assert stored["scheduled_run_at"] == stored["schedule"]["run_at"]  # PR 699's stamp kept
    assert _approvals(root) == {job_id: {"receipt": entry["receipt"], "superseded": True}}
    assert report_approval.lookup_report_approval("default", job_id) is None
    for name in ("report_approvals", "approver_ref", "definition_sha256", "superseded",
                 entry["receipt"]["approver_ref"], entry["receipt"]["definition_sha256"]):
        assert name not in response.text

    window: list = []

    def script(prompt):
        start = len(opens)
        yield _call(b["id"])
        yield _call(a["id"])
        window.extend(opens[start:])

    record = _install_agent(monkeypatch, {job_id: script})
    success, _doc, final, error = cron_scheduler.run_job(cron_jobs.get_job(job_id))

    assert (success, final, error) == (True, "report written", None)
    read_b, read_a = record["results"][job_id]
    _assert_reads_only(read_b, world, root, key="B")
    assert _refused(read_a)
    assert _boards_opened(window) == [_board_db(root, b["board"]).resolve()]

    back = owner_client.put(
        f"/api/cron/jobs/{job_id}", json={"updates": {"project": a["slug"]}}, params={"profile": "default"},
    )
    assert back.status_code == 200, back.text
    assert cron_jobs.get_job(job_id)["project"] == a["slug"]
    assert _approvals(root) == {job_id: {"receipt": entry["receipt"], "superseded": True}}
    assert report_approval.lookup_report_approval("default", job_id) is None
