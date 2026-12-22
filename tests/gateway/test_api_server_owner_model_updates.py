"""Update, Later and Keep current on a model update suggestion, applied once.

A model update suggestion is a native recommendation of kind
``provider_model_policy`` whose subject starts with ``model-update:``. A request
that names the ``model_update_v1`` capability sees it as a ``model_update``
item; Update goes through its own route and moves every role on the current
model in one batch, Later and Keep current reuse defer and reject. These tests
drive the adapter's real routes over a real board, real role configs and the
real model policy; only the provider's live model list is stubbed.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import errno
import json
import logging
import os
import sys
import threading
import time
import urllib.error

import pytest
import yaml
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter
from hermes_cli import config as hermes_config
from hermes_cli import kanban_db, owner_workspace as ow, projects_db
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli.config import get_config_path
from hermes_cli.profiles import get_profile_dir
from hermes_constants import (
    get_default_hermes_root,
    get_hermes_home,
    reset_hermes_home_override,
    set_hermes_home_override,
)
from plugins.dashboard_auth.raphael_workspace import model_policy

_PROVIDER = "anthropic"
_CURRENT = "claude-sonnet-5-5"
_NEWER = "claude-sonnet-5-6"
_SUBJECT = f"model-update:{_PROVIDER}:{_CURRENT}:{_NEWER}:2026-11"
_PRACTICE_SUBJECT = f"model-update:{_PROVIDER}:{_CURRENT}:{_CURRENT}:2026-11"
_FEED = "/v1/owner-workspace/decisions"
_CAPABLE_FEED = "/v1/owner-workspace/decisions?capabilities=model_update_v1"
# Two roles on the current model, and one role on another model that Update
# must leave alone.
_ROUTES = {
    "raphael-builder": (_PROVIDER, _CURRENT, "max"),
    "raphael-business": (_PROVIDER, _CURRENT, "high"),
    "raphael-planner": (_PROVIDER, "claude-opus-5-5", "max"),
}
_ON_CURRENT = ("raphael-builder", "raphael-business")

_TITLE = "A newer version of an AI model is ready for part of your team."
_REASON = (
    "Raphael checked that your account can use it, that it works with Raphael, "
    "and that it did one sample piece of work correctly. Update uses it for new "
    "work only. Work already started or waiting keeps its current setting. You "
    "can undo it in Settings."
)
_PRACTICE = "This is a practice run. Clicking Update changes nothing."
_DONE = "Done. New work will use the newer version."
_NOT_AVAILABLE = "This update is no longer available, so nothing changed."
_NOT_APPLIED = "Raphael could not apply this update, so nothing changed."
_NOT_WAITING = "This choice is no longer waiting."
# A placeholder sign-in: it must reach the provider read and nothing else.
_SIGN_IN = "placeholder-sign-in-not-a-live-key"


def _write_owner_workspace_config(*, enabled: bool) -> None:
    path = get_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    config = {"gateway": {"api_server": {"owner_workspace": {"enabled": enabled}}}}
    path.write_text(yaml.safe_dump(config), encoding="utf-8")


def _write_route(profile: str, provider: str, model: str, effort: str) -> None:
    directory = get_profile_dir(profile)
    directory.mkdir(parents=True, exist_ok=True)
    token = set_hermes_home_override(str(directory))
    try:
        hermes_config.save_config({
            "model": {"provider": provider, "default": model},
            "agent": {"reasoning_effort": effort},
            "fallback_providers": [],
        })
    finally:
        reset_hermes_home_override(token)


@pytest.fixture
def owner(monkeypatch) -> ow.OwnerContext:
    """The owner the routes resolve for themselves, with the workspace enabled."""
    # gateway.run pins its config home at import; read this test's home instead.
    monkeypatch.setattr("gateway.run._hermes_home", get_hermes_home())
    _write_owner_workspace_config(enabled=True)
    return ow.resolve_owner_context()


@pytest.fixture
def roles(owner) -> None:
    """Enrolled roles with real native routes in the per-test home."""
    for profile, route in _ROUTES.items():
        _write_route(profile, *route)
        model_policy.enroll_profile(profile)


@pytest.fixture
def live_models(monkeypatch) -> dict[str, list[str] | None]:
    """The account's own model list, the one outside read Update makes; None is a failed read.

    Only the provider's reply is stubbed, so the sign-in lookup and the
    account reader above it run as deployed and no picker list can stand in.
    """
    listed: dict[str, list[str] | None] = {_PROVIDER: [_CURRENT, _NEWER, "claude-opus-5-5"]}
    monkeypatch.setenv("ANTHROPIC_API_KEY", _SIGN_IN)

    def get_json(url, **kwargs):
        if listed[_PROVIDER] is None:
            raise urllib.error.URLError("the provider could not be reached")
        return {"data": [{"id": model} for model in listed[_PROVIDER]]}

    monkeypatch.setattr("hermes_cli.models._get_json", get_json)
    return listed


# One bootstrap per starting home: when the files it writes name no test folder, a later
# home that starts with the same files gets a copy of them instead of a second bootstrap.
_BOOTSTRAPPED: dict[tuple, tuple[dict, dict[str, bytes]]] = {}


def _home_files() -> dict[str, bytes]:
    home = get_hermes_home()
    return {path.relative_to(home).as_posix(): path.read_bytes() for path in home.rglob("*") if path.is_file()}


def _project(owner: ow.OwnerContext, name: str = "Team settings") -> dict:
    """Commit one owner Project; its bootstrap confirmation is not under test."""
    before = _home_files()
    key = (repr(owner), name, tuple(sorted(before.items())))
    if key in _BOOTSTRAPPED:
        project, written = copy.deepcopy(_BOOTSTRAPPED[key][0]), _BOOTSTRAPPED[key][1]
        for relative, data in written.items():
            (get_hermes_home() / relative).parent.mkdir(parents=True, exist_ok=True)
            (get_hermes_home() / relative).write_bytes(data)
    else:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(ow, "_confirm", lambda *_args, **_kwargs: {"approved": True})
            project = ow.bootstrap(owner, idempotency_key=f"setup-{name}", name=name)
        after, folder = _home_files(), os.path.dirname(get_hermes_home())
        written = {relative: data for relative, data in after.items() if before.get(relative) != data}
        if before.keys() <= after.keys() and folder not in repr(project) and not any(
            folder.encode() in data for data in written.values()
        ):
            _BOOTSTRAPPED[key] = (copy.deepcopy(project), written)
    assert project["ok"] is True
    return project


def _suggestion(project: dict, subject: str = _SUBJECT) -> str:
    """File the suggestion exactly as the check card does (contract part 1)."""
    practice = subject.split(":")[2] == subject.split(":")[3]
    scope = {flag: False for flag in kanban_db.RECOMMENDATION_SCOPE_FLAGS}
    scope["production_effect"] = not practice
    with contextlib.closing(kanban_db.connect(board=project["board"])) as conn:
        return kanban_db.create_recommendation(
            conn,
            project_id=project["project_id"],
            target_profile="raphael-builder",
            recommendation_kind="provider_model_policy",
            recommendation_subject_id=subject,
            recommendation_label="Use the newer version for part of the team",
            recommendation_rationale="It passed the account, fit and sample checks.",
            recommendation_evidence={
                "schema_version": 1,
                "need": "A newer version is ready for part of the team.",
                "expected_benefit": "New work uses the newer version.",
                "requested_scope": scope,
                "risks": "Low",
                "cost": "No added cost",
                "rollback": "Undo it in Settings.",
            },
            provenance_authority="project-steward",
        )


def _app() -> web.Application:
    """The adapter's own Decisions routes, registered as ``connect()`` does."""
    adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={}))
    app = web.Application()
    for method, path, handler in adapter._http_route_table():
        if path.startswith("/v1/owner-workspace/decisions"):
            app.router.add_route(method, path, handler)
    return app


async def _feed(client: TestClient, path: str = _CAPABLE_FEED) -> list[dict]:
    resp = await client.get(path)
    assert resp.status == 200
    return (await resp.json())["data"]


async def _model_update(client: TestClient) -> dict:
    [item] = [item for item in await _feed(client) if item["kind"] == "model_update"]
    return item


async def _update(client: TestClient, ref: str):
    return await client.post(
        f"/v1/owner-workspace/decisions/{ref}/update", json={"reason": "Update"}
    )


def _events(project: dict, suggestion_id: str, kind: str) -> list[dict]:
    with contextlib.closing(kanban_db.connect(board=project["board"])) as conn:
        return [
            json.loads(event["payload"])
            for event in conn.execute(
                "SELECT payload FROM task_events WHERE task_id = ? AND kind = ? "
                "ORDER BY id",
                (suggestion_id, kind),
            )
        ]


def _receipts(project: dict, suggestion_id: str) -> list[dict]:
    return _events(project, suggestion_id, "model_update_applied") + _events(
        project, suggestion_id, "model_update_not_applied"
    )


def _decision(project: dict, suggestion_id: str) -> dict:
    with contextlib.closing(kanban_db.connect(board=project["board"])) as conn:
        row = conn.execute(
            "SELECT * FROM tasks WHERE id = ?", (suggestion_id,)
        ).fetchone()
    return kanban_db.recommendation_lifecycle_snapshot(row)


def _config_bytes() -> dict[str, bytes]:
    return {
        profile: (get_profile_dir(profile) / "config.yaml").read_bytes()
        for profile in _ROUTES
    }


def _record_bytes() -> bytes | None:
    path = get_default_hermes_root() / "raphael" / "model_policy_updates.json"
    return path.read_bytes() if path.exists() else None


def _configured_model(profile: str) -> str:
    config = yaml.safe_load((get_profile_dir(profile) / "config.yaml").read_text())
    return config["model"]["default"]


def _revision(profile: str) -> str:
    return hermes_config.profile_route_revision(get_profile_dir(profile))


def _record_graph_receipt(owner: ow.OwnerContext, project: dict, task_ids: list[str]) -> None:
    """Commit a real owner_task_graph_commit receipt row for these tasks."""
    with projects_db.connect_closing() as pconn:
        ow._ensure_schema(pconn)
        now = int(time.time())
        with ow.write_txn(pconn):
            pconn.execute(
                "INSERT INTO owner_workspace_receipts ("
                " actor, profile, idempotency_key, operation, request_digest,"
                " status, project_id, board_slug, result_json, created_at, updated_at"
                ") VALUES (?, ?, ?, ?, ?, 'committed', ?, ?, ?, ?, ?)",
                (
                    owner.actor, owner.profile, f"graph-{task_ids[0]}",
                    "owner_task_graph_commit", "d" * 64,
                    project["project_id"], project["board"],
                    json.dumps({
                        "ok": True,
                        "project_id": project["project_id"],
                        "board": project["board"],
                        "root_task_id": task_ids[0],
                        "task_ids": task_ids[1:],
                    }),
                    now, now,
                ),
            )


def _locked_task(project: dict, title: str) -> str:
    """Owner work sealed on the builder's current route."""
    lock = kanban_db.mint_policy_lock(
        "raphael-builder", _PROVIDER, _CURRENT, "max", "routine"
    )
    with contextlib.closing(kanban_db.connect(board=project["board"])) as conn:
        return kanban_db.create_task(
            conn,
            title=title,
            assignee="raphael-builder",
            execution_tier="routine",
            project_id=project["project_id"],
            model_override=_CURRENT,
            provider_override=_PROVIDER,
            reasoning_effort="max",
            model_policy_lock=lock,
        )


# 1. Two Updates at the same time: one success, one not found, written once.
@pytest.mark.asyncio
async def test_two_updates_at_once_apply_the_update_once(owner, roles, live_models):
    project = _project(owner)
    suggestion_id = _suggestion(project)
    prior = {profile: _revision(profile) for profile in _ROUTES}
    # Revisions name content, not how often it was written, so the writes are
    # counted where configuration reaches disk, with the real write path running.
    config_files = {str(get_profile_dir(profile) / "config.yaml"): profile for profile in _ROUTES}
    written: list[str] = []
    batches: list[list] = []
    real_write = hermes_config.atomic_yaml_write
    real_batch = hermes_config.apply_profile_route_batch

    def counted_write(path, *args, **kwargs):
        result = real_write(path, *args, **kwargs)
        written.append(config_files.get(str(path), str(path)))
        return result

    def counted_batch(changes, **kwargs):
        batches.append(list(changes))
        return real_batch(changes, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(hermes_config, "atomic_yaml_write", counted_write)
        patch.setattr(hermes_config, "apply_profile_route_batch", counted_batch)
        async with TestClient(TestServer(_app())) as client:
            ref = (await _model_update(client))["decision_ref"]
            answers = await asyncio.gather(_update(client, ref), _update(client, ref))
            bodies = [(resp.status, await resp.json()) for resp in answers]

    # One successful write per affected role, none for the planner, one batch.
    assert sorted(written) == sorted(_ON_CURRENT)
    assert len(batches) == 1
    bodies.sort(key=lambda answer: answer[0])
    assert [status for status, _ in bodies] == [200, 404]
    assert bodies[0][1]["data"]["message"] == _DONE
    assert bodies[1][1]["error"]["code"] == "decision_not_found"

    [receipt] = _receipts(project, suggestion_id)
    assert sorted(receipt["roles"]) == sorted(_ON_CURRENT)
    assert receipt["practice"] is False
    for profile in _ON_CURRENT:
        assert _configured_model(profile) == _NEWER
        # Written once: what is on disk is the one write the receipt records.
        assert receipt["revisions"][profile] == _revision(profile)
        assert receipt["prior_revisions"][profile] == prior[profile]
    assert _configured_model("raphael-planner") == "claude-opus-5-5"
    assert _revision("raphael-planner") == prior["raphael-planner"]
    assert [
        (entry["from_model"], entry["to_model"], entry["state"])
        for entry in model_policy.read_model_updates()
    ] == [(_CURRENT, _NEWER, "active")]
    assert _decision(project, suggestion_id)["decision"] == "accepted"


# 1, after the routes moved: the slower click reads the routes only once the winner
# has moved them, and is still told the choice is gone rather than unavailable.
@pytest.mark.asyncio
async def test_concurrent_loser_returns_not_waiting_even_after_routes_move(
    owner, roles, live_models, monkeypatch
):
    from hermes_cli import owner_model_updates as updates

    project = _project(owner)
    suggestion_id = _suggestion(project)
    real_roles_on = updates.roles_on
    first_reading, second_reading, first_done = (
        threading.Event(), threading.Event(), threading.Event()
    )

    def roles_on(*args):
        if not first_reading.is_set():
            first_reading.set()
            assert second_reading.wait(30), "the second click never read the routes"
        else:
            second_reading.set()
            assert first_done.wait(30), "the first click never finished"
        return real_roles_on(*args)

    async with TestClient(TestServer(_app())) as client:
        ref = (await _model_update(client))["decision_ref"]
        monkeypatch.setattr(updates, "roles_on", roles_on)
        first = asyncio.create_task(_update(client, ref))
        assert await asyncio.to_thread(first_reading.wait, 30)
        second = asyncio.create_task(_update(client, ref))
        try:
            winner = await first
        finally:
            first_done.set()
        loser = await second
        bodies = [(resp.status, await resp.json()) for resp in (winner, loser)]

    assert [status for status, _ in bodies] == [200, 404]
    assert bodies[0][1]["data"]["message"] == _DONE
    assert bodies[1][1]["error"]["code"] == "decision_not_found"
    assert bodies[1][1]["error"]["message"] == _NOT_WAITING
    [receipt] = _receipts(project, suggestion_id)
    assert sorted(receipt["roles"]) == sorted(_ON_CURRENT)
    assert [_configured_model(profile) for profile in _ON_CURRENT] == [_NEWER, _NEWER]


# 2. Update in one tab and Later in another: exactly one outcome.
@pytest.mark.asyncio
async def test_update_and_later_in_two_tabs_give_one_outcome(owner, roles, live_models):
    project = _project(owner)
    suggestion_id = _suggestion(project)
    configs = _config_bytes()

    async with TestClient(TestServer(_app())) as client:
        ref = (await _model_update(client))["decision_ref"]
        update, later = await asyncio.gather(
            _update(client, ref),
            client.post(
                f"/v1/owner-workspace/decisions/{ref}/defer",
                json={"reason": "Later"},
            ),
        )
        statuses = sorted([update.status, later.status])
        loser = update if update.status == 404 else later
        loser_code = (await loser.json())["error"]["code"]

    assert statuses == [200, 404]
    assert loser_code == "decision_not_found"
    decided = _decision(project, suggestion_id)["decision"]
    if update.status == 200:
        assert decided == "accepted"
        assert [_configured_model(p) for p in _ON_CURRENT] == [_NEWER, _NEWER]
        assert len(_events(project, suggestion_id, "model_update_applied")) == 1
    else:
        assert decided == "deferred"
        assert _config_bytes() == configs
        assert _record_bytes() is None
        assert _receipts(project, suggestion_id) == []


# 3. A reload after Update shows nothing pending.
@pytest.mark.asyncio
async def test_a_reload_after_update_shows_nothing_pending(owner, roles, live_models):
    project = _project(owner)
    _suggestion(project)

    async with TestClient(TestServer(_app())) as client:
        ref = (await _model_update(client))["decision_ref"]
        assert (await _update(client, ref)).status == 200
        capable = await _feed(client)
        generic = await _feed(client, _FEED)

    assert [item for item in capable if item["decision_ref"] == ref] == []
    assert [item for item in generic if item["decision_ref"] == ref] == []


# 4. A moved revision or a busy fence: not applied, record restored, config unchanged.
@pytest.mark.parametrize("failure", ["moved_revision", "busy_fence"])
@pytest.mark.asyncio
async def test_a_failed_batch_restores_the_record_and_changes_nothing(
    owner, roles, live_models, monkeypatch, failure
):
    project = _project(owner)
    suggestion_id = _suggestion(project)
    record = _record_bytes()
    configs = _config_bytes()

    if failure == "busy_fence":
        # Receipt-owned owner work of a role on the current model, unsealed and
        # running right now: the fence refuses the route change.
        with contextlib.closing(kanban_db.connect(board=project["board"])) as conn:
            running = kanban_db.create_task(
                conn,
                title="work in progress",
                assignee="raphael-business",
                execution_tier="routine",
                project_id=project["project_id"],
            )
            conn.execute("UPDATE tasks SET status = 'running' WHERE id = ?", (running,))
            conn.commit()
        _record_graph_receipt(owner, project, [running])
    else:
        # Settings moves one role while the owner's click is being checked, so
        # the revision Update read is no longer the one on disk.
        def get_json(url, **kwargs):
            _write_route("raphael-business", "openai-codex", "gpt-5.6-terra", "max")
            configs.update(_config_bytes())
            return {"data": [{"id": _CURRENT}, {"id": _NEWER}]}

        monkeypatch.setattr("hermes_cli.models._get_json", get_json)

    async with TestClient(TestServer(_app())) as client:
        ref = (await _model_update(client))["decision_ref"]
        resp = await _update(client, ref)
        body = await resp.json()
        again = await _update(client, ref)

    assert resp.status == 409
    assert body["error"]["code"] == "model_update_not_applied"
    assert body["error"]["message"] == _NOT_APPLIED
    assert again.status == 404
    assert _record_bytes() == record
    assert _config_bytes() == configs
    assert _events(project, suggestion_id, "model_update_applied") == []
    [not_applied] = _events(project, suggestion_id, "model_update_not_applied")
    assert not_applied["to_model"] == _NEWER
    assert _decision(project, suggestion_id)["decision"] == "accepted"


# 4, beside another Update: a failed Update puts back only what it changed, so an
# Update that started while it was paused keeps its record and its routes agree.
@pytest.mark.asyncio
async def test_failed_update_cannot_erase_another_updates_record(
    owner, roles, live_models, monkeypatch
):
    project = _project(owner)
    sonnet = _suggestion(project)
    opus = _suggestion(project, "model-update:anthropic:claude-opus-5-5:claude-opus-5-6:2026-11")
    live_models[_PROVIDER].append("claude-opus-5-6")
    # The business role is busy, so Update A (the sonnet roles) fails at the fence.
    with contextlib.closing(kanban_db.connect(board=project["board"])) as conn:
        running = kanban_db.create_task(
            conn,
            title="work in progress",
            assignee="raphael-business",
            execution_tier="routine",
            project_id=project["project_id"],
        )
        conn.execute("UPDATE tasks SET status = 'running' WHERE id = ?", (running,))
        conn.commit()
    _record_graph_receipt(owner, project, [running])

    # A pauses just after writing its record until Update B (the planner) has
    # started; B then waits at the route lock until A has failed and restored.
    a_thread: list[int] = []
    a_recorded, b_started, a_done = threading.Event(), threading.Event(), threading.Event()
    real_record = model_policy.apply_model_update_record
    real_lock = hermes_config._route_batch_journal_lock

    def record(update, **kwargs):
        snapshot = real_record(update, **kwargs)
        if update["from_model"] == _CURRENT:
            a_thread.append(threading.get_ident())
            a_recorded.set()
            assert b_started.wait(30), "Update B never started"
        return snapshot

    @contextlib.contextmanager
    def route_lock():
        ident = threading.get_ident()
        if a_recorded.is_set() and ident not in a_thread and not b_started.is_set():
            b_started.set()
            assert a_done.wait(30), "Update A never finished"
        with real_lock():
            yield

    monkeypatch.setattr(model_policy, "apply_model_update_record", record)
    monkeypatch.setattr(hermes_config, "_route_batch_journal_lock", route_lock)
    a_ref, b_ref = (
        ow._owner_decision_ref(owner, authority="recommendation", native_id=native_id)
        for native_id in (sonnet, opus)
    )
    async with TestClient(TestServer(_app())) as client:
        a_task = asyncio.create_task(_update(client, a_ref))
        assert await asyncio.to_thread(a_recorded.wait, 30)
        b_task = asyncio.create_task(_update(client, b_ref))
        try:
            a = await a_task
            a_body = await a.json()
        finally:
            a_done.set()
        b = await b_task

    assert a.status == 409
    assert a_body["error"]["code"] == "model_update_not_applied"
    assert b.status == 200
    assert [
        (entry["from_model"], entry["to_model"], entry["state"])
        for entry in model_policy.read_model_updates()
    ] == [("claude-opus-5-5", "claude-opus-5-6", "active")]
    assert _configured_model("raphael-planner") == "claude-opus-5-6"
    assert [_configured_model(profile) for profile in _ON_CURRENT] == [_CURRENT, _CURRENT]
    for profile in _ROUTES:
        assert _configured_model(profile) == model_policy.assignment_for(profile, _PROVIDER).model


# 5. A running locked task keeps its model, and its lock still validates.
@pytest.mark.asyncio
async def test_a_running_locked_task_keeps_its_model(owner, roles, live_models):
    project = _project(owner)
    _suggestion(project)
    task_id = _locked_task(project, "sealed work in progress")
    _record_graph_receipt(owner, project, [task_id])
    with contextlib.closing(kanban_db.connect(board=project["board"])) as conn:
        assert kanban_db.claim_task(conn, task_id) is not None

    async with TestClient(TestServer(_app())) as client:
        ref = (await _model_update(client))["decision_ref"]
        assert (await _update(client, ref)).status == 200

    assert _configured_model("raphael-builder") == _NEWER
    with contextlib.closing(kanban_db.connect(board=project["board"])) as conn:
        row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
    assert row["status"] == "running"
    assert (row["model_override"], row["provider_override"]) == (_CURRENT, _PROVIDER)
    assert kanban_db.task_policy_lock_error(row) is None


# 6. A queued locked card and a retry start with the old model.
@pytest.mark.asyncio
async def test_a_queued_card_and_a_retry_start_with_the_old_model(
    owner, roles, live_models, monkeypatch, tmp_path
):
    project = _project(owner)
    _suggestion(project)
    queued = _locked_task(project, "sealed work waiting")
    retried = _locked_task(project, "sealed work tried again")
    _record_graph_receipt(owner, project, [queued, retried])
    with contextlib.closing(kanban_db.connect(board=project["board"])) as conn:
        assert kanban_db.claim_task(conn, retried) is not None
        assert kanban_db.block_task(conn, retried, reason="Stopped to try again")
        assert kanban_db.unblock_task(conn, retried)

    async with TestClient(TestServer(_app())) as client:
        ref = (await _model_update(client))["decision_ref"]
        assert (await _update(client, ref)).status == 200
    assert _configured_model("raphael-builder") == _NEWER

    launched: list[list[str]] = []

    class _Process:
        pid = 4242

    monkeypatch.setattr(kbd, "_resolve_hermes_argv", lambda: ["hermes"])
    monkeypatch.setattr(
        "tools.process_registry._is_supervised_gateway_process", lambda: False
    )
    monkeypatch.setattr(
        "subprocess.Popen", lambda cmd, **_kwargs: launched.append(list(cmd)) or _Process()
    )
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    with contextlib.closing(kanban_db.connect(board=project["board"])) as conn:
        for task_id in (queued, retried):
            task = kanban_db.claim_task(conn, task_id)
            assert task is not None
            kbd._default_spawn(task, str(workspace), board=project["board"])

    assert len(launched) == 2
    for argv in launched:
        model_at = argv.index("-m")
        assert argv[model_at:model_at + 4] == ["-m", _CURRENT, "--provider", _PROVIDER]


# 7. A new model that is not available at the click is refused, nothing written.
@pytest.mark.parametrize("listing", ["missing", "empty", "failed"])
@pytest.mark.asyncio
async def test_an_unavailable_new_model_is_refused_before_any_write(
    owner, roles, live_models, listing
):
    live_models[_PROVIDER] = {
        "missing": [_CURRENT, "claude-opus-5-5"],
        "empty": [],
        "failed": None,
    }[listing]
    project = _project(owner)
    suggestion_id = _suggestion(project)
    configs = _config_bytes()
    pending = _decision(project, suggestion_id)

    async with TestClient(TestServer(_app())) as client:
        ref = (await _model_update(client))["decision_ref"]
        resp = await _update(client, ref)
        body = await resp.json()

    assert resp.status == 409
    assert body["error"]["code"] == "model_update_unavailable"
    assert body["error"]["message"] == _NOT_AVAILABLE
    assert _config_bytes() == configs
    assert _record_bytes() is None
    assert _receipts(project, suggestion_id) == []
    assert _decision(project, suggestion_id) == pending


# 7, with a picker that already offers the new version: only the account's list counts.
@pytest.mark.parametrize("listing", ["missing", "empty", "failed"])
@pytest.mark.asyncio
async def test_fresh_account_list_not_picker_fallback(
    owner, roles, live_models, monkeypatch, listing
):
    from hermes_cli import models

    monkeypatch.setitem(models._PROVIDER_MODELS, _PROVIDER, [_CURRENT, _NEWER])
    await test_an_unavailable_new_model_is_refused_before_any_write(
        owner, roles, live_models, listing
    )


# 7, on Codex: the offline catalog an empty or failed account answer falls back to
# is not the account's list, and the account's own list is what admits the version.
@pytest.mark.parametrize("status", [200, 503])
@pytest.mark.asyncio
async def test_codex_fallback_is_not_account_availability(
    owner, roles, monkeypatch, caplog, status
):
    from hermes_cli import codex_models

    caplog.set_level(logging.DEBUG)
    old, new = "gpt-5.6-terra", "gpt-5.7-terra"
    _write_route("raphael-business", "openai-codex", old, "max")
    monkeypatch.setattr(
        codex_models, "DEFAULT_CODEX_MODELS", [*codex_models.DEFAULT_CODEX_MODELS, new]
    )
    monkeypatch.setattr(
        "hermes_cli.auth.resolve_codex_runtime_credentials",
        lambda **kwargs: {"api_key": _SIGN_IN},
    )
    reply = {"status": status, "models": []}
    signed = []

    class Reply:
        def __init__(self):
            self.status_code = reply["status"]

        def json(self):
            return {"models": reply["models"]}

    def get(url, *, headers, **kwargs):
        signed.append(headers["Authorization"])
        return Reply()

    monkeypatch.setattr("httpx.get", get)
    project = _project(owner)
    suggestion_id = _suggestion(project, f"model-update:openai-codex:{old}:{new}:2026-11")
    configs = _config_bytes()

    async with TestClient(TestServer(_app())) as client:
        ref = (await _model_update(client))["decision_ref"]
        refused = await _update(client, ref)
        refused_body = await refused.json()
        assert refused.status == 409
        assert refused_body["error"]["code"] == "model_update_unavailable"
        assert _config_bytes() == configs
        assert _record_bytes() is None
        assert _decision(project, suggestion_id)["decision"] == "pending"

        reply.update(status=200, models=[{"slug": new, "priority": 1}])
        applied = await _update(client, ref)
        applied_body = await applied.json()

    assert applied.status == 200
    assert _configured_model("raphael-business") == new
    # The runtime's sign-in reached the provider read, and nothing else kept it.
    assert signed and set(signed) == {f"Bearer {_SIGN_IN}"}
    for kept in (
        json.dumps([refused_body, applied_body]),
        _record_bytes().decode(),
        json.dumps(_receipts(project, suggestion_id)),
        caplog.text,
    ):
        assert _SIGN_IN not in kept


# 8. A request that does not name the capability gets the generic suggestion.
@pytest.mark.asyncio
async def test_without_the_capability_the_row_stays_a_generic_suggestion(
    owner, roles, live_models
):
    from hermes_cli.owner_text import check_owner_text

    project = _project(owner)
    _suggestion(project)

    async with TestClient(TestServer(_app())) as client:
        [generic] = await _feed(client, _FEED)
        [capable] = await _feed(client)

    assert generic["kind"] == "capability"
    assert "actions" not in generic and "practice" not in generic
    # Business operations and Delivery and infrastructure run the current version; the others do not.
    named_title = (
        "A newer AI model version (5.6 instead of 5.5) is ready for: "
        "Business operations, Delivery and infrastructure."
    )
    assert capable == {
        "decision_ref": generic["decision_ref"],
        "kind": "model_update",
        "title": named_title,
        "reason": _REASON,
        "actions": ["update", "later", "keep_current"],
        "practice": False,
    }
    for text in (capable["title"], capable["reason"]):
        for name in ("claude", "sonnet", "anthropic", _CURRENT, _NEWER):
            assert name not in text.lower()
    assert check_owner_text(capable["title"], "title") == named_title
    assert check_owner_text(capable["reason"], "stop_reason_decision") == _REASON


# 9. An accept through the generic route applies nothing.
@pytest.mark.asyncio
async def test_accept_through_the_generic_route_applies_nothing(owner, roles, live_models):
    project = _project(owner)
    suggestion_id = _suggestion(project)
    configs = _config_bytes()

    async with TestClient(TestServer(_app())) as client:
        ref = (await _model_update(client))["decision_ref"]
        accepted = await client.post(
            f"/v1/owner-workspace/decisions/{ref}/accept", json={"reason": "Yes"}
        )
        assert accepted.status == 200
        assert (await _update(client, ref)).status == 404

    assert _decision(project, suggestion_id)["decision"] == "accepted"
    assert _config_bytes() == configs
    assert _record_bytes() is None
    assert _receipts(project, suggestion_id) == []


# 10. A practice Update changes no byte of the configuration and makes one receipt.
@pytest.mark.asyncio
async def test_a_practice_update_changes_nothing_and_makes_one_receipt(
    owner, roles, live_models
):
    project = _project(owner)
    suggestion_id = _suggestion(project, _PRACTICE_SUBJECT)
    configs = _config_bytes()
    revisions = {profile: _revision(profile) for profile in _ROUTES}

    async with TestClient(TestServer(_app())) as client:
        item = await _model_update(client)
        assert (item["practice"], item["reason"]) == (True, _PRACTICE)
        resp = await _update(client, item["decision_ref"])
        body = await resp.json()
        again = await _update(client, item["decision_ref"])

    assert resp.status == 200
    assert body["data"]["message"] == _PRACTICE
    assert again.status == 404
    assert _config_bytes() == configs
    assert {profile: _revision(profile) for profile in _ROUTES} == revisions
    assert _record_bytes() is None
    [receipt] = _receipts(project, suggestion_id)
    assert receipt["practice"] is True
    assert (receipt["from_model"], receipt["to_model"]) == (_CURRENT, _CURRENT)


@pytest.mark.asyncio
async def test_keep_current_reuses_reject_and_applies_nothing(owner, roles, live_models):
    project = _project(owner)
    suggestion_id = _suggestion(project)
    configs = _config_bytes()

    async with TestClient(TestServer(_app())) as client:
        ref = (await _model_update(client))["decision_ref"]
        kept = await client.post(
            f"/v1/owner-workspace/decisions/{ref}/reject", json={"reason": "Keep current"}
        )
        assert kept.status == 200
        assert [item for item in await _feed(client) if item["decision_ref"] == ref] == []

    assert _decision(project, suggestion_id)["decision"] == "rejected"
    assert _config_bytes() == configs
    assert _receipts(project, suggestion_id) == []


def test_every_owner_text_is_fixed_and_names_no_model():
    from hermes_cli import owner_model_updates as updates
    from hermes_cli.owner_text import check_owner_text

    assert not hasattr(updates, "TITLE")
    texts = {
        "reason": updates.REASON,
        "practice": updates.PRACTICE,
        "done": updates.DONE,
        "not_available": updates.NOT_AVAILABLE,
        "not_applied": updates.NOT_APPLIED,
    }
    assert texts == {
        "reason": _REASON,
        "practice": _PRACTICE,
        "done": _DONE,
        "not_available": _NOT_AVAILABLE,
        "not_applied": _NOT_APPLIED,
    }
    for text in texts.values():
        assert check_owner_text(text, "stop_reason_decision") == text
        for name in ("claude", "sonnet", "opus", "gpt", "anthropic", "openai"):
            assert name not in text.lower()


# ---------------------------------------------------------------------------
# The strict reads of the Update (card "Add a strict option to the native
# configuration loader and saver"): the role read and the write read each
# role's own file strictly. The comparison with the released write and the
# fault sweeps by call count run in tests/hermes_cli/test_config_strict_option.py,
# so that this file keeps the owner's time rule.
# ---------------------------------------------------------------------------

_CACHES = (
    hermes_config._LOAD_CONFIG_CACHE,
    hermes_config._LAST_EXPANDED_CONFIG_BY_PATH,
    hermes_config._RAW_CONFIG_CACHE,
)
_EIO = "synthetic input-output error"


def _clear() -> None:
    for cache in _CACHES:
        cache.clear()


def _code(body: dict) -> str | None:
    return (body.get("error") or {}).get("code")


def _event_kinds(project: dict, suggestion_id: str) -> list[str]:
    with contextlib.closing(kanban_db.connect(board=project["board"])) as conn:
        return [row[0] for row in conn.execute(
            "SELECT kind FROM task_events WHERE task_id = ? ORDER BY id", (suggestion_id,)
        )]


async def _update_with(fault) -> tuple[int, dict, list[dict]]:
    """One click on Update with ``fault(patch)`` in place: the answer, then the feed's items."""
    async with TestClient(TestServer(_app())) as client:
        ref = (await _model_update(client))["decision_ref"]
        with pytest.MonkeyPatch.context() as patch:
            fault(patch)
            resp = await _update(client, ref)
            body = await resp.json()
        offered = [item for item in await _feed(client) if item["kind"] == "model_update"]
    return resp.status, body, offered


def _batch_not_applied(answer, project, suggestion_id, configs, record) -> None:
    """Facts point 12: the batch failed after the decision; every file and the record as before."""
    status, body, offered = answer
    assert (status, _code(body)) == (409, "model_update_not_applied"), body
    assert _config_bytes() == configs and _record_bytes() == record
    assert _decision(project, suggestion_id)["decision"] == "accepted" and not offered
    assert _events(project, suggestion_id, "model_update_applied") == []
    assert len(_events(project, suggestion_id, "model_update_not_applied")) == 1


def _failing_open(patch, reader: str, path=None) -> None:
    """An EIO at the next open of ``path`` (raphael-business's file) that ``reader`` of the loader file makes."""
    path = os.fspath(path or get_profile_dir("raphael-business") / "config.yaml")
    left = [1]

    def failing(file, *args, **kwargs):
        if left[0] and isinstance(file, (str, os.PathLike)) and os.fspath(file) == path and (
            sys._getframe(1).f_code.co_name == reader
        ):
            left[0] -= 1
            raise OSError(errno.EIO, _EIO)
        return open(file, *args, **kwargs)

    patch.setattr(hermes_config, "open", failing, raising=False)


@pytest.mark.parametrize("read", ["configuration", "authority"])
@pytest.mark.asyncio
async def test_a_role_that_cannot_be_read_stops_the_update_before_its_decision(
    owner, roles, live_models, read
):
    """Facts points 5 and 10, tests 1 and 2: an unread role is unknown, not absent."""
    from hermes_cli import owner_model_updates as updates

    project = _project(owner)
    suggestion_id = _suggestion(project)
    configs, record = _config_bytes(), _record_bytes()
    kinds, pending = _event_kinds(project, suggestion_id), _decision(project, suggestion_id)
    real_roles_on, real_authority = updates.roles_on, model_policy.configured_assignment_for

    def fault(patch):
        def roles_on(*args, **kwargs):
            with pytest.MonkeyPatch.context() as inner:
                if read == "configuration":
                    _clear()
                    _failing_open(inner, "_load_config_impl")
                else:
                    def authority(profile, *a, **kw):
                        if profile == "raphael-business":
                            raise OSError(errno.EIO, _EIO)
                        return real_authority(profile, *a, **kw)

                    inner.setattr(model_policy, "configured_assignment_for", authority)
                return real_roles_on(*args, **kwargs)

        patch.setattr(updates, "roles_on", roles_on)

    status, body, offered = await _update_with(fault)

    assert (status, _code(body)) == (503, "owner_workspace_unavailable"), body
    assert _config_bytes() == configs and _record_bytes() == record
    assert _event_kinds(project, suggestion_id) == kinds
    assert _decision(project, suggestion_id) == pending and len(offered) == 1


# The released route guard of save_config refuses the defaults' empty route, so
# with "defaults" the batch can only fail by point 12. The loader's last good
# copy keeps the route and can lose an owner-set value set after it.
@pytest.mark.parametrize("served", ["defaults", "last good copy"])
@pytest.mark.asyncio
async def test_the_write_saves_only_the_model_change_when_the_loader_serves_defaults(
    owner, roles, live_models, served
):
    """Facts point 6, test 3: what the loader serves after a read error never becomes a role's file."""
    from hermes_cli import owner_model_updates as updates

    project = _project(owner)
    suggestion_id = _suggestion(project)
    last_good = {}
    for profile in _ON_CURRENT:
        token = set_hermes_home_override(str(get_profile_dir(profile)))
        try:
            last_good[profile] = hermes_config.load_config()
        finally:
            reset_hermes_home_override(token)
        path = get_profile_dir(profile) / "config.yaml"
        owner_set = yaml.safe_load(path.read_bytes())
        owner_set.setdefault("_config_version", hermes_config.DEFAULT_CONFIG["_config_version"])
        owner_set["display"] = {"compact": True}
        path.write_text(yaml.safe_dump(owner_set), encoding="utf-8")
    configs, record = _config_bytes(), _record_bytes()
    real_load, real_write = hermes_config.load_config, updates._write_model

    def fault(patch):
        def write(model, profile, expected_revision):
            def load(*args, **kwargs):
                if kwargs.get("strict"):
                    return real_load(*args, **kwargs)
                if served == "defaults":
                    return copy.deepcopy(hermes_config.DEFAULT_CONFIG)
                return copy.deepcopy(last_good[profile])

            with pytest.MonkeyPatch.context() as inner:
                inner.setattr(hermes_config, "load_config", load)
                return real_write(model, profile, expected_revision)

        patch.setattr(updates, "_write_model", write)

    answer = await _update_with(fault)

    if answer[0] != 200:
        _batch_not_applied(answer, project, suggestion_id, configs, record)
        return
    assert answer[1]["data"]["message"] == _DONE
    saved = _config_bytes()
    for profile in configs:
        if profile in _ON_CURRENT:
            before = yaml.safe_load(configs[profile])
            after = yaml.safe_load(saved[profile])
            assert after == {**before, "model": {**before["model"], "default": _NEWER}}
        else:
            assert saved[profile] == configs[profile]


@pytest.mark.parametrize(
    "reader", ["_load_config_impl", "_read_raw_config_impl"], ids=["load", "re-read"]
)
@pytest.mark.asyncio
async def test_a_file_that_cannot_be_read_at_the_write_fails_the_batch(
    owner, roles, live_models, reader
):
    """Facts points 6 and 12, test 4: a read error at the write saves nothing and fails the batch."""
    from hermes_cli import owner_model_updates as updates

    project = _project(owner)
    suggestion_id = _suggestion(project)
    configs, record = _config_bytes(), _record_bytes()
    real_write = updates._write_model
    path = str(get_profile_dir("raphael-business") / "config.yaml")

    def fault(patch):
        def write(model, profile, expected_revision):
            if profile != "raphael-business":
                return real_write(model, profile, expected_revision)
            hermes_config._LOAD_CONFIG_CACHE.pop(path, None)
            hermes_config._RAW_CONFIG_CACHE.pop(path, None)
            with pytest.MonkeyPatch.context() as inner:
                _failing_open(inner, reader)
                return real_write(model, profile, expected_revision)

        patch.setattr(updates, "_write_model", write)

    _batch_not_applied(await _update_with(fault), project, suggestion_id, configs, record)


# Findings 2 and 3 of the first review (facts points 12 and 24 b, c): the same
# single EIO at the second role's saver re-read, with files whose bytes a
# newline translation would change. The rollback restores them byte for byte.
def _failing_saver_reread(patch, reached: list) -> None:
    """One EIO at raphael-business's re-read in its saver; ``reached`` gets the functions it was opened in."""
    from hermes_cli import owner_model_updates as updates

    real_write = updates._write_model
    path = str(get_profile_dir("raphael-business") / "config.yaml")

    def failing(file, *args, **kwargs):
        if not reached and isinstance(file, (str, os.PathLike)) and os.fspath(file) == path and (
            sys._getframe(1).f_code.co_name == "_read_raw_config_impl"
        ):
            frame, names = sys._getframe(1), []
            while frame is not None:
                names.append(frame.f_code.co_name)
                frame = frame.f_back
            reached.append(names)
            raise OSError(errno.EIO, _EIO)
        return open(file, *args, **kwargs)

    def write(model, profile, expected_revision):
        if profile != "raphael-business":
            return real_write(model, profile, expected_revision)
        hermes_config._LOAD_CONFIG_CACHE.pop(path, None)
        hermes_config._RAW_CONFIG_CACHE.pop(path, None)
        with pytest.MonkeyPatch.context() as inner:
            inner.setattr(hermes_config, "open", failing, raising=False)
            return real_write(model, profile, expected_revision)

    patch.setattr(updates, "_write_model", write)


def _reached_in_the_saver(reached: list) -> None:
    assert len(reached) == 1, reached
    assert {"_read_raw_config_impl", "save_config", "apply_profile_route_batch"} <= set(reached[0]), reached[0]


@pytest.mark.parametrize("extra", ["", "# Équipe — 日本語 ✓\n"], ids=["CRLF", "CRLF, multibyte"])
@pytest.mark.asyncio
async def test_a_failed_batch_restores_crlf_role_files_byte_for_byte(owner, roles, live_models, extra):
    """Finding 2: the batch snapshot and its restore keep CRLF (and the rest of the text) exactly."""
    for profile in _ROUTES:
        path = get_profile_dir(profile) / "config.yaml"
        path.write_bytes((path.read_bytes() + extra.encode("utf-8")).replace(b"\n", b"\r\n"))
    _clear()
    project = _project(owner)
    suggestion_id = _suggestion(project)
    configs, record = _config_bytes(), _record_bytes()
    assert all(b"\r\n" in data and b"\r\n" == data[-2:] for data in configs.values())
    reached: list = []
    answer = await _update_with(lambda patch: _failing_saver_reread(patch, reached))
    _reached_in_the_saver(reached)
    _batch_not_applied(answer, project, suggestion_id, configs, record)


@pytest.mark.parametrize("ending", ["LF", "CRLF"])
@pytest.mark.asyncio
async def test_a_failed_batch_restores_an_existing_record_byte_for_byte(owner, roles, live_models, ending):
    """Finding 3: the rollback restores the prior record's exact bytes; LF is a record as the native writer stores it."""
    from utils import atomic_json_write

    path = model_policy._model_updates_path()
    atomic_json_write(path, {
        "version": model_policy._MODEL_UPDATES_SCHEMA_VERSION,
        "updates": [{
            "provider": _PROVIDER, "from_model": _CURRENT, "to_model": _NEWER,
            "decision_ref": "an-earlier-decision", "approved_at": 1, "state": "rolled_back",
        }],
    })
    if ending == "CRLF":
        path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    project = _project(owner)
    suggestion_id = _suggestion(project)
    configs, record = _config_bytes(), _record_bytes()
    assert record is not None and (b"\r\n" in record) == (ending == "CRLF")
    reached: list = []
    answer = await _update_with(lambda patch: _failing_saver_reread(patch, reached))
    _reached_in_the_saver(reached)
    _batch_not_applied(answer, project, suggestion_id, configs, record)


@pytest.mark.asyncio
async def test_a_role_file_that_cannot_be_read_at_the_batch_snapshot_fails_the_batch(owner, roles, live_models):
    """The exact snapshot read of finding 2 that raises: the batch fails before any file is touched."""
    import io

    for profile in _ROUTES:
        path = get_profile_dir(profile) / "config.yaml"
        path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    _clear()
    project = _project(owner)
    suggestion_id = _suggestion(project)
    configs, record = _config_bytes(), _record_bytes()
    business, real_open, reached = os.fspath(get_profile_dir("raphael-business") / "config.yaml"), io.open, []

    def failing(file, *args, **kwargs):
        if not reached and isinstance(file, (str, os.PathLike)) and os.fspath(file) == business:
            frame, names = sys._getframe(1), []
            while frame is not None:
                names.append(frame.f_code.co_name)
                frame = frame.f_back
            if "apply_profile_route_batch" in names[:3]:  # Path.open <- read_bytes <- the snapshot
                reached.append(names)
                raise OSError(errno.EIO, _EIO)
        return real_open(file, *args, **kwargs)

    answer = await _update_with(lambda patch: patch.setattr(io, "open", failing))
    assert len(reached) == 1 and "save_config" not in reached[0], reached
    _batch_not_applied(answer, project, suggestion_id, configs, record)


# Owner decision 3 of review round one: a route whose provider or effort the
# role's file names by an environment reference. The write keeps the reference
# as text and checks the value it resolves to, as the native loader and saver
# do together. The review's cases, for the Update here and for the undo in the
# web router's tests.
_REFERENCES = {
    "provider": ("model", "provider", "REVIEW_MODEL_PROVIDER"),
    "effort": ("agent", "reasoning_effort", "REVIEW_MODEL_EFFORT"),
}
_REFERRING = "raphael-business"


def _refer_to_the_environment(monkeypatch, profile: str, field: str) -> dict:
    """Name the ``field`` of the role's route by an environment reference; the file it saves."""
    path = get_profile_dir(profile) / "config.yaml"
    before = yaml.safe_load(path.read_bytes())
    before.setdefault("_config_version", hermes_config.DEFAULT_CONFIG["_config_version"])
    section, key, variable = _REFERENCES[field]
    monkeypatch.setenv(variable, before[section][key])
    before[section][key] = "${" + variable + "}"
    path.write_text(yaml.safe_dump(before), encoding="utf-8")
    _clear()
    approved = model_policy.configured_assignment_for(profile)
    assert (approved.provider, approved.reasoning_effort) == (_PROVIDER, "high")
    return before


@pytest.mark.parametrize("field", sorted(_REFERENCES))
@pytest.mark.asyncio
async def test_an_update_keeps_a_route_that_names_its_provider_or_effort_by_reference(
    owner, roles, live_models, monkeypatch, field
):
    project = _project(owner)
    suggestion_id = _suggestion(project)
    ref = ow._owner_decision_ref(owner, authority="recommendation", native_id=suggestion_id)
    before = _refer_to_the_environment(monkeypatch, _REFERRING, field)
    async with TestClient(TestServer(_app())) as client:
        resp = await _update(client, ref)
        body = await resp.json()

    assert (resp.status, _code(body) or body["data"]["message"]) == (200, _DONE)
    after = yaml.safe_load((get_profile_dir(_REFERRING) / "config.yaml").read_bytes())
    assert after == {**before, "model": {**before["model"], "default": _NEWER}}


def _released_write(model: str, profile: str, expected_revision: str) -> str:
    """The released write's steps: the native load, the model changed, the native save by CAS."""
    token = set_hermes_home_override(str(get_profile_dir(profile)))
    try:
        cfg = hermes_config.load_config()
        route = cfg.get("model")
        route = dict(route) if isinstance(route, dict) else {}
        route["default"] = model
        route.pop("context_length", None)
        cfg["model"] = route
        return hermes_config.save_config(cfg, expected_revision=expected_revision)
    finally:
        reset_hermes_home_override(token)


# ---------------------------------------------------------------------------
# Findings 1 and 2 of the second review. Finding 1 (facts points 10, 16, 20 a, b
# and 24 a): a lookup of an existing policy record that fails (ELOOP) inside the
# native authority read of the role selection is a failed read, not a missing
# record. Finding 2 (facts points 8 and 20 c): one read error of a role's file in
# that authority read leaves the ordinary loader's copies as they were.
# ---------------------------------------------------------------------------


def _stored_record() -> None:
    """A record as the native writer stores it after an earlier Update and its undo."""
    from utils import atomic_json_write

    atomic_json_write(model_policy._model_updates_path(), {
        "version": model_policy._MODEL_UPDATES_SCHEMA_VERSION,
        "updates": [{
            "provider": _ROUTES[_REFERRING][0], "from_model": _CURRENT, "to_model": _NEWER,
            "decision_ref": "an-earlier-decision", "approved_at": 1, "state": "rolled_back",
        }],
    })


def _callers(frame) -> list[str]:
    names = []
    while frame is not None:
        names.append(frame.f_code.co_name)
        frame = frame.f_back
    return names


def _failing_record_lookup(patch, reached: list) -> None:
    """One ELOOP at the next lookup (stat) of the policy record; ``reached`` gets the functions it was made in."""
    real_stat, record = os.stat, os.fspath(model_policy._model_updates_path())

    def failing(file, *args, **kwargs):
        if not reached and isinstance(file, (str, os.PathLike)) and os.fspath(file) == record:
            reached.append(_callers(sys._getframe(1)))
            raise OSError(errno.ELOOP, os.strerror(errno.ELOOP), record)
        return real_stat(file, *args, **kwargs)

    patch.setattr(os, "stat", failing)


def _record_lookups(patch, looked: list) -> None:
    """Each lookup (stat) of the policy record runs as is; ``looked`` gets where it was made and the error it met."""
    real_stat, record = os.stat, os.fspath(model_policy._model_updates_path())

    def looking(file, *args, **kwargs):
        if not (isinstance(file, (str, os.PathLike)) and os.fspath(file) == record):
            return real_stat(file, *args, **kwargs)
        try:
            result = real_stat(file, *args, **kwargs)
        except OSError as exc:
            looked.append((_callers(sys._getframe(1)), type(exc)))
            raise
        looked.append((_callers(sys._getframe(1)), None))
        return result

    patch.setattr(os, "stat", looking)


def _during_the_role_selection(patch, fault, reached: list) -> None:
    """``fault(inner, reached)`` for the duration of the shared role selection only."""
    from hermes_cli import owner_model_updates as updates

    real_roles_on = updates.roles_on

    def roles_on(*args, **kwargs):
        with pytest.MonkeyPatch.context() as inner:
            fault(inner, reached)
            return real_roles_on(*args, **kwargs)

    patch.setattr(updates, "roles_on", roles_on)


def _in_the_authority(names: list[str]) -> bool:
    return {"_load_model_updates", "configured_assignment_for", "roles_on"} <= set(names)


@pytest.mark.asyncio
async def test_a_failed_lookup_of_the_record_in_the_authority_read_stops_the_update_before_its_decision(
    owner, roles, live_models
):
    project = _project(owner)
    suggestion_id = _suggestion(project)
    _stored_record()
    configs, record = _config_bytes(), _record_bytes()
    kinds, pending = _event_kinds(project, suggestion_id), _decision(project, suggestion_id)
    reached: list = []

    status, body, offered = await _update_with(
        lambda patch: _during_the_role_selection(patch, _failing_record_lookup, reached)
    )

    assert len(reached) == 1 and _in_the_authority(reached[0]), reached
    assert (status, _code(body)) == (503, "owner_workspace_unavailable"), body
    assert record is not None and _config_bytes() == configs and _record_bytes() == record
    assert _event_kinds(project, suggestion_id) == kinds
    assert _decision(project, suggestion_id) == pending and len(offered) == 1


@pytest.mark.asyncio
async def test_a_record_that_is_truly_missing_in_the_authority_read_is_no_record_and_the_update_applies(
    owner, roles, live_models
):
    project = _project(owner)
    suggestion_id = _suggestion(project)
    assert _record_bytes() is None
    looked: list = []

    status, body, offered = await _update_with(
        lambda patch: _during_the_role_selection(patch, _record_lookups, looked)
    )

    in_the_authority = [error for names, error in looked if _in_the_authority(names)]
    assert in_the_authority and set(in_the_authority) == {FileNotFoundError}, looked
    assert (status, body["data"]["message"]) == (200, _DONE), body
    assert _decision(project, suggestion_id)["decision"] == "accepted" and not offered
    assert [profile for profile in _ROUTES if _configured_model(profile) == _NEWER] == list(_ON_CURRENT)
    assert [(entry["from_model"], entry["to_model"], entry["state"]) for entry in model_policy.read_model_updates()] == [
        (_CURRENT, _NEWER, "active")
    ]


_DENIED = "rm -rf ~/the-owners-files"


def _failing_authority_open(patch, reached: list) -> None:
    """One EIO at the next open of raphael-business's file that the native authority read makes."""
    real_open, path = open, os.fspath(get_profile_dir("raphael-business") / "config.yaml")

    def failing(file, *args, **kwargs):
        if not reached and isinstance(file, (str, os.PathLike)) and os.fspath(file) == path:
            names = _callers(sys._getframe(1))
            if "configured_assignment_for" in names:
                reached.append(names)
                raise OSError(errno.EIO, _EIO)
        return real_open(file, *args, **kwargs)

    patch.setattr(hermes_config, "open", failing, raising=False)


@pytest.mark.asyncio
async def test_a_read_error_in_the_authority_read_leaves_the_ordinary_settings_of_the_role(
    owner, roles, live_models
):
    project = _project(owner)
    suggestion_id = _suggestion(project)
    path = get_profile_dir("raphael-business") / "config.yaml"
    path.write_text(yaml.safe_dump({**yaml.safe_load(path.read_text()), "approvals": {"deny": [_DENIED]}}))
    token = set_hermes_home_override(str(path.parent))
    try:
        warm = hermes_config.load_config()  # The ordinary settings the running process holds.
    finally:
        reset_hermes_home_override(token)
    assert warm["approvals"]["deny"] == [_DENIED]
    configs, record = _config_bytes(), _record_bytes()
    kinds, pending = _event_kinds(project, suggestion_id), _decision(project, suggestion_id)
    reached: list = []

    status, body, offered = await _update_with(
        lambda patch: _during_the_role_selection(patch, _failing_authority_open, reached)
    )

    assert len(reached) == 1 and {"_load_config_impl", "configured_assignment_for", "roles_on"} <= set(reached[0])
    assert (status, _code(body)) == (503, "owner_workspace_unavailable"), body
    assert _config_bytes() == configs and _record_bytes() == record
    assert _event_kinds(project, suggestion_id) == kinds
    assert _decision(project, suggestion_id) == pending and len(offered) == 1
    # The fault is gone and no cache was cleared: the next ordinary load still has the file's settings.
    token = set_hermes_home_override(str(path.parent))
    try:
        after = hermes_config.load_config()
    finally:
        reset_hermes_home_override(token)
    assert after["approvals"]["deny"] == [_DENIED] and after == warm
