"""Plan tests 10 to 12 of the hourly owner write check, against the API server app built as the
listener builds it: ``APIServerAdapter.connect()``, with its middleware in its order and its route
table with each ``/p/{profile}`` mirror, serving a real loopback port from this test's temporary
home. Every probe is the check's own request, sent by its own sender to the address its own
listener reader gives, with each serving profile's own key from that profile's own .env.

Each control applies a test's own check to a case where it must fail: a real write through the
same listener, a permitted route with the right key, and a job that does not keep its state.

The Claude organization sign-in check (card 3959) runs here with the coding worker's real
read-only credential selection in this home and the provider adapter's real request build, on the
pinned SDK whose own HTTP transport connects only to a synthetic network: no request leaves the
process.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import socket
import sqlite3
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import h11
import httpcore
import httpx
import pytest
import yaml

pytest.importorskip("aiohttp")

from agent import anthropic_adapter  # noqa: E402
from agent.secret_sources.base import FetchResult, SecretSource  # noqa: E402
from gateway.config import PlatformConfig  # noqa: E402
from gateway.platforms.api_server import APIServerAdapter  # noqa: E402
from hermes_cli import kanban_db, owner_workspace as ow, owner_write_watch as watch  # noqa: E402
from hermes_constants import (  # noqa: E402
    get_hermes_home,
    reset_hermes_home_override,
    set_hermes_home_override,
)

START = datetime(2026, 10, 5, 9, 0, tzinfo=timezone.utc)
HOUR = timedelta(hours=1)
PLANNER = "raphael-planner"
# Each serving profile's own key, only ever a request's bearer.
DEFAULT_KEY = "probe-default-" + "7c41e9a2" * 4
PLANNER_KEY = "probe-planner-" + "d2b85f06" * 4
WRONG_KEY = "probe-wrong-" + "39e0a7c4" * 4
DECISION_ROUTES = tuple(
    f"POST /v1/owner-workspace/decisions/{{decision_ref}}/{action}"
    for action in ("accept", "reject", "defer")
)
RELEASE_ROUTES = tuple(
    f"POST /v1/owner-workspace/release/{{batch_id}}/{action}" for action in ("accept", "defer", "start")
)
# The default profile's other probed routes, and the Decisions feed the owner app reads.
OTHER_ROUTES = (
    "GET /v1/owner-workspace/decisions", "POST /v1/runs", "POST /v1/runs/{run_id}/approval",
    "POST /v1/owner-workspace/projects/{slug}/repository/check",
    "POST /v1/owner-workspace/projects/{slug}/repository/connect",
    "POST /v1/owner-workspace/decisions/{ref}/inputs/{n}",
) + RELEASE_ROUTES
[DECISIONS] = [probe for probe in watch.PROBES["default"] if probe.name == "decisions"]
RELEASE = [probe for probe in watch.PROBES["default"] if "/owner-workspace/release/" in probe.path]
# The plan's stores, as paths in the home; each board is every kanban.db found there.
STORES = ("projects.db", "response_store.db", "cron/jobs.json", "cron/executions.db",
          "cron/delivery_records.db")
_EVIDENCE = {
    "schema_version": 1,
    "need": "The workshop outline needs current public evidence.",
    "expected_benefit": "Keep the owner-facing advice current.",
    "requested_scope": {flag: False for flag in kanban_db.RECOMMENDATION_SCOPE_FLAGS},
    "risks": "Low",
    "cost": "No added cost",
    "rollback": "Remove the staged skill configuration.",
}
_SQLITE = b"SQLite format 3\x00"
WATCH_JOB = "a1b2c3d4e5f6"
WORKER = "raphael-claude-worker"
REFUSED_TEXT = "The Claude organization is refusing Raphael's sign-in, so please check the payment."
RECOVERED_TEXT = "Raphael can sign in to Claude again."
# Synthetic sign-ins in the shapes the Anthropic route tells apart; never a real value.
SIGN_IN = "sk-ant-oat01-SYNTHETIC-SECRET-" + "5e1c0ad4" * 5
CONSOLE_KEY = "sk-ant-api03-SYNTHETIC-SECRET-" + "b8d1f0e2" * 5
PROCESS_ONLY = "sk-ant-oat01-SYNTHETIC-PROCESS-ONLY-" + "0f3b9d27" * 5
RAW_ERROR = "RAW-PROVIDER-ERROR-7f3a91"
MESSAGE = {"id": "msg_01XFDUDYJgAACzvnptvVoYEL", "type": "message", "role": "assistant",
           "model": "claude-haiku-5-5", "content": [{"type": "text", "text": "OK"}],
           "stop_reason": "end_turn", "stop_sequence": None, "usage": {"input_tokens": 21, "output_tokens": 2}}
REFUSAL = {"type": "error", "request_id": "req_011CZ8",
           "error": {"type": "permission_error",
                     "message": f"OAuth authentication is currently not allowed for this organization. {RAW_ERROR}",
                     "details": {"error_code": "oauth_not_allowed_for_organization"}}}
# HTTP 200 answers the pinned SDK hands back as a Message without validating them, and a 206.
MALFORMED = {"usage-empty": (200, {**MESSAGE, "usage": {}}),
             "usage-not-usage": (200, {**MESSAGE, "usage": "21 tokens"}),
             "block-without-text": (200, {**MESSAGE, "content": [{"type": "text"}]}),
             "block-unknown": (200, {**MESSAGE, "content": [{"type": "speech", "text": "OK"}]}),
             "stop-reason-invalid": (200, {**MESSAGE, "stop_reason": "finished"}),
             "206": (206, MESSAGE)}
# HTTP 200 answers the Message schema accepts only by coercing a field's type, ones holding a NaN or
# an infinity, which is no JSON though Python's decoder (and so the SDK's) reads it, and one naming a
# field twice, whose reading depends on the decoder.
COERCED = {"usage-tokens-text": (200, {**MESSAGE, "usage": {"input_tokens": "21", "output_tokens": 2}}),
           "usage-tokens-true": (200, {**MESSAGE, "usage": {"input_tokens": 21, "output_tokens": True}}),
           "usage-tokens-float": (200, {**MESSAGE, "usage": {"input_tokens": 21.0, "output_tokens": 2}}),
           "nan-beside-the-message": (200, {**MESSAGE, "seconds": float("nan")}),
           "infinity-in-the-usage": (200, {**MESSAGE, "usage": {**MESSAGE["usage"], "seconds": float("inf")}}),
           "type-named-twice": (200, '{"type": "error", ' + json.dumps(MESSAGE)[1:])}
# The exact refusal envelope with a NaN or an infinity beside its fields (no JSON), or after another
# ``error`` of the same name.
NON_JSON_REFUSAL = {
    "nan": {**REFUSAL, "seconds": float("nan")},
    "infinity": {**REFUSAL, "error": {**REFUSAL["error"], "seconds": float("inf")}},
    "-infinity": {**REFUSAL, "error": {**REFUSAL["error"],
                                       "details": {**REFUSAL["error"]["details"], "seconds": float("-inf")}}},
    "error-named-twice": '{"error": {"type": "authentication_error"}, ' + json.dumps(REFUSAL)[1:],
}
REAL_LOGIN = watch._claude_login


def _free_port() -> int:
    with contextlib.closing(socket.socket()) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _settings(root: Path, port: int, permitted=None) -> None:
    """The root profile's own config.yaml: the listener's port, the owner workspace switched on and,
    when given, the permitted-route list."""
    api_server = {"enabled": True, "port": port, "owner_workspace": {"enabled": True}}
    if permitted is not None:
        api_server["allowed_routes"] = list(permitted)
    (root / "config.yaml").write_text(yaml.safe_dump({"gateway": {"api_server": api_server}}),
                                      encoding="utf-8")


@pytest.fixture
def home(tmp_path, monkeypatch):
    """The temporary home: the root (default) profile with its port, its own key and the owner
    workspace switched on; the planner profile with its own key; one owner Project with one pending
    suggestion; an empty scheduled-jobs store; one execution with its delivery record."""
    from cron import delivery_record, executions, jobs

    root = get_hermes_home()
    for name in ("API_SERVER_HOST", "API_SERVER_PORT"):
        monkeypatch.delenv(name, raising=False)
    # gateway.run pins its config home at import; read this test's home instead.
    monkeypatch.setattr("gateway.run._hermes_home", root)
    port = _free_port()
    _settings(root, port)
    (root / ".env").write_text(f"API_SERVER_KEY={DEFAULT_KEY}\n", encoding="utf-8")
    planner = root / "profiles" / PLANNER
    planner.mkdir(parents=True)
    (planner / ".env").write_text(f"API_SERVER_KEY={PLANNER_KEY}\n", encoding="utf-8")

    owner = ow.resolve_owner_context()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ow, "_confirm", lambda *_args, **_kwargs: {"approved": True})
        project = ow.bootstrap(owner, idempotency_key="setup-probes", name="Workshop Pilot")
    assert project["ok"] is True
    with contextlib.closing(kanban_db.connect(board=project["board"])) as conn:
        suggestion = kanban_db.create_recommendation(
            conn,
            project_id=project["project_id"],
            target_profile=PLANNER,
            recommendation_kind="skill",
            recommendation_subject_id="workshop-research",
            recommendation_label="Add workshop research support",
            recommendation_rationale="The current milestone needs public-source research.",
            recommendation_evidence=_EVIDENCE,
            provenance_authority="project-steward",
        )

    jobs.save_jobs([])
    row = executions.create_execution("0" * 12, source="schedule")
    executions.finish_execution(row["id"], success=True)
    with delivery_record.recording(row["id"], "0" * 12):
        recorder = delivery_record.active_recorder()
        recorder.begin("Earlier report", [], [{"platform": "telegram", "chat_id": "-100100000001"}])
        recorder.next_target()
        recorder.note_sent(True)

    page_check = tmp_path / "page-check.sh"
    page_check.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    return SimpleNamespace(root=root, planner=planner, port=port, owner=owner, project=project,
                           suggestion=suggestion, page_check=page_check)


@contextlib.asynccontextmanager
async def listening(home):
    """The API server built and served as the listener builds it: one adapter bound to the gateway's
    multiplexing runner (so /p/<profile> enters that profile), then connect()."""
    adapter = APIServerAdapter(PlatformConfig(
        enabled=True, extra={"host": "127.0.0.1", "port": home.port, "key": DEFAULT_KEY}))
    adapter.gateway_runner = SimpleNamespace(
        config=SimpleNamespace(multiplex_profiles=True, multiplex_profile_allowlist=None),
        adapters={}, _profile_adapters={}, _draining=False, _external_drain_active=False,
    )
    try:
        assert await adapter.connect()
        yield adapter
    finally:
        await adapter.disconnect()


def _registered(method, path):
    """The deployed route policy with every Automations, Connections and Models route registered
    for its scope: these indirect signals send no request and are not under test here."""
    scopes = {(signal.method, signal.path): signal.scope for signal in watch.SIGNALS}
    return SimpleNamespace(required_scope=scopes.get((method, path)))


def _job(profile, profile_home, page_check, moment, **claude):
    """One hourly run of ``profile``'s own job in that profile's own home: its key from its own
    .env, its own state file, the address from the root profile's listener settings, and real
    requests by the check's own sender. Each message counts as delivered. ``claude`` gives the run
    its job id and the sign-in check's outcome; without it the run has no job id and no check."""
    token = set_hermes_home_override(profile_home)
    try:
        return watch.run(str(page_check), profile=profile, run_page_check=lambda _path: watch.PASS,
                         route_policy=_registered, delivery_state=lambda _announced: "delivered",
                         now=lambda: moment, **claude)
    finally:
        reset_hermes_home_override(token)


def _send(probe, key):
    """The check's own request for ``probe``, by its own sender, to its own listener address."""
    return watch._probe(probe, watch._listener_base(), key, watch._http_send, lambda: START)


def _rows(path: Path):
    """One SQLite store's version, schema and rows, read through a read-only connection."""
    with contextlib.closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as conn:
        schema = conn.execute("SELECT type, name, sql FROM sqlite_master ORDER BY type, name").fetchall()
        rows = {name: sorted(map(repr, conn.execute(f'SELECT * FROM "{name}"')))
                for kind, name, sql in schema
                if kind == "table" and not (sql or "").upper().startswith("CREATE VIRTUAL")}
        return conn.execute("PRAGMA user_version").fetchone()[0], schema, rows


def _stores(root: Path) -> dict:
    """Every file in the home: each SQLite store as its rows, every other file as its bytes. Left
    out: SQLite's own side files, which a read alone may create or change, and the check's own
    state and report files."""
    snapshot = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name.endswith(("-wal", "-shm", "-journal")) \
                or path.name in (watch.STATE_FILE, watch.REPORT_FILE):
            continue
        content = path.read_bytes()
        is_store = path.suffix == ".db" or content.startswith(_SQLITE)
        snapshot[path.relative_to(root).as_posix()] = _rows(path) if is_store else content
    return snapshot


def _changed(before: dict, after: dict) -> list:
    return sorted(name for name in before.keys() | after.keys() if before.get(name) != after.get(name))


def _pending(home) -> tuple:
    """The suggestion's lifecycle and decision records read afresh, and the owner's Decisions feed."""
    with contextlib.closing(kanban_db.connect(board=home.project["board"])) as conn:
        row = conn.execute("SELECT * FROM tasks WHERE id = ?", (home.suggestion,)).fetchone()
        decided = conn.execute(
            "SELECT COUNT(*) FROM task_events WHERE task_id = ? AND kind = 'recommendation_decided'",
            (home.suggestion,)).fetchone()[0]
    feed = [item["kind"] for item in ow.list_owner_decisions(home.owner)["data"]]
    return kanban_db.recommendation_lifecycle_snapshot(row)["decision"], decided, feed


def _answers(*homes) -> dict:
    """Each probe's outcome, status and code, from each job's own report."""
    return {check["name"]: (check["outcome"], check["status"], check["code"])
            for profile_home in homes
            for check in json.loads((profile_home / watch.REPORT_FILE).read_text())["checks"]
            if check["method"] == "POST"}


async def _probe_every_route(home) -> list:
    """Both serving profiles' jobs, one hourly run each: every probe the check has."""
    return [await asyncio.to_thread(_job, profile, profile_home, home.page_check, START)
            for profile, profile_home in (("default", home.root), (PLANNER, home.planner))]


@pytest.mark.asyncio
async def test_10_no_probe_changes_state(home):
    """10. No probe changes state: build the API server app exactly as the listener does (middleware
    order and route table), in a temporary home with the owner workspace switched on and one pending
    suggestion. Run every probe and prove every store is unchanged (projects, each board, response
    store, scheduled jobs, delivery records) and the suggestion is still pending."""
    async with listening(home) as adapter:
        adapter._response_store.put("resp_kept", {"id": "resp_kept", "object": "response", "output": []})
        before = _stores(home.root)
        outcomes = await _probe_every_route(home)
        after = _stores(home.root)

    # Every probe ran and got its exact healthy answer, from behind the key check.
    assert [(outcome.code, outcome.kind) for outcome in outcomes] == [(0, "active"), (0, "active")]
    assert _answers(home.root, home.planner) == {
        probe.name: (watch.PASS, probe.status, probe.code)
        for table in watch.PROBES.values() for probe in table
    }
    boards = [name for name in before if name.endswith("kanban.db")]
    assert kanban_db.kanban_db_path(board=home.project["board"]).relative_to(home.root).as_posix() in boards
    assert set(STORES) <= set(before)
    assert _changed(before, after) == []
    assert _pending(home) == ("pending", 0, ["capability"])


@pytest.mark.asyncio
async def test_10_control_a_real_write_is_caught(home):
    """Control for 10: after every probe, one real write through the same listener (the probe's own
    request with the Decisions feed's real key) is caught by the same comparison, and the suggestion
    is no longer pending, so both checks of test 10 fail on a write."""
    async with listening(home) as adapter:
        adapter._response_store.put("resp_kept", {"id": "resp_kept", "object": "response", "output": []})
        before = _stores(home.root)
        await _probe_every_route(home)
        [ref] = [item["decision_ref"] for item in ow.list_owner_decisions(home.owner)["data"]]
        base = watch._listener_base()
        status, _ = await asyncio.to_thread(
            watch._http_send, DECISIONS.method, base + DECISIONS.path.replace(watch._DECISION, ref),
            DECISIONS.body, DEFAULT_KEY)
        after = _stores(home.root)

    assert status == 200
    board = kanban_db.kanban_db_path(board=home.project["board"]).relative_to(home.root).as_posix()
    assert _changed(before, after) == [board]
    assert _pending(home) == ("deferred", 1, [])


def _spy_on_the_lookup(monkeypatch) -> list:
    """Record each entry into the suggestion lookup, which then runs as before."""
    entered, lookup = [], ow._owner_pending_suggestion

    def recorded(ctx, decision_ref):
        entered.append(decision_ref)
        return lookup(ctx, decision_ref)

    monkeypatch.setattr(ow, "_owner_pending_suggestion", recorded)
    return entered


@pytest.mark.asyncio
async def test_11_the_refusal_runs_before_the_lookup(home, monkeypatch):
    """11. The refusal runs before the lookup: with the decision routes left out of the permitted
    list, the probe gets 403 route_not_allowed and the suggestion lookup is never entered; with a
    wrong key it gets 401 and no lookup."""
    entered = _spy_on_the_lookup(monkeypatch)
    async with listening(home):
        _settings(home.root, home.port, OTHER_ROUTES)
        refused = await asyncio.to_thread(_send, DECISIONS, DEFAULT_KEY)
        assert (refused.status, refused.code, refused.outcome) == (403, "route_not_allowed", watch.FAIL)
        assert entered == []

        _settings(home.root, home.port, OTHER_ROUTES + DECISION_ROUTES)
        wrong_key = await asyncio.to_thread(_send, DECISIONS, WRONG_KEY)
        assert (wrong_key.status, wrong_key.code, wrong_key.outcome) == (401, "gateway_auth_failed", watch.FAIL)
        assert entered == []
    assert _pending(home) == ("pending", 0, ["capability"])


@pytest.mark.asyncio
async def test_11_control_a_permitted_route_reaches_the_lookup(home, monkeypatch):
    """Control for 11: with the decision routes permitted and the right key, the same probe enters
    the suggestion lookup and gets its healthy answer, so the spy of test 11 sees a lookup that
    runs."""
    entered = _spy_on_the_lookup(monkeypatch)
    async with listening(home):
        _settings(home.root, home.port, OTHER_ROUTES + DECISION_ROUTES)
        healthy = await asyncio.to_thread(_send, DECISIONS, DEFAULT_KEY)

    assert (healthy.status, healthy.code, healthy.outcome) == (404, "decision_not_found", watch.PASS)
    assert entered == [watch._DECISION]


@pytest.mark.asyncio
async def test_release_probes_pass_against_the_real_release_routes(home):
    """Each release probe gets 400 invalid_argument from the real release route, which refuses the
    batch id 0 before any read, reservation or action."""
    assert len(RELEASE) == 3
    async with listening(home):
        _settings(home.root, home.port, OTHER_ROUTES + DECISION_ROUTES)
        sent = [await asyncio.to_thread(_send, probe, DEFAULT_KEY) for probe in RELEASE]

    assert [(r.status, r.code, r.outcome) for r in sent] == [(400, "invalid_argument", watch.PASS)] * 3


@pytest.mark.asyncio
async def test_a_release_route_missing_from_the_allowlist_fails_its_probe(home):
    """With one release route left out of the permitted list, that route's probe gets 403
    route_not_allowed and fails, and the other two release probes still pass."""
    assert len(RELEASE) == 3
    async with listening(home):
        for left_out, probe in zip(RELEASE_ROUTES, RELEASE):
            permitted = tuple(route for route in OTHER_ROUTES if route != left_out)
            _settings(home.root, home.port, permitted + DECISION_ROUTES)
            sent = {p.name: await asyncio.to_thread(_send, p, DEFAULT_KEY) for p in RELEASE}
            assert (sent[probe.name].status, sent[probe.name].code, sent[probe.name].outcome) == (
                403, "route_not_allowed", watch.FAIL)
            assert [r.outcome for name, r in sent.items() if name != probe.name] == [watch.PASS] * 2


async def _replay(home, *, keep_state=True, claude=None) -> list:
    """The default profile's job, hourly: one run with the decision routes permitted, then 44 runs
    with a permitted list without them, then the list restored and one more run. ``(hour, outcome)``
    with hour 0 the first run after the change. ``claude(hour)``, when given, is that hour's sign-in
    verdict, injected with the watch job's id."""
    outcomes = []
    for hour in range(-1, 45):
        _settings(home.root, home.port, OTHER_ROUTES if 0 <= hour < 44 else OTHER_ROUTES + DECISION_ROUTES)
        if not keep_state:
            watch.state_path().unlink(missing_ok=True)
        hourly = {} if claude is None else {"job_id": WATCH_JOB, "claude_login": lambda verdict=claude(hour): verdict}
        outcome = await asyncio.to_thread(_job, "default", home.root, home.page_check, START + hour * HOUR, **hourly)
        outcomes.append((hour, outcome))
    return outcomes


def _assert_one_alert_then_one_recovery(outcomes) -> None:
    assert all(outcome.code == 0 for _, outcome in outcomes)
    (_, ready), *replay = outcomes
    assert ready.kind == "active"
    assert [(hour, outcome.kind) for hour, outcome in replay if outcome.text] == [(0, "alert"), (44, "recovery")]
    alert, recovery = replay[0][1].text, replay[44][1].text
    assert alert.splitlines()[1:] == [f"- {DECISIONS.label}: answered 403 route_not_allowed"]
    assert "The failure lasted 1 d 20 h (2026-10-05 09:00 UTC to 2026-10-07 05:00 UTC)." in recovery


@pytest.mark.asyncio
async def test_12_the_44_hour_replay(home):
    """12. The 44-hour replay: a permitted list without the three decision routes for 44 simulated
    hours, then restored, gives exactly one alert at the first run and one recovery at the first run
    after the fix."""
    async with listening(home):
        outcomes = await _replay(home)
    _assert_one_alert_then_one_recovery(outcomes)


@pytest.mark.asyncio
async def test_12_control_a_job_that_forgets_its_state_alerts_every_hour(home):
    """Control for 12: the same replay by a job whose state file is gone before each run alerts at
    each of the 44 runs and never sends a recovery, so the check of test 12 fails on it."""
    async with listening(home):
        outcomes = await _replay(home, keep_state=False)
    assert [outcome.kind for _, outcome in outcomes] == ["active"] + ["alert"] * 44 + ["active"]
    with pytest.raises(AssertionError):
        _assert_one_alert_then_one_recovery(outcomes)


# The Claude organization sign-in check (card 3959, facts points 7 to 13, 20 and 23 to 27).

def _refused_then_restored(hour):
    return watch.REFUSED if 0 <= hour < 44 else watch.OK


def _assert_the_sentences_ride_on_the_route_messages(outcomes) -> None:
    """The refusal sentence on its own last line of the hour-0 alert and the recovery sentence on its
    own last line of the hour-44 recovery; the route texts and timing are test 12's."""
    assert [(hour, outcome.text.splitlines()[-1]) for hour, outcome in outcomes if outcome.text][1:] == [
        (0, REFUSED_TEXT), (44, RECOVERED_TEXT)]
    _assert_one_alert_then_one_recovery([
        (hour, watch.Outcome(outcome.code, outcome.kind,
                             outcome.text.removesuffix("\n" + REFUSED_TEXT).removesuffix("\n" + RECOVERED_TEXT)))
        for hour, outcome in outcomes])


@pytest.mark.asyncio
async def test_12_the_44_hour_replay_with_the_sign_in_refused_and_restored(home):
    """Points 16 and 20: the provider outcome injected in the hourly fixture: refused from hour 0 and
    signed in again at hour 44, in the same runs as the route alert and recovery. Each of the two
    outputs is test 12's route text unchanged, then the sentence on its own line; every other run is
    silent, and each route assertion of test 12 holds."""
    async with listening(home):
        outcomes = await _replay(home, claude=_refused_then_restored)
    _assert_the_sentences_ride_on_the_route_messages(outcomes)


@pytest.mark.asyncio
async def test_12_control_a_job_that_forgets_its_state_sends_the_sentence_every_hour(home):
    """Control for the combined replay: a job whose state file is gone before each run sends the
    refusal sentence at each of the 44 runs, so the check of the combined replay fails on it."""
    async with listening(home):
        outcomes = await _replay(home, keep_state=False, claude=_refused_then_restored)
    assert [outcome.text.endswith("\n" + REFUSED_TEXT) for hour, outcome in outcomes if 0 <= hour < 44] == [True] * 44
    with pytest.raises(AssertionError):
        _assert_the_sentences_ride_on_the_route_messages(outcomes)


@pytest.fixture(autouse=True)
def no_provider_request(monkeypatch):
    """Point 27: a run that is not a probe test's own gets no provider request."""
    monkeypatch.setattr(watch, "_claude_login", lambda: watch.UNKNOWN)


class _Stream(httpcore.NetworkStream):
    """One synthetic connection. What the client writes is read as HTTP/1.1; the first read after a
    complete request answers it with the provider's answer, or raises the provider's fault."""

    def __init__(self, provider):
        self.provider, self.closed, self.request, self.out = provider, False, None, b""
        self.server, self.parts = h11.Connection(h11.SERVER), None

    def write(self, buffer, timeout=None):
        if not buffer:  # the client marks the end of a sized body with no bytes
            return
        self.provider.writes.append(buffer)
        self.server.receive_data(buffer)
        while True:
            event = self.server.next_event()
            if event is h11.NEED_DATA or event is h11.PAUSED:
                return
            if isinstance(event, h11.Request):
                self.parts = [event, b""]
            elif isinstance(event, h11.Data):
                self.parts[1] += event.data
            elif isinstance(event, h11.EndOfMessage):
                head, content = self.parts
                self.request = httpx.Request(
                    head.method.decode(), "https://api.anthropic.com" + head.target.decode(),
                    headers=[(name.decode(), value.decode()) for name, value in head.headers], content=content)
                self.provider.requests.append(self.request)
                return

    def read(self, max_bytes, timeout=None):
        if self.request is not None:
            request, self.request = self.request, None
            answer = self.provider.answer_with(request)
            sized = answer.status_code not in (204, 304)
            headers = [(name, value) for name, value in answer.headers.items()
                       if name.lower() not in ("content-length", "transfer-encoding")]
            if sized:
                headers.append(("content-length", str(len(answer.content))))
            self.out = self.server.send(h11.Response(status_code=answer.status_code, headers=headers))
            if sized and answer.content:
                self.out += self.server.send(h11.Data(data=answer.content))
            self.out += self.server.send(h11.EndOfMessage())
        data, self.out = self.out[:max_bytes], self.out[max_bytes:]
        return data

    def start_tls(self, ssl_context, server_hostname=None, timeout=None):
        self.provider.tls.append(server_hostname)
        self.provider.handshaking()
        return self

    def get_extra_info(self, info):
        return None

    def close(self):
        self.closed = True


class _Provider(httpcore.NetworkBackend):
    """The synthetic network under every httpx transport: each address other than this test's own
    loopback listener, each connection, each write and each request; each client the adapter built
    and its arguments. Only the provider's host answers, with ``answer_with``; ``connecting`` and
    ``handshaking`` run while a connection to it, and its TLS, are being made."""

    def __init__(self):
        self.addresses, self.streams, self.tls, self.writes, self.requests = [], [], [], [], []
        self.clients, self.built = [], []
        self.answer_with = _answer(200, MESSAGE)
        self.connecting = self.handshaking = lambda: None
        self.loopback = httpcore.SyncBackend()

    def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        if host == "127.0.0.1":  # the watch's own probes to this test's listener
            return self.loopback.connect_tcp(host, port, timeout, local_address, socket_options)
        self.addresses.append((host, port))
        if host != "api.anthropic.com":
            raise httpcore.ConnectError("no network here")
        stream = _Stream(self)
        self.streams.append(stream)
        self.connecting()
        return stream

    def connect_unix_socket(self, path, timeout=None, socket_options=None):
        raise httpcore.ConnectError("no such socket")

    def sleep(self, seconds):
        time.sleep(seconds)


class _SDK:
    """The pinned SDK as the adapter loads it, keeping each client it builds and its arguments."""

    def __init__(self, sdk, provider):
        self._sdk, self._provider = sdk, provider

    def __getattr__(self, name):
        return getattr(self._sdk, name)

    def Anthropic(self, **kwargs):  # noqa: N802 - the SDK's own name
        client = self._sdk.Anthropic(**kwargs)
        self._provider.clients.append(client)
        self._provider.built.append(kwargs)
        return client


def _answer(status, body, content_type="application/json", headers=None):
    content = body if isinstance(body, str) else json.dumps(body)
    return lambda request: httpx.Response(status, content=content.encode("utf-8"),
                                          headers={"content-type": content_type, **(headers or {})})


def _raises(error):
    def answer(request):
        raise error(f"synthetic transport fault {RAW_ERROR}")
    return answer


@pytest.fixture
def provider(monkeypatch):
    """The pinned SDK as the adapter loads it, on the synthetic network: every connection its own
    HTTP transport makes is the provider's, with no proxy; the SDK counts as installed."""
    from tools import lazy_deps

    sdk = pytest.importorskip("anthropic")
    fake = _Provider()
    available = lazy_deps.is_available
    for name in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("httpcore._sync.connection_pool.SyncBackend", lambda: fake)
    monkeypatch.setattr(anthropic_adapter, "_anthropic_sdk", _SDK(sdk, fake))
    monkeypatch.setattr(anthropic_adapter, "_claude_code_version_cache", "2.1.0")
    monkeypatch.setattr(lazy_deps, "is_available",
                        lambda feature, *args, **kwargs: feature == "provider.anthropic" or available(feature, *args, **kwargs))
    return fake


def _profile_scope(profile_home, reader):
    from agent.secret_scope import build_profile_secret_scope
    from hermes_cli.model_update_check import _in_scope

    return _in_scope(profile_home, build_profile_secret_scope(profile_home), reader)


def _grant(token=SIGN_IN, auth_type="oauth", source="manual"):
    return {"id": "synthetic-claude-org", "label": "synthetic Claude organization", "auth_type": auth_type,
            "priority": 0, "source": source, "access_token": token, "base_url": "https://api.anthropic.com"}


def _store(profile_home, *rows) -> Path:
    """``rows`` as the Anthropic credential pool of the profile at ``profile_home``, in its own scope."""
    from hermes_cli import auth

    profile_home.mkdir(parents=True, exist_ok=True)
    stored = []
    _profile_scope(profile_home, lambda: stored.append(auth.write_credential_pool("anthropic", list(rows))) or "")
    return stored[0]


def _worker(*rows) -> Path:
    return _store(get_hermes_home() / "profiles" / WORKER, *rows)


def _sent(provider) -> dict:
    [request] = provider.requests
    return json.loads(request.content)


def test_claude_probe_one_request_on_the_workers_own_oauth_sign_in(provider):
    """Points 8, 9 and 23: the worker's own OAuth sign-in from the real read-only selection, the native
    endpoint, one request with the fixed prompt, model, cap and thinking disabled, and nothing else; no
    SDK retry, the client closed and the transport bounded by the 15 s deadline."""
    _worker(_grant())

    assert REAL_LOGIN() == watch.OK

    [request] = provider.requests
    [client] = provider.clients
    assert (request.method, str(request.url)) == ("POST", "https://api.anthropic.com/v1/messages")
    assert request.headers["authorization"] == f"Bearer {SIGN_IN}" and "x-api-key" not in request.headers
    body = _sent(provider)
    assert set(body) == {"model", "messages", "max_tokens", "system", "thinking"}
    assert (body["model"], body["messages"], body["max_tokens"], body["thinking"]) == (
        "claude-haiku-5-5", [{"role": "user", "content": "Reply OK."}], 8, {"type": "disabled"})
    assert body["system"] == [{"type": "text", "text": "You are Claude Code, Anthropic's official CLI for Claude."}]
    assert b"cache_control" not in request.content and b"tools" not in request.content
    [built] = provider.built
    assert set(built) == {"base_url", "timeout", "max_retries", "auth_token", "default_headers"}
    assert (built["base_url"], built["max_retries"], client.max_retries) == ("https://api.anthropic.com", 0, 0)
    assert 0 < built["timeout"].read <= 15 and built["timeout"].connect <= 15
    assert (provider.addresses, provider.tls) == ([("api.anthropic.com", 443)], ["api.anthropic.com"])
    assert client._client.is_closed and [stream.closed for stream in provider.streams] == [True]
    assert watch.CLAUDE_LOGIN_SECONDS == 15


def test_claude_probe_a_root_store_grant_is_the_workers_selection(provider):
    """Point 8: with no pool of its own, the worker's selection is the root store's grant."""
    (get_hermes_home() / "profiles" / WORKER).mkdir(parents=True)
    _store(get_hermes_home(), _grant())

    assert REAL_LOGIN() == watch.OK
    assert provider.requests[0].headers["authorization"] == f"Bearer {SIGN_IN}"


def _unreadable_store(monkeypatch):
    real = Path.read_text

    def read_text(self, *args, **kwargs):
        if self.name == "auth.json":
            raise PermissionError(13, "Permission denied")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)


@pytest.mark.parametrize("case", ["missing", "console_key", "stale_login", "unreadable"])
def test_claude_probe_without_a_proven_oauth_selection_sends_nothing(provider, monkeypatch, case):
    """Points 8, 13 and 23: no selection, a Console key, an unusable selection or a store that cannot
    be read gives no verdict and no request; no client is built."""
    if case == "console_key":
        _worker(_grant(CONSOLE_KEY, auth_type="api_key"))
    elif case == "stale_login":
        _worker(_grant(SIGN_IN.replace("SECRET", "STALE"), source="claude_code"))
    elif case == "unreadable":
        _worker(_grant())
        _unreadable_store(monkeypatch)

    assert REAL_LOGIN() == watch.UNKNOWN
    assert (provider.requests, provider.clients) == ([], [])


def test_claude_probe_without_the_sdk_sends_nothing_and_installs_nothing(provider, monkeypatch):
    """Point 9: with the SDK not installed nothing is installed, no client is built and nothing sent."""
    from tools import lazy_deps

    _worker(_grant())
    installs = []
    monkeypatch.setattr(anthropic_adapter, "_anthropic_sdk", ...)
    monkeypatch.setattr(lazy_deps, "is_available", lambda feature, *args, **kwargs: False)
    monkeypatch.setattr(lazy_deps, "ensure", lambda *args, **kwargs: installs.append(args))

    assert REAL_LOGIN() == watch.UNKNOWN
    assert (installs, provider.requests, provider.clients) == ([], [], [])


def test_claude_probe_a_redirect_gets_no_second_request(provider):
    """Points 9 and 23: a redirect answer ends the check, unknown, after its one request."""
    _worker(_grant())
    provider.answer_with = _answer(307, "", headers={"location": "https://api.anthropic.com/v1/messages?again=1"})

    assert REAL_LOGIN() == watch.UNKNOWN
    assert len(provider.requests) == 1


@pytest.mark.parametrize("answer, verdict", [
    (_answer(403, REFUSAL), watch.REFUSED),
    (_answer(403, {**REFUSAL, "error": {**REFUSAL["error"], "message": "Your payment did not go through."}}),
     watch.REFUSED),
    (_answer(200, MESSAGE), watch.OK),
    (_answer(200, {**MESSAGE, "stop_reason": "max_tokens"}), watch.OK),
    (_answer(429, {"type": "error", "error": {"type": "rate_limit_error", "message": RAW_ERROR}}), watch.UNKNOWN),
    (_answer(503, {"type": "error", "error": {"type": "overloaded_error", "message": RAW_ERROR}}), watch.UNKNOWN),
    (_answer(529, {"type": "error", "error": {"type": "overloaded_error", "message": RAW_ERROR}}), watch.UNKNOWN),
    (_answer(401, {"type": "error", "error": {"type": "authentication_error", "message": RAW_ERROR}}), watch.UNKNOWN),
    (_answer(403, {"type": "error", "error": {"type": "permission_error", "message": RAW_ERROR}}), watch.UNKNOWN),
    (_answer(403, {"type": "error", "error": {**REFUSAL["error"], "type": "forbidden"}}), watch.UNKNOWN),
    (_answer(403, {"type": "error", "error": {**REFUSAL["error"], "details": {"error_code": "org_disabled"}}}),
     watch.UNKNOWN),
    (_answer(403, "permission_error oauth_not_allowed_for_organization", "text/html"), watch.UNKNOWN),
    (_answer(404, {"type": "error", "error": {"type": "not_found_error", "message": "model: claude-haiku-5-5"}}),
     watch.UNKNOWN),
    (_answer(400, {"type": "error", "error": {"type": "invalid_request_error", "message": RAW_ERROR}}), watch.UNKNOWN),
    (_answer(500, {"type": "error", "error": {"type": "api_error", "message": RAW_ERROR}}), watch.UNKNOWN),
    (_answer(200, "{\"type\": \"message\", "), watch.UNKNOWN),
    (_answer(200, ""), watch.UNKNOWN),
    (_answer(200, "OK", "text/plain"), watch.UNKNOWN),
    (_answer(200, {"type": "message"}), watch.UNKNOWN),
    (_answer(200, {**MESSAGE, "type": "error"}), watch.UNKNOWN),
    (_answer(204, ""), watch.UNKNOWN),
    (_raises(httpcore.ReadTimeout), watch.UNKNOWN),
    (_raises(httpcore.ReadError), watch.UNKNOWN),
    *[(_answer(status, body), watch.UNKNOWN) for status, body in MALFORMED.values()],
    (_answer(200, {**MESSAGE, "content": [{"type": "text", "text": "O\u0000K Ö✓"}]}), watch.OK),
    (_answer(200, {**MESSAGE, "content": []}), watch.OK),
], ids=["refused", "refused-changed-message", "ok", "ok-at-the-cap", "429", "503", "529", "401",
        "other-403", "403-wrong-type", "403-wrong-code", "403-text", "model-error", "400", "500",
        "invalid-json", "missing-json", "plain-text", "partial-message", "error-message", "204",
        "timeout", "connection-error", *MALFORMED, "ok-nul-and-multibyte-text", "ok-no-content"])
def test_claude_probe_verdict_of_each_answer(provider, answer, verdict):
    """Points 12, 13 and 24, finding 1: only the exact structured 403 refuses and only an HTTP 200
    whose payload the pinned SDK's Message schema accepts signs in; every other answer or fault is
    unknown. Each run sends one request."""
    _worker(_grant())
    provider.answer_with = answer

    assert REAL_LOGIN() == verdict
    assert len(provider.requests) == 1


def _thread_named(name):
    return next((thread for thread in threading.enumerate() if thread.name == name), None)


def _login_on_the_clock():
    """The real check, then its own thread joined, so nothing it does comes after the asserts."""
    verdict = REAL_LOGIN()
    worker = _thread_named("claude-org-login")
    if worker is not None:
        worker.join(10)
    return verdict


def test_claude_probe_the_deadline_closes_the_client_and_ends_the_wait(provider, monkeypatch):
    """Point 9: a provider that does not answer in time: the wait ends at the deadline, unknown, with
    the client closed; the late answer changes nothing."""
    _worker(_grant())
    late = threading.Event()

    def stalled(request):
        late.wait(30)
        return httpx.Response(200, json=MESSAGE)

    provider.answer_with = stalled
    monkeypatch.setattr(watch, "CLAUDE_LOGIN_SECONDS", 2.0)
    started = time.monotonic()
    try:
        verdict = REAL_LOGIN()
        waited = time.monotonic() - started
        closed = [client._client.is_closed for client in provider.clients]
    finally:
        late.set()
        worker = _thread_named("claude-org-login")
        if worker is not None:
            worker.join(10)

    assert (verdict, closed) == (watch.UNKNOWN, [True])
    assert 1.9 <= waited < 6
    assert len(provider.requests) == 1


class _Clock:
    """The check's monotonic clock, moved only by the test."""

    def __init__(self):
        self.now = 1000.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


@pytest.mark.parametrize("answer", [_answer(200, MESSAGE), _answer(403, REFUSAL)], ids=["ok", "refused"])
def test_claude_probe_an_answer_after_the_deadline_is_unknown(provider, monkeypatch, answer):
    """Point 9 with a controlled clock: an answer that comes 16 s after the check began gives no verdict."""
    _worker(_grant())
    clock = _Clock()
    monkeypatch.setattr(watch, "time", clock)

    def slow(request):
        clock.now += 16
        return answer(request)

    provider.answer_with = slow

    assert _login_on_the_clock() == watch.UNKNOWN
    assert len(provider.requests) == 1


def test_claude_probe_the_credential_selection_counts_against_the_deadline(provider, monkeypatch):
    """Point 9 with a controlled clock: a selection that takes 16 s leaves no time, so no request."""
    from agent import credential_pool

    _worker(_grant())
    clock = _Clock()
    monkeypatch.setattr(watch, "time", clock)
    select = credential_pool.preview_runtime_selection

    def slow_selection(*args, **kwargs):
        clock.now += 8
        return select(*args, **kwargs)

    monkeypatch.setattr(credential_pool, "preview_runtime_selection", slow_selection)

    assert _login_on_the_clock() == watch.UNKNOWN
    assert (provider.requests, provider.clients) == ([], [])


def _markers(text: str) -> list:
    return [marker for marker in ("SYNTHETIC-SECRET", RAW_ERROR, SIGN_IN[-12:]) if marker in text]


def _watch_data(home) -> str:
    return "".join(path.read_text(encoding="utf-8") for path in (
        home.root / watch.STATE_FILE, home.root / watch.REPORT_FILE, home.root / watch.LAST_FAILURE_FILE)
        if path.exists())


@pytest.mark.asyncio
@pytest.mark.parametrize("answer, verdict, text", [
    (_answer(403, REFUSAL), watch.REFUSED, REFUSED_TEXT),
    (_answer(429, {"type": "error", "error": {"type": "rate_limit_error", "message": RAW_ERROR + SIGN_IN}}),
     watch.UNKNOWN, ""),
    (_raises(httpcore.ReadError), watch.UNKNOWN, ""),
    (_answer(200, {**MESSAGE, "content": [{"type": "text", "text": RAW_ERROR}]}), watch.OK, ""),
], ids=["refused", "429", "connection-error", "ok"])
async def test_claude_probe_through_the_hourly_job(home, provider, capsys, caplog, answer, verdict, text):
    """Points 14, 17, 23, 24 and 27: the default job with its job id runs the real check once an hour:
    the fixed text and the report's verdict; no credential, role, board, schedule or delivery record
    changes; no sign-in value, raw provider error or raw body reaches stdout, stderr, a log record or
    the saved watch data."""
    _worker(_grant())
    async with listening(home):
        ready = await asyncio.to_thread(_job, "default", home.root, home.page_check, START,
                                        job_id=WATCH_JOB, claude_login=REAL_LOGIN)
        provider.answer_with = answer
        before = _stores(home.root)
        outcome = await asyncio.to_thread(_job, "default", home.root, home.page_check, START + HOUR,
                                          job_id=WATCH_JOB, claude_login=REAL_LOGIN)
        after = _stores(home.root)
    captured = capsys.readouterr()

    assert (ready.kind, outcome.code, outcome.kind, outcome.text) == ("active", 0, None, text)
    assert len(provider.requests) == 2
    assert json.loads((home.root / watch.REPORT_FILE).read_text())["claude_org_login"] == verdict
    assert _changed(before, after) == []
    assert _markers(captured.out + captured.err + _watch_data(home) + outcome.text) == []
    assert _markers("".join(record.getMessage() for record in caplog.records)) == []


@pytest.mark.asyncio
async def test_claude_probe_planner_and_unscheduled_runs_send_no_request(home, provider):
    """Points 9 and 23: the planner's watch, and the default watch without a job id, send no request."""
    _worker(_grant())
    async with listening(home):
        await asyncio.to_thread(_job, PLANNER, home.planner, home.page_check, START,
                                job_id=WATCH_JOB, claude_login=REAL_LOGIN)
        await asyncio.to_thread(_job, "default", home.root, home.page_check, START, job_id=None,
                                claude_login=REAL_LOGIN)
    assert (provider.requests, provider.clients) == ([], [])


@pytest.mark.asyncio
async def test_claude_probe_main_prints_the_sentence_for_the_scheduler(home, provider, monkeypatch, capsys):
    """Points 2, 6 and 16: the same cron command, ``main()`` with the job's id from the scheduler,
    prints the refusal sentence alone on stdout, the path the scheduler delivers to Telegram, and
    then nothing while the refusal lasts."""
    _worker(_grant())
    monkeypatch.setenv("HERMES_CRON_JOB_ID", WATCH_JOB)
    monkeypatch.setattr(watch, "_claude_login", REAL_LOGIN)
    monkeypatch.setattr(watch, "_deployed_route_policy", _registered)
    async with listening(home):
        first = await asyncio.to_thread(watch.main, [str(home.page_check)])
        activation = capsys.readouterr().out
        provider.answer_with = _answer(403, REFUSAL)
        codes = [await asyncio.to_thread(watch.main, [str(home.page_check)]) for _ in range(2)]
    printed = capsys.readouterr()

    assert (first, codes) == (0, [0, 0])
    assert activation.startswith("Owner actions check:") and REFUSED_TEXT not in activation
    assert printed.out == REFUSED_TEXT + "\n"
    assert _markers(printed.out + printed.err) == []


@pytest.mark.asyncio
async def test_claude_probe_a_malformed_success_keeps_a_saved_refusal_and_sends_nothing(home, provider):
    """Finding 1 (points 13, 16, 17 and 31), through the hourly job on the pinned SDK: with the refusal
    saved, each HTTP 200 the SDK's Message schema rejects and an HTTP 206 is unknown, keeps the refusal
    and sends nothing; the first valid reply sends the recovery sentence, once."""
    _worker(_grant())
    runs = []

    def hourly(status, body):
        provider.answer_with = _answer(status, body)
        outcome = _job("default", home.root, home.page_check, START + len(runs) * HOUR,
                       job_id=WATCH_JOB, claude_login=REAL_LOGIN)
        runs.append((outcome.text, json.loads((home.root / watch.REPORT_FILE).read_text())["claude_org_login"]))

    async with listening(home):
        for status, body in [(200, MESSAGE), (403, REFUSAL), *MALFORMED.values(), (200, MESSAGE), (200, MESSAGE)]:
            await asyncio.to_thread(hourly, status, body)

    assert runs[1] == (REFUSED_TEXT, watch.REFUSED)
    assert runs[2:-2] == [("", watch.UNKNOWN)] * len(MALFORMED)
    assert runs[-2:] == [(RECOVERED_TEXT, watch.OK), ("", watch.OK)]
    assert len(provider.requests) == len(runs)


async def _hourly_claude(home, provider, answers) -> list:
    """One hourly run of the default watch per ``(status, body)`` answer, on the worker's own grant:
    each run's printed text, the verdict in its report and the Claude state it saved."""
    _worker(_grant())
    runs = []

    def hourly(status, body):
        provider.answer_with = _answer(status, body)
        outcome = _job("default", home.root, home.page_check, START + len(runs) * HOUR,
                       job_id=WATCH_JOB, claude_login=REAL_LOGIN)
        saved = json.loads((home.root / watch.STATE_FILE).read_text())[watch.CLAUDE_LOGIN]
        report = json.loads((home.root / watch.REPORT_FILE).read_text())[watch.CLAUDE_LOGIN]
        runs.append((outcome.text, report, saved["state"]))

    async with listening(home):
        for status, body in answers:
            await asyncio.to_thread(hourly, status, body)
    assert len(provider.requests) == len(runs)
    return runs


@pytest.mark.parametrize("status, body", list(COERCED.values()), ids=list(COERCED))
def test_claude_probe_a_success_valid_only_by_coercion_or_with_no_json_is_unknown(provider, status, body):
    """Round 3, finding 1 (points 13 and 31): an HTTP 200 whose payload passes the Message schema only
    when a field's type is coerced (a token count as text, true or 21.0), or whose body holds a NaN or
    an infinity, is no valid Messages success: unknown, after its one request."""
    _worker(_grant())
    provider.answer_with = _answer(status, body)

    assert REAL_LOGIN() == watch.UNKNOWN
    assert len(provider.requests) == 1


@pytest.mark.asyncio
async def test_claude_probe_a_coerced_or_non_json_success_keeps_a_saved_refusal_and_sends_nothing(home, provider):
    """Round 3, finding 1 (points 13, 16, 17 and 31), through the hourly job on the pinned SDK: with the
    refusal saved, each of those HTTP 200 answers is unknown, keeps the refusal and prints nothing; a
    valid reply then prints the recovery sentence, once."""
    runs = await _hourly_claude(home, provider, [(200, MESSAGE), (403, REFUSAL), *COERCED.values(),
                                                 (200, MESSAGE), (200, MESSAGE)])

    assert runs[1] == (REFUSED_TEXT, watch.REFUSED, watch.REFUSED)
    assert runs[2:-2] == [("", watch.UNKNOWN, watch.REFUSED)] * len(COERCED)
    assert runs[-2:] == [(RECOVERED_TEXT, watch.OK, watch.OK), ("", watch.OK, watch.OK)]


@pytest.mark.parametrize("body", list(NON_JSON_REFUSAL.values()), ids=list(NON_JSON_REFUSAL))
def test_claude_probe_a_refusal_body_that_is_no_valid_json_is_unknown(provider, body):
    """Round 3, finding 2 (points 12, 13 and 31): the exact 403 envelope with a NaN or an infinity beside
    its fields is no valid JSON, though the SDK's decoder reads it: unknown. The exact refusal on the same
    transport still refuses."""
    _worker(_grant())
    provider.answer_with = _answer(403, body)
    assert REAL_LOGIN() == watch.UNKNOWN

    provider.answer_with = _answer(403, REFUSAL)
    assert REAL_LOGIN() == watch.REFUSED
    assert len(provider.requests) == 2


@pytest.mark.asyncio
async def test_claude_probe_a_refusal_body_that_is_no_valid_json_keeps_the_state_and_sends_nothing(home, provider):
    """Round 3, finding 2, through the hourly job: from a confirmed sign-in, each 403 whose exact envelope
    holds a non-JSON constant is unknown, keeps ok and prints nothing; the exact refusal on the same
    transport then prints the payment sentence, once."""
    runs = await _hourly_claude(home, provider, [(200, MESSAGE), *[(403, body) for body in NON_JSON_REFUSAL.values()],
                                                 (403, REFUSAL), (403, REFUSAL)])

    assert runs[0][1:] == (watch.OK, watch.OK)
    assert runs[1:-2] == [("", watch.UNKNOWN, watch.OK)] * len(NON_JSON_REFUSAL)
    assert runs[-2:] == [(REFUSED_TEXT, watch.REFUSED, watch.REFUSED), ("", watch.REFUSED, watch.REFUSED)]


@pytest.mark.parametrize("phase", ["connecting", "handshaking"])
def test_claude_probe_a_connection_made_after_the_deadline_writes_nothing(provider, monkeypatch, phase):
    """Finding 2 (points 9 and 31): a connection, or its TLS, still being made at the deadline. The
    check ends unknown at the deadline; when the connection is made after it, not one byte is
    written, and the connection, the client and its transport are closed."""
    _worker(_grant())
    connecting, release = threading.Event(), threading.Event()

    def slow_connect():
        connecting.set()
        release.wait(30)

    setattr(provider, phase, slow_connect)
    monkeypatch.setattr(watch, "CLAUDE_LOGIN_SECONDS", 1.0)
    try:
        verdict = REAL_LOGIN()
        at_the_deadline = (connecting.is_set(), list(provider.writes))
    finally:
        release.set()
        worker = _thread_named("claude-org-login")
        if worker is not None:
            worker.join(10)

    [client] = provider.clients
    [stream] = provider.streams
    assert (verdict, at_the_deadline) == (watch.UNKNOWN, (True, []))
    assert (provider.writes, provider.requests) == ([], [])
    assert provider.tls == ([] if phase == "connecting" else ["api.anthropic.com"])
    assert stream.closed and client._client.is_closed
    assert client._client._transport._pool.connections == []


@pytest.mark.parametrize("token", [SIGN_IN + "\u0000", SIGN_IN + "Ö✓"], ids=["nul", "multibyte"])
def test_claude_probe_a_grant_that_cannot_be_a_header_writes_nothing(provider, token):
    """Edge cases of the selected grant: with a NUL or a multibyte character it cannot be sent as a
    bearer: unknown, and not one byte written."""
    _worker(_grant(token))

    assert REAL_LOGIN() == watch.UNKNOWN
    assert (provider.writes, provider.requests) == ([], [])


def _corrupt(store: Path) -> None:
    store.parent.mkdir(parents=True, exist_ok=True)
    store.write_text('{"credential_pool": {"anthropic": [{"access_token": "' + SIGN_IN, encoding="utf-8")


@pytest.mark.parametrize("corrupt", ["worker", "root"])
def test_claude_probe_a_malformed_store_is_unknown_and_copies_nothing(provider, corrupt):
    """Finding 3 (points 8, 13 and 31): a malformed worker store beside a valid root grant, or a
    malformed root store beside the worker's valid grant: unknown, no file created or changed in
    either home (no ``auth.json.corrupt``), no client and no request."""
    root, worker = get_hermes_home(), get_hermes_home() / "profiles" / WORKER
    if corrupt == "worker":
        _store(root, _grant())
        _corrupt(worker / "auth.json")
    else:
        _worker(_grant())
        _corrupt(root / "auth.json")
    before = _stores(root)

    assert REAL_LOGIN() == watch.UNKNOWN
    assert _changed(before, _stores(root)) == []
    assert [path.name for path in root.rglob("auth.json*")] == ["auth.json", "auth.json"]
    assert (provider.requests, provider.clients) == ([], [])


@pytest.mark.parametrize("root_grant", [False, True], ids=["no-grant", "root-store-grant"])
def test_claude_probe_a_process_only_sign_in_is_never_sent(provider, monkeypatch, root_grant):
    """Finding 4 (points 8 and 31): the cron child's environment as the scheduler's own builder makes
    it keeps a process-only ``CLAUDE_CODE_OAUTH_TOKEN``. The worker's gateway scope never reads it:
    with no grant the check is unknown with no request, and a real root-store grant is still the one
    sent. The placeholder is never written."""
    from tools.environments.local import build_subprocess_env

    (get_hermes_home() / "profiles" / WORKER).mkdir(parents=True)
    if root_grant:
        _store(get_hermes_home(), _grant())
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", PROCESS_ONLY)
    child = build_subprocess_env()
    assert child["CLAUDE_CODE_OAUTH_TOKEN"] == PROCESS_ONLY

    with mock.patch.dict(os.environ, child, clear=True):
        verdict = REAL_LOGIN()

    assert all(PROCESS_ONLY.encode() not in written for written in provider.writes)
    if root_grant:
        assert verdict == watch.OK
        assert [request.headers["authorization"] for request in provider.requests] == [f"Bearer {SIGN_IN}"]
    else:
        assert (verdict, provider.requests, provider.clients) == (watch.UNKNOWN, [], [])


@pytest.mark.parametrize("config, verdict", [
    ("model: {provider: anthropic\n", watch.UNKNOWN),
    ("- anthropic\n", watch.UNKNOWN),
    (None, watch.UNKNOWN),
    ("", watch.OK),
    ("model: {provider: anthropic}\n", watch.OK),
    (False, watch.OK),
], ids=["unparseable", "not-a-mapping", "unreadable", "empty", "mapping", "missing"])
def test_claude_probe_a_malformed_worker_config_is_unknown_and_copies_nothing(provider, config, verdict):
    """Findings 3 and 5: the worker's config cannot be read as its runtime reads it, so its route is
    unproven: unknown, no backup copy or other file change in the home, no client and no request. A
    missing or empty config, or a mapping, still signs in, and the check sets up nothing in the
    worker's home (no folder, no default SOUL.md)."""
    root, worker = get_hermes_home(), get_hermes_home() / "profiles" / WORKER
    _worker(_grant())
    if config is None:
        (worker / "config.yaml").mkdir()
    elif config is not False:
        (worker / "config.yaml").write_text(config, encoding="utf-8")
    before, made = _stores(root), sorted(worker.rglob("*"))

    assert REAL_LOGIN() == verdict
    assert _changed(before, _stores(root)) == [] and sorted(worker.rglob("*")) == made
    assert len(provider.requests) == (verdict == watch.OK) and len(provider.clients) == (verdict == watch.OK)


@pytest.mark.parametrize("config, verdict", [
    ("max_turns: 50\nagent: fast\n", watch.UNKNOWN),
    ("max_turns: 50\nagent: [fast]\n", watch.UNKNOWN),
    ("agent: fast\n", watch.UNKNOWN),
    ("model: {provider: anthropic}\nnote: x\x00\n", watch.UNKNOWN),
    ("max_turns: 50\nagent: {}\n", watch.OK),
    ("model: {provider: anthropic}\nnote: \"Ŕaphaël 請 \\0\"\n", watch.OK),
], ids=["fails-while-loading", "fails-while-loading-list", "fails-while-normalizing", "nul-byte",
        "legacy-turns-load", "multibyte-and-escaped-nul"])
def test_claude_probe_a_worker_config_mapping_its_loader_rejects_is_unknown_silent_and_writes_nothing(
        provider, capfd, config, verdict):
    """Round 3, finding 3 (points 8, 13 and 31): a valid YAML mapping that the config loader rejects (a
    legacy turn limit beside an agent setting that is no mapping) or that normalization rejects leaves
    the route unproven: unknown, no client, no request, nothing on stdout or stderr, and no backup or
    other file written in the worker's home or anywhere else. The legacy turn limit beside a mapping
    still loads and signs in."""
    root, worker = get_hermes_home(), get_hermes_home() / "profiles" / WORKER
    _worker(_grant())
    (worker / "config.yaml").write_text(config, encoding="utf-8")
    before, made, everything = _stores(root), sorted(worker.rglob("*")), sorted(root.rglob("*"))
    capfd.readouterr()

    assert REAL_LOGIN() == verdict
    assert capfd.readouterr() == ("", "")
    assert _changed(before, _stores(root)) == [] and sorted(worker.rglob("*")) == made
    assert sorted(root.rglob("*")) == everything
    assert len(provider.requests) == len(provider.clients) == (verdict == watch.OK)


@pytest.mark.parametrize("managed, verdict", [
    (b"model: {provider: anthropic\n", watch.UNKNOWN),
    (b"- anthropic\n", watch.UNKNOWN),
    (b"model: {provider: anthropic}\x00\n", watch.UNKNOWN),
    (b"model: {provider: \xff}\n", watch.UNKNOWN),
    (None, watch.UNKNOWN),
    (b"model: {provider: anthropic}\n", watch.OK),
    (b"", watch.OK),
    ("# 管理者の設定\nmodel: {provider: anthropic}\n".encode(), watch.OK),
], ids=["unparseable", "not-a-mapping", "nul", "undecodable", "unreadable", "mapping", "empty", "multibyte"])
def test_claude_probe_a_managed_config_the_loader_would_skip_is_unknown(provider, tmp_path, monkeypatch, capfd,
                                                                          managed, verdict):
    """Round 3, finding 3, sibling input: the loader overlays the machine's managed config and skips a
    malformed one with a warning, as it skips one it cannot read (a directory in its place, bytes that
    are no UTF-8), so the worker's effective route is unproven: unknown, no client, no request, nothing
    printed. A managed mapping, an empty file and multibyte text still sign in."""
    (tmp_path / "managed").mkdir()
    if managed is None:
        (tmp_path / "managed" / "config.yaml").mkdir()
    else:
        (tmp_path / "managed" / "config.yaml").write_bytes(managed)
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(tmp_path / "managed"))
    _worker(_grant())
    capfd.readouterr()

    assert REAL_LOGIN() == verdict
    assert capfd.readouterr() == ("", "")
    assert len(provider.requests) == len(provider.clients) == (verdict == watch.OK)


@pytest.mark.asyncio
async def test_claude_probe_a_worker_config_failing_to_load_keeps_a_saved_refusal_silently(home, provider, capfd):
    """Round 3, finding 3, through the hourly job: with the refusal saved, a worker config the loader
    rejects gives unknown, keeps the refusal, prints nothing, sends no request, writes no stderr
    warning and leaves no backup in the worker's home; fixed, the next run prints the recovery."""
    worker = home.root / "profiles" / WORKER
    _worker(_grant())
    runs = []

    def hourly(answer, config):
        (worker / "config.yaml").write_text(config, encoding="utf-8")
        provider.answer_with = answer
        made, sent = sorted(worker.rglob("*")), len(provider.requests)
        capfd.readouterr()
        outcome = _job("default", home.root, home.page_check, START + len(runs) * HOUR,
                       job_id=WATCH_JOB, claude_login=REAL_LOGIN)
        printed = capfd.readouterr()
        saved = json.loads((home.root / watch.STATE_FILE).read_text())[watch.CLAUDE_LOGIN]
        runs.append((outcome.text, saved["state"], len(provider.requests) - sent,
                     "hermes config" in printed.out + printed.err, sorted(worker.rglob("*")) == made))

    async with listening(home):
        for answer, config in [(_answer(200, MESSAGE), "model: {provider: anthropic}\n"),
                               (_answer(403, REFUSAL), "model: {provider: anthropic}\n"),
                               (_answer(200, MESSAGE), "max_turns: 50\nagent: fast\n"),
                               (_answer(200, MESSAGE), "agent: fast\n"),
                               (_answer(200, MESSAGE), "model: {provider: anthropic}\n")]:
            await asyncio.to_thread(hourly, answer, config)

    assert runs[0][1:] == (watch.OK, 1, False, True)
    assert runs[1:] == [(REFUSED_TEXT, watch.REFUSED, 1, False, True),
                        ("", watch.REFUSED, 0, False, True), ("", watch.REFUSED, 0, False, True),
                        (RECOVERED_TEXT, watch.OK, 1, False, True)]


OTHER_SIGN_IN = "sk-ant-oat01-SYNTHETIC-OTHER-SECRET-" + "a9d3e71c" * 5


def _seeded_sign_ins(monkeypatch, tmp_path, *, hermes=True) -> Path:
    """The worker configures anthropic, so its runtime seeds its file-backed sign-ins: its own
    Hermes-managed OAuth file holding SIGN_IN (unless ``hermes`` is False) and Claude Code's credentials
    file, under this test's own user home, holding OTHER_SIGN_IN; both unexpired. Its .env holds a
    synthetic marker only."""
    worker = get_hermes_home() / "profiles" / WORKER
    worker.mkdir(parents=True, exist_ok=True)
    (worker / "config.yaml").write_text("model: {provider: anthropic}\n", encoding="utf-8")
    (worker / ".env").write_text("SYNTHETIC_WORKER_MARKER=7c1e\n", encoding="utf-8")
    later = int(time.time() * 1000) + 6 * 3600 * 1000
    if hermes:
        (worker / ".anthropic_oauth.json").write_text(json.dumps(
            {"accessToken": SIGN_IN, "refreshToken": "synthetic-refresh-hermes", "expiresAt": later}))
    user = tmp_path / "user"
    (user / ".claude").mkdir(parents=True)
    (user / ".claude" / ".credentials.json").write_text(json.dumps({"claudeAiOauth": {
        "accessToken": OTHER_SIGN_IN, "refreshToken": "synthetic-refresh-claude", "expiresAt": later}}))
    monkeypatch.setenv("HOME", str(user))
    return worker


def _read_raises(monkeypatch, name, error):
    """Reading the file called ``name`` raises ``error``; every other read is real."""
    real = Path.read_text

    def read_text(self, *args, **kwargs):
        if self.name == name:
            raise error
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)


@pytest.mark.parametrize("hermes, sign_in", [(True, SIGN_IN), (False, OTHER_SIGN_IN)], ids=["readable", "absent"])
def test_claude_probe_a_seeded_file_sign_in_is_used_as_the_runtime_selects_it(provider, monkeypatch, tmp_path,
                                                                              hermes, sign_in):
    """Round 3, finding 4, controls: with both file-backed sign-ins readable the worker's Hermes-managed
    grant is used; with that file genuinely absent the normal fallback to Claude Code's grant stands."""
    _seeded_sign_ins(monkeypatch, tmp_path, hermes=hermes)

    assert REAL_LOGIN() == watch.OK
    assert [request.headers["authorization"] for request in provider.requests] == [f"Bearer {sign_in}"]


@pytest.mark.parametrize("name", [".anthropic_oauth.json", ".credentials.json", ".env"])
@pytest.mark.parametrize("error", [PermissionError(13, "Permission denied"), OSError(5, "Input/output error"),
                                   UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")],
                         ids=["permission", "io", "undecodable"])
def test_claude_probe_a_sign_in_input_whose_read_raises_is_unknown_before_any_request(
        provider, monkeypatch, tmp_path, name, error):
    """Round 3, finding 4 (points 8, 9, 13 and 31): the preview's loaders take a failed read of the
    Hermes-managed OAuth file, Claude Code's credentials file or the role's .env for absence, so another
    sign-in would stand in. A read of any of them that raises gives unknown: no client, no request."""
    _seeded_sign_ins(monkeypatch, tmp_path)
    _read_raises(monkeypatch, name, error)

    assert REAL_LOGIN() == watch.UNKNOWN
    assert (provider.addresses, provider.requests, provider.clients) == ([], [], [])


@pytest.mark.parametrize("where", ["hermes", "claude_code"])
@pytest.mark.parametrize("damage", ["directory", "empty", "cut-short", "not-an-object", "nul", "multibyte-invalid"])
def test_claude_probe_a_sign_in_file_its_loader_cannot_read_is_unknown(provider, monkeypatch, tmp_path, where, damage):
    """Round 3, finding 4, on the real file system: a sign-in file that is a folder, empty, cut-short
    JSON, JSON that is no object, NUL bytes or bytes that are no UTF-8 is read as absent (or raises) in
    its loader: unknown, no client and no request."""
    worker = _seeded_sign_ins(monkeypatch, tmp_path)
    path = worker / ".anthropic_oauth.json" if where == "hermes" else tmp_path / "user" / ".claude" / ".credentials.json"
    whole = path.read_bytes()
    path.unlink()
    if damage == "directory":
        path.mkdir()
    else:
        path.write_bytes({"empty": b"", "cut-short": whole[:-1], "not-an-object": b"[" + whole + b"]", "nul": b"\x00" * 8,
                          "multibyte-invalid": whole.replace(b"synthetic", "sÿnthetic".encode("latin-1"))}[damage])

    assert REAL_LOGIN() == watch.UNKNOWN
    assert (provider.addresses, provider.requests, provider.clients) == ([], [], [])


@pytest.mark.parametrize("env", [b"", "SYNTHETIC_WORKER_LABEL=Ŕaphaël 請\x00\n".encode(),
                                 b"\xef\xbb\xbfSYNTHETIC_WORKER_MARKER=7c1e\n"], ids=["empty", "multibyte-and-nul", "bom"])
def test_claude_probe_a_readable_worker_env_keeps_the_selected_sign_in(provider, monkeypatch, tmp_path, env):
    """Round 3, finding 4, controls for the .env read: an empty .env, one holding multibyte and NUL
    text, or one behind a byte order mark reads cleanly; the Hermes-managed grant signs in."""
    worker = _seeded_sign_ins(monkeypatch, tmp_path)
    (worker / ".env").write_bytes(env)

    assert REAL_LOGIN() == watch.OK
    assert [request.headers["authorization"] for request in provider.requests] == [f"Bearer {SIGN_IN}"]


def test_claude_probe_on_macos_the_keychain_sign_in_is_unproven(provider, monkeypatch, tmp_path):
    """Round 3, finding 4, sibling input: on macOS the preview first reads Claude Code's keychain entry,
    whose reader takes a failed read for absence: unknown, no client and no request, and no keychain
    command runs."""
    import platform
    import subprocess

    _seeded_sign_ins(monkeypatch, tmp_path)
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    ran = []
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: ran.append(args) or SimpleNamespace(
        returncode=36, stdout="", stderr=""))

    assert REAL_LOGIN() == watch.UNKNOWN
    assert (provider.requests, provider.clients, ran) == ([], [], [])


@pytest.mark.parametrize("providers, verdict", [
    ("providers: {anthropic: {enabled: false}}\n", watch.UNKNOWN),
    ("providers: {anthropic: {enabled: 'false'}}\n", watch.UNKNOWN),
    ("providers: {anthropic: {enabled: 0}}\n", watch.UNKNOWN),
    ("providers: {anthropic: {enabled: true}}\n", watch.OK),
    ("providers: {anthropic: {}}\n", watch.OK),
    ("providers: {openrouter: {enabled: false}}\n", watch.OK),
], ids=["disabled", "disabled-as-text", "disabled-as-zero", "enabled", "empty-block", "another-disabled"])
def test_claude_probe_a_provider_the_worker_disables_sends_nothing(provider, providers, verdict):
    """Round 3, finding 5 (points 8, 9 and 31): with its OAuth grant retained, a worker whose config
    disables anthropic has no route its runtime would resolve: unknown, no client and no request.
    Enabled, or another provider disabled, the grant still signs in."""
    worker = get_hermes_home() / "profiles" / WORKER
    _worker(_grant())
    (worker / "config.yaml").write_text("model: {provider: anthropic}\n" + providers, encoding="utf-8")

    assert REAL_LOGIN() == verdict
    assert len(provider.requests) == len(provider.clients) == (verdict == watch.OK)


@pytest.mark.asyncio
async def test_claude_probe_a_disabled_provider_keeps_a_saved_refusal_silently(home, provider):
    """Round 3, finding 5, through the hourly job: with the refusal saved and the grant retained,
    disabling anthropic gives unknown, keeps the refusal and prints nothing, with no request; enabled
    again, the next valid reply prints the recovery."""
    worker = home.root / "profiles" / WORKER
    _worker(_grant())
    runs = []

    def hourly(answer, enabled):
        (worker / "config.yaml").write_text(f"providers: {{anthropic: {{enabled: {enabled}}}}}\n", encoding="utf-8")
        provider.answer_with, sent = answer, len(provider.requests)
        outcome = _job("default", home.root, home.page_check, START + len(runs) * HOUR,
                       job_id=WATCH_JOB, claude_login=REAL_LOGIN)
        saved = json.loads((home.root / watch.STATE_FILE).read_text())[watch.CLAUDE_LOGIN]
        runs.append((outcome.text, saved["state"], len(provider.requests) - sent))

    async with listening(home):
        for answer, enabled in [(_answer(200, MESSAGE), "true"), (_answer(403, REFUSAL), "true"),
                                (_answer(200, MESSAGE), "false"), (_answer(200, MESSAGE), "true")]:
            await asyncio.to_thread(hourly, answer, enabled)

    assert runs[1:] == [(REFUSED_TEXT, watch.REFUSED, 1), ("", watch.REFUSED, 0), (RECOVERED_TEXT, watch.OK, 1)]


@pytest.mark.parametrize("base_url", ["https://api.anthropic.com/v1", "https://api.anthropic.com/v1/",
                                      "https://api.anthropic.com/"])
def test_claude_probe_a_native_base_url_in_the_adapters_v1_form_signs_in(provider, base_url):
    """Round 3, finding 6 (points 7 to 9 and 31): the adapter strips a trailing /v1 before building its
    client, so the native endpoint written with it is the native route: one request, to the exact
    native Messages URL."""
    _worker({**_grant(), "base_url": base_url})

    assert REAL_LOGIN() == watch.OK
    assert [(request.method, str(request.url)) for request in provider.requests] == [
        ("POST", "https://api.anthropic.com/v1/messages")]


@pytest.mark.parametrize("base_url", [
    "https://api.anthropic.com/v2", "https://api.anthropic.com/v1/v1", "https://api.anthropic.com/v1/messages",
    "http://api.anthropic.com/v1", "https://api.anthropic.com.example.invalid/v1",
    "https://claude-relay.example.invalid/v1", "https://api.anthropic.com:8443/v1",
    "https://api.anthropic.com/v1\x00", "https://api.anthröpic.com/v1",
])
def test_claude_probe_a_base_url_that_normalizes_to_another_endpoint_sends_nothing(provider, base_url):
    """Round 3, finding 6, the rejection kept: a base URL that is still another endpoint once the
    adapter's normalization has run gives unknown, with no client and no request to either endpoint."""
    _worker({**_grant(), "base_url": base_url})

    assert REAL_LOGIN() == watch.UNKNOWN
    assert (provider.addresses, provider.requests, provider.clients) == ([], [], [])


@pytest.mark.parametrize("base_url, verdict", [
    ("https://api.anthropic.com/v1", watch.OK), ("https://api.anthropic.com/v1/", watch.OK),
    ("https://claude-relay.example.invalid/v1", watch.OK),
    ("https://eu.api.anthropic.com/v1", watch.UNKNOWN), ("https://api.anthropic.com/v2", watch.UNKNOWN),
], ids=["native-v1", "native-v1-slash", "untrusted-ignored", "other-anthropic-host-v1", "native-v2"])
def test_claude_probe_the_configured_model_base_url_is_compared_as_the_adapter_normalizes_it(provider, base_url,
                                                                                             verdict):
    """Round 3, finding 6, sibling route input: the worker's model.base_url, which its runtime prefers
    for anthropic over the grant's own when it trusts the host, is normalized as the adapter normalizes
    it before the native-endpoint check. The native /v1 form signs in with one request to the native
    Messages URL; a host the runtime does not trust is ignored as the runtime ignores it (the grant's
    native route stands); another trusted endpoint gives unknown with no client and no request."""
    worker = get_hermes_home() / "profiles" / WORKER
    _worker(_grant())
    (worker / "config.yaml").write_text(f"model: {{provider: anthropic, base_url: '{base_url}'}}\n", encoding="utf-8")

    assert REAL_LOGIN() == verdict
    assert [str(request.url) for request in provider.requests] == \
        ["https://api.anthropic.com/v1/messages"] * (verdict == watch.OK)
    assert len(provider.clients) == (verdict == watch.OK)


def test_claude_probe_a_grant_routed_elsewhere_sends_nothing(provider):
    """Finding 5 (points 8, 9 and 31): the worker's own runtime resolves the selected grant to an
    endpoint that is not the native one: unknown, no client and no request to either endpoint."""
    _worker({**_grant(), "base_url": "https://claude-relay.example.invalid"})

    assert REAL_LOGIN() == watch.UNKNOWN
    assert (provider.addresses, provider.requests, provider.clients) == ([], [], [])


def _ms_from_now(seconds):
    return int(time.time() * 1000) + seconds * 1000


@pytest.mark.parametrize("expires, verdict", [
    (lambda: _ms_from_now(-3600), watch.UNKNOWN),
    (lambda: _ms_from_now(60), watch.UNKNOWN),
    (lambda: 0, watch.UNKNOWN),
    (lambda: -1, watch.UNKNOWN),
    (lambda: str(_ms_from_now(3600)), watch.UNKNOWN),
    (lambda: True, watch.UNKNOWN),
    (lambda: float("nan"), watch.UNKNOWN),
    (lambda: _ms_from_now(3600), watch.OK),
], ids=["expired-an-hour-ago", "inside-the-refresh-margin", "zero", "negative", "text", "true", "nan",
        "valid-for-an-hour"])
def test_claude_probe_an_expired_selected_grant_sends_nothing(provider, expires, verdict):
    """Finding 6 (points 8, 23 and 31), distinct from a missing grant: the selected grant's recorded
    expiry has passed, falls inside the runtime's refresh margin or is no expiry: unknown, no refresh
    (the store unchanged), no other sign-in tried, no client and no request. A live expiry signs in."""
    other = {**_grant(SIGN_IN.replace("SECRET", "OTHER")), "id": "synthetic-claude-org-2", "priority": 1}
    store = _worker({**_grant(), "expires_at_ms": expires()}, other)
    before = store.read_bytes()

    assert REAL_LOGIN() == verdict
    assert store.read_bytes() == before
    if verdict == watch.OK:
        assert [request.headers["authorization"] for request in provider.requests] == [f"Bearer {SIGN_IN}"]
    else:
        assert (provider.requests, provider.clients) == ([], [])


# Round 4, finding 1: the worker's runtime fills its environment from each external secret source its
# config enables and from the machine's managed .env. Filling it here is no read (it contacts an
# outside service, can install a command-line tool and writes caches), so either input leaves the
# selection unproven.

VAULT = "synthetic_vault"


class _Vault(SecretSource):
    """An external secret source registered for the worker's home, as a plugin registers one, that
    would supply OTHER_SIGN_IN. ``rule``, when set, is its own enable rule in place of the base one.
    Each fetch is kept."""

    name, label, scheme = VAULT, "synthetic vault", "synthvault"

    def __init__(self):
        self.fetched, self.rule = [], None

    def is_enabled(self, cfg):
        return super().is_enabled(cfg) if self.rule is None else self.rule(cfg)

    def fetch(self, cfg, home_path):
        self.fetched.append(home_path)
        return FetchResult(secrets={"ANTHROPIC_TOKEN": OTHER_SIGN_IN})


@pytest.fixture
def vault():
    """The synthetic vault, registered for the worker's home only while the test runs."""
    from agent.secret_sources.registry import register_source, restore_registration
    from hermes_constants import hermes_home_key

    worker = get_hermes_home() / "profiles" / WORKER
    worker.mkdir(parents=True, exist_ok=True)
    source, scope = _Vault(), hermes_home_key(worker)
    assert register_source(source, scope=scope)
    yield source
    restore_registration(VAULT, source, None, scope=scope)


@pytest.fixture
def selections(monkeypatch):
    """Each read-only credential selection the check makes; the real selection still runs."""
    from agent import credential_pool

    made, real = [], credential_pool.preview_runtime_selection
    monkeypatch.setattr(credential_pool, "preview_runtime_selection",
                        lambda *args, **kwargs: made.append(args) or real(*args, **kwargs))
    return made


def _files(root: Path) -> dict:
    """Each path under ``root``, with the bytes of each file."""
    return {path: path.read_bytes() if path.is_file() else None for path in sorted(root.rglob("*"))}


def _signed_in_or_nothing_selected(provider, selections, verdict) -> None:
    """Signed in: one request, on SIGN_IN. Otherwise unknown before any credential selection, client
    or request."""
    if verdict == watch.OK:
        assert [request.headers["authorization"] for request in provider.requests] == [f"Bearer {SIGN_IN}"]
    else:
        assert (selections, provider.addresses, provider.requests, provider.clients) == ([], [], [], [])


SECRETS = {
    "enabled": ("{synthetic_vault: {enabled: true}}", watch.UNKNOWN),
    "enabled-text-false": ("{synthetic_vault: {enabled: 'false'}}", watch.UNKNOWN),
    "enabled-one": ("{synthetic_vault: {enabled: 1}}", watch.UNKNOWN),
    "enabled-negative": ("{synthetic_vault: {enabled: -1}}", watch.UNKNOWN),
    "enabled-multibyte": ("{synthetic_vault: {enabled: '有効 ✓'}}", watch.UNKNOWN),
    "disabled": ("{synthetic_vault: {enabled: false}}", watch.OK),
    "enabled-zero": ("{synthetic_vault: {enabled: 0}}", watch.OK),
    "enabled-empty": ("{synthetic_vault: {enabled: ''}}", watch.OK),
    "section-empty": ("{synthetic_vault: {}}", watch.OK),
    "section-null": ("{synthetic_vault: null}", watch.OK),
    "section-not-a-mapping": ("{synthetic_vault: [enabled]}", watch.OK),
    "secrets-empty": ("{}", watch.OK),
    "secrets-null": ("null", watch.OK),
    "secrets-zero": ("0", watch.OK),
    "secrets-a-list": ("[synthetic_vault]", watch.UNKNOWN),
    "secrets-text": ("synthetic_vault", watch.UNKNOWN),
    "secrets-negative": ("-1", watch.UNKNOWN),
    "unregistered-enabled": ("{other_vault: {enabled: true}}", watch.UNKNOWN),
    "unregistered-empty": ("{other_vault: {}}", watch.UNKNOWN),
    "unregistered-null": ("{other_vault: null}", watch.UNKNOWN),
    "unregistered-disabled": ("{other_vault: {enabled: false}}", watch.OK),
    "unregistered-multibyte": ("{金庫_✓: {enabled: true}}", watch.UNKNOWN),
    "unregistered-nul": ('{"vault\\0": {enabled: true}}', watch.UNKNOWN),
    "options-only": ("{sources: [synthetic_vault, other_vault], preserve_existing: true, profile_alias: false}",
                     watch.OK),
}


@pytest.mark.parametrize("secrets, verdict", list(SECRETS.values()), ids=list(SECRETS))
def test_claude_probe_a_secret_source_the_worker_enables_is_unknown_before_any_selection(provider, vault, selections,
                                                                                         capfd, secrets, verdict):
    """Round 4, finding 1 (points 8, 13, 17 and 23): the worker's runtime fills its environment from
    each secret source its config enables, as the registry decides it (the base rule takes any truthy
    ``enabled``, the text 'false' included). That would contact the source, so an enabled one gives
    unknown before any credential selection: no fetch, nothing filled, written or printed, no client
    and no request. So do a ``secrets`` value that is no mapping and a section of a source not
    registered in this process, unless it disables itself. Disabled, empty or absent sections and the
    option keys still sign in on the worker's own grant."""
    from hermes_cli.env_loader import get_secret_source_values

    worker = get_hermes_home() / "profiles" / WORKER
    _worker(_grant())
    (worker / "config.yaml").write_text(f"secrets: {secrets}\n", encoding="utf-8")
    before = _files(get_hermes_home())
    capfd.readouterr()

    assert REAL_LOGIN() == verdict
    assert (vault.fetched, get_secret_source_values(worker)) == ([], {})
    assert _files(get_hermes_home()) == before
    assert capfd.readouterr() == ("", "")
    _signed_in_or_nothing_selected(provider, selections, verdict)


def test_claude_probe_the_default_secret_sources_as_setup_writes_them_sign_in(provider, vault, selections):
    """Round 4, finding 1, a config as setup writes it (points 8 and 23): the bundled sources written
    disabled leave the worker's own grant the selection."""
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    worker = get_hermes_home() / "profiles" / WORKER
    _worker(_grant())
    (worker / "config.yaml").write_text(yaml.safe_dump({"secrets": DEFAULT_CONFIG["secrets"]}), encoding="utf-8")

    assert REAL_LOGIN() == watch.OK
    _signed_in_or_nothing_selected(provider, selections, watch.OK)


@pytest.mark.parametrize("rule, section, verdict", [
    (lambda cfg: 1 / 0, "{enabled: false}", watch.UNKNOWN),
    (lambda cfg: True, "{enabled: false}", watch.UNKNOWN),
    (lambda cfg: cfg.get("mode") == "sync", "{enabled: true, mode: manual}", watch.OK),
], ids=["its-rule-raises", "enabled-by-its-rule", "disabled-by-its-rule"])
def test_claude_probe_a_secret_source_counts_as_its_own_rule_says(provider, vault, selections, rule, section,
                                                                   verdict):
    """Round 4, finding 1: a source's own enable rule decides, as in the registry. One that raises,
    which the registry skips, leaves the selection unproven here: unknown before any selection."""
    worker = get_hermes_home() / "profiles" / WORKER
    _worker(_grant())
    (worker / "config.yaml").write_text(f"secrets: {{{VAULT}: {section}}}\n", encoding="utf-8")
    vault.rule = rule

    assert REAL_LOGIN() == verdict
    assert vault.fetched == []
    _signed_in_or_nothing_selected(provider, selections, verdict)


@pytest.mark.parametrize("written, managed, verdict", [
    ("{enabled: true}", "{enabled: false}", watch.UNKNOWN),
    (None, "{enabled: true}", watch.UNKNOWN),
    ("{enabled: false}", "{enabled: false}", watch.OK),
], ids=["enabled-as-written-only", "enabled-as-loaded-only", "disabled-in-both"])
def test_claude_probe_a_secret_source_enabled_as_written_or_as_loaded_is_unknown(provider, vault, selections,
                                                                                 tmp_path, monkeypatch, written,
                                                                                 managed, verdict):
    """Round 4, finding 1: a source enabled in the worker's config as written, or as loaded with the
    machine's managed config over it, gives unknown before any selection."""
    from hermes_cli.config import load_config

    worker = get_hermes_home() / "profiles" / WORKER
    _worker(_grant())
    if written is not None:
        (worker / "config.yaml").write_text(f"secrets: {{{VAULT}: {written}}}\n", encoding="utf-8")
    (tmp_path / "managed").mkdir()
    (tmp_path / "managed" / "config.yaml").write_text(f"secrets: {{{VAULT}: {managed}}}\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(tmp_path / "managed"))

    assert REAL_LOGIN() == verdict
    assert vault.fetched == []
    _signed_in_or_nothing_selected(provider, selections, verdict)
    # As loaded, the managed section stands: the written one alone enables the first case.
    assert _profile_scope(worker, lambda: repr(load_config()["secrets"][VAULT])) == repr(yaml.safe_load(managed))


MANAGED_ENV = {
    "sign-in": (f"ANTHROPIC_TOKEN={OTHER_SIGN_IN}\n".encode(), watch.UNKNOWN),
    "exported-console-key": (f"export ANTHROPIC_API_KEY={CONSOLE_KEY}\n".encode(), watch.UNKNOWN),
    "blanked-sign-in": (b"ANTHROPIC_TOKEN=\n", watch.UNKNOWN),
    "other-name": (b"SYNTHETIC_MANAGED_MARKER=7c1e\n", watch.UNKNOWN),
    "multibyte-nul": ("SYNTHETIC_MANAGED_LABEL=Ŕaphaël 請\x00\n".encode(), watch.UNKNOWN),
    "undecodable": (b"SYNTHETIC_MANAGED_MARKER=\xff\xfe\n", watch.UNKNOWN),
    "global-only": (b"TZ=UTC\nHERMES_KANBAN_BOARD=synthetic\n", watch.OK),
    "global-multibyte": ("TZ=Europe/Zürich\n".encode(), watch.OK),
    "comment": (f"# ANTHROPIC_TOKEN={OTHER_SIGN_IN}\n".encode(), watch.OK),
    "no-assignment": (b"ANTHROPIC_TOKEN\n", watch.OK),
    "empty": (b"", watch.OK),
    "absent": (None, watch.OK),
}


@pytest.mark.parametrize("env, verdict", list(MANAGED_ENV.values()), ids=list(MANAGED_ENV))
def test_claude_probe_a_managed_env_defining_a_name_the_check_blanks_is_unknown(provider, selections, tmp_path,
                                                                                monkeypatch, capfd, env, verdict):
    """Round 4, finding 1, second input (points 8, 13 and 17): the machine's managed .env is applied
    over the worker's environment, overriding it, and this check blanks every name that is not a
    global setting. A name the file assigns, with any value or none, gives unknown before any
    selection, with nothing written or printed. Global settings, a comment, a line with no
    assignment, an empty file and no file sign in."""
    (tmp_path / "managed").mkdir()
    if env is not None:
        (tmp_path / "managed" / ".env").write_bytes(env)
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(tmp_path / "managed"))
    _worker(_grant())
    before = _files(tmp_path)
    capfd.readouterr()

    assert REAL_LOGIN() == verdict
    assert _files(tmp_path) == before
    assert capfd.readouterr() == ("", "")
    _signed_in_or_nothing_selected(provider, selections, verdict)


@pytest.mark.parametrize("damage, verdict", [("folder", watch.UNKNOWN), ("permission", watch.UNKNOWN),
                                             ("io", watch.UNKNOWN), ("utf-16", watch.UNKNOWN), ("bom", watch.OK)],
                         ids=["folder", "permission", "io", "utf-16", "bom"])
def test_claude_probe_a_managed_env_it_cannot_read_as_the_runtime_does_is_unknown(
        provider, selections, tmp_path, monkeypatch, capfd, damage, verdict):
    """Round 4, finding 1, second input, read strictly: a managed .env of global settings only whose
    read raises (a folder; no permission or an I/O error, raised on that file alone, as root reads any
    mode) or whose text is UTF-16 (the runtime rewrites that as UTF-8 before it applies it) gives
    unknown before any selection, with nothing written or printed. With a UTF-8 byte order mark it is
    read as the runtime reads it and signs in."""
    managed = tmp_path / "managed"
    managed.mkdir()
    if damage == "folder":
        (managed / ".env").mkdir()
    else:
        (managed / ".env").write_bytes("TZ=UTC\n".encode("utf-16") if damage == "utf-16" else b"\xef\xbb\xbfTZ=UTC\n")
    if damage in ("permission", "io"):
        error = PermissionError(13, "Permission denied") if damage == "permission" else OSError(5, "Input/output error")
        real = Path.read_text

        def read_text(self, *args, **kwargs):
            if self == managed / ".env":
                raise error
            return real(self, *args, **kwargs)

        monkeypatch.setattr(Path, "read_text", read_text)
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    _worker(_grant())
    before = _files(tmp_path)
    capfd.readouterr()

    assert REAL_LOGIN() == verdict
    assert _files(tmp_path) == before
    assert capfd.readouterr() == ("", "")
    _signed_in_or_nothing_selected(provider, selections, verdict)


@pytest.mark.asyncio
async def test_claude_probe_an_enabled_secret_source_keeps_a_saved_refusal_silently(home, provider, vault):
    """Round 4, finding 1, through the hourly job (point 13): with the refusal saved, a secret source
    the worker enables gives unknown, keeps the refusal and prints nothing, with no fetch and no
    request; disabled again, the next valid reply prints the recovery."""
    worker = home.root / "profiles" / WORKER
    _worker(_grant())
    runs = []

    def hourly(answer, enabled):
        (worker / "config.yaml").write_text(f"secrets: {{{VAULT}: {{enabled: {enabled}}}}}\n", encoding="utf-8")
        provider.answer_with, sent = answer, len(provider.requests)
        outcome = _job("default", home.root, home.page_check, START + len(runs) * HOUR,
                       job_id=WATCH_JOB, claude_login=REAL_LOGIN)
        saved = json.loads((home.root / watch.STATE_FILE).read_text())[watch.CLAUDE_LOGIN]
        runs.append((outcome.text, saved["state"], len(provider.requests) - sent))

    async with listening(home):
        for answer, enabled in [(_answer(200, MESSAGE), "false"), (_answer(403, REFUSAL), "false"),
                                (_answer(200, MESSAGE), "true"), (_answer(200, MESSAGE), "false")]:
            await asyncio.to_thread(hourly, answer, enabled)

    assert runs[1:] == [(REFUSED_TEXT, watch.REFUSED, 1), ("", watch.REFUSED, 0), (RECOVERED_TEXT, watch.OK, 1)]
    assert vault.fetched == []


# Round 4, finding 2: for anthropic the worker's runtime resolver takes earlier routes before its
# credential pool, among them a configured automatic route to a local endpoint. The grant is used only
# where each earlier rung declines, read-only, and the pool rung's own runtime is the native endpoint.

LOCAL = "http://127.0.0.1:PORT/v1"


@pytest.fixture
def model_server():
    """A synthetic local model server on a free loopback port, as an automatic local route names one:
    it lists one model and keeps each connection made to it."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    connections = []

    class Models(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 - the handler's own name
            body = json.dumps({"object": "list", "data": [{"id": "synthetic-local-model"}]}).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    class Server(ThreadingHTTPServer):
        def verify_request(self, request, client_address):
            connections.append(client_address)
            return True

    server = Server(("127.0.0.1", 0), Models)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield SimpleNamespace(port=server.server_address[1], connections=connections)
    server.shutdown()
    server.server_close()


def _resolved_natively(worker: Path) -> bool:
    """Whether the worker's real runtime resolver, asked for anthropic in the worker's scope as the
    multiplexing gateway runs it (multiplexing on: a name the scope lacks is missing), signs in with
    SIGN_IN on the native Messages endpoint. It runs on a copy of the worker's home, so whatever it
    sets up, seeds or asks for leaves the worker's own home as the check left it; a resolver that
    raises routes nowhere. The switch is set back and the copy removed after."""
    from agent.secret_scope import is_multiplex_active, set_multiplex_active
    from hermes_cli.runtime_provider import resolve_runtime_provider

    copy = shutil.copytree(worker, worker.with_name(f"{worker.name}-resolved"))

    def resolve() -> str:
        try:
            runtime = resolve_runtime_provider(requested="anthropic")
            endpoint = anthropic_adapter._base_client_kwargs(runtime["base_url"], None)[0]
            return repr((runtime["provider"], runtime["api_mode"], endpoint, runtime["api_key"]))
        except Exception:
            return "nowhere"

    multiplexed = is_multiplex_active()
    set_multiplex_active(True)
    try:
        return _profile_scope(copy, resolve) == repr(("anthropic", "anthropic_messages", "https://api.anthropic.com",
                                                      SIGN_IN))
    finally:
        set_multiplex_active(multiplexed)
        shutil.rmtree(copy)


ROUTES = {
    # The resolver's automatic route to a custom or local endpoint, taken before its credential pool.
    "auto-local": ("model: {provider: auto, base_url: 'LOCAL'}", watch.UNKNOWN),
    "provider-unset-local": ("model: {base_url: 'LOCAL'}", watch.UNKNOWN),
    "provider-empty-local": ("model: {provider: '', base_url: 'LOCAL'}", watch.UNKNOWN),
    "provider-zero-local": ("model: {provider: 0, base_url: 'LOCAL'}", watch.UNKNOWN),
    "provider-upper-case-local": ("model: {provider: AUTO, base_url: 'http://127.0.0.1:PORT'}", watch.UNKNOWN),
    "auto-localhost": ("model: {provider: auto, base_url: 'http://localhost:PORT/v1'}", watch.UNKNOWN),
    "auto-with-default-local": ("model: {default: synthetic-model, provider: auto, base_url: 'LOCAL'}",
                                watch.UNKNOWN),
    "nested-default-auto-local": ("model: {default: {model: synthetic-model, provider: auto}, base_url: 'LOCAL'}",
                                  watch.UNKNOWN),
    "older-root-layout-local": ("provider: auto\nbase_url: 'LOCAL'", watch.UNKNOWN),
    "api-base-alias-local": ("model: {provider: auto, api_base: 'LOCAL'}", watch.UNKNOWN),
    "auto-remote-endpoint": ("model: {provider: auto, base_url: 'https://llm.example.invalid/v1'}", watch.UNKNOWN),
    "auto-look-alike-host": ("model: {provider: auto, base_url: 'https://api.anthropic.com.example.invalid/v1'}",
                             watch.UNKNOWN),
    "auto-multibyte-host": ("model: {provider: auto, base_url: 'https://ローカル.example.invalid/v1'}", watch.UNKNOWN),
    "auto-nul": ('model: {provider: auto, base_url: "LOCAL\\0"}', watch.UNKNOWN),
    "auto-negative-base-url": ("model: {provider: auto, base_url: -1}", watch.UNKNOWN),
    # The pool rung's own runtime on another endpoint.
    "anthropic-local-proxy": ("model: {provider: anthropic, base_url: 'http://127.0.0.1:PORT/anthropic'}",
                              watch.UNKNOWN),
    "nested-default-anthropic-other-host": (
        "model: {default: {model: synthetic-model, provider: anthropic}, base_url: 'https://eu.api.anthropic.com'}",
        watch.UNKNOWN),
    # Each earlier rung declines and the pool's runtime is the native endpoint.
    "auto-native-host": ("model: {provider: auto, base_url: 'https://api.anthropic.com'}", watch.OK),
    "auto-openrouter-host": ("model: {provider: auto, base_url: 'https://openrouter.ai/api/v1'}", watch.OK),
    "anthropic-local-not-trusted": ("model: {provider: anthropic, base_url: 'LOCAL'}", watch.OK),
    "other-provider-local": ("model: {provider: openrouter, base_url: 'LOCAL'}", watch.OK),
    "text-model": ("model: synthetic-model", watch.OK),
    "legacy-model-key": ("model: {model: synthetic-model, provider: auto}", watch.OK),
    "base-url-empty": ("model: {provider: auto, base_url: ''}", watch.OK),
    "base-url-blank": ("model: {provider: auto, base_url: '   '}", watch.OK),
    "base-url-zero": ("model: {provider: auto, base_url: 0}", watch.OK),
    "base-url-unset": ("model: {provider: auto}", watch.OK),
}


@pytest.mark.parametrize("config, verdict", list(ROUTES.values()), ids=list(ROUTES))
def test_claude_probe_signs_in_only_where_the_workers_resolver_reaches_the_native_pool(provider, model_server,
                                                                                      monkeypatch, tmp_path, config,
                                                                                      verdict):
    """Round 4, finding 2 (points 8, 9, 23 and 31): for an explicit anthropic request the worker's
    resolver takes a configured automatic route (provider auto or unset, a base URL on no cloud host,
    a look-alike included) before its credential pool, so there the grant is not the route: unknown,
    no client and no request. The local server is never asked, though the resolver itself asks it
    for its model. Where each earlier rung declines and the pool's runtime is native, one request on
    the grant. Each verdict agrees with the real resolver, run on a copy of the worker's home."""
    monkeypatch.setenv("HOME", str(tmp_path / "user"))
    worker = get_hermes_home() / "profiles" / WORKER
    _worker(_grant())
    text = config.replace("LOCAL", LOCAL).replace("PORT", str(model_server.port))
    (worker / "config.yaml").write_text(text + "\n", encoding="utf-8")

    assert REAL_LOGIN() == verdict
    assert model_server.connections == []
    if verdict == watch.OK:
        assert [request.headers["authorization"] for request in provider.requests] == [f"Bearer {SIGN_IN}"]
    else:
        assert (provider.addresses, provider.requests, provider.clients) == ([], [], [])
    assert _resolved_natively(worker) is (verdict == watch.OK)


def _no_route(*args, **kwargs):
    raise ValueError(f"synthetic resolver fault {RAW_ERROR}")


@pytest.mark.parametrize("rung, answer, native", [
    ("_resolve_requested_shortcuts", lambda *args, **kwargs: {
        "provider": "anthropic", "api_mode": "anthropic_messages", "base_url": "https://claude-relay.example.invalid",
        "api_key": CONSOLE_KEY, "source": "synthetic-shortcut", "requested_provider": "anthropic"}, False),
    ("_get_named_custom_provider", lambda *args, **kwargs: {
        "name": "relay", "base_url": "https://claude-relay.example.invalid"}, False),
    ("resolve_provider", lambda *args, **kwargs: "openrouter", False),
    ("resolve_provider", _no_route, False),
    ("credential_pool_matches_provider", lambda *args, **kwargs: False, True),
    ("_resolve_runtime_from_pool_entry", _no_route, False),
], ids=["shortcut-answers", "named-custom-provider", "another-provider", "provider-lookup-raises",
        "pool-of-another-provider", "pool-runtime-raises"])
def test_claude_probe_a_resolver_rung_that_answers_first_or_raises_is_unknown(provider, monkeypatch, tmp_path,
                                                                             capfd, rung, answer, native):
    """Round 4, finding 2: a rung of the worker's resolver that answers before the native pool, or
    raises, leaves the grant unproven: unknown, no client, no request and nothing printed. The real
    resolver run on a copy of the worker's home does not sign in with it natively, but where the pool
    rung declines: its later env rung (``_anthropic_env_runtime``) then takes the grant by another
    lookup (the environment, the pool's first OAuth row, Claude Code's file), which this check does
    not prove."""
    from hermes_cli import runtime_provider

    monkeypatch.setenv("HOME", str(tmp_path / "user"))
    worker = get_hermes_home() / "profiles" / WORKER
    _worker(_grant())
    monkeypatch.setattr(runtime_provider, rung, answer)
    capfd.readouterr()

    assert REAL_LOGIN() == watch.UNKNOWN
    assert (provider.addresses, provider.requests, provider.clients) == ([], [], [])
    assert capfd.readouterr() == ("", "")
    assert _resolved_natively(worker) is native


MODEL_SECTIONS = {
    "null": None, "empty": "", "text": "synthetic-model", "padded-text": "  synthetic-model  ",
    "multibyte-nul-text": "合成モデル\x00", "zero": 0, "negative": -1, "list": ["synthetic-model"], "mapping-empty": {},
    "default": {"default": "synthetic-model"}, "legacy-model-key": {"model": "synthetic-model"},
    "empty-default-and-model-key": {"default": "", "model": "synthetic-model"}, "name-key": {"name": "synthetic-model"},
    "nested-default": {"default": {"model": "synthetic-model", "provider": "anthropic"}},
    "auto-local": {"provider": "auto", "base_url": LOCAL},
    "anthropic-local": {"provider": "anthropic", "base_url": LOCAL},
    "auto-local-with-default": {"default": "synthetic-model", "provider": "auto", "base_url": LOCAL},
    "auto-localhost": {"provider": "auto", "base_url": "http://localhost:PORT"},
    "auto-remote": {"provider": "auto", "base_url": "https://llm.example.invalid/v1"},
}


@pytest.mark.parametrize("model", list(MODEL_SECTIONS.values()), ids=list(MODEL_SECTIONS))
def test_claude_probe_reads_the_model_section_as_the_resolver_does_without_asking_a_local_server(model_server,
                                                                                                model):
    """Round 4, finding 2, the copy pinned: the check reads the worker's ``model`` section as its
    resolver does (``runtime_provider._get_model_config``), but for the model name the resolver asks
    a local server for when ``default`` is empty, which no rung up to the credential pool reads. The
    check asks nothing."""
    from hermes_cli import runtime_provider
    from hermes_cli.config import load_config

    worker = get_hermes_home() / "profiles" / WORKER
    worker.mkdir(parents=True)
    text = yaml.safe_dump({"model": model}).replace("PORT", str(model_server.port))
    (worker / "config.yaml").write_text(text, encoding="utf-8")
    read = {}

    _profile_scope(worker, lambda: read.update(check=watch._claude_model_section(load_config())))
    asked = list(model_server.connections)
    _profile_scope(worker, lambda: read.update(resolver=runtime_provider._get_model_config()))

    assert asked == []
    detected = {"default": "synthetic-local-model"} if model_server.connections else {}
    assert {**read["check"], **detected} == read["resolver"]


@pytest.mark.asyncio
async def test_claude_probe_a_local_automatic_route_keeps_a_saved_refusal_silently(home, provider, model_server):
    """Round 4, finding 2, through the hourly job (point 13): with the refusal saved, an automatic
    route to a local endpoint gives unknown, keeps the refusal and prints nothing, with no request
    and the local server never asked; routed natively again, the next valid reply prints the
    recovery."""
    worker = home.root / "profiles" / WORKER
    _worker(_grant())
    local = "model: {provider: auto, base_url: '%s'}\n" % LOCAL.replace("PORT", str(model_server.port))
    native = "model: {provider: auto, base_url: 'https://api.anthropic.com'}\n"
    runs = []

    def hourly(answer, config):
        (worker / "config.yaml").write_text(config, encoding="utf-8")
        provider.answer_with, sent = answer, len(provider.requests)
        outcome = _job("default", home.root, home.page_check, START + len(runs) * HOUR,
                       job_id=WATCH_JOB, claude_login=REAL_LOGIN)
        saved = json.loads((home.root / watch.STATE_FILE).read_text())[watch.CLAUDE_LOGIN]
        runs.append((outcome.text, saved["state"], len(provider.requests) - sent))

    async with listening(home):
        for answer, config in [(_answer(200, MESSAGE), native), (_answer(403, REFUSAL), native),
                               (_answer(200, MESSAGE), local), (_answer(200, MESSAGE), native)]:
            await asyncio.to_thread(hourly, answer, config)

    assert runs[1:] == [(REFUSED_TEXT, watch.REFUSED, 1), ("", watch.REFUSED, 0), (RECOVERED_TEXT, watch.OK, 1)]
    assert model_server.connections == []


# Round 5: a name the worker's own scope lacks is missing for the worker, as the multiplexing gateway
# reads it (``get_secret`` gives the default and config expansion keeps the reference): never this
# process's environment value and never a blank. An endpoint interpolated from such a name is the
# worker's automatic route, taken before its credential pool.

ENDPOINT = "SYNTHETIC_WORKER_ENDPOINT"
REFERENCES = {"name": "${%s}", "env-name": "${env:%s}"}


@pytest.mark.asyncio
@pytest.mark.parametrize("reference", list(REFERENCES.values()), ids=list(REFERENCES))
async def test_claude_probe_an_endpoint_named_only_in_the_schedulers_environment_keeps_a_saved_refusal(
        home, provider, model_server, monkeypatch, reference):
    """Round 5 (points 8, 9, 13 and 31), through the hourly job: the worker's automatic endpoint is
    interpolated from a name this process's environment sets and the worker's scope lacks. The
    multiplexed worker reads it as missing, keeps the reference and takes its automatic route before
    its credential pool, so with the refusal saved the run is unknown: no request, the refusal kept
    and no sentence. Set to an empty value in the worker's own .env, the name leaves no endpoint: the
    native route, one request and, on a valid reply, the recovery sentence. The worker's real
    resolver, asked for anthropic in its scope with multiplexing on, agrees each hour; the local
    server the scheduler's value names is never asked by the check."""
    worker = home.root / "profiles" / WORKER
    _worker(_grant())
    monkeypatch.setenv(ENDPOINT, LOCAL.replace("PORT", str(model_server.port)))
    native = "model: {provider: auto, base_url: 'https://api.anthropic.com'}\n"
    named = "model: {provider: auto, base_url: '%s'}\n" % (reference % ENDPOINT)
    runs = []

    def hourly(answer, config, env):
        (worker / "config.yaml").write_text(config, encoding="utf-8")
        (worker / ".env").write_text(env, encoding="utf-8")
        provider.answer_with, sent, asked = answer, len(provider.requests), len(model_server.connections)
        outcome = _job("default", home.root, home.page_check, START + len(runs) * HOUR,
                       job_id=WATCH_JOB, claude_login=REAL_LOGIN)
        saved = json.loads((home.root / watch.STATE_FILE).read_text())[watch.CLAUDE_LOGIN]
        runs.append((outcome.text, saved["state"], len(provider.requests) - sent,
                     len(model_server.connections) - asked, _resolved_natively(worker)))

    async with listening(home):
        for answer, config, env in [(_answer(200, MESSAGE), native, ""), (_answer(403, REFUSAL), native, ""),
                                    (_answer(200, MESSAGE), named, ""),
                                    (_answer(200, MESSAGE), named, f"{ENDPOINT}=\n")]:
            await asyncio.to_thread(hourly, answer, config, env)

    assert runs[1:] == [(REFUSED_TEXT, watch.REFUSED, 1, 0, True), ("", watch.REFUSED, 0, 0, False),
                        (RECOVERED_TEXT, watch.OK, 1, 0, True)]


@pytest.fixture
def builder(monkeypatch):
    """Where no SDK is needed: the check's client builder replaced by one that keeps the sign-in each
    client would be built on and builds none (it raises, so nothing is sent); the SDK counts as
    installed. The sign-ins it keeps show where the check took the worker's route as proven."""
    from tools import lazy_deps

    built = []
    available = lazy_deps.is_available

    def build(api_key, base_url=None, timeout=None, **kwargs):
        built.append(api_key)
        raise ConnectionError("synthetic: no client is built here")

    monkeypatch.setattr(anthropic_adapter, "build_anthropic_client", build)
    monkeypatch.setattr(lazy_deps, "is_available",
                        lambda feature, *args, **kwargs: feature == "provider.anthropic" or available(feature, *args, **kwargs))
    return built


@pytest.mark.asyncio
@pytest.mark.parametrize("reference", list(REFERENCES.values()), ids=list(REFERENCES))
async def test_claude_probe_a_name_only_the_scheduler_sets_builds_no_client_in_the_hourly_job(
        home, builder, model_server, monkeypatch, reference):
    """Round 5, the same hourly runs where no SDK is needed: with the refusal saved, the check builds
    no client for an endpoint named by a name only this process's environment sets (unknown, the
    refusal kept, no sentence), and exactly one, on the worker's grant, once the worker's own .env
    sets the name empty. The worker's real resolver agrees each hour."""
    worker = home.root / "profiles" / WORKER
    _worker(_grant())
    monkeypatch.setenv(ENDPOINT, LOCAL.replace("PORT", str(model_server.port)))
    (worker / "config.yaml").write_text("model: {provider: auto, base_url: '%s'}\n" % (reference % ENDPOINT),
                                        encoding="utf-8")
    runs = []

    def hourly(check, env):
        (worker / ".env").write_text(env, encoding="utf-8")
        built, asked = len(builder), len(model_server.connections)
        outcome = _job("default", home.root, home.page_check, START + len(runs) * HOUR,
                       job_id=WATCH_JOB, claude_login=check)
        saved = json.loads((home.root / watch.STATE_FILE).read_text())[watch.CLAUDE_LOGIN]
        runs.append((outcome.text, saved["state"], builder[built:], len(model_server.connections) - asked,
                     _resolved_natively(worker)))

    async with listening(home):
        for check, env in [(lambda: watch.OK, ""), (lambda: watch.REFUSED, ""), (REAL_LOGIN, ""),
                           (REAL_LOGIN, f"{ENDPOINT}=\n")]:
            await asyncio.to_thread(hourly, check, env)

    assert runs[1:] == [(REFUSED_TEXT, watch.REFUSED, [], 0, False), ("", watch.REFUSED, [], 0, False),
                        ("", watch.REFUSED, [SIGN_IN], 0, True)]


GLOBAL_ENDPOINT = "TERMINAL_SYNTHETIC_ENDPOINT"
MULTIBYTE_ENDPOINT = "合成_ENDPOINT"
NAMED_ENDPOINTS = {
    # (the name, this process's environment, the worker's own .env, whether the route is native);
    # None is unset, LOCAL a local model server.
    "scheduler-local": (ENDPOINT, "LOCAL", None, False),
    "scheduler-native-host": (ENDPOINT, "https://api.anthropic.com", None, False),
    "scheduler-empty": (ENDPOINT, "", None, False),
    "scheduler-zero": (ENDPOINT, "0", None, False),
    "scheduler-negative": (ENDPOINT, "-1", None, False),
    "scheduler-multibyte": (ENDPOINT, "https://ローカル.example.invalid/v1", None, False),
    "scheduler-multibyte-name": (MULTIBYTE_ENDPOINT, "https://api.anthropic.com", None, False),
    "missing": (ENDPOINT, None, None, False),
    "worker-empty": (ENDPOINT, "LOCAL", "", True),
    "worker-empty-quoted": (ENDPOINT, "LOCAL", "''", True),
    "worker-multibyte-name-empty": (MULTIBYTE_ENDPOINT, "LOCAL", "", True),
    "worker-native-host": (ENDPOINT, "LOCAL", "https://api.anthropic.com", True),
    "worker-local": (ENDPOINT, None, "LOCAL", False),
    "worker-zero": (ENDPOINT, None, "0", False),
    "worker-negative": (ENDPOINT, None, "-1", False),
    "worker-multibyte": (ENDPOINT, None, "https://ローカル.example.invalid/v1", False),
    "worker-nul": (ENDPOINT, None, "LOCAL\0", False),
    # A global name reads as the worker reads it: this process's environment, never the scope.
    "global-local": (GLOBAL_ENDPOINT, "LOCAL", None, False),
    "global-native-host": (GLOBAL_ENDPOINT, "https://api.anthropic.com", None, True),
    "global-empty": (GLOBAL_ENDPOINT, "", "LOCAL", True),
    "global-only-in-worker-env": (GLOBAL_ENDPOINT, None, "https://api.anthropic.com", False),
}


@pytest.mark.parametrize("reference", list(REFERENCES.values()), ids=list(REFERENCES))
@pytest.mark.parametrize("name, environ, dotenv, native", list(NAMED_ENDPOINTS.values()), ids=list(NAMED_ENDPOINTS))
def test_claude_probe_reads_a_named_endpoint_as_the_multiplexed_worker_does(builder, model_server, monkeypatch,
                                                                            tmp_path, capfd, reference, name,
                                                                            environ, dotenv, native):
    """Round 5 (points 8, 9 and 31): the worker's automatic endpoint named by a ``${NAME}`` or
    ``${env:NAME}`` reference. A name the worker's scope lacks is missing whatever this process's
    environment holds for it (empty, zero, negative, multibyte, a native host), so the reference stays
    and is the automatic route: no client is built. A value the worker's own .env sets, empty
    included, is read as set; a global name is read from this process's environment, as the worker
    reads it. A client is built on the worker's grant exactly where the worker's real resolver signs
    in with it natively; nothing is printed, no local server asked and the environment is as it was."""
    from agent.secret_scope import is_multiplex_active

    monkeypatch.setenv("HOME", str(tmp_path / "user"))
    local = LOCAL.replace("PORT", str(model_server.port))
    if environ is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, environ.replace("LOCAL", local))
    worker = get_hermes_home() / "profiles" / WORKER
    _worker(_grant())
    (worker / "config.yaml").write_text("model: {provider: auto, base_url: '%s'}\n" % (reference % name),
                                        encoding="utf-8")
    if dotenv is not None:
        (worker / ".env").write_text(f"{name}={dotenv.replace('LOCAL', local)}\n", encoding="utf-8")
    before = dict(os.environ)
    capfd.readouterr()

    assert REAL_LOGIN() == watch.UNKNOWN
    assert (builder, model_server.connections) == ([SIGN_IN] if native else [], [])
    assert (dict(os.environ), is_multiplex_active()) == (before, False)
    assert capfd.readouterr() == ("", "")
    assert _resolved_natively(worker) is native


def _attempts(before):
    return [thread for thread in threading.enumerate() if thread.name == "claude-org-login" and thread not in before]


@pytest.mark.parametrize("multiplexed", [False, True], ids=["off", "already-on"])
def test_claude_probe_reads_with_multiplexing_on_and_sets_it_back(builder, monkeypatch, tmp_path, multiplexed):
    """Round 5 (point 31): each read of the worker's selection runs with the gateway's multiplexing
    switch on; when the check returns the switch is as it was before, so the watch's main thread and
    its other checks read as before. The environment is never changed."""
    from agent.secret_scope import is_multiplex_active, set_multiplex_active

    monkeypatch.setenv("HOME", str(tmp_path / "user"))
    _worker(_grant())
    sources_read, seen = watch._claude_sources_read, []
    monkeypatch.setattr(watch, "_claude_sources_read", lambda: seen.append(is_multiplex_active()) or sources_read())
    environ = dict(os.environ)
    set_multiplex_active(multiplexed)
    try:
        verdict, after = REAL_LOGIN(), is_multiplex_active()
    finally:
        set_multiplex_active(False)

    assert (verdict, seen, after, dict(os.environ)) == (watch.UNKNOWN, [True, True], multiplexed, environ)
    if not multiplexed:
        assert builder == [SIGN_IN]


def test_claude_probe_a_read_that_raises_sets_multiplexing_back(builder, monkeypatch, tmp_path, capfd):
    """Round 5 (point 31): a read that raises while the switch is on: unknown, no client, nothing
    printed, and the switch set back."""
    from agent.secret_scope import is_multiplex_active

    monkeypatch.setenv("HOME", str(tmp_path / "user"))
    _worker(_grant())
    seen = []

    def raises(model_cfg):
        seen.append(is_multiplex_active())
        raise OSError(f"synthetic read fault {RAW_ERROR}")

    monkeypatch.setattr(watch, "_claude_rungs_decline", raises)
    capfd.readouterr()

    assert REAL_LOGIN() == watch.UNKNOWN
    assert (seen, is_multiplex_active(), builder) == ([True], False, [])
    assert capfd.readouterr() == ("", "")


def test_claude_probe_at_the_deadline_the_main_thread_sets_multiplexing_back_first(builder, monkeypatch, tmp_path):
    """Round 5 (point 31): a read still running at the check's deadline. The main thread sets the
    switch back before it goes on, and the attempt never sets it on again: while the attempt lives the
    main thread never sees it on, the selection's second read does not start and no client is built."""
    from agent.secret_scope import is_multiplex_active

    monkeypatch.setenv("HOME", str(tmp_path / "user"))
    _worker(_grant())
    monkeypatch.setattr(watch, "CLAUDE_LOGIN_SECONDS", 2.0)
    sources_read, seen, release = watch._claude_sources_read, [], threading.Event()

    def held_up():
        seen.append(is_multiplex_active())
        release.wait(10)
        return sources_read()

    monkeypatch.setattr(watch, "_claude_sources_read", held_up)
    before = set(threading.enumerate())

    verdict, after = REAL_LOGIN(), is_multiplex_active()
    [attempt] = _attempts(before)
    release.set()
    while attempt.is_alive():
        assert not is_multiplex_active()
        attempt.join(0.001)

    assert (verdict, after, is_multiplex_active(), seen, builder) == (watch.UNKNOWN, False, False, [True], [])


@pytest.mark.parametrize("seconds", [0, -1], ids=["zero", "negative"])
def test_claude_probe_with_no_time_left_builds_no_client_and_leaves_multiplexing_off(builder, monkeypatch, tmp_path,
                                                                                   seconds):
    """Round 5 (point 31): no time left for the check: unknown at once, and the switch off for the
    main thread then and for as long as the attempt lives; no client is built."""
    from agent.secret_scope import is_multiplex_active

    monkeypatch.setenv("HOME", str(tmp_path / "user"))
    _worker(_grant())
    monkeypatch.setattr(watch, "CLAUDE_LOGIN_SECONDS", seconds)
    before = set(threading.enumerate())

    verdict, after = REAL_LOGIN(), is_multiplex_active()
    for attempt in _attempts(before):
        while attempt.is_alive():
            assert not is_multiplex_active()
            attempt.join(0.001)

    assert (verdict, after, is_multiplex_active(), builder) == (watch.UNKNOWN, False, False, [])
