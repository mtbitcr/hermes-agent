"""Gateway Run now: POST /api/cron/jobs/{job_id}/run-now on the gateway that owns the job.

Each test serves the adapter's real routes, the profile-prefix and route-allowlist middlewares on a
loopback test server, and runs the merged core (``cron.owner_manual``) against the native store and
ledger of a disposable default profile home. The job is a bounded local script; every key, owner and
job ID is synthetic. Script entries (the ``effects`` file) and ledger rows are counted separately.
"""

import asyncio
import contextlib
import errno
import fcntl
import json
import os
import shutil
import sqlite3
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid1, uuid4

import pytest
import yaml
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer, make_mocked_request

from cron import executions, jobs, scheduler
from cron import owner_manual
from cron.owner_manual import OwnerRunNowRefused
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms import api_server
from gateway.platforms import api_server_cron_run_now as run_now
from gateway.platforms.api_server import APIServerAdapter
from gateway.platforms.base import SendResult

pytestmark = pytest.mark.linux_only  # The core needs the POSIX flock script runner.

KEY = "7c1e9a3b5d2f4e6a8c0b1d3f5e7a9c2b"
OWNER = "synthetic-owner-key"
JOB_ID = "c1329dce3901"
OTHER_JOB_ID = "0a1b2c3d4e5f"
PROFILE = "default"
BEFORE = datetime(2035, 1, 3, 10, tzinfo=timezone.utc)
SLOT = BEFORE + timedelta(hours=4)
RULE = "POST /api/cron/jobs/{job_id}/run-now"
PATH = f"/api/cron/jobs/{JOB_ID}/run-now"
BINDING = {"enabled": True, "owner_key": OWNER, "profile": PROFILE, "job_id": JOB_ID}
RECEIPT_FIELDS = {"id", "status", "claimed_at", "started_at", "finished_at"}
ROUTE_NOT_ALLOWED = "route_not_allowed"
ABSENT = object()

SCRIPT = (
    "import os\n"
    "import time\n"
    "from pathlib import Path\n"
    "home = Path(__file__).parent.parent\n"
    "with (home / 'effects').open('a') as f:\n"
    "    f.write('started\\n')\n"
    "if (home / 'survive').exists() and os.fork() == 0:\n"
    "    # A surviving child: it keeps every inherited descriptor except the output pipes.\n"
    "    os.setsid()\n"
    "    devnull = os.open(os.devnull, os.O_RDWR)\n"
    "    for fd in (0, 1, 2):\n"
    "        os.dup2(devnull, fd)\n"
    "    deadline = time.monotonic() + 25\n"
    "    while not (home / 'release-child').exists() and time.monotonic() < deadline:\n"
    "        time.sleep(0.02)\n"
    "    os._exit(0)\n"
    "if (home / 'hold-script').exists():\n"
    "    deadline = time.monotonic() + 25\n"
    "    while not (home / 'release-script').exists():\n"
    "        assert time.monotonic() < deadline\n"
    "        time.sleep(0.02)\n"
    "with (home / 'effects').open('a') as f:\n"
    "    f.write('finished\\n')\n"
    "print('synthetic job output')\n"
)


def _write_config(home, *, binding=BINDING, routes=(RULE,)):
    cron = {"script_timeout_seconds": 35}
    if binding is not ABSENT:
        cron["owner_run_now"] = binding
    config = {"cron": cron}
    if routes is not None:
        config["gateway"] = {"api_server": {"allowed_routes": list(routes)}}
    (home / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")


@pytest.fixture
def world(monkeypatch):
    from hermes_cli import profiles

    home = Path(os.environ["HERMES_HOME"]).resolve()
    (home / "profiles").mkdir(exist_ok=True)
    monkeypatch.setattr(profiles, "_get_default_hermes_home", lambda: home)
    monkeypatch.setattr(profiles, "_get_profiles_root", lambda: home / "profiles")
    monkeypatch.setattr("hermes_constants.get_default_hermes_root", lambda: home)
    (home / "cron").mkdir(exist_ok=True)
    (home / "scripts").mkdir(exist_ok=True)
    (home / "scripts" / "job.py").write_text(SCRIPT, encoding="utf-8")
    job = {
        "id": JOB_ID, "name": "Synthetic pilot", "enabled": True, "state": "scheduled",
        "schedule": {"kind": "interval", "minutes": 240}, "next_run_at": SLOT.isoformat(),
        "repeat": {"times": None, "completed": 7}, "no_agent": True,
        "script": "job.py", "deliver": "local",
    }
    store = home / "cron" / "jobs.json"
    store.write_text(json.dumps({"jobs": [job]}, indent=4) + "\n", encoding="utf-8")
    _write_config(home)
    monkeypatch.setattr(jobs, "_hermes_now", lambda: BEFORE)
    monkeypatch.setattr(scheduler, "_hermes_now", lambda: BEFORE)
    monkeypatch.setattr(api_server, "_CRON_AVAILABLE", True)
    runner = SimpleNamespace(
        adapters={},
        _profile_adapters={},
        config=SimpleNamespace(multiplex_profiles=False, multiplex_profile_allowlist=None),
        _draining=False,
        _external_drain_active=False,
    )
    monkeypatch.setattr("gateway.run._gateway_runner_ref", lambda: runner)
    adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={"key": KEY}))
    adapter.gateway_runner = runner
    yield SimpleNamespace(home=home, store=store, runner=runner, adapter=adapter)
    for name in ("release-script", "release-child"):
        (home / name).touch()


def _client(adapter):
    """The adapter's routes as ``connect()`` serves them, behind the profile and allowlist middlewares."""
    app = web.Application(
        middlewares=[
            adapter._make_profile_prefix_middleware(),
            adapter._make_route_allowlist_middleware(),
        ]
    )
    for method, path, handler in adapter._http_route_table():
        app.router.add_route(method, path, handler)
        app.router.add_route(method, f"/p/{{profile}}{path}", handler)
    return TestClient(TestServer(app))


def _body(request_id, mode="start", owner=OWNER):
    return {"request_id": request_id, "mode": mode, "owner_key": owner}


async def _post(cli, body=None, *, key=KEY, query=None, path=PATH, raw=None, content_type=None):
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    params = [("profile", PROFILE)] if query is None else query
    if raw is None:
        raw = json.dumps(body).encode("utf-8")
    headers["Content-Type"] = content_type or "application/json"
    return await cli.post(path, params=params, data=raw, headers=headers)


def _effects(home):
    path = home / "effects"
    return path.read_text().splitlines() if path.exists() else []


def _manual_rows(home):
    db = home / "cron" / "executions.db"
    if not db.exists():
        return []
    with contextlib.closing(sqlite3.connect(db)) as conn:
        return conn.execute(
            "SELECT id, status FROM executions WHERE source='owner_manual' ORDER BY claimed_at"
        ).fetchall()


async def _until(check, description, timeout=20.0):
    deadline = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < deadline, description
        await asyncio.sleep(0.02)


def _nothing_started(world, before):
    assert _effects(world.home) == []
    assert _manual_rows(world.home) == []
    assert world.store.read_bytes() == before
    assert world.adapter._pending_agent_requests == 0


@pytest.mark.asyncio
async def test_one_start_runs_once_keeps_the_slot_and_a_retry_reads_the_same_receipt(world, monkeypatch):
    prior = executions.create_execution(
        JOB_ID, source="builtin", scheduled_instant=(SLOT - timedelta(hours=4)).isoformat(),
    )
    prior = executions.finish_execution(prior["id"], success=True)
    before = world.store.read_bytes()
    request_id = str(uuid4())

    async with _client(world.adapter) as cli:
        first = await _post(cli, _body(request_id))
        receipt = await first.json()
        again = await _post(cli, _body(request_id))
        status = await _post(cli, _body(request_id, "status"))

        assert first.status == 202
        assert set(receipt) == RECEIPT_FIELDS
        assert receipt["status"] == "completed"
        assert (again.status, await again.json()) == (200, receipt)
        assert (status.status, await status.json()) == (200, receipt)

    assert _effects(world.home) == ["started", "finished"]
    assert _manual_rows(world.home) == [(receipt["id"], "completed")]
    assert world.store.read_bytes() == before
    assert executions.list_executions(job_id=JOB_ID) == [prior]
    await _until(lambda: world.adapter._pending_agent_requests == 0, "reservation released")
    text = json.dumps(receipt)
    assert OWNER not in text and request_id not in text and "synthetic job output" not in text

    # The later tick still takes the original occurrence.
    monkeypatch.setattr(jobs, "_hermes_now", lambda: SLOT)
    monkeypatch.setattr(scheduler, "_hermes_now", lambda: SLOT)
    assert scheduler.tick(verbose=False) == 1
    assert scheduler.tick(verbose=False) == 0
    slot_rows = [
        (row["scheduled_instant"], row["source"], row["status"])
        for row in executions.list_executions(job_id=JOB_ID)
        if row["scheduled_instant"] == SLOT.isoformat()
    ]
    assert slot_rows == [(SLOT.isoformat(), "builtin", "completed")]
    stored = json.loads(world.store.read_text(encoding="utf-8"))["jobs"][0]
    assert stored["next_run_at"] == (SLOT + timedelta(hours=4)).isoformat()
    assert _manual_rows(world.home) == [(receipt["id"], "completed")]


@pytest.mark.asyncio
async def test_status_without_a_receipt_is_404_no_run_recorded_and_reserves_nothing(world):
    before = world.store.read_bytes()
    async with _client(world.adapter) as cli:
        response = await _post(cli, _body(str(uuid4()), "status"))
        assert response.status == 404
        assert await response.json() == {"detail": {"code": "no_run_recorded"}}
    _nothing_started(world, before)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "binding",
    [
        pytest.param(ABSENT, id="default-off-key-absent"),
        pytest.param(None, id="null-default"),
        pytest.param({}, id="empty-binding"),
        pytest.param({**BINDING, "extra": 1}, id="extra-binding-field"),
        pytest.param({k: v for k, v in BINDING.items() if k != "job_id"}, id="missing-binding-field"),
        pytest.param({**BINDING, "enabled": "yes"}, id="enabled-not-boolean"),
        pytest.param({**BINDING, "enabled": 0}, id="enabled-zero"),
        pytest.param({**BINDING, "owner_key": ""}, id="empty-owner-key"),
        pytest.param({**BINDING, "owner_key": "synthetic-öwner"}, id="multibyte-owner-key"),
        pytest.param({**BINDING, "job_id": -1}, id="negative-job-id"),
        pytest.param({**BINDING, "profile": "Default"}, id="alias-profile"),
        pytest.param({**BINDING, "profile": "planner"}, id="other-profile"),
        pytest.param({**BINDING, "job_id": OTHER_JOB_ID}, id="other-job"),
        pytest.param({**BINDING, "owner_key": "another-owner-key"}, id="other-owner"),
        pytest.param(["enabled", "owner_key"], id="list-binding"),
    ],
)
async def test_missing_malformed_or_mismatched_binding_grants_nothing(world, binding):
    _write_config(world.home, binding=binding)
    before = world.store.read_bytes()
    async with _client(world.adapter) as cli:
        for mode in ("start", "status"):
            response = await _post(cli, _body(str(uuid4()), mode))
            assert response.status == 404
            assert await response.json() == {"detail": {"code": "not_found"}}
    _nothing_started(world, before)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "owner,path,query",
    [
        pytest.param("another-owner-key", PATH, None, id="wrong-owner"),
        pytest.param(OWNER, f"/api/cron/jobs/{OTHER_JOB_ID}/run-now", None, id="wrong-job"),
        pytest.param(OWNER, f"/p/planner{PATH}", [("profile", "planner")], id="unserved-profile-prefix"),
    ],
)
async def test_wrong_target_or_owner_is_a_generic_404(world, owner, path, query):
    (world.home / "profiles" / "planner").mkdir()
    before = world.store.read_bytes()
    async with _client(world.adapter) as cli:
        response = await _post(cli, _body(str(uuid4()), owner=owner), path=path, query=query)
        assert response.status in (401, 404)
        if response.status == 404:
            assert await response.json() == {"detail": {"code": "not_found"}}
    _nothing_started(world, before)


@pytest.mark.asyncio
async def test_forwarded_profile_must_equal_the_serving_profile(world):
    (world.home / "profiles" / "planner").mkdir()
    before = world.store.read_bytes()
    async with _client(world.adapter) as cli:
        response = await _post(cli, _body(str(uuid4())), query=[("profile", "planner")])
        assert response.status == 404
        assert await response.json() == {"detail": {"code": "not_found"}}
    _nothing_started(world, before)


@pytest.mark.asyncio
@pytest.mark.parametrize("prefix", [PROFILE, "planner"], ids=["native-profile-prefix", "other-profile-prefix"])
async def test_an_unresolved_mirror_is_a_generic_404_before_any_receipt_read(world, monkeypatch, prefix):
    """Multiplexing is off, so the resolver selects no profile and the mirror proves no serving context."""
    (world.home / "profiles" / "planner").mkdir()
    calls = []
    monkeypatch.setattr(run_now, "_call_core", lambda *args: calls.append(args))
    before = world.store.read_bytes()
    async with _client(world.adapter) as cli:
        for mode in ("start", "status"):
            response = await _post(cli, _body(str(uuid4()), mode), path=f"/p/{prefix}{PATH}")
            assert response.status == 404
            assert await response.json() == {"detail": {"code": "not_found"}}
    assert calls == []
    _nothing_started(world, before)


@pytest.mark.asyncio
async def test_a_resolved_mirror_works_like_the_native_route(world, monkeypatch):
    from hermes_cli import profiles

    world.runner.config.multiplex_profiles = True
    monkeypatch.setattr(profiles, "profiles_to_serve", lambda **_kwargs: [(PROFILE, world.home)])
    mirror = f"/p/{PROFILE}{PATH}"
    request_id = str(uuid4())
    async with _client(world.adapter) as cli:
        response = await _post(cli, _body(request_id, "status"), path=mirror)
        assert response.status == 404
        assert await response.json() == {"detail": {"code": "no_run_recorded"}}
        response = await _post(cli, _body(request_id), path=mirror)
        assert response.status == 202
        receipt = await response.json()
        await _until(lambda: world.adapter._pending_agent_requests == 0, "reservation released")
        for path in (mirror, PATH):
            replay = await _post(cli, _body(request_id, "status"), path=path)
            assert replay.status == 200
            assert (await replay.json())["id"] == receipt["id"]
    assert _effects(world.home) == ["started", "finished"]
    assert len(_manual_rows(world.home)) == 1


def _raw(request_id, **changes):
    body = _body(request_id)
    body.update(changes)
    return json.dumps(body).encode("utf-8")


GOOD_KEY = "5f0c8d2e-3b7a-4c19-8e6d-2a4b6c8d0e1f"
MALFORMED = [
    pytest.param({"path": "/api/cron/jobs/C1329DCE3901/run-now"}, id="uppercase-job-id"),
    pytest.param({"path": "/api/cron/jobs/c1329dce390/run-now"}, id="short-job-id"),
    pytest.param({"path": "/api/cron/jobs/-1329dce3901/run-now"}, id="negative-job-id"),
    pytest.param({"query": []}, id="missing-profile"),
    pytest.param({"query": [("profile", "")]}, id="empty-profile"),
    pytest.param({"query": [("profile", "Default")]}, id="alias-profile"),
    pytest.param({"query": [("profile", "default"), ("profile", "default")]}, id="duplicate-profile"),
    pytest.param({"query": [("profile", "default"), ("script", "x")]}, id="extra-query"),
    pytest.param({"raw": b""}, id="empty-body"),
    pytest.param({"raw": b"0"}, id="zero-body"),
    pytest.param({"raw": b"run"}, id="not-json"),
    pytest.param({"raw": b"[]"}, id="array-body"),
    pytest.param({"raw": b"{}"}, id="empty-object"),
    pytest.param({"raw": _raw(GOOD_KEY) + b" {}"}, id="trailing-content"),
    pytest.param(
        {"raw": ('{"request_id":"%s","request_id":"%s","mode":"start","owner_key":"%s"}'
                 % (GOOD_KEY, GOOD_KEY, OWNER)).encode()},
        id="duplicate-field",
    ),
    pytest.param({"raw": json.dumps({"request_id": GOOD_KEY, "owner_key": OWNER}).encode()}, id="missing-mode"),
    pytest.param({"raw": _raw(GOOD_KEY, script="job.py")}, id="extra-script"),
    pytest.param({"raw": _raw(GOOD_KEY, schedule={"kind": "interval"})}, id="extra-schedule"),
    pytest.param({"raw": _raw(GOOD_KEY, deliver="telegram")}, id="extra-delivery"),
    pytest.param({"raw": _raw(GOOD_KEY.upper())}, id="uppercase-request-key"),
    pytest.param({"raw": _raw(str(uuid1()))}, id="uuid-v1-request-key"),
    pytest.param({"raw": _raw("00000000-0000-0000-0000-000000000000")}, id="zero-request-key"),
    pytest.param({"raw": _raw(-1)}, id="negative-request-key"),
    pytest.param({"raw": _raw(GOOD_KEY, mode="run")}, id="unknown-mode"),
    pytest.param({"raw": _raw(GOOD_KEY, mode=None)}, id="null-mode"),
    pytest.param({"raw": _raw(GOOD_KEY, owner_key="")}, id="empty-owner"),
    pytest.param({"raw": _raw(GOOD_KEY, owner_key=0)}, id="zero-owner"),
    pytest.param({"raw": _raw(GOOD_KEY, owner_key="synthetic-öwner")}, id="multibyte-owner"),
    pytest.param({"raw": _raw(GOOD_KEY, owner_key="synthetic\x00owner")}, id="nul-owner"),
    pytest.param({"raw": _raw(GOOD_KEY).replace(b"start", b"st\xffrt")}, id="invalid-utf8"),
    pytest.param({"raw": b"\xef\xbb\xbf" + _raw(GOOD_KEY)}, id="utf8-bom"),
    pytest.param({"raw": _raw(GOOD_KEY)[:-1] + b"," + b'"pad":"' + b"x" * 1100 + b'"}'}, id="oversized"),
    pytest.param({"content_type": "text/plain"}, id="text-media-type"),
    pytest.param({"content_type": "application/json; charset=latin-1"}, id="latin1-charset"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("change", MALFORMED)
async def test_malformed_input_is_a_fixed_400_before_any_read(world, change):
    before = world.store.read_bytes()
    async with _client(world.adapter) as cli:
        response = await _post(cli, _body(GOOD_KEY), **change)
        assert response.status == 400
        assert await response.json() == {"detail": {"code": "invalid_request"}}
    _nothing_started(world, before)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "routes",
    [
        pytest.param(None, id="unrestricted-default"),
        pytest.param(("/api/cron",), id="path-prefix"),
        pytest.param(("/",), id="root-prefix"),
        pytest.param(("POST /api/cron/jobs/{job_id}/run",), id="other-rule"),
    ],
)
async def test_only_the_exact_route_rule_gives_authority(world, routes):
    _write_config(world.home, routes=routes)
    before = world.store.read_bytes()
    async with _client(world.adapter) as cli:
        response = await _post(cli, _body(str(uuid4())))
        assert response.status == 403
        assert (await response.json())["error"]["code"] == ROUTE_NOT_ALLOWED
    _nothing_started(world, before)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method,path",
    [
        pytest.param("GET", PATH, id="get"),
        pytest.param("PUT", PATH, id="put"),
        pytest.param("POST", PATH + "/extra", id="extra-segment"),
        pytest.param("POST", PATH.replace("run-now", "run_now"), id="other-spelling"),
        pytest.param("POST", PATH.replace("/run-now", "/run"), id="legacy-trigger"),
    ],
)
async def test_unknown_routes_and_the_legacy_trigger_get_no_authority_from_the_rule(world, method, path):
    before = world.store.read_bytes()
    async with _client(world.adapter) as cli:
        response = await cli.request(
            method,
            path,
            params=[("profile", PROFILE)],
            data=json.dumps(_body(str(uuid4()))).encode("utf-8"),
            headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"},
        )
        assert response.status == 403
        assert (await response.json())["error"]["code"] == ROUTE_NOT_ALLOWED
    _nothing_started(world, before)


@pytest.mark.asyncio
async def test_malformed_config_denies_the_route(world):
    (world.home / "config.yaml").write_text("cron: [unclosed\n", encoding="utf-8")
    before = world.store.read_bytes()
    async with _client(world.adapter) as cli:
        response = await _post(cli, _body(str(uuid4())))
        assert response.status == 403
    _nothing_started(world, before)


@pytest.mark.asyncio
async def test_a_binding_read_that_raises_grants_nothing(world, monkeypatch):
    def broken(_root):
        raise OSError("unreadable")

    monkeypatch.setattr(run_now, "binding_from_config", broken)
    before = world.store.read_bytes()
    async with _client(world.adapter) as cli:
        response = await _post(cli, _body(str(uuid4())))
        assert response.status == 404
    _nothing_started(world, before)


BINDING_LINES = ("enabled: true", f"owner_key: {OWNER}", f"profile: {PROFILE}", f"job_id: '{JOB_ID}'")
ROUTES_YAML = f"gateway:\n  api_server:\n    allowed_routes:\n    - '{RULE}'\n"


def _binding_yaml(*lines):
    return "  owner_run_now:\n" + "".join(f"    {line}\n" for line in lines)


# Each one is the valid binding to the general YAML loader, which keeps the last of two equal keys.
AMBIGUOUS_CRON = [
    pytest.param("cron:\n" + _binding_yaml("enabled: false", *BINDING_LINES), id="conflicting-enabled"),
    pytest.param("cron:\n" + _binding_yaml(f"job_id: '{OTHER_JOB_ID}'", *BINDING_LINES), id="conflicting-job-id"),
    pytest.param("cron:\n" + _binding_yaml(*BINDING_LINES, f"profile: {PROFILE}"), id="repeated-equal-field"),
    pytest.param(
        "cron:\n" + _binding_yaml("enabled: false", *BINDING_LINES[1:]) + _binding_yaml(*BINDING_LINES),
        id="two-bindings",
    ),
    pytest.param(
        "cron:\n" + _binding_yaml("enabled: false", *BINDING_LINES[1:]) + "cron:\n" + _binding_yaml(*BINDING_LINES),
        id="two-cron-sections",
    ),
    pytest.param("model: first\ncron:\n" + _binding_yaml(*BINDING_LINES) + "model: second\n", id="ambiguous-root"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("cron_yaml", AMBIGUOUS_CRON)
async def test_an_ambiguous_binding_on_disk_grants_nothing_and_never_reaches_the_core(world, monkeypatch, cron_yaml):
    text = cron_yaml + ROUTES_YAML
    assert run_now.binding_from_config(yaml.safe_load(text)) == BINDING
    (world.home / "config.yaml").write_text(text, encoding="utf-8")
    # A root key named twice leaves the route rule unproven too, so the rule check refuses first.
    keys = [key.value for key, _ in yaml.compose(text).value]
    status = 403 if len(keys) != len(set(keys)) else 404
    calls = []
    monkeypatch.setattr(run_now, "_call_core", lambda *args: calls.append(args))
    before = world.store.read_bytes()
    async with _client(world.adapter) as cli:
        for mode in ("start", "status"):
            response = await _post(cli, _body(str(uuid4()), mode))
            assert response.status == status
            reply = await response.json()
            if status == 403:
                assert reply["error"]["code"] == ROUTE_NOT_ALLOWED
            else:
                assert reply == {"detail": {"code": "not_found"}}
    assert calls == []
    _nothing_started(world, before)


RAISES = object()


@pytest.mark.parametrize(
    "content,expected",
    [
        pytest.param(None, None, id="missing-file"),
        pytest.param(b"", None, id="empty-file"),
        pytest.param(b"  \n# only a comment\n", None, id="whitespace-and-comment"),
        # Blank to Python but not to YAML: the dashboard's reader still raises on it.
        pytest.param(b"\x0c\n# only a comment\n", RAISES, id="form-feed-and-comment"),
        pytest.param(yaml.safe_dump({"cron": {"owner_run_now": BINDING}}).encode(), BINDING,
                     id="written-by-the-previous-version"),
        pytest.param(("model:\n  name: first\n  name: second\ncron:\n" + _binding_yaml(*BINDING_LINES)).encode(),
                     BINDING, id="duplicate-off-the-path"),
        pytest.param(("model: modèle\ncron:\n" + _binding_yaml(*BINDING_LINES)).encode("utf-8"), BINDING,
                     id="multibyte-text-off-the-path"),
        pytest.param(("cron:\n" + _binding_yaml("owner_key: synthetic-ownér-key", *BINDING_LINES[2:],
                                                 BINDING_LINES[0])).encode("utf-8"), None,
                     id="multibyte-owner-key"),
        pytest.param(("cron:\n" + _binding_yaml(*BINDING_LINES)).encode() + b"\x00\n", RAISES, id="nul-byte"),
        pytest.param(b"\xff\xfecron: {}\n", RAISES, id="invalid-utf8"),
        pytest.param(b"cron: [unclosed\n", RAISES, id="unparseable"),
        pytest.param(b"cron: {}\n---\ncron: {}\n", RAISES, id="two-documents"),
    ],
)
def test_the_strict_binding_reader(tmp_path, content, expected):
    path = tmp_path / "config.yaml"
    if content is not None:
        path.write_bytes(content)
    if expected is RAISES:
        with pytest.raises((yaml.YAMLError, ValueError)):
            run_now.read_binding(path)
    else:
        assert run_now.read_binding(path) == expected


@pytest.mark.parametrize("cron_yaml", AMBIGUOUS_CRON)
def test_the_strict_binding_reader_refuses_every_ambiguous_mapping(tmp_path, cron_yaml):
    path = tmp_path / "config.yaml"
    path.write_text(cron_yaml + ROUTES_YAML, encoding="utf-8")
    assert run_now.read_binding(path) is None


@pytest.mark.asyncio
async def test_a_binding_read_error_below_the_reader_grants_nothing(world, monkeypatch):
    """The error is injected into the file read for the config path only; the reader itself runs."""
    import builtins

    config = os.fspath(world.home / "config.yaml")
    real_open = builtins.open

    def failing_open(file, *args, **kwargs):
        if isinstance(file, (str, os.PathLike)) and os.fspath(file) == config:
            raise OSError(errno.EIO, "synthetic read error", config)
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", failing_open)
    with pytest.raises(OSError):
        run_now.read_binding(config)
    calls = []
    monkeypatch.setattr(run_now, "_call_core", lambda *args: calls.append(args))
    before = world.store.read_bytes()
    async with _client(world.adapter) as cli:
        response = await _post(cli, _body(str(uuid4())))
        # The route's one config read gives the rule as well, so the failed read proves no rule.
        assert response.status == 403
        assert (await response.json())["error"]["code"] == ROUTE_NOT_ALLOWED
    assert calls == []
    _nothing_started(world, before)


# Each one is the exact rule to the general YAML loader, which keeps the last of two equal keys.
AMBIGUOUS_POLICY = [
    pytest.param(
        "gateway:\n  api_server:\n    allowed_routes:\n    - /api/cron\n    allowed_routes:\n    - '" + RULE + "'\n",
        id="allowed-routes-twice",
    ),
    pytest.param(
        "gateway:\n  api_server:\n    allowed_routes: '" + RULE + "'\n    allowed_routes: '" + RULE + "'\n",
        id="same-rule-twice",
    ),
    pytest.param("gateway:\n  api_server:\n    allowed_routes: []\n  api_server:\n    allowed_routes:\n    - '"
                 + RULE + "'\n", id="api-server-twice"),
    pytest.param("gateway:\n  api_server:\n    allowed_routes:\n    - /\n" + ROUTES_YAML, id="gateway-twice"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("policy_yaml", AMBIGUOUS_POLICY)
async def test_an_ambiguous_route_policy_on_disk_grants_nothing_and_never_reaches_the_core(
    world, monkeypatch, policy_yaml
):
    from gateway.platforms.api_server_route_list import _classify_allowed_routes

    text = "cron:\n" + _binding_yaml(*BINDING_LINES) + policy_yaml
    legacy = yaml.safe_load(text)
    assert _classify_allowed_routes(legacy) == (api_server._ROUTES_ALLOWLIST, [RULE])
    assert run_now.binding_from_config(legacy) == BINDING
    (world.home / "config.yaml").write_text(text, encoding="utf-8")
    calls = []
    monkeypatch.setattr(run_now, "_call_core", lambda *args: calls.append(args))
    before = world.store.read_bytes()
    async with _client(world.adapter) as cli:
        for mode in ("start", "status"):
            response = await _post(cli, _body(str(uuid4()), mode))
            assert response.status == 403
            assert (await response.json())["error"]["code"] == ROUTE_NOT_ALLOWED
    assert calls == []
    _nothing_started(world, before)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "policy_yaml",
    [
        pytest.param("model:\n  name: first\n  name: second\n" + ROUTES_YAML, id="duplicate-in-another-section"),
        pytest.param("gateway:\n  other:\n    name: first\n    name: second\n" + ROUTES_YAML[len("gateway:\n"):],
                     id="duplicate-beside-api-server"),
        pytest.param("gateway:\n  api_server:\n    other:\n      name: first\n      name: second\n"
                     + ROUTES_YAML[len("gateway:\n  api_server:\n"):], id="duplicate-beside-the-rule"),
        pytest.param(ROUTES_YAML, id="unambiguous-rule"),
        pytest.param("gateway:\n  api_server:\n    allowed_routes: 'post  /api/cron/jobs/{job_id}/run-now/'\n",
                     id="unambiguous-rule-normalized"),
    ],
)
async def test_a_duplicate_off_the_policy_path_or_an_unambiguous_rule_still_works(world, policy_yaml):
    (world.home / "config.yaml").write_text("cron:\n" + _binding_yaml(*BINDING_LINES) + policy_yaml, encoding="utf-8")
    request_id = str(uuid4())
    async with _client(world.adapter) as cli:
        first = await _post(cli, _body(request_id))
        assert first.status == 202
        receipt = await first.json()
        status = await _post(cli, _body(request_id, "status"))
        assert (status.status, await status.json()) == (200, receipt)
        await _until(lambda: world.adapter._pending_agent_requests == 0, "reservation released")
    assert _effects(world.home) == ["started", "finished"]
    assert _manual_rows(world.home) == [(receipt["id"], "completed")]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "on_disk,route_reads,expected",
    [
        pytest.param("both", "binding-only", (403, ROUTE_NOT_ALLOWED), id="its-read-has-no-rule"),
        pytest.param("both", "rule-only", (404, "not_found"), id="its-read-has-no-binding"),
        pytest.param("rule-only", "both", (404, "no_run_recorded"), id="its-read-has-both"),
    ],
)
async def test_one_request_takes_the_rule_and_the_binding_from_its_one_config_read(
    world, monkeypatch, on_disk, route_reads, expected
):
    """The route's own read of the config path is served from memory; the middleware still reads the disk."""
    import builtins
    import io

    contents = {
        "both": "cron:\n" + _binding_yaml(*BINDING_LINES) + ROUTES_YAML,
        "binding-only": "cron:\n" + _binding_yaml(*BINDING_LINES),
        "rule-only": ROUTES_YAML,
    }
    config = os.fspath(world.home / "config.yaml")
    (world.home / "config.yaml").write_text(contents[on_disk], encoding="utf-8")
    real_open, opened = builtins.open, []

    def route_read(file, *args, **kwargs):
        if isinstance(file, (str, os.PathLike)) and os.fspath(file) == config:
            opened.append(file)
            return io.StringIO(contents[route_reads])
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", route_read)
    real_core, modes = run_now._call_core, []
    monkeypatch.setattr(run_now, "_call_core", lambda grant, call, mode: modes.append(mode) or real_core(grant, call, mode))
    before = world.store.read_bytes()
    async with _client(world.adapter) as cli:
        response = await _post(cli, _body(str(uuid4()), "status"))
        reply = await response.json()
    assert len(opened) == 1
    if expected[0] == 403:
        assert (response.status, reply["error"]["code"]) == expected
    else:
        assert (response.status, reply) == (expected[0], {"detail": {"code": expected[1]}})
    assert modes == (["status"] if expected[1] == "no_run_recorded" else [])
    _nothing_started(world, before)


@pytest.mark.asyncio
async def test_a_config_snapshot_that_raises_grants_nothing(world, monkeypatch):
    def broken(_path):
        raise ValueError("unclassifiable")

    monkeypatch.setattr(run_now, "read_config_snapshot", broken)
    calls = []
    monkeypatch.setattr(run_now, "_call_core", lambda *args: calls.append(args))
    before = world.store.read_bytes()
    async with _client(world.adapter) as cli:
        for mode in ("start", "status"):
            response = await _post(cli, _body(str(uuid4()), mode))
            assert response.status == 403
            assert (await response.json())["error"]["code"] == ROUTE_NOT_ALLOWED
    assert calls == []
    _nothing_started(world, before)


UNRESTRICTED, DENY_ALL, ALLOWLIST = api_server._ROUTES_UNRESTRICTED, api_server._ROUTES_DENY_ALL, api_server._ROUTES_ALLOWLIST


@pytest.mark.parametrize(
    "content,expected",
    [
        pytest.param(None, (UNRESTRICTED, [], None), id="missing-file"),
        pytest.param(b"", (UNRESTRICTED, [], None), id="empty-file"),
        pytest.param(b"  \n# only a comment\n", (UNRESTRICTED, [], None), id="whitespace-and-comment"),
        # Blank by _read_raw_config_root's own test, so absent as there.
        pytest.param(b"\x0c\n# only a comment\n", (UNRESTRICTED, [], None), id="form-feed-and-comment"),
        pytest.param(b"null\n", (DENY_ALL, [], None), id="explicit-null-root"),
        pytest.param(b"- a\n- b\n", (DENY_ALL, [], None), id="list-root"),
        pytest.param(yaml.safe_dump({"cron": {"owner_run_now": BINDING},
                                     "gateway": {"api_server": {"allowed_routes": [RULE]}}}).encode(),
                     (ALLOWLIST, [RULE], BINDING), id="written-by-the-previous-version"),
        pytest.param(b"gateway:\n  api_server:\n    allowed_routes: 0\n", (DENY_ALL, [], None), id="zero"),
        pytest.param(b"gateway:\n  api_server:\n    allowed_routes: -1\n", (DENY_ALL, [], None), id="negative"),
        pytest.param(b"gateway:\n  api_server:\n    allowed_routes: []\n", (UNRESTRICTED, [], None), id="empty-list"),
        pytest.param(b"gateway:\n  api_server:\n    allowed_routes: ''\n", (DENY_ALL, [], None), id="empty-string"),
        pytest.param(("model: modèle\n" + ROUTES_YAML).encode("utf-8"), (ALLOWLIST, [RULE], None),
                     id="multibyte-text-off-the-path"),
        pytest.param(ROUTES_YAML.replace("run-now", "run-nöw").encode("utf-8"),
                     (ALLOWLIST, [RULE.replace("run-now", "run-nöw")], None), id="multibyte-rule-is-another-rule"),
        pytest.param(("model:\n  name: first\n  name: second\ncron:\n" + _binding_yaml(*BINDING_LINES)
                      + ROUTES_YAML).encode(), (ALLOWLIST, [RULE], BINDING), id="duplicate-off-the-path"),
        pytest.param(ROUTES_YAML.encode() + b"\x00\n", RAISES, id="nul-byte"),
        pytest.param(b"\xff\xfegateway: {}\n", RAISES, id="invalid-utf8"),
        pytest.param(b"gateway: [unclosed\n", RAISES, id="unparseable"),
        pytest.param(b"gateway: {}\n---\ngateway: {}\n", RAISES, id="two-documents"),
    ],
)
def test_the_strict_config_snapshot(tmp_path, content, expected):
    path = tmp_path / "config.yaml"
    if content is not None:
        path.write_bytes(content)
    if expected is RAISES:
        with pytest.raises((yaml.YAMLError, ValueError)):
            run_now.read_config_snapshot(path)
        return
    mode, patterns, root = run_now.read_config_snapshot(path)
    assert (mode, patterns, run_now.binding_from_config(root)) == expected


@pytest.mark.parametrize("policy_yaml", AMBIGUOUS_POLICY)
def test_the_strict_config_snapshot_gives_no_rule_for_an_ambiguous_policy(tmp_path, policy_yaml):
    path = tmp_path / "config.yaml"
    path.write_text(policy_yaml, encoding="utf-8")
    mode, patterns, _root = run_now.read_config_snapshot(path)
    assert mode != api_server._ROUTES_ALLOWLIST and patterns == []


def test_a_config_snapshot_that_cannot_be_classified_raises(tmp_path, monkeypatch):
    from gateway.platforms import api_server_route_list

    def broken(_raw):
        raise TypeError("unclassifiable")

    monkeypatch.setattr(api_server_route_list, "_classify_allowed_routes", broken)
    path = tmp_path / "config.yaml"
    path.write_text(ROUTES_YAML, encoding="utf-8")
    with pytest.raises(TypeError):
        run_now.read_config_snapshot(path)


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["wrong-key-0123456789abcdef0123", "", "x"])
async def test_wrong_or_missing_key_is_refused(world, key):
    before = world.store.read_bytes()
    async with _client(world.adapter) as cli:
        response = await _post(cli, _body(str(uuid4())), key=key)
        assert response.status == 401
    _nothing_started(world, before)


@pytest.mark.asyncio
async def test_keyless_listener_is_refused(world, monkeypatch):
    monkeypatch.delenv("API_SERVER_KEY", raising=False)
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    adapter.gateway_runner = world.runner
    assert adapter._check_auth(make_mocked_request("POST", PATH)) is None  # keyless local wiring
    before = world.store.read_bytes()
    async with _client(adapter) as cli:
        response = await _post(cli, _body(str(uuid4())), key=None)
        assert response.status == 401
        assert (await response.json())["error"]["code"] == "gateway_auth_failed"
    assert _manual_rows(world.home) == [] and world.store.read_bytes() == before


@pytest.mark.asyncio
async def test_the_gateways_own_refusals_are_the_envelopes_the_dashboard_reads_as_no_submission(
    world, monkeypatch
):
    replies = []

    async def collect(adapter, **kwargs):
        async with _client(adapter) as cli:
            response = await _post(cli, _body(str(uuid4())), **kwargs)
            replies.append((response.status, await response.read(), response.headers.get("Content-Type")))

    await collect(world.adapter, key="wrong-key-0123456789abcdef0123")  # the key gate
    _write_config(world.home, routes=("POST /api/cron/jobs/{job_id}/run",))
    await collect(world.adapter)  # the route allowlist middleware
    _write_config(world.home, routes=None)
    await collect(world.adapter)  # the handler's own exact-rule gate
    _write_config(world.home)
    monkeypatch.delenv("API_SERVER_KEY", raising=False)
    keyless = APIServerAdapter(PlatformConfig(enabled=True))
    keyless.gateway_runner = world.runner
    await collect(keyless, key=None)  # the handler's keyless refusal
    assert [status for status, _content, _type in replies] == [401, 403, 403, 401]
    for status, content, content_type in replies:
        assert run_now.reply_answer("start", status, content, content_type) == run_now.UNAVAILABLE
        assert run_now.reply_answer("status", status, content, content_type) == run_now.UNAVAILABLE
    assert _manual_rows(world.home) == []


class _Transport:
    def __init__(self, peer):
        self.peer = peer

    def get_extra_info(self, name, default=None):
        return self.peer if name == "peername" else default

    def is_closing(self):
        return False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "peer",
    [
        pytest.param(("203.0.113.7", 40000), id="remote-ipv4"),
        pytest.param(("2001:db8::7", 40000, 0, 0), id="remote-ipv6"),
        pytest.param("", id="unix-socket"),
        pytest.param(None, id="no-peer"),
    ],
)
async def test_false_forwarded_peer_is_refused(world, peer):
    handler = run_now.route(world.adapter)
    request = make_mocked_request(
        "POST",
        f"{PATH}?profile={PROFILE}",
        headers={
            "Authorization": f"Bearer {KEY}",
            "X-Forwarded-For": "127.0.0.1",
            "X-Real-IP": "127.0.0.1",
            "Content-Type": "application/json",
        },
        match_info={"job_id": JOB_ID},
        transport=_Transport(peer),
    )
    before = world.store.read_bytes()
    response = await handler(request)
    assert response.status == 403
    _nothing_started(world, before)


@pytest.mark.asyncio
@pytest.mark.parametrize("gate", ["draining", "external_drain", "no_runner", "journeys_hold", "estop"])
async def test_detectable_hold_or_drain_starts_nothing_but_a_receipt_stays_readable(world, monkeypatch, gate):
    recorded = str(uuid4())
    async with _client(world.adapter) as cli:
        first = await _post(cli, _body(recorded))
        assert first.status == 202
        receipt = await first.json()
        before = world.store.read_bytes()
        effects = _effects(world.home)

        if gate == "draining":
            world.runner._draining = True
        elif gate == "external_drain":
            world.runner._external_drain_active = True
        elif gate == "no_runner":
            world.adapter.gateway_runner = None
            monkeypatch.setattr("gateway.run._gateway_runner_ref", lambda: None)
        elif gate == "journeys_hold":
            from hermes_cli import journeys_hold

            monkeypatch.setattr(
                journeys_hold, "state",
                lambda now: {"active": True, "reason": "running", "latest_end": now + 60},
            )
        else:
            monkeypatch.setattr("agent.estop.is_engaged", lambda: True)

        refused = await _post(cli, _body(str(uuid4())))
        assert refused.status == 503
        assert await refused.json() == {"detail": {"code": "gateway_unavailable"}}
        for mode in ("start", "status"):
            replay = await _post(cli, _body(recorded, mode))
            assert (replay.status, await replay.json()) == (200, receipt)

    assert _effects(world.home) == effects == ["started", "finished"]
    assert _manual_rows(world.home) == [(receipt["id"], "completed")]
    assert world.store.read_bytes() == before
    await _until(lambda: world.adapter._pending_agent_requests == 0, "reservation released")


@pytest.mark.asyncio
async def test_a_hold_read_that_raises_counts_as_no_hold(world, monkeypatch):
    from hermes_cli import journeys_hold

    def broken(_now):
        raise OSError("unreadable hold")

    monkeypatch.setattr(journeys_hold, "state", broken)
    async with _client(world.adapter) as cli:
        response = await _post(cli, _body(str(uuid4())))
        assert response.status == 202
    assert _effects(world.home) == ["started", "finished"]


@pytest.mark.asyncio
async def test_a_delayed_hold_check_uses_the_time_of_the_check(world, monkeypatch):
    """A real journeys marker whose run starts while the queued hold check waits for a worker holds the start."""
    from concurrent.futures import ThreadPoolExecutor

    from hermes_cli import journeys_hold

    monkeypatch.setattr(journeys_hold, "get_default_hermes_root", lambda: world.home)
    marker_start = int(time.time()) + 2  # a whole second, one to two seconds ahead
    (world.home / "journeys").mkdir()
    (world.home / "journeys" / "settings").touch()
    started = datetime.fromtimestamp(marker_start, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    (world.home / "journeys" / "result").write_text(f"result=started\nstarted={started}\n", encoding="utf-8")
    real_state = journeys_hold.state
    assert real_state(time.time())["active"] is False

    # One executor worker: the status read leaves it busy until the run has started, so the hold
    # check queued after it is delayed past the marker's start.
    executor = ThreadPoolExecutor(max_workers=1)
    asyncio.get_running_loop().set_default_executor(executor)
    real_core, checked = run_now._call_core, []

    def status_then_busy_worker(grant, call, mode):
        result = real_core(grant, call, mode)
        if mode == "status":
            executor.submit(lambda: time.sleep(max(0.0, marker_start + 0.25 - time.time())))
        return result

    def recorded_state(now):
        checked.append(now)
        return real_state(now)

    monkeypatch.setattr(run_now, "_call_core", status_then_busy_worker)
    monkeypatch.setattr(journeys_hold, "state", recorded_state)
    before = world.store.read_bytes()
    async with _client(world.adapter) as cli:
        response = await _post(cli, _body(str(uuid4())))
        assert response.status == 503
        assert await response.json() == {"detail": {"code": "gateway_unavailable"}}
    assert len(checked) == 1 and checked[0] >= marker_start
    assert real_state(checked[0])["active"] is True
    _nothing_started(world, before)


@pytest.mark.asyncio
async def test_disabled_binding_replays_a_prior_receipt_and_starts_no_new_key(world):
    recorded = str(uuid4())
    async with _client(world.adapter) as cli:
        first = await _post(cli, _body(recorded))
        receipt = await first.json()
        _write_config(world.home, binding={**BINDING, "enabled": False})
        before = world.store.read_bytes()

        for mode in ("start", "status"):
            replay = await _post(cli, _body(recorded, mode))
            assert (replay.status, await replay.json()) == (200, receipt)
        fresh = str(uuid4())
        refused = await _post(cli, _body(fresh))
        assert refused.status == 409
        assert await refused.json() == {"detail": {"code": "not_eligible", "reason": "disabled"}}
        unknown = await _post(cli, _body(fresh, "status"))
        assert unknown.status == 404
        assert await unknown.json() == {"detail": {"code": "no_run_recorded"}}

    assert _effects(world.home) == ["started", "finished"]
    assert _manual_rows(world.home) == [(receipt["id"], "completed")]
    assert world.store.read_bytes() == before


@pytest.mark.asyncio
async def test_ineligible_job_is_a_fixed_409_before_submission(world):
    stored = json.loads(world.store.read_text())
    stored["jobs"][0]["enabled"] = False
    stored["jobs"][0]["state"] = "paused"
    world.store.write_text(json.dumps(stored, indent=4) + "\n", encoding="utf-8")
    before = world.store.read_bytes()
    async with _client(world.adapter) as cli:
        response = await _post(cli, _body(str(uuid4())))
        assert response.status == 409
        assert await response.json() == {"detail": {"code": "not_eligible", "reason": "ineligible"}}
    # The core refused on the worker: the reply can come before the worker queues the release.
    await _until(lambda: world.adapter._pending_agent_requests == 0, "reservation released")
    _nothing_started(world, before)


@pytest.mark.asyncio
async def test_start_outliving_the_wait_is_202_with_its_durable_receipt_and_blocks_a_second_key(
    world, monkeypatch
):
    monkeypatch.setattr(run_now, "WAIT_SECONDS", 1.0)
    (world.home / "hold-script").touch()
    request_id = str(uuid4())
    async with _client(world.adapter) as cli:
        first = await _post(cli, _body(request_id))
        assert first.status == 202
        receipt = await first.json()
        assert receipt["status"] in ("claimed", "running")
        assert world.adapter._pending_agent_requests == 1

        same = await _post(cli, _body(request_id))
        assert same.status == 200
        assert (await same.json())["id"] == receipt["id"]
        other = await _post(cli, _body(str(uuid4())))
        assert other.status == 409
        assert await other.json() == {"detail": {"code": "not_eligible", "reason": "busy"}}

        (world.home / "release-script").touch()
        await _until(lambda: world.adapter._pending_agent_requests == 0, "reservation released")
        done = await _post(cli, _body(request_id, "status"))
        finished = await done.json()
        assert (done.status, finished["id"], finished["status"]) == (200, receipt["id"], "completed")

    assert _effects(world.home) == ["started", "finished"]
    assert _manual_rows(world.home) == [(receipt["id"], "completed")]


@pytest.mark.asyncio
async def test_client_disconnect_cannot_cancel_the_run_or_its_reservation(world):
    (world.home / "hold-script").touch()
    request_id = str(uuid4())
    async with _client(world.adapter) as cli:
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(_post(cli, _body(request_id)), 0.5)
        await _until(lambda: _effects(world.home) == ["started"], "script entry")
        assert world.adapter._pending_agent_requests == 1
        (world.home / "release-script").touch()
        await _until(lambda: world.adapter._pending_agent_requests == 0, "reservation released")
        status = await _post(cli, _body(request_id, "status"))
        assert status.status == 200
        assert (await status.json())["status"] == "completed"
    assert _effects(world.home) == ["started", "finished"]
    assert len(_manual_rows(world.home)) == 1


@pytest.mark.asyncio
async def test_reservation_lasts_until_a_surviving_child_releases_the_native_fence(world):
    (world.home / "survive").touch()
    async with _client(world.adapter) as cli:
        response = await _post(cli, _body(str(uuid4())))
        assert response.status == 202
        receipt = await response.json()
        assert receipt["status"] == "running"
        await asyncio.sleep(1.0)
        assert world.adapter._pending_agent_requests == 1
        assert executions._owner_manual_worker_is_live(JOB_ID)

        (world.home / "release-child").touch()
        await _until(lambda: world.adapter._pending_agent_requests == 0, "reservation released")
    assert not executions._owner_manual_worker_is_live(JOB_ID)


@pytest.mark.asyncio
async def test_unreadable_fence_is_never_proof_of_teardown(world, monkeypatch):
    (world.home / "hold-script").touch()
    live = {"value": True}
    monkeypatch.setattr(run_now, "_fence_may_be_held", lambda _job_id: live["value"])
    monkeypatch.setattr(run_now, "WAIT_SECONDS", 0.5)
    async with _client(world.adapter) as cli:
        response = await _post(cli, _body(str(uuid4())))
        assert response.status == 202
        (world.home / "release-script").touch()
        await _until(lambda: _effects(world.home) == ["started", "finished"], "script finished")
        await asyncio.sleep(1.0)
        assert world.adapter._pending_agent_requests == 1
        live["value"] = False
        await _until(lambda: world.adapter._pending_agent_requests == 0, "reservation released")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "call,error",
    [
        pytest.param("lstat", OSError, id="fence-metadata-read"),
        pytest.param("open", OSError, id="native-liveness-check"),
        pytest.param("open", ValueError, id="native-liveness-check-raises"),
    ],
)
async def test_a_fence_read_error_keeps_the_reservation_until_the_child_exits_and_the_error_clears(
    world, monkeypatch, call, error
):
    """The error is injected at the os level for the fence path only; the fence helper itself runs."""
    (world.home / "survive").touch()
    fence = os.fspath(executions._owner_manual_lock_path(JOB_ID))
    real_open, real_call = os.open, getattr(os, call)
    failing = {"on": False}

    def injected(path, *args, **kwargs):
        if failing["on"] and isinstance(path, (str, os.PathLike)) and os.fspath(path) == fence:
            raise OSError(errno.EIO, "synthetic fence read error", fence) if error is OSError else error("synthetic")
        return real_call(path, *args, **kwargs)

    def child_gone():
        fd = real_open(fence, os.O_RDWR | os.O_NOFOLLOW)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        finally:
            os.close(fd)
        return True

    monkeypatch.setattr(os, call, injected)
    async with _client(world.adapter) as cli:
        response = await _post(cli, _body(str(uuid4())))
        assert response.status == 202
        assert (await response.json())["status"] == "running"
        failing["on"] = True
        await asyncio.sleep(1.0)
        assert not child_gone()
        assert world.adapter._pending_agent_requests == 1

        (world.home / "release-child").touch()
        await _until(child_gone, "child exited")
        await asyncio.sleep(0.5)
        # The child is gone, but a fence that cannot be read proves no teardown.
        assert world.adapter._pending_agent_requests == 1
        failing["on"] = False
        await _until(lambda: world.adapter._pending_agent_requests == 0, "reservation released")


@pytest.mark.asyncio
async def test_drain_that_wins_starts_nothing_and_a_reservation_that_wins_is_seen_by_the_drain(world):
    async with _client(world.adapter) as cli:
        world.runner._draining = True
        refused = await _post(cli, _body(str(uuid4())))
        assert refused.status == 503
        assert _manual_rows(world.home) == []
        world.runner._draining = False

        (world.home / "hold-script").touch()
        task = asyncio.ensure_future(_post(cli, _body(str(uuid4()))))
        await _until(lambda: _effects(world.home) == ["started"], "script entry")
        world.runner._draining = True  # the drain starts after the reservation
        assert world.adapter._pending_agent_requests == 1
        (world.home / "release-script").touch()
        response = await task
        assert response.status == 202
        await _until(lambda: world.adapter._pending_agent_requests == 0, "reservation released")
    assert _effects(world.home) == ["started", "finished"]


@pytest.mark.asyncio
async def test_concurrent_duplicate_keys_get_one_execution_and_the_same_receipt(world, monkeypatch):
    monkeypatch.setattr(run_now, "WAIT_SECONDS", 1.5)
    (world.home / "hold-script").touch()
    request_id = str(uuid4())
    async with _client(world.adapter) as cli:
        answers = await asyncio.gather(*(_post(cli, _body(request_id)) for _ in range(3)))
        results = [(answer.status, await answer.json()) for answer in answers]
        (world.home / "release-script").touch()
        await _until(lambda: world.adapter._pending_agent_requests == 0, "reservations released")
    ids = {body["id"] for status, body in results if status in (200, 202)}
    assert len(ids) == 1
    assert all(
        status in (200, 202) or body == {"detail": {"code": "not_eligible", "reason": "busy"}}
        for status, body in results
    )
    assert [row[0] for row in _manual_rows(world.home)] == list(ids)
    assert _effects(world.home) == ["started", "finished"]


@pytest.mark.asyncio
async def test_two_distinct_keys_get_one_live_execution(world, monkeypatch):
    monkeypatch.setattr(run_now, "WAIT_SECONDS", 1.5)
    (world.home / "hold-script").touch()
    async with _client(world.adapter) as cli:
        answers = await asyncio.gather(*(_post(cli, _body(str(uuid4()))) for _ in range(2)))
        results = sorted([(answer.status, await answer.json()) for answer in answers], key=lambda r: r[0])
        (world.home / "release-script").touch()
        await _until(lambda: world.adapter._pending_agent_requests == 0, "reservations released")
    assert [status for status, _ in results] == [202, 409]
    assert results[1][1] == {"detail": {"code": "not_eligible", "reason": "busy"}}
    assert len(_manual_rows(world.home)) == 1
    assert _effects(world.home) == ["started", "finished"]


@pytest.mark.asyncio
async def test_unproved_core_failure_without_a_receipt_is_outcome_unconfirmed(world, monkeypatch):
    real = owner_manual.owner_run_now

    def failing(grant, *, mode="start", **kwargs):
        if mode == "start":
            raise OwnerRunNowRefused("unavailable")
        return real(grant, mode=mode, **kwargs)

    monkeypatch.setattr(owner_manual, "owner_run_now", failing)
    request_id = str(uuid4())
    async with _client(world.adapter) as cli:
        response = await _post(cli, _body(request_id))
        assert response.status == 502
        assert await response.json() == {"detail": {"code": "outcome_unconfirmed"}}
        # The same key is the only way to learn more; a missing record proves nothing new.
        status = await _post(cli, _body(request_id, "status"))
        assert status.status == 404
    assert _effects(world.home) == []
    # No fence inode was bound and the worker's same-key read finds no receipt: nothing of it can run.
    await _until(lambda: world.adapter._pending_agent_requests == 0, "reservation released")


@pytest.mark.asyncio
async def test_core_failure_after_commit_is_202_with_the_durable_receipt(world, monkeypatch):
    monkeypatch.setattr(executions, "mark_execution_running", lambda _execution_id: None)
    request_id = str(uuid4())
    async with _client(world.adapter) as cli:
        response = await _post(cli, _body(request_id))
        assert response.status == 202
        receipt = await response.json()
        again = await _post(cli, _body(request_id))
        assert again.status == 200
        assert (await again.json())["id"] == receipt["id"]
    assert _effects(world.home) == []
    assert [row[0] for row in _manual_rows(world.home)] == [receipt["id"]]


def test_route_is_registered_once_with_an_empty_role_list(world):
    rows = [(method, path) for method, path, _ in world.adapter._http_route_table()]
    assert rows.count(("POST", "/api/cron/jobs/{job_id}/run-now")) == 1
    profiles = json.loads(
        (Path(api_server.__file__).parent / "api_server_route_profiles.json").read_text(encoding="utf-8")
    )
    assert profiles[RULE] == []
    assert api_server._normalize_api_route_rule(RULE) == RULE == run_now.RULE


@pytest.mark.parametrize(
    "value,expected",
    [
        ({"id": "a" * 32, "status": "completed", "claimed_at": "2035-01-03T10:00:00+00:00",
          "started_at": None, "finished_at": None}, True),
        ({"id": "a" * 32, "status": "completed", "claimed_at": "2035-01-03T10:00:00+00:00",
          "started_at": None, "finished_at": None, "owner_request_digest": "x"}, False),
        ({"id": "A" * 32, "status": "completed", "claimed_at": "2035-01-03T10:00:00+00:00",
          "started_at": None, "finished_at": None}, False),
        ({"id": "a" * 32, "status": "exploded", "claimed_at": "2035-01-03T10:00:00+00:00",
          "started_at": None, "finished_at": None}, False),
        ({"id": "a" * 32, "status": "failed", "claimed_at": "not a time",
          "started_at": None, "finished_at": None}, False),
        (None, False),
        ([], False),
    ],
)
def test_receipt_projection_carries_only_the_known_fields(value, expected):
    assert (run_now.receipt_projection(value) is not None) is expected


# Security review round 6: the listener's key only for its own profile, and fence teardown proof that
# survives a vanished or replaced fence path.

NAMED_PRIMARY = "primary_beta"
DEFAULT_SCOPED_KEY = "3f9a1c7e5b2d4a6c8e0f1b3d5a7c9e2f"
WORKER_SCOPED_KEY = "9b8a7c6d5e4f3a2b1c0d9e8f7a6b5c4d"


@pytest.fixture
def named_primary(world, monkeypatch):
    """The gateway launched for a named primary (HERMES_HOME), multiplexing on, serving it and default."""
    from hermes_cli import profiles

    named = world.home / "profiles" / NAMED_PRIMARY
    named.mkdir()
    (named / "config.yaml").write_text("model: test-model\n", encoding="utf-8")
    (world.home / ".env").write_text(f"API_SERVER_KEY={DEFAULT_SCOPED_KEY}\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(named))
    world.runner.config.multiplex_profiles = True
    monkeypatch.setattr(
        profiles, "profiles_to_serve", lambda **_kwargs: [(NAMED_PRIMARY, named), (PROFILE, world.home)]
    )
    return named


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "key",
    [
        pytest.param(KEY, id="named-listener-key"),
        pytest.param(DEFAULT_SCOPED_KEY[:15], id="short-prefix-of-the-scoped-key"),
        pytest.param("é" * 32, id="multibyte"),
    ],
)
async def test_named_primary_refuses_default_with_a_key_that_is_not_defaults_own(
    world, named_primary, monkeypatch, key
):
    from gateway.status import _get_process_hermes_home
    from hermes_cli.profiles import profile_name_for_home

    assert profile_name_for_home(_get_process_hermes_home()) == NAMED_PRIMARY
    calls = []
    monkeypatch.setattr(owner_manual, "owner_run_now", lambda *args, **kwargs: calls.append(kwargs))
    before = world.store.read_bytes()
    mirror = f"/p/{PROFILE}{PATH}"
    async with _client(world.adapter) as cli:
        for mode in ("start", "status"):
            response = await _post(cli, _body(str(uuid4()), mode), key=key, path=mirror)
            assert response.status == 401
            assert await response.json() == run_now.GATEWAY_REFUSALS[401]
    assert calls == []
    _nothing_started(world, before)


@pytest.mark.asyncio
async def test_named_primary_serves_default_with_defaults_own_scoped_key(world, named_primary):
    mirror = f"/p/{PROFILE}{PATH}"
    request_id = str(uuid4())
    async with _client(world.adapter) as cli:
        response = await _post(cli, _body(request_id, "status"), key=DEFAULT_SCOPED_KEY, path=mirror)
        assert response.status == 404
        assert await response.json() == {"detail": {"code": "no_run_recorded"}}
        response = await _post(cli, _body(request_id), key=DEFAULT_SCOPED_KEY, path=mirror)
        assert response.status == 202
        receipt = await response.json()
        await _until(lambda: world.adapter._pending_agent_requests == 0, "reservation released")
        replay = await _post(cli, _body(request_id, "status"), key=DEFAULT_SCOPED_KEY, path=mirror)
        assert (replay.status, (await replay.json())["id"]) == (200, receipt["id"])
    assert _effects(world.home) == ["started", "finished"]
    assert [row[0] for row in _manual_rows(world.home)] == [receipt["id"]]


@pytest.mark.asyncio
async def test_a_named_profiles_own_scoped_key_still_works_on_its_prefix(world, monkeypatch):
    """Default-launched and multiplexed: worker_alpha's prefix takes worker_alpha's own key, never the listener's."""
    from hermes_cli import profiles

    worker = world.home / "profiles" / "worker_alpha"
    (worker / "cron").mkdir(parents=True)
    (worker / "scripts").mkdir()
    (worker / "scripts" / "job.py").write_text(SCRIPT, encoding="utf-8")
    shutil.copy(world.store, worker / "cron" / "jobs.json")
    _write_config(worker, binding={**BINDING, "profile": "worker_alpha"})
    (worker / ".env").write_text(f"API_SERVER_KEY={WORKER_SCOPED_KEY}\n", encoding="utf-8")
    world.runner.config.multiplex_profiles = True
    monkeypatch.setattr(
        profiles, "profiles_to_serve", lambda **_kwargs: [(PROFILE, world.home), ("worker_alpha", worker)]
    )
    path = f"/p/worker_alpha{PATH}"
    query = [("profile", "worker_alpha")]
    request_id = str(uuid4())
    async with _client(world.adapter) as cli:
        refused = await _post(cli, _body(request_id), key=KEY, path=path, query=query)
        assert refused.status == 401
        assert await refused.json() == run_now.GATEWAY_REFUSALS[401]
        response = await _post(cli, _body(request_id), key=WORKER_SCOPED_KEY, path=path, query=query)
        assert response.status == 202
        receipt = await response.json()
        await _until(lambda: world.adapter._pending_agent_requests == 0, "reservation released")
    assert _effects(worker) == ["started", "finished"]
    assert [row[0] for row in _manual_rows(worker)] == [receipt["id"]]
    assert _effects(world.home) == [] and _manual_rows(world.home) == []


def _inode_free(fd):
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    fcntl.flock(fd, fcntl.LOCK_UN)
    return True


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["unlink-fence", "remove-owner-manual-directory", "replace-fence"])
async def test_a_vanished_or_replaced_fence_path_is_no_proof_of_teardown(world, change):
    (world.home / "survive").touch()
    fence = executions._owner_manual_lock_path(JOB_ID)
    async with _client(world.adapter) as cli:
        response = await _post(cli, _body(str(uuid4())))
        assert response.status == 202
        assert (await response.json())["status"] == "running"
        original = os.open(fence, os.O_RDONLY | os.O_NOFOLLOW)
        try:
            assert not _inode_free(original)  # the surviving child holds the inode admission locked
            if change == "remove-owner-manual-directory":
                shutil.rmtree(fence.parent)
            else:
                fence.unlink()
            if change == "replace-fence":
                fence.write_bytes(b"")  # a new, free inode at the same path
                assert os.stat(fence).st_ino != os.fstat(original).st_ino
            await asyncio.sleep(1.0)
            assert world.adapter._pending_agent_requests == 1
            assert not _inode_free(original)

            (world.home / "release-child").touch()
            await _until(lambda: _inode_free(original), "child exited")
            await _until(lambda: world.adapter._pending_agent_requests == 0, "reservation released")
        finally:
            os.close(original)


def _legacy_store(world):
    """Rewrite the store in its legacy bare-list form and return its bytes.

    ``jobs.load_jobs(repair=False)`` refuses that form, so the core's ``_eligible_job`` raises
    ``OwnerRunNowRefused("unavailable")`` before the core creates the fence, a ledger row or a launch.
    """
    stored = json.loads(world.store.read_text(encoding="utf-8"))["jobs"]
    world.store.write_text(json.dumps(stored, indent=4) + "\n", encoding="utf-8")
    return world.store.read_bytes()


def _run_now_workers():
    return {thread for thread in threading.enumerate() if thread.name == "cron-run-now"}


@pytest.mark.asyncio
async def test_a_first_start_refused_before_any_fence_exists_releases_its_reservation(world):
    """The real core refuses a store that needs repair before it creates the fence, so no fence inode is
    ever bound. The worker's same-key read then finds no receipt: no fence lock, row or launch of the start
    can exist, so each reservation is released and no worker stays behind."""
    before = _legacy_store(world)
    fence = executions._owner_manual_lock_path(JOB_ID)
    with pytest.raises(OwnerRunNowRefused, match="unavailable"):
        owner_manual._eligible_job(JOB_ID, 35)  # where the core refuses this store: before the fence
    assert not fence.exists()
    work = world.adapter.active_agent_work_count()
    workers = _run_now_workers()
    async with _client(world.adapter) as cli:
        for _ in range(3):
            response = await _post(cli, _body(str(uuid4())))
            assert response.status == 502
            assert await response.json() == {"detail": {"code": "outcome_unconfirmed"}}
        await _until(lambda: world.adapter._pending_agent_requests == 0, "reservations released")
    assert world.adapter.active_agent_work_count() == work
    await _until(lambda: not _run_now_workers() - workers, "workers ended")
    assert not fence.exists()
    _nothing_started(world, before)


@pytest.mark.asyncio
async def test_a_proven_refusal_releases_its_reservation_at_once(world, monkeypatch):
    monkeypatch.setattr(owner_manual, "owner_run_now", lambda grant, *, mode="start", **kwargs: (
        (_ for _ in ()).throw(OwnerRunNowRefused("busy")) if mode == "start" else None
    ))
    async with _client(world.adapter) as cli:
        response = await _post(cli, _body(str(uuid4())))
        assert response.status == 409
        await _until(lambda: world.adapter._pending_agent_requests == 0, "refusal released")


@pytest.mark.asyncio
async def test_a_receipt_without_a_bound_fence_inode_keeps_its_reservation_and_ends_its_worker(
    world, monkeypatch, caplog
):
    """Only this start's binder fails: the error is injected at the os level for the fence path and the
    binder's read-only flags, so the core's own read-write opens still work. A receipt whose fence this
    start never saw proves no teardown: the reservation stays, and no thread is left polling."""
    fence = os.fspath(executions._owner_manual_lock_path(JOB_ID))
    binder_flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC
    real_open, refused = os.open, []

    def injected(path, flags, *args, **kwargs):
        if isinstance(path, (str, os.PathLike)) and os.fspath(path) == fence and flags == binder_flags:
            refused.append(threading.current_thread().name)
            raise OSError(errno.EIO, "synthetic binder open error", fence)
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", injected)
    work = world.adapter.active_agent_work_count()
    workers = _run_now_workers()
    request_id = str(uuid4())
    async with _client(world.adapter) as cli:
        response = await _post(cli, _body(request_id))
        assert response.status == 202
        receipt = await response.json()
    await _until(lambda: _effects(world.home) == ["started", "finished"], "script finished")
    fd = real_open(fence, os.O_RDWR | os.O_NOFOLLOW)
    try:
        assert _inode_free(fd)  # the script is gone and nothing holds the fence inode
    finally:
        os.close(fd)
    await asyncio.sleep(1.0)
    await _until(lambda: not _run_now_workers() - workers, "worker ended")
    assert "cron-run-now" in refused  # the binder tried before and after the call
    assert world.adapter._pending_agent_requests == 1
    assert world.adapter.active_agent_work_count() == work + 1
    assert _manual_rows(world.home) == [(receipt["id"], "completed")]
    warnings = [record for record in caplog.records if record.name == run_now.__name__]
    assert len(warnings) == 1 and warnings[0].levelname == "WARNING"
    text = warnings[0].getMessage()
    assert not any(value in text for value in (KEY, OWNER, request_id, receipt["id"]))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        pytest.param(lambda: OSError(errno.EIO, "synthetic status read error"), id="os-error"),
        pytest.param(lambda: sqlite3.OperationalError("synthetic status read error"), id="sqlite-operational-error"),
        pytest.param(lambda: OwnerRunNowRefused("unavailable"), id="refused-unavailable"),
    ],
)
async def test_a_status_read_that_raises_keeps_the_reservation_until_a_read_finds_no_receipt(
    world, monkeypatch, error
):
    """A first-ever start fails unproved before the fence. While the flag is on, each same-key read raises,
    which proves nothing; the flag goes on only after the handler's first same-key read. The first read
    that succeeds and finds no receipt releases the reservation."""
    before = _legacy_store(world)
    real = owner_manual.owner_run_now
    reads = {"count": 0, "failing": False, "worker_raised": 0}

    def status_reads(grant, *, mode="start", **kwargs):
        if mode != "status":
            return real(grant, mode=mode, **kwargs)
        reads["count"] += 1
        if reads["failing"]:
            reads["worker_raised"] += threading.current_thread().name == "cron-run-now"
            raise error()
        result = real(grant, mode=mode, **kwargs)
        if reads["count"] == 1:
            reads["failing"] = True  # after the handler's first same-key read
        return result

    monkeypatch.setattr(owner_manual, "owner_run_now", status_reads)
    workers = _run_now_workers()
    async with _client(world.adapter) as cli:
        response = await _post(cli, _body(str(uuid4())))
        assert response.status == 502
        assert await response.json() == {"detail": {"code": "outcome_unconfirmed"}}
        await asyncio.sleep(1.0)
        assert world.adapter._pending_agent_requests == 1
        raised = reads["worker_raised"]
        reads["failing"] = False
        await _until(lambda: world.adapter._pending_agent_requests == 0, "reservation released")
    assert raised >= 2  # the worker read again after each error
    await _until(lambda: not _run_now_workers() - workers, "worker ended")
    assert not executions._owner_manual_lock_path(JOB_ID).exists()
    _nothing_started(world, before)


@pytest.mark.asyncio
@pytest.mark.parametrize("scoped", ["missing", "short", "raises"])
async def test_named_primary_without_a_usable_default_key_refuses_every_key(world, named_primary, monkeypatch, scoped):
    """Default's own key missing, too short, or a key read that raises: no key reaches default, and the
    listener's key never stands in for it."""
    env = world.home / ".env"
    if scoped == "missing":
        env.unlink()
    elif scoped == "short":
        env.write_text("API_SERVER_KEY=short-key\n", encoding="utf-8")
    else:
        def raises():
            raise OSError(errno.EIO, "synthetic key read error")

        monkeypatch.setattr(run_now, "_other_profile_key", raises)
    calls = []
    monkeypatch.setattr(owner_manual, "owner_run_now", lambda *args, **kwargs: calls.append(kwargs))
    before = world.store.read_bytes()
    async with _client(world.adapter) as cli:
        for key in (KEY, "short-key", DEFAULT_SCOPED_KEY, ""):
            response = await _post(cli, _body(str(uuid4()), "status"), key=key, path=f"/p/{PROFILE}{PATH}")
            assert response.status == 401
            assert await response.json() == run_now.GATEWAY_REFUSALS[401]
    assert calls == []
    _nothing_started(world, before)


@pytest.mark.asyncio
async def test_a_fence_path_replaced_by_a_symlink_never_proves_teardown(world, tmp_path):
    (world.home / "survive").touch()
    fence = executions._owner_manual_lock_path(JOB_ID)
    async with _client(world.adapter) as cli:
        response = await _post(cli, _body(str(uuid4())))
        assert response.status == 202
        original = os.open(fence, os.O_RDONLY | os.O_NOFOLLOW)
        try:
            fence.unlink()
            target = tmp_path / "elsewhere.lock"
            target.write_bytes(b"")
            fence.symlink_to(target)
            (world.home / "release-child").touch()
            await _until(lambda: _inode_free(original), "child exited")
            await asyncio.sleep(0.5)
            # The original inode is free, but a symlink at the path proves nothing about the path.
            assert world.adapter._pending_agent_requests == 1
            fence.unlink()
            await _until(lambda: world.adapter._pending_agent_requests == 0, "reservation released")
        finally:
            os.close(original)


# --- the result leaves once, through the live connections of the gateway ---

CHAT = "-1009876543210"


class _LiveTelegram:
    """A connected Telegram adapter without the wire behind ``send``."""

    platform = Platform.TELEGRAM
    MAX_MESSAGE_LENGTH = 4096

    def __init__(self, adapter):
        self._adapter, self.sent = adapter, []

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        self.sent.append((chat_id, content, asyncio.get_running_loop(), self._adapter._pending_agent_requests))
        return SendResult(success=True, message_id="101", raw_response={"message_ids": ["101"]})


@pytest.fixture
def standalone(world, monkeypatch):
    """The job with a Telegram receiver; yields what the real delivery sends without a live connection."""
    snapshot = json.loads(world.store.read_text(encoding="utf-8"))
    snapshot["jobs"][0]["deliver"] = f"telegram:{CHAT}"
    world.store.write_text(json.dumps(snapshot, indent=4) + "\n", encoding="utf-8")
    config = GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="synthetic")})
    monkeypatch.setattr("gateway.config.load_gateway_config", lambda *a, **k: config)
    sent = []

    async def send(_platform, _config, chat_id, message, **_kwargs):
        sent.append((chat_id, message))
        return {"success": True}

    monkeypatch.setattr("tools.send_message_tool._send_to_platform", send)
    return sent


@pytest.mark.asyncio
async def test_the_result_goes_once_through_the_gateways_live_connections(world, standalone):
    before = world.store.read_bytes()
    live = _LiveTelegram(world.adapter)
    world.runner.adapters = {Platform.TELEGRAM: live}
    request_id = str(uuid4())
    async with _client(world.adapter) as cli:
        first = await _post(cli, _body(request_id))
        receipt = await first.json()
        again = await _post(cli, _body(request_id))
        assert (first.status, set(receipt), receipt["status"]) == (202, RECEIPT_FIELDS, "completed")
        assert (again.status, await again.json()) == (200, receipt)
        await _until(lambda: world.adapter._pending_agent_requests == 0, "reservation released")
    [(chat_id, text, loop, pending)] = live.sent
    assert chat_id == CHAT and "synthetic job output" in text and loop is asyncio.get_running_loop()
    assert pending == 1  # a shutdown waits for this run while its message is on the way
    assert standalone == [] and world.store.read_bytes() == before


@pytest.mark.asyncio
@pytest.mark.parametrize("why", ["read-raises", "missing", "empty"])
async def test_unreadable_live_connections_do_not_stop_the_run(world, standalone, monkeypatch, caplog, why):
    def unreadable(_runner):
        raise OSError("synthetic connection detail")

    if why == "read-raises":
        monkeypatch.setattr("cron.scheduler_preflight.served_profile_adapters", unreadable)
    elif why == "missing":
        del world.runner.adapters
    async with _client(world.adapter) as cli:
        response = await _post(cli, _body(str(uuid4())))
        assert (response.status, (await response.json())["status"]) == (202, "completed")
    [(chat_id, text)] = standalone
    assert chat_id == CHAT and "synthetic job output" in text
    assert ("OSError" in caplog.text) is (why == "read-raises")
    assert "synthetic connection detail" not in caplog.text


@pytest.fixture
def run_served(world, standalone, monkeypatch):
    """A second profile this gateway serves, with the same job and its own key; yields one run of it."""
    from hermes_cli import profiles

    worker = world.home / "profiles" / "worker_alpha"
    (worker / "cron").mkdir(parents=True)
    (worker / "scripts").mkdir()
    (worker / "scripts" / "job.py").write_text(SCRIPT, encoding="utf-8")
    shutil.copy(world.store, worker / "cron" / "jobs.json")
    _write_config(worker, binding={**BINDING, "profile": "worker_alpha"})
    (worker / ".env").write_text(f"API_SERVER_KEY={WORKER_SCOPED_KEY}\n", encoding="utf-8")
    monkeypatch.setattr("agent.secret_scope._MULTIPLEX_ACTIVE", True)
    world.runner.config.multiplex_profiles = True
    monkeypatch.setattr(
        profiles, "profiles_to_serve", lambda **_kwargs: [(PROFILE, world.home), ("worker_alpha", worker)]
    )

    async def run():
        async with _client(world.adapter) as cli:
            response = await _post(
                cli, _body(str(uuid4())), key=WORKER_SCOPED_KEY, path=f"/p/worker_alpha{PATH}",
                query=[("profile", "worker_alpha")],
            )
            assert (response.status, (await response.json())["status"]) == (202, "completed")
            await _until(lambda: world.adapter._pending_agent_requests == 0, "reservation released")

    return run


@pytest.mark.asyncio
async def test_a_served_profiles_result_never_leaves_through_another_profiles_connection(
    world, standalone, run_served,
):
    launch, own = _LiveTelegram(world.adapter), _LiveTelegram(world.adapter)
    world.runner.adapters = {Platform.TELEGRAM: launch}
    world.runner._profile_adapters = {"worker_alpha": {Platform.TELEGRAM: own}}
    await run_served()
    assert [chat_id for chat_id, *_ in own.sent] == [CHAT]
    world.runner._profile_adapters = {}
    await run_served()
    assert len(own.sent) == 1 and launch.sent == [] and standalone == []


@pytest.mark.asyncio
async def test_a_served_profile_without_a_bot_sends_where_its_route_points(world, standalone, run_served):
    path = world.home / "config.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    config["profile_routes"] = [
        {"name": "reports", "platform": "telegram", "chat_id": CHAT, "profile": "worker_alpha"}
    ]
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    launch = _LiveTelegram(world.adapter)
    world.runner.adapters = {Platform.TELEGRAM: launch}
    await run_served()
    assert [chat_id for chat_id, *_ in launch.sent] == [CHAT] and standalone == []
    # With the launch bot gone too, the ticker hands over no connection at all, not an empty shared one.
    world.runner.adapters = {}
    await run_served()
    assert len(launch.sent) == 1 and [chat_id for chat_id, _ in standalone] == [CHAT]
