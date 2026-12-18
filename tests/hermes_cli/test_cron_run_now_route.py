"""Dashboard Run now: POST /api/cron/jobs/{job_id}/run-now on the dashboard.

Only the strict Automations machine credential reaches the route. The dashboard checks the
explicit canonical profile, the strict input and the configured owner binding, writes the strict
admission audit and only then forwards over loopback to the gateway listener serving that profile.
It answers with a fixed projection of the gateway's reply, never the raw reply. Gateways here are
local stubs, except the end-to-end test, which serves the real gateway routes against the native
store of a disposable home. Every key, owner and job ID is synthetic.
"""

import asyncio
import errno
import json
import os
import socket
import sqlite3
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from uuid import uuid4

import pytest
import yaml

DEFAULT_KEY = "placeholder-key-default-0123456789abcdef"
OWNER = "synthetic-owner-key"
JOB_ID = "c1329dce3901"
OTHER_JOB_ID = "0a1b2c3d4e5f"
RULE = "POST /api/cron/jobs/{job_id}/run-now"
ROUTE_TEMPLATE = "/api/cron/jobs/{job_id}/run-now"
PATH = f"/api/cron/jobs/{JOB_ID}/run-now"
BINDING = {"enabled": True, "owner_key": OWNER, "profile": "default", "job_id": JOB_ID}
BEFORE = datetime(2035, 1, 3, 10, tzinfo=timezone.utc)
SLOT = BEFORE + timedelta(hours=4)
RECEIPT = {
    "id": "0123456789abcdef0123456789abcdef",
    "status": "running",
    "claimed_at": "2035-01-03T10:00:00+00:00",
    "started_at": "2035-01-03T10:00:01+00:00",
    "finished_at": None,
}
GATEWAY_UNAVAILABLE = {"detail": {"code": "gateway_unavailable"}}
OUTCOME_UNCONFIRMED = {"detail": {"code": "outcome_unconfirmed"}}
NOT_FOUND = {"detail": {"code": "not_found"}}
INVALID = {"detail": {"code": "invalid_request"}}
ABSENT = object()
# The gateway's own refusals as it emits them: its key gate (401) and its route gate (403).
KEY_REFUSAL = {
    "error": {"message": "Invalid gateway API key (API_SERVER_KEY)", "type": "gateway_auth_error",
              "code": "gateway_auth_failed"}
}
ROUTE_REFUSAL = {
    "error": {"message": "Route not permitted for this profile", "type": "invalid_request_error", "param": None,
              "code": "route_not_allowed"}
}
JSON_UTF8 = "application/json; charset=utf-8"

SCRIPT = (
    "from pathlib import Path\n"
    "home = Path(__file__).parent.parent\n"
    "with (home / 'effects').open('a') as f:\n"
    "    f.write('started\\n')\n"
    "with (home / 'effects').open('a') as f:\n"
    "    f.write('finished\\n')\n"
    "print('synthetic job output')\n"
)


class StubGateway:
    """A loopback HTTP server standing in for the default profile's gateway."""

    def __init__(self, status=202, payload=RECEIPT, *, body=None, content_type="application/json", drop=False):
        self.requests = []
        self.answer(status, payload, body=body, content_type=content_type, drop=drop)
        stub = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                stub.requests.append(
                    {
                        "target": self.path,
                        "headers": {k.lower(): v for k, v in self.headers.items()},
                        "body": self.rfile.read(length) if length else b"",
                        "client": self.client_address[0],
                    }
                )
                if stub.drop:
                    self.close_connection = True
                    try:
                        self.connection.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                    return
                self.send_response(stub.status)
                if stub.content_type:
                    self.send_header("Content-Type", stub.content_type)
                if stub.status in (301, 302, 307, 308):
                    self.send_header("Location", "http://127.0.0.1:9/elsewhere")
                self.send_header("X-Gateway-Stub", "placeholder-header")
                self.send_header("Content-Length", str(len(stub.body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(stub.body)
                self.close_connection = True

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def answer(self, status, payload=None, *, body=None, content_type="application/json", drop=False):
        self.status = status
        self.body = body if body is not None else json.dumps(payload).encode("utf-8")
        self.content_type = content_type
        self.drop = drop

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class LiveGateway:
    """The real gateway routes and middlewares, served on loopback from a thread."""

    def __init__(self, adapter):
        from aiohttp import web

        self.loop = asyncio.new_event_loop()
        ready = threading.Event()

        def serve():
            asyncio.set_event_loop(self.loop)
            app = web.Application(
                middlewares=[
                    adapter._make_profile_prefix_middleware(),
                    adapter._make_route_allowlist_middleware(),
                ]
            )
            for method, path, handler in adapter._http_route_table():
                app.router.add_route(method, path, handler)
                app.router.add_route(method, f"/p/{{profile}}{path}", handler)
            self.runner = web.AppRunner(app)
            self.loop.run_until_complete(self.runner.setup())
            site = web.TCPSite(self.runner, "127.0.0.1", 0)
            self.loop.run_until_complete(site.start())
            self.port = site._server.sockets[0].getsockname()[1]
            ready.set()
            self.loop.run_forever()

        self.thread = threading.Thread(target=serve, daemon=True)
        self.thread.start()
        assert ready.wait(10)

    def close(self):
        asyncio.run_coroutine_threadsafe(self.runner.cleanup(), self.loop).result(10)
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(10)


def _free_port():
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


@pytest.fixture()
def homes(tmp_path, monkeypatch):
    """A default home with one synthetic job, plus a worker_alpha profile."""
    from hermes_cli import profiles

    default_home = tmp_path / ".hermes"
    profiles_root = default_home / "profiles"
    worker = profiles_root / "worker_alpha"
    for home in (default_home, worker):
        (home / "cron").mkdir(parents=True, exist_ok=True)
        (home / "config.yaml").write_text("model: test-model\n", encoding="utf-8")
    monkeypatch.setattr(profiles, "_get_default_hermes_home", lambda: default_home)
    monkeypatch.setattr(profiles, "_get_profiles_root", lambda: profiles_root)
    monkeypatch.setattr("hermes_constants.get_default_hermes_root", lambda: default_home)
    monkeypatch.setenv("HERMES_HOME", str(default_home))
    for name in ("API_SERVER_PORT", "API_SERVER_KEY", "GATEWAY_MULTIPLEX_PROFILES"):
        monkeypatch.delenv(name, raising=False)
    (default_home / "scripts").mkdir()
    (default_home / "scripts" / "job.py").write_text(SCRIPT, encoding="utf-8")
    job = {
        "id": JOB_ID, "name": "Synthetic pilot", "enabled": True, "state": "scheduled",
        "schedule": {"kind": "interval", "minutes": 240}, "next_run_at": SLOT.isoformat(),
        "repeat": {"times": None, "completed": 7}, "no_agent": True,
        "script": "job.py", "deliver": "local",
    }
    (default_home / "cron" / "jobs.json").write_text(json.dumps({"jobs": [job]}, indent=4) + "\n", encoding="utf-8")
    return SimpleNamespace(default=default_home, worker=worker)


def _configure(homes, monkeypatch, port, *, binding=BINDING):
    cron = {"script_timeout_seconds": 35}
    if binding is not ABSENT:
        cron["owner_run_now"] = binding
    config = {
        "model": "test-model",
        "platforms": {"api_server": {"extra": {"port": port}}},
        "cron": cron,
        "gateway": {"api_server": {"allowed_routes": [RULE]}},
    }
    (homes.default / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    monkeypatch.setenv("API_SERVER_KEY", DEFAULT_KEY)


@pytest.fixture()
def gateway_run_imported(homes):
    before = dict(os.environ)
    import gateway.run  # noqa: F401

    for name in set(os.environ) - set(before):
        del os.environ[name]
    os.environ.update(before)


@pytest.fixture()
def listener_proof_stub(request, monkeypatch):
    """Stub gateways are not the live gateway process, so the Run now listener proof passes for them here,
    patched at the name production reads; tests that take ``real_listener_proof`` keep the real proof."""
    if "real_listener_proof" in request.fixturenames:
        return
    from hermes_cli import web_server

    monkeypatch.setattr(web_server, "_run_now_listener_verified", lambda _profile, _port: True, raising=False)


@pytest.fixture()
def dashboard(homes, tmp_path, gateway_run_imported, listener_proof_stub):
    """The real dashboard app with an owner session and an automations machine token."""
    from fastapi.testclient import TestClient

    from hermes_cli import web_server
    from hermes_cli.dashboard_auth import register_provider
    from hermes_cli.dashboard_auth.registry import restore_registration, snapshot_registration
    from hermes_cli.web_routers import cron as cron_routes
    from plugins.dashboard_auth.raphael_workspace import AutomationsManageTokenProvider, token_store

    assert web_server._cron_default_profile() == "default"
    cron_routes._register_automations_machine_routes()
    token_dir = tmp_path / "machine-tokens"
    token_dir.mkdir(mode=0o700)
    token_path = token_dir / "automations.token"
    token_store.issue(out_path=token_path, surface=token_store.AUTOMATIONS_SURFACE)
    automations = "Bearer " + token_path.read_text(encoding="utf-8").strip()
    provider = AutomationsManageTokenProvider()
    previous = snapshot_registration(provider.name)
    if previous is None:
        register_provider(provider)
    prev_auth = getattr(web_server.app.state, "auth_required", None)
    prev_host = getattr(web_server.app.state, "bound_host", None)
    web_server.app.state.auth_required = False
    web_server.app.state.bound_host = None
    client = TestClient(web_server.app)
    headers = {
        "owner": {web_server._SESSION_HEADER_NAME: web_server._SESSION_TOKEN},
        "automations": {"Authorization": automations},
        "none": {},
        "wrong_session": {web_server._SESSION_HEADER_NAME: "placeholder-wrong-session-token"},
    }
    try:
        yield SimpleNamespace(client=client, headers=headers, homes=homes, token_dir=token_dir, web_server=web_server)
    finally:
        client.close()
        for attr, prev in (("auth_required", prev_auth), ("bound_host", prev_host)):
            if prev is None:
                if hasattr(web_server.app.state, attr):
                    delattr(web_server.app.state, attr)
            else:
                setattr(web_server.app.state, attr, prev)
        if previous is None:
            restore_registration(provider.name, provider, None)


@pytest.fixture()
def stubs():
    made = []

    def make(*args, **kwargs):
        stub = StubGateway(*args, **kwargs)
        made.append(stub)
        return stub

    yield make
    for stub in made:
        stub.close()


def _body(request_id=None, mode="start", owner=OWNER):
    return {"request_id": request_id or str(uuid4()), "mode": mode, "owner_key": owner}


def _post(dashboard, who="automations", body=None, *, query=None, path=PATH, raw=None, content_type=None):
    headers = dict(dashboard.headers[who])
    headers["Content-Type"] = content_type or "application/json"
    if raw is None:
        raw = json.dumps(_body() if body is None else body).encode("utf-8")
    params = [("profile", "default")] if query is None else query
    return dashboard.client.post(path, params=params, content=raw, headers=headers)


def _audit(**match):
    from hermes_cli.dashboard_auth import audit as audit_mod

    path = audit_mod._resolve_log_path()
    if not path.exists():
        return []
    entries = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        try:
            entry = json.loads(raw)
        except ValueError:
            continue
        if all(entry.get(k) == v for k, v in match.items()):
            entries.append(entry)
    return entries


def _run_now_audits():
    return _audit(action="run_now_start") + _audit(action="run_now_status")


def test_route_is_one_exact_strict_machine_route_outside_the_public_list(dashboard):
    from hermes_cli.dashboard_auth.public_paths import PUBLIC_API_PATHS

    routes = [
        route for route in dashboard.web_server.app.routes
        if getattr(route, "path", None) == ROUTE_TEMPLATE
    ]
    assert len(routes) == 1 and routes[0].methods == {"POST"}
    assert not any("run-now" in path for path in PUBLIC_API_PATHS)


@pytest.mark.parametrize("who", ["owner", "none", "wrong_session"])
def test_interactive_session_alone_cannot_use_the_route(dashboard, stubs, monkeypatch, who):
    stub = stubs()
    _configure(dashboard.homes, monkeypatch, stub.port)
    response = _post(dashboard, who)
    assert response.status_code == 401
    assert stub.requests == []
    assert _run_now_audits() == []


def test_machine_token_without_automations_scope_is_refused(dashboard, stubs, monkeypatch):
    from hermes_cli.dashboard_auth import register_provider
    from hermes_cli.dashboard_auth.registry import restore_registration, snapshot_registration
    from plugins.dashboard_auth.raphael_workspace import ModelsManageTokenProvider, token_store
    from plugins.dashboard_auth.raphael_workspace.model_policy import register_models_machine_routes

    stub = stubs()
    _configure(dashboard.homes, monkeypatch, stub.port)
    register_models_machine_routes()
    token_path = dashboard.token_dir / "models.token"
    token_store.issue(out_path=token_path, surface=token_store.MODELS_SURFACE)
    provider = ModelsManageTokenProvider()
    previous = snapshot_registration(provider.name)
    if previous is None:
        register_provider(provider)
    try:
        dashboard.headers["models"] = {"Authorization": "Bearer " + token_path.read_text(encoding="utf-8").strip()}
        response = _post(dashboard, "models")
        assert response.status_code == 403
        assert stub.requests == []
        assert _run_now_audits() == []
    finally:
        if previous is None:
            restore_registration(provider.name, provider, None)


@pytest.mark.parametrize("mode,action", [("start", "run_now_start"), ("status", "run_now_status")])
def test_admission_is_audited_before_forwarding_without_raw_values(dashboard, stubs, monkeypatch, mode, action):
    stub = stubs(200, RECEIPT)
    _configure(dashboard.homes, monkeypatch, stub.port)
    request_id = str(uuid4())
    response = _post(dashboard, body=_body(request_id, mode))
    assert response.status_code == 200
    lines = _audit(action=action)
    assert len(lines) == 1
    line = lines[0]
    assert line["event"] == "token_auth_success"
    assert line["decision"] == "allow"
    from plugins.dashboard_auth.raphael_workspace import AUTOMATIONS_SCOPE

    assert line["scope"] == AUTOMATIONS_SCOPE
    assert line["route_template"] == ROUTE_TEMPLATE
    assert (line["profile"], line["job_id"]) == ("default", JOB_ID)
    assert len(line["correlation"]) == 16 and int(line["correlation"], 16) >= 0
    text = json.dumps(line)
    for secret in (OWNER, request_id, DEFAULT_KEY, "synthetic job output", RECEIPT["id"]):
        assert secret not in text
    assert len(stub.requests) == 1


def test_audit_failure_starts_nothing(dashboard, stubs, tmp_path, monkeypatch):
    from hermes_cli.dashboard_auth import audit as audit_mod

    stub = stubs()
    _configure(dashboard.homes, monkeypatch, stub.port)
    blocked = tmp_path / "audit-parent-is-a-file"
    blocked.write_text("not a directory", encoding="utf-8")
    monkeypatch.setattr(audit_mod, "_resolve_log_path", lambda: blocked / "dashboard-auth.log")
    response = _post(dashboard)
    assert response.status_code == 503
    assert stub.requests == []


def test_audit_write_that_fails_after_a_successful_open_starts_nothing(dashboard, stubs, monkeypatch):
    from hermes_cli.dashboard_auth import audit as audit_mod

    stub = stubs()
    _configure(dashboard.homes, monkeypatch, stub.port)
    opened, attempted = [], []

    class WriteFailsAfterOpen:
        """The audit module's ``os``: each open succeeds, then each write fails."""

        def __getattr__(self, name):
            return getattr(os, name)

        def open(self, *args, **kwargs):
            fd = os.open(*args, **kwargs)
            opened.append(fd)
            return fd

        def write(self, fd, data):
            attempted.append(bytes(data))
            raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(audit_mod, "os", WriteFailsAfterOpen())
    response = _post(dashboard)
    assert (response.status_code, response.json()) == (503, {"error": "unavailable", "detail": "Service Unavailable"})
    assert stub.requests == []
    # Both writes failed on descriptors that opened: first the admission record, then the
    # middleware's retained strict denial record, whose failure gives the fixed reply above.
    assert len(opened) == len(attempted) == 2
    admission, denial = (json.loads(line) for line in attempted)
    assert (admission["event"], admission["action"]) == ("token_auth_success", "run_now_start")
    assert (denial["event"], denial["reason"], denial["status"]) == ("token_auth_failure", "downstream_rejected", 503)
    assert _run_now_audits() == []


GOOD = "5f0c8d2e-3b7a-4c19-8e6d-2a4b6c8d0e1f"


def _raw(**changes):
    body = _body(GOOD)
    body.update(changes)
    return json.dumps(body).encode("utf-8")


MALFORMED = [
    pytest.param({"path": "/api/cron/jobs/C1329DCE3901/run-now"}, id="uppercase-job-id"),
    pytest.param({"path": "/api/cron/jobs/c1329dce39/run-now"}, id="short-job-id"),
    pytest.param({"query": []}, id="missing-profile"),
    pytest.param({"query": [("profile", "")]}, id="empty-profile"),
    pytest.param({"query": [("profile", "Default")]}, id="alias-profile"),
    pytest.param({"query": [("profile", "all")]}, id="all-profiles"),
    pytest.param({"query": [("profile", "default"), ("profile", "default")]}, id="duplicate-profile"),
    pytest.param({"query": [("profile", "default"), ("schedule", "x")]}, id="extra-query"),
    pytest.param({"raw": b""}, id="empty-body"),
    pytest.param({"raw": b"0"}, id="zero-body"),
    pytest.param({"raw": b"{}"}, id="empty-object"),
    pytest.param({"raw": _raw() + b"\n{}"}, id="trailing-content"),
    pytest.param(
        {"raw": ('{"request_id":"%s","mode":"start","mode":"status","owner_key":"%s"}' % (GOOD, OWNER)).encode()},
        id="duplicate-field",
    ),
    pytest.param({"raw": json.dumps({"request_id": GOOD, "mode": "start"}).encode()}, id="missing-owner"),
    pytest.param({"raw": _raw(script="job.py")}, id="extra-script"),
    pytest.param({"raw": _raw(deliver="local")}, id="extra-delivery"),
    pytest.param({"raw": _raw(next_run_at=SLOT.isoformat())}, id="extra-schedule"),
    pytest.param({"raw": _raw(request_id=GOOD.upper())}, id="uppercase-request-key"),
    pytest.param({"raw": _raw(request_id="")}, id="empty-request-key"),
    pytest.param({"raw": _raw(request_id=0)}, id="zero-request-key"),
    pytest.param({"raw": _raw(mode="")}, id="empty-mode"),
    pytest.param({"raw": _raw(owner_key="synthetic\x00owner")}, id="nul-owner"),
    pytest.param({"raw": _raw(owner_key="synthétic-owner")}, id="multibyte-owner"),
    pytest.param({"raw": b'{"request_id":"\xff"}'}, id="invalid-utf8"),
    pytest.param({"raw": _raw()[:-1] + b',"pad":"' + b"x" * 2000 + b'"}'}, id="oversized"),
    pytest.param({"content_type": "application/x-www-form-urlencoded"}, id="form-media-type"),
    pytest.param({"content_type": "application/json; charset=utf-16"}, id="utf16-charset"),
]


@pytest.mark.parametrize("change", MALFORMED)
def test_malformed_input_is_400_with_the_strict_denial_audit_and_nothing_forwarded(
    dashboard, stubs, monkeypatch, change
):
    stub = stubs()
    _configure(dashboard.homes, monkeypatch, stub.port)
    response = _post(dashboard, body=_body(GOOD), **change)
    assert response.status_code == 400
    assert response.json() == INVALID
    assert stub.requests == []
    assert _run_now_audits() == []
    assert _audit(event="token_auth_failure", reason="downstream_rejected")


@pytest.mark.parametrize(
    "binding,body,path",
    [
        pytest.param(ABSENT, None, PATH, id="default-off"),
        pytest.param(None, None, PATH, id="null-binding"),
        pytest.param({**BINDING, "extra": True}, None, PATH, id="malformed-binding"),
        pytest.param({**BINDING, "enabled": "true"}, None, PATH, id="enabled-not-boolean"),
        pytest.param(BINDING, _body(owner="another-owner-key"), PATH, id="wrong-owner"),
        pytest.param(BINDING, None, f"/api/cron/jobs/{OTHER_JOB_ID}/run-now", id="wrong-job"),
        pytest.param({**BINDING, "profile": "worker_alpha"}, None, PATH, id="binding-for-another-profile"),
    ],
)
def test_missing_or_mismatched_binding_is_a_generic_404_before_audit_or_forward(
    dashboard, stubs, monkeypatch, binding, body, path
):
    stub = stubs()
    _configure(dashboard.homes, monkeypatch, stub.port, binding=binding)
    response = _post(dashboard, body=body, path=path)
    assert response.status_code == 404
    assert response.json() == NOT_FOUND
    assert stub.requests == []
    assert _run_now_audits() == []


def test_unreadable_binding_grants_nothing(dashboard, stubs, monkeypatch):
    stub = stubs()
    _configure(dashboard.homes, monkeypatch, stub.port)

    def broken(_home):
        raise OSError("unreadable")

    monkeypatch.setattr(dashboard.web_server, "_read_cron_run_now_binding", broken)
    response = _post(dashboard)
    assert response.status_code == 404
    assert stub.requests == []


BINDING_LINES = ("enabled: true", f"owner_key: {OWNER}", "profile: default", f"job_id: '{JOB_ID}'")


def _binding_yaml(*lines):
    return "  owner_run_now:\n" + "".join(f"    {line}\n" for line in lines)


# Each one is the valid binding to the general YAML loader, which keeps the last of two equal keys.
AMBIGUOUS_CRON = [
    pytest.param("cron:\n" + _binding_yaml("enabled: false", *BINDING_LINES), id="conflicting-enabled"),
    pytest.param("cron:\n" + _binding_yaml(f"job_id: '{OTHER_JOB_ID}'", *BINDING_LINES), id="conflicting-job-id"),
    pytest.param("cron:\n" + _binding_yaml(*BINDING_LINES, "profile: default"), id="repeated-equal-field"),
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


@pytest.mark.parametrize("cron_yaml", AMBIGUOUS_CRON)
def test_an_ambiguous_binding_on_disk_forwards_nothing(dashboard, stubs, monkeypatch, cron_yaml):
    from gateway.platforms.api_server_cron_run_now import binding_from_config

    stub = stubs()
    _configure(dashboard.homes, monkeypatch, stub.port)
    text = (
        f"platforms:\n  api_server:\n    extra:\n      port: {stub.port}\n"
        + cron_yaml
        + f"gateway:\n  api_server:\n    allowed_routes:\n    - '{RULE}'\n"
    )
    assert binding_from_config(yaml.safe_load(text)) == BINDING
    (dashboard.homes.default / "config.yaml").write_text(text, encoding="utf-8")
    for mode in ("start", "status"):
        response = _post(dashboard, body=_body(mode=mode))
        assert response.status_code == 404
        assert response.json() == NOT_FOUND
    assert stub.requests == []
    assert _run_now_audits() == []


def test_unknown_profile_is_404_before_anything_is_audited_or_sent(dashboard, stubs, monkeypatch):
    stub = stubs()
    _configure(dashboard.homes, monkeypatch, stub.port)
    response = _post(dashboard, query=[("profile", "worker_gamma")])
    assert response.status_code == 404
    assert stub.requests == []
    assert _run_now_audits() == []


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
def test_unknown_routes_and_the_legacy_trigger_get_nothing_from_the_run_now_policy(
    dashboard, stubs, monkeypatch, method, path
):
    """The machine credential has no policy on these routes, so the token middleware refuses it."""
    stub = stubs()
    _configure(dashboard.homes, monkeypatch, stub.port)
    store = dashboard.homes.default / "cron" / "jobs.json"
    before = store.read_bytes()
    headers = dict(dashboard.headers["automations"], **{"Content-Type": "application/json"})
    response = dashboard.client.request(
        method, path, params=[("profile", "default")], content=json.dumps(_body()).encode("utf-8"), headers=headers
    )
    assert response.status_code == 403
    assert stub.requests == []
    assert _run_now_audits() == []
    assert store.read_bytes() == before


def test_forward_carries_only_the_three_fields_to_the_serving_listener_with_its_key(dashboard, stubs, monkeypatch):
    stub = stubs()
    _configure(dashboard.homes, monkeypatch, stub.port)
    body = _body(GOOD)
    response = _post(dashboard, body=body)
    assert response.status_code == 202
    assert response.json() == RECEIPT
    assert "x-gateway-stub" not in response.headers
    [sent] = stub.requests
    assert sent["target"] == f"{PATH}?profile=default"
    assert sent["client"] == "127.0.0.1"
    assert sent["headers"]["authorization"] == f"Bearer {DEFAULT_KEY}"
    assert json.loads(sent["body"]) == body


def test_proxy_settings_are_ignored_and_the_forward_reaches_only_the_loopback_listener(
    dashboard, stubs, monkeypatch
):
    gateway, proxy = stubs(), stubs()
    _configure(dashboard.homes, monkeypatch, gateway.port)
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        for variant in (name, name.lower()):
            monkeypatch.setenv(variant, f"http://127.0.0.1:{proxy.port}")
    for variant in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(variant, raising=False)
    response = _post(dashboard, body=_body(GOOD))
    assert (response.status_code, response.json()) == (202, RECEIPT)
    assert proxy.requests == []
    [sent] = gateway.requests
    assert (sent["target"], sent["client"]) == (f"{PATH}?profile=default", "127.0.0.1")


def test_no_listener_is_503_gateway_unavailable(dashboard, monkeypatch):
    _configure(dashboard.homes, monkeypatch, _free_port())
    response = _post(dashboard)
    assert response.status_code == 503
    assert response.json() == GATEWAY_UNAVAILABLE
    assert len(_audit(action="run_now_start")) == 1


def test_unusable_key_is_503_and_nothing_is_sent(dashboard, stubs, monkeypatch):
    stub = stubs()
    _configure(dashboard.homes, monkeypatch, stub.port)
    monkeypatch.setenv("API_SERVER_KEY", "short-key")
    response = _post(dashboard)
    assert response.status_code == 503
    assert response.json() == GATEWAY_UNAVAILABLE
    assert stub.requests == []


def test_reply_lost_after_send_is_outcome_unconfirmed(dashboard, stubs, monkeypatch):
    stub = stubs(drop=True)
    _configure(dashboard.homes, monkeypatch, stub.port)
    response = _post(dashboard)
    assert response.status_code == 502
    assert response.json() == OUTCOME_UNCONFIRMED
    assert len(stub.requests) == 1


BUSY = {"detail": {"code": "not_eligible", "reason": "busy"}}
REPLIES = [
    pytest.param("start", 202, RECEIPT, None, 202, RECEIPT, id="start-receipt"),
    pytest.param("start", 200, RECEIPT, None, 200, RECEIPT, id="replay-receipt"),
    pytest.param("status", 200, {**RECEIPT, "status": "completed", "finished_at": "2035-01-03T10:00:02+00:00"},
                 None, 200, {**RECEIPT, "status": "completed", "finished_at": "2035-01-03T10:00:02+00:00"},
                 id="status-receipt"),
    pytest.param("status", 202, RECEIPT, None, 502, OUTCOME_UNCONFIRMED, id="status-cannot-be-202"),
    pytest.param("start", 202, {**RECEIPT, "output": "synthetic job output"}, None, 502, OUTCOME_UNCONFIRMED,
                 id="extra-receipt-field"),
    pytest.param("start", 202, {**RECEIPT, "status": "exploded"}, None, 502, OUTCOME_UNCONFIRMED, id="unknown-state"),
    pytest.param("start", 202, {**RECEIPT, "claimed_at": "\x00"}, None, 502, OUTCOME_UNCONFIRMED, id="unsafe-time"),
    pytest.param("start", 202, None, b"not json", 502, OUTCOME_UNCONFIRMED, id="not-json"),
    pytest.param("start", 202, None, b"", 502, OUTCOME_UNCONFIRMED, id="empty-reply"),
    pytest.param("status", 404, {"detail": {"code": "no_run_recorded"}}, None, 404,
                 {"detail": {"code": "no_run_recorded"}}, id="no-run-recorded"),
    pytest.param("start", 404, {"detail": {"code": "no_run_recorded"}}, None, 502, OUTCOME_UNCONFIRMED,
                 id="start-cannot-be-no-run-recorded"),
    pytest.param("start", 404, NOT_FOUND, None, 404, NOT_FOUND, id="not-found"),
    pytest.param("start", 400, INVALID, None, 400, INVALID, id="invalid"),
    pytest.param("start", 409, BUSY, None, 409, BUSY, id="busy"),
    pytest.param("start", 409, {"detail": {"code": "not_eligible", "reason": "disabled"}}, None, 409,
                 {"detail": {"code": "not_eligible", "reason": "disabled"}}, id="disabled"),
    pytest.param("start", 409, {"detail": {"code": "not_eligible", "reason": "raw text"}}, None, 502,
                 OUTCOME_UNCONFIRMED, id="unknown-reason"),
    pytest.param("start", 503, GATEWAY_UNAVAILABLE, None, 503, GATEWAY_UNAVAILABLE, id="gate-closed"),
    pytest.param("start", 401, KEY_REFUSAL, None, 503, GATEWAY_UNAVAILABLE, id="gateway-key-refused"),
    pytest.param("start", 403, ROUTE_REFUSAL, None, 503, GATEWAY_UNAVAILABLE, id="route-rule-refused"),
    pytest.param("start", 502, OUTCOME_UNCONFIRMED, None, 502, OUTCOME_UNCONFIRMED, id="gateway-unconfirmed"),
    pytest.param("start", 500, {"error": "Traceback raw"}, None, 502, OUTCOME_UNCONFIRMED, id="server-error"),
    pytest.param("start", 302, {}, None, 502, OUTCOME_UNCONFIRMED, id="redirect-not-followed"),
]


@pytest.mark.parametrize("mode,status,payload,body,expected_status,expected", REPLIES)
def test_gateway_reply_is_projected_never_passed_through(
    dashboard, stubs, monkeypatch, mode, status, payload, body, expected_status, expected
):
    stub = stubs(status, payload, body=body)
    _configure(dashboard.homes, monkeypatch, stub.port)
    response = _post(dashboard, body=_body(GOOD, mode))
    assert (response.status_code, response.json()) == (expected_status, expected)
    assert "x-gateway-stub" not in response.headers
    assert len(stub.requests) == 1


def _refusal_replies():
    """Each refused status with the gateway's own envelope, and with envelopes that prove nothing."""
    cases = []
    for status, genuine, other in ((401, KEY_REFUSAL, ROUTE_REFUSAL), (403, ROUTE_REFUSAL, KEY_REFUSAL)):
        raw = json.dumps(genuine).encode("utf-8")
        error = genuine["error"]
        unusable = {
            "empty": (b"", JSON_UTF8),
            "malformed": (raw[:-1], JSON_UTF8),
            "trailing-content": (raw + b"{}", JSON_UTF8),
            "duplicate-field": (raw.replace(b'{"message"', b'{"code": "x", "message"', 1), JSON_UTF8),
            "wrong-media-type": (raw, "text/plain; charset=utf-8"),
            "no-media-type": (raw, None),
            "other-charset": (raw, "application/json; charset=latin-1"),
            "code-only": (json.dumps({"error": {"code": error["code"]}}).encode("utf-8"), JSON_UTF8),
            "other-gate-envelope": (json.dumps(other).encode("utf-8"), JSON_UTF8),
            "extra-field": (json.dumps({**genuine, "detail": "x"}).encode("utf-8"), JSON_UTF8),
            "multibyte-message": (
                json.dumps({"error": {**error, "message": error["message"] + " é"}}, ensure_ascii=False).encode(),
                JSON_UTF8,
            ),
            "nul-message": (json.dumps({"error": {**error, "message": error["message"] + "\x00"}}).encode(), JSON_UTF8),
            "fixed-unavailable-body": (json.dumps(GATEWAY_UNAVAILABLE).encode("utf-8"), JSON_UTF8),
        }
        cases.append(pytest.param(status, raw, JSON_UTF8, 503, GATEWAY_UNAVAILABLE, id=f"{status}-genuine"))
        cases.append(pytest.param(status, raw, "application/json", 503, GATEWAY_UNAVAILABLE,
                                  id=f"{status}-genuine-without-charset"))
        for name, (body, content_type) in unusable.items():
            cases.append(pytest.param(status, body, content_type, 502, OUTCOME_UNCONFIRMED, id=f"{status}-{name}"))
    return cases


@pytest.mark.parametrize("status,body,content_type,expected_status,expected", _refusal_replies())
def test_a_401_or_403_is_503_only_as_the_gateways_own_refusal(
    dashboard, stubs, monkeypatch, status, body, content_type, expected_status, expected
):
    stub = stubs(status, body=body, content_type=content_type)
    _configure(dashboard.homes, monkeypatch, stub.port)
    for mode in ("start", "status"):
        response = _post(dashboard, body=_body(mode=mode))
        assert (response.status_code, response.json()) == (expected_status, expected)
    assert len(stub.requests) == 2


@pytest.fixture()
def live(dashboard, monkeypatch):
    from cron import jobs, scheduler
    from gateway.config import PlatformConfig
    from gateway.platforms import api_server
    from gateway.platforms.api_server import APIServerAdapter

    monkeypatch.setattr(jobs, "_hermes_now", lambda: BEFORE)
    monkeypatch.setattr(scheduler, "_hermes_now", lambda: BEFORE)
    monkeypatch.setattr(api_server, "_CRON_AVAILABLE", True)
    runner = SimpleNamespace(
        adapters={}, _profile_adapters={},
        config=SimpleNamespace(multiplex_profiles=False, multiplex_profile_allowlist=None),
        _draining=False, _external_drain_active=False,
    )
    monkeypatch.setattr("gateway.run._gateway_runner_ref", lambda: runner)
    adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={"key": DEFAULT_KEY}))
    adapter.gateway_runner = runner
    gateway = LiveGateway(adapter)
    _configure(dashboard.homes, monkeypatch, gateway.port)
    try:
        yield SimpleNamespace(adapter=adapter, runner=runner, home=dashboard.homes.default, port=gateway.port)
    finally:
        gateway.close()


def _manual_rows(home):
    db = home / "cron" / "executions.db"
    if not db.exists():
        return []
    connection = sqlite3.connect(db)
    try:
        return connection.execute("SELECT id, status FROM executions WHERE source='owner_manual'").fetchall()
    finally:
        connection.close()


def _effects(home):
    path = home / "effects"
    return path.read_text().splitlines() if path.exists() else []


@pytest.mark.linux_only
def test_one_start_through_both_servers_runs_once_and_a_retry_gets_the_same_receipt(dashboard, live):
    store = live.home / "cron" / "jobs.json"
    before = store.read_bytes()
    request_id = str(uuid4())

    first = _post(dashboard, body=_body(request_id))
    assert first.status_code == 202
    receipt = first.json()
    assert set(receipt) == set(RECEIPT) and receipt["status"] == "completed"
    again = _post(dashboard, body=_body(request_id))
    status = _post(dashboard, body=_body(request_id, "status"))
    assert (again.status_code, again.json()) == (200, receipt)
    assert (status.status_code, status.json()) == (200, receipt)
    unknown = _post(dashboard, body=_body(str(uuid4()), "status"))
    assert (unknown.status_code, unknown.json()) == (404, {"detail": {"code": "no_run_recorded"}})

    assert _effects(live.home) == ["started", "finished"]
    assert _manual_rows(live.home) == [(receipt["id"], "completed")]
    assert store.read_bytes() == before
    deadline = time.monotonic() + 10
    while live.adapter._pending_agent_requests and time.monotonic() < deadline:
        time.sleep(0.02)
    assert live.adapter._pending_agent_requests == 0


@pytest.mark.linux_only
def test_reply_lost_after_commit_is_unconfirmed_and_the_same_key_reads_the_one_receipt(dashboard, live, monkeypatch):
    import httpx

    store = live.home / "cron" / "jobs.json"
    before = store.read_bytes()
    original = httpx.AsyncClient.send
    lost = []

    async def send_then_lose_the_reply(self, request, **kwargs):
        response = await original(self, request, **kwargs)
        if lost:
            return response
        lost.append(response.status_code)
        await response.aclose()
        raise httpx.ReadError("synthetic reply loss", request=request)

    monkeypatch.setattr(httpx.AsyncClient, "send", send_then_lose_the_reply)
    request_id = str(uuid4())
    first = _post(dashboard, body=_body(request_id))
    assert (first.status_code, first.json()) == (502, OUTCOME_UNCONFIRMED)
    assert lost == [202]

    again = _post(dashboard, body=_body(request_id))
    assert again.status_code == 200
    receipt = again.json()
    assert set(receipt) == set(RECEIPT) and receipt["status"] == "completed"
    status = _post(dashboard, body=_body(request_id, "status"))
    assert (status.status_code, status.json()) == (200, receipt)
    assert _effects(live.home) == ["started", "finished"]
    assert _manual_rows(live.home) == [(receipt["id"], "completed")]
    assert store.read_bytes() == before


@pytest.mark.linux_only
def test_gate_refusal_before_submission_is_503_and_starts_nothing(dashboard, live):
    store = live.home / "cron" / "jobs.json"
    before = store.read_bytes()
    live.runner._draining = True
    response = _post(dashboard)
    assert (response.status_code, response.json()) == (503, GATEWAY_UNAVAILABLE)
    assert _effects(live.home) == [] and _manual_rows(live.home) == []
    assert store.read_bytes() == before


OPT_IN = "automation_run_now_v1"


def _read(dashboard, path, capabilities=None, *, who="automations", profile="default"):
    params = [("profile", profile)]
    if capabilities is not None:
        for value in [capabilities] if isinstance(capabilities, str) else capabilities:
            params.append(("capabilities", value))
    response = dashboard.client.get(path, params=params, headers=dashboard.headers[who])
    assert response.status_code == 200
    return response.json()


def _jobs(dashboard, capabilities=None, **kwargs):
    return _read(dashboard, "/api/cron/jobs", capabilities, **kwargs)


def _history(dashboard, capabilities=None, **kwargs):
    return _read(dashboard, "/api/cron/executions", capabilities, **kwargs)


def _store_more_jobs(homes):
    """A second job in the default store, and a job with the configured ID in worker_alpha's store."""
    store = homes.default / "cron" / "jobs.json"
    [job] = json.loads(store.read_text(encoding="utf-8"))["jobs"]
    other = dict(job, id=OTHER_JOB_ID, name="Synthetic other")
    store.write_text(json.dumps({"jobs": [job, other]}, indent=4) + "\n", encoding="utf-8")
    twin = dict(job, name="Synthetic twin in another profile")
    (homes.worker / "cron" / "jobs.json").write_text(json.dumps({"jobs": [twin]}, indent=4) + "\n", encoding="utf-8")


@pytest.mark.linux_only
def test_list_and_history_are_the_same_with_or_without_the_opt_in_and_never_show_a_manual_receipt(
    dashboard, live, monkeypatch
):
    def reads(who, capabilities=None):
        return _jobs(dashboard, capabilities, who=who), _history(dashboard, capabilities, who=who)

    _configure(dashboard.homes, monkeypatch, _free_port(), binding=ABSENT)
    legacy = reads("owner")
    for who in ("owner", "automations"):
        assert reads(who) == legacy and reads(who, OPT_IN) == legacy
    jobs, _ = legacy
    assert [job["id"] for job in jobs] == [JOB_ID]

    _configure(dashboard.homes, monkeypatch, _free_port())
    for who in ("owner", "automations"):
        assert reads(who) == legacy
    assert reads("owner", OPT_IN) == legacy
    assert reads("automations", OPT_IN) == legacy

    _configure(dashboard.homes, monkeypatch, live.port)
    response = _post(dashboard)
    assert response.status_code == 202
    receipt_id = response.json()["id"]
    for who in ("owner", "automations"):
        assert reads(who) == legacy
    assert reads("owner", OPT_IN) == legacy
    # Opted in, the list and history are unchanged and an unproved manual receipt never shows.
    opted_in = reads("automations", OPT_IN)
    assert opted_in == legacy
    assert receipt_id not in json.dumps(opted_in)


def test_opt_in_jobs_read_is_the_legacy_reply_even_with_an_enabled_binding(dashboard, monkeypatch):
    _store_more_jobs(dashboard.homes)
    _configure(dashboard.homes, monkeypatch, _free_port())
    # worker_alpha's own enabled binding names its own job, as the default binding names its own.
    config = {"model": "test-model", "cron": {"owner_run_now": {**BINDING, "profile": "worker_alpha"}}}
    (dashboard.homes.worker / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    assert sorted((job["profile"], job["id"]) for job in _jobs(dashboard, profile="all")) == [
        ("default", OTHER_JOB_ID), ("default", JOB_ID), ("worker_alpha", JOB_ID)
    ]
    for profile in ("all", "default", "worker_alpha"):
        legacy = _jobs(dashboard, profile=profile)
        project = _jobs(dashboard, "automation_project", profile=profile)
        assert legacy and not any("run_now" in job for job in legacy + project)
        # Alone, padded with spaces, or at exactly 256 characters: the legacy reply.
        for capabilities in (OPT_IN, f" {OPT_IN} ", f" {OPT_IN} ".ljust(256, ",")):
            assert _jobs(dashboard, capabilities, profile=profile) == legacy
        # Named next to the project capability: the project reply.
        assert _jobs(dashboard, "automation_project, automation_run_now_v1", profile=profile) == project
    # The history read is the same with or without the capability.
    assert _history(dashboard, OPT_IN, profile="all") == _history(dashboard, profile="all")


@pytest.mark.parametrize(
    "binding",
    [
        pytest.param(ABSENT, id="default-off-config-from-the-previous-version"),
        pytest.param(None, id="null-binding"),
        pytest.param({}, id="empty-binding"),
        pytest.param({**BINDING, "extra": True}, id="extra-field"),
        pytest.param({k: v for k, v in BINDING.items() if k != "enabled"}, id="missing-enabled"),
        pytest.param({**BINDING, "enabled": False}, id="enabled-false"),
        pytest.param({**BINDING, "enabled": "true"}, id="enabled-not-boolean"),
        pytest.param({**BINDING, "enabled": 0}, id="enabled-zero"),
        pytest.param({**BINDING, "enabled": 1}, id="enabled-one"),
        pytest.param({**BINDING, "profile": "worker_alpha"}, id="binding-names-another-profile"),
        pytest.param({**BINDING, "profile": "Default"}, id="case-variant-profile"),
        pytest.param({**BINDING, "job_id": "ffffffffffff"}, id="job-not-listed"),
        pytest.param({**BINDING, "job_id": "-1"}, id="negative-job-id"),
        pytest.param({**BINDING, "job_id": JOB_ID.upper()}, id="upper-case-job-id"),
        pytest.param({**BINDING, "owner_key": ""}, id="empty-owner-key"),
        pytest.param({**BINDING, "owner_key": "synthetic-ownér-key"}, id="multibyte-owner-key"),
        pytest.param({**BINDING, "owner_key": "synthetic\x00owner"}, id="nul-owner-key"),
    ],
)
def test_opt_in_jobs_read_without_a_valid_enabled_binding_is_the_legacy_reply(dashboard, monkeypatch, binding):
    _store_more_jobs(dashboard.homes)
    _configure(dashboard.homes, monkeypatch, _free_port(), binding=binding)
    legacy = _jobs(dashboard, profile="all")
    assert not any("run_now" in job for job in legacy)
    assert _jobs(dashboard, OPT_IN, profile="all") == legacy
    assert _jobs(dashboard, OPT_IN) == _jobs(dashboard)


@pytest.mark.parametrize(
    "capabilities",
    [
        pytest.param([OPT_IN, OPT_IN], id="repeated"),
        pytest.param("", id="empty"),
        pytest.param(" , ", id="empty-tokens"),
        pytest.param(OPT_IN.ljust(257, ","), id="over-long"),
        pytest.param("Automation_Run_Now_V1", id="case-variant"),
        pytest.param(OPT_IN.upper(), id="upper-case"),
        pytest.param("automation_run_now", id="prefix"),
        pytest.param(OPT_IN + "2", id="suffix"),
        pytest.param(OPT_IN + ";automation_project", id="other-separator"),
        pytest.param(OPT_IN + "\x00", id="nul"),
        pytest.param(OPT_IN + "é", id="multibyte"),
        pytest.param("automation_project", id="project-only"),
    ],
)
def test_jobs_read_without_exactly_one_opt_in_is_the_legacy_reply(dashboard, monkeypatch, capabilities):
    _configure(dashboard.homes, monkeypatch, _free_port())
    listed = _jobs(dashboard, capabilities)
    assert listed == _jobs(dashboard)
    assert not any("run_now" in job for job in listed)
    assert _history(dashboard, capabilities) == _history(dashboard)


@pytest.mark.parametrize("capabilities", [OPT_IN, "automation_project,automation_run_now_v1"])
def test_interactive_jobs_read_never_gets_the_hint(dashboard, monkeypatch, capabilities):
    _configure(dashboard.homes, monkeypatch, _free_port())
    listed = _jobs(dashboard, capabilities, who="owner")
    assert listed == _jobs(dashboard, who="owner") == _jobs(dashboard)
    assert not any("run_now" in job for job in listed)


@pytest.mark.parametrize("failure", ["binding-read-raises", "config-unparsable", "profile-home-raises"])
def test_opt_in_jobs_read_with_an_unreadable_binding_still_answers_the_legacy_reply(dashboard, monkeypatch, failure):
    from fastapi import HTTPException

    _configure(dashboard.homes, monkeypatch, _free_port())

    def raises(*_args):
        if failure == "profile-home-raises":
            raise HTTPException(status_code=404, detail="gone")
        raise OSError("unreadable")

    if failure == "config-unparsable":
        (dashboard.homes.default / "config.yaml").write_text("cron: {owner_run_now: [\n", encoding="utf-8")
    elif failure == "binding-read-raises":
        monkeypatch.setattr(dashboard.web_server, "_read_cron_run_now_binding", raises)
    else:
        from hermes_cli.web_routers import cron as cron_routes

        monkeypatch.setattr(cron_routes, "_cron_profile_home", raises)
    legacy = _jobs(dashboard, profile="all")
    assert legacy and not any("run_now" in job for job in legacy)
    assert _jobs(dashboard, OPT_IN, profile="all") == legacy


# Security review round 6: Run now forwards only to a verified live listener of the exact profile.

WORKER_KEY = "placeholder-key-worker-0123456789abcdef"
FOREIGN_LISTENER = (
    "import socket, sys\n"
    "server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
    "server.bind(('127.0.0.1', 0))\n"
    "server.listen(8)\n"
    "print(server.getsockname()[1], flush=True)\n"
    "while True:\n"
    "    conn, _ = server.accept()\n"
    "    with conn, open(sys.argv[1], 'ab') as out:\n"
    "        out.write(b'<connected>')\n"
    "        out.flush()\n"
    "        conn.settimeout(2)\n"
    "        try:\n"
    "            out.write(conn.recv(65536))\n"
    "        except OSError:\n"
    "            pass\n"
)


@pytest.fixture()
def real_listener_proof():
    """Marks a test that takes the real listener proof (see ``listener_proof_stub``)."""


@pytest.fixture()
def gateway_records(dashboard, real_listener_proof, monkeypatch):
    """This test process as the live default gateway: its pid and runtime lock records in the disposable
    default home, with the runtime lock held. Only the gateway command-line check is patched (a test
    runner's command line is not a gateway's); identity, served record and socket ownership stay real."""
    import fcntl

    from gateway import status

    home = dashboard.homes.default
    record = status._build_pid_record()
    for name in ("gateway.pid", "gateway.lock"):
        (home / name).write_text(json.dumps(record), encoding="utf-8")
    fd = os.open(home / "gateway.lock", os.O_RDWR)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    monkeypatch.setattr(status, "looks_like_gateway_runtime_command_line", lambda _command: True)
    try:
        yield SimpleNamespace(home=home, record=record)
    finally:
        os.close(fd)


@pytest.fixture()
def foreign_listener(tmp_path):
    """Another real local listener, in its own process, that records every connection and byte it gets."""
    received = tmp_path / "foreign-received"
    received.write_bytes(b"")
    proc = subprocess.Popen([sys.executable, "-c", FOREIGN_LISTENER, str(received)], stdout=subprocess.PIPE, text=True)
    try:
        yield SimpleNamespace(port=int(proc.stdout.readline()), received=received)
    finally:
        proc.kill()
        proc.wait(10)
        proc.stdout.close()


def _spy_sends(monkeypatch):
    import httpx

    sent = []
    original = httpx.AsyncClient.send

    async def spy(self, request, **kwargs):
        sent.append(request.url.path)
        return await original(self, request, **kwargs)

    monkeypatch.setattr(httpx.AsyncClient, "send", spy)
    return sent


def _serve_worker(dashboard, **record):
    """worker_alpha with its own binding and key, and a runtime record of the default gateway."""
    worker = dashboard.homes.worker
    config = {"model": "test-model", "cron": {"owner_run_now": {**BINDING, "profile": "worker_alpha"}}}
    (worker / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    (worker / ".env").write_text(f"API_SERVER_KEY={WORKER_KEY}\n", encoding="utf-8")
    path = dashboard.homes.default / "gateway_state.json"
    if record:
        path.write_text(json.dumps(record), encoding="utf-8")


@pytest.mark.linux_only
def test_a_verified_live_listener_still_starts_once(dashboard, live, gateway_records, monkeypatch):
    sent = _spy_sends(monkeypatch)
    response = _post(dashboard, body=_body())
    assert response.status_code == 202
    receipt = response.json()
    assert set(receipt) == set(RECEIPT) and receipt["status"] == "completed"
    assert sent == [PATH]
    assert _effects(live.home) == ["started", "finished"]
    assert _manual_rows(live.home) == [(receipt["id"], "completed")]


@pytest.mark.linux_only
def test_a_port_held_by_another_local_listener_gets_503_and_not_one_byte(
    dashboard, gateway_records, foreign_listener, monkeypatch
):
    _configure(dashboard.homes, monkeypatch, foreign_listener.port)
    for mode in ("start", "status"):
        response = _post(dashboard, body=_body(mode=mode))
        assert (response.status_code, response.json()) == (503, GATEWAY_UNAVAILABLE)
    time.sleep(0.3)
    assert foreign_listener.received.read_bytes() == b""


@pytest.mark.linux_only
def test_no_live_gateway_identity_sends_nothing(dashboard, live, real_listener_proof, monkeypatch):
    sent = _spy_sends(monkeypatch)
    for mode in ("start", "status"):
        response = _post(dashboard, body=_body(mode=mode))
        assert (response.status_code, response.json()) == (503, GATEWAY_UNAVAILABLE)
    assert sent == []
    assert _effects(live.home) == [] and _manual_rows(live.home) == []


@pytest.mark.linux_only
def test_a_live_gateway_that_does_not_listen_on_the_configured_port_gets_nothing(
    dashboard, live, gateway_records, monkeypatch
):
    _configure(dashboard.homes, monkeypatch, _free_port())
    sent = _spy_sends(monkeypatch)
    for mode in ("start", "status"):
        response = _post(dashboard, body=_body(mode=mode))
        assert (response.status_code, response.json()) == (503, GATEWAY_UNAVAILABLE)
    assert sent == []


@pytest.mark.linux_only
def test_an_identity_check_that_raises_sends_nothing(dashboard, live, gateway_records, monkeypatch):
    lock = dict(gateway_records.record, pid=os.getppid())
    (gateway_records.home / "gateway.lock").write_text(json.dumps(lock), encoding="utf-8")
    sent = _spy_sends(monkeypatch)
    for mode in ("start", "status"):
        response = _post(dashboard, body=_body(mode=mode))
        assert (response.status_code, response.json()) == (503, GATEWAY_UNAVAILABLE)
    assert sent == []
    assert _effects(live.home) == [] and _manual_rows(live.home) == []


@pytest.mark.linux_only
@pytest.mark.parametrize(
    "served,pid,start",
    [
        pytest.param(["default"], "self", "self", id="not-in-the-served-list"),
        pytest.param(["default", "worker_alpha"], "parent", "self", id="record-of-another-pid"),
        pytest.param(["default", "worker_alpha"], "self", "earlier", id="record-of-an-earlier-process"),
    ],
)
def test_a_named_profile_needs_the_served_record_of_the_live_gateway(
    dashboard, live, gateway_records, monkeypatch, served, pid, start
):
    real_start = gateway_records.record["start_time"]
    _serve_worker(
        dashboard,
        pid=os.getpid() if pid == "self" else os.getppid(),
        start_time=real_start if start == "self" else real_start - 100,
        served_profiles=served,
    )
    sent = _spy_sends(monkeypatch)
    for mode in ("start", "status"):
        response = _post(dashboard, body=_body(mode=mode), query=[("profile", "worker_alpha")])
        assert (response.status_code, response.json()) == (503, GATEWAY_UNAVAILABLE)
    assert sent == []


@pytest.mark.linux_only
@pytest.mark.parametrize(
    "record,expected",
    [
        pytest.param({"pid": "PID", "start_time": "START", "served_profiles": ["default", "worker_alpha"]}, True,
                     id="current-record"),
        pytest.param({"pid": "PID", "served_profiles": ["worker_alpha"]}, True, id="previous-version-without-start"),
        pytest.param({"pid": "PID", "start_time": "START"}, False, id="previous-version-without-served-list"),
        pytest.param(None, False, id="missing-record"),
        pytest.param("not json", False, id="unreadable-record"),
        pytest.param({"pid": "PID", "served_profiles": []}, False, id="empty-served-list"),
        pytest.param({"pid": "PID", "served_profiles": "worker_alpha"}, False, id="served-list-not-a-list"),
        pytest.param({"pid": "PID", "served_profiles": ["worker_alpha\x00"]}, False, id="nul-in-a-served-name"),
        pytest.param({"pid": "PID", "served_profiles": ["wörker_alpha"]}, False, id="multibyte-served-name"),
        pytest.param({"served_profiles": ["worker_alpha"]}, False, id="no-pid"),
        pytest.param({"pid": 0, "served_profiles": ["worker_alpha"]}, False, id="zero-pid"),
        pytest.param({"pid": -1, "served_profiles": ["worker_alpha"]}, False, id="negative-pid"),
        pytest.param({"pid": "PID-TEXT", "served_profiles": ["worker_alpha"]}, False, id="pid-as-text"),
        pytest.param({"pid": True, "served_profiles": ["worker_alpha"]}, False, id="pid-as-boolean"),
        pytest.param({"pid": "PID", "start_time": 0, "served_profiles": ["worker_alpha"]}, False, id="zero-start"),
        pytest.param({"pid": "PID", "start_time": "junk", "served_profiles": ["worker_alpha"]}, None, id="junk-start"),
    ],
)
def test_the_served_record_check_for_a_named_profile(dashboard, live, gateway_records, record, expected):
    path = dashboard.homes.default / "gateway_state.json"
    if isinstance(record, dict):
        value = {"PID": os.getpid(), "PID-TEXT": str(os.getpid()), "START": gateway_records.record["start_time"]}
        record = {k: value.get(v, v) if isinstance(v, str) else v for k, v in record.items()}
        path.write_text(json.dumps(record), encoding="utf-8")
    elif record is not None:
        path.write_text(record, encoding="utf-8")
    check = dashboard.web_server._run_now_listener_verified
    if expected is None:
        with pytest.raises(Exception):
            check("worker_alpha", live.port)
    else:
        assert check("worker_alpha", live.port) is expected
    assert check("default", live.port) is True
    assert check("default", _free_port()) is False


@pytest.mark.linux_only
def test_only_a_listener_that_127_0_0_1_reaches_counts(dashboard, gateway_records):
    """The gateway process listening on the port, but only on another loopback address, is not the
    listener a connection to 127.0.0.1 reaches."""
    check = dashboard.web_server._run_now_listener_verified
    for host, reached in (("127.0.0.1", True), ("127.0.0.2", False)):
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            server.bind((host, 0))
            server.listen(1)
            assert check("default", server.getsockname()[1]) is reached
        finally:
            server.close()
