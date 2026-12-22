"""Card 7 of the route allowlist plan (plan 2.6): after a release to NEW, the readback check
"routes" proves each route the release's plan adds, for each of its roles, with one request that
carries no key to the local listener.

The listener is the API server as the gateway builds it: ``APIServerAdapter.connect()``, with its
middlewares in their order and its route table, ``_http_route_table()``, with each
``/p/{profile}`` mirror, serving a loopback port from this test's home. It notes each request it
is asked, with its headers, where its profile prefix middleware looks the profile up.

A few answers the listener never gives (a redirect, a time limit, a closed connection, odd
bodies) come from a plain loopback server instead; it stands in for no route and no middleware.
"""

from __future__ import annotations

import asyncio
import contextlib
import http.server
import json
import socket
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

pytest.importorskip("aiohttp")

from gateway.config import PlatformConfig  # noqa: E402
from gateway.platforms.api_server import APIServerAdapter  # noqa: E402
from hermes_cli import release_cmd, release_host_actions, release_runner  # noqa: E402
from hermes_cli.release_host_actions import ReleaseHostActions  # noqa: E402
from hermes_cli.release_routes import RouteChange, RoutePlan  # noqa: E402
from hermes_cli.release_runner import Readback  # noqa: E402
from hermes_constants import get_hermes_home  # noqa: E402
from tests.hermes_cli import test_release_recover as recovering  # noqa: E402
from tests.hermes_cli.test_release_run import (  # noqa: E402
    BEFORE_PAUSE, CAUSES, NEW, PREV, SECRET, SNAPSHOT_READ, RoutedHost, _accepted, _batches, _run,
    _send_fails, _sentinel,
    delivered,  # noqa: F401  (autouse: the skill delivery is replaced by a record)
    root,  # noqa: F401  (the root Hermes home with the release settings)
    sent,  # noqa: F401  (autouse: the owner's send is replaced by a record of its lines)
)

# Each serving profile's own key. The check never sends one; the listener asks for it.
KEY = "routes-proof-default-" + "5b3e8d1c" * 4
CODER_KEY = "routes-proof-coder-" + "a49f2c07" * 4
ZEROS = "0" * 32
# The coder's allowlist holds HELD and not MISSING; the default profile has none, so every route
# is permitted there. NEW registers no UNREGISTERED. HEALTH answers 200 to anyone.
HELD = "GET /v1/runs/{run_id}"
MISSING = "GET /v1/models"
UNREGISTERED = "GET /v1/route-proof/{ref}/never"
HEALTH = "GET /v1/health"
CHOOSE = "POST /v1/owner-workspace/decisions/{ref}/choose/{n}"


def _plan(*added: tuple[str, str]) -> RoutePlan:
    """A plan adding each (role, route), one change per entry, in this order."""
    return RoutePlan(tuple(RouteChange(role, (route,), ()) for role, route in added), ())


def _free_port() -> int:
    with contextlib.closing(socket.socket()) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _closed_address() -> str:
    """A loopback address where nothing listens: a connection there is refused."""
    return f"http://127.0.0.1:{_free_port()}"


def _settings(home: Path, port: int) -> None:
    """The root profile's listener section, added to the config.yaml of ``home``, its key, and
    the coder profile with its own key and an allowlist that holds HELD only."""
    config = home / "config.yaml"
    data = yaml.safe_load(config.read_text(encoding="utf-8")) if config.is_file() else {}
    data.setdefault("gateway", {})["api_server"] = {
        "enabled": True, "port": port, "owner_workspace": {"enabled": True},
    }
    config.write_text(yaml.safe_dump(data), encoding="utf-8")
    (home / ".env").write_text(f"API_SERVER_KEY={KEY}\n", encoding="utf-8")
    coder = home / "profiles" / "coder"
    coder.mkdir(parents=True, exist_ok=True)
    (coder / "config.yaml").write_text(
        yaml.safe_dump({"gateway": {"api_server": {"allowed_routes": [HELD]}}}), encoding="utf-8"
    )
    (coder / ".env").write_text(f"API_SERVER_KEY={CODER_KEY}\n", encoding="utf-8")


@contextlib.contextmanager
def _serving(home: Path, monkeypatch: pytest.MonkeyPatch):
    """The listener as the gateway builds it, on its own event loop in a thread, so the check's
    plain requests reach it from this one. ``seen`` gets each request: method, path, headers by
    lower-case name, and whether a body came with it."""
    for name in ("API_SERVER_HOST", "API_SERVER_PORT"):
        monkeypatch.delenv(name, raising=False)
    # gateway.run pins its config home at import; read this test's home instead.
    monkeypatch.setattr("gateway.run._hermes_home", home)
    port = _free_port()
    _settings(home, port)
    adapter = APIServerAdapter(PlatformConfig(
        enabled=True, extra={"host": "127.0.0.1", "port": port, "key": KEY}))
    adapter.gateway_runner = SimpleNamespace(
        config=SimpleNamespace(multiplex_profiles=True, multiplex_profile_allowlist=None),
        adapters={}, _profile_adapters={}, _draining=False, _external_drain_active=False,
    )
    seen: list[SimpleNamespace] = []
    resolve = adapter._resolve_request_profile

    def noted(request):
        seen.append(SimpleNamespace(
            method=request.method, path=request.path, body=request.body_exists,
            headers={name.lower(): value for name, value in request.headers.items()},
        ))
        return resolve(request)

    adapter._resolve_request_profile = noted  # the prefix middleware asks this, request by request
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    try:
        assert asyncio.run_coroutine_threadsafe(adapter.connect(), loop).result(120)
        yield SimpleNamespace(base=f"http://127.0.0.1:{port}", seen=seen, adapter=adapter, root=home)
    finally:
        asyncio.run_coroutine_threadsafe(adapter.disconnect(), loop).result(60)
        loop.call_soon_threadsafe(loop.stop)
        thread.join(10)
        loop.close()


@pytest.fixture
def listener(monkeypatch):
    with _serving(get_hermes_home(), monkeypatch) as served:
        yield served


def _actions(tmp_path: Path, base: str, plan: RoutePlan) -> ReleaseHostActions:
    """The real actions after a release saved NEW's configuration snapshot, as recovery sets it,
    with the listener address and the plan given."""
    actions = ReleaseHostActions(
        checkout=tmp_path / "checkout", root_home=tmp_path / "home", units={},
        snapshot_root=tmp_path / "snapshots", health_url="", workspace_container="stand-in-workspace",
    )
    actions.config_snapshot = NEW
    actions.listener_base = base
    actions.planned_routes = plan
    return actions


def _not_proven(actions: ReleaseHostActions) -> release_runner.RouteNotProven:
    with pytest.raises(release_runner.RouteNotProven) as raised:
        actions.routes_answer(NEW)
    return raised.value


def _sentence(route: str, role: str, verdict: str, status) -> str:
    return f"The route {route} did not answer for role {role} after the release: {verdict} ({status})."


# The verdicts of plan 2.6, each from the real listener.


def test_an_entry_present_answers_401_and_holds(listener, tmp_path):
    actions = _actions(tmp_path, listener.base, _plan(("coder", HELD)))

    assert actions.routes_answer(NEW) is True

    [request] = listener.seen
    assert (request.method, request.path) == ("GET", f"/p/coder/v1/runs/{ZEROS}")


def test_an_entry_missing_answers_403_and_fails_with_entry_missing(listener, tmp_path):
    error = _not_proven(_actions(tmp_path, listener.base, _plan(("coder", MISSING))))

    assert (error.route, error.role, error.verdict, error.status) == (
        MISSING, "coder", "entry missing", 403,
    )
    assert str(error) == _sentence(MISSING, "coder", "entry missing", 403)
    assert [request.path for request in listener.seen] == ["/p/coder/v1/models"]


def test_a_role_not_served_answers_404_unknown_profile_and_fails(listener, tmp_path):
    error = _not_proven(_actions(tmp_path, listener.base, _plan(("nobody", MISSING))))

    assert (error.route, error.role, error.verdict, error.status) == (
        MISSING, "nobody", "role not served by the gateway", 404,
    )
    assert [request.path for request in listener.seen] == ["/p/nobody/v1/models"]


def test_a_route_new_does_not_register_fails_with_route_not_registered(listener, tmp_path):
    error = _not_proven(_actions(tmp_path, listener.base, _plan(("coder", UNREGISTERED))))

    assert (error.route, error.role, error.verdict, error.status) == (
        UNREGISTERED, "coder", "route not registered by NEW", 404,
    )
    assert [request.path for request in listener.seen] == [f"/p/coder/v1/route-proof/{ZEROS}/never"]


def test_a_404_with_a_json_error_that_is_not_the_profile_one_is_live(listener, tmp_path):
    """With no key set, the route's own handler answers: no such run, in JSON (unknown reference)."""
    listener.adapter._api_key = ""

    assert _actions(tmp_path, listener.base, _plan(("default", HELD))).routes_answer(NEW) is True

    assert [request.path for request in listener.seen] == [f"/p/default/v1/runs/{ZEROS}"]


def test_any_other_status_did_not_answer_and_names_it(listener, tmp_path):
    error = _not_proven(_actions(tmp_path, listener.base, _plan(("default", HEALTH))))

    assert (error.verdict, error.status) == ("did not answer", 200)
    assert str(error) == _sentence(HEALTH, "default", "did not answer", 200)


def test_a_refused_connection_did_not_answer(tmp_path):
    error = _not_proven(_actions(tmp_path, _closed_address(), _plan(("coder", HELD))))

    assert (error.verdict, error.status) == ("did not answer", "refused connection")


def test_an_unknown_address_proves_no_route(tmp_path):
    """Recovery keeps the address empty when it cannot be read: NEW is then not kept."""
    error = _not_proven(_actions(tmp_path, "", _plan(("coder", HELD))))

    assert (error.route, error.role, error.verdict, error.status) == (
        HELD, "coder", "did not answer", "listener unknown",
    )


def test_the_first_route_and_role_that_fails_is_named_and_no_later_one_is_asked(listener, tmp_path):
    plan = _plan(("coder", HELD), ("coder", MISSING), ("nobody", HELD))

    error = _not_proven(_actions(tmp_path, listener.base, plan))

    assert (error.route, error.role, error.verdict) == (MISSING, "coder", "entry missing")
    assert [request.path for request in listener.seen] == [
        f"/p/coder/v1/runs/{ZEROS}", "/p/coder/v1/models",
    ]


# Fact 2: the request's exact shape.


class _Opener:
    """The actions' own opener, noting each request it opens and the time limit it was given."""

    def __init__(self, real) -> None:
        self.real, self.calls = real, []

    def open(self, request, timeout):
        self.calls.append((request, timeout))
        return self.real.open(request, timeout=timeout)


def test_a_held_check_sends_one_keyless_request_per_route_and_role_in_the_planned_shape(
    listener, tmp_path, monkeypatch
):
    """The route's method; /p/<role> and the template with each name as 32 zeros; no
    Authorization header, no body, no proxy from the environment, a 10 second limit."""
    for name in ("http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.setenv(name, _closed_address())  # a proxy used would answer nothing
    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
    opener = _Opener(release_host_actions._DIRECT)
    monkeypatch.setattr(release_host_actions, "_DIRECT", opener)
    plan = RoutePlan((RouteChange("coder", (HELD,), ()), RouteChange("default", (HELD, CHOOSE), ())), ())

    assert _actions(tmp_path, listener.base, plan).routes_answer(NEW) is True

    assert [(request.method, request.path) for request in listener.seen] == [
        ("GET", f"/p/coder/v1/runs/{ZEROS}"),
        ("GET", f"/p/default/v1/runs/{ZEROS}"),
        ("POST", f"/p/default/v1/owner-workspace/decisions/{ZEROS}/choose/{ZEROS}"),
    ]
    for request in listener.seen:
        assert "authorization" not in request.headers and "cookie" not in request.headers
        assert request.body is False and request.headers.get("content-length", "0") == "0"
    assert [timeout for _request, timeout in opener.calls] == [10.0, 10.0, 10.0]
    assert all(request.data is None for request, _timeout in opener.calls)


def test_the_check_holds_for_prev_and_for_an_empty_plan_with_no_request(listener, tmp_path):
    assert _actions(tmp_path, listener.base, _plan(("coder", MISSING))).routes_answer(PREV) is True
    assert _actions(tmp_path, listener.base, RoutePlan((), ())).routes_answer(NEW) is True
    assert _actions(tmp_path, "", RoutePlan((), ())).routes_answer(NEW) is True
    # A plan that only takes entries away adds none.
    removing = RoutePlan((RouteChange("coder", (), (HELD,)),), ())
    assert _actions(tmp_path, "", removing).routes_answer(NEW) is True

    assert listener.seen == []


# Answers the real listener never gives, from a plain loopback server.


@contextlib.contextmanager
def _answering(status: int, body: bytes = b"", headers=()):
    """A loopback server giving every request the same answer; ``paths`` gets each path asked."""
    paths: list[str] = []

    class Answer(http.server.BaseHTTPRequestHandler):
        def _answer(self):
            paths.append(self.path)
            self.send_response(status)
            for name, value in headers:
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_GET = do_POST = _answer

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Answer)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield SimpleNamespace(base=f"http://127.0.0.1:{server.server_address[1]}", paths=paths)
    finally:
        server.shutdown()
        server.server_close()


def _json(data) -> bytes:
    return json.dumps(data, ensure_ascii=False).encode("utf-8")


@pytest.mark.parametrize(
    ("status", "body", "verdict"),
    [
        (404, _json({"error": "Kein Lauf ☃ \x00 gefunden"}), ""),  # multibyte and NUL text: live
        (404, _json({"error": {"message": "Run not found"}}), ""),
        (403, _json({"error": {"code": "route_not_allowed", "message": "☃\x00"}}), "entry missing"),
        (404, _json({"error": "Unknown or unconfigured profile"}), "role not served by the gateway"),
        (404, b"", "route not registered by NEW"),  # empty: no JSON
        (404, b"\xff\xfe\x00 not json", "route not registered by NEW"),
        (404, b"404: Not Found", "route not registered by NEW"),
        (404, _json({"detail": "no error member"}), "did not answer"),
        (404, _json(["error"]), "did not answer"),
        (403, _json({"error": {"code": "owner_authority_required"}}), "did not answer"),
        (403, b"Forbidden", "did not answer"),
        (500, b"", "did not answer"),
        (204, b"", "did not answer"),
    ],
    ids=[
        "404-json-multibyte-nul", "404-json-object", "403-route-not-allowed", "404-profile",
        "404-empty", "404-bytes", "404-text", "404-json-no-error", "404-json-list", "403-other-code",
        "403-text", "500", "204",
    ],
)
def test_each_answer_shape_reads_as_the_verdict_table_says(tmp_path, status, body, verdict):
    with _answering(status, body) as server:
        actions = _actions(tmp_path, server.base, _plan(("coder", HELD)))
        if not verdict:
            assert actions.routes_answer(NEW) is True
        else:
            error = _not_proven(actions)
            assert (error.verdict, error.status) == (verdict, status)
            assert "\x00" not in str(error) and "☃" not in str(error)
    assert server.paths == [f"/p/coder/v1/runs/{ZEROS}"]


def test_a_redirect_is_not_followed_and_did_not_answer(tmp_path):
    with _answering(307, headers=[("Location", "/v1/health")]) as server:
        error = _not_proven(_actions(tmp_path, server.base, _plan(("coder", HELD))))

    assert (error.verdict, error.status) == ("did not answer", 307)
    assert server.paths == [f"/p/coder/v1/runs/{ZEROS}"]  # the other page was never asked


@contextlib.contextmanager
def _silent(close: bool):
    """A loopback socket that takes each connection and never answers, or closes it at once."""
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(8)
    taken: list[socket.socket] = []

    def take():
        with contextlib.suppress(OSError):
            while True:
                connection, _ = server.accept()
                if close:
                    connection.close()
                else:
                    taken.append(connection)

    threading.Thread(target=take, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.getsockname()[1]}"
    finally:
        server.close()
        for connection in taken:
            connection.close()


def test_an_answer_that_never_comes_did_not_answer_at_the_time_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(release_host_actions, "READBACK_TIMEOUT_SECONDS", 0.5)
    with _silent(close=False) as base:
        error = _not_proven(_actions(tmp_path, base, _plan(("coder", HELD))))

    assert (error.verdict, error.status) == ("did not answer", "timeout")


def test_a_connection_closed_without_an_answer_did_not_answer(tmp_path):
    with _silent(close=True) as base:
        error = _not_proven(_actions(tmp_path, base, _plan(("coder", HELD))))

    assert (error.verdict, error.status) == ("did not answer", "no answer")


# K6: nothing is imported after the units stop.

ROUTES_CHILD = """\
import json, sys
from hermes_cli.release_host_actions import ReleaseHostActions
from hermes_cli.release_routes import RouteChange, RoutePlan
from hermes_cli.release_runner import RouteNotProven

base, closed, top = sys.argv[1], sys.argv[2], sys.argv[3]
actions = ReleaseHostActions(
    checkout=top + "/checkout", root_home=top + "/home", units={}, snapshot_root=top + "/snapshots",
    health_url="", workspace_container="stand-in-workspace",
)
actions.config_snapshot = "new"
answers = []
before = set(sys.modules)  # where the release stops its first unit
for address, role, route in (
    (base, "coder", "GET /v1/runs/{run_id}"), (base, "coder", "GET /v1/models"),
    (base, "nobody", "GET /v1/models"), (base, "coder", "GET /v1/route-proof/{ref}/never"),
    (closed, "coder", "GET /v1/models"),
):
    actions.listener_base = address
    actions.planned_routes = RoutePlan((RouteChange(role, (route,), ()),), ())
    try:
        answers.append(actions.routes_answer("new"))
    except RouteNotProven as error:
        answers.append(error.verdict)
print(json.dumps({"answers": answers, "imported": sorted(set(sys.modules) - before)}))
"""


@pytest.mark.linux_only
def test_the_routes_check_imports_nothing_when_it_runs(listener, tmp_path):
    """A fresh interpreter loads the actions, notes its modules, then asks the real listener for
    each kind of answer: what differs afterwards is what the check imported while it ran."""
    child = subprocess.run(
        [sys.executable, "-c", ROUTES_CHILD, listener.base, _closed_address(), str(tmp_path)],
        capture_output=True, text=True, cwd=Path(__file__).resolve().parents[2], timeout=240,
    )

    assert child.returncode == 0, child.stderr
    assert json.loads(child.stdout) == {
        "answers": [
            True, "entry missing", "role not served by the gateway", "route not registered by NEW",
            "did not answer",
        ],
        "imported": [],
    }


# The release: where it asks the check, where it reads the address, how it goes back.


@pytest.fixture
def served(root, monkeypatch):  # noqa: F811
    """The listener, serving from the release's own root home: its config.yaml names its port."""
    with _serving(root, monkeypatch) as listening:
        yield listening


@dataclass
class ProvedHost(RoutedHost):
    """RoutedHost whose routes readback is the real one: real actions, given the plan and the
    listener address the release set on its host, ask the real listener. ``base_at_stop`` is the
    address the host held at its first unit stop."""

    actions: ReleaseHostActions | None = None
    base_at_stop: object = None

    def stop_units(self, units):
        if self.modules_at_stop is None:
            self.base_at_stop = vars(self).get("listener_base")
        super().stop_units(units)

    def routes_answer(self, version):
        self.actions.planned_routes = self.planned_routes
        self.actions.listener_base = self.listener_base
        return self.actions.routes_answer(version)


def _readbacks(out: str) -> list[str]:
    return [line for line in out.splitlines() if line.startswith("Readback ")]


def test_a_release_whose_route_never_proves_itself_goes_back_after_12_reads_5_seconds_apart(
    served, root, tmp_path, monkeypatch, capsys, sent  # noqa: F811
):
    batch_id = _accepted(1)["batch_id"]
    host = ProvedHost(plan=_plan(("coder", MISSING)), actions=_actions(tmp_path, "", RoutePlan((), ())))

    assert _run(monkeypatch, host) == release_cmd.release_unit.RESTORED_EXIT_STATUS

    assert host.base_at_stop == served.base  # read by the watch's rule, before the units stopped
    assert [request.path for request in served.seen] == ["/p/coder/v1/models"] * 12
    assert host.clock[-11:] == [release_runner.READBACK_INTERVAL_SECONDS] * 11
    assert _batches()[0]["outcome"] == "restored"
    first, last = _readbacks(capsys.readouterr().out)
    assert first.startswith(f"Readback 1 of 2, expecting {NEW}: failed (")
    assert first.endswith(", environment held, routes failed with RouteNotProven).")
    assert last.startswith(f"Readback 2 of 2, expecting {PREV}: held (") and "routes" not in last
    line = f"The route {MISSING} did not answer for role coder after the release: entry missing (403)."
    assert sent == [
        f"Release {batch_id} {release_cmd._OUTCOMES['restored']}.", f"{line} Nothing was changed.",
    ]
    for text in (str(root), str(tmp_path), "/p/", ZEROS, "127.0.0.1", KEY, CODER_KEY, "API_SERVER"):
        assert text not in sent[1]


def test_a_release_whose_routes_answer_is_released_and_tells_no_route_failure(
    served, tmp_path, monkeypatch, capsys, sent  # noqa: F811
):
    batch_id = _accepted(1)["batch_id"]
    host = ProvedHost(
        plan=_plan(("coder", HELD), ("default", MISSING)), actions=_actions(tmp_path, "", RoutePlan((), ()))
    )

    assert _run(monkeypatch, host) == 0

    # Read back after the forward move and after the closing start: each asks every route once.
    assert [request.path for request in served.seen] == [
        f"/p/coder/v1/runs/{ZEROS}", "/p/default/v1/models",
    ] * 2
    assert all("authorization" not in request.headers for request in served.seen)
    readbacks = _readbacks(capsys.readouterr().out)
    assert len(readbacks) == 2
    for number, readback in enumerate(readbacks, 1):
        assert readback.startswith(f"Readback {number} of 2, expecting {NEW}: held (")
        assert readback.endswith(", environment held, routes held).")
    assert sent[0] == f"Release {batch_id} {release_cmd._OUTCOMES['released']}."
    assert not any("did not answer" in line for line in sent)


@pytest.mark.parametrize("tier", [1, 2])
def test_the_check_is_asked_of_new_with_a_plan_that_adds_an_entry_and_of_no_other_readback(
    root, monkeypatch, capsys, tier  # noqa: F811
):
    _accepted(tier)
    host = RoutedHost(plan=_plan(("coder", HELD)))

    assert _run(monkeypatch, host) == 0

    for line in _readbacks(capsys.readouterr().out):
        assert line.endswith("routes held).") == (f"expecting {NEW}:" in line), line


def test_a_release_with_an_empty_plan_asks_no_routes_check(root, monkeypatch, capsys):  # noqa: F811
    _accepted(2)
    host = RoutedHost()

    assert _run(monkeypatch, host) == 0

    out = capsys.readouterr().out
    assert _readbacks(out) and "routes" not in out


def test_a_restored_release_reads_prev_back_without_the_routes_check(
    root, monkeypatch, capsys, sent  # noqa: F811
):
    """NEW fails another check (its health); the routes check holds, so no route line."""
    batch_id = _accepted(1)["batch_id"]
    host = RoutedHost(plan=_plan(("coder", HELD)), unhealthy={NEW})

    assert _run(monkeypatch, host) == release_cmd.release_unit.RESTORED_EXIT_STATUS

    first, last = _readbacks(capsys.readouterr().out)
    assert first.endswith("routes held).") and "routes" not in last
    assert sent == [f"Release {batch_id} {release_cmd._OUTCOMES['restored']}."]


# Each shape of the listener's settings the watch's rule finds unknown, with the reason it names.
UNKNOWN_LISTENERS = {
    "environment": (None, "API_SERVER_PORT in this job's environment"),
    "top-level section": (
        {"api_server": {"port": 8642}}, "a top-level api_server section in the root config.yaml",
    ),
    "negative port": (
        {"gateway": {"api_server": {"port": -1}}}, "the port -1, not an integer from 1 to 65535",
    ),
    "zero port": ({"gateway": {"api_server": {"port": 0}}}, "the port 0, not an integer from 1 to 65535"),
    "NUL in the port": (
        {"gateway": {"api_server": {"port": "86\x0042"}}},
        "the port '86\\x0042', not an integer from 1 to 65535",
    ),
    "multibyte host": ({"gateway": {"api_server": {"host": "lócalhost"}}}, "the host 'lócalhost'"),
}


@pytest.mark.parametrize("shape", list(UNKNOWN_LISTENERS))
def test_an_unknown_listener_with_a_plan_refuses_before_the_cutover(
    root, monkeypatch, capsys, sent, shape  # noqa: F811
):
    """The watch's own rule finds the address unknown: nothing stops, nothing is paused."""
    section, reason = UNKNOWN_LISTENERS[shape]
    if section is None:
        monkeypatch.setenv("API_SERVER_PORT", "8642")
    else:
        config = root / "config.yaml"
        config.write_text(config.read_text() + yaml.safe_dump(section), encoding="utf-8")
    batch_id = _accepted(1)["batch_id"]
    host = RoutedHost(plan=_plan(("coder", HELD)))

    assert _run(monkeypatch, host) == 1

    out = capsys.readouterr().out.splitlines()
    assert f"Refused: a step before the cutover failed (ListenerUnknown: {reason})." in out
    assert host.journal == BEFORE_PAUSE + [SNAPSHOT_READ, "outcome refused"]
    assert (host.stops, host.results, host.written, _sentinel()) == (0, [], [], None)
    assert sent == [f"Release {batch_id} {release_cmd._OUTCOMES['refused']}."]


def test_an_unknown_listener_with_an_empty_plan_releases_as_before(
    root, monkeypatch, capsys, sent  # noqa: F811
):
    monkeypatch.setenv("API_SERVER_PORT", "8642")
    batch_id = _accepted(1)["batch_id"]
    host = RoutedHost()

    assert _run(monkeypatch, host) == 0

    assert "listener_base" not in vars(host) and "routes" not in capsys.readouterr().out
    assert sent == [f"Release {batch_id} {release_cmd._OUTCOMES['released']}."]


def test_a_listener_read_that_raises_otherwise_refuses_before_the_cutover(
    root, monkeypatch, capsys, sent  # noqa: F811
):
    from hermes_cli import owner_write_watch

    def unreadable():
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(owner_write_watch, "_listener_base", unreadable)
    _accepted(1)
    host = RoutedHost(plan=_plan(("coder", HELD)))

    assert _run(monkeypatch, host) == 1

    out = capsys.readouterr().out.splitlines()
    assert "Refused: a step before the cutover failed (PermissionError: [Errno 13] Permission denied)." in out
    assert (host.stops, host.results, _sentinel()) == (0, [], None)


# The owner line, from the readbacks the release kept.


@pytest.mark.parametrize(
    ("verdict", "status"),
    [
        ("entry missing", 403), ("role not served by the gateway", 404),
        ("route not registered by NEW", 404), ("did not answer", 503), ("did not answer", "timeout"),
    ],
)
def test_the_owner_line_names_the_route_the_role_and_the_verdict_and_no_path_or_key(verdict, status):
    error = release_runner.RouteNotProven(CHOOSE, "raphael-planner", verdict, status)
    failed = Readback(NEW, {"R1": True, "routes": False}, {"routes": f"RouteNotProven: {error}"})
    held = Readback(PREV, {"R1": True})

    line = release_runner.route_not_proven((failed, held))

    assert line == _sentence(CHOOSE, "raphael-planner", verdict, status)
    assert line.partition(": ")[2] == f"{verdict} ({status})."


def test_a_routes_error_that_is_not_route_not_proven_gives_no_owner_line():
    """A read that raised anything else, whose message may name a path or a key, is not told."""
    other = Readback(NEW, {"routes": False}, {"routes": "PermissionError: /home/raphael/.hermes/.env"})

    assert release_runner.route_not_proven((other,)) == ""
    assert release_runner.route_not_proven(()) == ""
    assert release_runner.route_not_proven((Readback(NEW, {"R1": False}, {"R1": "OSError: x"}),)) == ""


# The recovery: it reads the address too, before any unit stops; unknown, NEW is not kept.


class ProvedRecovery(recovering.PlanRouteHost):
    """PlanRouteHost whose routes readback is that of its real actions, at the address the
    recovery set on it (none when the recovery could not read one)."""

    def routes_answer(self, version):
        self.actions.listener_base = vars(self).get("listener_base", "")
        return self.actions.routes_answer(version)


@pytest.fixture
def recovery_root(tmp_path, monkeypatch):
    """The root Hermes home as test_release_recover's ``root`` sets it up."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "config.yaml").write_text(yaml.safe_dump({"release": recovering.SETTINGS}))
    return home


@pytest.mark.linux_only
def test_a_recovery_that_cannot_read_the_listener_address_does_not_keep_new(
    recovery_root, monkeypatch, capsys, sent  # noqa: F811
):
    monkeypatch.setattr(release_runner, "_wait", lambda seconds: None)
    monkeypatch.setenv("API_SERVER_PORT", "8642")
    batch_id = recovering._stopped_midway()
    reader, actions = recovering._route_files(recovery_root, monkeypatch, "all")
    host = ProvedRecovery(reader, actions, snapshot=recovering.BOTH, live=recovering.HALF)

    code = recovering._command(monkeypatch, host, "recover", str(batch_id))

    assert code == release_cmd.release_unit.RESTORED_EXIT_STATUS
    assert "listener_base" not in vars(host) and actions.planned_routes == recovering.BOTH
    out = capsys.readouterr().out
    assert (
        "The local listener's address is unknown"
        " (ListenerUnknown: API_SERVER_PORT in this job's environment)."
    ) in out.splitlines()
    first, last = _readbacks(out)
    assert first.endswith("routes failed with RouteNotProven).") and "routes" not in last
    assert recovering._batch(batch_id)["outcome"] == "restored"
    assert not any("did not answer" in line for line in sent)  # the release's line alone tells it


def test_the_address_comes_from_the_record_the_previous_version_stored(
    served, root, tmp_path, monkeypatch, sent  # noqa: F811
):
    """With no port in config.yaml, the watch's rule reads gateway.json, the legacy record."""
    config = root / "config.yaml"
    data = yaml.safe_load(config.read_text(encoding="utf-8"))
    port = data["gateway"]["api_server"].pop("port")
    config.write_text(yaml.safe_dump(data), encoding="utf-8")
    (root / "gateway.json").write_text(
        json.dumps({"platforms": {"api_server": {"extra": {"port": port}}}}), encoding="utf-8"
    )
    _accepted(1)
    host = ProvedHost(plan=_plan(("coder", HELD)), actions=_actions(tmp_path, "", RoutePlan((), ())))

    assert _run(monkeypatch, host) == 0

    assert host.base_at_stop == served.base
    assert [request.path for request in served.seen] == [f"/p/coder/v1/runs/{ZEROS}"] * 2


@pytest.mark.parametrize("how", list(CAUSES))
def test_a_route_failure_line_whose_send_fails_changes_nothing_else_and_names_its_cause(
    root, monkeypatch, capsys, sent, how  # noqa: F811
):
    """The outcome line and the route line each fail to send: the release is restored as it was."""
    batch_id, told = _accepted(1)["batch_id"], []
    monkeypatch.setattr(release_cmd, "_tell_owner", sent.real)
    _send_fails(monkeypatch, how, told)
    host = RoutedHost(plan=_plan(("coder", MISSING)))

    def routes_answer(version):
        raise release_runner.RouteNotProven(MISSING, "coder", "entry missing", 403)

    host.routes_answer = routes_answer
    code = _run(monkeypatch, host)

    shown = capsys.readouterr()
    assert (code, _batches()[0]["outcome"]) == (
        release_cmd.release_unit.RESTORED_EXIT_STATUS, "restored",
    )
    assert told == [
        f"Release {batch_id} {release_cmd._OUTCOMES['restored']}.",
        f"{_sentence(MISSING, 'coder', 'entry missing', 403)} Nothing was changed.",
    ]
    lines = [line for line in shown.out.splitlines() if all(part in line for part in CAUSES[how])]
    assert len(lines) == 2 and SECRET not in shown.out + shown.err
