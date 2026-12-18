"""Hourly check of the owner write routes: plan section (e), tests 1 to 9, the owner notes'
regression tests for the four review findings of round 1 and the two of round 2, round 4's
regression tests for own executions that share a claimed_at across a page boundary, and round 5's
tests of the owner rule for the listener address.

Tests 1 to 9 fake the listener, the page check, the clock and the delivery record. The regression
tests use a real HTTP server on 127.0.0.1 and the real execution and delivery stores in the test's
temporary HERMES_HOME: nothing here reaches another host or a production service.
"""

import asyncio
import http.server
import json
import logging
import os
import signal
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from contextlib import closing, contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest

from hermes_cli import kanban_db, kanban_delivery, kanban_delivery_github as github, owner_write_watch as watch
from hermes_constants import get_hermes_home

START = datetime(2026, 10, 5, 9, 0, tzinfo=timezone.utc)
HOUR = timedelta(hours=1)
REFUSALS = (
    (401, "gateway_auth_failed"),
    (403, "route_not_allowed"),
    (404, "owner_workspace_not_enabled"),
    (503, "owner_workspace_unavailable"),
)


def envelope(code, message="Request refused"):
    return {"error": {"message": message, "type": "invalid_request_error", "param": None, "code": code}}


def healthy(probe):
    return probe.status, envelope(probe.code, probe.message or "Not found")


def every_probe():
    return [probe for table in watch.PROBES.values() for probe in table]


def decisions_probe():
    return next(probe for probe in watch.PROBES["default"] if "/decisions/" in probe.path)


def runs_probe():
    return next(probe for probe in watch.PROBES["default"] if probe.path.endswith("/v1/runs"))


def release_probes():
    return [probe for probe in watch.PROBES["default"] if "/owner-workspace/release/" in probe.path]


def repository_probes():
    return [probe for probe in watch.PROBES["default"] if probe.path.endswith(("/repository/check", "/repository/connect"))]


@pytest.fixture(autouse=True)
def no_real_wait(monkeypatch):
    monkeypatch.setattr(watch, "time", SimpleNamespace(monotonic=time.monotonic, sleep=lambda seconds: None))


class Host:
    """One profile's hourly job with a fake listener, page check, clock and delivery record."""

    def __init__(self, tmp_path, profile="default"):
        self.profile = profile
        self.page_check = tmp_path / "page-check.sh"
        self.page_check.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        self.answers = {probe.name: healthy(probe) for probe in watch.PROBES[profile]}
        self.requests = []
        self.page = watch.PASS
        self.delivery = "delivered"
        self.key = "k" * 40
        self.clock = START

    def send(self, method, url, body, key):
        self.requests.append((method, url, body, key))
        for probe in watch.PROBES[self.profile]:
            if probe.method == method and url.endswith(probe.path) and body == probe.body:
                return self.answers[probe.name]
        raise AssertionError(f"request outside the probe table: {method} {url}")

    def route_policy(self, method, path):
        for signal in watch.SIGNALS:
            if (signal.method, signal.path) == (method, path):
                return SimpleNamespace(method=method, path=path, required_scope=signal.scope)
        return None

    def refuse(self, probe, status, code):
        self.answers[probe.name] = (status, envelope(code))

    def heal(self, probe):
        self.answers[probe.name] = healthy(probe)

    def run(self, **overrides):
        options = dict(
            profile=self.profile,
            base="http://listener.test",
            send=self.send,
            run_page_check=lambda path: self.page,
            read_key=lambda: self.key,
            delivery_state=lambda announced: self.delivery,
            route_policy=self.route_policy,
            now=lambda: self.clock,
        )
        options.update(overrides)
        outcome = watch.run(str(self.page_check), **options)
        self.clock += HOUR
        return outcome


def messages(outcomes):
    return [outcome.text for outcome in outcomes if outcome.text]


def test_default_profile_probes_the_three_release_routes():
    """The default profile's table holds one probe for each owner release write route, with the
    exact path under /p/default, the body {} and the healthy answer 400 invalid_argument."""
    probes = release_probes()
    assert [(probe.method, probe.path, probe.body, probe.status, probe.code) for probe in probes] == [
        ("POST", f"/p/default/v1/owner-workspace/release/0/{action}", {}, 400, "invalid_argument")
        for action in ("accept", "defer", "start")
    ]
    assert all(probe.message is None and probe.label for probe in probes)
    assert len({probe.name for probe in watch.PROBES["default"]}) == len(watch.PROBES["default"])


def test_default_profile_probes_the_two_repository_routes():
    """The default profile's table holds one probe for each owner repository write route, check and
    connect, with the exact path under /p/default, the body {} and the healthy answer 400 invalid_argument."""
    probes = repository_probes()
    assert [(probe.method, probe.path, probe.body, probe.status, probe.code) for probe in probes] == [
        ("POST", f"/p/default/v1/owner-workspace/projects/0/repository/{action}", {}, 400, "invalid_argument")
        for action in ("check", "connect")
    ]
    assert all(probe.message is None and probe.label for probe in probes)
    assert len({probe.name for probe in watch.PROBES["default"]}) == len(watch.PROBES["default"])


def test_default_profile_probes_the_input_upload_route():
    """The default profile's table holds one probe for the owner upload route of a card that waits for a
    file, with the exact path under /p/default, no payload at all (None) and the healthy answer 404
    decision_not_found. The Decisions probe is still the first probe on a decisions path."""
    probes = [probe for probe in watch.PROBES["default"] if "/inputs/" in probe.path]
    assert [(probe.method, probe.path, probe.body, probe.status, probe.code) for probe in probes] == [
        ("POST", f"/p/default/v1/owner-workspace/decisions/decision_{'0' * 32}/inputs/1", None, 404,
         "decision_not_found"),
    ]
    assert all(probe.message is None and probe.label for probe in probes)
    assert decisions_probe().name == "decisions"
    assert len({probe.name for probe in watch.PROBES["default"]}) == len(watch.PROBES["default"])


@pytest.mark.asyncio
async def test_the_input_upload_probe_gets_its_healthy_refusal_from_the_real_route(monkeypatch):
    """Sent by the check's own sender to the real upload route under /p/default, on a loopback server
    in this test's home with the owner workspace switched on, the probe's empty body gets 404
    decision_not_found with the route's own sentence, and the probe passes."""
    from aiohttp import web
    from aiohttp.test_utils import TestServer

    from gateway.config import PlatformConfig
    from gateway.platforms.api_server import APIServerAdapter

    [probe] = [probe for probe in watch.PROBES["default"] if "/inputs/" in probe.path]
    key = "probe-inputs-" + "4b7d19e2" * 4
    # gateway.run pins its config home at import; read this test's home instead.
    monkeypatch.setattr("gateway.run._hermes_home", get_hermes_home())
    (get_hermes_home() / "config.yaml").write_text(
        json.dumps({"gateway": {"api_server": {"owner_workspace": {"enabled": True}}}}), encoding="utf-8")
    adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={"key": key}))
    app = web.Application()
    for method, path, handler in adapter._http_route_table():
        if "/inputs/" in path:
            app.router.add_route(method, f"/p/{{profile}}{path}", handler)
    async with TestServer(app, host="127.0.0.1") as server:
        status, payload = await asyncio.to_thread(
            watch._http_send, probe.method, str(server.make_url(probe.path)), probe.body, key)

    assert (status, payload["error"]["code"]) == (404, "decision_not_found")
    assert payload["error"]["message"] == "This request is no longer waiting for a file."
    assert watch.classify(probe, status, payload) == watch.PASS


@pytest.mark.asyncio
async def test_the_input_upload_probe_puts_a_truly_empty_body_on_the_wire(monkeypatch):
    """A loopback relay records the bytes the check's own sender puts on the wire on their way to the real
    upload route: the upload probe sends an empty body (b''), with no JSON content type, and still gets
    404 decision_not_found; a probe with a JSON body still sends that JSON."""
    from aiohttp import web
    from aiohttp.test_utils import TestServer

    from gateway.config import PlatformConfig
    from gateway.platforms.api_server import APIServerAdapter

    [probe] = [probe for probe in watch.PROBES["default"] if "/inputs/" in probe.path]
    json_probe = next(probe for probe in watch.PROBES["default"] if probe.name == "repository_check")
    key = "probe-inputs-" + "6c2e8f05" * 4
    monkeypatch.setattr("gateway.run._hermes_home", get_hermes_home())
    (get_hermes_home() / "config.yaml").write_text(
        json.dumps({"gateway": {"api_server": {"owner_workspace": {"enabled": True}}}}), encoding="utf-8")
    adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={"key": key}))
    app = web.Application()
    for method, path, handler in adapter._http_route_table():
        if path.endswith(("/inputs/{n}", "/repository/check")):
            app.router.add_route(method, f"/p/{{profile}}{path}", handler)
    requests = []

    async def relay(reader, writer):
        """Pass one connection through to the route, keeping every byte the sender wrote."""
        upstream_reader, upstream_writer = await asyncio.open_connection("127.0.0.1", server.port)
        sent = bytearray()
        requests.append(sent)

        async def pump(source, sink, kept=None):
            while chunk := await source.read(65536):
                if kept is not None:
                    kept.extend(chunk)
                sink.write(chunk)
                await sink.drain()
            sink.close()

        await asyncio.gather(pump(reader, upstream_writer, sent), pump(upstream_reader, writer))

    async with TestServer(app, host="127.0.0.1") as server:
        wire = await asyncio.start_server(relay, "127.0.0.1", 0)
        base = f"http://127.0.0.1:{wire.sockets[0].getsockname()[1]}"
        async with wire:
            answers = [
                await asyncio.to_thread(watch._http_send, sent.method, base + sent.path, sent.body, key)
                for sent in (probe, json_probe)
            ]

    def split(request):
        head, _, body = bytes(request).partition(b"\r\n\r\n")
        return {line.split(b":", 1)[0].strip().lower(): line.split(b":", 1)[1].strip()
                for line in head.split(b"\r\n")[1:]}, body

    (headers, body), (json_headers, json_body) = (split(request) for request in requests)
    assert body == b""
    assert headers.get(b"content-length", b"0") == b"0" and b"content-type" not in headers
    status, payload = answers[0]
    assert (status, payload["error"]["code"]) == (404, "decision_not_found")
    assert watch.classify(probe, status, payload) == watch.PASS
    assert json.loads(json_body) == json_probe.body == {}
    assert json_headers[b"content-type"] == b"application/json"
    # Every other probe keeps its JSON body.
    assert [other.name for table in watch.PROBES.values() for other in table if not isinstance(other.body, dict)] == [
        "input_upload",
    ]


@pytest.mark.parametrize("status,code", REFUSALS)
def test_1_a_refusal_on_any_probed_route_counts_as_a_failure(status, code):
    """A refusal on any probed route counts as a failure: 401 gateway_auth_failed, 403
    route_not_allowed, 404 owner_workspace_not_enabled and 503 all fail; only the exact
    healthy status and code passes."""
    for probe in every_probe():
        assert watch.classify(probe, status, envelope(code)) == watch.FAIL, probe.name
        assert watch.classify(probe, status, None) == watch.FAIL, probe.name
        assert watch.classify(probe, *healthy(probe)) == watch.PASS, probe.name
        assert watch.classify(probe, probe.status, envelope("another_code")) == watch.FAIL, probe.name
        other_status = probe.status + 1
        assert watch.classify(probe, other_status, healthy(probe)[1]) == watch.FAIL, probe.name


@pytest.mark.parametrize("status,code", REFUSALS)
def test_1_a_refused_probe_fails_the_run(tmp_path, status, code):
    """A refusal on any probed route counts as a failure: 401 gateway_auth_failed, 403
    route_not_allowed, 404 owner_workspace_not_enabled and 503 all fail; only the exact
    healthy status and code passes."""
    for profile, table in watch.PROBES.items():
        for probe in table:
            host = Host(tmp_path, profile=profile)
            host.refuse(probe, status, code)
            outcome = host.run()
            assert outcome.code == 0
            assert outcome.kind == "alert", probe.name
            assert probe.label in outcome.text
            watch.state_path().unlink(missing_ok=True)


def test_2_a_404_with_any_other_code_is_a_failure(tmp_path):
    """A 404 with any other code is a failure (the switched-off Decisions case)."""
    for probe in every_probe():
        if probe.status != 404:
            continue
        for code in ("owner_workspace_not_enabled", "not_found", "", None):
            assert watch.classify(probe, 404, envelope(code)) == watch.FAIL, (probe.name, code)
        assert watch.classify(probe, 404, None) == watch.FAIL, probe.name

    host = Host(tmp_path)
    decisions = decisions_probe()
    host.refuse(decisions, 404, "owner_workspace_not_enabled")
    outcome = host.run()
    assert outcome.code == 0
    assert outcome.kind == "alert"
    assert decisions.label in outcome.text


def test_3_a_lasting_failure_alerts_once(tmp_path):
    """A lasting failure alerts once: three failing runs give one message."""
    host = Host(tmp_path)
    host.run()
    decisions = decisions_probe()
    host.refuse(decisions, 403, "route_not_allowed")
    outcomes = [host.run() for _ in range(3)]
    assert [outcome.code for outcome in outcomes] == [0, 0, 0]
    sent = messages(outcomes)
    assert len(sent) == 1
    assert decisions.label in sent[0]


def test_4_recovery_alerts_once(tmp_path):
    """Recovery alerts once: failing, then ok, then ok gives one recovery message with the
    outage length."""
    host = Host(tmp_path)
    decisions = decisions_probe()
    host.refuse(decisions, 403, "route_not_allowed")
    failing = host.run()
    host.heal(decisions)
    after = [host.run(), host.run()]
    assert failing.kind == "alert"
    sent = messages(after)
    assert len(sent) == 1
    assert after[0].kind == "recovery"
    assert watch.format_duration(HOUR) in sent[0]


def test_5_a_change_in_the_failing_set_gives_one_update(tmp_path):
    """A change in the failing set gives one update, or none (owner decision 1)."""
    host = Host(tmp_path)
    decisions, runs = decisions_probe(), runs_probe()
    host.refuse(decisions, 403, "route_not_allowed")
    alert = host.run()
    host.refuse(runs, 403, "route_not_allowed")
    after = [host.run(), host.run()]
    assert alert.kind == "alert"
    sent = messages(after)
    assert len(sent) == 1
    assert after[0].kind == "update"
    assert runs.label in sent[0]


def test_6_a_restart_with_the_same_state_file_sends_nothing(tmp_path):
    """A restart with the same state file sends nothing for an unchanged failure."""
    before = Host(tmp_path)
    before.refuse(decisions_probe(), 403, "route_not_allowed")
    assert before.run().kind == "alert"

    after = Host(tmp_path)
    after.clock = before.clock
    after.refuse(decisions_probe(), 403, "route_not_allowed")
    outcome = after.run()
    assert outcome.code == 0
    assert outcome.text == ""


def test_7_a_missed_hour_adds_one_line_once(tmp_path):
    """A missed hour: a stored last run older than two hours adds one line, once."""
    host = Host(tmp_path)
    last_run = host.clock
    host.run()
    host.clock = last_run + timedelta(hours=3)
    resumed_at = host.clock
    resumed = host.run()
    following = host.run()
    lines = resumed.text.splitlines()
    assert resumed.code == 0
    assert len(lines) == 1
    assert watch.format_time(last_run) in lines[0]
    assert watch.format_time(resumed_at) in lines[0]
    assert following.text == ""


def test_8_a_missing_key_exits_non_zero_and_sends_no_probe(tmp_path):
    """A missing key or an unreadable state file exits non-zero, and no probe is sent without
    a key."""
    host = Host(tmp_path)
    outcome = host.run(read_key=lambda: None)
    assert outcome.code != 0
    assert host.requests == []


def test_8_the_key_is_read_from_the_jobs_own_profile_only(tmp_path, monkeypatch):
    """A missing key or an unreadable state file exits non-zero, and no probe is sent without
    a key."""
    monkeypatch.setenv("API_SERVER_KEY", "e" * 40)
    host = Host(tmp_path)
    outcome = host.run(read_key=None)
    assert outcome.code != 0
    assert host.requests == []

    (get_hermes_home() / ".env").write_text("API_SERVER_KEY=" + "p" * 40 + "\n", encoding="utf-8")
    outcome = host.run(read_key=None)
    assert outcome.code == 0
    assert host.requests
    assert {request[3] for request in host.requests} == {"p" * 40}


def test_8_an_unreadable_state_file_exits_non_zero(tmp_path):
    """A missing key or an unreadable state file exits non-zero, and no probe is sent without
    a key."""
    host = Host(tmp_path)
    host.run()
    sent_before = len(host.requests)
    watch.state_path().write_text("{not json", encoding="utf-8")
    outcome = host.run()
    assert outcome.code != 0
    assert len(host.requests) == sent_before
    assert watch.state_path().read_text(encoding="utf-8") == "{not json"


@pytest.mark.parametrize("delivery,printed_again", [("failed", True), ("unknown", False)])
def test_9_an_undelivered_alert(tmp_path, delivery, printed_again):
    """An undelivered alert: if the previous run's delivery is failed, the alert prints again;
    if unknown, it does not (owner decision 2)."""
    host = Host(tmp_path)
    host.run()
    host.refuse(decisions_probe(), 403, "route_not_allowed")
    alert = host.run()
    host.delivery = delivery
    again = host.run()
    assert alert.kind == "alert"
    assert again.code == 0
    assert again.text == (alert.text if printed_again else "")


# --- Owner note, round 1: regression tests for the four review findings ---------------------------

AUTOMATIONS_SCOPE = "cron.automations.manage"
WATCH_JOB = "a1b2c3d4e5f6"
OTHER_JOB = "f6e5d4c3b2a1"
MINUTE = timedelta(minutes=1)


def automations_signals():
    return [signal for signal in watch.SIGNALS if signal.group == "automations"]


def clear_history_probe():
    return next(probe for probe in watch.PROBES["raphael-planner"] if probe.name == "conversation_history")


def test_finding1_automations_write_calls_are_bound_from_the_automations_client():
    """Each write call of the owner app's Automations client is a wiring signal with the
    Automations key's scope: create, pause, resume and resend, plus the two reads it makes."""
    zeros = "0" * 32
    assert {(signal.method, signal.path, signal.scope) for signal in automations_signals()} == {
        ("GET", "/api/cron/jobs", AUTOMATIONS_SCOPE),
        ("GET", "/api/cron/executions", AUTOMATIONS_SCOPE),
        ("POST", "/api/cron/jobs", AUTOMATIONS_SCOPE),
        ("POST", "/api/cron/jobs/000000000000/pause", AUTOMATIONS_SCOPE),
        ("POST", "/api/cron/jobs/000000000000/resume", AUTOMATIONS_SCOPE),
        ("POST", f"/api/cron/executions/{zeros}/resend", AUTOMATIONS_SCOPE),
    }


def test_finding1_removed_automations_write_permissions_fail_and_unchanged_pass():
    """Removed Automations write permissions give a failure, and unchanged permissions pass:
    read from the route policy the deployed dashboard code registers, cron routes included."""
    asked = []

    def deployed(method, path):
        asked.append((method, path))
        return watch._deployed_route_policy(method, path)

    unchanged = {result.name: result for result in watch._wiring(deployed, lambda: START)}
    assert {name: result.outcome for name, result in unchanged.items()} == {
        "automations": watch.PASS, "connections": watch.PASS, "models": watch.PASS,
    }
    assert {(signal.method, signal.path) for signal in automations_signals()} <= set(asked)

    writes = [signal for signal in automations_signals() if signal.method == "POST"]
    assert len(writes) == 4
    for removed in writes:
        def without(method, path, removed=removed):
            if (method, path) == (removed.method, removed.path):
                return None
            return watch._deployed_route_policy(method, path)

        results = {result.name: result for result in watch._wiring(without, lambda: START)}
        assert results["automations"].outcome == watch.FAIL, removed.path
        assert f"{removed.method} {removed.path}" in results["automations"].detail
        assert results["connections"].outcome == results["models"].outcome == watch.PASS


def test_finding1_a_removed_automations_permission_alerts_without_an_automations_request(tmp_path):
    """The default profile's job alerts on a removed Automations write permission and sends no
    request to any Automations route: no machine-key write request, no key."""
    host = Host(tmp_path)
    assert host.run().kind == "active"
    removed = next(signal for signal in automations_signals() if signal.path.endswith("/resend"))

    def narrowed(method, path):
        if (method, path) == (removed.method, removed.path):
            return SimpleNamespace(method=method, path=path, required_scope="cron.automations.read")
        return host.route_policy(method, path)

    alert = host.run(route_policy=narrowed)
    assert alert.kind == "alert"
    assert "Automations permission wiring" in alert.text
    assert all("/api/" not in request[1] for request in host.requests)


def test_finding1_clear_history_is_probed_as_the_authority_close_call():
    """Clear history is not a DELETE: Start over calls POST .../authority with the action close
    (applyConversationAuthority, from closeConversation), probed with an unknown conversation."""
    probe = clear_history_probe()
    conversation = "raphael-owner-" + "0" * 32
    assert (probe.method, probe.path) == (
        "POST", f"/p/raphael-planner/v1/responses/conversations/{conversation}/authority")
    assert probe.body == {"action": "close"}
    assert (probe.status, probe.code, probe.message) == (400, None, "Invalid owner proposal authority request")
    assert "route 12" in probe.label
    assert all(probe.method != "DELETE" for probe in every_probe())


def test_finding1_clear_history_probe_is_refused_before_any_lookup():
    """The platform's own authority handler refuses the clear history probe at its shape check:
    the response store, where the lookup and the close would run, is never reached."""
    from gateway.platforms.api_server import APIServerAdapter

    class Unreachable:
        def __getattr__(self, name):
            raise AssertionError(f"lookup reached: {name}")

    probe = clear_history_probe()

    async def body():
        return dict(probe.body)

    adapter = SimpleNamespace(_check_auth=lambda request: None, _response_store=Unreachable(),
                              _run_statuses=Unreachable())
    request = SimpleNamespace(json=body, match_info={"conversation": probe.path.split("/")[6]})
    response = asyncio.run(APIServerAdapter._handle_owner_conversation_authority(adapter, request))
    assert watch.classify(probe, response.status, json.loads(response.text)) == watch.PASS


class Listener:
    """A real HTTP server on 127.0.0.1 that answers each probe of ``profile`` as a healthy route, or
    with the ``(status, payload)`` set for its name in ``refusals``."""

    def __init__(self, profile):
        self.requests = []
        self.refusals = {}
        table, seen, refusals = watch.PROBES[profile], self.requests, self.refusals

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"null")
                seen.append((self.command, self.path, self.headers.get("Authorization"), body))
                probe = next((p for p in table if (p.path, p.body) == (self.path, body)), None)
                status, payload = (refusals.get(probe.name) or healthy(probe)) if probe else (418, None)
                data = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def listener():
    servers = []

    def start(profile):
        servers.append(Listener(profile))
        return servers[-1]

    yield start
    for server in servers:
        server.close()


def root_profile(tmp_path, port):
    """A root profile whose own config sets the shared listener's port, with its own key."""
    root = tmp_path / "root"
    root.mkdir()
    (root / "config.yaml").write_text(
        f"gateway:\n  api_server:\n    enabled: true\n    port: {port}\n", encoding="utf-8")
    (root / ".env").write_text("API_SERVER_KEY=" + "r" * 40 + "\n", encoding="utf-8")
    return root


def assert_reached(server, profile, key):
    table = watch.PROBES[profile]
    assert sorted((m, p) for m, p, _, _ in server.requests) == sorted((pr.method, pr.path) for pr in table)
    assert all(path.startswith(f"/p/{profile}/") for _, path, _, _ in server.requests)
    assert {auth for _, _, auth, _ in server.requests} == {f"Bearer {key}"}


def test_finding2_the_planner_job_reaches_the_listener_only_the_root_profile_configures(
        tmp_path, monkeypatch, listener):
    """One listener serves every profile under /p/PROFILE/: with only the root profile configuring
    the port, the planner job reaches it with its own key and its exact /p/ prefix."""
    monkeypatch.delenv("API_SERVER_PORT", raising=False)
    server = listener("raphael-planner")
    planner = root_profile(tmp_path, server.port) / "profiles" / "raphael-planner"
    planner.mkdir(parents=True)
    (planner / ".env").write_text("API_SERVER_KEY=" + "p" * 40 + "\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(planner))

    outcome = Host(tmp_path, profile="raphael-planner").run(base=None, send=None, read_key=None)

    assert (outcome.code, outcome.kind) == (0, "active"), outcome.text
    assert_reached(server, "raphael-planner", "p" * 40)


def test_finding2_default_profile_control_on_the_same_listener(tmp_path, monkeypatch, listener):
    """The default profile's job reaches the same listener with the default profile's own key."""
    monkeypatch.delenv("API_SERVER_PORT", raising=False)
    server = listener("default")
    monkeypatch.setenv("HERMES_HOME", str(root_profile(tmp_path, server.port)))

    outcome = Host(tmp_path).run(base=None, send=None, read_key=None)

    assert (outcome.code, outcome.kind) == (0, "active"), outcome.text
    assert_reached(server, "default", "r" * 40)


def execution(monkeypatch, job_id, moment, *, finished=True):
    """One real execution of ``job_id`` claimed at ``moment``, a time or the claimed_at text stored as
    given; the current run is left unfinished."""
    from cron import executions

    stamp = SimpleNamespace(isoformat=lambda: moment) if isinstance(moment, str) else moment
    monkeypatch.setattr(executions, "_hermes_now", lambda: stamp)
    row = executions.create_execution(job_id, source="schedule")
    if finished:
        executions.finish_execution(row["id"], success=True)
    return row["id"]


def deliver(execution_id, job_id, text, *states):
    """A real delivery record of ``text`` for one execution, one Telegram chat per state."""
    from cron import delivery_record

    with delivery_record.recording(execution_id, job_id):
        recorder = delivery_record.active_recorder()
        chats = [{"platform": "telegram", "chat_id": f"-10010000000{n}"} for n in range(len(states))]
        recorder.begin(text, [], chats)
        for state in states:
            recorder.next_target()
            if state == "failed":
                recorder.note_failed("platform_refused")
            elif state == "delivered":
                recorder.note_sent(True)
            else:
                recorder.note_unknown("timeout")


def watch_alert(tmp_path, monkeypatch):
    """The watch job's runs up to its alert; returns the host, the alert and the alert's execution."""
    host = Host(tmp_path)
    assert host.run(job_id=WATCH_JOB, delivery_state=None).kind == "active"
    host.refuse(decisions_probe(), 403, "route_not_allowed")
    alert_execution = execution(monkeypatch, WATCH_JOB, host.clock - MINUTE)
    alert = host.run(job_id=WATCH_JOB, delivery_state=None)
    assert alert.kind == "alert"
    return host, alert, alert_execution


def next_watch_run(host, monkeypatch):
    execution(monkeypatch, WATCH_JOB, host.clock - MINUTE, finished=False)
    return host.run(job_id=WATCH_JOB, delivery_state=None)


def test_finding3_a_failed_alert_repeats_though_a_delivered_unrelated_report_quotes_it(
        tmp_path, monkeypatch):
    """An announcement belongs to the execution that printed it, never to a text match in another
    job's output: a failed watch alert followed by a delivered unrelated report quoting it repeats."""
    host, alert, alert_execution = watch_alert(tmp_path, monkeypatch)
    deliver(alert_execution, WATCH_JOB, alert.text, "failed")
    report = execution(monkeypatch, OTHER_JOB, host.clock - 30 * MINUTE)
    deliver(report, OTHER_JOB, "Daily digest. Quoted from the owner chat:\n" + alert.text, "delivered")

    again = next_watch_run(host, monkeypatch)

    assert (again.code, again.kind, again.text) == (0, "repeat", alert.text)


def test_finding3_a_delivered_alert_does_not_repeat_for_a_failed_unrelated_report_quoting_it(
        tmp_path, monkeypatch):
    """A delivered watch alert followed by a failed unrelated report quoting it does not repeat."""
    host, alert, alert_execution = watch_alert(tmp_path, monkeypatch)
    deliver(alert_execution, WATCH_JOB, alert.text, "delivered")
    report = execution(monkeypatch, OTHER_JOB, host.clock - 30 * MINUTE)
    deliver(report, OTHER_JOB, "Weekly summary. Quoted:\n" + alert.text, "failed")

    outcomes = [next_watch_run(host, monkeypatch), next_watch_run(host, monkeypatch)]

    assert [(outcome.code, outcome.text) for outcome in outcomes] == [(0, ""), (0, "")]


def test_finding3_more_than_50_newer_unrelated_executions_do_not_hide_the_watch_delivery(
        tmp_path, monkeypatch):
    """The watch job's own executions are read by its id, newest first, with no fixed window."""
    host, alert, alert_execution = watch_alert(tmp_path, monkeypatch)
    deliver(alert_execution, WATCH_JOB, alert.text, "failed")
    for n in range(60):
        execution(monkeypatch, OTHER_JOB, host.clock - 40 * MINUTE + timedelta(seconds=n))

    again = next_watch_run(host, monkeypatch)

    assert (again.kind, again.text) == ("repeat", alert.text)


def test_finding3_without_the_watch_job_id_no_other_output_is_searched(tmp_path, monkeypatch):
    """Without the watch job's id the delivery reads unknown and nothing repeats: no text search
    of other jobs' output stands in for it."""
    host, alert, alert_execution = watch_alert(tmp_path, monkeypatch)
    deliver(alert_execution, WATCH_JOB, alert.text, "failed")
    report = execution(monkeypatch, OTHER_JOB, host.clock - 30 * MINUTE)
    deliver(report, OTHER_JOB, alert.text, "failed")
    execution(monkeypatch, WATCH_JOB, host.clock - MINUTE, finished=False)

    again = host.run(job_id=None, delivery_state=None)

    assert (again.code, again.text) == (0, "")


@pytest.mark.parametrize("resend,printed_again", [
    ("failed", True), ("delivered", False), ("in_progress", False), ("unknown", False),
])
def test_finding4_a_resend_counts_by_how_its_targets_ended(tmp_path, monkeypatch, resend, printed_again):
    """A resend whose every target ended failed counts as failed, so the hourly repeat goes on. A
    delivered resend settles the announcement. A resend in progress or with an unknown outcome
    stops the repeat."""
    from cron import delivery_record, executions

    host, alert, alert_execution = watch_alert(tmp_path, monkeypatch)
    deliver(alert_execution, WATCH_JOB, alert.text, "failed")
    claim = delivery_record.claim_resend(executions.get_execution(alert_execution), "send-again-1")
    assert claim["claimed"], claim
    if resend != "in_progress":
        reason = "platform_refused" if resend == "failed" else None
        result = {"position": 0, "state": resend, "reason": reason}
        assert delivery_record.finish_resend(claim["attempt"]["attempt_id"], [result])

    again = next_watch_run(host, monkeypatch)

    assert (again.code, again.text) == (0, alert.text if printed_again else "")


# --- Owner note, round 2: regression tests for the two review findings ----------------------------

REPEAT_OFF = "The hourly repeat is off: if this alert is not delivered, it is not sent again."


def planner_job(tmp_path, monkeypatch, listener):
    """The planner's watch job as the scheduler starts it, with a real listener that refuses the
    planner turn route: HERMES_HOME is the planner profile, whose own .env holds its key, and only the
    root profile configures the listener's port. Returns main()'s one argument."""
    monkeypatch.delenv("API_SERVER_PORT", raising=False)
    server = listener("raphael-planner")
    server.refusals["planner_turn"] = (403, envelope("route_not_allowed"))
    planner = root_profile(tmp_path, server.port) / "profiles" / "raphael-planner"
    planner.mkdir(parents=True)
    (planner / ".env").write_text("API_SERVER_KEY=" + "p" * 40 + "\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(planner))
    page_check = tmp_path / "page-check.sh"
    page_check.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    return page_check


def main_run(monkeypatch, capsys, page_check, at):
    """One run of the job through main(): its own execution is claimed a minute before ``at`` and the
    watch's clock reads ``at``. Returns that execution, the exit code and the printed output."""

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return at.astimezone(tz)

    own = execution(monkeypatch, WATCH_JOB, at - MINUTE, finished=False)
    monkeypatch.setattr(watch, "datetime", Clock)
    code = watch.main([str(page_check)])
    return own, code, capsys.readouterr().out


def test_finding1_main_with_the_job_id_repeats_a_failed_own_alert_an_hour_later(
        tmp_path, monkeypatch, capsys, listener):
    """With HERMES_CRON_JOB_ID set to the watch job's own id, an alert whose own execution ended with
    its only target failed is printed again by main(), identical, one hour later."""
    page_check = planner_job(tmp_path, monkeypatch, listener)
    monkeypatch.setenv("HERMES_CRON_JOB_ID", WATCH_JOB)

    alert_execution, alert_code, alert = main_run(monkeypatch, capsys, page_check, START)
    deliver(alert_execution, WATCH_JOB, alert.strip(), "failed")
    _, again_code, again = main_run(monkeypatch, capsys, page_check, START + HOUR)

    assert (alert_code, again_code) == (0, 0)
    assert alert.startswith(f"Owner actions check: 1 failing since {watch.format_time(START)}.\n")
    assert REPEAT_OFF not in alert
    assert again == alert


@pytest.mark.parametrize("job_id", [None, ""])
def test_finding1_main_without_the_job_id_says_the_repeat_is_off_and_never_repeats(
        tmp_path, monkeypatch, capsys, listener, job_id):
    """Without HERMES_CRON_JOB_ID, unset or empty, the first alert's output ends with one plain
    sentence that the hourly repeat is off; one hour later, with the same failed delivery, main()
    prints nothing."""
    page_check = planner_job(tmp_path, monkeypatch, listener)
    if job_id is None:
        monkeypatch.delenv("HERMES_CRON_JOB_ID", raising=False)
    else:
        monkeypatch.setenv("HERMES_CRON_JOB_ID", job_id)

    alert_execution, alert_code, alert = main_run(monkeypatch, capsys, page_check, START)
    deliver(alert_execution, WATCH_JOB, alert.strip(), "failed")
    _, again_code, again = main_run(monkeypatch, capsys, page_check, START + HOUR)

    assert (alert_code, again_code) == (0, 0)
    assert alert.startswith(f"Owner actions check: 1 failing since {watch.format_time(START)}.\n")
    assert alert.splitlines()[-1] == REPEAT_OFF
    assert again == ""


def own_run(host, monkeypatch, claimed_at):
    """One hourly run of the watch job a minute after its own execution's claimed_at, stored as the
    text the scheduler writes in its local offset; the watch's clock is UTC, as in production."""
    own = execution(monkeypatch, WATCH_JOB, claimed_at, finished=False)
    host.clock = datetime.fromisoformat(claimed_at).astimezone(timezone.utc) + MINUTE
    return own, host.run(job_id=WATCH_JOB, delivery_state=None)


FAILED_ALERT_DELIVERED_REPEAT = (("alert", "failed"), ("repeat", "delivered"))


@pytest.mark.parametrize("claims,first_two,third", [
    # The review's regression: the daylight saving rollback repeats 02:49:59, so the failed alert's
    # claim sorts above the delivered repeat's by text, though it is an hour older.
    pytest.param(("2026-10-25T02:49:59+02:00", "2026-10-25T02:49:59+01:00", "2026-10-25T03:49:59+01:00"),
                 FAILED_ALERT_DELIVERED_REPEAT, None, id="daylight-saving-rollback"),
    pytest.param(("2026-10-25T00:49:59+00:00", "2026-10-25T01:49:59+00:00", "2026-10-25T02:49:59+00:00"),
                 FAILED_ALERT_DELIVERED_REPEAT, None, id="utc-control"),
    # The server's time zone changed from +05:30 to +01:00, not for daylight saving.
    pytest.param(("2026-10-06T15:19:59+05:30", "2026-10-06T11:49:59+01:00", "2026-10-06T12:49:59+01:00"),
                 FAILED_ALERT_DELIVERED_REPEAT, None, id="time-zone-change"),
    # Reverse: the older own execution, delivered, sorts first by text; the newer holds the failed alert.
    pytest.param(("2026-10-25T02:49:59+02:00", "2026-10-25T02:49:59+01:00", "2026-10-25T03:49:59+01:00"),
                 (("active", "delivered"), ("alert", "failed")), "repeat", id="reverse"),
])
def test_finding2_the_newest_own_execution_by_instant_holds_the_announcement(
        tmp_path, monkeypatch, claims, first_two, third):
    """The watch job's own executions are ordered by the instant of claimed_at in UTC, never by its
    text. The first two hourly runs print and are delivered as ``first_two`` says; one hour after the
    second, the alert prints again only when the second run's own delivery failed."""
    host = Host(tmp_path)
    for claimed_at, (kind, delivery) in zip(claims, first_two):
        if kind == "alert":
            host.refuse(decisions_probe(), 403, "route_not_allowed")
        own, printed = own_run(host, monkeypatch, claimed_at)
        assert printed.kind == kind
        deliver(own, WATCH_JOB, printed.text, delivery)

    _, later = own_run(host, monkeypatch, claims[2])

    # The second run printed the alert, the first time or again.
    assert (later.code, later.kind, later.text) == (0, third, printed.text if third else "")


@pytest.mark.parametrize("alert_claim,other_claim", [
    pytest.param("2026-10-05T08:59:00", None, id="no-utc-offset"),
    # Sorts below every ISO claimed_at by text: only a reader of all own executions meets it.
    pytest.param("2026-10-05T08:59:00+00:00", "1 October 2026", id="cannot-be-parsed"),
    pytest.param("2026-10-05T10:59:00+02:00", "2026-10-05T09:59:00+01:00", id="same-instant-twice"),
])
def test_finding2_an_own_execution_without_one_clear_instant_stops_the_repeat(
        tmp_path, monkeypatch, alert_claim, other_claim):
    """An own claimed_at that cannot be parsed or has no UTC offset, or two own executions sharing the
    newest instant at or before the announcement, read unknown: the alert, though its own delivery
    failed, does not print again."""
    host = Host(tmp_path)
    host.refuse(decisions_probe(), 403, "route_not_allowed")
    alert_execution = execution(monkeypatch, WATCH_JOB, alert_claim)
    alert = host.run(job_id=WATCH_JOB, delivery_state=None)
    deliver(alert_execution, WATCH_JOB, alert.text, "failed")
    if other_claim:
        execution(monkeypatch, WATCH_JOB, other_claim)

    again = next_watch_run(host, monkeypatch)

    assert alert.kind == "alert"
    assert (again.code, again.text) == (0, "")


# --- Round 4: own executions that share a claimed_at across a page boundary -----------------------

# The most executions one call of the store's list_executions returns: one page.
PAGE = 500


def copies(execution_id, claimed_ats):
    """More real executions of the job of the unfinished ``execution_id``, one claimed at each of
    ``claimed_ats``: the row create_execution wrote for it, copied with a new id each into the same
    store in one transaction, as one create_execution call each takes about 30 ms. Returns the ids."""
    ids = [uuid.uuid4().hex for _ in claimed_ats]
    with closing(sqlite3.connect(get_hermes_home().resolve() / "cron" / "executions.db")) as conn, conn:
        conn.executemany(
            "INSERT INTO executions (id, job_id, source, process_id, pid, process_started_at, status,"
            " claimed_at, scheduled_instant) SELECT ?, job_id, source, process_id, pid,"
            " process_started_at, status, ?, scheduled_instant FROM executions WHERE id=?",
            [(new_id, claimed_at, execution_id) for new_id, claimed_at in zip(ids, claimed_ats)],
        )
    return ids


def alert_with_history(tmp_path, monkeypatch, twins, newer):
    """The watch job's alert, printed at START by a run whose own execution was claimed a minute
    before. ``twins`` own executions in all are claimed at that same text, the alert's own among
    them, and ``newer`` own executions are claimed after the alert, the last being the next hourly
    run's own. Returns the host, the alert and the twins' ids, lowest first."""
    host = Host(tmp_path)
    host.refuse(decisions_probe(), 403, "route_not_allowed")
    claimed_at = (START - MINUTE).isoformat()
    tied = [execution(monkeypatch, WATCH_JOB, claimed_at)]
    alert = host.run(job_id=WATCH_JOB, delivery_state=None)
    assert alert.kind == "alert"
    if twins > 1:
        tied.append(execution(monkeypatch, WATCH_JOB, claimed_at))
    later = execution(monkeypatch, WATCH_JOB, host.clock - MINUTE, finished=False)
    tied += copies(later, [claimed_at] * (twins - len(tied)))
    copies(later, [(START + timedelta(seconds=n)).isoformat() for n in range(1, newer)])
    return host, alert, sorted(tied)


def announcement():
    return json.loads(watch.state_path().read_text(encoding="utf-8"))["announced"]


@pytest.mark.parametrize("twins,newer", [
    # The review's case: 499 newer own executions and the higher-id twin fill the first page, and
    # the lower-id twin is the first row after it.
    pytest.param(2, PAGE - 1, id="tie-spanning-the-page-boundary"),
    pytest.param(PAGE + 1, PAGE - 1, id="more-than-a-full-page-tied-across-the-boundary"),
    pytest.param(2, 1, id="tie-wholly-inside-one-page"),
])
@pytest.mark.parametrize("higher,lower", [("failed", "delivered"), ("delivered", "failed")])
def test_round4_own_executions_tied_at_the_newest_instant_read_unknown_and_stay_quiet(
        tmp_path, monkeypatch, twins, newer, higher, lower):
    """Own executions tied at the newest eligible claimed_at read unknown wherever the page boundary
    falls, in both delivery directions (higher-id eligible row failed and lower-id row delivered; then
    reversed), and the next hourly decision is quiet: the tie that spans the page boundary, more than
    a full page of tied rows, and the same tie wholly inside one page."""
    host, alert, tied = alert_with_history(tmp_path, monkeypatch, twins, newer)
    deliver(tied[-1], WATCH_JOB, alert.text, higher)
    deliver(tied[0], WATCH_JOB, alert.text, lower)

    reader = watch._previous_delivery(announcement(), WATCH_JOB)
    again = host.run(job_id=WATCH_JOB, delivery_state=None)

    assert (reader, again.code, again.kind, again.text) == (watch.UNKNOWN, 0, None, "")


@pytest.mark.parametrize("delivery,kind", [("failed", "repeat"), ("delivered", None)])
def test_round4_more_than_a_full_page_with_a_unique_newest_instant_keeps_its_outcome(
        tmp_path, monkeypatch, delivery, kind):
    """More than one full page of newer own executions and a unique newest eligible instant give
    that execution's correct definite outcome: failed prints the alert again an hour later,
    delivered prints nothing."""
    host, alert, (own,) = alert_with_history(tmp_path, monkeypatch, 1, PAGE)
    deliver(own, WATCH_JOB, alert.text, delivery)

    reader = watch._previous_delivery(announcement(), WATCH_JOB)
    again = host.run(job_id=WATCH_JOB, delivery_state=None)

    assert (reader, again.code, again.kind, again.text) == (delivery, 0, kind, alert.text if kind else "")


def test_round4_the_reader_creates_and_changes_no_store(monkeypatch):
    """The reader only reads: without the stores it reads unknown and creates neither, and with them
    it reads the failed delivery and leaves both store files byte for byte as they were."""
    cron = get_hermes_home().resolve() / "cron"
    stores = [cron / "executions.db", cron / "delivery_records.db"]
    announced = {"text": "Owner actions check: 1 failing.", "at": START.isoformat()}

    assert watch._previous_delivery(announced, WATCH_JOB) == watch.UNKNOWN
    assert [store.exists() for store in stores] == [False, False]
    own = execution(monkeypatch, WATCH_JOB, START - MINUTE)
    assert watch._previous_delivery(announced, WATCH_JOB) == watch.UNKNOWN
    assert [store.exists() for store in stores] == [True, False]
    deliver(own, WATCH_JOB, announced["text"], "failed")
    before = [(store.read_bytes(), store.stat().st_mtime_ns) for store in stores]

    assert watch._previous_delivery(announced, WATCH_JOB) == "failed"
    assert [(store.read_bytes(), store.stat().st_mtime_ns) for store in stores] == before


# --- Round 5: the owner rule for the listener address ---------------------------------------------

OWN_KEYS = {"default": "r" * 40, "raphael-planner": "p" * 40}
# The root profile's own listener section in its config.yaml; ``{port}`` is the test listener's port.
API_SERVER = "gateway:\n  api_server:\n    enabled: true\n    port: {port}\n"


def listener_job(tmp_path, monkeypatch, server, profile, config, env=None):
    """One run of ``profile``'s watch job with its own key from its own .env, ``config`` as the root
    profile's config.yaml and ``env`` in the job's environment, ``{port}`` in either being the port of
    the real test listener ``server`` on 127.0.0.1. Returns the outcome and every URL the job tried: a
    URL outside ``server`` is refused here and never sent, so no run reaches anything else."""
    root = tmp_path / "root"
    home = root if profile == "default" else root / "profiles" / profile
    home.mkdir(parents=True)
    (root / "config.yaml").write_text(config.format(port=server.port), encoding="utf-8")
    (home / ".env").write_text(f"API_SERVER_KEY={OWN_KEYS[profile]}\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    for name, value in (env or {}).items():
        monkeypatch.setenv(name, value.format(port=server.port))
    tried = []

    def send(method, url, body, key):
        tried.append(url)
        if not url.startswith(f"http://127.0.0.1:{server.port}/"):
            raise ConnectionRefusedError("not the test listener")
        return watch._http_send(method, url, body, key)

    return Host(tmp_path, profile=profile).run(base=None, send=send, read_key=None), tried


@pytest.mark.parametrize("host", ["", "    host: 0.0.0.0\n"], ids=["no-host", "host-0.0.0.0"])
@pytest.mark.parametrize("profile", ["default", "raphael-planner"])
def test_round5_1_both_serving_profiles_in_the_supported_shape_reach_the_listener(
        tmp_path, monkeypatch, listener, profile, host):
    """Both serving profiles in the supported shape reach a real local test listener with their own
    key and exact /p/ prefix: the root profile's own listener section gives the port and no host, or
    the host 0.0.0.0; config.yaml has no top-level api_server section; and the job's environment has
    no API_SERVER_HOST and no API_SERVER_PORT."""
    server = listener(profile)

    outcome, _ = listener_job(tmp_path, monkeypatch, server, profile, API_SERVER + host)

    assert (outcome.code, outcome.kind) == (0, "active"), outcome.text
    assert_reached(server, profile, OWN_KEYS[profile])


@pytest.mark.parametrize("config,env,shape", [
    pytest.param(API_SERVER + "    host: 127.0.0.2\n", None, "the host '127.0.0.2'", id="host-127.0.0.2"),
    pytest.param(API_SERVER + "    host: '::1'\n", None, "the host '::1'", id="host-ipv6-loopback"),
    # The review's variant: the port only in the top-level api_server form.
    pytest.param("api_server:\n  enabled: true\n  port: {port}\n", None, "a top-level api_server section",
                 id="top-level-api_server-section"),
    # The review's variant: a configured port, and the listener's port in API_SERVER_PORT.
    pytest.param(API_SERVER.replace("{port}", "1"), {"API_SERVER_PORT": "{port}"},
                 "API_SERVER_PORT in this job's environment", id="API_SERVER_PORT-set"),
    pytest.param(API_SERVER, {"API_SERVER_HOST": "127.0.0.2"}, "API_SERVER_HOST in this job's environment",
                 id="API_SERVER_HOST-set"),
    pytest.param(API_SERVER.replace("{port}", "0"), None, "the port 0", id="port-0"),
])
@pytest.mark.parametrize("profile", ["default", "raphael-planner"])
def test_round5_2_every_other_shape_cannot_run_and_the_listener_gets_no_request(
        tmp_path, monkeypatch, capsys, listener, profile, config, env, shape):
    """Every other shape stops the run before the first request, with the cannot-run outcome of a
    missing key and the reason "listener address unknown" naming the shape: the test listener receives
    zero requests, and nothing is sent anywhere else."""
    server = listener(profile)

    outcome, tried = listener_job(tmp_path, monkeypatch, server, profile, config, env)

    assert outcome == watch.Outcome(1)
    assert f"checks not run: listener address unknown: {shape}" in capsys.readouterr().err
    assert (server.requests, tried) == ([], [])


def test_round5_3_8642_and_127_0_0_1_are_the_api_servers_defaults():
    """8642 and 127.0.0.1, the port of a root listener section that gives none and the address every
    request goes to, equal DEFAULT_PORT and DEFAULT_HOST in gateway/platforms/api_server.py."""
    from gateway.platforms import api_server

    assert (watch.DEFAULT_PORT, watch.DEFAULT_HOST) == (8642, "127.0.0.1") == (
        api_server.DEFAULT_PORT, api_server.DEFAULT_HOST)
    assert watch._listener_base() == "http://127.0.0.1:8642"


JOURNEYS_LABEL = "Owner journeys run"
STUCK_DETAIL = "stuck since 2026-10-05 06:00 UTC; the time limit ended it"


def write_journeys(content):
    path = get_hermes_home() / "journeys" / "result"
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding="utf-8")


def started_at(moment):
    stamp = moment.strftime("%Y-%m-%dT%H:%M:%SZ")
    return f"result=started\nstep=none\nreason=the run has started and has not ended\nstarted={stamp}\n"


def finished(outcome):
    return (f"result={outcome}\nstep=none\nreason=done\nstarted=2026-10-05T07:00:00Z\n"
            "finished=2026-10-05T07:20:00Z\n")


def journeys_check():
    checks = json.loads(watch.report_path().read_text(encoding="utf-8"))["checks"]
    found = [check for check in checks if check["name"] == "journeys"]
    assert len(found) == 1
    return found[0]


def test_journeys_no_file_passes(tmp_path):
    """No result file means no run has started yet: pass."""
    host = Host(tmp_path)
    outcome = host.run()
    check = journeys_check()
    assert (check["outcome"], check["label"], check["method"]) == (watch.PASS, JOURNEYS_LABEL, "read")
    assert outcome.kind == "active"


def test_journeys_started_more_than_55_minutes_ago_fails_with_the_started_time(tmp_path):
    """A run still marked started more than 55 minutes before the run's moment fails."""
    host = Host(tmp_path)
    write_journeys(started_at(START - timedelta(hours=3)))
    outcome = host.run()
    check = journeys_check()
    assert (check["outcome"], check["detail"]) == (watch.FAIL, STUCK_DETAIL)
    assert outcome.kind == "alert"
    assert f"- {JOURNEYS_LABEL}: {STUCK_DETAIL}" in outcome.text


def test_journeys_the_stuck_limit_is_55_minutes_exactly(tmp_path):
    """130 minutes is still inside the limit plus ten minutes; one second more is stuck."""
    assert watch.JOURNEYS_STUCK_AFTER == timedelta(minutes=130)
    host = Host(tmp_path)
    write_journeys(started_at(START - timedelta(minutes=130)))
    host.run()
    assert journeys_check()["outcome"] == watch.PASS
    host = Host(tmp_path)
    write_journeys(started_at(START - timedelta(minutes=130, seconds=1)))
    host.run()
    assert journeys_check()["outcome"] == watch.FAIL


@pytest.mark.parametrize("age", [timedelta(0), timedelta(minutes=20), timedelta(minutes=-5)])
def test_journeys_started_within_55_minutes_passes(tmp_path, age):
    host = Host(tmp_path)
    write_journeys(started_at(START - age))
    outcome = host.run()
    assert journeys_check()["outcome"] == watch.PASS
    assert outcome.kind == "active"


@pytest.mark.parametrize("final", ["passed", "failed"])
def test_journeys_a_final_result_passes_however_old(tmp_path, final):
    """A passed or failed run told the owner itself: pass."""
    host = Host(tmp_path)
    write_journeys(finished(final))
    outcome = host.run()
    assert journeys_check()["outcome"] == watch.PASS
    assert outcome.kind == "active"


UNREADABLE = object()


@pytest.mark.parametrize("content", [
    UNREADABLE,
    b"result=started\nstarted=2026-10-05T07:00:00Z\n\xff\xfe\n",
    "",
    "result=started\nthis is not a pair\nstarted=2026-10-05T07:00:00Z\n",
    "result=started\n\nstarted=2026-10-05T07:00:00Z\n",
    "result=started\nstep=none\n",
    "result=started\nstarted=\n",
    "result=started\nstarted=yesterday\n",
    "result=started\nstarted=2026-10-05 07:00:00\n",
    "result=started\nstarted=2026-10-05T07:00:00+02:00\n",
    "result=started\nstarted=2026-10-05T07:00:00\n",
    "result=started\nstarted=2026-13-05T07:00:00Z\n",
    "step=none\nstarted=2026-10-05T07:00:00Z\n",
    "result=unheard\nstarted=2026-10-05T07:00:00Z\n",
])
def test_journeys_an_unusable_file_gives_no_verdict(tmp_path, content):
    host = Host(tmp_path)
    if content is UNREADABLE:
        (get_hermes_home() / "journeys" / "result").mkdir(parents=True)
    else:
        write_journeys(content)
    outcome = host.run()
    assert journeys_check()["outcome"] == watch.UNKNOWN
    assert outcome.kind is None


def test_journeys_no_verdict_keeps_the_previous_state(tmp_path):
    """After a stuck alert, an unreadable file neither recovers nor re-alerts; once it is
    readable and final, the recovery follows."""
    host = Host(tmp_path)
    write_journeys(started_at(START - timedelta(hours=3)))
    assert host.run().kind == "alert"
    write_journeys("not a pair\n")
    outcome = host.run()
    assert (journeys_check()["outcome"], outcome.kind, outcome.text) == (watch.UNKNOWN, None, "")
    write_journeys(finished("passed"))
    assert host.run().kind == "recovery"


@pytest.mark.parametrize("final", ["passed", "failed"])
@pytest.mark.parametrize("stamp", [
    "yesterday",
    "",
    "2026-10-05 07:00:00",
    "2026-10-05T07:00:00",
    "2026-10-05T07:00:00+02:00",
    "2026-13-05T07:00:00Z",
    "2026-02-30T07:00:00Z",
    "2026-10-05T25:00:00Z",
])
def test_journeys_a_final_result_with_an_invalid_started_time_keeps_the_stuck_alert(tmp_path, final, stamp):
    """A final result whose started time is not a real UTC time gives no verdict: no recovery,
    no message, and the stuck state is kept until a valid result arrives."""
    host = Host(tmp_path)
    write_journeys(started_at(START - timedelta(hours=3)))
    assert host.run().kind == "alert"
    kept = lambda: {k: v for k, v in json.loads(watch.state_path().read_text(encoding="utf-8")).items()
                    if k in ("state", "failing", "since")}
    stored = kept()
    assert stored["failing"] == ["journeys"]
    write_journeys(finished(final).replace("started=2026-10-05T07:00:00Z", f"started={stamp}"))
    outcome = host.run()
    assert (journeys_check()["outcome"], outcome.kind, outcome.text) == (watch.UNKNOWN, None, "")
    assert kept() == stored
    write_journeys(finished(final))
    assert host.run().kind == "recovery"


@pytest.mark.parametrize("final", ["passed", "failed"])
def test_journeys_a_final_result_without_a_started_time_gives_no_verdict(tmp_path, final):
    host = Host(tmp_path)
    write_journeys(f"result={final}\nstep=none\n")
    outcome = host.run()
    assert (journeys_check()["outcome"], outcome.kind) == (watch.UNKNOWN, None)


def test_journeys_a_run_stuck_across_two_hourly_runs_alerts_once(tmp_path):
    host = Host(tmp_path)
    write_journeys(started_at(START - timedelta(hours=3)))
    outcomes = [host.run(), host.run(), host.run()]
    assert [outcome.code for outcome in outcomes] == [0, 0, 0]
    sent = messages(outcomes)
    assert len(sent) == 1
    assert outcomes[0].kind == "alert"
    assert STUCK_DETAIL in sent[0]


def test_journeys_a_final_result_after_a_stuck_one_gives_the_recovery_message(tmp_path):
    host = Host(tmp_path)
    write_journeys(started_at(START - timedelta(hours=3)))
    host.run()
    write_journeys(finished("failed"))
    after = [host.run(), host.run()]
    assert after[0].kind == "recovery"
    assert watch.format_duration(HOUR) in after[0].text
    assert len(messages(after)) == 1


def test_journeys_the_planning_profile_has_no_journeys_result(tmp_path):
    host = Host(tmp_path, "raphael-planner")
    write_journeys(started_at(START - timedelta(hours=2)))
    outcome = host.run()
    checks = json.loads(watch.report_path().read_text(encoding="utf-8"))["checks"]
    assert "journeys" not in [check["name"] for check in checks]
    assert outcome.kind == "active"


def real_page_run(tmp_path, body, shebang="#!/bin/sh\n", **overrides):
    """One hourly run with the real _run_page_check on a script the test writes."""
    host = Host(tmp_path)
    host.page_check.write_text(shebang + body, encoding="utf-8")
    host.page_check.chmod(0o755)
    outcome = host.run(run_page_check=None, **overrides)
    checks = json.loads(watch.report_path().read_text(encoding="utf-8"))["checks"]
    return host, outcome, next(check for check in checks if check["name"] == "page_check")


@pytest.mark.linux_only
def test_page_lines_two_failures_and_the_count_line_reach_the_report(tmp_path):
    lines = ["FAIL automations 390 no_overflow", "FAIL models 1280 console_clean",
             "page check failed: 2 failure(s)"]
    printed = "".join(f"echo '{line}'\n" for line in lines)
    host, outcome, entry = real_page_run(tmp_path, printed + "exit 1\n")
    assert entry["outcome"] == watch.FAIL
    assert entry["detail"] == "did not pass"
    assert entry["page_lines"] == {"lines": lines, "not_kept": 0}
    watch.state_path().unlink()
    host.clock = START
    injected = host.run(run_page_check=lambda path: watch.FAIL)
    assert (outcome.kind, outcome.text) == (injected.kind, injected.text)


@pytest.mark.linux_only
def test_page_lines_a_line_off_the_fixed_form_is_counted_and_not_kept(tmp_path):
    body = ("echo 'FAIL home 390 no_overflow'\n"
            "echo 'FAIL http://127.0.0.1:8642/x'\n"
            "echo 'FAIL token=abc123'\n"
            f"echo 'FAIL {'a' * 300}'\n"
            "echo 'the page said hello'\n"
            "exit 1\n")
    _, _, entry = real_page_run(tmp_path, body)
    assert entry["page_lines"] == {"lines": ["FAIL home 390 no_overflow"], "not_kept": 4}
    assert "127.0.0.1" not in json.dumps(entry) and "abc123" not in json.dumps(entry)


@pytest.mark.linux_only
def test_page_lines_keep_at_most_twenty(tmp_path):
    body = "i=0\nwhile [ $i -lt 30 ]; do echo \"FAIL page_$i 390 check\"; i=$((i+1)); done\nexit 1\n"
    _, _, entry = real_page_run(tmp_path, body)
    assert entry["page_lines"]["lines"] == [f"FAIL page_{i} 390 check" for i in range(20)]
    assert entry["page_lines"]["not_kept"] == 10


def on_page_check_reads(monkeypatch, handler):
    """Routes the reads that hermes_cli.owner_write_watch makes through handler(real_read, fd, size)."""
    real_read = os.read

    def read(fd, size):
        if sys._getframe(1).f_globals["__name__"] == watch.__name__:
            return handler(real_read, fd, size)
        return real_read(fd, size)

    monkeypatch.setattr(watch.os, "read", read)


@pytest.mark.linux_only
def test_page_lines_output_past_the_bound_is_read_and_dropped_and_the_exit_status_stands(tmp_path, monkeypatch):
    marker = tmp_path / "reached_the_end"
    chunks = []

    def recording_read(real_read, fd, size):
        data = real_read(fd, size)
        chunks.append(data)
        return data

    on_page_check_reads(monkeypatch, recording_read)
    # A limit with less than 150 seconds leaves no room for the second try, so one stream is read.
    monkeypatch.setattr(watch, "PAGE_CHECK_TIMEOUT_SECONDS", watch.PAGE_CHECK_RETRY_WAIT_SECONDS + watch.PAGE_CHECK_RETRY_MIN_SECONDS - 1)
    body = f"i=0\nwhile [ $i -lt 1500 ]; do echo \"FAIL page_$i 390 check\"; i=$((i+1)); done\ntouch {marker}\nexit 1\n"
    _, _, entry = real_page_run(tmp_path, body)
    written = "".join(f"FAIL page_{i} 390 check\n" for i in range(1500)).encode()
    assert len(written) > 16000
    assert b"".join(chunks) == written
    first = written[:16000]
    complete = first.count(b"\n")
    assert entry["page_lines"] == {"lines": [f"FAIL page_{i} 390 check" for i in range(20)],
                                   "not_kept": complete - 20 + (0 if first.endswith(b"\n") else 1)}
    assert marker.exists()
    assert entry["outcome"] == watch.FAIL


@pytest.mark.linux_only
def test_page_lines_output_past_the_bound_under_a_file_size_limit_reaches_the_end(tmp_path):
    marker = tmp_path / "reached_the_end"
    body = ("import resource\n"
            "resource.setrlimit(resource.RLIMIT_FSIZE, (4096, 4096))\n"
            "for i in range(1500):\n"
            "    print(f'FAIL page_{i} 390 check')\n"
            f"open({str(marker)!r}, 'w').close()\n"
            "raise SystemExit(1)\n")
    _, _, entry = real_page_run(tmp_path, body, shebang=f"#!{sys.executable}\n")
    assert marker.exists()
    assert entry["outcome"] == watch.FAIL
    assert len(entry["page_lines"]["lines"]) == 20


@pytest.mark.linux_only
def test_page_lines_standard_error_is_not_kept(tmp_path):
    _, _, entry = real_page_run(tmp_path, "echo 'FAIL home 390 check' >&2\nexit 1\n")
    assert entry["outcome"] == watch.FAIL
    assert entry["page_lines"] == {"lines": [], "not_kept": 0}


@pytest.mark.linux_only
def test_page_lines_a_silent_pass_holds_no_line(tmp_path):
    _, _, entry = real_page_run(tmp_path, "exit 0\n")
    assert entry["outcome"] == watch.PASS
    assert entry["page_lines"] == {"lines": [], "not_kept": 0}


@pytest.mark.parametrize("rest", ["x" * 3000, "x" * 110 + "=secret"])
@pytest.mark.linux_only
def test_page_lines_a_line_cut_by_the_bound_is_not_kept_and_is_counted(tmp_path, rest):
    body = f"echo '{'a' * 15884}'\necho 'FAIL {rest}'\nexit 1\n"
    _, _, entry = real_page_run(tmp_path, body)
    assert entry["page_lines"] == {"lines": [], "not_kept": 2}


@pytest.mark.parametrize("before", ["", "echo 'FAIL home 390 check'\n"])
@pytest.mark.linux_only
def test_page_lines_a_fragment_with_no_end_of_line_is_not_kept_and_is_counted(tmp_path, before):
    _, _, entry = real_page_run(tmp_path, before + "printf 'FAIL home 390'\nexit 1\n")
    assert entry["outcome"] == watch.FAIL
    assert entry["page_lines"] == {"lines": ["FAIL home 390 check"] if before else [], "not_kept": 1}


@pytest.mark.parametrize("tail, not_kept", [("", 0), ("printf 'FAIL home 390'\n", 1)])
@pytest.mark.linux_only
def test_page_lines_a_descendant_holding_the_output_is_not_waited_for(tmp_path, tail, not_kept):
    release = tmp_path / "release"
    pid_file = tmp_path / "descendant.pid"
    watchdog_fired = threading.Event()
    # The descendant keeps the standard output open until the test creates the release file.
    body = ("echo 'FAIL home 390 check'\n" + tail +
            f"(i=0; while [ ! -e {release} ] && [ $i -lt 1200 ]; do i=$((i+1)); sleep 0.05; done; echo ' token=x') &\n"
            f"echo $! > {pid_file}\nexit 1\n")

    def fire():
        watchdog_fired.set()
        release.touch()

    watchdog = threading.Timer(30, fire)
    watchdog.start()
    try:
        _, _, entry = real_page_run(tmp_path, body)
        assert not watchdog_fired.is_set()
        assert not release.exists()
        assert psutil.pid_exists(int(pid_file.read_text(encoding="utf-8")))
        assert entry["outcome"] == watch.FAIL
        assert entry["page_lines"] == {"lines": ["FAIL home 390 check"], "not_kept": not_kept}
    finally:
        watchdog.cancel()
        release.touch()


@pytest.mark.linux_only
def test_page_lines_a_timeout_stays_unknown_and_keeps_the_complete_lines(tmp_path, monkeypatch):
    monkeypatch.setattr(watch, "PAGE_CHECK_TIMEOUT_SECONDS", 2)
    body = "echo 'FAIL home 390 check'\nprintf 'FAIL half'\nexec sleep 60\n"
    _, _, entry = real_page_run(tmp_path, body)
    assert entry["outcome"] == watch.UNKNOWN
    assert entry["page_lines"] == {"lines": ["FAIL home 390 check"], "not_kept": 1}


@pytest.mark.linux_only
def test_page_lines_no_pipe_runs_the_script_once_and_the_report_is_saved(tmp_path, monkeypatch):
    real_pipe = watch.os.pipe
    refused = []

    def stdout_pipe_refused():
        if sys._getframe(1).f_code.co_name == "_get_handles":  # the stdout pipe of each try; the exec error pipe stays
            refused.append(True)
            raise OSError("no pipe")
        return real_pipe()

    runs = tmp_path / "runs"
    monkeypatch.setattr(watch.os, "pipe", stdout_pipe_refused)
    host, outcome, entry = real_page_run(tmp_path, f"echo run >> {runs}\necho 'FAIL home 390 check'\nexit 1\n")
    assert len(refused) == 2
    assert runs.read_text(encoding="utf-8").count("run") == 2
    assert entry["outcome"] == watch.FAIL
    assert "page_lines" not in entry
    assert [try_["page_lines"] for try_ in entry["page_tries"]] == [None, None]
    assert entry["detail"] == "did not pass"
    watch.state_path().unlink()
    host.clock = START
    injected = host.run(run_page_check=lambda path: watch.FAIL)
    assert (outcome.kind, outcome.text) == (injected.kind, injected.text)


@pytest.mark.parametrize("status, expected", [(0, watch.PASS), (1, watch.FAIL)])
@pytest.mark.linux_only
def test_page_lines_a_read_error_keeps_the_outcome_of_the_script(tmp_path, monkeypatch, status, expected):
    def failing_read(real_read, fd, size):
        raise OSError("read failed")

    runs = tmp_path / "runs"
    on_page_check_reads(monkeypatch, failing_read)
    _, _, entry = real_page_run(tmp_path, f"echo run >> {runs}\necho 'FAIL home 390 check'\nexit {status}\n")
    assert runs.read_text(encoding="utf-8").count("run") == (2 if status else 1)
    assert entry["outcome"] == expected
    assert "page_lines" not in entry


@contextmanager
def hang_watchdog(pid_file, seconds=30):
    """Only turns a hang into a failed test: after `seconds` it kills the script and sets the event."""
    fired = threading.Event()

    def fire():
        fired.set()
        try:
            os.kill(int(pid_file.read_text(encoding="utf-8")), getattr(signal, "SIGKILL", signal.SIGTERM))
        except (OSError, ValueError):
            pass

    watchdog = threading.Timer(seconds, fire)
    watchdog.start()
    try:
        yield fired
    finally:
        watchdog.cancel()


def many_failure_lines_run(tmp_path, monkeypatch):
    """Real run of a script that fills far more than a pipe buffer with valid lines and exits 7."""
    monkeypatch.setattr(watch, "PAGE_CHECK_TIMEOUT_SECONDS", 5)
    pid_file = tmp_path / "script.pid"
    body = (f"echo $$ > {pid_file}\ni=0\nwhile [ $i -lt 6000 ]; do echo \"FAIL page_$i 390 check\"; i=$((i+1)); done\n"
            "exit 7\n")
    with hang_watchdog(pid_file) as fired:
        started = time.monotonic()
        result = real_page_run(tmp_path, body)
        elapsed = time.monotonic() - started
    assert not fired.is_set()
    assert elapsed < watch.PAGE_CHECK_TIMEOUT_SECONDS
    return result


@pytest.mark.linux_only
def test_page_lines_a_read_error_with_a_chatty_script_still_fails_before_the_timeout(tmp_path, monkeypatch):
    failed = []

    def first_read_fails(real_read, fd, size):
        if not failed:
            failed.append(True)
            raise OSError("read failed")
        return real_read(fd, size)

    on_page_check_reads(monkeypatch, first_read_fails)
    host, outcome, entry = many_failure_lines_run(tmp_path, monkeypatch)
    assert failed
    assert entry["outcome"] == watch.FAIL
    assert entry["detail"] == "did not pass"
    assert "page_lines" not in entry
    watch.state_path().unlink()
    host.clock = START
    injected = host.run(run_page_check=lambda path: watch.FAIL)
    assert (outcome.kind, outcome.text) == (injected.kind, injected.text)


@pytest.mark.linux_only
def test_page_lines_a_pipe_on_a_descriptor_above_1024_keeps_its_lines(tmp_path, monkeypatch):
    import resource

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if hard != resource.RLIM_INFINITY and hard < 1300:
        pytest.skip("the hard limit of open files is below 1300")
    resource.setrlimit(resource.RLIMIT_NOFILE, (max(soft, 1300), hard))
    held = []
    try:
        while True:  # fill the descriptor numbers up to 1100 so that the next pipe is created above 1,024
            held.append(os.open(os.devnull, os.O_RDONLY))
            if held[-1] >= 1100:
                break
        os.close(held.pop())
        _, _, entry = many_failure_lines_run(tmp_path, monkeypatch)
    finally:
        for fd in held:
            os.close(fd)
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
    assert entry["outcome"] == watch.FAIL
    assert entry["page_lines"]["lines"] == [f"FAIL page_{i} 390 check" for i in range(20)]


LAST_FAILURE_FILE = "owner_write_watch_last_failure.json"
FAILED_LINES = {"lines": ["FAIL home 390 check"], "not_kept": 0}
PASSED_LINES = {"lines": [], "not_kept": 0}


class FakeTime:
    """Stands in for the time module of the watch: sleeping moves the clock and takes no real time."""

    def __init__(self):
        self.now = 1000.0
        self.slept = []
        self.late = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds + self.late


@pytest.fixture
def fake_time(monkeypatch):
    fake = FakeTime()
    monkeypatch.setattr(watch, "time", fake)
    return fake


class PageTries:
    """A page check that answers one prepared result for each call; ``spend`` seconds pass during the first call."""

    def __init__(self, fake_time, *results, spend=0):
        self.fake_time, self.results, self.spend, self.calls = fake_time, list(results), spend, []

    def __call__(self, path):
        self.calls.append(path)
        if len(self.calls) == 1:
            self.fake_time.now += self.spend
        return self.results[len(self.calls) - 1]


def last_failure_path():
    return watch.report_path().with_name(LAST_FAILURE_FILE)


def page_entry(path):
    return next(check for check in json.loads(path.read_text(encoding="utf-8"))["checks"] if check["name"] == "page_check")


def recorded_run(host, fake_time, *results, spend=0):
    page = PageTries(fake_time, *results, spend=spend)
    outcome = host.run(run_page_check=page)
    return page, outcome


def test_retry_a_failed_first_try_and_a_passed_second_try_pass_and_keep_both_tries(tmp_path, fake_time):
    host = Host(tmp_path)
    host.run()
    host.run()
    state_before = json.loads(watch.state_path().read_text(encoding="utf-8"))
    page, outcome = recorded_run(host, fake_time, (watch.FAIL, FAILED_LINES), (watch.PASS, PASSED_LINES))
    assert len(page.calls) == 2
    assert fake_time.slept == [30]
    assert outcome.code == 0 and outcome.text == ""
    entry = page_entry(watch.report_path())
    assert entry["outcome"] == watch.PASS
    assert entry["page_lines"] == PASSED_LINES
    assert entry["page_tries"] == [{"outcome": watch.FAIL, "page_lines": FAILED_LINES},
                                   {"outcome": watch.PASS, "page_lines": PASSED_LINES}]
    assert last_failure_path().read_bytes() == watch.report_path().read_bytes()
    state_after = json.loads(watch.state_path().read_text(encoding="utf-8"))
    assert state_after.pop("last_run") != state_before.pop("last_run")
    assert state_after == state_before


def test_retry_two_failed_tries_fail_with_the_message_of_today_and_keep_the_report(tmp_path, fake_time):
    host = Host(tmp_path)
    other = {"lines": ["FAIL models 1280 console_clean"], "not_kept": 0}
    page, outcome = recorded_run(host, fake_time, (watch.FAIL, FAILED_LINES), (watch.FAIL, other))
    assert len(page.calls) == 2
    assert outcome.kind == "alert"
    assert "Page check of the Automations, Connections and Models pages (routes 13 to 17): did not pass" in outcome.text
    assert "FAIL" not in outcome.text.replace("failing", "")
    entry = page_entry(last_failure_path())
    assert entry["outcome"] == watch.FAIL
    assert entry["page_lines"] == other
    assert [try_["outcome"] for try_ in entry["page_tries"]] == [watch.FAIL, watch.FAIL]
    assert last_failure_path().read_bytes() == watch.report_path().read_bytes()
    assert host.key not in last_failure_path().read_text(encoding="utf-8")
    watch.state_path().unlink()
    host.clock = START
    injected = host.run(run_page_check=lambda path: watch.FAIL)
    assert (outcome.kind, outcome.text) == (injected.kind, injected.text)


def test_retry_a_passed_first_try_runs_the_script_once_and_writes_no_second_file(tmp_path, fake_time):
    host = Host(tmp_path)
    host.run()
    page, outcome = recorded_run(host, fake_time, (watch.PASS, PASSED_LINES))
    assert len(page.calls) == 1
    assert fake_time.slept == []
    assert outcome.text == ""
    assert page_entry(watch.report_path())["page_tries"] == [{"outcome": watch.PASS, "page_lines": PASSED_LINES}]
    assert not last_failure_path().exists()


@pytest.mark.parametrize("spent, second_try", [(450, True), (451, False)])
def test_retry_the_second_try_starts_only_with_120_seconds_left(tmp_path, fake_time, monkeypatch, spent, second_try):
    limits = []

    def page_check(path, deadline):
        limits.append(deadline - fake_time.now)
        if len(limits) == 1:
            fake_time.now += spent
        return watch.FAIL, FAILED_LINES

    monkeypatch.setattr(watch, "_run_page_check", page_check)
    host = Host(tmp_path)
    outcome = host.run(run_page_check=None)
    assert limits == ([600, 120] if second_try else [600])
    assert fake_time.slept == ([30] if second_try else [])
    assert outcome.kind == "alert"
    assert len(page_entry(watch.report_path())["page_tries"]) == (2 if second_try else 1)
    assert last_failure_path().exists()


def test_retry_the_second_try_gets_the_time_that_is_left(tmp_path, fake_time, monkeypatch):
    limits = []

    def page_check(path, deadline):
        limits.append(deadline - fake_time.now)
        fake_time.now += 100
        return (watch.FAIL, None) if len(limits) == 1 else (watch.PASS, None)

    monkeypatch.setattr(watch, "_run_page_check", page_check)
    Host(tmp_path).run(run_page_check=None)
    assert limits == [600, 470]


@pytest.mark.parametrize("first", [(watch.UNKNOWN, FAILED_LINES), watch.UNKNOWN])
def test_retry_a_first_try_with_the_outcome_unknown_gets_no_second_try(tmp_path, fake_time, first):
    host = Host(tmp_path)
    page, outcome = recorded_run(host, fake_time, first)
    assert len(page.calls) == 1
    assert fake_time.slept == []
    assert page_entry(watch.report_path())["outcome"] == watch.UNKNOWN
    assert len(page_entry(watch.report_path())["page_tries"]) == 1
    assert not last_failure_path().exists()


def test_last_failure_a_run_with_a_failed_probe_writes_the_second_file(tmp_path, fake_time):
    host = Host(tmp_path)
    decisions = decisions_probe()
    host.refuse(decisions, 403, "route_not_allowed")
    page, outcome = recorded_run(host, fake_time, (watch.PASS, PASSED_LINES))
    assert len(page.calls) == 1
    assert outcome.kind == "alert"
    assert last_failure_path().read_bytes() == watch.report_path().read_bytes()
    checks = json.loads(last_failure_path().read_text(encoding="utf-8"))["checks"]
    assert next(check for check in checks if check["name"] == decisions.name)["outcome"] == watch.FAIL


def test_last_failure_a_run_in_which_each_check_passed_leaves_an_earlier_second_file(tmp_path, fake_time):
    host = Host(tmp_path)
    host.run()
    earlier = '{"earlier": "failed run"}\n'
    last_failure_path().write_text(earlier, encoding="utf-8")
    before = last_failure_path().stat().st_mtime_ns
    page, outcome = recorded_run(host, fake_time, (watch.PASS, PASSED_LINES))
    assert outcome.text == ""
    assert last_failure_path().read_text(encoding="utf-8") == earlier
    assert last_failure_path().stat().st_mtime_ns == before
    assert json.loads(watch.report_path().read_text(encoding="utf-8"))["state"] == "ok"


def test_last_failure_the_next_failed_run_replaces_the_second_file(tmp_path, fake_time):
    host = Host(tmp_path)
    first_probe, second_probe = release_probes()[:2]
    host.refuse(first_probe, 403, "route_not_allowed")
    host.run(run_page_check=lambda path: watch.PASS)
    first = last_failure_path().read_bytes()
    host.heal(first_probe)
    host.run(run_page_check=lambda path: watch.PASS)
    assert last_failure_path().read_bytes() == first
    host.refuse(second_probe, 403, "route_not_allowed")
    host.run(run_page_check=lambda path: watch.PASS)
    assert last_failure_path().read_bytes() == watch.report_path().read_bytes() != first


def test_retry_an_overslept_cooldown_leaves_the_first_failure_standing(tmp_path, fake_time):
    fake_time.late = 0.2
    host = Host(tmp_path)
    page, outcome = recorded_run(host, fake_time, (watch.FAIL, FAILED_LINES), (watch.PASS, PASSED_LINES), spend=449.9)
    assert fake_time.slept == [30]
    assert len(page.calls) == 1
    assert outcome.kind == "alert"
    entry = page_entry(watch.report_path())
    assert entry["outcome"] == watch.FAIL
    assert entry["page_tries"] == [{"outcome": watch.FAIL, "page_lines": FAILED_LINES}]
    assert last_failure_path().read_bytes() == watch.report_path().read_bytes()


class FakeProcess:
    """A page check process that needs ``runs_for`` seconds of the fake clock and takes ``launch`` seconds to start."""

    def __init__(self, fake_time, launch, runs_for, status):
        fake_time.now += launch
        self.fake_time, self.left, self.status, self.waits = fake_time, runs_for, status, []
        self.stdout = None

    def poll(self):
        return None

    def wait(self, timeout=None):
        self.waits.append(timeout)
        if timeout is None or self.left <= timeout:
            self.fake_time.now += self.left
            self.left = 0
            return self.status
        self.fake_time.now += timeout
        self.left -= timeout
        raise subprocess.TimeoutExpired("page-check", timeout)

    def kill(self):
        pass


def test_retry_the_launch_of_the_second_try_comes_out_of_the_one_limit_of_600_seconds(tmp_path, fake_time, monkeypatch):
    specs = [(0, 20, 1), (5, 550, 0)]
    processes = []

    def popen(argv, **kwargs):
        processes.append(FakeProcess(fake_time, *specs[len(processes)]))
        return processes[-1]

    monkeypatch.setattr(watch, "subprocess", SimpleNamespace(
        Popen=popen, PIPE=subprocess.PIPE, DEVNULL=subprocess.DEVNULL, TimeoutExpired=subprocess.TimeoutExpired))
    host = Host(tmp_path)
    outcome = host.run(run_page_check=None)
    assert fake_time.slept == [30]
    assert len(processes) == 2
    assert processes[1].waits[0] == 545
    entry = page_entry(watch.report_path())
    assert entry["outcome"] == watch.UNKNOWN
    assert [try_["outcome"] for try_ in entry["page_tries"]] == [watch.FAIL, watch.UNKNOWN]
    assert outcome.text == ""
    assert last_failure_path().read_bytes() == watch.report_path().read_bytes()


@pytest.mark.parametrize("results", [((watch.FAIL, FAILED_LINES), (watch.FAIL, FAILED_LINES)),
                                     ((watch.FAIL, FAILED_LINES), (watch.PASS, PASSED_LINES))])
def test_last_failure_a_write_fault_on_the_second_file_alone_changes_neither_decision_nor_exit(
        tmp_path, fake_time, monkeypatch, capsys, results):
    import errno

    real_write = watch._write
    faulty = [True]

    def write(path, data):
        if faulty[0] and path.name == LAST_FAILURE_FILE:
            raise OSError(errno.ENOSPC, "No space left on device")
        real_write(path, data)

    monkeypatch.setattr(watch, "_write", write)
    host = Host(tmp_path)
    host.run()
    capsys.readouterr()
    state_before = watch.state_path().read_bytes()
    _, faulted = recorded_run(host, fake_time, *results)
    err = capsys.readouterr().err
    state = watch.state_path().read_bytes()
    report = watch.report_path().read_bytes()
    assert not last_failure_path().exists()
    assert "state not saved" not in err
    assert "last failure report not saved: OSError" in err
    faulty[0] = False
    watch.state_path().write_bytes(state_before)
    host.clock -= HOUR
    _, reference = recorded_run(host, fake_time, *results)
    assert (faulted.code, faulted.kind, faulted.text) == (reference.code, reference.kind, reference.text)
    assert faulted.code == 0
    assert state == watch.state_path().read_bytes()
    assert report == watch.report_path().read_bytes()
    assert last_failure_path().exists()


COUNTING_SCRIPT = "n=$(cat '{count}' 2>/dev/null || echo 0)\necho $((n + 1)) > '{count}'\n[ \"$n\" -ge 1 ]\n"


def scripted_launches(tmp_path, fake_time, monkeypatch, plan):
    """The real _run_page_check on a script that fails its first run and passes later, behind a Popen that follows
    ``plan``: for each launch (spend, pipe_fails). A launch that is not a pipe failure starts the real script and lets
    it exit before the fake clock moves ``spend`` seconds on, so its exit is already reapable when it is observed."""
    host = Host(tmp_path)
    host.page_check.write_text("#!/bin/sh\n" + COUNTING_SCRIPT.format(count=tmp_path / "count"), encoding="utf-8")
    host.page_check.chmod(0o755)
    launches = []

    def popen(argv, **kwargs):
        spend, pipe_fails = plan[len(launches)] if len(launches) < len(plan) else (0, False)
        launches.append(kwargs["stdout"])
        if pipe_fails and kwargs["stdout"] == subprocess.PIPE:
            fake_time.now += spend
            raise OSError("no pipe")
        process = subprocess.Popen(argv, **kwargs)
        time.sleep(0.3)
        fake_time.now += spend
        return process

    monkeypatch.setattr(watch, "subprocess", SimpleNamespace(
        Popen=popen, PIPE=subprocess.PIPE, DEVNULL=subprocess.DEVNULL, TimeoutExpired=subprocess.TimeoutExpired))
    outcome = host.run(run_page_check=None)
    return launches, outcome, page_entry(watch.report_path())


@pytest.mark.linux_only
@pytest.mark.parametrize("pipe_fails", [False, True])
def test_deadline_an_exit_first_observed_after_it_is_unknown_for_the_first_try(tmp_path, fake_time, monkeypatch, pipe_fails):
    plan = [(601, False)] if not pipe_fails else [(0, True), (601, False)]
    launches, outcome, entry = scripted_launches(tmp_path, fake_time, monkeypatch, plan)
    assert len(launches) == (1 if not pipe_fails else 2)
    assert entry["outcome"] == watch.UNKNOWN
    assert [try_["outcome"] for try_ in entry["page_tries"]] == [watch.UNKNOWN]
    assert outcome.text == ""
    assert fake_time.slept == []


@pytest.mark.linux_only
@pytest.mark.parametrize("pipe_fails", [False, True])
def test_deadline_an_exit_first_observed_after_it_is_unknown_for_the_second_try(tmp_path, fake_time, monkeypatch, pipe_fails):
    plan = [(0, False), (700, False)] if not pipe_fails else [(0, False), (0, True), (700, False)]
    launches, outcome, entry = scripted_launches(tmp_path, fake_time, monkeypatch, plan)
    assert len(launches) == (2 if not pipe_fails else 3)
    assert entry["outcome"] == watch.UNKNOWN
    assert [try_["outcome"] for try_ in entry["page_tries"]] == [watch.FAIL, watch.UNKNOWN]
    assert outcome.text == ""
    assert last_failure_path().read_bytes() == watch.report_path().read_bytes()


@pytest.mark.linux_only
@pytest.mark.parametrize("lost, fallback", [(1, True), (2, False)])
def test_fallback_the_retry_without_a_pipe_starts_only_with_120_seconds_left(tmp_path, fake_time, monkeypatch, lost, fallback):
    launches, outcome, entry = scripted_launches(tmp_path, fake_time, monkeypatch, [(449, False), (lost, True)])
    assert launches == [subprocess.PIPE, subprocess.PIPE] + ([subprocess.DEVNULL] if fallback else [])
    assert [try_["outcome"] for try_ in entry["page_tries"]] == [watch.FAIL] + ([watch.PASS] if fallback else [])
    assert entry["outcome"] == (watch.PASS if fallback else watch.FAIL)
    assert (outcome.kind == "alert") is (not fallback)
    assert last_failure_path().read_bytes() == watch.report_path().read_bytes()


@pytest.mark.linux_only
@pytest.mark.parametrize("lost, fallback", [(599, True), (600, False)])
def test_fallback_the_first_try_without_a_pipe_starts_only_before_the_deadline(tmp_path, fake_time, monkeypatch, lost, fallback):
    launches, outcome, entry = scripted_launches(tmp_path, fake_time, monkeypatch, [(lost, True)])
    assert launches == [subprocess.PIPE] + ([subprocess.DEVNULL] if fallback else [])
    assert [try_["outcome"] for try_ in entry["page_tries"]] == [watch.FAIL if fallback else watch.UNKNOWN]
    assert fake_time.slept == []


# The Claude organization sign-in check (card 3959, facts points 12 to 17 and 24 to 26). Here the
# provider request is the run's ``claude_login`` seam, one verdict per run; the request itself, on the
# pinned SDK over a synthetic network with a real credential selection, is pinned in the gateway probes file.

REFUSED_TEXT = "The Claude organization is refusing Raphael's sign-in, so please check the payment."
RECOVERED_TEXT = "Raphael can sign in to Claude again."
V1_FIELDS = {"version", "profile", "state", "failing", "since", "last_run", "announced"}
# Point 4: the state Server 1 holds, written by the watch before the Claude check existed.
# As the previous version writes an ok state: no since, the settled recovery as the announcement.
SERVER_1_STATE = {
    "version": 1, "profile": "default", "state": "ok", "failing": [],
    "since": None, "last_run": "2026-12-06T17:00:00+00:00",
    "announced": {"text": "Owner actions check: all checks pass again. The failure lasted 1 h "
                          "(2026-12-04 21:00 UTC to 2026-12-04 22:00 UTC).",
                  "at": "2026-12-04T22:00:00+00:00", "settled": True},
}


@pytest.fixture(autouse=True)
def no_provider_request(monkeypatch):
    """No test in this file reaches the provider: the check's own request gives no verdict."""
    monkeypatch.setattr(watch, "_claude_login", lambda: watch.UNKNOWN)


def claude_run(host, verdict, **overrides):
    """One hourly run of the default watch job, with its job id, whose sign-in check gives ``verdict``."""
    options = dict(job_id=WATCH_JOB, claude_login=lambda: verdict)
    options.update(overrides)
    return host.run(**options)


def claude_texts(host, verdicts, **overrides):
    """The watch job's first run with no verdict, then one run per verdict: each later run's text."""
    assert claude_run(host, watch.UNKNOWN, **overrides).kind == "active"
    return [claude_run(host, verdict, **overrides).text for verdict in verdicts]


def scripted(host, steps, **overrides):
    """The first run, then one run per ``(decisions refused, verdict)`` step: each later outcome."""
    claude_run(host, watch.UNKNOWN, **overrides)
    outcomes = []
    for refused, verdict in steps:
        if refused:
            host.refuse(decisions_probe(), 403, "route_not_allowed")
        else:
            host.heal(decisions_probe())
        outcomes.append(claude_run(host, verdict, **overrides))
    return outcomes


@contextmanager
def another_home(tmp_path):
    """A second, empty home for a twin job given the same inputs."""
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    home = tmp_path / "twin-home"
    home.mkdir()
    token = set_hermes_home_override(home)
    try:
        yield home
    finally:
        reset_hermes_home_override(token)


def without_the_check(tmp_path, steps):
    """The same steps by the job as it was before the check (no Claude verdict), in a second home."""
    with another_home(tmp_path):
        return scripted(Host(tmp_path), steps, job_id=None)


def saved():
    return json.loads(watch.state_path().read_text(encoding="utf-8"))


def reported():
    return json.loads(watch.report_path().read_text(encoding="utf-8"))


def claude_failed(announced):
    """A delivery record in which each Claude sentence failed and every other text was delivered."""
    return "failed" if announced["text"] in (REFUSED_TEXT, RECOVERED_TEXT) else "delivered"


def provider_error(status=403, body=None, response=None):
    """An error as the SDK raises it for an answer that is no success: its status, the body it parsed
    and the response it read, whose bytes are by default that body as JSON (text as itself)."""
    if response is None:
        raw = body if isinstance(body, str) else "" if body is None else json.dumps(body)
        response = SimpleNamespace(content=raw.encode())
    return SimpleNamespace(status_code=status, body=body, response=response)


def oauth_refusal(**error):
    """The provider's structured refusal envelope, with ``error`` fields changed or, as None, removed."""
    body = {"type": "error", "request_id": "req_011CZ8",
            "error": {"type": "permission_error",
                      "message": "OAuth authentication is currently not allowed for this organization.",
                      "details": {"error_code": "oauth_not_allowed_for_organization"}}}
    for name, value in error.items():
        if value is None:
            body["error"].pop(name)
        else:
            body["error"][name] = value
    return body


def reply(**changes):
    """A complete Messages reply as the SDK hands it over: attributes, not a dict."""
    fields = dict(id="msg_01XFDUDYJgAACzvnptvVoYEL", type="message", role="assistant",
                  model=watch.CLAUDE_MODEL, content=[SimpleNamespace(type="text", text="OK")],
                  stop_reason="end_turn", stop_sequence=None,
                  usage=SimpleNamespace(input_tokens=21, output_tokens=2))
    fields.update(changes)
    return SimpleNamespace(**fields)


@pytest.mark.parametrize("message", [
    "OAuth authentication is currently not allowed for this organization.", "", "Payment failed",
    "請確認付款 \x00",
])
def test_claude_the_exact_structured_403_is_a_refusal_whatever_its_message(message):
    """Point 12: HTTP 403, error.type permission_error and error.details.error_code
    oauth_not_allowed_for_organization; the message text is never read."""
    assert watch._claude_refused(provider_error(403, oauth_refusal(message=message))) is True


def test_claude_the_envelope_is_read_from_the_response_when_the_error_holds_no_parsed_body():
    """Point 12: the structured envelope is read off the response's own bytes, whatever the SDK parsed."""
    response = SimpleNamespace(content=json.dumps(oauth_refusal()).encode())
    assert watch._claude_refused(provider_error(403, "unparsed", response)) is True


@pytest.mark.parametrize("raw", [
    json.dumps(oauth_refusal(message="請確認付款 \x00"), ensure_ascii=False).encode(),
    b"\n " + json.dumps(oauth_refusal()).encode() + b" \n",
])
def test_claude_the_exact_refusal_in_raw_multibyte_text_or_with_blank_space_is_a_refusal(raw):
    """Round 3, finding 2 (point 12): valid JSON in UTF-8, with multibyte and NUL text in the unread
    message or blank space around it, still refuses."""
    assert watch._claude_refused(provider_error(403, None, SimpleNamespace(content=raw))) is True


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
@pytest.mark.parametrize("where", ["beside the envelope", "in error", "in error.details"])
def test_claude_a_refusal_body_holding_a_non_json_constant_is_no_refusal(constant, where):
    """Round 3, finding 2 (points 12, 13 and 31): the SDK's decoder reads NaN and the infinities, which
    are no JSON; the exact fields beside one of them, wherever it stands, are no refusal, even with the
    SDK's own parse of the body naming them exactly."""
    body = oauth_refusal()
    spot = {"beside the envelope": body, "in error": body["error"],
            "in error.details": body["error"]["details"]}[where]
    spot["seconds"] = float(constant.replace("Infinity", "inf"))
    raw = json.dumps(body).encode()
    assert constant.encode() in raw
    assert watch._claude_refused(provider_error(403, oauth_refusal(), SimpleNamespace(content=raw))) is False


@pytest.mark.parametrize("raw", [
    b"", b" ", b"\x00", b"null", b"\xff\xfe" + json.dumps(oauth_refusal()).encode("utf-16-le"),
    b"\xef\xbb\xbf" + json.dumps(oauth_refusal()).encode(), json.dumps(oauth_refusal()).encode()[:-1],
    json.dumps(oauth_refusal()).encode() + b"{}", json.dumps(oauth_refusal()).encode().replace(b'"', b"'"),
    b'{"error": {"type": "authentication_error"}, ' + json.dumps(oauth_refusal()).encode()[1:],
    json.dumps(oauth_refusal()).encode()[:-1] + b', "error": {"type": "authentication_error"}}',
])
def test_claude_a_refusal_whose_raw_body_is_no_unambiguous_json_object_is_no_refusal(raw):
    """Round 3, finding 2 (points 12, 13 and 31): the error's parsed body is not what is read. Raw bytes
    that are empty, blank, NUL, not UTF-8, behind a byte order mark, cut short, followed by more,
    single-quoted, or naming ``error`` twice give no refusal, though the SDK parsed the exact envelope."""
    assert watch._claude_refused(provider_error(403, oauth_refusal(), SimpleNamespace(content=raw))) is False


@pytest.mark.parametrize("response", [None, SimpleNamespace(), SimpleNamespace(content=None),
                                      SimpleNamespace(content=json.dumps(oauth_refusal()))])
def test_claude_a_refusal_without_raw_response_bytes_is_no_refusal(response):
    """Round 3, finding 2: an error with no response, or one whose content is no bytes, gives no refusal."""
    error = provider_error(403, oauth_refusal())
    error.response = response
    assert watch._claude_refused(error) is False


@pytest.mark.parametrize("status", [200, 400, 401, 404, 429, 500, 503, 529, 0, -403, "403", None])
def test_claude_the_refusal_body_with_any_other_status_is_no_refusal(status):
    """Points 12 and 13: only HTTP 403 can refuse; 401, 429, an overload or any other status cannot."""
    assert watch._claude_refused(provider_error(status, oauth_refusal())) is False


@pytest.mark.parametrize("change", [
    {"type": "authentication_error"}, {"type": "Permission_error"}, {"type": "permission_error\x00"},
    {"type": "permissión_error"}, {"type": ""}, {"type": 0}, {"type": None},
    {"details": {"error_code": "OAUTH_NOT_ALLOWED_FOR_ORGANIZATION"}},
    {"details": {"error_code": "oauth_not_allowed_for_organization\x00"}},
    {"details": {"error_code": "oauth_not_allowed_for_organizatión"}},
    {"details": {"error_code": "oauth_not_allowed"}}, {"details": {"error_code": ""}},
    {"details": {"error_code": 0}}, {"details": {"error_code": -1}},
    {"details": {"error_code": ["oauth_not_allowed_for_organization"]}}, {"details": {}},
    {"details": "oauth_not_allowed_for_organization"}, {"details": None},
])
def test_claude_each_wrong_or_absent_structured_field_is_no_refusal(change):
    """Point 24: each wrong, changed or absent field of the envelope gives no refusal."""
    assert watch._claude_refused(provider_error(403, oauth_refusal(**change))) is False


@pytest.mark.parametrize("body", [
    None, "", "permission_error oauth_not_allowed_for_organization", [], 0, -1,
    {"error": "permission_error"},
    {"type": "permission_error", "details": {"error_code": "oauth_not_allowed_for_organization"}},
    {"error": {"type": "permission_error", "error_code": "oauth_not_allowed_for_organization"}},
    {"error": {"type": "permission_error", "message": "oauth_not_allowed_for_organization"}},
    {"error": {"type": "permission_error"}, "details": {"error_code": "oauth_not_allowed_for_organization"}},
])
def test_claude_text_or_a_field_at_another_location_is_no_refusal(body):
    """Point 12: no match on text and no field read at another location."""
    assert watch._claude_refused(provider_error(403, body)) is False


def test_claude_a_complete_message_is_a_sign_in():
    """Point 13: a complete, valid Messages success is a confirmed sign-in."""
    assert watch._claude_signed_in(reply()) is True


@pytest.mark.parametrize("change", [
    {"type": "error"}, {"type": None}, {"role": "user"}, {"id": ""}, {"id": None}, {"model": ""},
    {"content": None}, {"content": "OK"}, {"stop_reason": None}, {"stop_reason": ""}, {"usage": None},
])
def test_claude_an_incomplete_reply_is_no_sign_in(change):
    """Point 13: an HTTP success alone gives no verdict; each missing part of the reply leaves it unknown."""
    assert watch._claude_signed_in(reply(**change)) is False


@pytest.mark.parametrize("value", [None, "", "OK", "{\"type\": \"message\"}", {"type": "message"}, [], 0, -1])
def test_claude_a_reply_that_is_no_message_is_no_sign_in(value):
    """Point 13: missing JSON, plain text or a bare dict is no Messages success."""
    assert watch._claude_signed_in(value) is False


def test_claude_a_first_success_sends_nothing_and_is_recorded(tmp_path):
    """Point 14: a successful first check sends no Claude message; the report records the verdict and
    the entry holds no known refusal."""
    first = claude_run(Host(tmp_path), watch.OK)
    with another_home(tmp_path):
        plain = Host(tmp_path).run(job_id=None)

    assert (first.code, first.kind, first.text) == (0, "active", plain.text)
    assert saved()["claude_org_login"] == {"state": watch.OK, "announced": None}
    assert reported()["claude_org_login"] == watch.OK


def test_claude_one_refusal_and_one_recovery_sentence_per_episode(tmp_path):
    """Points 15 and 25: healthy, refusal, repeated refusals, one unknown, success then success give
    exactly one refusal sentence and one recovery sentence, each alone and exact."""
    texts = claude_texts(Host(tmp_path), [watch.OK, watch.REFUSED, watch.REFUSED, watch.UNKNOWN,
                                          watch.REFUSED, watch.OK, watch.OK])
    assert texts == ["", REFUSED_TEXT, "", "", "", RECOVERED_TEXT, ""]


def test_claude_a_restart_between_runs_neither_resends_nor_loses_a_sentence(tmp_path):
    """Point 25: each run in a new process, with only the state file carried over, gives the same
    sentences once each."""
    texts = []
    for hour, verdict in enumerate([watch.UNKNOWN, watch.OK, watch.REFUSED, watch.REFUSED,
                                    watch.UNKNOWN, watch.OK, watch.OK]):
        host = Host(tmp_path)
        host.clock = START + hour * HOUR
        texts.append(claude_run(host, verdict).text)
    assert texts[1:] == ["", REFUSED_TEXT, "", "", RECOVERED_TEXT, ""]


def test_claude_a_state_file_of_the_previous_version_starts_with_no_known_refusal(tmp_path):
    """Points 4, 14 and 25: Server 1's v1 file, with no entry, is read; a first success sends nothing
    and keeps every v1 field; a refusal then sends its sentence."""
    watch.state_path().write_text(json.dumps(SERVER_1_STATE), encoding="utf-8")
    host = Host(tmp_path)
    host.clock = datetime(2026, 12, 6, 18, 0, tzinfo=timezone.utc)

    first = claude_run(host, watch.OK)
    after_first = saved()
    second = claude_run(host, watch.REFUSED)

    assert (first.code, first.kind, first.text) == (0, None, "")
    assert (second.code, second.kind, second.text) == (0, None, REFUSED_TEXT)
    assert set(after_first) == V1_FIELDS | {"claude_org_login"}
    assert {name: after_first[name] for name in V1_FIELDS - {"last_run"}} == {
        name: SERVER_1_STATE[name] for name in V1_FIELDS - {"last_run"}}
    assert after_first["claude_org_login"] == {"state": watch.OK, "announced": None}


def test_claude_no_verdict_keeps_the_entry_and_sends_nothing(tmp_path):
    """Points 13 and 25: unknown before any verdict writes no entry; unknown during a refusal keeps
    the entry as it was and sends nothing."""
    host = Host(tmp_path)
    assert claude_texts(host, [watch.UNKNOWN, watch.UNKNOWN]) == ["", ""]
    assert "claude_org_login" not in saved()
    assert reported()["claude_org_login"] == watch.UNKNOWN

    assert claude_run(host, watch.REFUSED).text == REFUSED_TEXT
    entry = saved()["claude_org_login"]
    assert [claude_run(host, watch.UNKNOWN).text for _ in range(3)] == ["", "", ""]
    assert saved()["claude_org_login"] == entry
    assert entry["state"] == watch.REFUSED


@pytest.mark.parametrize("verdict", ["fail", "pass", "", None, 0, -1, "ok\x00", "réfused", ["ok"]])
def test_claude_a_seam_value_that_is_no_verdict_counts_as_unknown(tmp_path, verdict):
    """Point 13: anything but a refusal or a confirmed success is unknown, in state and report."""
    host = Host(tmp_path)
    assert claude_texts(host, [watch.REFUSED, verdict]) == [REFUSED_TEXT, ""]
    assert saved()["claude_org_login"]["state"] == watch.REFUSED
    assert reported()["claude_org_login"] == watch.UNKNOWN


def test_claude_a_check_that_raises_counts_as_unknown_and_the_watch_runs_on(tmp_path):
    """Points 13 and 31: a fault inside the check is no verdict and changes no other check."""
    def broken():
        raise RuntimeError("sk-ant-oat01-SYNTHETIC-MARKER")

    host = Host(tmp_path)
    assert claude_texts(host, [watch.REFUSED]) == [REFUSED_TEXT]
    outcome = claude_run(host, None, claude_login=broken)
    assert (outcome.code, outcome.text) == (0, "")
    assert saved()["claude_org_login"]["state"] == watch.REFUSED
    assert "SYNTHETIC-MARKER" not in watch.state_path().read_text() + watch.report_path().read_text()


def test_claude_a_later_refusal_starts_a_new_episode(tmp_path):
    """Points 15 and 25: a second episode sends both sentences again, once each."""
    texts = claude_texts(Host(tmp_path), [watch.REFUSED, watch.OK, watch.REFUSED, watch.REFUSED, watch.OK])
    assert texts == [REFUSED_TEXT, RECOVERED_TEXT, REFUSED_TEXT, "", RECOVERED_TEXT]


def test_claude_a_run_that_skips_the_check_keeps_the_entry(tmp_path):
    """Points 9 and 14: a run without the job id skips the check and keeps the entry; the refusal it
    knew is still known, so the later success sends the recovery and no second refusal."""
    host = Host(tmp_path)
    assert claude_texts(host, [watch.REFUSED]) == [REFUSED_TEXT]
    entry = saved()["claude_org_login"]

    skipped = host.run(job_id=None, claude_login=lambda: pytest.fail("the check ran without a job id"))

    assert (skipped.code, skipped.text) == (0, "")
    assert saved()["claude_org_login"] == entry
    assert "claude_org_login" not in reported()
    assert [claude_run(host, verdict).text for verdict in (watch.REFUSED, watch.OK)] == ["", RECOVERED_TEXT]


@pytest.mark.parametrize("profile, job_id", [("raphael-planner", WATCH_JOB), ("default", None), ("default", "")])
def test_claude_the_check_runs_only_in_the_default_watch_with_its_job_id(tmp_path, profile, job_id):
    """Point 9: the planner's watch and a run outside the scheduler never call the check."""
    calls = []
    host = Host(tmp_path, profile=profile)
    outcomes = [host.run(job_id=job_id, claude_login=lambda: calls.append(1) or watch.REFUSED) for _ in range(2)]

    assert calls == []
    assert [outcome.code for outcome in outcomes] == [0, 0]
    assert all(REFUSED_TEXT not in outcome.text for outcome in outcomes)
    assert "claude_org_login" not in saved() and "claude_org_login" not in reported()


def test_claude_a_refusal_leaves_the_failing_set_the_checks_and_the_last_failure_report(tmp_path):
    """Points 14 and 16: the provider result is no check of the failing set, no report check and no
    trigger for the last failed report."""
    host = Host(tmp_path)
    assert claude_texts(host, [watch.REFUSED]) == [REFUSED_TEXT]
    state, report = saved(), reported()

    assert (state["state"], state["failing"]) == (watch.OK, [])
    assert (report["state"], report["claude_org_login"]) == (watch.OK, watch.REFUSED)
    assert "claude_org_login" not in {check["name"] for check in report["checks"]}
    assert not last_failure_path().exists()


def test_claude_a_sentence_on_a_run_with_a_watch_message_comes_last_on_its_own_line(tmp_path):
    """Points 16 and 26: an alert and a refusal in one run, then a recovery and the sign-in's recovery
    in one run: one output each, the watch's own text and kind unchanged, the sentence on its own
    last line."""
    steps = [(True, watch.REFUSED), (True, watch.REFUSED), (False, watch.OK)]
    outcomes = scripted(Host(tmp_path), steps)
    plain = without_the_check(tmp_path, steps)

    assert [outcome.kind for outcome in outcomes] == [outcome.kind for outcome in plain] == ["alert", None, "recovery"]
    assert [outcome.text for outcome in outcomes] == [
        plain[0].text + "\n" + REFUSED_TEXT, "", plain[2].text + "\n" + RECOVERED_TEXT]


def test_claude_a_refusal_at_the_first_run_follows_the_activation_message(tmp_path):
    """Point 16: the activation message stays as it is; the sentence follows on its own line."""
    first = claude_run(Host(tmp_path), watch.REFUSED)
    with another_home(tmp_path):
        plain = Host(tmp_path).run(job_id=None)
    assert (first.kind, first.text) == (plain.kind, plain.text + "\n" + REFUSED_TEXT)


def test_claude_the_recovery_comes_while_another_check_still_fails(tmp_path):
    """Points 16 and 25: the sign-in recovers while the decisions route still fails: the recovery
    sentence alone, and the failing set as it was."""
    steps = [(False, watch.REFUSED), (True, watch.REFUSED), (True, watch.OK), (True, watch.OK)]
    outcomes = scripted(Host(tmp_path), steps)
    plain = without_the_check(tmp_path, steps)

    assert [outcome.text for outcome in plain] == ["", plain[1].text, "", ""] and plain[1].kind == "alert"
    assert [outcome.text for outcome in outcomes] == [REFUSED_TEXT, plain[1].text, RECOVERED_TEXT, ""]
    assert (saved()["state"], saved()["failing"]) == ("failing", [decisions_probe().name])


def test_claude_another_check_changing_during_a_refusal_neither_repeats_nor_blocks_the_sentences(tmp_path):
    """Points 16 and 25: another check's alert and recovery during a continuing refusal keep their
    own texts; the refusal is not sent again and its recovery still comes."""
    steps = [(False, watch.REFUSED), (True, watch.REFUSED), (False, watch.REFUSED), (False, watch.OK)]
    outcomes = scripted(Host(tmp_path), steps)
    plain = without_the_check(tmp_path, steps)

    assert [outcome.kind for outcome in plain] == [None, "alert", "recovery", None]
    assert [outcome.text for outcome in outcomes] == [REFUSED_TEXT, plain[1].text, plain[2].text, RECOVERED_TEXT]


@pytest.mark.parametrize("delivery, repeated", [("failed", True), ("delivered", False), ("unknown", False)])
def test_claude_the_refusal_repeats_only_after_a_confirmed_failed_send(tmp_path, delivery, repeated):
    """Points 17 and 26: a later refusal repeats the sentence only when its send is recorded as failed."""
    def reader(announced):
        return delivery if announced["text"] == REFUSED_TEXT else "delivered"

    texts = claude_texts(Host(tmp_path), [watch.REFUSED] * 3, delivery_state=reader)
    assert texts == [REFUSED_TEXT] + ([REFUSED_TEXT] * 2 if repeated else ["", ""])


@pytest.mark.parametrize("delivery, repeated", [("failed", True), ("delivered", False), ("unknown", False)])
def test_claude_the_recovery_repeats_only_after_a_confirmed_failed_send(tmp_path, delivery, repeated):
    """Points 17 and 26: a later success repeats the recovery only when its send is recorded as failed."""
    def reader(announced):
        return delivery if announced["text"] == RECOVERED_TEXT else "delivered"

    texts = claude_texts(Host(tmp_path), [watch.REFUSED, watch.OK, watch.OK], delivery_state=reader)
    assert texts == [REFUSED_TEXT, RECOVERED_TEXT, RECOVERED_TEXT if repeated else ""]


def test_claude_the_repeat_waits_for_the_threshold_of_50_minutes(tmp_path):
    """Point 17: the watch's own repeat threshold applies to the sentence."""
    host = Host(tmp_path)
    claude_run(host, watch.UNKNOWN)
    sent = host.clock
    assert claude_run(host, watch.REFUSED, delivery_state=claude_failed).text == REFUSED_TEXT
    host.clock = sent + 49 * MINUTE
    assert claude_run(host, watch.REFUSED, delivery_state=claude_failed).text == ""
    host.clock = sent + 50 * MINUTE
    assert claude_run(host, watch.REFUSED, delivery_state=claude_failed).text == REFUSED_TEXT


def test_claude_an_unknown_run_never_repeats_and_the_next_conclusive_run_does(tmp_path):
    """Points 13 and 17: an unknown verdict repeats nothing; the next refusal repeats a failed send."""
    texts = claude_texts(Host(tmp_path), [watch.REFUSED, watch.UNKNOWN, watch.REFUSED], delivery_state=claude_failed)
    assert texts == [REFUSED_TEXT, "", REFUSED_TEXT]


def test_claude_a_new_transition_takes_precedence_over_a_pending_repeat(tmp_path):
    """Points 17 and 26: a failed refusal followed by a success sends the recovery, not the refusal."""
    reads = []

    def reader(announced):
        reads.append(announced["text"])
        return claude_failed(announced)

    texts = claude_texts(Host(tmp_path), [watch.REFUSED, watch.OK, watch.REFUSED], delivery_state=reader)
    assert texts == [REFUSED_TEXT, RECOVERED_TEXT, REFUSED_TEXT]
    assert REFUSED_TEXT not in reads and RECOVERED_TEXT not in reads


def test_claude_the_repeat_reads_the_latest_claude_marker_though_another_check_had_its_message(tmp_path):
    """Point 17: the sentence's own marker is read, though another check announced in between; both
    messages of one run share one output."""
    reads = []

    def reader(announced):
        reads.append((announced["text"], announced["at"]))
        return claude_failed(announced)

    steps = [(False, watch.REFUSED), (True, watch.REFUSED), (True, watch.REFUSED)]
    outcomes = scripted(Host(tmp_path), steps, delivery_state=reader)
    plain = without_the_check(tmp_path, steps)

    assert [outcome.text for outcome in outcomes] == [REFUSED_TEXT, plain[1].text + "\n" + REFUSED_TEXT, REFUSED_TEXT]
    assert [read for read in reads if read[0] == REFUSED_TEXT] == [
        (REFUSED_TEXT, (START + HOUR).isoformat()), (REFUSED_TEXT, (START + 2 * HOUR).isoformat())]


@pytest.mark.parametrize("entry", [
    "refused", [], 0, -1, {}, {"state": watch.UNKNOWN, "announced": None}, {"state": "", "announced": None},
    {"state": "refused\x00", "announced": None}, {"state": "réfused", "announced": None},
    {"state": watch.REFUSED}, {"state": watch.REFUSED, "announced": "sent"},
    {"state": watch.REFUSED, "announced": {"at": "2026-10-05T10:00:00+00:00"}},
    {"state": watch.REFUSED, "announced": {"text": REFUSED_TEXT}},
    {"state": watch.REFUSED, "announced": {"text": REFUSED_TEXT, "at": ""}},
    {"state": watch.REFUSED, "announced": {"text": REFUSED_TEXT, "at": "2026-10-05T10:00:00+00:00é"}},
    {"state": watch.REFUSED, "announced": {"text": 0, "at": "2026-10-05T10:00:00+00:00"}},
])
def test_claude_an_unusable_entry_keeps_the_state_file_error_path(tmp_path, entry):
    """Point 30: an entry the watch did not write stops the run on the existing state-file error
    path, before any check; the file stays as it was."""
    host = Host(tmp_path)
    claude_run(host, watch.UNKNOWN)
    watch.state_path().write_text(json.dumps({**saved(), "claude_org_login": entry}), encoding="utf-8")
    before = watch.state_path().read_bytes()
    calls = []

    outcome = claude_run(host, watch.REFUSED, claude_login=lambda: calls.append(1) or watch.REFUSED)

    assert (outcome.code, outcome.text, calls) == (1, "", [])
    assert watch.state_path().read_bytes() == before


def test_claude_a_state_write_that_fails_after_its_open_exits_non_zero_and_loses_no_sentence(
        tmp_path, monkeypatch):
    """Points 14 and 30: the state write fails once its file is open: the run exits non-zero with its
    text, the earlier state stays whole, and the next run sends the sentence again."""
    import utils

    host = Host(tmp_path)
    claude_run(host, watch.OK)
    before = watch.state_path().read_bytes()
    dump = utils.json.dump

    def failing_dump(data, handle, **kwargs):
        if isinstance(data, dict) and data.get("version") == 1:
            raise OSError("disk full")
        return dump(data, handle, **kwargs)

    monkeypatch.setattr(utils.json, "dump", failing_dump)
    lost = claude_run(host, watch.REFUSED)
    monkeypatch.setattr(utils.json, "dump", dump)

    assert (lost.code, lost.text) == (1, REFUSED_TEXT)
    assert watch.state_path().read_bytes() == before
    assert sorted(path.name for path in watch.state_path().parent.glob(f".{watch.state_path().stem}_*")) == []
    assert claude_run(host, watch.REFUSED).text == REFUSED_TEXT


def claude_refusal(tmp_path, monkeypatch):
    """The watch job's runs up to its refusal sentence with the real delivery store; returns the host
    and the refusal's own execution."""
    host = Host(tmp_path)
    assert claude_run(host, watch.UNKNOWN, delivery_state=None).kind == "active"
    own = execution(monkeypatch, WATCH_JOB, host.clock - MINUTE)
    assert claude_run(host, watch.REFUSED, delivery_state=None).text == REFUSED_TEXT
    return host, own


def next_claude_run(host, monkeypatch, verdict):
    execution(monkeypatch, WATCH_JOB, host.clock - MINUTE, finished=False)
    return claude_run(host, verdict, delivery_state=None)


@pytest.mark.parametrize("states, repeated", [
    (("failed",), True), (("failed", "failed"), True), (("delivered",), False), (("timeout",), False),
    (("failed", "delivered"), False), ((), False),
])
def test_claude_store_the_refusal_repeats_only_when_its_own_execution_records_it_failed(
        tmp_path, monkeypatch, states, repeated):
    """Points 17 and 26: with the real delivery store, a refusal sentence repeats an hour later only when
    each of its own execution's targets failed; delivered, unknown, partly delivered or no record at all
    gives no repeat."""
    host, own = claude_refusal(tmp_path, monkeypatch)
    if states:
        deliver(own, WATCH_JOB, REFUSED_TEXT, *states)

    again = next_claude_run(host, monkeypatch, watch.REFUSED)

    assert (again.code, again.text) == (0, REFUSED_TEXT if repeated else "")


@pytest.mark.parametrize("state, repeated", [("failed", True), ("delivered", False), ("timeout", False)])
def test_claude_store_the_recovery_repeats_only_when_its_own_execution_records_it_failed(
        tmp_path, monkeypatch, state, repeated):
    """Points 17 and 26: a recovery sentence whose own send failed repeats at the next success."""
    host, own = claude_refusal(tmp_path, monkeypatch)
    deliver(own, WATCH_JOB, REFUSED_TEXT, "delivered")
    recovery_execution = execution(monkeypatch, WATCH_JOB, host.clock - MINUTE)
    assert claude_run(host, watch.OK, delivery_state=None).text == RECOVERED_TEXT
    deliver(recovery_execution, WATCH_JOB, RECOVERED_TEXT, state)

    again = next_claude_run(host, monkeypatch, watch.OK)

    assert again.text == (RECOVERED_TEXT if repeated else "")


def test_claude_store_another_jobs_failed_receipt_of_the_sentence_gives_no_repeat(tmp_path, monkeypatch):
    """Point 26: another job's failed output quoting the sentence is not this job's receipt."""
    host, own = claude_refusal(tmp_path, monkeypatch)
    deliver(own, WATCH_JOB, REFUSED_TEXT, "delivered")
    other = execution(monkeypatch, OTHER_JOB, host.clock - 30 * MINUTE)
    deliver(other, OTHER_JOB, "Forwarded from the owner chat:\n" + REFUSED_TEXT, "failed")

    assert next_claude_run(host, monkeypatch, watch.REFUSED).text == ""


def test_claude_store_no_repeat_on_an_unknown_verdict_and_one_at_the_next_refusal(tmp_path, monkeypatch):
    """Points 17 and 26: a failed refusal is not repeated by an unknown run, and is by the next refusal."""
    host, own = claude_refusal(tmp_path, monkeypatch)
    deliver(own, WATCH_JOB, REFUSED_TEXT, "failed")

    texts = [next_claude_run(host, monkeypatch, verdict).text for verdict in (watch.UNKNOWN, watch.REFUSED)]

    assert texts == ["", REFUSED_TEXT]


def test_claude_store_a_superseding_success_sends_the_recovery_not_the_failed_refusal(tmp_path, monkeypatch):
    """Points 17 and 26: a new transition takes precedence over a pending repeat."""
    host, own = claude_refusal(tmp_path, monkeypatch)
    deliver(own, WATCH_JOB, REFUSED_TEXT, "failed")

    assert next_claude_run(host, monkeypatch, watch.OK).text == RECOVERED_TEXT


def test_claude_store_one_output_holds_the_alert_and_the_sentence_and_a_failed_send_repeats_both(
        tmp_path, monkeypatch):
    """Points 16, 17 and 26: an alert and a refusal in one run are one output; its failed send repeats
    both, in the same order, at the next run."""
    host = Host(tmp_path)
    assert claude_run(host, watch.UNKNOWN, delivery_state=None).kind == "active"
    host.refuse(decisions_probe(), 403, "route_not_allowed")
    own = execution(monkeypatch, WATCH_JOB, host.clock - MINUTE)
    both = claude_run(host, watch.REFUSED, delivery_state=None)
    assert both.kind == "alert" and both.text.endswith("\n" + REFUSED_TEXT)
    deliver(own, WATCH_JOB, both.text, "failed")

    again = next_claude_run(host, monkeypatch, watch.REFUSED)

    assert (again.kind, again.text) == ("repeat", both.text)


# The pull request runs check (card 4294, facts points 8 to 22): the item of the default profile's indirect
# checks that fails when the head of a waiting delivery's pull request has had no workflow run for 6 hours.
# The boards are made by the kanban schema in the test's own home, GitHub is the synthetic transport that
# ``run()`` takes as ``transport`` (a factory from a repository to the transport), and no test reaches a network.

PR_LABEL = "Checks of waiting pull requests"
PR_REPO = "mtbitcr/hermes-agent"
PR_HINT = "GitHub may have turned off this repository's workflows"
PR_BOARD_UNREAD = "a board database could not be read"
PR_RUNS_UNREAD = "the workflow runs of a waiting pull request could not be read"
PR_INCOMPLETE = "the check of waiting pull requests could not be completed"
PR_FINISHED = ("merged", "updated", "replaced", "returned_for_changes", "closed_outside")
PR_NAMES = [probe.name for probe in watch.PROBES["default"]] + [
    "page_check", "automations", "connections", "models", "journeys", "pull_request_runs"]
FAKE_TOKEN = "pr-runs-token-" + "6f3a9c1e" * 4
FAKE_KEY_PATH = "/nonexistent/pr-runs-keys/app-private-key.pem"
UNSET = object()


def head(number):
    """A commit id of 40 lowercase hexadecimal characters, one for each number."""
    return f"{number:040x}"


def epoch(moment):
    return int(moment.timestamp())


def board_file(slug="default"):
    """A board's own database file, built from the kanban home and the board directory (never from
    HERMES_KANBAN_DB, which a worker's environment points at its own board)."""
    if slug == "default":
        return kanban_db.kanban_home() / "kanban.db"
    return kanban_db.board_dir(slug) / "kanban.db"


def make_board(slug="default"):
    """A board made by the kanban schema: the default board, or a named one."""
    if slug == "default":
        kanban_db.init_db()
    else:
        kanban_db.create_board(slug)
    return board_file(slug)


def insert_row(slug, task, number, pr_head, state):
    """One delivery row of a board, as the kanban schema holds it."""
    with closing(kanban_db.connect(board_file(slug))) as conn, kanban_db.write_txn(conn):
        conn.execute(
            "INSERT INTO kanban_deliveries (source_task_id, source_head, created_at, pull_request_number,"
            " pull_request_head, pull_request_state) VALUES (?, ?, ?, ?, ?, ?)",
            (task, f"source-of-{task}-{number}", epoch(START), number, pr_head, state))


def insert_event(slug, task, payload, published, kind="delivery_published"):
    """One task event of a board. ``payload`` is JSON text (or None) or a value to dump; ``published`` is a
    moment or the raw column value."""
    text = payload if payload is None or isinstance(payload, str) else json.dumps(payload)
    stamp = epoch(published) if isinstance(published, datetime) else published
    with closing(kanban_db.connect(board_file(slug))) as conn, kanban_db.write_txn(conn):
        conn.execute("INSERT INTO task_events (task_id, run_id, kind, payload, created_at) VALUES (?, NULL, ?, ?, ?)",
                     (task, kind, text, stamp))


def waiting(ident, *, number=UNSET, slug="default", age=timedelta(hours=7), state=None, pr_head=UNSET,
            repository=PR_REPO, event=True):
    """The delivery row of pull request ``number`` (default: ``ident``) at ``pr_head`` (default: the head of
    ``ident``) on board ``slug`` and, unless ``event`` is False, the event that published that head ``age``
    before START. Returns the head."""
    number = ident if number is UNSET else number
    pr_head = head(ident) if pr_head is UNSET else pr_head
    task = f"t_{ident}"
    insert_row(slug, task, number, pr_head, state)
    if event:
        payload = {"branch": f"delivery/{ident}", "pull_request_number": number, "head": pr_head, "state": "open"}
        if repository is not UNSET:
            payload["repository"] = repository
        insert_event(slug, task, payload, START - age)
    return pr_head


def listing(total, *statuses, conclusion="success"):
    """The transport's answer to the runs listing: one run for each status."""
    runs = [{"id": 5000 + index, "name": "CI", "status": status,
             "conclusion": conclusion if status == "completed" else None}
            for index, status in enumerate(statuses)]
    return {"status": 200, "data": {"total_count": total, "workflow_runs": runs}}


NO_RUN = listing(0)


class Runs:
    """The synthetic transport ``run()`` takes: a factory from a repository to a transport whose ``request``
    answers from ``answers`` (the head asked for, or the pair of repository and head -> a reply, or an
    exception to raise) and else ``default``.
    ``made`` holds the repository of each transport made, ``calls`` each request as
    (repository, method, path, query, body, facts)."""

    def __init__(self, answers=None, default=UNSET, factory_error=None):
        self.answers = dict(answers or {})
        self.default = NO_RUN if default is UNSET else default
        self.factory_error = factory_error
        self.made = []
        self.calls = []

    def __call__(self, repository):
        self.made.append(repository)
        if self.factory_error is not None:
            raise self.factory_error
        runs = self

        class Transport:
            def request(self, method, path, *, query=None, body=None, facts=False):
                return runs.answer(repository, method, path, query, body, facts)

        return Transport()

    def answer(self, repository, method, path, query, body, facts):
        self.calls.append((repository, method, path, query, body, facts))
        asked = (query or {}).get("head_sha")
        reply = self.answers.get((repository, asked), self.answers.get(asked, self.default))
        if isinstance(reply, BaseException):
            raise reply
        return reply

    def heads(self):
        return [call[3]["head_sha"] for call in self.calls]


def runs_call(pr_head, repository=PR_REPO):
    """The one request the item makes for a head: the runs listing, first page, nothing else."""
    return (repository, "GET", f"/repos/{repository}/actions/runs", {"head_sha": pr_head}, None, False)


def pr_check():
    found = [check for check in reported()["checks"] if check["name"] == "pull_request_runs"]
    assert len(found) == 1
    return found[0]


def pr_clause(number, hours):
    return f"pull request {number} has had no workflow run for {hours} h"


def pr_detail(*clauses):
    return "; ".join([*clauses, PR_HINT])


def test_pull_request_runs_fixtures_write_rows_and_events_as_a_publication_does(tmp_path):
    """The fixtures (the kanban schema, one file for each board) are read by plain sqlite3, and the delivery
    code's own receipt join finds the repository of a row: the other tests read what a publication leaves.
    The finished states of point 9 are the delivery code's own constants and the literal of a return."""
    make_board()
    make_board("alpha")
    waiting(650)
    waiting(651, slug="alpha", age=timedelta(hours=9), repository="other/repo")

    assert [board["slug"] for board in kanban_db.list_boards()] == ["default", "alpha"]
    for slug, number, repository, hours in (("default", 650, PR_REPO, 7), ("alpha", 651, "other/repo", 9)):
        with closing(sqlite3.connect(board_file(slug))) as conn:
            rows = conn.execute("SELECT id, pull_request_number, pull_request_head, pull_request_state"
                                " FROM kanban_deliveries").fetchall()
            receipt = conn.execute(f"SELECT {kanban_delivery._RECEIPT.format('d')} FROM kanban_deliveries AS d").fetchone()
            events = conn.execute("SELECT task_id, created_at, json_extract(payload, '$.head') FROM task_events"
                                  " WHERE kind = 'delivery_published'").fetchall()
        assert rows == [(1, number, head(number), None)]
        assert receipt == (repository,)
        assert events == [(f"t_{number}", epoch(START - timedelta(hours=hours)), head(number))]
    assert {kanban_delivery._MERGED, kanban_delivery._UPDATED, kanban_delivery._REPLACED,
            kanban_delivery._CLOSED_OUTSIDE, "returned_for_changes"} == set(PR_FINISHED)
    assert head(650) == "000000000000000000000000000000000000028a" and len(head(650)) == 40


def test_pull_request_runs_is_the_last_indirect_item_after_the_journeys_item(tmp_path):
    """Point 8: one read-only item named pull_request_runs and labelled as the owner chose, after the journeys
    item, in the report; with nothing waiting it passes with no detail, and the report entry has the fields of
    the journeys item's."""
    outcome = Host(tmp_path).run(transport=Runs())

    assert (outcome.code, outcome.kind) == (0, "active")
    assert [check["name"] for check in reported()["checks"]] == PR_NAMES
    assert PR_NAMES[-2:] == ["journeys", "pull_request_runs"]
    assert pr_check() == {"name": "pull_request_runs", "label": PR_LABEL, "outcome": watch.PASS, "detail": "",
                          "method": "read", "path": "", "status": None, "code": None, "at": START.isoformat()}


@pytest.mark.parametrize("profile", [name for name in watch.PROBES if name != "default"])
def test_pull_request_runs_only_the_default_profile_has_the_item(tmp_path, profile):
    """Point 8: a profile without indirect checks has no item and reads no board and no GitHub, even when a
    waiting row is old."""
    make_board()
    waiting(650)
    runs = Runs()

    Host(tmp_path, profile=profile).run(transport=runs)

    assert [check["name"] for check in reported()["checks"]] == [probe.name for probe in watch.PROBES[profile]]
    assert (runs.made, runs.calls) == ([], [])


def test_pull_request_runs_an_old_waiting_row_with_no_run_fails_with_the_point_12_detail(tmp_path):
    """Points 11, 12 and 17a: seven hours after its publication the head of a waiting row has no workflow run:
    the item fails, naming the pull request with its age, the one message holds that line, the head is read
    once by the runs listing of the row's repository, and the failure is the last failure the watch keeps."""
    make_board()
    pr_head = waiting(650, age=timedelta(hours=7))
    runs = Runs()

    outcome = Host(tmp_path).run(transport=runs)

    detail = "pull request 650 has had no workflow run for 7 h; GitHub may have turned off this repository's workflows"
    assert (pr_check()["outcome"], pr_check()["detail"]) == (watch.FAIL, detail)
    assert detail == pr_detail(pr_clause(650, 7))
    assert (outcome.code, outcome.kind) == (0, "alert")
    assert outcome.text == f"Owner actions check: 1 failing since 2026-10-05 09:00 UTC.\n- {PR_LABEL}: {detail}"
    assert (saved()["state"], saved()["failing"]) == (watch.FAILING, ["pull_request_runs"])
    assert (runs.made, runs.calls) == ([PR_REPO], [runs_call(pr_head)])
    assert watch.last_failure_path().read_bytes() == watch.report_path().read_bytes()


@pytest.mark.parametrize("status, conclusion", [
    ("queued", None), ("in_progress", None), ("waiting", None), ("requested", None), ("pending", None),
    ("action_required", None), ("completed", "success"), ("completed", "failure"), ("completed", "cancelled"),
    ("completed", "skipped"), ("completed", "startup_failure"), ("completed", None)])
def test_pull_request_runs_a_head_with_a_run_in_any_status_passes(tmp_path, status, conclusion):
    """Points 11, 13 and 17d: the same row, with one run listed for its head, queued, in progress or finished in
    any way, passes with no detail and no message beyond the first one; the head was read once."""
    make_board()
    pr_head = waiting(650)
    runs = Runs({pr_head: listing(1, status, conclusion=conclusion)})

    outcome = Host(tmp_path).run(transport=runs)

    assert (pr_check()["outcome"], pr_check()["detail"]) == (watch.PASS, "")
    assert outcome.kind == "active"
    assert (saved()["state"], saved()["failing"]) == (watch.OK, [])
    assert runs.calls == [runs_call(pr_head)]


def test_pull_request_runs_the_total_count_decides_whether_the_head_has_a_run(tmp_path):
    """Point 11: a total_count of 0 means no run, whatever the list holds; a positive one means a run, whatever
    the first page lists."""
    make_board()
    none_counted, some_counted = waiting(650), waiting(651)
    runs = Runs({none_counted: listing(0, "queued"), some_counted: {"status": 200, "data": {"total_count": 2,
                                                                                         "workflow_runs": []}}})

    Host(tmp_path).run(transport=runs)

    assert (pr_check()["outcome"], pr_check()["detail"]) == (watch.FAIL, pr_detail(pr_clause(650, 7)))
    assert sorted(runs.heads()) == sorted([none_counted, some_counted])


@pytest.mark.parametrize("age", [timedelta(0), timedelta(minutes=30), timedelta(hours=5),
                                 timedelta(hours=5, minutes=59, seconds=59), timedelta(seconds=-1),
                                 timedelta(hours=-2)])
def test_pull_request_runs_a_row_under_6_hours_makes_no_call(tmp_path, age):
    """Points 13 and 15: a waiting row of 5 hours, of no age or published after the run's moment passes, and
    no transport is made, so no GitHub call and no token."""
    make_board()
    waiting(650, age=age)
    runs = Runs()

    outcome = Host(tmp_path).run(transport=runs)

    assert (pr_check()["outcome"], pr_check()["detail"]) == (watch.PASS, "")
    assert (outcome.code, outcome.kind) == (0, "active")
    assert (runs.made, runs.calls) == ([], [])


@pytest.mark.parametrize("age, hours", [
    (timedelta(hours=6), 6), (timedelta(hours=6, seconds=1), 6), (timedelta(hours=6, minutes=59, seconds=59), 6),
    (timedelta(hours=7), 7), (timedelta(hours=30), 30), (timedelta(days=4, hours=1, minutes=30), 97)])
def test_pull_request_runs_a_row_of_6_hours_or_more_is_read_and_its_age_counts_whole_hours(tmp_path, age, hours):
    """Points 11 and 12: exactly 6 hours is old enough; the age in the detail is whole hours, the fraction
    dropped."""
    make_board()
    pr_head = waiting(650, age=age)
    runs = Runs()

    Host(tmp_path).run(transport=runs)

    assert (pr_check()["outcome"], pr_check()["detail"]) == (watch.FAIL, pr_detail(pr_clause(650, hours)))
    assert runs.calls == [runs_call(pr_head)]


HEAD_EVENT, OTHER_HEAD_EVENT = "the head of the row", "another head"


@pytest.mark.parametrize("task, kind, payload", [
    pytest.param(None, None, None, id="no-event"),
    pytest.param("t_other", "delivery_published", HEAD_EVENT, id="event-of-another-card"),
    pytest.param(None, "delivery_updated", HEAD_EVENT, id="event-of-another-kind"),
    pytest.param(None, "delivery_published", OTHER_HEAD_EVENT, id="event-of-another-head"),
    pytest.param(None, "delivery_published", None, id="null-payload"),
    pytest.param(None, "delivery_published", "[]", id="list-payload"),
    pytest.param(None, "delivery_published", "5", id="number-payload"),
    pytest.param(None, "delivery_published", '"text"', id="text-payload"),
    pytest.param(None, "delivery_published", "null", id="json-null-payload"),
    pytest.param(None, "delivery_published", "{}", id="empty-object-payload"),
    pytest.param(None, "delivery_published", '{"head": 650}', id="number-head"),
    pytest.param(None, "delivery_published", '{"head": null}', id="null-head"),
])
def test_pull_request_runs_a_row_with_no_event_for_its_current_head_has_no_age_and_is_not_read(
        tmp_path, task, kind, payload):
    """Point 10: a row whose source card has no delivery_published event naming the row's current head has no
    known age: it does not fail and is not read."""
    make_board()
    pr_head = waiting(650, event=False)
    if kind is not None:
        if payload == HEAD_EVENT:
            payload = {"repository": PR_REPO, "pull_request_number": 650, "head": pr_head}
        elif payload == OTHER_HEAD_EVENT:
            payload = {"repository": PR_REPO, "pull_request_number": 650, "head": head(1)}
        insert_event("default", task or "t_650", payload, START - timedelta(hours=7), kind=kind)
    runs = Runs()

    outcome = Host(tmp_path).run(transport=runs)

    assert (pr_check()["outcome"], pr_check()["detail"]) == (watch.PASS, "")
    assert (outcome.code, outcome.kind) == (0, "active")
    assert (runs.made, runs.calls) == ([], [])


def test_pull_request_runs_the_newest_event_naming_the_head_gives_the_age(tmp_path):
    """Point 10: the age is the time since the newest delivery_published event of the source card whose
    payload names the head: an older publication of the head, a newer event for another head, an event of
    another kind and an older event that is no JSON do not count."""
    make_board()
    pr_head = head(650)
    insert_row("default", "t_650", 650, pr_head, None)
    named = {"repository": PR_REPO, "pull_request_number": 650, "head": pr_head}
    insert_event("default", "t_650", "{not json", START - timedelta(hours=30))
    insert_event("default", "t_650", named, START - timedelta(hours=20))
    insert_event("default", "t_650", named, START - timedelta(hours=7))
    insert_event("default", "t_650", dict(named, head=head(1)), START - timedelta(hours=1))
    insert_event("default", "t_650", named, START - timedelta(minutes=5), kind="delivery_updated")
    runs = Runs()

    Host(tmp_path).run(transport=runs)

    assert (pr_check()["outcome"], pr_check()["detail"]) == (watch.FAIL, pr_detail(pr_clause(650, 7)))
    assert runs.calls == [runs_call(pr_head)]


def test_pull_request_runs_a_head_published_again_counts_from_the_newest_publication(tmp_path):
    """Point 10: a head published again 2 hours ago is young whatever its first publication was: not read."""
    make_board()
    pr_head = waiting(650, age=timedelta(hours=20))
    insert_event("default", "t_650", {"repository": PR_REPO, "pull_request_number": 650, "head": pr_head},
                 START - timedelta(hours=2))
    runs = Runs()

    Host(tmp_path).run(transport=runs)

    assert (pr_check()["outcome"], pr_check()["detail"]) == (watch.PASS, "")
    assert (runs.made, runs.calls) == ([], [])


@pytest.mark.parametrize("state", PR_FINISHED)
def test_pull_request_runs_a_row_in_each_finished_state_does_not_wait(tmp_path, state):
    """Points 9 and 17e: a row that is merged, updated, replaced, returned for changes or closed outside does
    not wait, however old it is: it passes and nothing is read."""
    make_board()
    waiting(650, state=state, age=timedelta(days=3))
    runs = Runs()

    outcome = Host(tmp_path).run(transport=runs)

    assert (pr_check()["outcome"], pr_check()["detail"]) == (watch.PASS, "")
    assert (outcome.code, outcome.kind) == (0, "active")
    assert (runs.made, runs.calls) == ([], [])


@pytest.mark.parametrize("state", [None, "", "open", "auto_merge_armed", "base_moved", "review_cards_created",
                                   "close_pending", "Merged", "merged ", " merged", "fusionné", "merged\x00"])
def test_pull_request_runs_a_row_in_any_other_state_waits(tmp_path, state):
    """Point 9: a row waits in every state that is no finished one: none, empty, open, armed, with another
    spelling or with multibyte or NUL text."""
    make_board()
    pr_head = waiting(650, state=state)
    runs = Runs()

    Host(tmp_path).run(transport=runs)

    assert (pr_check()["outcome"], pr_check()["detail"]) == (watch.FAIL, pr_detail(pr_clause(650, 7)))
    assert runs.calls == [runs_call(pr_head)]


@pytest.mark.parametrize("number", [None, 0, -5, "", "abc", "é650", "65\x000"])
def test_pull_request_runs_a_row_with_no_usable_pull_request_number_does_not_wait(tmp_path, number):
    """Point 9: a row has to have a pull request number: none (a row from before the pull request), zero,
    negative, empty, text, multibyte or NUL text does not wait."""
    make_board()
    waiting(650, number=number, age=timedelta(hours=30))
    runs = Runs()

    outcome = Host(tmp_path).run(transport=runs)

    assert (pr_check()["outcome"], pr_check()["detail"]) == (watch.PASS, "")
    assert (outcome.code, outcome.kind) == (0, "active")
    assert (runs.made, runs.calls) == ([], [])


@pytest.mark.parametrize("pr_head", [None, ""])
def test_pull_request_runs_a_row_with_no_head_does_not_wait(tmp_path, pr_head):
    """Point 9: a row has to have a head: none or empty does not wait."""
    make_board()
    waiting(650, pr_head=pr_head, age=timedelta(hours=30))
    runs = Runs()

    outcome = Host(tmp_path).run(transport=runs)

    assert (pr_check()["outcome"], pr_check()["detail"]) == (watch.PASS, "")
    assert (outcome.code, outcome.kind) == (0, "active")
    assert (runs.made, runs.calls) == ([], [])


# Boards that hold no waiting row, and boards that cannot be read (points 14, 15 and 17b).

BEFORE_PULL_REQUESTS = (
    "CREATE TABLE kanban_deliveries (id INTEGER PRIMARY KEY AUTOINCREMENT, source_task_id TEXT NOT NULL, "
    "source_head TEXT NOT NULL, integration_task_id TEXT, approval_run_id INTEGER, "
    "created_at INTEGER NOT NULL, UNIQUE(source_task_id, source_head))")


def tree(root):
    """Every path under ``root``, folders too, relative and sorted."""
    return sorted(str(path.relative_to(root)) for path in root.rglob("*"))


def raw_sql(slug, *statements):
    """Plain sqlite3 statements on a board's database file, outside the kanban code (which would migrate)."""
    with closing(sqlite3.connect(board_file(slug))) as conn:
        for statement in statements:
            conn.execute(statement)
        conn.commit()


def corrupt_board(slug):
    """Make the board's database file something that is no SQLite database."""
    path = board_file(slug)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"this is no SQLite database; " * 64)
    for side in ("-journal", "-wal", "-shm"):
        Path(f"{path}{side}").unlink(missing_ok=True)


def an_empty_boards_folder():
    kanban_db.boards_root().mkdir(parents=True)


def a_default_board_with_no_row():
    make_board()


def an_empty_named_board_and_no_default_board():
    make_board("alpha")


def boards_with_no_deliveries_table():
    for slug in ("default", "alpha"):
        make_board(slug)
        raw_sql(slug, "DROP TABLE kanban_deliveries")


def a_board_from_before_the_pull_request_columns():
    make_board()
    insert_event("default", "t_650", {"repository": PR_REPO, "branch": "delivery/650", "pull_request_number": 650,
                                      "head": head(650), "state": "open"}, START - timedelta(hours=7))
    raw_sql("default", "DROP TABLE kanban_deliveries", BEFORE_PULL_REQUESTS,
            f"INSERT INTO kanban_deliveries (source_task_id, source_head, created_at)"
            f" VALUES ('t_650', 'abc', {epoch(START)})")


def a_listed_board_with_no_database_file():
    make_board()
    kanban_db.write_board_metadata("ghost", name="Ghost")


def test_pull_request_runs_a_missing_boards_folder_passes_and_makes_no_call(tmp_path):
    """Points 14, 15 and 22: no board database and no boards folder at all: no row waits, the item passes, no
    GitHub call is made and the watch makes no board and no folder."""
    root = kanban_db.kanban_home()
    assert not (root / "kanban.db").exists() and not (root / "kanban").exists()
    before = tree(root)
    runs = Runs()

    outcome = Host(tmp_path).run(transport=runs)

    assert (pr_check()["outcome"], pr_check()["detail"]) == (watch.PASS, "")
    assert (outcome.code, outcome.kind) == (0, "active")
    assert (runs.made, runs.calls) == ([], [])
    assert [path for path in set(tree(root)) - set(before) if "kanban" in path] == []


@pytest.mark.parametrize("build", [
    an_empty_boards_folder, a_default_board_with_no_row, an_empty_named_board_and_no_default_board,
    boards_with_no_deliveries_table, a_board_from_before_the_pull_request_columns,
    a_listed_board_with_no_database_file], ids=lambda build: build.__name__)
def test_pull_request_runs_a_board_with_no_deliveries_table_or_row_passes_and_makes_no_call(tmp_path, build):
    """Point 14: an empty boards folder, a board with no row, a board with no kanban_deliveries table or with
    that table from before the pull request columns, and a listed board with no database file: no row waits,
    so the item passes and no GitHub call is made."""
    build()
    runs = Runs()

    outcome = Host(tmp_path).run(transport=runs)

    assert (pr_check()["outcome"], pr_check()["detail"]) == (watch.PASS, "")
    assert (outcome.code, outcome.kind) == (0, "active")
    assert (runs.made, runs.calls) == ([], [])


@pytest.mark.parametrize("slug", ["default", "alpha"])
def test_pull_request_runs_a_board_that_is_no_database_gives_unknown_and_makes_no_call(tmp_path, slug):
    """Points 14 and 17b: one board's file that SQLite cannot open as a database gives no verdict: the item is
    unknown with the fixed detail, a first run gives no message, and no GitHub call is made."""
    make_board()
    make_board("alpha")
    corrupt_board(slug)
    runs = Runs()

    outcome = Host(tmp_path).run(transport=runs)

    assert pr_check() == {"name": "pull_request_runs", "label": PR_LABEL, "outcome": watch.UNKNOWN,
                          "detail": PR_BOARD_UNREAD, "method": "read", "path": "", "status": None, "code": None,
                          "at": START.isoformat()}
    assert (outcome.code, outcome.kind, outcome.text) == (0, None, "")
    assert saved()["state"] == watch.UNKNOWN
    assert (runs.made, runs.calls) == ([], [])


@pytest.mark.parametrize("error", [
    sqlite3.OperationalError("unable to open database file"), sqlite3.DatabaseError("file is not a database"),
    OSError(5, "input/output error"), RuntimeError("boom"), ValueError("bad value")],
    ids=lambda error: type(error).__name__)
def test_pull_request_runs_a_board_read_that_raises_gives_unknown_and_makes_no_call(tmp_path, monkeypatch, error):
    """Points 14 and 17b: the read-only open of a board raises, whatever it raises: unknown, never a pass or a
    failure, although a row waits in the board."""
    make_board()
    waiting(650)
    runs = Runs()

    def raising(path):
        raise error

    monkeypatch.setattr(watch, "_read_only", raising)

    outcome = Host(tmp_path).run(transport=runs)

    assert (pr_check()["outcome"], pr_check()["detail"]) == (watch.UNKNOWN, PR_BOARD_UNREAD)
    assert (outcome.code, outcome.kind, outcome.text) == (0, None, "")
    assert (runs.made, runs.calls) == ([], [])


@pytest.mark.parametrize("error", [
    OSError(13, "permission denied"), ValueError("bad slug"), RuntimeError("boom"),
    sqlite3.DatabaseError("file is not a database")], ids=lambda error: type(error).__name__)
def test_pull_request_runs_a_boards_listing_that_raises_gives_unknown_and_makes_no_call(tmp_path, monkeypatch, error):
    """Points 14 and 17b: the listing of the boards raises: unknown, and nothing is read."""
    make_board()
    waiting(650)
    runs = Runs()

    def raising(*args, **kwargs):
        raise error

    monkeypatch.setattr(kanban_db, "list_boards", raising)

    outcome = Host(tmp_path).run(transport=runs)

    assert (pr_check()["outcome"], pr_check()["detail"]) == (watch.UNKNOWN, PR_BOARD_UNREAD)
    assert (outcome.code, outcome.kind, outcome.text) == (0, None, "")
    assert (runs.made, runs.calls) == ([], [])


def test_pull_request_runs_a_board_with_no_events_table_gives_unknown_and_makes_no_call(tmp_path):
    """Point 14: the events of a waiting row cannot be read when the board has no task_events table."""
    make_board()
    waiting(650)
    raw_sql("default", "DROP TABLE task_events")
    runs = Runs()

    outcome = Host(tmp_path).run(transport=runs)

    assert (pr_check()["outcome"], pr_check()["detail"]) == (watch.UNKNOWN, PR_BOARD_UNREAD)
    assert (outcome.code, outcome.kind, outcome.text) == (0, None, "")
    assert (runs.made, runs.calls) == ([], [])


@pytest.mark.parametrize("matching", [True, False], ids=["after a matching event", "with no matching event"])
@pytest.mark.parametrize("payload", ["", "{", "not json", "{\x00}", '{"head": '],
                         ids=["empty", "open brace", "text", "NUL", "cut off"])
def test_pull_request_runs_an_event_of_the_row_that_is_no_json_gives_unknown_and_makes_no_call(
        tmp_path, payload, matching):
    """Point 14: a delivery_published event of the row's own card whose payload is no JSON cannot be read:
    unknown, whether or not an older event names the head."""
    make_board()
    waiting(650, event=matching)
    insert_event("default", "t_650", payload, START - HOUR)
    runs = Runs()

    outcome = Host(tmp_path).run(transport=runs)

    assert (pr_check()["outcome"], pr_check()["detail"]) == (watch.UNKNOWN, PR_BOARD_UNREAD)
    assert (outcome.code, outcome.kind, outcome.text) == (0, None, "")
    assert (runs.made, runs.calls) == ([], [])


def test_pull_request_runs_an_event_of_another_card_or_kind_that_is_no_json_is_not_read(tmp_path):
    """Point 10: only the delivery_published events of the row's source card matter: a payload that is no
    JSON on another card, or of another kind, is no event of the row, so the row is read as usual."""
    make_board()
    pr_head = waiting(650)
    insert_event("default", "t_other", "not json", START - HOUR)
    insert_event("default", "t_650", "{", START - HOUR, kind="comment")
    insert_event("default", "t_650", "", START - HOUR, kind="delivery_refused")
    runs = Runs()

    Host(tmp_path).run(transport=runs)

    assert (pr_check()["outcome"], pr_check()["detail"]) == (watch.FAIL, pr_detail(pr_clause(650, 7)))
    assert runs.calls == [runs_call(pr_head)]


@pytest.mark.parametrize("stamp", ["abc", "", 12.5, "7 h"], ids=["text", "empty text", "float", "text with a digit"])
def test_pull_request_runs_an_event_time_that_is_no_integer_gives_unknown_and_makes_no_call(tmp_path, stamp):
    """Point 14: the time of the event that names the head has to be an integer; any other value is an event
    that cannot be read (a NULL is refused by the table itself, which declares the column NOT NULL)."""
    make_board()
    waiting(650, event=False)
    insert_event("default", "t_650", {"repository": PR_REPO, "branch": "delivery/650", "pull_request_number": 650,
                                      "head": head(650), "state": "open"}, stamp)
    runs = Runs()

    outcome = Host(tmp_path).run(transport=runs)

    assert (pr_check()["outcome"], pr_check()["detail"]) == (watch.UNKNOWN, PR_BOARD_UNREAD)
    assert (outcome.code, outcome.kind, outcome.text) == (0, None, "")
    assert (runs.made, runs.calls) == ([], [])


@pytest.mark.parametrize("stamp", [0, -1, -3600])
def test_pull_request_runs_an_event_time_of_zero_or_below_is_a_valid_age(tmp_path, stamp):
    """Point 10: zero and negative times are integers: the head is that old (whole hours since then), it is read
    and, with no run, the item fails."""
    make_board()
    pr_head = waiting(650, event=False)
    insert_event("default", "t_650", {"repository": PR_REPO, "branch": "delivery/650", "pull_request_number": 650,
                                      "head": pr_head, "state": "open"}, stamp)
    runs = Runs()

    Host(tmp_path).run(transport=runs)

    hours = (epoch(START) - stamp) // 3600
    assert (pr_check()["outcome"], pr_check()["detail"]) == (watch.FAIL, pr_detail(pr_clause(650, hours)))
    assert runs.calls == [runs_call(pr_head)]


@pytest.mark.parametrize("repository", [UNSET, None, "", 7, [PR_REPO], {"name": PR_REPO}],
                         ids=["no key", "null", "empty", "number", "list", "mapping"])
def test_pull_request_runs_a_receipt_with_no_repository_gives_unknown_and_makes_no_call(tmp_path, repository):
    """Points 5 and 14: the repository of an old row comes from its receipt, the event that names its head
    and its pull request; a receipt that holds no repository text cannot be read: unknown, no call."""
    make_board()
    waiting(650, repository=repository)
    runs = Runs()

    outcome = Host(tmp_path).run(transport=runs)

    assert (pr_check()["outcome"], pr_check()["detail"]) == (watch.UNKNOWN, PR_BOARD_UNREAD)
    assert (outcome.code, outcome.kind, outcome.text) == (0, None, "")
    assert (runs.made, runs.calls) == ([], [])


@pytest.mark.parametrize("repository", ["nope", "a/b/c", "../etc/passwd", "mtbitcr/..", "mtbitcr/héros",
                                        "mtbitcr/hermes-agent\x00", "owner/repo name"],
                         ids=["no slash", "two slashes", "path", "dots", "multibyte", "NUL", "space"])
def test_pull_request_runs_a_repository_the_transport_refuses_gives_unknown_and_makes_no_call(
        tmp_path, monkeypatch, repository):
    """Points 11 and 14: with no transport given, the item makes the real read-only GitHub transport, which
    refuses a repository that is no owner/name before any token is asked or any request is sent: unknown."""
    make_board()
    waiting(650, repository=repository)
    sent = []
    monkeypatch.setattr(github, "_exchange", lambda *args, **kwargs: sent.append(args) or (200, {}, None))

    outcome = Host(tmp_path).run()

    assert (pr_check()["outcome"], pr_check()["detail"]) == (watch.UNKNOWN, PR_RUNS_UNREAD)
    assert (outcome.code, outcome.kind, outcome.text) == (0, None, "")
    assert sent == []


JUNK_HEADS = [
    pytest.param("a" * 39, id="39 characters"), pytest.param("a" * 41, id="41 characters"),
    pytest.param("g" * 40, id="not hexadecimal"), pytest.param("A" * 40, id="uppercase"),
    pytest.param(" " + "a" * 39, id="leading space"), pytest.param("a" * 40 + "\n", id="trailing newline"),
    pytest.param("é" * 40, id="multibyte"), pytest.param("a" * 39 + "\x00", id="NUL"),
    pytest.param("refs/heads/main", id="a ref"), pytest.param("a" * 20 + " " + "a" * 19, id="inner space"),
]


@pytest.mark.parametrize("junk", JUNK_HEADS)
def test_pull_request_runs_a_head_that_is_not_40_lowercase_hexadecimal_gives_unknown_and_makes_no_call(
        tmp_path, junk):
    """Points 11 and 14: an old head that the runs listing would refuse is no read the item may make: unknown
    with no GitHub call."""
    make_board()
    waiting(650, pr_head=junk)
    runs = Runs()

    outcome = Host(tmp_path).run(transport=runs)

    assert (pr_check()["outcome"], pr_check()["detail"]) == (watch.UNKNOWN, PR_RUNS_UNREAD)
    assert (outcome.code, outcome.kind, outcome.text) == (0, None, "")
    assert runs.calls == []


TRANSPORT_ERRORS = [
    pytest.param(github.GitHubTransportError("app_key_unavailable"), id="app key unavailable"),
    pytest.param(github.GitHubTransportError("token_request_failed"), id="token request failed"),
    pytest.param(github.GitHubTransportError("token_scope_mismatch"), id="token scope mismatch"),
    pytest.param(github.GitHubTransportError("network_error"), id="network error"),
    pytest.param(github.GitHubTransportError("endpoint_not_allowed"), id="endpoint not allowed"),
    pytest.param(RuntimeError("boom"), id="RuntimeError"), pytest.param(OSError(101, "no route"), id="OSError"),
    pytest.param(ValueError("bad value"), id="ValueError"), pytest.param(KeyError("key"), id="KeyError"),
    pytest.param(TimeoutError("slow"), id="TimeoutError"),
]


@pytest.mark.parametrize("error", TRANSPORT_ERRORS)
def test_pull_request_runs_a_transport_that_cannot_be_made_gives_unknown(tmp_path, error):
    """Points 14 and 17c: the transport (and with it the token call) fails before a request: unknown, a first
    run gives no message."""
    make_board()
    waiting(650)
    runs = Runs(factory_error=error)

    outcome = Host(tmp_path).run(transport=runs)

    assert (pr_check()["outcome"], pr_check()["detail"]) == (watch.UNKNOWN, PR_RUNS_UNREAD)
    assert (outcome.code, outcome.kind, outcome.text) == (0, None, "")
    assert (runs.made, runs.calls) == ([PR_REPO], [])


@pytest.mark.parametrize("error", TRANSPORT_ERRORS)
def test_pull_request_runs_a_runs_read_that_raises_gives_unknown(tmp_path, error):
    """Points 14 and 17c: the runs read (and with it the token call) raises: unknown, after one request."""
    make_board()
    pr_head = waiting(650)
    runs = Runs(default=error)

    outcome = Host(tmp_path).run(transport=runs)

    assert (pr_check()["outcome"], pr_check()["detail"]) == (watch.UNKNOWN, PR_RUNS_UNREAD)
    assert (outcome.code, outcome.kind, outcome.text) == (0, None, "")
    assert runs.calls == [runs_call(pr_head)]


VALID_DATA = {"total_count": 0, "workflow_runs": []}


def answered(data, status=200):
    return {"status": status, "data": data}


MALFORMED_REPLIES = [
    pytest.param(None, id="none"), pytest.param([], id="list"), pytest.param("ok", id="text"),
    pytest.param({}, id="empty mapping"), pytest.param({"status": 200}, id="no data"),
    pytest.param({"data": VALID_DATA}, id="no status"),
    pytest.param(answered(None, 404), id="404 with no data"), pytest.param(answered(VALID_DATA, 404), id="404 with data"),
    pytest.param(answered(VALID_DATA, 500), id="500 with data"),
    pytest.param(answered(VALID_DATA, "200"), id="text status"),
    pytest.param(answered(None), id="data none"), pytest.param(answered([]), id="data list"),
    pytest.param(answered("text"), id="data text"), pytest.param(answered({}), id="data empty mapping"),
    pytest.param(answered({"workflow_runs": []}), id="no total_count"),
    pytest.param(answered({"total_count": "0", "workflow_runs": []}), id="text total_count"),
    pytest.param(answered({"total_count": 0.0, "workflow_runs": []}), id="float total_count"),
    pytest.param(answered({"total_count": None, "workflow_runs": []}), id="null total_count"),
    pytest.param(answered({"total_count": False, "workflow_runs": []}), id="false total_count"),
    pytest.param(answered({"total_count": True, "workflow_runs": []}), id="true total_count"),
    pytest.param(answered({"total_count": -1, "workflow_runs": []}), id="negative total_count"),
    pytest.param(answered({"total_count": 0}), id="no workflow_runs"),
    pytest.param(answered({"total_count": 0, "workflow_runs": None}), id="null workflow_runs"),
    pytest.param(answered({"total_count": 1, "workflow_runs": {}}), id="mapping workflow_runs"),
    pytest.param(answered({"total_count": 1, "workflow_runs": "[]"}), id="text workflow_runs"),
    pytest.param(answered({"total_count": 1, "workflow_runs": ({"id": 1},)}), id="tuple workflow_runs"),
]


@pytest.mark.parametrize("reply", MALFORMED_REPLIES)
def test_pull_request_runs_a_malformed_listing_gives_unknown(tmp_path, reply):
    """Points 14 and 17c: a reply that is no 200 answer with a mapping that holds an integer total_count and a
    list workflow_runs gives no verdict: unknown after one request, never a pass and never a failure."""
    make_board()
    pr_head = waiting(650)
    runs = Runs(default=reply)

    outcome = Host(tmp_path).run(transport=runs)

    assert (pr_check()["outcome"], pr_check()["detail"]) == (watch.UNKNOWN, PR_RUNS_UNREAD)
    assert (outcome.code, outcome.kind, outcome.text) == (0, None, "")
    assert runs.calls == [runs_call(pr_head)]


def test_pull_request_runs_an_unknown_run_keeps_the_failing_state_says_nothing_and_the_recovery_counts_it(tmp_path):
    """Points 3 and 14: an alert at 09:00; two runs with no verdict (10:00 and 11:00) say nothing and keep the
    failing state and its start; a run that finds a run for the head at 12:00 gives the one recovery, which
    counts the failure from 09:00; the run after it is silent."""
    make_board()
    pr_head = waiting(650, age=timedelta(hours=7))
    host = Host(tmp_path)

    alert = host.run(transport=Runs())
    assert alert.kind == "alert"
    for _ in range(2):
        quiet = host.run(transport=Runs(default=github.GitHubTransportError("network_error")))
        assert (pr_check()["outcome"], pr_check()["detail"]) == (watch.UNKNOWN, PR_RUNS_UNREAD)
        assert (quiet.code, quiet.kind, quiet.text) == (0, None, "")
        assert (saved()["state"], saved()["failing"], saved()["since"]) == (
            watch.FAILING, ["pull_request_runs"], START.isoformat())
    recovery = host.run(transport=Runs({pr_head: listing(1, "completed")}))
    silent = host.run(transport=Runs({pr_head: listing(1, "completed")}))

    assert (recovery.code, recovery.kind) == (0, "recovery")
    assert recovery.text == ("Owner actions check: all checks pass again. The failure lasted 3 h "
                             "(2026-10-05 09:00 UTC to 2026-10-05 12:00 UTC).")
    assert (silent.code, silent.kind, silent.text) == (0, None, "")
    assert (saved()["state"], saved()["failing"], saved()["since"]) == (watch.OK, [], None)


def test_pull_request_runs_an_unknown_run_keeps_the_ok_state_and_a_later_failure_alerts_once(tmp_path):
    """Points 3 and 14: a passing run (09:00), a run with no verdict (10:00: no message, state ok), then the
    head has no run (11:00): one alert whose line gives the age of that run, and silence after it."""
    make_board()
    pr_head = waiting(650, age=timedelta(hours=7))
    host = Host(tmp_path)

    first = host.run(transport=Runs({pr_head: listing(1, "queued")}))
    assert first.kind == "active"
    unknown = host.run(transport=Runs(default=github.GitHubTransportError("token_request_failed")))
    assert (unknown.code, unknown.kind, unknown.text) == (0, None, "")
    assert (saved()["state"], saved()["failing"]) == (watch.OK, [])
    failure = host.run(transport=Runs())
    again = host.run(transport=Runs())

    assert (failure.code, failure.kind) == (0, "alert")
    assert failure.text == (f"Owner actions check: 1 failing since 2026-10-05 11:00 UTC.\n"
                            f"- {PR_LABEL}: {pr_detail(pr_clause(650, 9))}")
    assert (again.code, again.kind, again.text) == (0, None, "")


def test_pull_request_runs_a_first_run_with_no_verdict_says_nothing_and_the_next_run_with_one_is_the_first_message(
        tmp_path):
    """Point 14: with nothing recorded, a run whose item has no verdict records the state unknown and says
    nothing; the next passing run is the first message, which counts the new item among the checks."""
    make_board()
    pr_head = waiting(650)
    host = Host(tmp_path)

    first = host.run(transport=Runs(default=RuntimeError("boom")))
    assert (first.code, first.kind, first.text) == (0, None, "")
    assert (saved()["state"], saved()["failing"], saved()["announced"]) == (watch.UNKNOWN, [], None)
    second = host.run(transport=Runs({pr_head: listing(1, "completed")}))

    assert (second.code, second.kind) == (0, "active")
    assert second.text == (f"Owner actions hourly check is now active for profile default: all {len(PR_NAMES)} "
                           "checks pass. One message follows when a check fails and one when it is fixed.")


def test_pull_request_runs_a_confirmed_head_without_a_run_fails_although_another_read_failed(tmp_path):
    """Where the facts are silent: an old head confirmed without a run fails the item, naming only the
    confirmed pull requests, although the read of another old head failed in the same pass."""
    make_board()
    waiting(650, age=timedelta(hours=7))
    broken = waiting(651, age=timedelta(hours=9))
    runs = Runs({broken: github.GitHubTransportError("network_error")})

    outcome = Host(tmp_path).run(transport=runs)

    assert (pr_check()["outcome"], pr_check()["detail"]) == (watch.FAIL, pr_detail(pr_clause(650, 7)))
    assert (outcome.code, outcome.kind) == (0, "alert")
    assert sorted(runs.heads()) == [head(650), head(651)]


def test_pull_request_runs_a_confirmed_head_without_a_run_fails_although_a_board_cannot_be_read(tmp_path):
    """Where the facts are silent: an old head confirmed without a run on one board fails the item although
    another board cannot be read."""
    make_board()
    make_board("alpha")
    pr_head = waiting(650)
    corrupt_board("alpha")
    runs = Runs()

    outcome = Host(tmp_path).run(transport=runs)

    assert (pr_check()["outcome"], pr_check()["detail"]) == (watch.FAIL, pr_detail(pr_clause(650, 7)))
    assert (outcome.code, outcome.kind) == (0, "alert")
    assert runs.calls == [runs_call(pr_head)]


def test_pull_request_runs_with_no_head_confirmed_a_failed_read_is_unknown_and_never_a_pass(tmp_path):
    """Where the facts are silent: when no old head is confirmed without a run and one read failed, the item is
    unknown even though the other old head has a run."""
    make_board()
    with_run = waiting(650, age=timedelta(hours=7))
    broken = waiting(651, age=timedelta(hours=9))
    runs = Runs({with_run: listing(1, "queued"), broken: github.GitHubTransportError("token_request_failed")})

    outcome = Host(tmp_path).run(transport=runs)

    assert (pr_check()["outcome"], pr_check()["detail"]) == (watch.UNKNOWN, PR_RUNS_UNREAD)
    assert (outcome.code, outcome.kind, outcome.text) == (0, None, "")
    assert sorted(runs.heads()) == [head(650), head(651)]


def test_pull_request_runs_a_board_and_a_runs_failure_together_give_the_board_text(tmp_path):
    """Where the facts are silent: with no confirmed head, a board that cannot be read and a failed read in one
    pass give the one unknown detail, the board's first."""
    make_board()
    make_board("alpha")
    broken = waiting(650)
    corrupt_board("alpha")
    runs = Runs({broken: github.GitHubTransportError("network_error")})

    outcome = Host(tmp_path).run(transport=runs)

    assert (pr_check()["outcome"], pr_check()["detail"]) == (watch.UNKNOWN, PR_BOARD_UNREAD)
    assert (outcome.code, outcome.kind, outcome.text) == (0, None, "")
    assert runs.calls == [runs_call(broken)]


# The order, the five names, the 20 reads, the shared reads and the boards that are read (points 12 and 15).


def test_pull_request_runs_the_detail_names_the_oldest_first_by_age_and_then_by_number(tmp_path):
    """Point 12: the pull requests are named oldest first by their ages (not by the hours alone, nor by number
    or board); the same age is named by ascending number; the hours are whole hours."""
    make_board()
    make_board("alpha")
    waiting(650, age=timedelta(hours=7))
    waiting(651, slug="alpha", age=timedelta(hours=30))
    waiting(671, age=timedelta(hours=11, minutes=30))
    waiting(670, age=timedelta(hours=11, minutes=10))
    waiting(660, age=timedelta(hours=8))
    waiting(655, slug="alpha", age=timedelta(hours=8))
    runs = Runs()

    Host(tmp_path).run(transport=runs)

    assert pr_check()["detail"] == pr_detail(
        pr_clause(651, 30), pr_clause(671, 11), pr_clause(670, 11), pr_clause(655, 8), pr_clause(660, 8),
        "and 1 more")
    assert sorted(runs.heads()) == sorted(head(number) for number in (650, 651, 655, 660, 670, 671))


@pytest.mark.parametrize("count, more", [(1, None), (5, None), (6, "and 1 more"), (7, "and 2 more"),
                                         (12, "and 7 more")])
def test_pull_request_runs_the_detail_names_at_most_five_and_then_says_how_many_more(tmp_path, count, more):
    """Point 12: five names at most, oldest first, then ``and N more`` for the rest, and the hint last."""
    make_board()
    for index in reversed(range(count)):
        waiting(700 + index, age=timedelta(hours=40 - index))
    runs = Runs()

    Host(tmp_path).run(transport=runs)

    clauses = [pr_clause(700 + index, 40 - index) for index in range(min(count, 5))]
    assert pr_check()["detail"] == pr_detail(*clauses, *([more] if more else []))
    assert len(runs.calls) == count


@pytest.mark.parametrize("count", [20, 21, 25])
def test_pull_request_runs_reads_at_most_20_heads_and_the_20_oldest(tmp_path, count):
    """Point 15: with 20 old waiting rows or more, 20 calls are made, for the 20 oldest rows; the rows that are
    not read are not named."""
    make_board()
    for index in reversed(range(count)):
        waiting(800 + index, age=timedelta(hours=60 - index))
    runs = Runs()

    Host(tmp_path).run(transport=runs)

    assert len(runs.calls) == 20
    assert sorted(runs.heads()) == sorted(head(800 + index) for index in range(20))
    assert pr_check()["detail"] == pr_detail(*[pr_clause(800 + index, 60 - index) for index in range(5)],
                                             "and 15 more")


def test_pull_request_runs_22_old_rows_whose_20_oldest_have_runs_pass_with_20_calls(tmp_path):
    """Point 15: the two rows beyond the 20 oldest are not read, so nothing is known against them: the item
    passes and makes 20 calls."""
    make_board()
    answers = {}
    for index in reversed(range(22)):
        pr_head = waiting(900 + index, age=timedelta(hours=60 - index))
        if index < 20:
            answers[pr_head] = listing(1, "completed")
    runs = Runs(answers)

    outcome = Host(tmp_path).run(transport=runs)

    assert (pr_check()["outcome"], pr_check()["detail"]) == (watch.PASS, "")
    assert (outcome.code, outcome.kind) == (0, "active")
    assert sorted(runs.heads()) == sorted(head(900 + index) for index in range(20))


def test_pull_request_runs_each_old_row_with_a_run_is_read_once_and_the_item_passes(tmp_path):
    """Points 11, 13 and 15: three old rows, each with a run in some status: three calls, one for each, and a
    pass."""
    make_board()
    answers = {waiting(650 + index, age=timedelta(hours=7 + index)): listing(1, status)
               for index, status in enumerate(("queued", "in_progress", "completed"))}
    runs = Runs(answers)

    outcome = Host(tmp_path).run(transport=runs)

    assert (pr_check()["outcome"], pr_check()["detail"]) == (watch.PASS, "")
    assert (outcome.code, outcome.kind) == (0, "active")
    assert sorted(runs.heads()) == sorted(answers)


def test_pull_request_runs_rows_of_one_repository_and_head_share_one_read(tmp_path):
    """Where the facts are silent: rows (of one board or of several) that share a repository and a head share
    one read; each old one is named; a young row of that head is not named."""
    make_board()
    make_board("alpha")
    shared = waiting(650, age=timedelta(hours=9))
    waiting(651, pr_head=shared, age=timedelta(hours=8))
    waiting(652, slug="alpha", pr_head=shared, age=timedelta(hours=7))
    waiting(653, pr_head=shared, age=timedelta(hours=2))
    runs = Runs()

    Host(tmp_path).run(transport=runs)

    assert runs.calls == [runs_call(shared)]
    assert pr_check()["detail"] == pr_detail(pr_clause(650, 9), pr_clause(651, 8), pr_clause(652, 7))


def test_pull_request_runs_a_run_of_a_shared_head_passes_every_row_that_has_it(tmp_path):
    """Where the facts are silent: the one read of a shared head gives its verdict to each of its rows."""
    make_board()
    shared = waiting(650, age=timedelta(hours=9))
    waiting(651, pr_head=shared, age=timedelta(hours=8))
    runs = Runs({shared: listing(2, "queued", "completed")})

    outcome = Host(tmp_path).run(transport=runs)

    assert (pr_check()["outcome"], pr_check()["detail"]) == (watch.PASS, "")
    assert (outcome.code, outcome.kind) == (0, "active")
    assert runs.calls == [runs_call(shared)]


def test_pull_request_runs_the_same_head_in_two_repositories_is_read_in_each(tmp_path):
    """Where the facts are silent: the read is of a repository and a head: the same head of two repositories is
    read in each, and only the repository whose listing has no run is named."""
    make_board()
    shared = waiting(650, age=timedelta(hours=9), repository=PR_REPO)
    waiting(651, pr_head=shared, age=timedelta(hours=7), repository="other/repo")
    runs = Runs({("other/repo", shared): listing(1, "completed")})

    Host(tmp_path).run(transport=runs)

    assert sorted(runs.calls, key=lambda call: call[0]) == [runs_call(shared, PR_REPO), runs_call(shared, "other/repo")]
    assert (pr_check()["outcome"], pr_check()["detail"]) == (watch.FAIL, pr_detail(pr_clause(650, 9)))


def test_pull_request_runs_rows_of_every_board_are_read_and_the_archived_boards_too(tmp_path):
    """Point 14: every board of the kanban home is read: the default board, a named board and an archived
    one; the repository of each row is its own receipt's."""
    make_board()
    make_board("alpha")
    make_board("gamma")
    kanban_db.write_board_metadata("gamma", archived=True)
    waiting(650, age=timedelta(hours=7))
    waiting(651, slug="alpha", age=timedelta(hours=8), repository="other/repo")
    waiting(652, slug="gamma", age=timedelta(hours=9))
    runs = Runs()

    Host(tmp_path).run(transport=runs)

    assert pr_check()["detail"] == pr_detail(pr_clause(652, 9), pr_clause(651, 8), pr_clause(650, 7))
    assert sorted(runs.calls, key=lambda call: call[3]["head_sha"]) == [
        runs_call(head(650)), runs_call(head(651), "other/repo"), runs_call(head(652))]


# --- no write, no token, and the real transport -------------------------------------------------------

def board_bytes():
    """The bytes of every kanban database file (side files too) and board record under the kanban home."""
    root = kanban_db.kanban_home()
    return {str(path.relative_to(root)): path.read_bytes() for path in sorted(root.rglob("*"))
            if path.is_file() and (path.name.startswith("kanban.db") or path.name == "board.json")}


def written_texts(tmp_path):
    """The text of every file under the test's home and under its temporary folder, read loosely."""
    return {str(path): path.read_bytes().decode("utf-8", "replace")
            for folder in {get_hermes_home(), tmp_path} for path in folder.rglob("*") if path.is_file()}


def test_pull_request_runs_opens_each_board_read_only_runs_only_reads_and_sends_only_gets(tmp_path):
    """Points 16 and 19e: every board database the item opens is opened read-only and gets only reads; the
    listed board with no file is no problem; every request is a GET of the runs listing with the head alone;
    no byte of a board changes, and the only files the run adds are the watch's own state and reports."""
    from urllib.parse import unquote, urlsplit

    a_listed_board_with_no_database_file()
    make_board("alpha")
    waiting(650)
    waiting(651, slug="alpha", age=timedelta(hours=9))
    home = get_hermes_home()
    files, listed = board_bytes(), set(tree(home))
    opened, connect = [], sqlite3.connect

    def spy(database, *args, **options):
        connection = connect(database, *args, **options)
        opened.append({"database": str(database), "options": options, "statements": []})
        connection.set_trace_callback(opened[-1]["statements"].append)
        return connection

    runs = Runs({head(650): listing(1, "completed")})
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sqlite3, "connect", spy)
        Host(tmp_path).run(transport=runs)

    boards = [entry for entry in opened if "kanban.db" in entry["database"]]
    paths = {Path(unquote(urlsplit(entry["database"]).path)).resolve() for entry in boards}
    assert {board_file("default").resolve(), board_file("alpha").resolve()} <= paths
    assert paths <= {board_file(slug).resolve() for slug in ("default", "alpha", "ghost")}
    assert all(entry["database"].endswith("?mode=ro") and entry["options"].get("uri") is True for entry in boards)
    statements = [statement for entry in boards for statement in entry["statements"]]
    assert statements
    assert all(statement.split()[:1] in (["SELECT"], ["PRAGMA"], ["WITH"]) for statement in statements)
    assert sorted(runs.calls, key=lambda call: call[3]["head_sha"]) == [runs_call(head(650)), runs_call(head(651))]
    assert (pr_check()["outcome"], pr_check()["detail"]) == (watch.FAIL, pr_detail(pr_clause(651, 9)))
    assert board_bytes() == files
    created = set(tree(home)) - listed
    assert {watch.STATE_FILE, watch.REPORT_FILE} <= created <= {
        watch.STATE_FILE, watch.REPORT_FILE, watch.LAST_FAILURE_FILE}


def test_pull_request_runs_a_write_on_the_connection_the_item_reads_with_fails_and_changes_no_verdict(
        tmp_path, monkeypatch):
    """Points 16 and 19e: a write on the item's own board connection fails after a successful open, and the
    item reads on as before, with every board byte as it was."""
    make_board()
    waiting(650)
    files, refusals, opener = board_bytes(), [], watch._read_only

    def probing(path):
        connection = opener(path)
        try:
            connection.execute("INSERT INTO task_events (task_id, run_id, kind, payload, created_at)"
                               " VALUES ('t_650', NULL, 'delivery_published', '{}', 1)")
        except sqlite3.OperationalError as error:
            refusals.append(str(error))
        else:
            refusals.append("written")
        return connection

    monkeypatch.setattr(watch, "_read_only", probing)
    runs = Runs()

    Host(tmp_path).run(transport=runs)

    assert refusals and all("readonly" in refusal for refusal in refusals)
    assert (pr_check()["outcome"], pr_check()["detail"]) == (watch.FAIL, pr_detail(pr_clause(650, 7)))
    assert runs.calls == [runs_call(head(650))]
    assert board_bytes() == files


SECRET_TEXT = f"Bearer {FAKE_TOKEN} read from {FAKE_KEY_PATH}"
SECRETS = (FAKE_TOKEN, FAKE_KEY_PATH, "app-private-key.pem")
LEAKS = [
    pytest.param(lambda: Runs(factory_error=RuntimeError(SECRET_TEXT)), id="the transport cannot be made"),
    pytest.param(lambda: Runs(default=RuntimeError(SECRET_TEXT)), id="the read raises"),
    pytest.param(lambda: Runs(default=github.GitHubTransportError(SECRET_TEXT)), id="the transport refuses"),
    pytest.param(lambda: Runs(default=answered({"total_count": SECRET_TEXT, "workflow_runs": [SECRET_TEXT]})),
                 id="a listing of the wrong types"),
    pytest.param(lambda: Runs(default=answered({"message": SECRET_TEXT, "token": FAKE_TOKEN}, 401)),
                 id="a refusal with a body"),
    pytest.param(lambda: Runs(default=SECRET_TEXT), id="a reply that is text"),
    pytest.param(lambda: Runs(default=answered({"total_count": 0, "workflow_runs": [], "token": FAKE_TOKEN,
                                                "key_path": FAKE_KEY_PATH, "message": SECRET_TEXT})),
                 id="no run, and secrets beside the listing"),
    pytest.param(lambda: Runs({head(650): NO_RUN}, default=RuntimeError(SECRET_TEXT)),
                 id="a head with no run and a read that raises"),
]


@pytest.mark.parametrize("make_runs", LEAKS)
def test_pull_request_runs_prints_logs_and_stores_no_token_no_key_path_and_no_response_body(
        tmp_path, capsys, caplog, make_runs):
    """Points 16 and 19e: whatever the transport raises or answers, with a token, a key path and a body in it,
    none of them is in the message, the report, the state file, any file of the home, the output or the log."""
    make_board()
    waiting(650)
    waiting(651, age=timedelta(hours=9))
    caplog.set_level(logging.DEBUG)

    outcome = Host(tmp_path).run(transport=make_runs())

    out, err = capsys.readouterr()
    assert pr_check()["outcome"] in (watch.FAIL, watch.UNKNOWN)
    assert pr_check()["detail"] != ""
    everywhere = {"message": outcome.text, "stdout": out, "stderr": err, "log": caplog.text,
                  **written_texts(tmp_path)}
    assert {where for where, text in everywhere.items() if any(secret in text for secret in SECRETS)} == set()


def github_reply(statuses):
    """What GitHub answers to the runs listing, as the transport's network layer returns it: one run for each
    status, with fields the transport drops."""
    runs = [{"id": 26000000000 + index, "name": "CI", "event": "pull_request", "status": status,
             "conclusion": "success" if status == "completed" else None,
             "html_url": f"https://github.com/{PR_REPO}/actions/runs/{26000000000 + index}"}
            for index, status in enumerate(statuses)]
    return 200, {"total_count": len(runs), "workflow_runs": runs}, False


def real_network(monkeypatch, read, mint=None):
    """The real read-only GitHub transport over a synthetic network: ``read`` answers each runs listing
    (given its target), the token call is answered with ``mint`` (default: a token for the one repository
    and the step's own permissions), the App's key is never read, and each exchange is recorded."""
    sent = []

    def exchange(method, target, authorization, payload=None):
        sent.append((method, target, authorization, payload))
        if method == "POST":
            return mint or (201, {"token": FAKE_TOKEN, "expires_at": "2026-10-05T10:00:00Z",
                                  "permissions": dict(github.STEP_PERMISSIONS["read_checks"]),
                                  "repositories": [{"full_name": PR_REPO}]}, None)
        reply = read(target)
        if isinstance(reply, BaseException):
            raise reply
        return reply

    monkeypatch.setattr(github, "_exchange", exchange)
    monkeypatch.setattr(github, "_app_jwt", lambda key_path: "fake.app.jwt")
    return sent


def test_pull_request_runs_with_no_synthetic_transport_reads_through_the_real_read_checks_transport(
        tmp_path, monkeypatch):
    """Points 6, 11 and 16: by default the item makes the real read-only transport for the receipt's repository
    (one for the pass, so one token call), and its allowlist admits the item's one request, the runs listing
    of a head with nothing else; the listing's count and runs reach the item through the transport's own
    projection."""
    make_board()
    waiting(650)
    waiting(651, age=timedelta(hours=9))
    made = []

    class Spy(github.GitHubTransport):
        def __init__(self, step, repository, **options):
            made.append((step, repository, options))
            super().__init__(step, repository, **options)

    monkeypatch.setattr(github, "GitHubTransport", Spy)
    replies = {head(650): github_reply(["queued", "completed"]), head(651): github_reply([])}
    sent = real_network(monkeypatch, lambda target: replies[target.rsplit("head_sha=", 1)[1]])

    Host(tmp_path).run()

    assert (pr_check()["outcome"], pr_check()["detail"]) == (watch.FAIL, pr_detail(pr_clause(651, 9)))
    assert made == [("read_checks", PR_REPO, {})]
    assert [call for call in sent if call[0] == "POST"] == [
        ("POST", f"/app/installations/{github.INSTALLATION_ID}/access_tokens", "Bearer fake.app.jwt",
         {"repositories": ["hermes-agent"], "permissions": dict(github.STEP_PERMISSIONS["read_checks"])})]
    assert sorted(call for call in sent if call[0] == "GET") == [
        ("GET", f"/repos/{PR_REPO}/actions/runs?head_sha={head(number)}", f"Bearer {FAKE_TOKEN}", None)
        for number in (650, 651)]


def test_pull_request_runs_a_failed_token_call_gives_unknown_after_the_token_request_alone(
        tmp_path, monkeypatch, capsys, caplog):
    """Points 14 and 17c: through the real transport, a token call that GitHub refuses gives unknown, no read
    follows it, and the refusal's body is shown nowhere."""
    make_board()
    waiting(650)
    caplog.set_level(logging.DEBUG)
    sent = real_network(monkeypatch, lambda target: github_reply([]),
                        mint=(401, {"message": f"Bad credentials {SECRET_TEXT}", "token": FAKE_TOKEN}, None))

    outcome = Host(tmp_path).run()

    out, err = capsys.readouterr()
    assert (pr_check()["outcome"], pr_check()["detail"]) == (watch.UNKNOWN, PR_RUNS_UNREAD)
    assert [(call[0], call[1]) for call in sent] == [
        ("POST", f"/app/installations/{github.INSTALLATION_ID}/access_tokens")]
    everywhere = {"message": outcome.text, "stdout": out, "stderr": err, "log": caplog.text,
                  **written_texts(tmp_path)}
    assert {where for where, text in everywhere.items() if any(secret in text for secret in SECRETS)} == set()


def test_pull_request_runs_a_missing_app_key_gives_unknown_and_shows_neither_the_key_path_nor_its_name(
        tmp_path, monkeypatch, capsys, caplog):
    """Points 14 and 16: through the real transport with no key file, the item is unknown, nothing is sent,
    and the path of the key and its file name are in no output."""
    from hermes_constants import get_default_hermes_root

    make_board()
    waiting(650)
    key = get_default_hermes_root() / "secrets" / "github-app" / "raphael-agent-factory.pem"
    assert not key.exists()
    sent = []
    monkeypatch.setattr(github, "_exchange", lambda *args, **options: sent.append(args) or (500, None, None))
    caplog.set_level(logging.DEBUG)

    outcome = Host(tmp_path).run()

    out, err = capsys.readouterr()
    assert (pr_check()["outcome"], pr_check()["detail"]) == (watch.UNKNOWN, PR_RUNS_UNREAD)
    assert sent == []
    everywhere = {"message": outcome.text, "stdout": out, "stderr": err, "log": caplog.text,
                  **written_texts(tmp_path)}
    assert {where for where, text in everywhere.items() if str(key) in text or key.name in text} == set()


@pytest.mark.parametrize("count, asked", [(1, 1), (2, 2), (20, 20), (22, 20)])
def test_pull_request_runs_a_failed_token_call_is_made_again_by_each_next_read_of_the_repository_up_to_20(
        tmp_path, monkeypatch, count, asked):
    """Points 14 and 15: through the real transport, a token call that GitHub refuses is not kept: each further
    read of the repository asks for the token again, so there is one token call for each read and at most 20
    in a run, no runs listing is ever requested, and the item is unknown."""
    make_board()
    for number in range(650, 650 + count):
        waiting(number)
    sent = real_network(monkeypatch, lambda target: github_reply([]),
                        mint=(401, {"message": "Bad credentials"}, None))

    outcome = Host(tmp_path).run()

    assert (pr_check()["outcome"], pr_check()["detail"]) == (watch.UNKNOWN, PR_RUNS_UNREAD)
    assert (outcome.code, outcome.kind, outcome.text) == (0, None, "")
    assert [call[0] for call in sent] == ["POST"] * asked


# More inputs of the item, its hourly sequence, the state file of the previous version, a fault inside the item
# and a worker's environment (points 3, 10, 14, 16, 17 and 22).


@pytest.mark.parametrize("ensure_ascii", [True, False], ids=["escaped", "raw"])
def test_pull_request_runs_multibyte_and_nul_text_in_other_fields_of_an_event_is_read_as_usual(
        tmp_path, ensure_ascii):
    """Point 10: the head's event carries multibyte text and an escaped NUL in fields the item does not read,
    written escaped or raw: the row is read as usual and the detail holds nothing of that text."""
    make_board()
    pr_head = waiting(650, event=False)
    payload = {"repository": PR_REPO, "branch": "livraison/é650\u0000", "title": "Mise à jour 請確認",
               "pull_request_number": 650, "head": pr_head, "state": "open"}
    insert_event("default", "t_650", json.dumps(payload, ensure_ascii=ensure_ascii), START - timedelta(hours=7))
    runs = Runs()

    Host(tmp_path).run(transport=runs)

    assert (pr_check()["outcome"], pr_check()["detail"]) == (watch.FAIL, pr_detail(pr_clause(650, 7)))
    assert runs.calls == [runs_call(pr_head)]


@pytest.mark.parametrize("stored", ["x'7b7d'", "x'ff'", "CAST(x'fffe' AS TEXT)"],
                         ids=["a BLOB of valid text", "a BLOB that is no text", "text that is no UTF-8"])
def test_pull_request_runs_an_event_payload_that_is_no_readable_text_gives_unknown_and_makes_no_call(
        tmp_path, stored):
    """Point 14: a payload stored as a BLOB, or as text that is no UTF-8, is an event that cannot be read:
    unknown, whether or not an older event names the head."""
    make_board()
    waiting(650)
    raw_sql("default", "INSERT INTO task_events (task_id, run_id, kind, payload, created_at) VALUES "
                       f"('t_650', NULL, 'delivery_published', {stored}, {epoch(START - HOUR)})")
    runs = Runs()

    outcome = Host(tmp_path).run(transport=runs)

    assert (pr_check()["outcome"], pr_check()["detail"]) == (watch.UNKNOWN, PR_BOARD_UNREAD)
    assert (outcome.code, outcome.kind, outcome.text) == (0, None, "")
    assert (runs.made, runs.calls) == ([], [])


def test_pull_request_runs_hourly_runs_give_one_alert_no_repeat_and_one_recovery_when_a_run_appears(tmp_path):
    """Points 3, 17a and 22: the head of a waiting row published 7 hours before the first run has no run. The
    run at 09:00 gives the one alert; the three after it (10:00 to 12:00) say nothing although the age in the
    detail grows, because the failing set stays and the message was delivered. A run appears for the head: the
    run at 13:00 gives the one recovery (4 h), the run at 14:00 says nothing. Each run reads the head once."""
    make_board()
    pr_head = waiting(650, age=timedelta(hours=7))
    runs, host = Runs(), Host(tmp_path)
    outcomes, details = [], []

    for _ in range(4):
        outcomes.append(host.run(transport=runs))
        details.append(pr_check()["detail"])
    runs.answers[pr_head] = listing(1, "queued")
    outcomes += [host.run(transport=runs), host.run(transport=runs)]

    assert [outcome.code for outcome in outcomes] == [0] * 6
    assert [outcome.kind for outcome in outcomes] == ["alert", None, None, None, "recovery", None]
    assert messages(outcomes) == [
        f"Owner actions check: 1 failing since 2026-10-05 09:00 UTC.\n- {PR_LABEL}: {pr_detail(pr_clause(650, 7))}",
        "Owner actions check: all checks pass again. The failure lasted 4 h "
        "(2026-10-05 09:00 UTC to 2026-10-05 13:00 UTC)."]
    assert details == [pr_detail(pr_clause(650, hours)) for hours in (7, 8, 9, 10)]
    assert (saved()["state"], saved()["failing"], saved()["since"]) == (watch.OK, [], None)
    assert (runs.heads(), runs.made) == ([pr_head] * 6, [PR_REPO] * 6)


@pytest.mark.parametrize("state", PR_FINISHED)
def test_pull_request_runs_a_row_that_moves_to_a_finished_state_between_two_runs_stops_counting(tmp_path, state):
    """Point 17e: two waiting rows have no run at 09:00: one alert names both. Between two runs the older row
    moves to a finished state: the run at 10:00 names the other row alone, says nothing and reads only that
    head. When the other row finishes too, the run at 11:00 gives the one recovery (2 h) and reads nothing;
    the run after it is silent."""
    make_board()
    older, younger = waiting(651, age=timedelta(hours=8)), waiting(650, age=timedelta(hours=7))
    runs, host = Runs(), Host(tmp_path)
    outcomes, details = [], []

    for finished in (None, 651, 650, None):
        if finished is not None:
            raw_sql("default", f"UPDATE kanban_deliveries SET pull_request_state = '{state}'"
                               f" WHERE pull_request_number = {finished}")
        outcomes.append(host.run(transport=runs))
        details.append(pr_check()["detail"])

    assert [outcome.kind for outcome in outcomes] == ["alert", None, "recovery", None]
    assert messages(outcomes) == [
        f"Owner actions check: 1 failing since 2026-10-05 09:00 UTC.\n"
        f"- {PR_LABEL}: {pr_detail(pr_clause(651, 8), pr_clause(650, 7))}",
        "Owner actions check: all checks pass again. The failure lasted 2 h "
        "(2026-10-05 09:00 UTC to 2026-10-05 11:00 UTC)."]
    assert details == [pr_detail(pr_clause(651, 8), pr_clause(650, 7)), pr_detail(pr_clause(650, 8)), "", ""]
    assert runs.heads() == [older, younger, younger]
    assert (saved()["state"], saved()["failing"], saved()["since"]) == (watch.OK, [], None)


PREVIOUS_VERSION_STATE = dict(SERVER_1_STATE, last_run=(START - HOUR).isoformat())


def store_previous_version_state(**changes):
    """The state file as the watch wrote it before this item, with ``changes``; returns what was written."""
    state = dict(PREVIOUS_VERSION_STATE, **changes)
    watch.state_path().write_text(json.dumps(state), encoding="utf-8")
    return state


def test_pull_request_runs_the_state_file_of_the_previous_version_is_read_and_a_run_with_nothing_waiting_is_silent(
        tmp_path):
    """Points 3 and 16: the state file written before this item (an ok state with a settled recovery) is read as
    it is: a run with no waiting row says nothing, adds the one passing result to the report, and leaves every
    state field as it was but the time of the run."""
    before = store_previous_version_state()
    make_board()
    runs = Runs()

    outcome = Host(tmp_path).run(transport=runs)

    assert (outcome.code, outcome.kind, outcome.text) == (0, None, "")
    assert saved() == dict(before, last_run=START.isoformat())
    assert [check["name"] for check in reported()["checks"]] == PR_NAMES
    assert (pr_check()["outcome"], runs.made, runs.calls) == (watch.PASS, [], [])


def test_pull_request_runs_the_state_file_of_the_previous_version_gets_the_item_by_one_alert_and_no_repeat(tmp_path):
    """Points 3 and 17a: the same state file and an old head with no run: the item joins the failing set by
    the one alert, the next run says nothing, and the state keeps the fields of the previous version."""
    store_previous_version_state()
    make_board()
    waiting(650)
    host = Host(tmp_path)

    first, second = host.run(transport=Runs()), host.run(transport=Runs())

    assert (first.code, first.kind) == (0, "alert")
    assert first.text == (f"Owner actions check: 1 failing since 2026-10-05 09:00 UTC.\n"
                          f"- {PR_LABEL}: {pr_detail(pr_clause(650, 7))}")
    assert (second.code, second.kind, second.text) == (0, None, "")
    assert set(saved()) == V1_FIELDS
    assert (saved()["state"], saved()["failing"], saved()["since"]) == (
        watch.FAILING, ["pull_request_runs"], START.isoformat())


def test_pull_request_runs_a_failing_state_of_the_previous_version_gets_one_update_when_the_item_joins_and_leaves(
        tmp_path):
    """Points 3 and 17: the previous version's state has the decisions check failing since 06:00. The item fails
    too: the failing set changes, so one update names both checks. A run appears for the head: one update
    names the decisions check alone and says the item is fixed. No alert and no recovery."""
    began = START - 3 * HOUR
    store_previous_version_state(
        state=watch.FAILING, failing=["decisions"], since=began.isoformat(),
        announced={"text": "Owner actions check: 1 failing since 2026-10-05 06:00 UTC.", "at": began.isoformat(),
                   "settled": True})
    make_board()
    pr_head = waiting(650)
    host = Host(tmp_path)
    host.refuse(decisions_probe(), 403, "route_not_allowed")

    joined = host.run(transport=Runs())
    left = host.run(transport=Runs({pr_head: listing(1, "completed")}))

    lines = joined.text.splitlines()
    assert (joined.code, joined.kind) == (0, "update")
    assert len(lines) == 3
    assert lines[0] == "Owner actions check update: 2 failing (since 2026-10-05 06:00 UTC)."
    assert lines[1].startswith(f"- {decisions_probe().label}: ")
    assert lines[2] == f"- {PR_LABEL}: {pr_detail(pr_clause(650, 7))}"
    assert (left.code, left.kind) == (0, "update")
    assert left.text.startswith("Owner actions check update: 1 failing (since 2026-10-05 06:00 UTC).\n"
                                f"- {decisions_probe().label}: ")
    assert left.text.endswith(f"\nFixed: {PR_LABEL}")
    assert (saved()["state"], saved()["failing"]) == (watch.FAILING, ["decisions"])


@pytest.mark.parametrize("fault_in", ["_pull_request_runs_verdict", "_head_has_run"])
@pytest.mark.parametrize("error", [
    pytest.param(RuntimeError("boom"), id="RuntimeError"), pytest.param(KeyError("slug"), id="KeyError"),
    pytest.param(TypeError("bad type"), id="TypeError"), pytest.param(ImportError("no module"), id="ImportError"),
    pytest.param(RuntimeError(SECRET_TEXT), id="secrets in the text")])
def test_pull_request_runs_a_fault_the_item_does_not_foresee_gives_unknown_and_changes_no_other_check(
        tmp_path, monkeypatch, capsys, caplog, fault_in, error):
    """Points 14 and 16: whatever else goes wrong inside the item, the run still ends: the item is unknown with
    a fixed text that shows nothing of the fault, no other check changes, nothing is said and the stored state
    is kept."""
    make_board()
    pr_head = waiting(650)
    caplog.set_level(logging.DEBUG)
    host = Host(tmp_path)
    assert host.run(transport=Runs({pr_head: listing(1, "queued")})).kind == "active"

    def raising(*args, **kwargs):
        raise error

    monkeypatch.setattr(watch, fault_in, raising)
    outcome = host.run(transport=Runs())

    out, err = capsys.readouterr()
    assert (outcome.code, outcome.kind, outcome.text) == (0, None, "")
    assert pr_check() == {"name": "pull_request_runs", "label": PR_LABEL, "outcome": watch.UNKNOWN,
                          "detail": PR_INCOMPLETE, "method": "read", "path": "", "status": None, "code": None,
                          "at": (START + HOUR).isoformat()}
    assert [check["outcome"] for check in reported()["checks"][:-1]] == [watch.PASS] * (len(PR_NAMES) - 1)
    assert (saved()["state"], saved()["failing"]) == (watch.OK, [])
    everywhere = {"stdout": out, "stderr": err, "log": caplog.text, **written_texts(tmp_path)}
    assert {where for where, text in everywhere.items() if any(secret in text for secret in SECRETS)} == set()


INDEPENDENT_OLD_WAITING = (
    "SELECT d.pull_request_number, d.pull_request_head FROM kanban_deliveries AS d"
    " WHERE d.pull_request_number >= 1 AND d.pull_request_head != ''"
    " AND COALESCE(d.pull_request_state, '') NOT IN (?, ?, ?, ?, ?)"
    " AND (SELECT e.created_at FROM task_events AS e WHERE e.task_id = d.source_task_id"
    " AND e.kind = 'delivery_published' AND json_extract(e.payload, '$.head') = d.pull_request_head"
    " ORDER BY e.id DESC LIMIT 1) <= ? ORDER BY d.pull_request_number")


def test_pull_request_runs_a_worker_pinned_to_its_own_board_still_reads_every_board_of_the_root(
        tmp_path, monkeypatch):
    """Points 14 and 16: under the environment the dispatcher gives a worker (its own board pinned by
    HERMES_KANBAN_DB and HERMES_KANBAN_BOARD, its task named by HERMES_KANBAN_TASK, HERMES_HOME the worker's
    profile home under the root), the item still reads the file of each board of the root, the archived one
    too, and the heads it reads are exactly those that an independent plain sqlite3 count finds in each file."""
    root = tmp_path / "hermes_root"
    profile_home = root / "profiles" / "worker"
    profile_home.mkdir(parents=True)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(root))
    kanban_db._INITIALIZED_PATHS.clear()
    for slug in ("default", "alpha", "beta", "gamma"):
        make_board(slug)
    kanban_db.write_board_metadata("gamma", archived=True)
    waiting(650, age=timedelta(hours=7))
    waiting(651, slug="alpha", age=timedelta(hours=8))
    waiting(655, slug="alpha", state="merged", age=timedelta(hours=30))
    waiting(652, slug="beta", age=timedelta(hours=9))
    waiting(656, slug="beta", age=timedelta(hours=5))
    waiting(653, slug="gamma", age=timedelta(hours=10), repository="other/repo")
    own = board_file("alpha")
    monkeypatch.setenv("HERMES_HOME", str(profile_home))
    monkeypatch.setenv("HERMES_KANBAN_DB", str(own))
    monkeypatch.setenv("HERMES_KANBAN_BOARD", "alpha")
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_651")
    assert kanban_db.kanban_db_path() == own and kanban_db.kanban_db_path("beta") == own
    files = {slug: root / "kanban.db" if slug == "default" else root / "kanban" / "boards" / slug / "kanban.db"
             for slug in ("default", "alpha", "beta", "gamma")}
    assert files["alpha"] == own
    expected = {}
    for slug, path in files.items():
        with closing(sqlite3.connect(path)) as raw:
            expected[slug] = raw.execute(INDEPENDENT_OLD_WAITING, (*PR_FINISHED, epoch(START) - 6 * 3600)).fetchall()
    assert expected == {"default": [(650, head(650))], "alpha": [(651, head(651))], "beta": [(652, head(652))],
                        "gamma": [(653, head(653))]}
    before, runs = board_bytes(), Runs()

    outcome = Host(tmp_path).run(transport=runs)

    assert (outcome.code, outcome.kind) == (0, "alert")
    assert (pr_check()["outcome"], pr_check()["detail"]) == (watch.FAIL, pr_detail(
        pr_clause(653, 10), pr_clause(652, 9), pr_clause(651, 8), pr_clause(650, 7)))
    assert sorted(runs.heads()) == sorted(pr_head for rows in expected.values() for _, pr_head in rows)
    assert sorted(call[0] for call in runs.calls) == [PR_REPO] * 3 + ["other/repo"]
    assert board_bytes() == before
    assert watch.state_path().parent == profile_home


# --- _run_page_check's two keywords (card 12 rework): env= and whole_tree= -------------------------------------------


class _NeverEnds:
    """A launched script with no pipe that never ends by itself: wait(timeout) times out until it is killed."""

    stdout = None
    returncode = None

    def __init__(self):
        self.waits, self.kills = [], 0

    def wait(self, timeout=None):
        self.waits.append(timeout)
        if self.kills:
            return -signal.SIGKILL
        raise subprocess.TimeoutExpired("page-check-hourly.sh", timeout)

    def kill(self):
        self.kills += 1


def _launches_after_one_error(monkeypatch, launch):
    """Each launch's keywords: the first launch (with the pipe) raises OSError, the second is ``launch(argv, **options)``."""
    made = []

    def popen(argv, **options):
        made.append(options)
        if len(made) == 1:
            raise OSError(8, "Exec format error")
        return launch(argv, **options)

    monkeypatch.setattr(watch, "subprocess", SimpleNamespace(
        Popen=popen, PIPE=subprocess.PIPE, DEVNULL=subprocess.DEVNULL, TimeoutExpired=subprocess.TimeoutExpired))
    return made


def _never_called(*args, **kwargs):
    raise AssertionError("the default runner scans no process table")


def test_run_page_check_defaults_launch_both_ways_and_kill_only_the_direct_child_as_before(monkeypatch):
    child = _NeverEnds()
    made = _launches_after_one_error(monkeypatch, lambda argv, **options: child)
    monkeypatch.setattr(psutil, "Process", _never_called)
    monkeypatch.setattr(psutil, "pids", _never_called)

    assert watch._run_page_check("/nowhere/page-check-hourly.sh", time.monotonic() + 0.2) == (watch.UNKNOWN, None)
    plain = {"stdin": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
    assert made == [{**plain, "stdout": subprocess.PIPE}, {**plain, "stdout": subprocess.DEVNULL}]
    assert child.kills == 1 and len(child.waits) == 2 and child.waits[-1] is None


@pytest.mark.parametrize("env", [
    {"PATH": "/usr/bin:/bin", "HOME": "/home/ö", "LANG": "C.UTF-8"},
    {},
], ids=["names", "empty"])
def test_run_page_check_gives_env_unchanged_to_both_launches(monkeypatch, env):
    before = dict(env)
    child = _NeverEnds()
    made = _launches_after_one_error(monkeypatch, lambda argv, **options: child)

    assert watch._run_page_check("/nowhere/page-check-hourly.sh", time.monotonic() + 0.2, env=env) == (watch.UNKNOWN, None)
    assert [options["env"] for options in made] == [env, env] and all(options["env"] is env for options in made)
    assert env == before and not [options for options in made if "start_new_session" in options]
    assert child.kills == 1


def test_run_page_check_launches_nothing_new_when_both_launches_fail_with_env(monkeypatch):
    made = []

    def popen(argv, **options):
        made.append(options)
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(watch, "subprocess", SimpleNamespace(
        Popen=popen, PIPE=subprocess.PIPE, DEVNULL=subprocess.DEVNULL, TimeoutExpired=subprocess.TimeoutExpired))
    env = {"PATH": "/bin"}
    assert watch._run_page_check("/x", time.monotonic() + 5, env=env, whole_tree=True) == (watch.FAIL, None)
    assert [(options["env"], options["start_new_session"]) for options in made] == [(env, True), (env, True)]


_DETACHED = (
    "import subprocess, sys, time\n"
    "own_session = subprocess.Popen(['sleep', '1000'], start_new_session=True)\n"
    "own_group = subprocess.Popen(['sleep', '1000'], process_group=0)\n"
    "open(sys.argv[1], 'w').write(f'{own_session.pid} {own_group.pid}\\n')\n"
    "time.sleep(1.2)\n"  # then this parent goes: both children are orphans, out of the script's tree
)


def _ended(pid):
    """Gone, or a zombie: it runs no more."""
    try:
        return psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return True


def _kill_listed(pids_file):
    """The test's own cleanup: every sleep it listed that still runs."""
    if not pids_file.exists():
        return
    for pid in [int(word) for word in pids_file.read_text().split()]:
        try:
            process = psutil.Process(pid)
            if process.cmdline() == ["sleep", "1000"]:
                process.kill()
        except psutil.Error:
            pass


def _detaching_script(tmp_path, then):
    script = tmp_path / "page-check-hourly.sh"
    helper = tmp_path / "detach.py"
    helper.write_text(_DETACHED)
    pids = tmp_path / "pids"
    script.write_text(f"#!/bin/sh\n'{sys.executable}' '{helper}' '{pids}' &\necho 'FAIL home 390 no_overflow'\n{then}")
    script.chmod(0o755)
    return script, pids


@pytest.mark.live_system_guard_bypass  # the stop signals the script's own new group and detached session
@pytest.mark.linux_only
@pytest.mark.parametrize(("then", "seconds", "outcome"), [
    ("exec sleep 1000\n", 3.0, watch.UNKNOWN),
    ("sleep 2\nexit 0\n", 20.0, watch.PASS),
    ("sleep 2\nexit 1\n", 20.0, watch.FAIL),
    ("sleep 2\nkill -9 $$\n", 20.0, watch.FAIL),
], ids=["past-the-deadline", "exit-0-later", "exit-1-later", "killed-by-a-signal"])
def test_run_page_check_whole_tree_ends_the_detached_session_and_the_own_group(tmp_path, then, seconds, outcome):
    script, pids = _detaching_script(tmp_path, then)
    try:
        result = watch._run_page_check(str(script), time.monotonic() + seconds, whole_tree=True)
        listed = [int(word) for word in pids.read_text().split()]
        assert result[0] == outcome and len(listed) == 2
        assert [pid for pid in listed if not _ended(pid)] == []
    finally:
        _kill_listed(pids)


@pytest.mark.live_system_guard_bypass  # the stop signals the script's own new group and detached session
@pytest.mark.linux_only
def test_run_page_check_whole_tree_never_signals_a_process_outside_its_tree(tmp_path):
    """A process the script never started runs on after the stop at the deadline: one in the test's own group, and one
    in a session of its own (as the hourly watch's own run of the same script)."""
    outside = [subprocess.Popen(["sleep", "1000"]), subprocess.Popen(["sleep", "1000"], start_new_session=True)]
    script, pids = _detaching_script(tmp_path, "exec sleep 1000\n")
    try:
        assert watch._run_page_check(str(script), time.monotonic() + 3.0, whole_tree=True)[0] == watch.UNKNOWN
        assert [process.poll() for process in outside] == [None, None]
    finally:
        _kill_listed(pids)
        for process in outside:
            process.kill()
            process.wait()


@pytest.mark.linux_only
def test_run_page_check_whole_tree_reads_no_process_table_in_the_calling_process(tmp_path, monkeypatch):
    """The supervisor, a process of its own, is the tree's boundary: the caller scans no process table."""
    script = tmp_path / "page-check-hourly.sh"
    script.write_text("#!/bin/sh\nexit 0\n")
    script.chmod(0o755)
    monkeypatch.setattr(psutil, "pids", _never_called)
    monkeypatch.setattr(psutil, "Process", _never_called)
    result = watch._run_page_check(str(script), time.monotonic() + 20, whole_tree=True)
    assert result == (watch.PASS, {"lines": [], "not_kept": 0})


@pytest.mark.live_system_guard_bypass  # the stop signals the script's own new group and detached session
@pytest.mark.linux_only
def test_run_page_check_whole_tree_ends_the_sleep_of_a_waiting_shell_on_the_no_pipe_launch(tmp_path, monkeypatch):
    """The review's reproduction: a shell that starts sleep and waits, stopped at a short deadline. The runner returns
    only when the sleep has ended; both launches lead a new session."""
    pids = tmp_path / "pids"
    script = tmp_path / "page-check-hourly.sh"
    script.write_text(f"#!/bin/sh\nsleep 1000 &\necho $! > '{pids}'\nwait\n")
    script.chmod(0o755)
    launched = []
    made = _launches_after_one_error(monkeypatch, lambda argv, **options: launched.append(
        subprocess.Popen(argv, **options)) or launched[-1])
    try:
        assert watch._run_page_check(str(script), time.monotonic() + 1.5, whole_tree=True) == (watch.UNKNOWN, None)
        [pid] = [int(word) for word in pids.read_text().split()]
        assert _ended(pid) and launched[0].returncode == 0  # the supervisor confirmed the end
        assert [options["start_new_session"] for options in made] == [True, True]
        assert [options["stdout"] for options in made] == [subprocess.PIPE, subprocess.DEVNULL]
    finally:
        _kill_listed(pids)


_STAYS = "import os, sys, time\nos.write(int(sys.argv[2]), b'S 0\\n')\ntime.sleep(30)\n"


def _recorded_launches(monkeypatch):
    """The runner's real launches, each noted."""
    launched = []
    real = subprocess.Popen
    monkeypatch.setattr(watch, "subprocess", SimpleNamespace(
        Popen=lambda argv, **options: launched.append(real(argv, **options)) or launched[-1],
        PIPE=subprocess.PIPE, DEVNULL=subprocess.DEVNULL, TimeoutExpired=subprocess.TimeoutExpired))
    return launched


@pytest.mark.linux_only
@pytest.mark.parametrize(("supervisor", "seconds", "passed"), [
    (_STAYS, 20.0, False),
    ("import os, time\nos.close(0)\ntime.sleep(30)\n", 0.5, True),
    ("import os, sys\nos.write(int(sys.argv[2]), b'S 0\\n')\nsys.exit(1)\n", 20.0, False),
], ids=["status-then-stays", "silent-past-the-deadline", "exits-1"])
def test_run_page_check_whole_tree_raises_when_the_supervisor_does_not_confirm_the_end(
    tmp_path, monkeypatch, supervisor, seconds, passed
):
    """A supervisor that stays PAGE_CHECK_STOP_SECONDS after the status or the stop request, or exits other than 0, is
    no confirmed end: PageCheckTreeRunning, saying whether the absolute deadline had passed (finding D)."""
    script = tmp_path / "page-check-hourly.sh"
    script.write_text("#!/bin/sh\nexit 0\n")
    script.chmod(0o755)
    monkeypatch.setattr(watch, "PAGE_CHECK_STOP_SECONDS", 0.3)
    monkeypatch.setattr(watch, "_PAGE_CHECK_SUPERVISOR", supervisor)
    launched = _recorded_launches(monkeypatch)
    start = time.monotonic()
    try:
        with pytest.raises(watch.PageCheckTreeRunning) as raised:
            watch._run_page_check(str(script), start + seconds, whole_tree=True)
        assert raised.value.deadline_passed is passed and time.monotonic() - start < 3
    finally:
        for process in launched:
            process.kill()
            process.wait()


_DOUBLE_FORK = (
    "import os, sys, time\n"
    "if os.fork() == 0:\n"
    "    os.setsid()\n"
    "    if os.fork() == 0:\n"
    "        open(sys.argv[1], 'w').write(str(os.getpid()))\n"
    "        time.sleep(1000)\n"
    "    os._exit(0)\n"
    "os._exit(0)\n"  # the launcher ends at once: its grandchild is an orphan in a session of its own
)


def _kill_launched(pids_file):
    """The test's own cleanup: the detached process it listed, when it still runs (by its command line)."""
    if pids_file.exists() and pids_file.read_text():
        try:
            process = psutil.Process(int(pids_file.read_text()))
            if "launcher.py" in " ".join(process.cmdline()):
                process.kill()
        except psutil.Error:
            pass


def _launching_script(tmp_path, before, after):
    helper = tmp_path / "launcher.py"
    helper.write_text(_DOUBLE_FORK)
    pids = tmp_path / "pids"
    script = tmp_path / "page-check-hourly.sh"
    script.write_text(f"#!/bin/sh\n{before}'{sys.executable}' '{helper}' '{pids}'\n"
                      f"while [ ! -s '{pids}' ]; do sleep 0.01; done\n{after}")
    script.chmod(0o755)
    return script, pids


@pytest.mark.live_system_guard_bypass  # the supervisor kills the script's detached descendants
@pytest.mark.linux_only
@pytest.mark.parametrize(("before", "after", "seconds", "outcome"), [
    ("", "exit 0\n", 20.0, watch.PASS),
    ("sleep 0.6\n", "sleep 0.2\nexit 1\n", 20.0, watch.FAIL),
    ("", "exec sleep 1000\n", 1.5, watch.UNKNOWN),
], ids=["launcher-ends-at-once", "started-late-in-the-run", "still-running-at-a-short-deadline"])
def test_run_page_check_whole_tree_ends_a_double_forked_session_whose_launcher_ended(
    tmp_path, before, after, seconds, outcome
):
    """Finding A: a short-lived launcher starts a detached process (double fork, new session) and ends at once; when
    the runner returns, that process is gone, while the lock the supervisor held was never let go before."""
    import fcntl

    script, pids = _launching_script(tmp_path, before, after)
    lock = os.open(tmp_path / "run.lock", os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        start = time.monotonic()
        result = watch._run_page_check(str(script), start + seconds, whole_tree=True, hold_fd=lock)
        detached = int(pids.read_text())
        assert result[0] == outcome and _ended(detached) and time.monotonic() - start < seconds + 3
    finally:
        os.close(lock)
        _kill_launched(pids)
    other = os.open(tmp_path / "run.lock", os.O_RDWR | os.O_CLOEXEC)
    try:
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)  # free once both copies are gone
    finally:
        os.close(other)


@pytest.mark.linux_only
def test_run_page_check_whole_tree_the_lock_descriptor_and_the_status_pipe_stay_out_of_the_script(tmp_path):
    fds = tmp_path / "fds"
    script = tmp_path / "page-check-hourly.sh"
    script.write_text(f"#!{sys.executable} -I\nimport os\nlinks = {{f: os.readlink('/proc/self/fd/' + f) for f in "
                      f"os.listdir('/proc/self/fd') if os.path.exists('/proc/self/fd/' + f)}}\nopen({str(fds)!r}, 'w').write(repr(links))\n")
    script.chmod(0o755)
    lock = os.open(tmp_path / "run.lock", os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600)
    try:
        assert watch._run_page_check(str(script), time.monotonic() + 20, whole_tree=True, hold_fd=lock)[0] == watch.PASS
    finally:
        os.close(lock)
    links = eval(fds.read_text())
    assert links["0"] == links["2"] == os.devnull and links["1"].startswith("pipe:")
    assert not [target for target in links.values() if "run.lock" in target]
    assert {target for target in links.values() if target.startswith("pipe:")} == {links["1"]}  # no status pipe


@pytest.mark.linux_only
@pytest.mark.parametrize("env", [{}, {"PATH": "/usr/bin:/bin", "HOME": "/home/ö"}], ids=["empty", "names"])
def test_run_page_check_whole_tree_gives_the_script_exactly_env_in_a_c_locale(tmp_path, env):
    """Rule 4: the supervisor's interpreter, in a C locale, adds LC_CTYPE (PEP 538) to its own environment; the
    script gets exactly ``env``, as execve passed it."""
    seen = tmp_path / "environ"
    script = tmp_path / "page-check-hourly.sh"
    script.write_text(f"#!/bin/sh\ncat /proc/$$/environ > '{seen}'\n")
    script.chmod(0o755)
    assert watch._run_page_check(str(script), time.monotonic() + 20, env=env, whole_tree=True)[0] == watch.PASS
    got = dict(entry.split(b"=", 1) for entry in seen.read_bytes().split(b"\0") if entry)
    assert got == {name.encode(): value.encode() for name, value in env.items()}


@pytest.mark.linux_only
def test_run_page_check_whole_tree_no_subreaper_starts_nothing_and_answers_as_no_launch(tmp_path, monkeypatch):
    """The supervisor cannot become a child subreaper (a prctl that fails): it starts nothing and says so; the runner
    answers as when neither launch started the script."""
    ran = tmp_path / "ran"
    script = tmp_path / "page-check-hourly.sh"
    script.write_text(f"#!/bin/sh\ntouch '{ran}'\n")
    script.chmod(0o755)
    monkeypatch.setattr(watch, "_PAGE_CHECK_SUPERVISOR", watch._PAGE_CHECK_SUPERVISOR.replace(".prctl(36,", ".prctl(-1,"))
    assert watch._run_page_check(str(script), time.monotonic() + 20, whole_tree=True) == (watch.FAIL, None)
    assert not ran.exists()


@pytest.mark.live_system_guard_bypass  # the supervisor kills the script's descendants
@pytest.mark.linux_only
def test_run_page_check_whole_tree_a_sigterm_to_the_supervisor_stops_and_confirms_the_tree(tmp_path, monkeypatch):
    script, pids = _launching_script(tmp_path, "", "exec sleep 1000\n")
    launched = _recorded_launches(monkeypatch)
    threading.Thread(target=lambda: (time.sleep(1.0), launched[0].send_signal(signal.SIGTERM)), daemon=True).start()
    try:
        start = time.monotonic()
        outcome, lines = watch._run_page_check(str(script), start + 20, whole_tree=True)
        assert outcome == watch.FAIL and _ended(int(pids.read_text())) and time.monotonic() - start < 5
        assert launched[0].returncode == 0
    finally:
        _kill_launched(pids)


@pytest.mark.linux_only
def test_run_page_check_whole_tree_the_last_read_takes_only_a_ready_output_pipe():
    """The supervisor reported its status and died without its cleanup (the status pipe at its end) while a leftover
    holds the output pipe open and silent: the last read must not wake on the status pipe and block on the output."""
    status_r, status_w = os.pipe()
    out_r, out_w = os.pipe()
    os.write(status_w, b"S 0\n")
    os.close(status_w)
    stdout = os.fdopen(out_r, "rb", buffering=0)
    result = []
    reader = threading.Thread(target=lambda: result.append(watch._read_page_check_tree(
        SimpleNamespace(stdout=stdout), time.monotonic() + 3, status_r)), daemon=True)
    try:
        start = time.monotonic()
        reader.start()
        reader.join(1.0)
        assert result == [(b"", 0)] and time.monotonic() - start < 1
    finally:
        os.close(out_w)  # ends a read that blocked
        reader.join(2.0)
        stdout.close()
        os.close(status_r)


@pytest.mark.live_system_guard_bypass  # the test kills the leftover the stand-in supervisor started
@pytest.mark.linux_only
def test_run_page_check_whole_tree_a_supervisor_killed_after_its_status_beside_a_silent_leftover_raises(
        tmp_path, monkeypatch):
    """A stand-in supervisor starts a leftover that holds its stdout (the output pipe) open and silent, reports the
    status and kills itself with SIGKILL: the runner raises PageCheckTreeRunning at once instead of blocking."""
    leftover = tmp_path / "leftover"
    script = tmp_path / "page-check-hourly.sh"
    script.write_text("#!/bin/sh\n")
    script.chmod(0o755)
    monkeypatch.setattr(watch, "_PAGE_CHECK_SUPERVISOR", (
        "import os, signal, subprocess, sys\n"
        "pid = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(1000)']).pid\n"
        f"with open({str(leftover)!r}, 'w') as f:\n"
        "    f.write(str(pid))\n"
        "os.write(int(sys.argv[2]), b'S 0\\n')\n"
        "os.kill(os.getpid(), signal.SIGKILL)\n"))
    raised = []

    def run():
        try:
            watch._run_page_check(str(script), time.monotonic() + 20, whole_tree=True)
        except watch.PageCheckTreeRunning as exc:
            raised.append(exc)

    runner = threading.Thread(target=run, daemon=True)
    try:
        start = time.monotonic()
        runner.start()
        runner.join(5.0)
        assert len(raised) == 1 and time.monotonic() - start < 5
    finally:
        if leftover.exists():
            try:
                os.kill(int(leftover.read_text()), signal.SIGKILL)  # ends a read that blocked
            except ProcessLookupError:
                pass
        runner.join(5.0)


# --- round 4: the supervisor holds the caller's absolute deadline; a failed listing of /proc ends no cleanup ---------


def _noting_script(tmp_path):
    """A stand-in script whose first act notes its start in a marker file (returned with it)."""
    marker = tmp_path / "started"
    script = tmp_path / "page-check-hourly.sh"
    script.write_text(f"#!/bin/sh\n: > '{marker}'\nexit 0\n")
    script.chmod(0o755)
    return script, marker


def _status_reads(monkeypatch):
    """Every chunk the runner read from the supervisor's status pipe (its reads of 64 bytes); the reads are real."""
    chunks = []

    def read(fd, size):
        chunk = os.read(fd, size)
        if size == 64:
            chunks.append(chunk)
        return chunk

    monkeypatch.setattr(watch, "os", SimpleNamespace(**{**vars(os), "read": read}))
    return chunks


@pytest.mark.linux_only
@pytest.mark.parametrize("launch", ["output-pipe", "no-pipe-fallback"])
def test_run_page_check_whole_tree_a_supervisor_started_past_the_deadline_starts_no_script(
        tmp_path, monkeypatch, launch):
    """Fix 1 (finding 2): the supervisor's own startup takes it past a short absolute deadline. It holds that same
    deadline, and the stop request, right before its one launch: the script never starts (no marker), no status is
    reported, and the runner's outcome is UNKNOWN with no exception, on both launch paths."""
    script, marker = _noting_script(tmp_path)
    monkeypatch.setattr(watch, "_PAGE_CHECK_SUPERVISOR",
                        "import time\ntime.sleep(1.5)\n" + watch._PAGE_CHECK_SUPERVISOR)  # a late startup
    made = _launches_after_one_error(monkeypatch, subprocess.Popen) if launch == "no-pipe-fallback" else None
    statuses = _status_reads(monkeypatch)

    outcome, _ = watch._run_page_check(str(script), time.monotonic() + 0.5, whole_tree=True)
    assert outcome == watch.UNKNOWN and b"".join(statuses) == b"" and not marker.exists()
    assert made is None or [options["stdout"] for options in made] == [subprocess.PIPE, subprocess.DEVNULL]


def _supervise(tmp_path, deadline, stdin):
    """One run of the real supervisor by hand, as the runner starts it (its own session, the status pipe passed), for
    the noting script, with ``deadline`` as its first argument (None: no argument at all) and ``stdin`` as its standard
    input ("closed": no descriptor 0): its exit code, the status it wrote, and whether the script started."""
    script, marker = _noting_script(tmp_path)
    status_r, status_w = os.pipe()
    argv = [sys.executable, "-I", "-S", "-c", watch._PAGE_CHECK_SUPERVISOR]
    if deadline is not None:
        argv += [deadline, str(status_w), str(script)]
    if stdin == "closed":
        argv, stdin = ["/bin/sh", "-c", 'exec "$@" 0<&-', "sh", *argv], subprocess.DEVNULL
    try:
        code = subprocess.run(argv, stdin=stdin, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                              pass_fds=(status_w,), start_new_session=True, timeout=20).returncode
    finally:
        os.close(status_w)
    with os.fdopen(status_r, "rb") as status:
        return code, status.read(), marker.exists()


@pytest.mark.linux_only
@pytest.mark.parametrize("stdin", ["closed-pipe", "empty-file"])
def test_supervisor_with_its_stdin_at_eof_when_it_would_launch_starts_nothing_and_exits_0(tmp_path, stdin):
    """Fix 1: the caller's stop request (EOF on the supervisor's standard input: a pipe the caller closed, or an empty
    file, a read of zero bytes) is read right before the launch, the deadline still far: the script never starts, no
    status is reported, and the supervisor exits 0 after its normal cleanup."""
    if stdin == "closed-pipe":
        read, write = os.pipe()
        os.close(write)
    else:
        read = os.open(os.devnull, os.O_RDONLY)
    try:
        assert _supervise(tmp_path, repr(time.monotonic() + 20), read) == (0, b"", False)
    finally:
        os.close(read)


@pytest.mark.linux_only
@pytest.mark.parametrize(("stdin", "expected"), [
    ("missing", (1, b"", False)),
    ("read-raises", (1, b"", False)),
    ("multibyte-and-nul-bytes", (0, b"S 0\n", True)),
])
def test_supervisor_stop_request_read_edge_cases(tmp_path, stdin, expected):
    """The read of the stop request right before the launch. No descriptor 0, or one the read raises on (open for
    writing only): no script, no status, a non-zero exit after the cleanup (the runner takes it as an end it could
    not confirm). Bytes with no EOF (multibyte and NUL) are no stop request: the script runs as ever."""
    opened = []
    if stdin == "missing":
        fd = "closed"
    elif stdin == "read-raises":
        fd = os.open(os.devnull, os.O_WRONLY)
        opened.append(fd)
    else:
        fd, write = os.pipe()
        os.write(write, "✓\0".encode())
        opened += [fd, write]  # the write end stays open: no EOF
    try:
        assert _supervise(tmp_path, repr(time.monotonic() + 20), fd) == expected
    finally:
        for descriptor in opened:
            os.close(descriptor)


@pytest.mark.linux_only
@pytest.mark.parametrize(("deadline", "expected"), [
    ("future", (0, b"S 0\n", True)),
    ("-1.0", (0, b"", False)),
    ("0.0", (0, b"", False)),
    ("nan", (0, b"", False)),
    ("１.５", (0, b"", False)),
    ("", (1, b"", False)),
    ("✓", (1, b"", False)),
    (None, (1, b"", False)),
], ids=["future", "negative", "zero", "not-a-number", "multibyte-digits", "empty", "multibyte-text", "missing"])
def test_supervisor_deadline_argument_edge_cases(tmp_path, deadline, expected):
    """The supervisor's first argument is the caller's absolute time.monotonic() deadline (CLOCK_MONOTONIC is
    system-wide), held right before the launch while no stop request comes. A future one runs the script. A negative,
    zero or long-past one (multibyte digits, read as 1.5) or one no clock is before (NaN) starts nothing, reports
    nothing and exits 0. No number (empty, multibyte text) or no argument ends the supervisor before any launch, with
    a non-zero exit."""
    read, write = os.pipe()  # the stop request never comes
    try:
        argument = repr(time.monotonic() + 20) if deadline == "future" else deadline
        assert _supervise(tmp_path, argument, read) == expected
    finally:
        os.close(read)
        os.close(write)


def _listing_fails(noted, times, instead):
    """The supervisor with its first ``times`` listings of /proc replaced by ``instead`` (a raise or a return
    statement), each one noted with a byte in the file ``noted``."""
    head = "import os, select, signal, subprocess, sys, time\n"
    assert head in watch._PAGE_CHECK_SUPERVISOR
    return watch._PAGE_CHECK_SUPERVISOR.replace(head, head + (
        "_listdir, _done = os.listdir, []\n"
        "def _listing(name):\n"
        f"    if name == '/proc' and len(_done) < {times}:\n"
        "        _done.append(name)\n"
        f"        with open({str(noted)!r}, 'ab') as _note:\n"
        "            _note.write(b'x')\n"
        f"        {instead}\n"
        "    return _listdir(name)\n"
        "os.listdir = _listing\n"), 1)


@pytest.mark.live_system_guard_bypass  # the supervisor kills the script's detached descendant
@pytest.mark.linux_only
def test_run_page_check_whole_tree_a_listing_of_proc_that_fails_a_few_times_still_ends_the_descendant(
        tmp_path, monkeypatch):
    """Fix 2 (finding 1) (a): in the cleanup, the supervisor's listing of /proc raises three times while a detached
    descendant of the script lives (double fork, own session). The cleanup is not given up: it reaps, waits briefly
    and lists again, so the descendant is still killed, the supervisor exits 0 and the runner returns normally."""
    script, pids = _launching_script(tmp_path, "", "exit 0\n")
    noted = tmp_path / "failed-listings"
    monkeypatch.setattr(watch, "_PAGE_CHECK_SUPERVISOR", _listing_fails(noted, 3, "raise OSError(5, 'I/O error')"))
    launched = _recorded_launches(monkeypatch)
    try:
        outcome, _ = watch._run_page_check(str(script), time.monotonic() + 20, whole_tree=True)
        assert outcome == watch.PASS and _ended(int(pids.read_text())) and launched[0].returncode == 0
        assert noted.read_bytes() == b"xxx"
    finally:
        _kill_launched(pids)


@pytest.mark.live_system_guard_bypass  # the test's own cleanup, should the descendant still run
@pytest.mark.linux_only
@pytest.mark.parametrize("instead", [
    "raise FileNotFoundError(2, 'No such file or directory', '/proc')", "return []",
], ids=["listing-always-raises", "listing-always-empty"])
def test_run_page_check_whole_tree_with_no_listing_of_proc_the_supervisor_exits_only_after_reaping(
        tmp_path, monkeypatch, instead):
    """Fix 2 (b): the listing of /proc always raises (no /proc) or is always empty, so the supervisor finds nothing to
    kill, while a detached descendant ends by itself after a second. The supervisor exits 0 only after reaping it: the
    descendant's parent right before its end is the supervisor, and once the runner returns it is gone (no zombie)."""
    script, pids = _launching_script(tmp_path, "", "exit 0\n")
    (tmp_path / "launcher.py").write_text(_DOUBLE_FORK.replace(
        "        time.sleep(1000)\n",
        "        time.sleep(1.0)\n        open(sys.argv[1] + '.parent', 'w').write(str(os.getppid()))\n"))
    monkeypatch.setattr(watch, "_PAGE_CHECK_SUPERVISOR", _listing_fails(tmp_path / "listings", 10**9, instead))
    launched = _recorded_launches(monkeypatch)
    try:
        outcome, _ = watch._run_page_check(str(script), time.monotonic() + 20, whole_tree=True)
        assert outcome == watch.PASS and launched[0].returncode == 0
        assert (tmp_path / "pids.parent").read_text() == str(launched[0].pid)
        with pytest.raises(psutil.NoSuchProcess):  # reaped: neither running nor a zombie
            psutil.Process(int(pids.read_text()))
    finally:
        _kill_launched(pids)
