"""Focused tests of the read-only publication and served-version reader (website release card 2).

The public host and GitHub are local stand-ins: the host at the reader's marker-connection seam (the
real http.client parses the scripted bytes, or a real local socket-pair exchange for the total time bound),
GitHub at the transport's one exchange function (real GitHubTransport, real App JWT signing). The real
receipt checker judges the records the reader emits.
"""
import calendar
import functools
import http.client
import importlib
import io
import json
import re
import socket
import sqlite3
import ssl
import subprocess
import threading
import time
from types import SimpleNamespace

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

import hermes_cli.kanban_delivery_github as gh

R = importlib.import_module("tests.hermes_cli.test_release_website_receipt")
REAL, ORIGIN = "mtbitcr/raphael-first-project", R.ORIGIN
MERGE, OLD_LIVE, OLD_SERVED, OTHER = R.sha(0xC0FFEE), R.sha(0x10), R.sha(0x50), R.sha(0xABC)
DEPLOY, REDEPLOY = "e1baf588", "0123abcd"
KEY = f"{REAL}|{ORIGIN}|{MERGE}"
TOKEN, LEAK, NO_OP = "ghs_LocalStandInToken0123456789", "LEAK-7f3a", "hosting_read_disabled"
CODES = {"invalid_target_or_attempt", "served_timeout", "served_unavailable", "served_http_status", "served_invalid_marker",
         "served_deployment_changed", "main_unavailable", "live_unavailable", "quality_unavailable", NO_OP}
KEYS = {"main": {"attempt", "source", "at", "repository", "ref", "head", "quality"},
        "live": {"attempt", "source", "at", "repository", "ref", "head"},
        "served": {"attempt", "source", "at", "origin", "heads", "deployment", "build"}}


def _mod():
    """Import inside each test, so a missing module fails that test rather than the whole file."""
    return importlib.import_module("hermes_cli.release_website_served")


def main_rec(head=MERGE, n=80, quality="success"):
    q = None if quality is None else {"name": "quality", "head": head, "conclusion": quality}
    return {"attempt": KEY, "source": "github-ref-main", "at": R.T(n), "repository": REAL, "ref": "refs/heads/main",
            "head": head, "quality": q}


def live_rec(head=OLD_LIVE, n=81):
    return {"attempt": KEY, "source": "github-ref-live", "at": R.T(n), "repository": REAL, "ref": "refs/heads/live", "head": head}


def served_rec(heads=(MERGE,), deployment=DEPLOY, n=82):
    return {"attempt": KEY, "source": "public-version-json", "at": R.T(n), "origin": ORIGIN, "heads": list(heads),
            "deployment": deployment, "build": deployment}


def closed(result):
    """The result's whole shape: fixed slots, exact record keys, fixed reasons, operation None, no leaked text."""
    assert set(result) == {"main", "live", "served", "operation", "reasons", "incomplete"}
    assert result["operation"] is None and result["incomplete"] is True
    assert result["reasons"]["operation"] == NO_OP and set(result["reasons"].values()) <= CODES
    assert LEAK not in repr(result)
    for slot, keys in KEYS.items():
        assert result[slot] is None or set(result[slot]) == keys
    return result


def reply(body=None, *, commit=MERGE, deployment=DEPLOY, status="200 OK", ctype="application/json", extra=()):
    """The raw bytes of one answer of the public host."""
    if body is None:
        body = json.dumps({"commit": commit, "deployment": deployment}).encode()
    lines = [f"HTTP/1.1 {status}", f"Content-Length: {len(body)}", *extra, *([f"Content-Type: {ctype}"] if ctype else [])]
    return "\r\n".join(lines).encode() + b"\r\n\r\n" + body


def _raiser(error):
    def raise_it(*args, **kwargs):
        raise error
    return raise_it


class _Socket:
    def __init__(self, data):
        self.data = data

    def makefile(self, *args, **kwargs):
        return io.BytesIO(self.data)


class _Connection:
    def __init__(self, wire, step):
        self.wire, self.step = wire, step

    def _fails(self, stage):
        if isinstance(self.step, tuple) and self.step[0] == stage:
            raise self.step[1]

    def request(self, method, path, body=None, headers=None):
        self._fails("request")
        self.wire.requests.append((method, path, dict(headers or {})))

    def getresponse(self):
        self._fails("status")
        failing = isinstance(self.step, tuple)  # the only step left is ("read", error)
        response = http.client.HTTPResponse(_Socket(reply() if failing else self.step))
        response.begin()
        if failing:
            response.read = response.read1 = _raiser(self.step[1])
        return response

    def close(self):
        self.wire.closed += 1


class Wire:
    """The public host: one scripted step per connection, raw reply bytes or (stage, error)."""

    def __init__(self, *steps):
        self.steps, self.requests, self.opened, self.closed = list(steps), [], 0, 0

    def __call__(self):
        self.opened += 1
        step = self.steps.pop(0)
        if isinstance(step, tuple) and step[0] == "open":
            raise step[1]
        return _Connection(self, step)


def run(head=MERGE, **fields):
    row = {"id": 1, "head_sha": head, "name": "quality", "status": "completed", "conclusion": "success",
           "check_suite": {"id": 10}, "output": {"annotations_count": 0}}
    return {**row, **fields}


def page(*rows, total=None, more=False):
    return 200, {"total_count": len(rows) if total is None else total, "check_runs": list(rows)}, more


class Hub:
    """GitHub: the answer to each exchange the transport makes, by ref name or check-run page."""

    def __init__(self):
        self.calls, self.refs, self.runs = [], {"main": MERGE, "live": OLD_LIVE}, None

    def __call__(self, method, target, authorization, payload=None):
        self.calls.append((method, target, authorization, payload))
        if method == "POST":
            return 201, {"token": TOKEN, "permissions": payload["permissions"], "repositories": [{"full_name": REAL}]}, None
        if "/git/ref/heads/" in target:
            answer = self.refs[target.rsplit("/", 1)[1]]
            answer = (200, {"object": {"sha": answer}}, False) if isinstance(answer, str) else answer
        else:
            answer = page(run(target.split("/commits/")[1].split("/")[0])) if self.runs is None else self.runs
        if isinstance(answer, Exception):
            raise answer
        return answer

    @property
    def gets(self):
        return [target for method, target, *_ in self.calls if method == "GET"]


@functools.lru_cache(maxsize=1)
def _pem():
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())


@pytest.fixture
def env(monkeypatch):
    """The reader with both stand-ins, the receipt tests' builders aimed at the real website, a clock that
    counts, and guards: no subprocess and no store may be touched."""
    reader = _mod()
    monkeypatch.setattr(R, "REPO", REAL)
    monkeypatch.setattr(R, "TARGET", {"repository": REAL, "origin": ORIGIN})
    monkeypatch.setattr(R, "MOVE_SOURCE", {**R.MOVE_SOURCE, "repository": REAL})
    pem = gh.get_default_hermes_root() / "secrets" / "github-app" / "raphael-agent-factory.pem"
    pem.parent.mkdir(parents=True)
    pem.write_bytes(_pem())
    hub, wire, made, stamps, touched, seen = Hub(), Wire(reply(), reply()), [], [], [], []
    real_now, real_open = reader._utc_now, reader._open_marker

    class Spy(gh.GitHubTransport):
        def __init__(self, *args, **kwargs):
            made.append((args, kwargs))
            super().__init__(*args, **kwargs)

    def now():
        seen.append((len(hub.calls), wire.opened, wire.closed))
        stamps.append(R.T(80 + len(stamps)))
        return stamps[-1]

    def forbidden(name):
        def refuse(*args, **kwargs):
            touched.append(name)
            raise AssertionError(name)
        return refuse

    for target, name, value in ((gh, "_exchange", hub), (reader, "_open_marker", wire), (reader, "GitHubTransport", Spy),
                                (reader, "_utc_now", now), (subprocess, "Popen", forbidden("subprocess")),
                                (sqlite3, "connect", forbidden("store"))):
        monkeypatch.setattr(target, name, value)
    return SimpleNamespace(reader=reader, hub=hub, wire=wire, made=made, stamps=stamps, seen=seen, touched=touched, root=pem.parents[2],
                           real_now=real_now, real_open=real_open, observe=lambda attempt=KEY: closed(reader.observe(attempt)))


BAD_ATTEMPTS = [
    None, "", 42, b"x", [KEY], f"{REAL}|{ORIGIN}", f"{KEY}|x", KEY + "\n", " " + KEY, KEY.replace("|", "\0", 1),
    f"mtbitcr/hermes-agent|{ORIGIN}|{MERGE}", f"mtbitcr/raphael-workspace|{ORIGIN}|{MERGE}", f"acme/raphael-site|{ORIGIN}|{MERGE}",
    f"{REAL.replace('raphael', 'ráphael')}|{ORIGIN}|{MERGE}", f"{REAL}|https://agentsbridge.net|{MERGE}",
    f"{REAL}|http://raphael.agentsbridge.net|{MERGE}", f"{REAL}|{ORIGIN}/|{MERGE}", f"{REAL}|{ORIGIN}|{'0' * 40}",
    f"{REAL}|{ORIGIN}|{MERGE.upper()}", f"{REAL}|{ORIGIN}|{MERGE[:-1]}", f"{REAL}|{ORIGIN}|{MERGE}0", f"{REAL}|{ORIGIN}|{'g' * 40}",
    f"{REAL}|{ORIGIN}|{'é' * 40}", f"{REAL}|{ORIGIN}|{'１' * 40}", f"{REAL}|{ORIGIN}|{MERGE[:-1]}\0", f"{REAL}|{ORIGIN}|",
]


def test_a_full_read_gives_the_exact_records_and_no_operation(env):
    assert env.observe() == {"main": main_rec(), "live": live_rec(), "served": served_rec(), "operation": None,
                             "reasons": {"operation": NO_OP}, "incomplete": True}
    assert env.stamps == [R.T(80), R.T(81), R.T(82)]


def test_the_copied_constants_equal_the_receipt_ledger_and_cause_constants(env):
    from hermes_cli import kanban_delivery_ci_cause as cause, release_website_ledger as ledger, release_website_receipt as receipt
    reader = env.reader
    assert (reader.REPOSITORY, reader.ORIGIN) == (ledger.WEBSITE_REPOSITORY, ledger.PRODUCTION_ORIGIN) == (REAL, receipt.PRODUCTION_ORIGIN)
    assert (reader.MAIN_REF, reader.LIVE_REF, reader.CHECK_NAME) == (receipt.MAIN_REF, receipt.LIVE_REF, receipt.REQUIRED_CHECK)
    assert set(reader._CONCLUSIONS) == set(cause._CONCLUSIONS)


@pytest.mark.parametrize("attempt", BAD_ATTEMPTS, ids=[f"bad{n}" for n in range(len(BAD_ATTEMPTS))])
def test_invalid_target_or_attempt_stops_before_any_io(env, attempt):
    assert env.observe(attempt) == {"main": None, "live": None, "served": None, "operation": None, "incomplete": True,
                                    "reasons": {"attempt": "invalid_target_or_attempt", "operation": NO_OP}}
    assert (env.hub.calls, env.wire.opened, env.made, env.stamps) == ([], 0, [], [])


def test_the_real_transport_makes_exactly_the_fixed_reads_for_one_step_and_one_repository(env):
    env.observe()
    assert env.made == [(("read_checks", REAL), {})]
    assert [(method, target) for method, target, *_ in env.hub.calls] == [
        ("POST", f"/app/installations/{gh.INSTALLATION_ID}/access_tokens"),
        ("GET", f"/repos/{REAL}/git/ref/heads/main"), ("GET", f"/repos/{REAL}/git/ref/heads/live"),
        ("GET", f"/repos/{REAL}/commits/{MERGE}/check-runs?filter=latest&check_name=quality&per_page=100")]
    grant = {"checks": "read", "actions": "read", "pull_requests": "read", "contents": "read"}
    assert env.hub.calls[0][3] == {"repositories": ["raphael-first-project"], "permissions": grant} and dict(gh.STEP_PERMISSIONS["read_checks"]) == grant
    assert env.hub.calls[0][2].startswith("Bearer ") and env.hub.calls[0][2].count(".") == 2
    assert {call[2] for call in env.hub.calls[1:]} == {f"Bearer {TOKEN}"} and {call[3] for call in env.hub.calls[1:]} == {None}
    assert (env.wire.opened, [(m, p) for m, p, _ in env.wire.requests]) == (2, [("GET", "/version.json")] * 2)


def test_each_call_counts_its_own_reads_and_keeps_no_state(env):
    env.wire.steps += [reply(), reply()]
    env.observe(), env.observe()
    assert [method for method, *_ in env.hub.calls] == ["POST", "GET", "GET", "GET"] * 2
    assert (env.wire.opened, len(env.made), len(env.stamps)) == (4, 2, 6)


def test_no_secret_reaches_a_result_a_log_a_capture_or_the_public_host(env, caplog, capfd):
    caplog.set_level(0)
    result = env.observe()
    secrets = (TOKEN, env.hub.calls[0][2].split(" ", 1)[1], "PRIVATE KEY", _pem().decode().split("\n")[1][:40])
    out, err = capfd.readouterr()
    texts = [repr(result), caplog.text, out, err, repr(env.wire.requests), *(f"{target}{payload!r}" for _, target, _, payload in env.hub.calls)]
    assert not [secret for secret in secrets for text in texts if secret in text]


def _steps(*steps):
    return lambda env: env.wire.steps.__setitem__(slice(None), steps)


def _watch_threads(monkeypatch):
    """Whatever escapes a thread lands here, not on stderr (the default hook prints the exception text)."""
    escaped = []
    monkeypatch.setattr(threading, "excepthook", escaped.append)
    return escaped


LEAKY = {
    "main-ref-oserror": lambda env: env.hub.refs.update(main=OSError(LEAK)),
    "live-ref-transport-error": lambda env: env.hub.refs.update(live=gh.GitHubTransportError(LEAK)),
    "live-ref-unexpected": lambda env: env.hub.refs.update(live=RuntimeError(LEAK)),
    "checks-oserror": lambda env: setattr(env.hub, "runs", OSError(LEAK)),
    "checks-unexpected": lambda env: setattr(env.hub, "runs", RuntimeError(LEAK)),
    "checks-text-in-rows": lambda env: setattr(env.hub, "runs", page(run(id=1, name=LEAK, conclusion=LEAK),
                                                                      run(id=2, check_suite={"id": LEAK}), run(id=3))),
    "marker-open": _steps(("open", TimeoutError(LEAK))),
    "marker-request": _steps(("request", OSError(LEAK))),
    "marker-tls": _steps(("request", ssl.SSLCertVerificationError(LEAK))),
    "marker-status": _steps(("status", ConnectionResetError(LEAK))),
    "marker-read": _steps(("read", http.client.IncompleteRead(LEAK.encode(), 5))),
    "marker-redirect": _steps(reply(LEAK.encode(), status="302 Found", extra=(f"X-Leak: {LEAK}", f"Location: https://evil.example/{LEAK}"))),
    "marker-error-page": _steps(reply(f"<html>{LEAK}</html>".encode(), status="503 Service Unavailable", ctype="text/html")),
    "marker-type": _steps(reply(ctype=f"text/{LEAK}")),
    "marker-garbage": _steps(reply(LEAK.encode())),
    "marker-member-text": _steps(reply(json.dumps({"commit": MERGE, "deployment": LEAK}).encode())),
    "marker-extra-member": _steps(reply(json.dumps({"commit": MERGE, "deployment": DEPLOY, LEAK: LEAK}).encode())),
    "marker-duplicate-member": _steps(reply(f'{{"commit": "{MERGE}", "commit": "{LEAK}", "deployment": "{DEPLOY}"}}'.encode())),
}


@pytest.mark.parametrize("fail", LEAKY.values(), ids=list(LEAKY))
def test_no_exception_text_reply_text_or_header_reaches_a_result_a_log_or_a_capture(env, caplog, capfd, monkeypatch, fail):
    caplog.set_level(0)
    escaped = _watch_threads(monkeypatch)
    fail(env)
    result = env.observe()
    out, err = capfd.readouterr()
    assert set(result["reasons"]) - {"operation"}
    assert LEAK not in caplog.text + out + err
    assert escaped == [] and "Exception in thread" not in caplog.text + out + err


def test_the_reader_writes_nothing_and_uses_no_subprocess_or_store(env):
    before = _tree(env.root)
    env.observe()
    env.observe("bad")
    assert (_tree(env.root), env.touched) == (before, [])
    assert {method for method, *_ in env.hub.calls} == {"POST", "GET"} and [m for m, *_ in env.hub.calls].count("POST") == 1


def _tree(root):
    return sorted((str(path), path.stat().st_size, path.stat().st_mtime_ns) for path in root.rglob("*"))


def test_public_requests_carry_no_credentials_and_use_one_connection_each(env):
    env.observe()
    assert env.wire.opened == env.wire.closed == 2
    assert [{name.lower() for name in headers} for *_, headers in env.wire.requests] == [{"accept", "cache-control", "user-agent"}] * 2


def test_the_marker_connection_is_https_to_the_fixed_host_with_checked_certificates(env, monkeypatch):
    seen = []
    monkeypatch.setattr(http.client, "HTTPSConnection", lambda *args, **kwargs: seen.append((args, kwargs)) or object())
    env.real_open()
    (args, kwargs), = seen
    assert args[0] == "raphael.agentsbridge.net" and kwargs.get("port", args[1] if len(args) > 1 else 443) == 443
    assert 0 < kwargs["timeout"] <= 30 and kwargs["context"].verify_mode == ssl.CERT_REQUIRED and kwargs["context"].check_hostname is True


def test_observation_times_are_actual_utc_in_the_receipt_form(env, monkeypatch):
    monkeypatch.setattr(env.reader, "_utc_now", env.real_now)
    result = env.observe()
    ats = [result[slot]["at"] for slot in ("main", "live", "served")]
    assert all(re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", at) for at in ats) and ats == sorted(ats)
    assert all(abs(calendar.timegm(time.strptime(at, "%Y-%m-%dT%H:%M:%SZ")) - time.time()) < 120 for at in ats)


def test_each_record_is_stamped_after_its_own_reads_completed(env):
    env.observe()
    # (GitHub exchanges made, marker connections opened, closed) when main, live and served were stamped
    assert env.seen == [(2, 0, 0), (3, 0, 0), (4, 2, 2)]


def _served_failure(env, steps, reason, requests=1):
    """One sample fails: no served record, the fixed reason, the other records kept, no second read after a first failure."""
    env.wire.steps[:] = steps
    env.stamps.clear(), env.wire.requests.clear()
    env.wire.opened = env.wire.closed = 0
    result = env.observe()
    assert (result["served"], result["reasons"]["served"]) == (None, reason)
    assert (result["main"], result["live"]) == (main_rec(), live_rec()) and len(env.wire.requests) <= requests
    assert env.wire.closed == sum(1 for step in steps[:env.wire.opened] if not (isinstance(step, tuple) and step[0] == "open"))
    return result


@pytest.mark.parametrize("step", [("open", TimeoutError(LEAK)), ("request", socket.timeout(LEAK)), ("status", TimeoutError(LEAK)),
                                  ("read", TimeoutError(LEAK))], ids=["open", "request", "status", "read"])
def test_marker_timeout_gives_no_served_record(env, step):
    _served_failure(env, [step, reply()], "served_timeout")
    assert env.wire.opened == 1


class Exchange:
    """The marker host as a real local exchange: one socket pair per connection, real http.client parsing on the client end.
    A feeder thread reads the request, then sends the reply part by part; the slow part goes one byte at a time, paced to
    need `span` seconds, far more than the cut budget."""

    def __init__(self, parts, slow=None, span=6.0):
        self.parts, self.slow, self.span = parts, slow, span
        self.stop, self.clients, self.feeders, self.requests = threading.Event(), [], [], []

    def __call__(self):
        client, server = socket.socketpair()
        client.settimeout(30)  # only the total deadline can cut a reply that keeps arriving
        connection = http.client.HTTPConnection("raphael.agentsbridge.net")
        connection.sock = client
        feeder = threading.Thread(target=self._feed, args=(server,), daemon=True)
        self.clients.append(client)
        self.feeders.append(feeder)
        feeder.start()
        return connection

    def _feed(self, server):
        try:
            with server:
                server.settimeout(10)
                request = b""
                while b"\r\n\r\n" not in request:
                    chunk = server.recv(4096)
                    if not chunk:
                        return
                    request += chunk
                self.requests.append(request)
                for name, part in self.parts.items():
                    if name != self.slow:
                        server.sendall(part)
                        continue
                    for index in range(len(part)):
                        if self.stop.wait(self.span / len(part)):
                            return
                        server.sendall(part[index:index + 1])
        except OSError:
            pass

    def finish(self):
        """Stop the feeders, close the client ends; the feeders that are still alive."""
        self.stop.set()
        for feeder in self.feeders:
            feeder.join(10)
        for client in self.clients:
            client.close()
        return [feeder for feeder in self.feeders if feeder.is_alive()]


def _parts(close=False):
    raw = reply(extra=(f"X-Leak: {LEAK}", *(["Connection: close"] if close else [])))
    status, headers = raw.index(b"\r\n") + 2, raw.index(b"\r\n\r\n") + 4
    return {"status line": raw[:status], "header block": raw[status:headers], "body": raw[headers:]}


@pytest.fixture
def budget(env, monkeypatch):
    """The total budget of one sample cut to half a second and the grace to a tenth, so that a finite exchange can outlast it."""
    monkeypatch.setattr(env.reader, "_TIMEOUT", 0.5)
    monkeypatch.setattr(env.reader, "_GRACE", 0.1)


@pytest.fixture
def local(env, budget, monkeypatch):
    """Start the local exchange in place of the reader's connection opener; at teardown every feeder ends and every socket closes."""
    started = []

    def start(slow=None, close=False):
        started.append(Exchange(_parts(close), slow))
        monkeypatch.setattr(env.reader, "_open_marker", started[-1])
        return started[-1]

    yield start
    assert not [feeder for exchange in started for feeder in exchange.finish()]


@pytest.mark.parametrize("slow, close", [("status line", False), ("header block", False), ("body", False), ("body", True)],
                         ids=["status-line", "header-block", "body", "body-of-a-closing-reply"])
def test_a_reply_that_keeps_arriving_past_the_total_budget_is_a_marker_timeout(env, local, monkeypatch, capfd, caplog, slow, close):
    caplog.set_level(0)
    escaped = _watch_threads(monkeypatch)
    exchange = local(slow, close)
    started = time.monotonic()
    result = env.observe()
    elapsed = time.monotonic() - started
    assert (result["served"], result["reasons"]["served"]) == (None, "served_timeout")
    assert (result["main"], result["live"]) == (main_rec(), live_rec()) and set(result["reasons"]) == {"operation", "served"}
    assert elapsed < 4  # the slow part alone needs 6 s
    assert [client.fileno() for client in exchange.clients] == [-1]  # the sample's own close is done when observe() returns
    assert exchange.finish() == [] and len(exchange.requests) == 1  # the feeder ended; no second sample after the failed first
    out, err = capfd.readouterr()
    assert (out, err, escaped) == ("", "", []) and LEAK not in caplog.text


@pytest.mark.parametrize("close", [False, True], ids=["keep-alive", "closing"])
def test_the_same_exchange_without_a_pause_gives_the_usual_served_record_from_two_samples(env, local, monkeypatch, capfd, close):
    escaped = _watch_threads(monkeypatch)
    exchange = local(None, close)
    assert env.observe() == {"main": main_rec(), "live": live_rec(), "served": served_rec(), "operation": None,
                             "reasons": {"operation": NO_OP}, "incomplete": True}
    assert [client.fileno() for client in exchange.clients] == [-1, -1]
    assert exchange.finish() == [] and len(exchange.requests) == 2
    for request in exchange.requests:
        assert request.startswith(b"GET /version.json HTTP/1.1\r\n") and b"authorization" not in request.lower()
        assert b"cookie" not in request.lower()
    assert (capfd.readouterr(), escaped) == (("", ""), [])


class _Stalled:
    """A connection that never returns from request() until released. It has no socket, so nothing can abort it."""

    def __init__(self):
        self.release, self.closed, self.asked = threading.Event(), threading.Event(), []
        self.requested, self.closers = [], []  # the threads that called request() and close()

    def request(self, method, path, body=None, headers=None):
        self.requested.append(threading.current_thread())
        self.release.wait(30)

    def getresponse(self):
        self.asked.append("getresponse")
        raise AssertionError(LEAK)

    def close(self):
        self.closers.append(threading.current_thread())
        self.closed.set()


def test_a_stalled_connection_phase_is_a_marker_timeout_and_the_cut_loose_worker_never_reads(env, budget, monkeypatch, capfd, caplog):
    caplog.set_level(0)
    escaped, stalled, opened = _watch_threads(monkeypatch), _Stalled(), []
    monkeypatch.setattr(env.reader, "_open_marker", lambda: opened.append(stalled) or stalled)
    try:
        started = time.monotonic()
        result = env.observe()
        elapsed = time.monotonic() - started
        assert (result["served"], result["reasons"]["served"]) == (None, "served_timeout")
        assert (result["main"], result["live"]) == (main_rec(), live_rec()) and elapsed < 4 and len(opened) == 1
    finally:
        stalled.release.set()
    assert stalled.closed.wait(10) and stalled.asked == []  # released: the worker saw the cancel, did not read, and closed
    assert stalled.closers == stalled.requested and stalled.requested[0].daemon  # a daemon worker, and only it closes
    out, err = capfd.readouterr()
    assert (out, err, escaped) == ("", "", []) and LEAK not in caplog.text


def test_a_thread_that_cannot_start_is_served_unavailable_without_a_second_sample(env, monkeypatch, capfd, caplog):
    caplog.set_level(0)
    monkeypatch.setattr(threading.Thread, "start", _raiser(RuntimeError(LEAK)))
    result = env.observe()
    assert (result["served"], result["reasons"]["served"]) == (None, "served_unavailable")
    assert (result["main"], result["live"]) == (main_rec(), live_rec()) and env.wire.opened == 0 and env.wire.requests == []
    out, err = capfd.readouterr()
    assert LEAK not in caplog.text + out + err


def test_a_worker_that_ends_without_a_value_or_a_reason_is_served_unavailable(env, monkeypatch):
    monkeypatch.setattr(env.reader, "_get", lambda state, cancelled: None)
    result = env.observe()
    assert (result["served"], result["reasons"]["served"]) == (None, "served_unavailable")
    assert (result["main"], result["live"]) == (main_rec(), live_rec()) and env.wire.opened == 0


class _Reading:
    """A connection that sits inside request() reading its socket, as a stalled handshake would. The abort can reach the socket."""

    def __init__(self):
        self.sock, self.peer = socket.socketpair()
        self.sock.settimeout(30)
        self.closed, self.asked = threading.Event(), []
        self.requested, self.closers = [], []

    def request(self, method, path, body=None, headers=None):
        self.requested.append(threading.current_thread())
        self.sock.recv(1)

    def getresponse(self):
        self.asked.append("getresponse")
        raise AssertionError(LEAK)

    def close(self):
        self.closers.append(threading.current_thread())
        self.sock.close()
        self.closed.set()


def test_the_abort_wakes_a_worker_inside_request_so_that_it_has_closed_when_the_sample_returns(env, budget, monkeypatch, capfd):
    escaped, reading = _watch_threads(monkeypatch), _Reading()
    monkeypatch.setattr(env.reader, "_open_marker", lambda: reading)
    try:
        started = time.monotonic()
        result = env.observe()
        elapsed = time.monotonic() - started
        assert (result["served"], result["reasons"]["served"]) == (None, "served_timeout") and elapsed < 4
        assert reading.closed.is_set() and reading.asked == []  # woken by the shutdown, not by its 30 s socket timeout
        assert reading.closers == reading.requested != []  # only the worker closed it
    finally:
        reading.peer.close()
        reading.sock.close()
    assert (capfd.readouterr(), escaped) == (("", ""), [])


@pytest.mark.parametrize("where", ["state", "connection"])
def test_the_abort_finds_the_socket_in_the_state_or_on_the_connection_and_shuts_it_down(env, where):
    client, server = socket.socketpair()
    try:
        env.reader._abort({"sock": client} if where == "state" else {"connection": SimpleNamespace(sock=client)})
        server.settimeout(5)
        assert server.recv(1) == b""
    finally:
        client.close()
        server.close()


def test_the_abort_leaves_the_tls_object_of_an_ssl_socket_alone(env):
    client, server = socket.socketpair()
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    wrapped = context.wrap_socket(client, server_hostname="raphael.agentsbridge.net", do_handshake_on_connect=False)
    try:
        env.reader._abort({"sock": wrapped})
        assert wrapped._sslobj is not None  # SSLSocket.shutdown would drop it
        server.settimeout(5)
        assert server.recv(1) == b""
    finally:
        wrapped.close()
        server.close()


def test_the_abort_ignores_a_missing_socket_and_a_dead_one(env):
    dead, peer = socket.socketpair()
    dead.close()
    for state in ({}, {"sock": None}, {"connection": None}, {"connection": object()}, {"connection": SimpleNamespace(sock=None)},
                  {"sock": dead}, {"connection": SimpleNamespace(sock=dead)}, {"sock": object()}, {"sock": _Socket(b"")}):
        assert env.reader._abort(state) is None
    peer.close()


@pytest.mark.parametrize("step", [
    ("open", ConnectionRefusedError(LEAK)), ("open", ssl.SSLCertVerificationError(LEAK)), ("open", socket.gaierror(LEAK)),
    ("request", BrokenPipeError(LEAK)), ("status", http.client.RemoteDisconnected(LEAK)), ("status", http.client.BadStatusLine(LEAK)),
    ("status", OSError(LEAK)), ("read", ConnectionResetError(LEAK)), ("read", http.client.IncompleteRead(b"{", 5)),
    ("read", RuntimeError(LEAK)), reply()[:-10], reply().replace(b"HTTP/1.1 200 OK", b"garbage", 1),
], ids=["refused", "tls", "dns", "send", "disconnected", "bad-status-line", "oserror", "reset", "incomplete", "unexpected", "truncated",
        "not-http"])
def test_marker_connection_tls_or_body_read_error(env, step):
    _served_failure(env, [step, reply()], "served_unavailable")
    assert env.wire.opened == 1


@pytest.mark.parametrize("status", ["201 Created", "204 No Content", "206 Partial Content", "301 Moved Permanently", "302 Found",
                                    "304 Not Modified", "307 Temporary Redirect", "308 Permanent Redirect", "401 Unauthorized",
                                    "403 Forbidden", "404 Not Found", "429 Too Many Requests", "500 Internal Server Error",
                                    "503 Service Unavailable"])
def test_marker_http_status_other_than_200_follows_no_redirect(env, status):
    _served_failure(env, [reply(status=status, extra=(f"Location: https://evil.example/{LEAK}",)), reply()], "served_http_status")
    assert (env.wire.opened, [path for _, path, _ in env.wire.requests]) == (1, ["/version.json"])


BODIES = {
    "empty": b"", "oversized-object": json.dumps({"commit": MERGE, "deployment": DEPLOY, "pad": "x" * 2000}).encode(),
    "oversized-padding": b" " * 2000 + json.dumps({"commit": MERGE, "deployment": DEPLOY}).encode(), "unterminated": b'{"commit": "',
    "not-json": b"<html>nope</html>", "brace": b"{", "list": b"[]", "string": b'"x"', "number": b"7", "null": b"null", "true": b"true",
    "bom": b"\xef\xbb\xbf" + json.dumps({"commit": MERGE, "deployment": DEPLOY}).encode(), "invalid-utf8": b'{"commit": "\xff"}',
    "trailing-nul": json.dumps({"commit": MERGE, "deployment": DEPLOY}).encode() + b"\x00",
    "trailing-text": json.dumps({"commit": MERGE, "deployment": DEPLOY}).encode() + b" x", "too-deep": b"[" * 1000,
    "two-objects": json.dumps({"commit": MERGE, "deployment": DEPLOY}).encode() * 2,
}


@pytest.mark.parametrize("body", BODIES.values(), ids=list(BODIES))
def test_marker_empty_oversized_or_malformed_body(env, body):
    _served_failure(env, [reply(body), reply()], "served_invalid_marker")


@pytest.mark.parametrize("ctype", ["text/html", "text/plain", "application/jsonx", "application/json-seq", "application/vnd.api+json",
                                   "application/json; charset=latin-1", "application/json; charset=utf-8; x=y", "application/json, text/html",
                                   "application/octet-stream", "é/json", None], ids=[f"type{n}" for n in range(11)])
def test_marker_wrong_media_type(env, ctype):
    _served_failure(env, [reply(ctype=ctype), reply()], "served_invalid_marker")
    _served_failure(env, [reply(extra=("Content-Type: text/html",)), reply()], "served_invalid_marker")


def _members(**members):
    return json.dumps({"commit": MERGE, "deployment": DEPLOY, **members}).encode()


MEMBERS = {
    "missing-commit": b'{"deployment": "e1baf588"}', "missing-deployment": json.dumps({"commit": MERGE}).encode(),
    "empty-object": b"{}", "extra-member": _members(extra=1), "extra-null": _members(build=None),
    "duplicate-commit": b'{"commit": "%s", "commit": "%s", "deployment": "e1baf588"}' % (MERGE.encode(), MERGE.encode()),
    "duplicate-commit-differing": b'{"commit": "%s", "commit": "%s", "deployment": "e1baf588"}' % (OLD_SERVED.encode(), MERGE.encode()),
    "duplicate-deployment": b'{"commit": "%s", "deployment": "e1baf588", "deployment": "e1baf588"}' % MERGE.encode(),
    "null-commit": _members(commit=None), "null-deployment": _members(deployment=None), "number-commit": _members(commit=12),
    "list-deployment": _members(deployment=["e1baf588"]), "bool-commit": _members(commit=True),
    "nan-commit": b'{"commit": NaN, "deployment": "e1baf588"}', "uppercase-commit": _members(commit=MERGE.upper()),
    "zero-commit": _members(commit="0" * 40), "short-commit": _members(commit=MERGE[:-1]), "long-commit": _members(commit=MERGE + "0"),
    "non-hex-commit": _members(commit="g" * 40), "padded-commit": _members(commit=" " + MERGE[1:]), "newline-commit": _members(commit=MERGE + "\n"),
    "multibyte-commit": _members(commit="é" * 40), "fullwidth-commit": _members(commit="１" * 40),
    "raw-multibyte-commit": ('{"commit": "%s", "deployment": "e1baf588"}' % ("é" * 40)).encode(),
    "nul-commit": _members(commit=MERGE[:-1] + "\x00"), "empty-commit": _members(commit=""),
    "uppercase-deployment": _members(deployment="E1BAF588"), "short-deployment": _members(deployment="e1baf58"),
    "long-deployment": _members(deployment="e1baf5880"), "non-hex-deployment": _members(deployment="e1baf58g"),
    "empty-deployment": _members(deployment=""), "multibyte-deployment": _members(deployment="é1baf588"),
    "fullwidth-deployment": _members(deployment="１２３４５６７８"), "nul-deployment": _members(deployment="e1baf5\x00\x00"),
    "newline-deployment": _members(deployment="e1baf588\n"),
}


@pytest.mark.parametrize("body", MEMBERS.values(), ids=list(MEMBERS))
def test_marker_identity_member_missing_duplicate_extra_malformed_or_null(env, body):
    _served_failure(env, [reply(body), reply()], "served_invalid_marker")
    _served_failure(env, [reply(), reply(body)], "served_invalid_marker", requests=2)


@pytest.mark.parametrize("ctype", ["application/json", "application/json; charset=utf-8", "APPLICATION/JSON; Charset=UTF-8"])
def test_a_json_media_type_with_the_utf8_charset_is_accepted(env, ctype):
    env.wire.steps[:] = [reply(ctype=ctype, deployment="00000000")] * 2
    assert env.observe()["served"] == served_rec(deployment="00000000")


@pytest.mark.parametrize("first, second", [((MERGE, DEPLOY), (MERGE, REDEPLOY)), ((MERGE, REDEPLOY), (MERGE, DEPLOY))])
def test_one_commit_with_two_deployments_is_no_served_record(env, first, second):
    _served_failure(env, [reply(commit=first[0], deployment=first[1]), reply(commit=second[0], deployment=second[1])],
                    "served_deployment_changed", requests=2)
    assert env.wire.opened == 2


def test_two_usable_replies_with_different_heads_keep_both_and_the_last_identity(env):
    env.wire.steps[:] = [reply(commit=OLD_SERVED, deployment=DEPLOY), reply(commit=MERGE, deployment=REDEPLOY)]
    assert env.observe()["served"] == served_rec(heads=(OLD_SERVED, MERGE), deployment=REDEPLOY)
    env.wire.steps[:] = [reply(commit=MERGE, deployment=REDEPLOY), reply(commit=OLD_SERVED, deployment=DEPLOY)]
    assert env.observe()["served"] == served_rec(heads=(MERGE, OLD_SERVED), deployment=DEPLOY, n=85)


def test_duplicate_samples_give_one_head(env):
    env.wire.steps[:] = [reply(commit=OLD_SERVED), reply(commit=OLD_SERVED)]
    assert env.observe()["served"] == served_rec(heads=(OLD_SERVED,))


def test_a_failed_read_never_promotes_an_older_sample(env):
    env.wire.steps[:] = [reply(commit=OLD_SERVED), reply(commit=MERGE), reply(commit=OLD_SERVED), ("read", OSError(LEAK)),
                         ("open", OSError(LEAK)), reply(commit=MERGE)]
    first, second, third = env.observe(), env.observe(), env.observe()
    assert first["served"]["heads"] == [OLD_SERVED, MERGE]
    assert [(r["served"], r["reasons"]["served"]) for r in (second, third)] == [(None, "served_unavailable")] * 2
    assert (env.wire.opened, env.wire.steps) == (5, [reply(commit=MERGE)])


REFS = {
    "absent": (404, None, False), "no-sha": (200, {"object": {}}, False), "no-object": (200, {"ref": "refs/heads/x"}, False),
    "malformed": (200, {"object": {"sha": "xyz"}}, False), "uppercase": MERGE.upper(), "short": MERGE[:-1], "long": MERGE + "0",
    "zero": "0" * 40, "multibyte": "é" * 40, "fullwidth": "１" * 40, "nul": MERGE[:-1] + "\0", "newline": MERGE + "\n", "empty": "",
    "number": (200, {"object": {"sha": 12}}, False), "list-body": (200, [], False), "no-body": (200, None, False),
    "created": (201, {"object": {"sha": MERGE}}, False), "partial": (206, {"object": {"sha": MERGE}}, False),
    "server-error": (500, None, False), "forbidden": (403, None, False), "unauthorized": (401, None, False),
    "bad-response": gh.GitHubTransportError("bad_response"), "network": gh.GitHubTransportError("network_error"),
    "oserror": OSError(LEAK), "unexpected": RuntimeError(LEAK),
}


@pytest.mark.parametrize("branch", ["main", "live"])
@pytest.mark.parametrize("answer", REFS.values(), ids=list(REFS))
def test_ref_absent_invalid_or_unreadable_leaves_that_record_none_and_keeps_the_others(env, branch, answer):
    env.hub.refs[branch] = answer
    result = env.observe()
    expected = {"main": main_rec(), "live": live_rec(n=80 if branch == "main" else 81), "served": served_rec(n=81)}
    expected[branch] = None
    assert {slot: result[slot] for slot in expected} == expected
    assert result["reasons"] == {branch: f"{branch}_unavailable", "operation": NO_OP}
    assert len(env.hub.gets) == (2 if branch == "main" else 3) and env.wire.opened == 2


def test_both_refs_unreadable_still_reads_the_marker_and_asks_for_no_quality(env):
    env.hub.refs.update(main=(404, None, False), live=OSError(LEAK))
    result = env.observe()
    assert (result["main"], result["live"], result["served"]) == (None, None, served_rec(n=80))
    assert result["reasons"] == {"main": "main_unavailable", "live": "live_unavailable", "operation": NO_OP} and len(env.hub.gets) == 2


def test_refs_keep_the_observed_sha_even_when_it_differs_from_the_attempt_merge(env):
    env.hub.refs.update(main=OTHER, live=OTHER)
    result = env.observe()
    assert (result["main"], result["live"]) == (main_rec(head=OTHER), live_rec(head=OTHER)) and OTHER != MERGE
    assert env.hub.gets[-1] == f"/repos/{REAL}/commits/{OTHER}/check-runs?filter=latest&check_name=quality&per_page=100"


def test_a_transport_that_cannot_be_built_leaves_both_refs_unavailable_and_the_marker_read(env, monkeypatch):
    monkeypatch.setattr(env.reader, "GitHubTransport", _raiser(gh.GitHubTransportError("bad_repository")))
    result = env.observe()
    assert (result["main"], result["live"], result["served"], env.hub.calls) == (None, None, served_rec(n=80), [])
    assert result["reasons"] == {"main": "main_unavailable", "live": "live_unavailable", "operation": NO_OP}


@pytest.mark.parametrize("key", [None, b"not a key"], ids=["missing", "invalid"])
def test_a_missing_or_invalid_app_key_leaves_both_refs_unavailable_without_a_call(env, key):
    pem = env.root / "secrets" / "github-app" / "raphael-agent-factory.pem"
    pem.unlink() if key is None else pem.write_bytes(key)
    result = env.observe()
    assert (result["main"], result["live"], env.hub.calls) == (None, None, [])
    assert result["reasons"] == {"main": "main_unavailable", "live": "live_unavailable", "operation": NO_OP}


UNUSABLE = {
    "no-runs": page(), "other-name": page(run(name="lint")), "name-case": page(run(name="Quality")),
    "name-padded": page(run(name="quality ")), "name-multibyte": page(run(name="qualité")), "name-nul": page(run(name="quality\0")),
    "queued": page(run(status="queued", conclusion=None)), "in-progress": page(run(status="in_progress", conclusion=None)),
    "no-status": page(run(status=None)), "completed-no-conclusion": page(run(conclusion=None)),
    "unknown-conclusion": page(run(conclusion="succeeded")), "upper-conclusion": page(run(conclusion="SUCCESS")),
    "empty-conclusion": page(run(conclusion="")), "multibyte-conclusion": page(run(conclusion="é")),
    "nul-conclusion": page(run(conclusion="success\0")), "pending-conclusion": page(run(conclusion="pending")),
    "error-conclusion": page(run(conclusion="error")), "number-conclusion": page(run(conclusion=1)),
    "same-suite": page(run(id=1), run(id=2)), "no-suite-ids": page(run(id=1, check_suite={}), run(id=2, check_suite={})),
    "zero-suite": page(run(id=1, check_suite={"id": 0}), run(id=2, check_suite={"id": 20})),
    "negative-suite": page(run(id=1, check_suite={"id": -5}), run(id=2, check_suite={"id": 20})),
    "bool-suite": page(run(id=1, check_suite={"id": True}), run(id=2, check_suite={"id": 20})),
    "one-suite-unknown": page(run(id=1, check_suite={"id": None}), run(id=2, check_suite={"id": 20})),
    "same-run-twice": page(run(id=1), run(id=1, check_suite={"id": 20})), "no-run-id": page(run(id=None)),
    "bool-run-id": page(run(id=True)), "newest-suite-pending": page(run(id=1), run(id=2, check_suite={"id": 20}, status="in_progress", conclusion=None)),
    "newest-suite-false-target": page(run(id=1), run(id=2, check_suite={"id": 20}, head_sha=OTHER)),
    "count-too-high": page(run(), total=2), "count-too-low": page(run(), total=0), "count-negative": page(total=-1),
    "count-missing": (200, {"check_runs": [run()]}, False), "count-over-100": page(*[run(id=n, check_suite={"id": n}) for n in range(1, 102)]),
    "more-pages": page(run(), more=True), "more-unknown": page(run(), more=None), "null-row": page(run(), None, total=2),
    "text-row": page(run(), "x", total=2), "not-found": (404, None, False), "server-error": (500, None, False),
    "forbidden": (403, None, False), "no-rows": (200, {"check_runs": "x"}, False), "list-body": (200, [], False),
    "created": (201, page(run())[1], False), "accepted": (202, page(run())[1], False), "partial": (206, page(run())[1], False),
    "network": gh.GitHubTransportError("network_error"), "oserror": OSError(LEAK), "unexpected": RuntimeError(LEAK),
}


def _no_quality(env, answer):
    env.hub.runs = answer
    result = env.observe()
    assert result["main"] == main_rec(quality=None) and (result["live"], result["served"]) == (live_rec(), served_rec())
    assert result["reasons"] == {"quality": "quality_unavailable", "operation": NO_OP} and len(env.hub.gets) == 3


@pytest.mark.parametrize("answer", UNUSABLE.values(), ids=list(UNUSABLE))
def test_quality_missing_pending_ambiguous_or_unreadable_keeps_the_main_ref_with_no_quality(env, answer):
    _no_quality(env, answer)


@pytest.mark.parametrize("head", [OTHER, OTHER.upper(), MERGE[:-1], "0" * 40, MERGE[:-1] + "\0", "é" * 40, None],
                         ids=["other", "uppercase", "short", "zero", "nul", "multibyte", "none"])
def test_a_false_quality_target_is_no_quality(env, head):
    _no_quality(env, page(run(head_sha=head)))


@pytest.mark.parametrize("answer, conclusion", [
    (page(run()), "success"), (page(run(check_suite={"id": None})), "success"), (page(run(check_suite={"id": 0})), "success"),
    (page(run(id=1, conclusion="failure"), run(id=2, check_suite={"id": 20})), "success"),
    (page(run(id=2, check_suite={"id": 20}), run(id=1, conclusion="failure")), "success"),
    (page(run(id=1), run(id=2, check_suite={"id": 20}, conclusion="failure")), "failure"),
    (page(run(id=1, check_suite={"id": 5}, conclusion="failure"), run(id=2, check_suite={"id": 30}),
          run(id=3, check_suite={"id": 20}, conclusion="failure")), "success"),
    (page(run(id=1), run(id=2, name="lint", check_suite={"id": 99}, conclusion="failure")), "success"),
    (page(*[run(id=n, name="lint", check_suite={"id": n}) for n in range(2, 101)], run()), "success"),
], ids=["single", "single-no-suite-id", "single-zero-suite-id", "newest-suite", "newest-suite-last", "newest-suite-failure",
        "newest-of-three", "other-names-ignored", "exactly-100"])
def test_the_run_is_selected_before_its_conclusion_is_judged(env, answer, conclusion):
    env.hub.runs = answer
    assert env.observe()["main"] == main_rec(quality=conclusion)


@pytest.mark.parametrize("conclusion", ["success", "failure", "cancelled", "skipped", "neutral", "timed_out", "action_required", "stale",
                                        "startup_failure"])
def test_each_known_conclusion_is_copied_for_the_observed_head(env, conclusion):
    env.hub.refs["main"] = OTHER
    env.hub.runs = page(run(OTHER, conclusion=conclusion))
    assert env.observe()["main"]["quality"] == {"name": "quality", "head": OTHER, "conclusion": conclusion}


OLD_PAIR, NEW_PAIR = (OLD_SERVED, OLD_SERVED), (MERGE, MERGE)
STAGES = {"intent": (OLD_LIVE, OLD_PAIR, "move_live_eligible"), "moved": (MERGE, OLD_PAIR, "publish_eligible"),
          "dispatched": (MERGE, OLD_PAIR, "await_publication"), "published": (MERGE, NEW_PAIR, "await_page_results"),
          "verified": (MERGE, NEW_PAIR, None)}


def fed(env, stage, live, commits, **edits):
    """The reader's result for these refs and marker commits, and the stage's receipt fixture holding the reader's records."""
    assert R.Facts().key == KEY
    env.hub.refs.update(main=MERGE, live=live)
    env.wire.steps[:] = [reply(commit=commit) for commit in commits]
    result = env.observe()
    deployed = {"operation.result.deployment": DEPLOY, "operation.result.build": DEPLOY} if stage in ("published", "verified") else {}
    records = {slot: result[slot] for slot in ("main", "live", "served")}
    return result, R.edit(R.build(stage, R.Facts()), {**records, **deployed, **edits})


@pytest.mark.parametrize("stage", ["intent", "moved", "dispatched", "published"])
def test_the_checker_accepts_each_record_and_allows_the_stage_when_the_fixture_holds_the_operation(env, stage):
    live, commits, code = STAGES[stage]
    decision = R.run(fed(env, stage, live, commits)[1])
    assert (decision.allowed, decision.code) == (True, code), decision.detail


def test_a_new_attempt_carries_no_operation_and_stays_allowed(env):
    result, receipt = fed(env, "new", OLD_LIVE, OLD_PAIR)
    assert receipt["operation"] is None is result["operation"]
    decision = R.run(receipt)
    assert (decision.allowed, decision.code, decision.action) == (True, "eligible_new_attempt", "record_intent")


@pytest.mark.parametrize("stage", list(STAGES))
def test_a_live_and_served_match_without_an_operation_stops_before_move_publication_and_verification(env, stage):
    live, commits, _ = STAGES[stage]
    result, receipt = fed(env, stage, live, commits, operation=None)
    decision = R.run(receipt)
    R.stopped(decision, "stopped_missing_authority_or_proof", "operation")
    assert (decision.action, decision.evidence["missing"], result["operation"]) == ("none", ["operation"], None)


def test_repeat_with_a_valid_stored_proof_and_no_operation_stops_on_the_missing_operation(env, monkeypatch):
    ticks = iter(range(200, 300))
    monkeypatch.setattr(env.reader, "_utc_now", lambda: R.T(next(ticks)))
    env.hub.refs.update(main=MERGE, live=MERGE)
    env.wire.steps[:] = [reply(), reply()]
    result = env.observe()
    assert [result[slot]["at"] for slot in ("main", "live", "served")] == [R.T(200), R.T(201), R.T(202)]
    stored = R.build_repeat(R.Facts())
    assert R.run(stored).code == "already_verified" and stored["log"][0]["state"] == "verified" and stored["log"][0]["proof"]
    receipt = R.edit(stored, {"main": result["main"], "live": result["live"], "served": result["served"], "operation": result["operation"]})
    decision = R.run(receipt)
    R.stopped(decision, "stopped_missing_authority_or_proof", "operation")
    assert (decision.action, decision.evidence["missing"]) == ("none", ["operation"])


@pytest.mark.parametrize("stage, live, commits, code", [
    ("dispatched", MERGE, [OLD_SERVED, MERGE], "stopped_stale_head"), ("dispatched", MERGE, [MERGE, OLD_SERVED], "stopped_stale_head"),
    ("dispatched", MERGE, [OLD_SERVED, OLD_SERVED], "await_publication"), ("intent", OLD_LIVE, [OLD_SERVED, MERGE], "stopped_stale_head"),
    ("moved", MERGE, [MERGE, OLD_SERVED], "stopped_stale_head"), ("published", MERGE, [OLD_SERVED, MERGE], "stopped_publication"),
    ("published", MERGE, [MERGE, OLD_SERVED], "stopped_publication"), ("published", MERGE, [MERGE, MERGE], "await_page_results"),
], ids=["dispatched-mixed", "dispatched-mixed-reversed", "dispatched-duplicate-control", "intent-mixed", "moved-mixed",
        "published-mixed", "published-mixed-reversed", "published-duplicate-control"])
def test_a_mixed_head_list_fails_the_singleton_gate_when_the_other_evidence_is_complete(env, stage, live, commits, code):
    result, receipt = fed(env, stage, live, commits)
    assert result["served"]["heads"] == list(dict.fromkeys(commits))
    decision = R.run(receipt)
    assert (decision.allowed, decision.code) == (code.startswith(("await", "publish", "move")), code), decision.detail


@pytest.mark.parametrize("answer", [page(run(conclusion="failure")), page(run(conclusion="cancelled")),
                                    page(run(status="queued", conclusion=None)), (500, None, False)],
                         ids=["failure", "cancelled", "pending", "unreadable"])
def test_a_quality_other_than_success_cannot_pass_the_move_gate(env, answer):
    env.hub.runs = answer
    result, receipt = fed(env, "intent", OLD_LIVE, OLD_PAIR)
    R.stopped(R.run(receipt), "stopped_missing_authority_or_proof", "main")
    assert result["main"]["quality"] != {"name": "quality", "head": MERGE, "conclusion": "success"}


def test_hosting_read_disabled_is_carried_in_every_outcome(env):
    scenarios = [lambda: None, lambda: env.wire.steps.insert(0, ("open", OSError(LEAK))), lambda: env.hub.refs.update(main=(404, None, False)),
                 lambda: setattr(env.hub, "runs", (500, None, False))]
    for scenario in scenarios:
        env.wire.steps[:] = [reply(), reply()]
        env.hub.refs.update(main=MERGE, live=OLD_LIVE)
        env.hub.runs = None
        scenario()
        result = env.observe()
        assert (result["operation"], result["reasons"]["operation"], result["incomplete"]) == (None, NO_OP, True)
    assert env.observe("bad")["reasons"]["operation"] == NO_OP
