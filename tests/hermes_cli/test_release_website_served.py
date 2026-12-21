"""Focused tests of the read-only publication and served-version reader (website release card 2).

The public host and GitHub are local stand-ins: the host at the reader's marker-connection seam (the
reader's own response class reads the scripted bytes, or a real local socket-pair exchange for the total time bound),
GitHub at the transport's one exchange function (real GitHubTransport, real App JWT signing). The real
receipt checker judges the records the reader emits.
"""
import calendar
import functools
import gzip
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
    sock = None  # as http.client's connection before its connect(): the reader connects it itself
    response_class = http.client.HTTPResponse  # the reader sets its own; a reply is parsed by the class that the connection holds

    def __init__(self, wire, step):
        self.wire, self.step = wire, step

    def _fails(self, stage):
        if isinstance(self.step, tuple) and self.step[0] == stage:
            raise self.step[1]

    def connect(self):
        self.wire.events.append("connect")
        self._fails("connect")

    def request(self, method, path, body=None, headers=None):
        self.wire.events.append("request")
        self._fails("request")
        self.wire.requests.append((method, path, dict(headers or {})))

    def getresponse(self):
        self.wire.events.append("getresponse")
        self._fails("status")
        failing = isinstance(self.step, tuple)  # the only step left is ("read", error)
        response = self.response_class(_Socket(reply() if failing else self.step))
        response.begin()
        if failing:
            response.read = response.read1 = _raiser(self.step[1])
        return response

    def close(self):
        self.wire.closed += 1


class Wire:
    """The public host: one scripted step per connection, raw reply bytes or (stage, error)."""

    connection = _Connection  # a test may put another class here: it is made with (wire, step)

    def __init__(self, *steps):
        self.steps, self.requests, self.opened, self.closed, self.events = list(steps), [], 0, 0, []

    def __call__(self):
        self.opened += 1
        step = self.steps.pop(0)
        if isinstance(step, tuple) and step[0] == "open":
            raise step[1]
        return self.connection(self, step)


def run(head=MERGE, **fields):
    row = {"id": 1, "head_sha": head, "name": "quality", "status": "completed", "conclusion": "success",
           "check_suite": {"id": 10}, "output": {"annotations_count": 0}}
    return {**row, **fields}


def page(*rows, total=None, more=False):
    return 200, {"total_count": len(rows) if total is None else total, "check_runs": list(rows)}, more


def ref_body(branch, sha=MERGE, **changes):
    """What GitHub answers for one branch ref: the ref it names and the object it points at, with the kind of that object;
    `changes` puts another value (any, None too) as `ref` or as the object's `type`."""
    return {"ref": changes.get("ref", f"refs/heads/{branch}"), "object": {"sha": sha, "type": changes.get("type", "commit")}}


class Hub:
    """GitHub: the answer to each exchange the transport makes, by ref name or check-run page."""

    def __init__(self):
        self.calls, self.refs, self.runs = [], {"main": MERGE, "live": OLD_LIVE}, None

    def __call__(self, method, target, authorization, payload=None):
        self.calls.append((method, target, authorization, payload))
        if method == "POST":
            return 201, {"token": TOKEN, "permissions": payload["permissions"], "repositories": [{"full_name": REAL}]}, None
        if "/git/ref/heads/" in target:
            branch = target.rsplit("/", 1)[1]
            answer = self.refs[branch]
            answer = (200, ref_body(branch, answer), False) if isinstance(answer, str) else answer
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
    "marker-connect": _steps(("connect", OSError(LEAK))),
    "marker-connect-tls": _steps(("connect", ssl.SSLCertVerificationError(LEAK))),
    "marker-connect-timeout": _steps(("connect", TimeoutError(LEAK))),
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


def _parts(close=False, raw=None):
    raw = raw or reply(extra=(f"X-Leak: {LEAK}", *(["Connection: close"] if close else [])))
    status, headers = raw.index(b"\r\n") + 2, raw.index(b"\r\n\r\n") + 4
    return {"status line": raw[:status], "header block": raw[status:headers], "body": raw[headers:]}


@pytest.fixture
def budget(env, monkeypatch):
    """The total budget of one sample cut to half a second, so that a finite exchange can outlast it. The grace stays a generous two
    seconds: the join of a worker that the cut wakes ends with it, and no test rests on a worker finishing within a short grace."""
    monkeypatch.setattr(env.reader, "_TIMEOUT", 0.5)
    monkeypatch.setattr(env.reader, "_GRACE", 2)


@pytest.fixture
def local(env, budget, monkeypatch):
    """Start the local exchange in place of the reader's connection opener; at teardown every feeder ends and every socket closes."""
    started = []

    def start(slow=None, close=False, raw=None):
        started.append(Exchange(_parts(close, raw), slow))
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

    sock = None

    def __init__(self):
        self.entered, self.release, self.closed, self.asked = threading.Event(), threading.Event(), threading.Event(), []
        self.requested, self.closers = [], []  # the threads that called request() and close()

    def connect(self):
        pass

    def request(self, method, path, body=None, headers=None):
        self.requested.append(threading.current_thread())
        self.entered.set()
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
        result = env.observe()
        assert (result["served"], result["reasons"]["served"]) == (None, "served_timeout")
        assert (result["main"], result["live"]) == (main_rec(), live_rec()) and len(opened) == 1
        assert stalled.entered.wait(5), "the worker never reached request()"
        assert not stalled.closed.is_set()  # still inside request(): the sample returned without it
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
        result = env.observe()
        assert (result["served"], result["reasons"]["served"]) == (None, "served_timeout")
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


class _Hanging:
    """A connection with no socket whose connect() returns only when released, as a connect nobody answers would: nothing can
    abort it. Every call it gets is noted with the thread that made it."""

    sock = None

    def __init__(self):
        self.entered, self.release, self.closed, self.calls = threading.Event(), threading.Event(), threading.Event(), []

    @property
    def names(self):
        return [name for name, _ in self.calls]

    def connect(self):
        self.calls.append(("connect", threading.current_thread()))
        self.entered.set()
        self.release.wait(30)

    def request(self, method, path, body=None, headers=None):
        self.calls.append(("request", threading.current_thread()))

    def getresponse(self):
        self.calls.append(("getresponse", threading.current_thread()))
        raise AssertionError(LEAK)

    def close(self):
        self.calls.append(("close", threading.current_thread()))
        self.closed.set()


class _Dialing:
    """A connection that opens its socket the way http.client's connect() does and then stalls reading it: inside connect() (a
    handshake nobody answers), or with `where` "request" inside request(), after the connection let go of its socket attribute.
    Only a shutdown of that socket frees the worker: the socket's own timeout is 30 s."""

    sock = None

    def __init__(self, where):
        self.where, self.mine, self.peer, self.closed, self.calls = where, None, None, threading.Event(), []

    @property
    def names(self):
        return [name for name, _ in self.calls]

    def connect(self):
        self.calls.append(("connect", threading.current_thread()))
        self.mine, self.peer = socket.socketpair()
        self.mine.settimeout(30)
        self.sock = self.mine
        if self.where == "connect":
            self.mine.recv(1)

    def request(self, method, path, body=None, headers=None):
        self.calls.append(("request", threading.current_thread()))
        if self.where == "request":
            self.sock = None
            self.mine.recv(1)

    def getresponse(self):
        self.calls.append(("getresponse", threading.current_thread()))
        raise AssertionError(LEAK)

    def close(self):
        self.calls.append(("close", threading.current_thread()))
        if self.mine is not None:
            self.mine.close()
        self.closed.set()


class _Clock:
    """The reader's monotonic clock as a test holds it: it moves only when a stand-in moves it."""

    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def _moving(clock, **seconds):
    """A connection class for Wire whose connect, request, status (the arrival of the reply's head) and close each take the given
    seconds of the clock. What each reply leaves of its stream after the head is a _Spy, kept in .bodies."""
    bodies = []

    class Moving(_Connection):
        def connect(self):
            super().connect()
            clock.now += seconds.get("connect", 0)

        def request(self, method, path, body=None, headers=None):
            super().request(method, path, body, headers)
            clock.now += seconds.get("request", 0)

        def getresponse(self):
            response = super().getresponse()
            body = response.fp = _Spy(response.fp.read())
            bodies.append(body)
            clock.now += seconds.get("status", 0)
            return response

        def close(self):
            super().close()
            clock.now += seconds.get("close", 0)

    Moving.bodies = bodies
    return Moving


def _release_after_the_abort(env, monkeypatch, entered, release):
    """A worker that a stand-in holds is released by the sample's own cut and by nothing else: after the real abort has run, and once
    the worker is inside the held call. Returns the list of what went wrong, which the test checks after observe() returns."""
    abort, wrong = env.reader._abort, []

    def aborted(state):
        abort(state)
        if not entered.wait(5):
            wrong.append("the worker was not inside the held call 5 s after the sample was cut")
        release.set()

    monkeypatch.setattr(env.reader, "_abort", aborted)
    return wrong


def test_a_connect_that_outlasts_the_deadline_is_a_marker_timeout_and_the_released_worker_sends_nothing(env, budget, monkeypatch, capfd, caplog):
    caplog.set_level(0)
    escaped, hanging, opened = _watch_threads(monkeypatch), _Hanging(), []
    monkeypatch.setattr(env.reader, "_open_marker", lambda: opened.append(hanging) or hanging)
    try:
        result = env.observe()
        assert (result["served"], result["reasons"]["served"]) == (None, "served_timeout")
        assert (result["main"], result["live"]) == (main_rec(), live_rec()) and len(opened) == 1
        assert hanging.entered.wait(5), "the worker never reached connect()"
        assert hanging.names == ["connect"] and not hanging.closed.is_set()  # still inside connect(): nothing sent, nothing closed
    finally:
        hanging.release.set()
    assert hanging.closed.wait(10)
    assert hanging.names == ["connect", "close"]  # released: the worker saw the cancel, sent nothing, asked for no reply, and closed
    assert {thread for _, thread in hanging.calls} == {hanging.calls[0][1]} and hanging.calls[0][1].daemon  # only the worker
    out, err = capfd.readouterr()
    assert (out, err, escaped) == ("", "", []) and LEAK not in caplog.text


def test_a_connect_that_ends_after_the_deadline_but_inside_the_grace_is_still_a_marker_timeout(env, budget, monkeypatch, capfd, caplog):
    caplog.set_level(0)
    escaped, hanging = _watch_threads(monkeypatch), _Hanging()
    monkeypatch.setattr(env.reader, "_monotonic", _Clock())  # frozen: only the cancel can stop the worker, not the clock
    monkeypatch.setattr(env.reader, "_open_marker", lambda: hanging)
    wrong = _release_after_the_abort(env, monkeypatch, hanging.entered, hanging.release)  # inside the grace, once the cut has been made
    result = env.observe()
    assert not wrong, wrong
    assert (result["served"], result["reasons"]["served"]) == (None, "served_timeout")
    assert (result["main"], result["live"]) == (main_rec(), live_rec())
    assert hanging.closed.is_set() and hanging.names == ["connect", "close"]  # closed when the sample returned, and nothing sent
    out, err = capfd.readouterr()
    assert (out, err, escaped) == ("", "", []) and LEAK not in caplog.text


@pytest.mark.parametrize("where, names", [("connect", ["connect", "close"]), ("request", ["connect", "request", "close"])],
                         ids=["stalled-inside-connect", "stalled-inside-request-on-a-socket-the-connection-let-go-of"])
def test_a_worker_stalled_on_the_socket_the_connect_opened_is_woken_by_the_abort_and_closes(env, budget, monkeypatch, capfd, where, names):
    escaped, dialing = _watch_threads(monkeypatch), _Dialing(where)
    monkeypatch.setattr(env.reader, "_open_marker", lambda: dialing)
    try:
        result = env.observe()
        assert (result["served"], result["reasons"]["served"]) == (None, "served_timeout")
        assert (result["main"], result["live"]) == (main_rec(), live_rec())
        assert dialing.closed.is_set() and dialing.names == names  # woken by the shutdown, not by its 30 s timeout; closed; no reply asked
        assert len({thread for _, thread in dialing.calls}) == 1  # only the worker touched it
    finally:
        for end in (dialing.mine, dialing.peer):
            if end is not None:
                end.close()
    assert (capfd.readouterr(), escaped) == (("", ""), [])


def test_a_worker_whose_connect_returned_after_the_deadline_sends_nothing_without_waiting_for_the_cancel(env, budget, monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(env.reader, "_monotonic", clock)
    env.wire.connection = _moving(clock, connect=1)  # the connect takes two budgets of the clock, and returns
    _served_failure(env, [reply(), reply()], "served_timeout")
    assert env.wire.events == ["connect"] and env.wire.opened == 1  # no request, no reply asked for, no second sample


def test_a_reply_that_arrived_after_the_deadline_is_not_read_and_is_a_marker_timeout(env, budget, monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(env.reader, "_monotonic", clock)
    moving = env.wire.connection = _moving(clock, status=1)  # the reply's head arrives two budgets late; its body is already waiting
    _served_failure(env, [reply(), reply()], "served_timeout")
    (body,) = moving.bodies
    assert env.wire.events == ["connect", "request", "getresponse"] and body.calls == []


def test_a_cancel_that_arrives_while_the_reply_is_awaited_keeps_the_released_worker_from_reading_it(env, budget, monkeypatch):
    clock, entered, release = _Clock(), threading.Event(), threading.Event()  # the clock stays put: only the cancel can stop the worker
    moving = _moving(clock)

    class Waiting(moving):
        def getresponse(self):
            entered.set()
            release.wait(30)
            return super().getresponse()

    monkeypatch.setattr(env.reader, "_monotonic", clock)
    env.wire.connection = Waiting
    wrong = _release_after_the_abort(env, monkeypatch, entered, release)  # released by the cut, which has already been made
    _served_failure(env, [reply(), reply()], "served_timeout")
    assert not wrong, wrong
    (body,) = moving.bodies
    assert env.wire.events == ["connect", "request", "getresponse"] and body.calls == []


def test_a_sample_that_finishes_after_its_deadline_is_a_marker_timeout_although_its_thread_has_ended(env, budget, monkeypatch, capfd, caplog):
    caplog.set_level(0)
    escaped, clock = _watch_threads(monkeypatch), _Clock()
    monkeypatch.setattr(env.reader, "_monotonic", clock)
    env.wire.connection = _moving(clock, close=1)  # a valid reply, the marker is in hand, and the close ends two budgets late
    _served_failure(env, [reply(), reply()], "served_timeout")
    assert env.wire.opened == 1 and len(env.wire.requests) == 1  # the sample was read in full, and still no second sample
    out, err = capfd.readouterr()
    assert (out, err, escaped) == ("", "", []) and LEAK not in caplog.text


def test_the_same_reply_finished_inside_the_deadline_gives_the_usual_served_record(env, budget, monkeypatch, capfd):
    escaped, clock = _watch_threads(monkeypatch), _Clock()
    monkeypatch.setattr(env.reader, "_monotonic", clock)
    env.wire.connection = _moving(clock, connect=0.1, request=0.1, status=0.1, close=0.1)  # 0.4 s of the clock for each sample
    assert env.observe() == {"main": main_rec(), "live": live_rec(), "served": served_rec(), "operation": None,
                             "reasons": {"operation": NO_OP}, "incomplete": True}
    assert env.wire.events == ["connect", "request", "getresponse"] * 2 and len(env.wire.requests) == 2
    assert (capfd.readouterr(), escaped) == (("", ""), [])


LATE = {
    "http-status": (reply(status="404 Not Found"), "served_http_status"),
    "media-type": (reply(ctype="text/html"), "served_invalid_marker"),
    "marker": (reply(b"{}"), "served_invalid_marker"),
    "oversized": (reply(b" " * 2000), "served_invalid_marker"),
    "connect-error": (("connect", ConnectionRefusedError(LEAK)), "served_unavailable"),
    "request-error": (("request", BrokenPipeError(LEAK)), "served_unavailable"),
    "status-error": (("status", http.client.BadStatusLine(LEAK)), "served_unavailable"),
    "read-error": (("read", RuntimeError(LEAK)), "served_unavailable"),
    "connect-timeout": (("connect", TimeoutError(LEAK)), "served_timeout"),
}


@pytest.mark.parametrize("step, reason", LATE.values(), ids=list(LATE))
def test_a_failed_sample_that_finished_after_its_deadline_is_a_marker_timeout_not_its_own_reason(env, budget, monkeypatch, step, reason):
    clock = _Clock()
    monkeypatch.setattr(env.reader, "_monotonic", clock)
    env.wire.connection = _moving(clock)
    _served_failure(env, [step, reply()], reason)  # in time: its own reason
    env.wire.connection = _moving(clock, close=1)
    _served_failure(env, [step, reply()], "served_timeout")  # the same sample, its close two budgets late: lateness decides first
    assert env.wire.opened == 1


def test_each_sample_has_a_deadline_of_its_own(env, budget, monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(env.reader, "_monotonic", clock)
    env.wire.connection = _moving(clock, connect=0.3)  # 0.3 s of 0.5 each; the second would be late on the first one's deadline
    assert env.observe() == {"main": main_rec(), "live": live_rec(), "served": served_rec(), "operation": None,
                             "reasons": {"operation": NO_OP}, "incomplete": True}
    assert env.wire.events == ["connect", "request", "getresponse"] * 2


def test_the_deadline_is_taken_before_the_worker_starts(env, budget, monkeypatch):
    clock, start = _Clock(), threading.Thread.start
    monkeypatch.setattr(env.reader, "_monotonic", clock)

    def slow_start(thread):
        clock.now += 1  # the thread takes two budgets to come up
        start(thread)

    monkeypatch.setattr(threading.Thread, "start", slow_start)
    _served_failure(env, [reply(), reply()], "served_timeout")
    assert env.wire.events == ["connect"] and env.wire.opened == 1


def test_a_thread_still_alive_after_the_deadline_is_refused_although_it_ends_with_a_marker_inside_the_grace(env, budget, monkeypatch):
    clock, entered, release = _Clock(), threading.Event(), threading.Event()  # the clock stays put: the sample is not late by it, its thread alone is

    class Closing(_Connection):
        def close(self):
            super().close()
            entered.set()
            release.wait(30)  # the reply was read and judged; the worker is held in its own close()

    monkeypatch.setattr(env.reader, "_monotonic", clock)
    env.wire.connection = Closing
    wrong = _release_after_the_abort(env, monkeypatch, entered, release)  # released by the cut, inside the grace
    _served_failure(env, [reply(), reply()], "served_timeout")
    assert not wrong, wrong
    assert env.wire.opened == 1 and len(env.wire.requests) == 1


def test_connect_is_not_called_on_a_connection_that_already_has_its_socket(env, monkeypatch):
    class Connected(_Connection):
        sock = object()

        def connect(self):
            raise AssertionError("a connection that has its socket is not connected again")

    env.wire.connection = Connected
    assert env.observe() == {"main": main_rec(), "live": live_rec(), "served": served_rec(), "operation": None,
                             "reasons": {"operation": NO_OP}, "incomplete": True}
    assert env.wire.events == ["request", "getresponse"] * 2


@pytest.mark.parametrize("error, reason", [
    (TimeoutError(LEAK), "served_timeout"), (socket.timeout(LEAK), "served_timeout"), (ConnectionRefusedError(LEAK), "served_unavailable"),
    (socket.gaierror(LEAK), "served_unavailable"), (ssl.SSLCertVerificationError(LEAK), "served_unavailable"),
    (ssl.SSLError(LEAK), "served_unavailable"), (OSError(LEAK), "served_unavailable"), (RuntimeError(LEAK), "served_unavailable"),
], ids=["timeout", "socket-timeout", "refused", "dns", "certificate", "tls", "oserror", "unexpected"])
def test_a_connect_that_fails_ends_the_sample_before_any_request(env, error, reason):
    _served_failure(env, [("connect", error), reply()], reason)
    assert (env.wire.opened, env.wire.events) == (1, ["connect"])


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


BARE_UTF8, QUOTED_UTF8 = "application/json; charset=utf-8", 'application/json; charset="utf-8"'
# One UTF-8 charset, bare or quoted, compared in ASCII without case, with spaces and tabs only around the semicolon.
UTF8_FORMS = {
    "quoted": QUOTED_UTF8, "quoted-upper": 'application/json; charset="UTF-8"', "quoted-no-space": 'application/json;charset="utf-8"',
    "quoted-mixed-case": 'APPLICATION/JSON; Charset="Utf-8"', "quoted-upper-name": 'application/json; CHARSET="utf-8"',
    "bare-no-space": "application/json;charset=utf-8", "space-before-the-semicolon": "application/json ; charset=utf-8",
    "quoted-space-before-the-semicolon": 'application/json ; charset="utf-8"', "tabs-around-the-semicolon": 'application/json\t;\tcharset="utf-8"',
    "several-blanks": "application/json \t ;  \t charset=utf-8", "quoted-trailing-blanks": 'application/json; charset="utf-8" \t ',
    "bare-trailing-tab": "application/json; charset=utf-8\t", "no-parameter-trailing-blanks": "application/json \t",
    # the same type and charset spelled with a quoted-pair, or with empty parameter slots before or after the charset
    "escape-in-the-quotes": 'application/json; charset="ut\\f-8"', "escape-before-the-value": 'application/json; charset="\\utf-8"',
    "escape-of-every-letter": 'application/json; charset="\\u\\t\\f\\-\\8"', "escape-of-upper-case-letters": 'application/json; charset="\\U\\T\\F-8"',
    "escape-in-mixed-case-names": 'APPLICATION/JSON; CHARSET="\\Utf-8"', "escape-and-no-blank": 'application/json;charset="\\utf-8"',
    "trailing-semicolon": "application/json;", "trailing-semicolon-after-bare": f"{BARE_UTF8};", "trailing-semicolon-after-quoted": f"{QUOTED_UTF8};",
    "doubled-semicolon": "application/json;; charset=utf-8", "empty-slot-between": "application/json; ; charset=utf-8",
    "empty-slots-around-the-charset": "application/json;;; charset=utf-8;;;", "empty-slots-with-blanks": "application/json ; \t; charset=utf-8 ; \t;",
    "semicolon-and-a-blank": "application/json; ", "empty-slot-and-escape": 'application/json;; charset="\\utf-8";',
    "empty-slots-without-a-charset": "application/json;;; \t;",
}


@pytest.mark.parametrize("ctype", UTF8_FORMS.values(), ids=list(UTF8_FORMS))
def test_each_valid_utf8_charset_form_gives_exactly_the_served_record_of_the_bare_form(env, ctype):
    env.wire.steps[:] = [reply(ctype=BARE_UTF8)] * 2 + [reply(ctype=ctype)] * 2
    bare, other = env.observe()["served"], env.observe()["served"]
    assert (bare, other) == (served_rec(), served_rec(n=85)) and {**other, "at": bare["at"]} == bare


@pytest.mark.parametrize("first, second", [(BARE_UTF8, QUOTED_UTF8), (QUOTED_UTF8, BARE_UTF8)], ids=["bare-then-quoted", "quoted-then-bare"])
def test_a_bare_and_a_quoted_charset_across_the_two_samples_give_the_served_record(env, first, second):
    env.wire.steps[:] = [reply(ctype=first), reply(ctype=second)]
    assert env.observe()["served"] == served_rec() and env.wire.opened == 2


NOT_UTF8_FORMS = {
    "unterminated-quote": 'application/json; charset="utf-8', "closing-quote-only": 'application/json; charset=utf-8"',
    "text-after-the-closing-quote": 'application/json; charset="utf-8"x', "blank-and-text-after-the-closing-quote": 'application/json; charset="utf-8" x',
    "text-before-the-opening-quote": 'application/json; charset=x"utf-8"', "empty-quoted": 'application/json; charset=""',
    "empty-bare": "application/json; charset=", "single-quotes": "application/json; charset='utf-8'",
    "escaped-closing-quote": 'application/json; charset="utf-8\\"',
    "escaped-quotes-without-quoting": 'application/json; charset=\\"utf-8\\"', "extended-notation": "application/json; charset*=UTF-8''utf-8",
    "extended-notation-quoted": 'application/json; charset*="utf-8"', "quoted-latin-1": 'application/json; charset="latin-1"',
    "quoted-utf-16": 'application/json; charset="utf-16"', "no-hyphen": "application/json; charset=utf8",
    "quoted-no-hyphen": 'application/json; charset="utf8"', "longer-value": "application/json; charset=utf-88",
    "blank-inside-the-opening-quote": 'application/json; charset=" utf-8"', "blank-inside-the-closing-quote": 'application/json; charset="utf-8 "',
    "repeated-bare-bare": "application/json; charset=utf-8; charset=utf-8", "repeated-quoted-quoted": f'{QUOTED_UTF8}; charset="utf-8"',
    "repeated-bare-quoted": f'{BARE_UTF8}; charset="utf-8"', "repeated-quoted-bare": f"{QUOTED_UTF8}; charset=utf-8",
    "repeated-differing": f"{BARE_UTF8}; charset=latin-1", "quoted-then-another-parameter": f"{QUOTED_UTF8}; x=y",
    "bare-then-another-parameter": f"{BARE_UTF8}; x=y", "another-parameter-first": 'application/json; x=y; charset="utf-8"',
    "another-parameter-only": "application/json; x=y", "another-parameter-name": 'application/json; boundary="utf-8"',
    "escaped-letters-spelling-another-charset": 'application/json; charset="\\l\\a\\t\\i\\n-1"', "escaped-digit-of-another-charset": 'application/json; charset="utf-\\9"',
    "escaped-backslash-in-the-value": 'application/json; charset="utf-8\\\\"', "escaped-blank-in-the-value": 'application/json; charset="utf-8\\ "',
    "escaped-multibyte-letter-in-the-value": 'application/json; charset="utf-8\\é"', "escaped-quote-in-the-value": 'application/json; charset="utf-8\\""',
    "quoted-name": 'application/json; "charset"=utf-8', "name-without-a-value": "application/json; charset", "name-without-a-value-after-a-slot": "application/json;; charset",
    "value-without-a-name-after-a-slot": "application/json;; =utf-8", "comma-for-the-semicolon-after-a-slot": "application/json;, charset=utf-8",
    "repeated-charset-with-an-empty-slot-between": "application/json; charset=utf-8;; charset=utf-8",
    "repeated-differing-charset-with-slots": 'application/json;; charset="utf-8"; ; charset=latin-1;',
    "another-parameter-and-empty-slots": "application/json;; x=y;;", "another-parameter-after-the-charset-and-a-slot": f"{BARE_UTF8};; x=y",
    "another-parameter-before-the-charset-and-a-slot": 'application/json; x=y;; charset="utf-8"', "slot-with-text-after-it": "application/json;; charset=utf-8 x",
    "comma-list": "application/json, text/html", "comma-list-after-the-charset": f"{QUOTED_UTF8}, text/html",
    "comma-in-the-quotes": 'application/json; charset="utf-8,"', "space-before-the-equals-sign": "application/json; charset =utf-8",
    "space-after-the-equals-sign": "application/json; charset= utf-8", "spaces-around-the-equals-sign-quoted": 'application/json; charset = "utf-8"',
    "blank-in-the-type": "application/ json", "blank-before-the-slash": "application /json",
    "parameter-without-a-semicolon": "application/json charset=utf-8", "colon-for-the-semicolon": "application/json: charset=utf-8",
    "non-ascii-in-the-quotes": 'application/json; charset="utf-\u00e9"', "long-s": "application/j\u017fon", "dotless-i": "appl\u0131cation/json",
    "dotted-capital-i": "appl\u0130cation/json", "long-s-in-the-parameter": "application/json; char\u017fet=utf-8",
    "non-ascii-bare": "application/json; charset=utf-\u00e9", "non-breaking-hyphen": "application/json; charset=utf\u20118",
    "fullwidth-letters-quoted": 'application/json; charset="\uff55\uff54\uff46-8"', "cyrillic-letter-in-the-type": "application/js\u043en",
    "non-breaking-space-after-the-semicolon": "application/json;\u00a0charset=utf-8", "multibyte-after-the-value": "application/json; charset=utf-8\u00e9",
}


@pytest.mark.parametrize("ctype", NOT_UTF8_FORMS.values(), ids=list(NOT_UTF8_FORMS))
def test_any_other_form_of_the_media_type_is_no_served_record_in_either_sample(env, ctype):
    _served_failure(env, [reply(ctype=ctype), reply()], "served_invalid_marker")
    _served_failure(env, [reply(), reply(ctype=ctype)], "served_invalid_marker", requests=2)


STRUCTURAL_TYPES = {  # a Content-Type line that is no field line: the reply is malformed, whatever the type in it says
    "nul-after-the-type": "application/json\0", "nul-in-the-quotes": 'application/json; charset="utf-8\0"',
    "nul-in-the-bare-value": "application/json; charset=utf-8\0", "nul-before-the-semicolon": "application/json\0; charset=utf-8",
    "vertical-tab-before-the-parameter": "application/json;\x0bcharset=utf-8", "form-feed-at-the-end": "application/json; charset=utf-8\x0c",
    "control-at-the-end": 'application/json; charset="utf-8"\x01', "delete-character": "application/json\x7f",
    "folded-line": "application/json;\r\n charset=utf-8", "folded-line-with-a-tab": "application/json;\r\n\tcharset=utf-8",
    "bare-cr-before-the-parameter": "application/json;\rcharset=utf-8", "bare-cr-at-the-end": "application/json\r",
}


@pytest.mark.parametrize("ctype", STRUCTURAL_TYPES.values(), ids=list(STRUCTURAL_TYPES))
def test_a_content_type_line_that_is_no_field_line_is_unavailable_in_either_sample(env, ctype):
    _refused(env, reply(ctype=ctype))


FIELD_LISTS = {
    "none": (), "one-empty": ("",), "one-blank": (" \t",), "two-json": ("application/json", "application/json"),
    "two-json-with-charset": (BARE_UTF8, BARE_UTF8), "two-quoted": (QUOTED_UTF8, QUOTED_UTF8), "bare-and-quoted": (BARE_UTF8, QUOTED_UTF8),
    "three-json": ("application/json",) * 3, "json-then-html": ("application/json", "text/html"),
    "html-then-json": ("text/html", "application/json"), "two-spelled-with-empty-slots": ("application/json;", "application/json;;"),
    "two-spelled-with-a-quoted-pair": ('application/json; charset="\\utf-8"', 'application/json; charset="\\utf-8"'), "json-then-empty": ("application/json", ""), "empty-then-json": ("", "application/json"),
}


@pytest.mark.parametrize("values", FIELD_LISTS.values(), ids=list(FIELD_LISTS))
def test_none_or_more_than_one_content_type_field_is_no_served_record_in_either_sample(env, values):
    fields = tuple(f"Content-Type: {value}" for value in values)
    _served_failure(env, [reply(ctype=None, extra=fields), reply()], "served_invalid_marker")
    _served_failure(env, [reply(), reply(ctype=None, extra=fields)], "served_invalid_marker", requests=2)


@pytest.mark.parametrize("ctype", [QUOTED_UTF8, 'application/json;; charset="\\utf-8";'], ids=["quoted", "escaped-and-slots"])
@pytest.mark.parametrize("body", [BODIES["bom"], BODIES["invalid-utf8"], BODIES["trailing-nul"]], ids=["bom", "invalid-utf8", "trailing-nul"])
def test_a_quoted_utf8_charset_does_not_loosen_the_body_decoding(env, body, ctype):
    _served_failure(env, [reply(body, ctype=ctype), reply()], "served_invalid_marker")


# Finding 3: a body counts only when its framing shows that it is complete. reply() always writes a Content-Length, so the
# builders below write exactly the framing fields that a case needs.
GOOD = json.dumps({"commit": MERGE, "deployment": DEPLOY}).encode()
LENGTH, CHUNKED, HEX = len(GOOD), "Transfer-Encoding: chunked", b"%x" % len(GOOD)
CAP = 1024


def framed(*fields, body=GOOD, status="200 OK", ctype="application/json", version="HTTP/1.1"):
    """The raw bytes of one answer with exactly these header fields and this body (the fields are latin-1, as http.client reads them)."""
    lines = [f"{version} {status}", *fields, *([f"Content-Type: {ctype}"] if ctype else [])]
    return "\r\n".join(lines).encode("latin-1") + b"\r\n\r\n" + body


def _utf8(text):
    """Text that framed() writes as its UTF-8 bytes."""
    return text.encode().decode("latin-1")


OK_LINE, LENGTH_LINE, TYPE_LINE = b"HTTP/1.1 200 OK", b"Content-Length: %d" % len(GOOD), b"Content-Type: application/json"


def head(*lines, body=GOOD):
    """A reply from raw lines (the status line first), each ended by CR LF, and the empty line after them."""
    return b"".join(line + b"\r\n" for line in lines) + b"\r\n" + body


def chunks(*pieces, last=b"0\r\n", trailer=b"", end=b"\r\n"):
    """A chunked body: one chunk per piece, the last chunk, the trailer lines and the final empty line."""
    return b"".join(b"%x\r\n%s\r\n" % (len(piece), piece) for piece in pieces) + last + trailer + end


def padded(size):
    """The marker followed by blanks up to `size` bytes: still the one JSON object, whatever its size."""
    return GOOD + b" " * (size - LENGTH)


def _unusable(env, raw, reason="served_unavailable"):
    """The reply is no served record in the first sample (no second read after it) and in the second."""
    _served_failure(env, [raw, reply()], reason)
    _served_failure(env, [reply(), raw], reason, requests=2)


def _refused(env, raw, reason="served_unavailable"):
    """The reply is no served record in either sample and changes nothing else: the same refs, the same quality, the same
    reasons, no second sample after a failed first one."""
    for steps, requests in (([raw, reply()], 1), ([reply(), raw], 2)):
        result = _served_failure(env, steps, reason, requests=requests)
        assert result == {"main": main_rec(), "live": live_rec(), "served": None, "operation": None,
                          "reasons": {"operation": NO_OP, "served": reason}, "incomplete": True}
        assert len(env.wire.requests) == requests


def _accepted(env, raw):
    """The reply gives the usual served record, whichever sample carries it."""
    for steps in ([raw, raw], [reply(), raw], [raw, reply()]):
        env.wire.steps[:] = steps
        env.stamps.clear(), env.wire.requests.clear()
        env.wire.opened = env.wire.closed = 0
        assert env.observe()["served"] == served_rec()
        assert (len(env.wire.requests), env.wire.opened, env.wire.closed) == (2, 2, 2)


def _chunked(body):
    return framed(CHUNKED, body=body)


SIZE_LINES = {  # what stands where the size line of the one chunk should be
    "word": b"zz", "hex-prefix": b"0x" + HEX, "plus-sign": b"+" + HEX, "minus-sign": b"-" + HEX, "underscore": HEX[:1] + b"_" + HEX[1:],
    "blank-before": b" " + HEX, "blank-after": HEX + b" ", "tab-after": HEX + b"\t", "nul-after": HEX + b"\0", "nul-before": b"\0" + HEX,
    "decimal-point": HEX + b".0", "multibyte": b"\xc3\xa9" + HEX, "latin-1-letter": b"\xe9" + HEX, "empty": b"", "blank": b" ",
    "extension-only": b";x=1", "nul-in-the-extension": HEX + b";x=\0", "control-in-the-extension": HEX + b";x=\x01",
    "multibyte-in-the-extension": HEX + b";x=\xc3\xa9", "second-size": HEX + b" " + HEX, "colon": HEX + b":",
}


@pytest.mark.parametrize("size", SIZE_LINES.values(), ids=list(SIZE_LINES))
def test_a_size_line_that_is_not_hex_digits_and_an_optional_extension_is_unavailable_in_either_sample(env, size):
    _unusable(env, _chunked(size + b"\r\n" + GOOD + b"\r\n0\r\n\r\n"))


SIZE_ENDS = {  # a size line whose end is not CR LF, or that has no end or is too long to be one
    "bare-lf": HEX + b"\n" + GOOD + b"\r\n0\r\n\r\n", "bare-cr": HEX + b"\r" + GOOD + b"\r\n0\r\n\r\n", "cr-cr-lf": HEX + b"\r\r\n" + GOOD + b"\r\n0\r\n\r\n",
    "lf-cr": HEX + b"\n\r" + GOOD + b"\r\n0\r\n\r\n", "eof-after-the-digits": HEX, "eof-after-the-cr": HEX + b"\r", "eof-after-an-extension": HEX + b";x=1",
    "bare-lf-after-an-extension": HEX + b";x=1\n" + GOOD + b"\r\n0\r\n\r\n", "bare-lf-on-the-last-chunk": chunks(GOOD, last=b"0\n", end=b"\r\n"),
    "zero-padded-and-too-long": b"0" * 2000 + HEX + b"\r\n" + GOOD + b"\r\n0\r\n\r\n",
    "extension-too-long": HEX + b";" + b"x" * 2000 + b"\r\n" + GOOD + b"\r\n0\r\n\r\n",
    "longer-than-the-line-limit": HEX + b";" + b"x" * 70000 + b"\r\n" + GOOD + b"\r\n0\r\n\r\n",
    "no-end-of-line": b"0" * 100000, "last-chunk-line-too-long": chunks(GOOD, last=b"0;" + b"x" * 2000 + b"\r\n"),
    "later-size-line-too-long": chunks(GOOD[:10])[:-5] + b"0" * 2000 + b"%x\r\n" % (LENGTH - 10) + GOOD[10:] + b"\r\n0\r\n\r\n",
}


@pytest.mark.parametrize("body", SIZE_ENDS.values(), ids=list(SIZE_ENDS))
def test_a_size_line_without_cr_lf_or_too_long_or_without_an_end_is_unavailable_in_either_sample(env, body):
    _unusable(env, _chunked(body))


AFTER_DATA = {  # what follows the chunk data in place of CR LF
    "two-junk-bytes": b"XX0\r\n\r\n", "swapped": b"\n\r0\r\n\r\n", "lf-only": b"\n0\r\n\r\n", "cr-only": b"\r0\r\n\r\n",
    "nothing-before-the-last-chunk": b"0\r\n\r\n", "nul-nul": b"\0\0" + b"0\r\n\r\n", "blanks": b"  0\r\n\r\n", "eof-at-once": b"", "cr-and-eof": b"\r",
    "lf-and-eof": b"\n",
}


@pytest.mark.parametrize("after", AFTER_DATA.values(), ids=list(AFTER_DATA))
def test_a_chunk_not_followed_by_cr_lf_is_unavailable_in_either_sample(env, after):
    _unusable(env, _chunked(HEX + b"\r\n" + GOOD + after))


DATA_DEFECTS = {
    "data-shorter-than-its-size": b"%x\r\n" % (LENGTH + 10) + GOOD, "data-shorter-and-the-framing-taken-for-data": b"%x\r\n" % (LENGTH + 7) + GOOD + b"\r\n0\r\n\r\n",
    "data-longer-than-its-size": b"%x\r\n" % (LENGTH - 1) + GOOD + b"\r\n0\r\n\r\n", "no-data-at-all": HEX + b"\r\n",
    "one-byte-of-the-data": HEX + b"\r\n" + GOOD[:1], "second-chunk-shorter-than-its-size": chunks(GOOD[:10])[:-5] + b"%x\r\n" % 70 + GOOD[10:60],
}


@pytest.mark.parametrize("body", DATA_DEFECTS.values(), ids=list(DATA_DEFECTS))
def test_chunk_data_that_does_not_match_its_size_is_unavailable_in_either_sample(env, body):
    _unusable(env, _chunked(body))


ENDS = {  # the chunked body that does not end with the last chunk, its trailer and the final empty line
    "last-chunk-missing": chunks(GOOD, last=b"", end=b""), "final-line-missing": chunks(GOOD, end=b""),
    "last-chunk-cut": chunks(GOOD, last=b"0", end=b""), "last-chunk-cut-after-the-cr": chunks(GOOD, last=b"0\r", end=b""),
    "final-line-is-a-bare-lf": chunks(GOOD, end=b"\n"), "final-line-is-a-bare-cr": chunks(GOOD, end=b"\r"),
    "trailer-ends-at-eof": chunks(GOOD, trailer=b"X-Trailer: 1\r\n", end=b""),
    "two-trailer-lines-end-at-eof": chunks(GOOD, trailer=b"X-Trailer: 1\r\nX-Other: 2\r\n", end=b""),
    "trailer-line-cut": chunks(GOOD, trailer=b"X-Trai", end=b""), "trailer-line-without-cr-lf": chunks(GOOD, trailer=b"X-Trailer: 1", end=b""),
    "trailer-line-ends-in-a-bare-lf": chunks(GOOD, trailer=b"X-Trailer: 1\n"), "trailer-line-too-long": chunks(GOOD, trailer=b"X-Trailer: " + b"x" * 2000 + b"\r\n"),
    "trailer-line-without-an-end": chunks(GOOD, trailer=b"X-Trailer: " + b"x" * 100000, end=b""),
    "trailer-that-never-ends": chunks(GOOD, trailer=b"X-Trailer: 1\r\n" * 5000, end=b""),
    "trailer-of-more-lines-than-any-trailer-needs": chunks(GOOD, trailer=b"X-Trailer: 1\r\n" * 1000),
    "final-line-is-a-bare-cr-after-a-trailer-line": chunks(GOOD, trailer=b"X-Trailer: 1\r\n", end=b"\r"),
}


@pytest.mark.parametrize("body", ENDS.values(), ids=list(ENDS))
def test_a_chunked_body_without_its_last_chunk_and_final_empty_line_is_unavailable_in_either_sample(env, body):
    _unusable(env, _chunked(body))


WHOLE = chunks(GOOD)
FIELDS = {  # (header fields, body): not one of the two framings that prove a complete body, whatever the body looks like
    "no-framing-field": ((), GOOD), "no-framing-field-and-connection-close": (("Connection: close",), GOOD),
    "no-framing-field-and-keep-alive": (("Connection: keep-alive",), GOOD), "no-framing-field-and-a-chunked-looking-body": ((), WHOLE),
    "length-and-chunked": ((f"Content-Length: {len(WHOLE)}", CHUNKED), WHOLE), "chunked-and-length": ((CHUNKED, f"Content-Length: {len(WHOLE)}"), WHOLE),
    "length-of-the-marker-and-chunked": ((f"Content-Length: {LENGTH}", CHUNKED), WHOLE), "empty-length-and-chunked": (("Content-Length:", CHUNKED), WHOLE),
    "gzip-then-chunked": (("Transfer-Encoding: gzip, chunked",), WHOLE), "chunked-then-gzip": (("Transfer-Encoding: chunked, gzip",), WHOLE),
    "gzip": (("Transfer-Encoding: gzip",), GOOD), "identity": (("Transfer-Encoding: identity",), GOOD),
    "identity-and-length": (("Transfer-Encoding: identity", f"Content-Length: {LENGTH}"), GOOD),
    "empty-coding": (("Transfer-Encoding:",), GOOD), "blank-coding": (("Transfer-Encoding: \t",), GOOD),
    "chunked-twice-in-one-field": (("Transfer-Encoding: chunked, chunked",), WHOLE), "chunked-in-two-fields": ((CHUNKED, CHUNKED), WHOLE),
    "gzip-and-chunked-in-two-fields": (("Transfer-Encoding: gzip", CHUNKED), WHOLE), "chunked-and-gzip-in-two-fields": ((CHUNKED, "Transfer-Encoding: gzip"), WHOLE),
    "chunked-and-identity-in-two-fields": ((CHUNKED, "Transfer-Encoding: identity"), WHOLE), "chunked-and-an-empty-field": ((CHUNKED, "Transfer-Encoding:"), WHOLE),
    "chunked-with-a-parameter": (("Transfer-Encoding: chunked;q=1",), WHOLE),
    "chunked-with-a-suffix": (("Transfer-Encoding: chunkedx",), WHOLE), "chunked-with-a-prefix": (("Transfer-Encoding: xchunked",), WHOLE),
    "chunked-with-the-kelvin-sign": (("Transfer-Encoding: " + _utf8("chun\u212aed"),), WHOLE),  # str.lower() turns the sign into k
    "chunked-with-a-nul": (("Transfer-Encoding: chunked\0",), WHOLE), "chunked-with-a-multibyte-letter": (("Transfer-Encoding: chunk\xe9d",), WHOLE),
    # only a space and a tab are blanks around the coding: any other space character is part of it
    "chunked-with-a-vertical-tab": (("Transfer-Encoding: chunked\x0b",), WHOLE), "chunked-with-a-form-feed": (("Transfer-Encoding: chunked\x0c",), WHOLE),
    "chunked-with-a-no-break-space": (("Transfer-Encoding: chunked\xa0",), WHOLE), "chunked-with-a-next-line": (("Transfer-Encoding: chunked\x85",), WHOLE),
    "chunked-after-a-no-break-space": (("Transfer-Encoding: \xa0chunked",), WHOLE), "chunked-with-an-inner-blank": (("Transfer-Encoding: chun ked",), WHOLE),
    "two-equal-lengths": ((f"Content-Length: {LENGTH}",) * 2, GOOD), "three-lengths": ((f"Content-Length: {LENGTH}",) * 3, GOOD),
    "two-lengths-the-first-right": ((f"Content-Length: {LENGTH}", f"Content-Length: {LENGTH + 1}"), GOOD),
    "two-lengths-the-last-right": ((f"Content-Length: {LENGTH + 1}", f"Content-Length: {LENGTH}"), GOOD),
    "length-and-an-empty-length": ((f"Content-Length: {LENGTH}", "Content-Length:"), GOOD), "empty-length-and-length": (("Content-Length:", f"Content-Length: {LENGTH}"), GOOD),
    "two-lengths-in-different-case": ((f"Content-Length: {LENGTH}", f"content-length: {LENGTH}"), GOOD),
}


@pytest.mark.parametrize("fields, body", FIELDS.values(), ids=list(FIELDS))
def test_header_fields_that_do_not_frame_the_body_in_exactly_one_proven_way_are_unavailable_in_either_sample(env, fields, body):
    _unusable(env, framed(*fields, body=body))


LENGTH_FORMS = {  # a Content-Length value that is not one plain ASCII number, with the whole marker as the body
    "word": "abc", "negative": "-5", "plus": "+5", "underscore": "1_0", "inner-space": "5 5", "comma": "5,5", "empty": "", "hex-prefix": "0x5",
    "decimal-point": "5.0", "superscript-digit": "²", "nul": "5\0",
    # the same forms of the true length, which a lenient reading takes for that length or ignores
    "plus-length": f"+{LENGTH}", "underscore-length": "8_0", "inner-space-length": "8 0", "comma-length": "8,0", "decimal-length": f"{LENGTH}.0",
    "hex-length": f"0x{LENGTH:x}", "octal-prefix-length": "0o120", "exponent-length": "8e1", "nul-length": f"{LENGTH}\0", "nul-inside-length": "8\x000",
    "negative-length": f"-{LENGTH}", "length-and-text": f"{LENGTH} bytes", "length-and-semicolon": f"{LENGTH};", "length-and-comma": f"{LENGTH},",
    "vertical-tab": f"{LENGTH}\x0b", "form-feed": f"{LENGTH}\x0c", "no-break-space": f"{LENGTH}\xa0", "next-line": f"{LENGTH}\x85",
    "leading-no-break-space": f"\xa0{LENGTH}", "leading-vertical-tab": f"\x0b{LENGTH}", "superscript-digits": "³²", "latin-1-letter": f"{LENGTH}\xe9",
    # digits of other scripts, which int() reads as the true length, as the UTF-8 bytes that a server would send
    "arabic-indic-digits": _utf8("\u0668\u0660"), "fullwidth-digits": _utf8("\uff18\uff10"),
}


@pytest.mark.parametrize("value", LENGTH_FORMS.values(), ids=list(LENGTH_FORMS))
def test_a_content_length_that_is_not_one_plain_ascii_number_is_unavailable_in_either_sample(env, value):
    _unusable(env, framed(f"Content-Length: {value}"))
    _unusable(env, framed(f"Content-Length: {value}", "Connection: close"))


HEADER_BLOCK = framed("Content-Type: application/json", "Connection: close", f"Content-Length: {LENGTH}", ctype=None)
CUTS = {  # the reply cut off inside its header block
    "inside-the-version": HEADER_BLOCK[:7], "inside-the-status": HEADER_BLOCK[:12], "after-the-status-line": HEADER_BLOCK[:HEADER_BLOCK.index(b"\r\n") + 2],
    "inside-the-first-field-name": HEADER_BLOCK[:HEADER_BLOCK.index(b"Content-Type") + 7],
    "inside-the-first-field-value": HEADER_BLOCK[:HEADER_BLOCK.index(b"application/json") + 11],
    "after-the-first-field": HEADER_BLOCK[:HEADER_BLOCK.index(b"Connection")], "after-the-second-field": HEADER_BLOCK[:HEADER_BLOCK.index(b"Content-Length")],
    "inside-the-length-name": HEADER_BLOCK[:HEADER_BLOCK.index(b"Content-Length") + 7],
    "inside-the-length-value": HEADER_BLOCK[:HEADER_BLOCK.index(b"Content-Length") + 16],
    "after-the-length-without-its-line-end": HEADER_BLOCK[:HEADER_BLOCK.index(b"\r\n\r\n")],
    "after-the-length-line": HEADER_BLOCK[:HEADER_BLOCK.index(b"\r\n\r\n") + 2], "inside-the-empty-line": HEADER_BLOCK[:HEADER_BLOCK.index(b"\r\n\r\n") + 3],
}


@pytest.mark.parametrize("raw", CUTS.values(), ids=list(CUTS))
def test_a_reply_that_ends_inside_its_header_block_is_unavailable_in_either_sample(env, raw):
    _unusable(env, raw)


SHORT_BODIES = {  # a Content-Length larger than the bytes that came, with and without Connection: close
    "length-larger-than-the-body": ((f"Content-Length: {LENGTH + 10}",), GOOD), "length-one-larger": ((f"Content-Length: {LENGTH + 1}",), GOOD),
    "length-far-larger": (("Content-Length: 1" + "0" * 30,), GOOD), "length-of-5000-digits": (("Content-Length: " + "9" * 5000,), GOOD), "empty-body": ((f"Content-Length: {LENGTH}",), b""),
    "body-cut-in-the-middle": ((f"Content-Length: {LENGTH}",), GOOD[:40]), "body-one-byte-short": ((f"Content-Length: {LENGTH}",), GOOD[:-1]),
    "length-over-the-cap-and-the-body-short-of-it": (("Content-Length: 5000",), padded(600)),
}


@pytest.mark.parametrize("closing", [False, True], ids=["keep-alive", "closing"])
@pytest.mark.parametrize("fields, body", SHORT_BODIES.values(), ids=list(SHORT_BODIES))
def test_a_body_shorter_than_its_content_length_is_unavailable_in_either_sample(env, fields, body, closing):
    _unusable(env, framed(*fields, *(["Connection: close"] if closing else []), body=body))


def _spread(body, size):
    return [body[index:index + size] for index in range(0, len(body), size)]


CONTROLS = {  # complete replies in either framing: the usual served record, whichever sample carries them
    "length": framed(f"Content-Length: {LENGTH}"), "length-and-connection-close": framed(f"Content-Length: {LENGTH}", "Connection: close"),
    "length-and-connection-keep-alive": framed(f"Content-Length: {LENGTH}", "Connection: keep-alive"),
    "length-with-blanks-around-the-value": framed(f"Content-Length: \t {LENGTH} \t"), "length-with-leading-zeros": framed(f"Content-Length: 00{LENGTH}"),
    "length-with-5000-leading-zeros": framed(f"Content-Length: {'0' * 5000}{LENGTH}"),
    "length-field-in-lower-case": framed(f"content-length: {LENGTH}"), "length-field-in-upper-case": framed(f"CONTENT-LENGTH: {LENGTH}"),
    "length-after-another-field": framed("X-Other: 1", f"Content-Length: {LENGTH}"),
    "length-and-a-field-that-only-resembles-the-coding": framed(f"Content-Length: {LENGTH}", "X-Transfer-Encoding: chunked"),
    "chunked-and-a-field-that-only-resembles-the-length": framed(CHUNKED, "X-Content-Length: 5", body=WHOLE),
    "one-chunk": _chunked(WHOLE), "one-chunk-and-connection-close": framed(CHUNKED, "Connection: close", body=WHOLE),
    "several-chunks-that-split-the-json": _chunked(chunks(GOOD[:7], GOOD[7:33], GOOD[33:])),
    "one-byte-chunks": _chunked(chunks(*_spread(GOOD, 1))),
    "upper-case-hex-size": _chunked(b"A\r\n" + GOOD[:10] + b"\r\n46\r\n" + GOOD[10:] + b"\r\n0\r\n\r\n"),
    "zero-padded-size": _chunked(b"00" + HEX + b"\r\n" + GOOD + b"\r\n0\r\n\r\n"),
    "chunk-extension": _chunked(HEX + b";name=value\r\n" + GOOD + b"\r\n0\r\n\r\n"),
    "chunk-extension-without-a-value": _chunked(HEX + b";name\r\n" + GOOD + b"\r\n0\r\n\r\n"),
    "chunk-extension-with-a-quoted-value": _chunked(HEX + b';name="a b; c"\r\n' + GOOD + b"\r\n0\r\n\r\n"),
    "extension-on-the-last-chunk": _chunked(chunks(GOOD, last=b"0;last=1\r\n")),
    "extensions-on-every-chunk": _chunked(b"a;x=1\r\n" + GOOD[:10] + b"\r\n46;y=2\r\n" + GOOD[10:] + b"\r\n0;z=3\r\n\r\n"),
    "trailer": _chunked(chunks(GOOD, trailer=b"X-Trailer: 1\r\n")), "empty-trailer-value": _chunked(chunks(GOOD, trailer=b"X-Trailer:\r\n")),
    "several-trailer-lines": _chunked(chunks(GOOD, trailer=b"X-Trailer: 1\r\nX-Other: 2\r\nX-Third: 3\r\n")),
    "trailer-line-with-bytes-above-0x7f": _chunked(chunks(GOOD, trailer=b"X-Trailer: \xc3\xa9\r\n")),
    "trailer-and-extension-and-chunks": _chunked(b"19;x=1\r\n" + GOOD[:25] + b"\r\n37\r\n" + GOOD[25:] + b"\r\n0;y=2\r\nX-Trailer: 1\r\n\r\n"),
    "coding-in-mixed-case": framed("Transfer-Encoding: Chunked", body=WHOLE), "coding-in-upper-case": framed("TRANSFER-ENCODING: CHUNKED", body=WHOLE),
    "coding-field-in-lower-case": framed("transfer-encoding: chunked", body=WHOLE),
    "coding-with-leading-blanks": framed("Transfer-Encoding: \t chunked", body=WHOLE),
    "coding-with-a-trailing-blank-and-tab": framed("Transfer-Encoding: chunked \t", body=WHOLE),
    "coding-with-trailing-spaces": framed("Transfer-Encoding: chunked   ", body=WHOLE), "coding-with-a-trailing-tab": framed("Transfer-Encoding: chunked\t", body=WHOLE),
    "coding-with-blanks-on-both-sides": framed("Transfer-Encoding: \t chunked \t", body=WHOLE),
    "coding-in-mixed-case-with-trailing-blanks": framed("Transfer-Encoding: ChUnKeD \t", body=WHOLE),
    "coding-with-trailing-blanks-and-connection-close": framed("Transfer-Encoding: chunked \t", "Connection: close", body=WHOLE),
    "coding-with-trailing-blanks-and-several-chunks": framed("Transfer-Encoding: chunked \t", body=chunks(GOOD[:7], GOOD[7:33], GOOD[33:])),
    "length-over-http-1-0": framed(f"Content-Length: {LENGTH}", version="HTTP/1.0"),
    "length-and-connection-close-over-http-1-0": framed(f"Content-Length: {LENGTH}", "Connection: close", version="HTTP/1.0"),
    "length-and-keep-alive-over-http-1-0": framed(f"Content-Length: {LENGTH}", "Connection: keep-alive", version="HTTP/1.0"),
    "largest-body-with-a-length": framed(f"Content-Length: {CAP}", body=padded(CAP)),
    "largest-body-with-a-length-and-connection-close": framed(f"Content-Length: {CAP}", "Connection: close", body=padded(CAP)),
    "largest-body-in-one-chunk": _chunked(chunks(padded(CAP))),
    "largest-body-in-several-chunks": _chunked(chunks(*_spread(padded(CAP), 100))),
    "largest-body-in-one-byte-chunks": _chunked(chunks(*_spread(padded(CAP), 1))),
}


@pytest.mark.parametrize("raw", CONTROLS.values(), ids=list(CONTROLS))
def test_a_body_framed_by_one_exact_content_length_or_one_complete_chunked_coding_gives_the_usual_served_record(env, raw):
    _accepted(env, raw)


OVERSIZED = {  # more than 1024 body bytes: no marker, and not a framing failure
    "length-of-2000": framed("Content-Length: 2000", body=padded(2000)), "length-of-1025": framed(f"Content-Length: {CAP + 1}", body=padded(CAP + 1)),
    "length-of-1025-and-connection-close": framed(f"Content-Length: {CAP + 1}", "Connection: close", body=padded(CAP + 1)),
    "length-of-5000-and-1500-sent": framed("Content-Length: 5000", body=padded(1500)),
    "length-of-5000-and-1500-sent-and-connection-close": framed("Content-Length: 5000", "Connection: close", body=padded(1500)),
    "length-beyond-any-memory-and-2000-sent": framed("Content-Length: " + "9" * 30, body=padded(2000)),
    "length-of-5000-digits-and-2000-sent": framed("Content-Length: " + "9" * 5000, body=padded(2000)),
    "one-chunk-of-2000": _chunked(chunks(padded(2000))), "one-chunk-of-1025": _chunked(chunks(padded(CAP + 1))),
    "one-chunk-of-1025-and-connection-close": framed(CHUNKED, "Connection: close", body=chunks(padded(CAP + 1))),
    "several-chunks-over-the-cap": _chunked(chunks(*_spread(padded(2000), 700))),
    "one-byte-over-in-a-second-chunk": _chunked(chunks(padded(CAP), b" ")),
    "one-byte-chunks-over-the-cap": _chunked(chunks(*_spread(padded(CAP + 1), 1))),
    "chunk-of-5000-and-1500-sent": _chunked(b"%x\r\n" % 5000 + padded(1500)),
    "chunk-beyond-any-memory-and-2000-sent": _chunked(b"f" * 30 + b"\r\n" + padded(2000)),
    "oversized-chunk-and-no-last-chunk": _chunked(chunks(padded(2000), last=b"", end=b"")),
    "oversized-chunk-and-junk-after-its-data": _chunked(b"%x\r\n" % 2000 + padded(2000) + b"XX"),
    "oversized-in-the-second-chunk-whose-end-is-missing": _chunked(chunks(padded(CAP)[:900])[:-5] + b"%x\r\n" % 200 + padded(CAP)[:200]),
}


@pytest.mark.parametrize("raw", OVERSIZED.values(), ids=list(OVERSIZED))
def test_a_body_over_the_cap_is_an_invalid_marker_not_a_framing_failure_in_either_sample(env, raw):
    _unusable(env, raw, "served_invalid_marker")


AT_THE_CAP = {  # the cap itself is no failure of its own: whatever else is wrong with the body decides
    "length-of-1025-and-1024-sent": framed(f"Content-Length: {CAP + 1}", body=padded(CAP)),
    "length-of-1034-and-1024-sent-and-connection-close": framed(f"Content-Length: {CAP + 10}", "Connection: close", body=padded(CAP)),
    "chunk-of-1024-and-no-last-chunk": _chunked(chunks(padded(CAP), last=b"", end=b"")),
    "chunk-of-1024-and-no-final-line": _chunked(chunks(padded(CAP), end=b"")),
    "chunk-of-1024-and-no-line-end-after-its-data": _chunked(b"%x\r\n" % CAP + padded(CAP)),
    "chunk-of-1025-declared-and-1024-sent": _chunked(b"%x\r\n" % (CAP + 1) + padded(CAP)),
    "chunk-of-5000-declared-and-600-sent": _chunked(b"%x\r\n" % 5000 + padded(600)),
    "chunk-beyond-any-memory-and-10-bytes-sent": _chunked(b"f" * 30 + b"\r\n" + GOOD[:10]),
}


@pytest.mark.parametrize("raw", AT_THE_CAP.values(), ids=list(AT_THE_CAP))
def test_a_body_that_ends_before_the_cap_is_passed_and_before_its_framing_is_complete_is_unavailable_in_either_sample(env, raw):
    _unusable(env, raw)


EMPTY = {
    "chunked": _chunked(chunks()), "chunked-with-a-trailer": _chunked(chunks(trailer=b"X-Trailer: 1\r\n")),
    "chunked-with-an-extension": _chunked(chunks(last=b"0;x=1\r\n")), "chunked-zero-padded": _chunked(b"000\r\n\r\n"),
    "chunked-and-the-marker-after-the-last-chunk": _chunked(b"0\r\n\r\n" + GOOD),
    "length-of-zero": framed("Content-Length: 0", body=b""), "length-of-zero-and-the-marker-after-it": framed("Content-Length: 0"),
    "length-of-zero-with-connection-close": framed("Content-Length: 0", "Connection: close", body=b""),
}


@pytest.mark.parametrize("raw", EMPTY.values(), ids=list(EMPTY))
def test_a_completely_framed_empty_body_is_an_invalid_marker_in_either_sample(env, raw):
    _unusable(env, raw, "served_invalid_marker")


# A reply counts only when its whole framing is sound (a header section of field lines only, one framing decision that its
# version allows, a chunked body made of valid lines to its end), and every reply that is sound in this way counts.
LENGTH_FIELD, TYPE_FIELD = f"Content-Length: {LENGTH}", "Content-Type: application/json"
FRAMINGS = {"length": ((LENGTH_FIELD,), GOOD), "chunked": ((CHUNKED,), WHOLE)}
LOST = ("Content-Length: 5", "Transfer-Encoding: gzip")  # fields that stand behind a line that is no field line
DEFECT_LINES = {  # the header fields of a reply whose section has one line that is no field line
    "no-colon-after-the-framing-field-and-the-type": lambda framing: (*framing, TYPE_FIELD, "no colon here"),
    "no-colon-after-the-framing-field": lambda framing: (*framing, "no colon here"),
    "no-colon-after-the-type-and-the-framing-field": lambda framing: (TYPE_FIELD, *framing, "no colon here"),
    "no-colon-between-the-framing-field-and-the-type": lambda framing: (*framing, "no colon here", TYPE_FIELD),
    "no-colon-and-framing-fields-behind-it": lambda framing: (*framing, TYPE_FIELD, "no colon here", *LOST),
    "no-colon-and-a-nul": lambda framing: (*framing, TYPE_FIELD, "no colon \0 here"),
    "no-colon-and-multibyte-text": lambda framing: (*framing, TYPE_FIELD, "no colon \xe9\xe8 here"),
    "first-line-starting-with-a-space": lambda framing: (" folded", *framing, TYPE_FIELD),
    "first-line-starting-with-a-tab": lambda framing: ("\tfolded", *framing, TYPE_FIELD),
    "first-line-of-blanks": lambda framing: (" \t ", *framing, TYPE_FIELD),
    "first-line-starting-with-a-colon": lambda framing: (": value", *framing, TYPE_FIELD),
    "line-starting-with-a-colon-between-the-fields": lambda framing: (*framing, ": value", TYPE_FIELD),
    "line-starting-with-a-colon-after-the-fields": lambda framing: (*framing, TYPE_FIELD, ": value"),
    "line-of-a-colon-alone": lambda framing: (*framing, TYPE_FIELD, ":"),
    "blank-before-the-colon": lambda framing: (*framing, TYPE_FIELD, "X-Other : 1"),
    "blank-before-the-colon-and-framing-fields-behind-it": lambda framing: (*framing, TYPE_FIELD, "X-Other : 1", *LOST),
    "envelope-line-between-the-fields": lambda framing: (*framing, "From nobody Mon Jan  1 00:00:00 2024", TYPE_FIELD),
    "bare-cr-before-the-colon": lambda framing: (*framing, TYPE_FIELD, "X-Other\r: 1"),
    "bare-cr-in-a-line-without-a-colon": lambda framing: (*framing, TYPE_FIELD, "no colon\rhere"),
}
DEFECTIVE = {f"{form}-with-{name}": framed(*place(fields), body=body, ctype=None)
             for form, place in DEFECT_LINES.items() for name, (fields, body) in FRAMINGS.items()}


OTHER_FRAMING = {"length": "Transfer-Encoding: chunked", "chunked": f"Content-Length: {len(WHOLE)}"}  # the field of the other framing
HIDDEN = {  # a line that starts with a bare CR, which a lenient parser takes for the end of the section, and what stands behind it
    "bare-cr-line-and-a-hidden-framing-field": lambda framing, other: (*framing, TYPE_FIELD, "\r" + other),
    "bare-cr-line-alone": lambda framing, other: (*framing, TYPE_FIELD, "\r"),
    "bare-cr-line-and-a-hidden-framing-field-before-the-type": lambda framing, other: (*framing, "\r" + other, TYPE_FIELD),
    "two-bare-crs-and-a-hidden-framing-field": lambda framing, other: (*framing, TYPE_FIELD, "\r\r" + other),
    "bare-cr-line-and-hidden-nul-text": lambda framing, other: (*framing, TYPE_FIELD, "\rX-Hidden: \0"),
    "bare-cr-line-and-hidden-multibyte-text": lambda framing, other: (*framing, TYPE_FIELD, "\rX-Hidden: \xe9\xe8"),
}
HIDDEN_SECTIONS = {f"{form}-with-{name}": framed(*place(fields, OTHER_FRAMING[name]), body=body, ctype=None)
                   for form, place in HIDDEN.items() for name, (fields, body) in FRAMINGS.items()}


@pytest.mark.parametrize("raw", [*DEFECTIVE.values(), *HIDDEN_SECTIONS.values()], ids=[*DEFECTIVE, *HIDDEN_SECTIONS])
def test_a_header_section_with_a_line_that_is_no_field_line_is_unavailable_although_its_framing_fields_look_sound(env, raw):
    _refused(env, raw)


HTTP_1_0 = {  # a transfer coding on a reply of a version that has none
    "chunked": framed(CHUNKED, body=WHOLE, version="HTTP/1.0"),
    "chunked-and-connection-close": framed(CHUNKED, "Connection: close", body=WHOLE, version="HTTP/1.0"),
    "chunked-and-keep-alive": framed(CHUNKED, "Connection: keep-alive", body=WHOLE, version="HTTP/1.0"),
    "chunked-in-mixed-case": framed("Transfer-Encoding: Chunked", body=WHOLE, version="HTTP/1.0"),
    "chunked-with-trailing-blanks": framed("Transfer-Encoding: chunked \t", body=WHOLE, version="HTTP/1.0"),
    "chunked-in-several-chunks": framed(CHUNKED, body=chunks(GOOD[:7], GOOD[7:33], GOOD[33:]), version="HTTP/1.0"),
    "chunked-with-extensions-and-a-trailer": framed(
        CHUNKED, body=b"19;x=1\r\n" + GOOD[:25] + b"\r\n37\r\n" + GOOD[25:] + b"\r\n0;y=2\r\nX-Trailer: 1\r\n\r\n", version="HTTP/1.0"),
    "chunked-and-a-length": framed(CHUNKED, f"Content-Length: {len(WHOLE)}", body=WHOLE, version="HTTP/1.0"),
    "chunked-and-the-body-not-chunked": framed(CHUNKED, body=GOOD, version="HTTP/1.0"),
    "gzip": framed("Transfer-Encoding: gzip", body=GOOD, version="HTTP/1.0"),
    "identity-and-a-length": framed("Transfer-Encoding: identity", LENGTH_FIELD, version="HTTP/1.0"),
}


@pytest.mark.parametrize("raw", HTTP_1_0.values(), ids=list(HTTP_1_0))
def test_a_transfer_coding_on_an_http_1_0_reply_is_unavailable_in_either_sample(env, raw):
    _refused(env, raw)


def _on_a_chunk(extension):
    return _chunked(HEX + extension + b"\r\n" + GOOD + b"\r\n0\r\n\r\n")


def _on_the_last_chunk(extension):
    return _chunked(chunks(GOOD, last=b"0" + extension + b"\r\n"))


PLACES = {"data-chunk": _on_a_chunk, "last-chunk": _on_the_last_chunk}
DELIMITERS = '"(),/:<>?@[\\]{}'  # neither token characters nor, but for the quote and the backslash, anything a quoted string allows bare
BAD_EXTENSIONS = {  # the extension is parsed whole: each of these breaks one part of its syntax
    "semicolon-alone": b";", "semicolon-and-a-blank": b"; ", "two-semicolons": b";;", "semicolons-around-a-name": b";x;;y", "semicolon-at-the-end": b";x;",
    "value-without-a-name": b";=v", "equals-sign-without-a-value": b";x=", "equals-sign-and-a-blank-without-a-value": b";x= ", "two-equals-signs": b";x=a=b",
    "equals-sign-and-a-semicolon": b";x=;y", "name-without-a-semicolon": b" x=1", "name-and-a-blank-without-a-semicolon": b"x",
    "unterminated-quote": b';x="abc', "quote-alone": b';x="', "quote-closed-by-an-escape": b';x="abc\\"', "text-after-the-closing-quote": b';x="a"b',
    "two-quoted-strings": b';x="a""b"', "quoted-name": b';"x"=1', "quote-in-a-token-value": b';x=a"b', "backslash-in-a-token-value": b";x=a\\b",
    "blank-inside-a-name": b";na me=1", "blank-inside-a-value": b";x=a b", "tab-inside-a-value": b";x=a\tb",
    "blank-after-the-name": b";x ", "blank-after-the-value": b";x=a ", "tab-after-the-value": b";x=a\t", "blank-after-a-quoted-value": b';x="a" ',
    "blank-after-a-second-extension": b";x=1;y ",
    "nul-in-a-name": b";x\0y", "nul-in-a-value": b";x=a\0b", "control-in-a-name": b";x\x01", "control-in-a-value": b";x=\x01",
    "delete-in-a-name": b";x\x7fy", "delete-in-a-value": b";x=\x7f", "bare-cr-in-a-value": b";x=a\rb", "bare-cr-before-the-line-end": b";x=a\r",
    "nul-in-a-quoted-value": b';x="a\0b"', "control-in-a-quoted-value": b';x="a\x01b"', "delete-in-a-quoted-value": b';x="\x7f"',
    "bare-cr-in-a-quoted-value": b';x="a\rb"',
    "quoted-pair-of-a-control": b';x="\\\x01"', "quoted-pair-of-a-nul": b';x="\\\0"', "quoted-pair-of-a-delete": b';x="\\\x7f"',
    "quoted-pair-of-a-cr": b';x="\\\r"',
    "multibyte-letter-in-a-name": b";\xc3\xa9", "latin-1-letter-in-a-name": b";\xe9", "multibyte-letter-in-a-value": b";x=\xc3\xa9",
    "latin-1-letter-in-a-value": b";x=\xe9", "highest-byte-in-a-value": b";x=\xff",
    **{f"delimiter-0x{ord(c):02x}-in-a-name": f";x{c}y".encode() for c in DELIMITERS},
    **{f"delimiter-0x{ord(c):02x}-in-a-value": f";x=a{c}b".encode() for c in DELIMITERS + "="},
}
GOOD_EXTENSIONS = {  # the extension is parsed whole and then ignored: the reply is served
    "name": b";x", "name-and-token-value": b";x=y", "name-and-quoted-value": b';x="y"', "empty-quoted-value": b';x=""',
    "name-in-capitals": b";NAME=VALUE", "digits-for-name-and-value": b";0=1", "token-value-with-single-quotes": b";x='a'",
    "quoted-value-with-blanks-and-a-semicolon": b';x="a b; c\t"', "quoted-value-with-an-escaped-quote": b';x="a\\"b"',
    "quoted-value-with-an-escaped-backslash": b';x="a\\\\b"', "quoted-value-of-an-escaped-quote": b';x="\\""',
    "quoted-pair-of-a-space": b';x="\\ "', "quoted-pair-of-a-tab": b';x="\\\t"', "quoted-pair-of-a-byte-above-0x7f": b';x="\\\xe9"',
    "quoted-value-with-bytes-above-0x7f": b';x="\xc3\xa9"', "quoted-value-with-an-equals-sign-and-a-colon": b';x="a=b:c"',
    "blank-before-the-semicolon": b" ;x", "blank-after-the-semicolon": b"; x", "blanks-around-the-semicolon": b" ; x",
    "tabs-around-the-semicolon": b"\t;\tx", "blanks-around-the-equals-sign": b";x = y", "tabs-around-the-equals-sign": b";x\t=\ty",
    "blanks-around-the-equals-sign-and-a-quoted-value": b';x = "y z"', "blanks-and-tabs-everywhere": b" \t; \tx \t= \ty",
    "blank-before-a-second-extension": b";x=1 ;y=2", "blank-before-a-second-extension-after-a-name": b";x ;y",
    "several": b';a=1;b;c="d";e=f', "several-with-blanks": b' ; a = 1 ; b ; c = "d"', "empty-quoted-values-in-a-row": b';x="";y=""',
    "every-token-character": b";!#$%&'*+-.^_`|~09azAZ=!#$%&'*+-.^_`|~09azAZ", "long-extension-within-the-line-limit": b";x=" + b"y" * 900,
}


@pytest.mark.parametrize("place", PLACES)
@pytest.mark.parametrize("extension", BAD_EXTENSIONS.values(), ids=list(BAD_EXTENSIONS))
def test_a_chunk_extension_that_breaks_the_standard_syntax_is_unavailable_in_either_sample(env, place, extension):
    _refused(env, PLACES[place](extension))


@pytest.mark.parametrize("place", PLACES)
@pytest.mark.parametrize("extension", GOOD_EXTENSIONS.values(), ids=list(GOOD_EXTENSIONS))
def test_a_chunk_extension_in_the_standard_syntax_is_ignored_and_the_reply_is_served(env, place, extension):
    _accepted(env, PLACES[place](extension))


SIZES = {  # the size 171 in every spelling of its digits, and the last chunk with its zeros
    **{f"size-{label}": _chunked(digits + b"\r\n" + padded(171) + b"\r\n0\r\n\r\n") for label, digits in {
        "lower-case": b"ab", "upper-case": b"AB", "mixed-case": b"aB", "mixed-case-the-other-way": b"Ab", "leading-zeros": b"00ab",
        "leading-zeros-and-mixed-case": b"000aB", "many-leading-zeros": b"0" * 500 + b"ab"}.items()},
    **{f"last-chunk-of-{label}": _chunked(chunks(GOOD, last=zeros + b"\r\n")) for label, zeros in {
        "one-zero": b"0", "three-zeros": b"000", "many-zeros": b"0" * 500}.items()},
    "last-chunk-of-zeros-with-an-extension": _chunked(chunks(GOOD, last=b"000 ; x = 1\r\n")),
}


@pytest.mark.parametrize("raw", SIZES.values(), ids=list(SIZES))
def test_a_size_in_either_case_with_leading_zeros_is_served(env, raw):
    _accepted(env, raw)


BAD_TRAILERS = {  # the trailer lines are parsed whole and then ignored: each of these is no field line
    "nul-in-the-value": b"X-Trailer: a\0b\r\n", "control-in-the-value": b"X-Trailer: a\x01b\r\n", "escape-in-the-value": b"X-Trailer: \x1b[0m\r\n",
    "form-feed-in-the-value": b"X-Trailer: a\x0cb\r\n", "vertical-tab-in-the-value": b"X-Trailer: a\x0bb\r\n", "delete-in-the-value": b"X-Trailer: a\x7fb\r\n",
    "multibyte-text-and-controls-in-the-value": b"X-Trailer: \xc3\xa9\0\x01\r\n", "nul-alone-as-the-value": b"X-Trailer: \0\r\n",
    "bare-cr-in-the-value": b"X-Trailer: a\rb\r\n", "bare-cr-before-the-line-end": b"X-Trailer: a\r\r\n", "bare-cr-alone-before-the-line-end": b"\r\r\n",
    "line-without-a-colon": b"X-Trailer\r\n", "text-without-a-colon": b"not a field line\r\n", "empty-name": b": value\r\n", "colon-alone": b":\r\n",
    "blank-before-the-colon": b"X-Trailer : 1\r\n", "tab-before-the-colon": b"X-Trailer\t: 1\r\n", "blank-inside-the-name": b"X Trailer: 1\r\n",
    "folded-line": b" folded\r\n", "tab-folded-line": b"\tfolded\r\n", "folded-line-after-a-field": b"X-Trailer: 1\r\n continued\r\n",
    "folded-field-line": b" X-Trailer: 1\r\n", "line-of-a-blank": b" \r\n", "line-of-a-tab": b"\t\r\n",
    "nul-in-the-name": b"X\0Trailer: 1\r\n", "multibyte-letter-in-the-name": b"X-\xc3\xa9: 1\r\n", "latin-1-letter-in-the-name": b"X-\xe9: 1\r\n",
    "the-marker-as-a-line": GOOD + b"\r\n",
    "bad-line-after-valid-ones": b"X-Trailer: 1\r\nX-Other: 2\r\nnot a field line\r\n", "bad-line-before-valid-ones": b"not a field line\r\nX-Trailer: 1\r\n",
    **{f"delimiter-0x{ord(c):02x}-in-the-name": f"X{c}Trailer: 1\r\n".encode() for c in DELIMITERS.replace(":", "") + ";="},
}
GOOD_TRAILERS = {  # the trailer lines are parsed whole and then ignored: the reply is served
    "one-field": b"X-Trailer: 1\r\n", "empty-value": b"X-Trailer:\r\n", "blank-value": b"X-Trailer: \t \r\n", "value-right-after-the-colon": b"X-Trailer:1\r\n",
    "bytes-above-0x7f-in-the-value": b"X-Trailer: \xc3\xa9\r\n", "every-byte-from-0x80-in-the-value": b"X-Trailer: " + bytes(range(0x80, 0x100)) + b"\r\n",
    "every-visible-ascii-byte-in-the-value": b"X-Trailer: " + bytes(range(0x21, 0x7F)) + b"\r\n",
    "blanks-and-a-tab-inside-the-value": b"X-Trailer: a \t b\r\n", "colon-inside-the-value": b"X-Trailer: a:b\r\n",
    "blanks-around-the-value": b"X-Trailer: \t a \t \r\n", "every-token-character-in-the-name": b"!#$%&'*+-.^_`|~09azAZ: 1\r\n",
    "name-in-capitals": b"X-TRAILER: 1\r\n", "several-fields": b"X-Trailer: 1\r\nX-Other: 2\r\nX-Third:\r\n", "the-same-name-twice": b"X-Trailer: 1\r\nX-Trailer: 2\r\n",
    "fields-named-like-the-framing-fields": b"Content-Length: 5\r\nTransfer-Encoding: gzip\r\n", "field-that-looks-like-the-marker": b'X-Marker: {"commit": 1}\r\n',
}


@pytest.mark.parametrize("trailer", BAD_TRAILERS.values(), ids=list(BAD_TRAILERS))
def test_a_trailer_line_that_is_no_field_line_is_unavailable_in_either_sample(env, trailer):
    _refused(env, _chunked(chunks(GOOD, trailer=trailer)))


@pytest.mark.parametrize("trailer", GOOD_TRAILERS.values(), ids=list(GOOD_TRAILERS))
def test_trailer_field_lines_are_ignored_and_the_reply_is_served(env, trailer):
    _accepted(env, _chunked(chunks(GOOD, trailer=trailer)))


# Round 3, finding 1: the status line and the header section are judged on the raw bytes, by the same field-line syntax as a trailer.
def _sectioned(line, index, chunked):
    """A complete reply whose header section holds this raw line (its CR LF included) at this index among the two sound fields."""
    fields = [b"Transfer-Encoding: chunked\r\n" if chunked else LENGTH_LINE + b"\r\n", TYPE_LINE + b"\r\n"]
    fields.insert(index, line)
    return OK_LINE + b"\r\n" + b"".join(fields) + b"\r\n" + (WHOLE if chunked else GOOD)


@pytest.mark.parametrize("line", BAD_TRAILERS.values(), ids=list(BAD_TRAILERS))
def test_a_header_line_that_is_no_field_line_is_unavailable_wherever_it_stands_in_either_sample(env, line):
    for index in range(3):
        for chunked in (False, True):
            _refused(env, _sectioned(line, index, chunked))


SOUND_LINES = {label: line for label, line in GOOD_TRAILERS.items() if "framing" not in label}  # those two would frame this reply twice


@pytest.mark.parametrize("line", SOUND_LINES.values(), ids=list(SOUND_LINES))
def test_header_lines_in_the_field_syntax_are_ignored_and_the_reply_is_served(env, line):
    for index in range(3):
        for chunked in (False, True):
            _accepted(env, _sectioned(line, index, chunked))


def _line_of(size, prefix):
    return prefix + b"x" * (size - len(prefix) - 2)  # `size` bytes with the CR LF


MALFORMED_HEADS = {  # complete replies whose first line or header lines a lenient parser would normalize, split or skip
    **{f"status-{label}": head(line, LENGTH_LINE, TYPE_LINE) for label, line in {
        "plus-sign": b"HTTP/1.1 +200 OK", "minus-sign": b"HTTP/1.1 -200 OK", "underscore": b"HTTP/1.1 2_00 OK", "leading-zero": b"HTTP/1.1 0200 OK", "two-digits": b"HTTP/1.1 20 OK",
        "four-digits": b"HTTP/1.1 2000 OK", "blank-inside-the-code": b"HTTP/1.1 2 00 OK", "below-100": b"HTTP/1.1 099 OK", "zeros": b"HTTP/1.1 000 OK",
        "letters": b"HTTP/1.1 abc OK", "arabic-indic-digits": "HTTP/1.1 ٢٠٠ OK".encode(), "fullwidth-digits": "HTTP/1.1 ２００ OK".encode(),
        "superscript-digits": "HTTP/1.1 ²⁰⁰ OK".encode(), "no-code": b"HTTP/1.1 OK", "no-blank-after-the-code": b"HTTP/1.1 200",
        "code-and-text-joined": b"HTTP/1.1 200OK", "two-blanks-before-the-code": b"HTTP/1.1  200 OK", "tab-before-the-code": b"HTTP/1.1\t200 OK",
        "tab-after-the-code": b"HTTP/1.1 200\tOK", "blank-before-the-version": b" HTTP/1.1 200 OK", "tab-before-the-version": b"\tHTTP/1.1 200 OK",
        "version-in-lower-case": b"http/1.1 200 OK", "version-without-a-minor": b"HTTP/1 200 OK", "version-without-a-slash": b"HTTP1.1 200 OK",
        "version-2": b"HTTP/2 200 OK", "version-2-0": b"HTTP/2.0 200 OK", "version-0-9": b"HTTP/0.9 200 OK", "two-digit-minor": b"HTTP/1.10 200 OK",
        "minor-with-a-suffix": b"HTTP/1.1x 200 OK", "minor-letter": b"HTTP/1.x 200 OK", "other-protocol": b"ICY 200 OK", "empty": b"", "blank": b" ",
        "nul-in-the-reason": b"HTTP/1.1 200 O\0K", "control-in-the-reason": b"HTTP/1.1 200 O\x01K", "delete-in-the-reason": b"HTTP/1.1 200 O\x7fK",
        "bare-cr-in-the-reason": b"HTTP/1.1 200 OK\rX: 1", "bare-cr-before-a-hidden-length": b"HTTP/1.1 200 OK\rContent-Length: %d" % LENGTH,
        "line-one-byte-over-the-limit": _line_of(65537, b"HTTP/1.1 200 "), "line-far-over-the-limit": b"HTTP/1.1 200 " + b"x" * 200000}.items()},
    "status-line-without-an-end": OK_LINE, "status-line-cut-before-the-section": OK_LINE + b"\r\n" + LENGTH_LINE + b"\r\n",
    "bare-cr-before-a-length": head(OK_LINE, b"X-Other: 1\rContent-Length: %d" % LENGTH, TYPE_LINE),
    "bare-cr-before-a-coding": head(OK_LINE, b"X-Other: 1\rTransfer-Encoding: chunked", TYPE_LINE, body=WHOLE),
    "bare-cr-before-a-second-length": head(OK_LINE, LENGTH_LINE, b"X-Other: 1\rContent-Length: 5", TYPE_LINE),
    "bare-cr-before-a-coding-beside-a-length": head(OK_LINE, LENGTH_LINE, b"X-Other: 1\rTransfer-Encoding: chunked", TYPE_LINE),
    "bare-cr-before-the-type": head(OK_LINE, LENGTH_LINE, b"X-Other: 1\rContent-Type: application/json"),
    "bare-cr-before-a-second-type": head(OK_LINE, LENGTH_LINE, TYPE_LINE, b"X-Other: 1\rContent-Type: text/html"),
    "bare-cr-inside-the-type": head(OK_LINE, LENGTH_LINE, b"Content-Type: application/json\rX-Other: 1"),
    "envelope-line-first": head(OK_LINE, b"From nobody Mon Jan  1 00:00:00 2024", LENGTH_LINE, TYPE_LINE),
    "envelope-line-after-the-framing-field": head(OK_LINE, LENGTH_LINE, b"From nobody Mon Jan  1 00:00:00 2024", TYPE_LINE),
    "folded-length": head(OK_LINE, b"Content-Length:", b" %d" % LENGTH, TYPE_LINE), "folded-type": head(OK_LINE, LENGTH_LINE, b"Content-Type:", b"\tapplication/json"),
    "lf-line-ends": OK_LINE + b"\n" + LENGTH_LINE + b"\n" + TYPE_LINE + b"\n\n" + GOOD,
    "lf-after-the-status-line": OK_LINE + b"\n" + LENGTH_LINE + b"\r\n" + TYPE_LINE + b"\r\n\r\n" + GOOD,
    "lf-after-the-length": OK_LINE + b"\r\n" + LENGTH_LINE + b"\n" + TYPE_LINE + b"\r\n\r\n" + GOOD,
    "lf-for-the-empty-line": OK_LINE + b"\r\n" + LENGTH_LINE + b"\r\n" + TYPE_LINE + b"\r\n\n" + GOOD,
    "field-line-one-byte-over-the-limit": head(OK_LINE, _line_of(65537, b"X-Other: "), LENGTH_LINE, TYPE_LINE),
    "field-line-without-an-end": OK_LINE + b"\r\nX-Other: " + b"x" * 200000,
    "field-lines-one-over-the-limit": head(OK_LINE, *[b"X-Other: 1"] * 98, LENGTH_LINE, TYPE_LINE),
    "field-lines-that-never-end": OK_LINE + b"\r\n" + b"X-Other: 1\r\n" * 100000,
    "interim-100-replies-that-never-end": b"HTTP/1.1 100 Continue\r\n\r\n" * 100000,
    "interim-100-with-a-malformed-section": head(b"HTTP/1.1 100 Continue", b"X-Other: 1\rX-Another: 2", body=reply()),
}
SOUND_HEADS = {  # complete replies that are sound in the same syntax: any reason phrase, an empty one, an interim 100, the limits
    "empty-reason": head(b"HTTP/1.1 200 ", LENGTH_LINE, TYPE_LINE), "blank-reason": head(b"HTTP/1.1 200  ", LENGTH_LINE, TYPE_LINE),
    "reason-with-a-tab-and-bytes-above-0x7f": head(b"HTTP/1.1 200 Very\tOK \xc3\xa9", LENGTH_LINE, TYPE_LINE),
    "reason-of-every-allowed-byte": head(b"HTTP/1.1 200 \t" + bytes(range(0x20, 0x7F)) + bytes(range(0x80, 0x100)), LENGTH_LINE, TYPE_LINE),
    "interim-100-before-the-reply": head(b"HTTP/1.1 100 Continue", body=reply()),
    "status-line-of-the-limit": head(_line_of(65536, b"HTTP/1.1 200 "), LENGTH_LINE, TYPE_LINE),
    "field-line-of-the-limit": head(OK_LINE, _line_of(65536, b"X-Other: "), LENGTH_LINE, TYPE_LINE),
    "field-lines-up-to-the-limit": head(OK_LINE, *[b"X-Other: 1"] * 97, LENGTH_LINE, TYPE_LINE),
}


@pytest.mark.parametrize("raw", MALFORMED_HEADS.values(), ids=list(MALFORMED_HEADS))
def test_a_status_line_or_header_lines_that_are_malformed_are_unavailable_in_either_sample(env, raw):
    _refused(env, raw)


@pytest.mark.parametrize("raw", SOUND_HEADS.values(), ids=list(SOUND_HEADS))
def test_a_status_line_and_header_lines_in_the_standard_syntax_are_served(env, raw):
    _accepted(env, raw)


def test_the_reader_parses_every_reply_with_its_own_response_class_and_refuses_one_that_another_class_parsed(env, monkeypatch):
    classes, original = [], _Connection.getresponse

    def getresponse(self):
        classes.append(self.response_class)
        return original(self)

    monkeypatch.setattr(_Connection, "getresponse", getresponse)
    env.wire.steps[:] = [reply(), reply()]
    assert env.observe()["served"] == served_rec()
    assert len(classes) == 2 and all(issubclass(cls, http.client.HTTPResponse) and cls is not http.client.HTTPResponse for cls in classes)

    def standard(self):
        self.response_class = http.client.HTTPResponse
        return original(self)

    monkeypatch.setattr(_Connection, "getresponse", standard)
    _served_failure(env, [reply(), reply()], "served_unavailable")


@pytest.mark.parametrize("over", [False, True], ids=["at-the-limit", "one-over-the-limit"])
@pytest.mark.parametrize("what", ["size-line", "size-line-with-an-extension", "trailer-line", "trailer-lines"])
def test_a_line_and_a_trailer_at_their_limit_are_served_and_one_step_over_it_is_unavailable(env, what, over):
    line, lines = env.reader._MAX_LINE, env.reader._MAX_TRAILER
    if what == "size-line":
        body = b"0" * (line - 2 - len(HEX) + over) + HEX + b"\r\n" + GOOD + b"\r\n0\r\n\r\n"
    elif what == "size-line-with-an-extension":
        body = HEX + b";x=" + b"y" * (line - 2 - len(HEX) - 3 + over) + b"\r\n" + GOOD + b"\r\n0\r\n\r\n"
    elif what == "trailer-line":
        body = chunks(GOOD, trailer=b"X-Trailer: " + b"x" * (line - 2 - len(b"X-Trailer: ") + over) + b"\r\n")
    else:
        body = chunks(GOOD, trailer=b"X-Trailer: 1\r\n" * (lines + over))
    (_refused if over else _accepted)(env, _chunked(body))


MULTIPART = {"without-a-boundary": "multipart/mixed", "with-a-boundary": "multipart/mixed; boundary=x",
             "with-a-quoted-boundary": 'multipart/form-data; boundary="a b"', "byteranges": "multipart/byteranges; boundary=THIS_STRING_SEPARATES"}


@pytest.mark.parametrize("framing", FRAMINGS)
@pytest.mark.parametrize("ctype", MULTIPART.values(), ids=list(MULTIPART))
def test_a_multipart_media_type_is_a_wrong_media_type(env, ctype, framing):
    fields, body = FRAMINGS[framing]
    _unusable(env, framed(*fields, body=body, ctype=ctype), "served_invalid_marker")
    _unusable(env, framed(*fields, "Content-Transfer-Encoding: base64", body=body, ctype=ctype), "served_invalid_marker")
    _refused(env, framed(f"Content-Type: {ctype}", *fields, "no colon here", body=body, ctype=None))  # the type does not hide a malformed line


@pytest.mark.parametrize("status", ["404 Not Found", "301 Moved Permanently", "500 Internal Server Error", "204 No Content", "304 Not Modified",
                                    "201 Created", "206 Partial Content", "403 Forbidden", "503 Service Unavailable", "999 Odd", "404 "])
@pytest.mark.parametrize("fields", [(), (f"Content-Length: {LENGTH}", CHUNKED), (CHUNKED,), (CHUNKED, CHUNKED), ("Content-Length: x",),
                                    (f"Content-Length: {LENGTH}", "no colon here")],
                         ids=["no-framing", "both-framings", "chunked", "two-codings", "bad-length", "defective-section"])
def test_the_status_is_judged_before_the_framing(env, status, fields):
    _unusable(env, framed(*fields, status=status, body=WHOLE), "served_http_status")


_GENUINE = _Connection.getresponse


class _Spy(io.BytesIO):
    """What is left of one reply after its header block (response.fp): records every read of it, and makes the read at
    position `fail[0]` raise `fail[1]`."""

    def __init__(self, data, fail=None):
        super().__init__(data)
        self.calls, self.fail = [], fail

    def _use(self, name):
        self.calls.append(name)
        if self.fail is not None and len(self.calls) - 1 == self.fail[0]:
            raise self.fail[1]

    def read(self, *args):
        self._use("read")
        return super().read(*args)

    def read1(self, *args):
        self._use("read1")
        return super().read1(*args)

    def readline(self, *args):
        self._use("readline")
        return super().readline(*args)

    def readinto(self, buffer):
        self._use("readinto")
        return super().readinto(buffer)

    def readlines(self, *args):
        self._use("readlines")
        return super().readlines(*args)

    def __next__(self):
        self._use("next")
        return super().__next__()


def _spy_bodies(monkeypatch, fail=None, sample=None):
    """Every reply's body stream becomes a _Spy, listed in the order the replies come; `fail` goes to the reply number `sample`."""
    spies = []

    def getresponse(self):
        response = _GENUINE(self)
        spy = response.fp = _Spy(response.fp.read(), fail if fail is not None and sample == len(spies) + 1 else None)
        spies.append(spy)
        return response

    monkeypatch.setattr(_Connection, "getresponse", getresponse)
    return spies


def _spy_heads(monkeypatch, fail=None, sample=None):
    """Every reply's stream, status line and header section included, becomes a _Spy, listed in the order the replies come; `fail` goes to
    the reply number `sample`."""
    spies = []

    def makefile(self, *args, **kwargs):
        spy = _Spy(self.data, fail if fail is not None and sample == len(spies) + 1 else None)
        spies.append(spy)
        return spy

    monkeypatch.setattr(_Socket, "makefile", makefile)
    return spies


REFUSED = {**{label: framed(*fields, body=body) for label, (fields, body) in FIELDS.items()},
           **{f"length-{label}": framed(f"Content-Length: {value}") for label, value in LENGTH_FORMS.items()},
           **{f"defective-{label}": raw for label, raw in DEFECTIVE.items()}, **{f"hidden-{label}": raw for label, raw in HIDDEN_SECTIONS.items()},
           **{f"http-1-0-{label}": raw for label, raw in HTTP_1_0.items()}}


@pytest.mark.parametrize("sample", [1, 2])
@pytest.mark.parametrize("raw", REFUSED.values(), ids=list(REFUSED))
def test_a_reply_refused_on_its_header_fields_is_refused_before_any_byte_of_its_body_is_read(env, monkeypatch, raw, sample):
    spies = _spy_bodies(monkeypatch)
    _served_failure(env, [reply(), raw] if sample == 2 else [raw, reply()], "served_unavailable", requests=sample)
    assert len(spies) == sample and spies[sample - 1].calls == []


@pytest.mark.parametrize("raw", [framed(f"Content-Length: {LENGTH}"), _chunked(WHOLE)], ids=["length", "chunked"])
def test_the_body_stream_that_the_refusals_leave_unread_is_the_one_that_a_framed_reply_is_read_from(env, monkeypatch, raw):
    spies = _spy_bodies(monkeypatch)
    env.wire.steps[:] = [raw, raw]
    assert env.observe()["served"] == served_rec()
    assert len(spies) == 2 and all(spy.calls for spy in spies)


# Review finding F3: the marker is uncoded when the reply has no Content-Encoding field, or exactly one whose whole value is the token
# identity (any letter case, blanks around it). Every other reply is a coded marker or says something this reader does not understand:
# no served record, the fixed reason of a wrong media type, and the rest of the receipt stays.
CODED = {  # the value of the one Content-Encoding field, as text that framed() writes
    "gzip": "gzip", "x-gzip": "x-gzip", "deflate": "deflate", "brotli": "br", "compress": "compress", "zstd": "zstd", "upper-case-gzip": "GZIP",
    "wildcard": "*", "empty": "", "blanks-only": " \t ", "identity-then-gzip": "identity, gzip", "gzip-then-identity": "gzip, identity",
    "two-identities": "identity, identity", "two-identities-without-blanks": "identity,identity", "trailing-comma": "identity,",
    "leading-comma": ",identity", "lone-comma": ",", "with-a-parameter": "identity;q=1", "longer-token": "identityx",
    "longer-token-before": "xidentity", "quoted": '"identity"', "identity-and-a-word": "identity gzip", "split-token": "ide ntity",
    "with-a-colon": "identity:", "multibyte-text": _utf8("identité"), "latin-1-letter": "identit\xe9", "multibyte-alone": _utf8("é"),
}
REPEATED = {  # the values of several Content-Encoding fields: a list is not one field, even when every value says identity
    "identity-twice": ("identity", "identity"), "identity-three-times": ("identity",) * 3, "identity-then-gzip": ("identity", "gzip"),
    "gzip-then-identity": ("gzip", "identity"), "gzip-twice": ("gzip", "gzip"), "identity-then-empty": ("identity", ""),
    "empty-then-identity": ("", "identity"), "empty-twice": ("", ""), "identity-then-multibyte": ("identity", _utf8("é")),
}
UNCODED = {  # the Content-Encoding fields of a reply that is uncoded
    "no-field": (), "identity": ("Content-Encoding: identity",), "upper-case": ("Content-Encoding: IDENTITY",),
    "mixed-case": ("Content-Encoding: iDeNtItY",), "capitalized": ("Content-Encoding: Identity",),
    "blanks-around": ("Content-Encoding:   identity \t ",), "tabs-around": ("Content-Encoding:\tidentity\t",),
    "no-blank-after-the-colon": ("Content-Encoding:identity",), "lower-case-name": ("content-encoding: identity",),
    "upper-case-name": ("CONTENT-ENCODING: identity",), "mixed-case-name": ("cOnTeNt-EnCoDiNg: Identity",),
}


@pytest.mark.parametrize("framing", FRAMINGS)
@pytest.mark.parametrize("value", CODED.values(), ids=list(CODED))
def test_a_content_encoding_that_is_not_the_one_token_identity_is_an_invalid_marker_in_either_sample(env, value, framing):
    fields, body = FRAMINGS[framing]
    _refused(env, framed(*fields, f"Content-Encoding: {value}", body=body), "served_invalid_marker")


@pytest.mark.parametrize("framing", FRAMINGS)
@pytest.mark.parametrize("spread", [False, True], ids=["together", "apart"])
@pytest.mark.parametrize("values", REPEATED.values(), ids=list(REPEATED))
def test_more_than_one_content_encoding_field_is_an_invalid_marker_even_when_each_says_identity(env, values, spread, framing):
    fields, body = FRAMINGS[framing]
    codings = [f"Content-Encoding: {value}" for value in values]
    section = (codings[0], *fields, *codings[1:]) if spread else (*fields, *codings)
    _refused(env, framed(*section, body=body), "served_invalid_marker")


@pytest.mark.parametrize("framing", FRAMINGS)
def test_the_letter_case_of_the_field_name_does_not_turn_two_content_encoding_fields_into_one(env, framing):
    fields, body = FRAMINGS[framing]
    _refused(env, framed(*fields, "content-encoding: identity", "CONTENT-ENCODING: identity", body=body), "served_invalid_marker")


@pytest.mark.parametrize("framing", FRAMINGS)
@pytest.mark.parametrize("place", ["before-the-framing", "after-the-framing", "after-the-type"])
@pytest.mark.parametrize("codings", UNCODED.values(), ids=list(UNCODED))
def test_no_content_encoding_field_or_one_that_says_identity_leaves_the_marker_uncoded(env, codings, place, framing):
    fields, body = FRAMINGS[framing]
    if place == "after-the-type":
        raw = framed(*fields, TYPE_FIELD, *codings, body=body, ctype=None)
    else:
        raw = framed(*(codings + fields if place == "before-the-framing" else fields + codings), body=body)
    _accepted(env, raw)


@pytest.mark.parametrize("framing", FRAMINGS)
def test_a_gzip_coded_marker_is_an_invalid_marker_in_either_sample(env, framing):
    squeezed = gzip.compress(GOOD)
    fields, body = (f"Content-Length: {len(squeezed)}",), squeezed
    if framing == "chunked":
        fields, body = (CHUNKED,), chunks(squeezed)
    _refused(env, framed(*fields, "Content-Encoding: gzip", body=body), "served_invalid_marker")


@pytest.mark.parametrize("framing", FRAMINGS)
def test_the_status_is_judged_before_the_content_encoding(env, framing):
    fields, body = FRAMINGS[framing]
    _unusable(env, framed(*fields, "Content-Encoding: gzip", status="404 Not Found", body=body), "served_http_status")
    _unusable(env, framed(*fields, "Content-Encoding: gzip", "Content-Encoding: gzip", status="204 No Content", body=body), "served_http_status")


@pytest.mark.parametrize("raw", [framed("Content-Encoding: gzip"), framed(LENGTH_FIELD, CHUNKED, "Content-Encoding: gzip", body=WHOLE),
                                 framed(LENGTH_FIELD, "Content-Encoding: gzip", "no colon here"), framed("Content-Length: -1", "Content-Encoding: gzip"),
                                 framed(LENGTH_FIELD, "Content-Encoding: gzip\0")],
                         ids=["no-framing", "two-framings", "defective-section", "bad-length", "nul-in-the-field"])
def test_the_framing_is_judged_before_the_content_encoding(env, raw):
    _refused(env, raw)


NUL_CODINGS = {  # a Content-Encoding value that holds a NUL or another control character: the line is no field line
    "identity-and-a-nul": "identity\0", "a-nul-alone": "\0", "a-nul-inside-the-token": "ident\0ity", "gzip-and-a-nul": "gzip\0",
    "multibyte-text-and-a-nul": _utf8("identité") + "\0", "identity-and-a-control": "identity\x01", "identity-and-a-delete": "identity\x7f"}


@pytest.mark.parametrize("framing", FRAMINGS)
@pytest.mark.parametrize("value", NUL_CODINGS.values(), ids=list(NUL_CODINGS))
def test_a_content_encoding_line_with_a_nul_or_a_control_character_is_no_field_line_so_the_head_is_unavailable(env, value, framing):
    fields, body = FRAMINGS[framing]
    _refused(env, framed(*fields, f"Content-Encoding: {value}", body=body))


@pytest.mark.parametrize("framing", FRAMINGS)
def test_a_coded_reply_with_a_cut_body_is_refused_for_its_coding_before_its_body_is_looked_at(env, framing):
    cut = framed(f"Content-Length: {LENGTH + 40}", "Content-Encoding: gzip") if framing == "length" else framed(CHUNKED, "Content-Encoding: gzip", body=b"%x\r\n{" % LENGTH)
    _refused(env, cut, "served_invalid_marker")


@pytest.mark.parametrize("sample", [1, 2])
@pytest.mark.parametrize("framing", FRAMINGS)
@pytest.mark.parametrize("coding", ["Content-Encoding: gzip", "Content-Encoding:", "Content-Encoding: identity, identity"])
def test_a_coded_reply_is_refused_before_any_byte_of_its_body_is_read(env, monkeypatch, coding, framing, sample):
    fields, body = FRAMINGS[framing]
    raw = framed(*fields, coding, body=body)
    spies = _spy_bodies(monkeypatch)
    _served_failure(env, [reply(), raw] if sample == 2 else [raw, reply()], "served_invalid_marker", requests=sample)
    assert len(spies) == sample and spies[sample - 1].calls == []


READ_FAILURES = {"timeout": (TimeoutError, "served_timeout"), "os-error": (OSError, "served_unavailable"), "tls-error": (ssl.SSLError, "served_unavailable"),
                 "value-error": (ValueError, "served_unavailable"), "http-error": (http.client.HTTPException, "served_unavailable")}
READS = {"length": framed(f"Content-Length: {LENGTH}"), "length-and-connection-close": framed(f"Content-Length: {LENGTH}", "Connection: close"),
         "one-chunk": _chunked(WHOLE), "chunks-with-an-extension-and-a-trailer": _chunked(
             b"19;x=1\r\n" + GOOD[:25] + b"\r\n37\r\n" + GOOD[25:] + b"\r\n0;y=2\r\nX-Trailer: 1\r\n\r\n")}


@pytest.mark.parametrize("failure, reason", READ_FAILURES.values(), ids=list(READ_FAILURES))
@pytest.mark.parametrize("sample", [1, 2])
@pytest.mark.parametrize("raw", READS.values(), ids=list(READS))
def test_a_body_read_that_raises_at_any_point_gives_a_fixed_reason_and_leaks_nothing(env, monkeypatch, capfd, caplog, raw, sample, failure, reason):
    caplog.set_level(0)
    escaped = _watch_threads(monkeypatch)
    spies = _spy_bodies(monkeypatch)
    env.wire.steps[:] = [raw, raw]
    assert env.observe()["served"] == served_rec()
    reads = len(spies[sample - 1].calls)  # how many reads of its body this reply takes
    assert reads >= 1
    for position in range(reads):
        spies = _spy_bodies(monkeypatch, (position, failure(LEAK)), sample)
        result = _served_failure(env, [raw, raw], reason, requests=sample)
        assert closed(result) and len(spies[sample - 1].calls) == position + 1  # nothing is read after the failed read
    assert (capfd.readouterr(), escaped) == (("", ""), []) and LEAK not in caplog.text


HEADS = {  # a reply and the reads that its status line and header section take (a line each, the empty line included)
    "length": (framed(LENGTH_FIELD, "X-Other: 1"), 5), "chunked": (_chunked(WHOLE), 4),
    "interim-reply-and-length": (head(b"HTTP/1.1 100 Continue", b"X-Interim: 1", body=b"") + framed(LENGTH_FIELD), 3 + 4),
}


@pytest.mark.parametrize("failure, reason", READ_FAILURES.values(), ids=list(READ_FAILURES))
@pytest.mark.parametrize("sample", [1, 2])
@pytest.mark.parametrize("raw, reads", HEADS.values(), ids=list(HEADS))
def test_a_read_of_the_status_line_or_a_header_line_that_raises_gives_a_fixed_reason_and_leaks_nothing(env, monkeypatch, capfd, caplog, raw, reads, sample,
                                                                                                         failure, reason):
    caplog.set_level(0)
    escaped = _watch_threads(monkeypatch)
    spies = _spy_heads(monkeypatch)
    env.wire.steps[:] = [raw, raw]
    assert env.observe()["served"] == served_rec()
    assert len(spies[sample - 1].calls) > reads  # the head takes `reads` reads, and the body reads come after them
    for position in range(reads):
        spies = _spy_heads(monkeypatch, (position, failure(LEAK)), sample)
        result = _served_failure(env, [raw, raw], reason, requests=sample)
        assert closed(result) and len(spies[sample - 1].calls) == position + 1  # nothing is read after the failed read
    assert (capfd.readouterr(), escaped) == (("", ""), []) and LEAK not in caplog.text


REAL_CHUNKED = {  # complete chunked replies, as a real exchange sends them
    "keep-alive": framed(CHUNKED, f"X-Leak: {LEAK}", body=b"19;ext=1\r\n" + GOOD[:25] + b"\r\n37\r\n" + GOOD[25:] + b"\r\n0\r\nX-Trailer: 1\r\n\r\n"),
    "closing": framed(CHUNKED, "Connection: close", f"X-Leak: {LEAK}", body=chunks(GOOD[:25], GOOD[25:])),
    "one-byte-chunks": framed(CHUNKED, f"X-Leak: {LEAK}", body=chunks(*_spread(GOOD, 1))),
    "coding-with-trailing-blanks-spaced-extensions-and-a-trailer-above-0x7f": framed(
        "Transfer-Encoding: chunked \t", f"X-Leak: {LEAK}",
        body=b"19 ; ext = 1\r\n" + GOOD[:25] + b'\r\n37;q="a b"\r\n' + GOOD[25:] + b"\r\n0 ;z\r\nX-Trailer: \xc3\xa9\r\n\r\n"),
}


@pytest.mark.parametrize("raw", REAL_CHUNKED.values(), ids=list(REAL_CHUNKED))
def test_a_complete_chunked_reply_over_a_real_exchange_gives_the_usual_served_record_from_two_samples(env, local, monkeypatch, capfd, raw):
    escaped = _watch_threads(monkeypatch)
    exchange = local(None, False, raw)
    assert env.observe() == {"main": main_rec(), "live": live_rec(), "served": served_rec(), "operation": None,
                             "reasons": {"operation": NO_OP}, "incomplete": True}
    assert [client.fileno() for client in exchange.clients] == [-1, -1]
    assert exchange.finish() == [] and len(exchange.requests) == 2
    assert (capfd.readouterr(), escaped) == (("", ""), [])


@pytest.mark.parametrize("ctype", ['application/json; charset="\\utf-8"', "application/json; charset=utf-8;", "application/json;; charset=utf-8"],
                         ids=["quoted-pair", "empty-slot-after", "empty-slot-before"])
def test_a_quoted_pair_or_an_empty_parameter_in_the_media_type_gives_the_served_record_over_a_real_exchange(env, local, monkeypatch, capfd, ctype):
    escaped = _watch_threads(monkeypatch)
    exchange = local(None, False, framed(f"Content-Length: {LENGTH}", ctype=ctype))
    assert env.observe()["served"] == served_rec()
    assert [client.fileno() for client in exchange.clients] == [-1, -1]
    assert exchange.finish() == [] and len(exchange.requests) == 2
    assert (capfd.readouterr(), escaped) == (("", ""), [])


TRUNCATED = {  # the exchange ends (its feeder closes the connection) before the chunked body is complete
    "final-line-missing": chunks(GOOD, end=b""), "last-chunk-missing": chunks(GOOD, last=b"", end=b""),
    "data-shorter-than-its-size": b"%x\r\n" % (LENGTH + 10) + GOOD, "trailer-not-ended": chunks(GOOD, trailer=b"X-Trailer: 1\r\n", end=b""),
    "size-line-without-cr-lf": HEX, "line-end-after-the-data-missing": HEX + b"\r\n" + GOOD,
}
REAL_REFUSED = {  # replies that no framing proves complete, as a real exchange sends them
    "no-framing-field": framed(f"X-Leak: {LEAK}"), "no-framing-field-and-connection-close": framed("Connection: close", f"X-Leak: {LEAK}"),
    "length-larger-than-the-bytes-sent": framed(f"Content-Length: {LENGTH + 20}", f"X-Leak: {LEAK}"),
    "length-larger-than-the-bytes-sent-and-connection-close": framed(f"Content-Length: {LENGTH + 20}", "Connection: close", f"X-Leak: {LEAK}"),
    "length-and-chunked": framed(f"Content-Length: {len(WHOLE)}", CHUNKED, f"X-Leak: {LEAK}", body=WHOLE),
    "gzip-then-chunked": framed("Transfer-Encoding: gzip, chunked", f"X-Leak: {LEAK}", body=WHOLE),
    "two-lengths": framed(f"Content-Length: {LENGTH}", f"Content-Length: {LENGTH}", f"X-Leak: {LEAK}"),
    "plus-length": framed(f"Content-Length: +{LENGTH}", f"X-Leak: {LEAK}"),
    **{f"chunked-{label}": framed(CHUNKED, f"X-Leak: {LEAK}", body=body) for label, body in TRUNCATED.items()},
    **{f"chunked-closing-{label}": framed(CHUNKED, "Connection: close", f"X-Leak: {LEAK}", body=body) for label, body in TRUNCATED.items()},
    "defective-header-section": framed(LENGTH_FIELD, TYPE_FIELD, f"X-Leak: {LEAK}", f"no colon {LEAK}", ctype=None),
    "defective-header-section-with-chunked": framed(CHUNKED, TYPE_FIELD, f"X-Leak: {LEAK}", f"no colon {LEAK}", ctype=None, body=WHOLE),
    "http-1-0-chunked": framed(CHUNKED, f"X-Leak: {LEAK}", body=WHOLE, version="HTTP/1.0"),
    "extension-with-a-control-byte": framed(CHUNKED, f"X-Leak: {LEAK}", body=chunks(GOOD, last=b"0;x=\x01" + LEAK.encode() + b"\r\n")),
    "trailer-line-with-a-nul": framed(CHUNKED, f"X-Leak: {LEAK}", body=chunks(GOOD, trailer=b"X-Trailer: \0" + LEAK.encode() + b"\r\n")),
    "folded-trailer-line": framed(CHUNKED, f"X-Leak: {LEAK}", body=chunks(GOOD, trailer=b"X-Trailer: 1\r\n " + LEAK.encode() + b"\r\n")),
}


@pytest.mark.parametrize("raw", REAL_REFUSED.values(), ids=list(REAL_REFUSED))
def test_a_reply_without_a_proof_of_its_end_over_a_real_exchange_is_unavailable_after_one_request(env, local, monkeypatch, capfd, caplog, raw):
    caplog.set_level(0)
    escaped = _watch_threads(monkeypatch)
    exchange = local(None, False, raw)
    started = time.monotonic()
    result = env.observe()
    assert time.monotonic() - started < 4
    assert (result["served"], result["reasons"]["served"]) == (None, "served_unavailable")
    assert (result["main"], result["live"]) == (main_rec(), live_rec()) and set(result["reasons"]) == {"operation", "served"}
    assert [client.fileno() for client in exchange.clients] == [-1]  # the sample's own close is done when observe() returns
    assert exchange.finish() == [] and len(exchange.requests) == 1  # no second sample after the failed first
    out, err = capfd.readouterr()
    assert (out, err, escaped) == ("", "", []) and LEAK not in caplog.text


@pytest.mark.parametrize("slow", ["header block", "body"])
def test_a_chunked_reply_that_keeps_arriving_past_the_total_budget_is_a_marker_timeout(env, local, monkeypatch, capfd, caplog, slow):
    caplog.set_level(0)
    escaped = _watch_threads(monkeypatch)
    exchange = local(slow, False, framed(CHUNKED, f"X-Leak: {LEAK}", body=WHOLE))
    started = time.monotonic()
    result = env.observe()
    elapsed = time.monotonic() - started
    assert (result["served"], result["reasons"]["served"]) == (None, "served_timeout")
    assert (result["main"], result["live"]) == (main_rec(), live_rec()) and set(result["reasons"]) == {"operation", "served"}
    assert elapsed < 4  # the slow part alone needs 6 s
    assert [client.fileno() for client in exchange.clients] == [-1]
    assert exchange.finish() == [] and len(exchange.requests) == 1
    out, err = capfd.readouterr()
    assert (out, err, escaped) == ("", "", []) and LEAK not in caplog.text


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


REFS = {  # a function of the branch where the answer names it
    "absent": (404, None, False), "no-sha": lambda b: (200, {"ref": f"refs/heads/{b}", "object": {"type": "commit"}}, False),
    "no-object": (200, {"ref": "refs/heads/x"}, False), "malformed": lambda b: (200, ref_body(b, "xyz"), False),
    "uppercase": MERGE.upper(), "short": MERGE[:-1], "long": MERGE + "0",
    "zero": "0" * 40, "multibyte": "é" * 40, "fullwidth": "１" * 40, "nul": MERGE[:-1] + "\0", "newline": MERGE + "\n", "empty": "",
    "number": lambda b: (200, ref_body(b, 12), False), "list-body": (200, [], False), "no-body": (200, None, False),
    "created": lambda b: (201, ref_body(b), False), "partial": lambda b: (206, ref_body(b), False),
    "server-error": (500, None, False), "forbidden": (403, None, False), "unauthorized": (401, None, False),
    "bad-response": gh.GitHubTransportError("bad_response"), "network": gh.GitHubTransportError("network_error"),
    "oserror": OSError(LEAK), "unexpected": RuntimeError(LEAK),
}


def _only_that_ref_is_unavailable(env, branch):
    """The receipt after a ref read that was refused: the other ref and the marker stay, the reason is the existing one, and
    the reads are those that the earlier records allow (the check runs are asked only when main was read)."""
    result = env.observe()
    expected = {"main": main_rec(), "live": live_rec(n=80 if branch == "main" else 81), "served": served_rec(n=81)}
    expected[branch] = None
    assert {slot: result[slot] for slot in expected} == expected
    assert result["reasons"] == {branch: f"{branch}_unavailable", "operation": NO_OP}
    assert len(env.hub.gets) == (2 if branch == "main" else 3) and env.wire.opened == 2


@pytest.mark.parametrize("branch", ["main", "live"])
@pytest.mark.parametrize("answer", REFS.values(), ids=list(REFS))
def test_ref_absent_invalid_or_unreadable_leaves_that_record_none_and_keeps_the_others(env, branch, answer):
    env.hub.refs[branch] = answer(branch) if callable(answer) else answer
    _only_that_ref_is_unavailable(env, branch)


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


def _without(row, *keys):
    return {key: value for key, value in row.items() if key not in keys}


# What the transport turns into None: not a string, over 256 characters, or text its projection would redact or change.
BAD_NAMES = {"none": None, "number": 7, "list": ["quality"], "long": "q" * 257, "token": f"quality {TOKEN}",
             "token-shaped": "ghp_" + "a" * 36}

# What the transport hands over unchanged although no check can be named so: nothing, only blanks, a control or format
# character, a lone surrogate; and what is not text at all (the transport turns that into None) or is not there.
_MISSING = object()
UNREADABLE_NAMES = {
    "empty": "",
    "space": " ",
    "tab": "\t",
    "no-break-space": "\u00a0",
    "nul-inside": "qual\0ity",
    "newline-after": "quality\n",
    "zero-width-space": "\u200b",
    "lone-surrogate": "\ud800",
    "none": None,
    "number": 7,
    "missing": _MISSING,
    "zero": 0,
    "negative": -1,
    "ideographic-space": "\u3000",
    "blanks": " \t ",
    "delete": "\x7f",
    "line-separator": "\u2028",
    "carriage-return": "quality\r",
    "escape": "\x1b[0mquality",
    "next-line": "\x85",
    "text-then-nul": "lint\0",
    "multibyte-then-nul": "qualité\0",
}
# Names a check can have, unrelated to the one required: they must not disturb the page.
READABLE_NAMES = {
    "ascii": "lint",
    "accented": "qualité",
    "emoji": "\U0001f680",
    "words": "unit tests",
    "padded": "quality ",
    "other-case": "Quality",
    "longest": "x" * 256,
}


def _named(name, **fields):
    row = run(**fields)
    return _without(row, "name") if name is _MISSING else {**row, "name": name}


# One row with the given name among the rows of a page whose only quality run is the one with id 1 (suite 10).
LAYOUTS = {
    "newest-suite": lambda row: page(run(id=1), row(id=2, check_suite={"id": 20})),
    "older-suite": lambda row: page(row(id=1, check_suite={"id": 5}), run(id=2, check_suite={"id": 10})),
    "quality-suite": lambda row: page(run(id=1), row(id=2)),
    "first-row": lambda row: page(row(id=2, check_suite={"id": 20}), run(id=1)),
    "row-100": lambda row: page(
        *[run(id=n, name="lint", check_suite={"id": 100 + n}) for n in range(2, 100)],
        run(id=1),
        row(id=100, check_suite={"id": 300}),
    ),
}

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
    # a malformed row makes the whole page unusable, whatever its name, even when another row is a valid newest quality run
    "run-id-zero": page(run(id=0)), "run-id-negative": page(run(id=-7)), "run-id-missing": page(_without(run(), "id")),
    "other-run-id-zero": page(run(id=1), run(id=0, name="lint", check_suite={"id": 11})),
    "other-run-id-negative": page(run(id=1), run(id=-3, name="lint", check_suite={"id": 11})),
    "other-run-id-missing": page(run(id=1), _without(run(id=2, name="lint", check_suite={"id": 11}), "id")),
    "other-run-id-none": page(run(id=1), run(id=None, name="lint", check_suite={"id": 11})),
    "other-run-id-bool": page(run(id=1), run(id=True, name="lint", check_suite={"id": 11})),
    "other-run-id-duplicate": page(run(id=1), run(id=1, name="lint", check_suite={"id": 11})),
    "other-row-null": page(run(id=1), None, run(id=2, name="lint", check_suite={"id": 11}), total=3),
    "other-head-sha-another-commit": page(run(id=1), run(id=2, name="lint", check_suite={"id": 11}, head_sha=OTHER)),
    "other-head-sha-none": page(run(id=1), run(id=2, name="lint", check_suite={"id": 11}, head_sha=None)),
    "other-head-sha-missing": page(run(id=1), _without(run(id=2, name="lint", check_suite={"id": 11}), "head_sha")),
    "other-head-sha-multibyte": page(run(id=1), run(id=2, name="lint", check_suite={"id": 11}, head_sha="é" * 40)),
    "quality-head-sha-missing": page(_without(run(), "head_sha")),
    "older-suite-false-head-next-to-a-valid-newest": page(run(id=1, head_sha=OTHER), run(id=2, check_suite={"id": 20})),
    "newest-suite-first-and-older-false-head": page(run(id=2, check_suite={"id": 20}), run(id=1, head_sha=OTHER)),
    "older-suite-no-head-next-to-a-valid-newest": page(run(id=1, head_sha=None), run(id=2, check_suite={"id": 20})),
    **{f"name-{label}-alone": page(run(name=bad)) for label, bad in BAD_NAMES.items()},
    **{f"name-{label}-in-the-newest-suite": page(run(id=1), run(id=2, name=bad, check_suite={"id": 20}))
       for label, bad in BAD_NAMES.items()},
    **{f"name-{label}-in-an-older-suite": page(run(id=1, name=bad, check_suite={"id": 5}), run(id=2, check_suite={"id": 10}))
       for label, bad in BAD_NAMES.items()},
    **{f"name-{label}-on-another-row": page(run(id=1), run(id=2, name=bad, check_suite={"id": 10}), run(id=3, name="lint"))
       for label, bad in BAD_NAMES.items()},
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


@pytest.mark.parametrize("layout", LAYOUTS.values(), ids=list(LAYOUTS))
@pytest.mark.parametrize("name", UNREADABLE_NAMES.values(), ids=list(UNREADABLE_NAMES))
def test_one_unreadable_check_name_anywhere_makes_the_whole_page_no_quality(env, name, layout):
    _no_quality(env, layout(lambda **fields: _named(name, **fields)))


@pytest.mark.parametrize("layout", LAYOUTS.values(), ids=list(LAYOUTS))
@pytest.mark.parametrize("name", READABLE_NAMES.values(), ids=list(READABLE_NAMES))
def test_a_readable_unrelated_check_name_leaves_the_page_and_its_quality_run_alone(env, name, layout):
    env.hub.runs = layout(lambda **fields: _named(name, **fields))
    assert env.observe() == {
        "main": main_rec(quality="success"),
        "live": live_rec(),
        "served": served_rec(),
        "operation": None,
        "reasons": {"operation": NO_OP},
        "incomplete": True,
    }


def test_an_unreadable_name_is_judged_on_the_page_the_real_transport_reads_from_the_exchange(env):
    _no_quality(env, page(run(id=1), run(id=2, name="\u200b", check_suite={"id": 20})))
    assert env.made == [(("read_checks", REAL), {})]
    assert [(method, target) for method, target, *_ in env.hub.calls] == [
        ("POST", f"/app/installations/{gh.INSTALLATION_ID}/access_tokens"),
        ("GET", f"/repos/{REAL}/git/ref/heads/main"),
        ("GET", f"/repos/{REAL}/git/ref/heads/live"),
        ("GET", f"/repos/{REAL}/commits/{MERGE}/check-runs?filter=latest&check_name=quality&per_page=100"),
    ]


@pytest.mark.parametrize("answer, conclusion", [
    (page(run()), "success"), (page(run(check_suite={"id": None})), "success"), (page(run(check_suite={"id": 0})), "success"),
    (page(run(id=1, conclusion="failure"), run(id=2, check_suite={"id": 20})), "success"),
    (page(run(id=2, check_suite={"id": 20}), run(id=1, conclusion="failure")), "success"),
    (page(run(id=1), run(id=2, check_suite={"id": 20}, conclusion="failure")), "failure"),
    (page(run(id=1, check_suite={"id": 5}, conclusion="failure"), run(id=2, check_suite={"id": 30}),
          run(id=3, check_suite={"id": 20}, conclusion="failure")), "success"),
    (page(run(id=1), run(id=2, name="lint", check_suite={"id": 99}, conclusion="failure")), "success"),
    (page(*[run(id=n, name="lint", check_suite={"id": n}) for n in range(2, 101)], run()), "success"),
    (page(run(id=1), run(id=2, name="lint", check_suite={"id": 11}, conclusion="failure"),
          run(id=3, name="test", check_suite={"id": 12}, conclusion="cancelled"),
          run(id=4, name="build", check_suite={"id": 13}, status="in_progress", conclusion=None)), "success"),
    (page(run(id=1), run(id=2, name="qualité", check_suite={"id": 11}), run(id=3, name="\U0001f680 lint", check_suite={"id": 12})), "success"),
    (page(run(id=1), run(id=2, name="x" * 256, check_suite={"id": 11})), "success"),
    (page(run(id=1), run(id=2, name="quality ", check_suite={"id": 11}), run(id=3, name="Quality", check_suite={"id": 12})), "success"),
], ids=["single", "single-no-suite-id", "single-zero-suite-id", "newest-suite", "newest-suite-last", "newest-suite-failure",
        "newest-of-three", "other-names-ignored", "exactly-100", "other-checks-valid-and-failing",
        "multibyte-and-emoji-names-of-other-checks", "other-name-of-256-characters", "look-alike-names-are-other-checks"])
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


# ---- GitHub's answers reach the reader through the shared receiver: a defective message is refused whole ----
# These tests run the REAL receiver (gh._exchange, which the `env` fixture replaces with the Hub) over scripted raw bytes at the
# connection seam, so the reader's own reads (token, both refs, the check runs) are judged as they are made.

REAL_EXCHANGE = gh._exchange


def _message(body, code=200, status=None, fields=None):
    """One intact answer carrying `body`, with the changes that a case makes to its status line or its fields."""
    status = b"HTTP/1.1 %d OK\r\n" % code if status is None else status
    return status + (b"Content-Length: %d\r\n" % len(body) if fields is None else fields) + b"\r\n" + body


def _in_chunks(body, *, extension=b"", trailer=b"", fields=b"Transfer-Encoding: chunked\r\n", code=200):
    half = len(body) // 2
    data = b"".join(b"%x%s\r\n%s\r\n" % (len(piece), extension, piece) for piece in (body[:half], body[half:]))
    return b"HTTP/1.1 %d OK\r\n" % code + fields + b"\r\n" + data + b"0\r\n" + trailer + b"\r\n"


class GitHubWire:
    """GitHub as raw bytes: the answer to each of the four reads that the reader makes, by endpoint."""

    def __init__(self):
        self.requests, self.sockets, self.answers = [], 0, {}

    def answer(self, sent):
        line = sent.split(b"\r\n", 1)[0].decode()
        self.requests.append(line)
        slot = ("mint" if line.startswith("POST ") else "checks" if "/check-runs?" in line
                else "main" if "/git/ref/heads/main " in line else "live")
        if slot in self.answers:
            made = self.answers[slot]
            return made(sent) if callable(made) else made
        if slot == "mint":
            asked = json.loads(sent.partition(b"\r\n\r\n")[2])
            return _message(self.body("mint", asked["permissions"]), 201)
        return _message(self.body(slot))

    @staticmethod
    def body(slot, permissions=None):
        """The JSON bytes that GitHub answers for this endpoint."""
        value = {"mint": {"token": TOKEN, "permissions": permissions, "repositories": [{"full_name": REAL}]},
                 "main": {"ref": "refs/heads/main", "object": {"sha": MERGE, "type": "commit"}},
                 "live": {"ref": "refs/heads/live", "object": {"sha": OLD_LIVE, "type": "commit"}},
                 "checks": {"total_count": 1, "check_runs": [run()]}}[slot]
        return json.dumps(value).encode()


class _GitHubSocket:
    def __init__(self, hub):
        self.hub, self.sent = hub, b""

    def sendall(self, data):
        self.sent += data

    def makefile(self, *args, **kwargs):
        answer = self.hub.answer(self.sent)
        return (_Reset if isinstance(answer, Dies) else io.BytesIO)(bytes(answer))

    def close(self):
        pass


@pytest.fixture
def raw_hub(env, monkeypatch):
    """GitHubWire in the place of GitHub: the real receiver is back, the connection seam is the scripted wire, and no other
    way to a socket is open (a read around the transport would be recorded in env.touched)."""
    hub = GitHubWire()

    class Connection(http.client.HTTPConnection):
        def connect(self):
            hub.sockets += 1
            self.sock = _GitHubSocket(hub)

    def blocked(name):
        def refuse(*args, **kwargs):
            env.touched.append(name)
            raise AssertionError(name)
        return refuse

    monkeypatch.setattr(gh, "_exchange", REAL_EXCHANGE)
    monkeypatch.setattr(gh, "_connect", lambda: Connection("github.invalid", timeout=5))
    monkeypatch.setattr(socket, "create_connection", blocked("socket"))
    monkeypatch.setattr(socket.socket, "connect", blocked("socket"))
    return hub


def _routes(hub):
    """The request lines of one observe: method and path, without the query."""
    return [" ".join(line.split(" ")[:2]).split("?")[0] for line in hub.requests]


MINT_LINE = f"POST /app/installations/{gh.INSTALLATION_ID}/access_tokens"
MAIN_LINE, LIVE_LINE = f"GET /repos/{REAL}/git/ref/heads/main", f"GET /repos/{REAL}/git/ref/heads/live"
CHECKS_LINE = f"GET /repos/{REAL}/commits/{MERGE}/check-runs"
FULL = {"main": main_rec(), "live": live_rec(), "served": served_rec(), "operation": None, "reasons": {"operation": NO_OP}, "incomplete": True}


def test_intact_answers_over_the_real_receiver_give_the_receipt_of_the_stand_in_with_the_same_four_requests(env, raw_hub):
    assert env.observe() == FULL
    assert _routes(raw_hub) == [MINT_LINE, MAIN_LINE, LIVE_LINE, CHECKS_LINE] and raw_hub.sockets == 4
    assert (env.made, env.touched, env.wire.opened) == ([(("read_checks", REAL), {})], [], 2)
    assert f"filter=latest&check_name=quality&per_page=100 HTTP/1.1" in raw_hub.requests[3] and env.hub.calls == []


SLOTS = ["mint", "main", "live", "checks"]
ROUTES = {"mint": [MINT_LINE, MINT_LINE], "main": [MINT_LINE, MAIN_LINE, LIVE_LINE], "live": [MINT_LINE, MAIN_LINE, LIVE_LINE, CHECKS_LINE],
          "checks": [MINT_LINE, MAIN_LINE, LIVE_LINE, CHECKS_LINE]}


def _left(slot):
    """The receipt that a refused read of this endpoint leaves: what that read carried is gone, with its fixed reason."""
    if slot == "checks":
        return {**FULL, "main": main_rec(quality=None), "reasons": {"quality": "quality_unavailable", "operation": NO_OP}}
    if slot == "main":
        return {**FULL, "main": None, "live": live_rec(n=80), "served": served_rec(n=81), "reasons": {"main": "main_unavailable", "operation": NO_OP}}
    if slot == "live":
        return {**FULL, "live": None, "served": served_rec(n=81), "reasons": {"live": "live_unavailable", "operation": NO_OP}}
    return {**FULL, "main": None, "live": None, "served": served_rec(n=80),
            "reasons": {"main": "main_unavailable", "live": "live_unavailable", "operation": NO_OP}}


def _shape(hub, slots, build):
    """Answer each of `slots` with build(body, code), where body is the JSON that GitHub would answer there."""
    for slot in slots:
        def made(sent, slot=slot):
            asked = json.loads(sent.partition(b"\r\n\r\n")[2]) if slot == "mint" else {}
            return build(hub.body(slot, asked.get("permissions")), 201 if slot == "mint" else 200)
        hub.answers[slot] = made


LEGAL = {  # intact messages in each spelling that the old receiver and the strict one both read
    "plain": lambda body, code: _message(body, code),
    "empty-reason-phrase": lambda body, code: _message(body, status=b"HTTP/1.1 %d \r\n" % code),
    "http-1.0": lambda body, code: _message(body, status=b"HTTP/1.0 %d OK\r\n" % code),
    "length-name-in-lower-case": lambda body, code: _message(body, code, fields=b"content-length: %d\r\n" % len(body)),
    "length-name-in-upper-case": lambda body, code: _message(body, code, fields=b"CONTENT-LENGTH: %d\r\nCONTENT-TYPE: application/json\r\n" % len(body)),
    "other-fields-around-the-length": lambda body, code: _message(
        body, code, fields=b"Server: GitHub.com\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: %d\r\nX-Request-Id: 8A1B:2C3D\r\n" % len(body)),
    "blanks-around-the-length": lambda body, code: _message(body, code, fields=b"Content-Length:  %d \t\r\n" % len(body)),
    "chunked": lambda body, code: _in_chunks(body, code=code),
    "chunked-in-other-letter-case": lambda body, code: _in_chunks(body, code=code, fields=b"TRANSFER-ENCODING: Chunked\r\n"),
    "chunk-extension": lambda body, code: _in_chunks(body, extension=b";name=value", code=code),
    "chunk-trailer": lambda body, code: _in_chunks(body, trailer=b"X-Trailer: 1\r\n", code=code),
}

DEFECTS = {  # messages that http.client reads (all but the last two) and the strict receiver must refuse
    "status-with-a-sign": lambda body, code: _message(body, status=b"HTTP/1.1 +%d OK\r\n" % code),
    "status-with-an-underscore": lambda body, code: _message(body, status=b"HTTP/1.1 %d_%02d OK\r\n" % (code // 100, code % 100)),
    "bare-lf-line-ends": lambda body, code: _message(body, code).replace(b"\r\n", b"\n"),
    "bare-lf-after-one-field": lambda body, code: _message(body, code, fields=b"Server: GitHub.com\nContent-Length: %d\r\n" % len(body)),
    "space-in-a-field-name": lambda body, code: _message(body, code, fields=b"X Odd: 1\r\nContent-Length: %d\r\n" % len(body)),
    "space-before-the-colon": lambda body, code: _message(body, code, fields=b"Content-Length : %d\r\n" % len(body)),
    "folded-field-line": lambda body, code: _message(body, code, fields=b"Server: a\r\n b\r\nContent-Length: %d\r\n" % len(body)),
    "no-length-and-no-chunking": lambda body, code: _message(body, code, fields=b""),
    "length-minus-one": lambda body, code: _message(body, code, fields=b"Content-Length: -1\r\n"),
    "length-with-a-plus": lambda body, code: _message(body, code, fields=b"Content-Length: +%d\r\n" % len(body)),
    "length-with-an-underscore": lambda body, code: _message(body, code, fields=b"Content-Length: 0_%d\r\n" % len(body)),
    "two-different-lengths": lambda body, code: _message(body, code, fields=b"Content-Length: %d\r\nContent-Length: %d\r\n" % (len(body), len(body) + 1)),
    "two-equal-lengths": lambda body, code: _message(body, code, fields=b"Content-Length: %d\r\nContent-Length: %d\r\n" % (len(body), len(body))),
    "length-and-chunked-together": lambda body, code: _in_chunks(body, code=code, fields=b"Content-Length: %d\r\nTransfer-Encoding: chunked\r\n" % len(body)),
    "chunk-size-with-a-sign": lambda body, code: _in_chunks(body, code=code).replace(b"\r\n\r\n", b"\r\n\r\n+", 1),
    "chunk-trailer-that-is-no-field": lambda body, code: _in_chunks(body, trailer=b"not a field\r\n", code=code),
    "length-shorter-than-the-body": lambda body, code: _message(body, code, fields=b"Content-Length: %d\r\n" % (len(body) - 3)),
    "body-shorter-than-the-length": lambda body, code: _message(body, code, fields=b"Content-Length: %d\r\n" % (len(body) + 9)),
}

REPEATS = {  # per endpoint: a member of its answer, and that member after a key came twice with the last value the good one
    "mint": [(f'"token": "{TOKEN}"', f'"token": "ghs_Other0123456789", "token": "{TOKEN}"'),
             ('"checks": "read"', '"checks": "write", "checks": "read"')],
    "main": [('"ref": "refs/heads/main"', '"ref": "refs/heads/live", "ref": "refs/heads/main"'),
             (f'"sha": "{MERGE}"', f'"sha": "{OTHER}", "sha": "{MERGE}"'),
             (f'"sha": "{MERGE}"', f'"\\u0073ha": "{OTHER}", "sha": "{MERGE}"'),
             (f'"sha": "{MERGE}"', f'"sha": "{MERGE}", "sha": "{MERGE}"')],
    "live": [('"ref": "refs/heads/live"', '"ref": "refs/heads/main", "ref": "refs/heads/live"'),
             (f'"sha": "{OLD_LIVE}"', f'"sha": "{OTHER}", "sha": "{OLD_LIVE}"'),
             (f'"sha": "{OLD_LIVE}"', f'"sha": "{OLD_LIVE}", "\\u0073ha": "{OLD_LIVE}"')],
    "checks": [('"total_count": 1', '"total_count": 7, "total_count": 1'),
               ('"conclusion": "success"', '"conclusion": "failure", "conclusion": "success"'),
               ('"conclusion": "success"', '"\\u0063onclusion": "failure", "conclusion": "success"'),
               ('"conclusion": "success"', '"conclusion": "success", "conclusion": "success"')],
}


@pytest.mark.parametrize("slot", SLOTS)
@pytest.mark.parametrize("spelling", LEGAL, ids=list(LEGAL))
def test_a_legal_spelling_of_an_answer_is_read_like_any_other_on_each_of_the_four_reads(env, raw_hub, slot, spelling):
    _shape(raw_hub, [slot], LEGAL[spelling])
    assert env.observe() == FULL
    assert _routes(raw_hub) == [MINT_LINE, MAIN_LINE, LIVE_LINE, CHECKS_LINE] and env.touched == []


@pytest.mark.parametrize("slot", SLOTS)
@pytest.mark.parametrize("defect", DEFECTS, ids=list(DEFECTS))
def test_a_defective_message_is_refused_whole_and_costs_the_receipt_only_what_that_read_carried(env, raw_hub, slot, defect):
    _shape(raw_hub, [slot], DEFECTS[defect])
    assert env.observe() == _left(slot)
    assert _routes(raw_hub) == ROUTES[slot] and (env.made, env.touched, env.hub.calls) == ([(("read_checks", REAL), {})], [], [])


@pytest.mark.parametrize("slot, old, new", [(slot, old, new) for slot, pairs in REPEATS.items() for old, new in pairs],
                         ids=[f"{slot}{n}" for slot, pairs in REPEATS.items() for n in range(len(pairs))])
def test_a_json_key_that_comes_twice_at_any_depth_refuses_the_read_whatever_its_values(env, raw_hub, slot, old, new):
    def twice(body, code):
        assert old.encode() in body
        return _message(body.replace(old.encode(), new.encode(), 1), code)

    _shape(raw_hub, [slot], twice)
    assert env.observe() == _left(slot) and _routes(raw_hub) == ROUTES[slot]


class Dies(bytes):
    """Answer bytes after which the connection resets, where a stream would end."""


class _Reset(io.BytesIO):
    def readline(self, limit=-1):
        line = super().readline(limit)
        if not line.endswith(b"\n") and (limit < 0 or len(line) < limit):
            raise ConnectionResetError(LEAK)
        return line

    def read(self, size=-1):
        data = super().read(size)
        if size is None or size < 0 or len(data) < size:
            raise ConnectionResetError(LEAK)
        return data


CUTS = {  # the intact message of an endpoint, cut after some bytes, and then a reset in the place of the end of the stream
    "before-anything": lambda whole: b"",
    "inside-the-status-line": lambda whole: whole[:9],
    "after-the-status-line": lambda whole: whole[:whole.index(b"\r\n") + 2],
    "inside-a-field-line": lambda whole: whole[:whole.index(b"Content-Length") + 8],
    "after-the-head": lambda whole: whole[:whole.index(b"\r\n\r\n") + 4],
    "inside-the-body": lambda whole: whole[:-7],
}
TEXTS = {  # a member put in front of the answer's own: whether the read goes through
    "multibyte": ('"note": "héllo ✓ \U0001f600"'.encode(), True), "escaped-nul": (b'"note": "a\\u0000b"', True),
    "raw-nul": (b'"note": "a\x00b"', False), "invalid-utf8": (b'"note": "\xff"', False),
    "encoded-surrogate": (b'"note": "\xed\xa0\x80"', False),
}


@pytest.mark.parametrize("slot", SLOTS)
@pytest.mark.parametrize("cut", CUTS, ids=list(CUTS))
def test_a_read_that_raises_inside_the_message_refuses_the_read_and_leaks_nothing(env, raw_hub, slot, cut):
    _shape(raw_hub, [slot], lambda body, code: Dies(CUTS[cut](_message(body, code))))
    assert env.observe() == _left(slot) and _routes(raw_hub) == ROUTES[slot]


@pytest.mark.parametrize("slot", SLOTS)
@pytest.mark.parametrize("text", TEXTS, ids=list(TEXTS))
def test_multibyte_and_nul_text_in_an_answer_is_judged_as_json_text(env, raw_hub, slot, text):
    member, accepted = TEXTS[text]
    _shape(raw_hub, [slot], lambda body, code: _message(body.replace(b"{", b"{" + member + b", ", 1), code))
    assert env.observe() == (FULL if accepted else _left(slot))


def test_a_defective_token_answer_is_asked_again_for_the_second_ref_and_leaves_no_quality_read(env, raw_hub):
    _shape(raw_hub, SLOTS, DEFECTS["status-with-a-sign"])
    result = env.observe()
    assert (result["main"], result["live"], result["served"]) == (None, None, served_rec(n=80))
    assert result["reasons"] == {"main": "main_unavailable", "live": "live_unavailable", "operation": NO_OP}
    assert _routes(raw_hub) == ROUTES["mint"]


# ---- A ref's answer must name the ref that was asked and say that its object is a commit before its sha is taken ----

OTHER_BRANCH = {"main": "live", "live": "main"}
BRANCH_SHA = {"main": MERGE, "live": OLD_LIVE}
UNBOUND = {  # 200 answers with a valid sha that bind it neither to the asked ref nor to a commit
    "the-other-branch": lambda b: ref_body(b, ref=f"refs/heads/{OTHER_BRANCH[b]}"),
    "the-other-branchs-whole-answer": lambda b: ref_body(OTHER_BRANCH[b], BRANCH_SHA[OTHER_BRANCH[b]]),
    "branch-in-upper-case": lambda b: ref_body(b, ref=f"refs/heads/{b.upper()}"),
    "branch-in-title-case": lambda b: ref_body(b, ref=f"refs/heads/{b.title()}"),
    "last-letter-in-upper-case": lambda b: ref_body(b, ref=f"refs/heads/{b[:-1]}{b[-1].upper()}"),
    "prefix-in-upper-case": lambda b: ref_body(b, ref=f"REFS/HEADS/{b}"),
    "a-tag": lambda b: ref_body(b, ref=f"refs/tags/{b}"),
    "a-remote-branch": lambda b: ref_body(b, ref=f"refs/remotes/origin/{b}"),
    "the-bare-name": lambda b: ref_body(b, ref=b),
    "without-the-refs-prefix": lambda b: ref_body(b, ref=f"heads/{b}"),
    "a-longer-name": lambda b: ref_body(b, ref=f"refs/heads/{b}2"),
    "a-name-under-a-prefix": lambda b: ref_body(b, ref=f"refs/heads/feature/{b}"),
    "a-slash-after-the-name": lambda b: ref_body(b, ref=f"refs/heads/{b}/"),
    "a-blank-before": lambda b: ref_body(b, ref=f" refs/heads/{b}"),
    "a-blank-after": lambda b: ref_body(b, ref=f"refs/heads/{b} "),
    "a-newline-after": lambda b: ref_body(b, ref=f"refs/heads/{b}\n"),
    "a-nul-after": lambda b: ref_body(b, ref=f"refs/heads/{b}\0"),
    "a-multibyte-letter": lambda b: ref_body(b, ref=f"refs/heads/{b[0]}é{b[2:]}"),
    "a-fullwidth-letter": lambda b: ref_body(b, ref=f"refs/heads/{b[:-1]}{chr(ord(b[-1]) + 0xFEE0)}"),
    "a-ref-past-the-size-limit": lambda b: ref_body(b, ref=f"refs/heads/{b}" + "x" * 300),
    "the-token-in-the-ref": lambda b: ref_body(b, ref=f"refs/heads/{b}{TOKEN}"),
    "no-ref": lambda b: {"object": ref_body(b)["object"]},
    "null-ref": lambda b: ref_body(b, ref=None),
    "zero-ref": lambda b: ref_body(b, ref=0),
    "number-ref": lambda b: ref_body(b, ref=7),
    "list-ref": lambda b: ref_body(b, ref=[f"refs/heads/{b}"]),
    "map-ref": lambda b: ref_body(b, ref={"ref": f"refs/heads/{b}"}),
    "empty-ref": lambda b: ref_body(b, ref=""),
    "a-tag-object": lambda b: ref_body(b, type="tag"),
    "a-tree-object": lambda b: ref_body(b, type="tree"),
    "a-blob-object": lambda b: ref_body(b, type="blob"),
    "type-in-title-case": lambda b: ref_body(b, type="Commit"),
    "type-in-upper-case": lambda b: ref_body(b, type="COMMIT"),
    "type-with-a-blank-before": lambda b: ref_body(b, type=" commit"),
    "type-with-a-blank-after": lambda b: ref_body(b, type="commit "),
    "type-with-a-newline-after": lambda b: ref_body(b, type="commit\n"),
    "type-with-a-nul-after": lambda b: ref_body(b, type="commit\0"),
    "type-in-the-plural": lambda b: ref_body(b, type="commits"),
    "type-with-a-multibyte-letter": lambda b: ref_body(b, type="cömmit"),
    "type-past-the-size-limit": lambda b: ref_body(b, type="commit" + " " * 300),
    "no-type": lambda b: {"ref": f"refs/heads/{b}", "object": {"sha": MERGE}},
    "null-type": lambda b: ref_body(b, type=None),
    "negative-type": lambda b: ref_body(b, type=-1),
    "number-type": lambda b: ref_body(b, type=1),
    "list-type": lambda b: ref_body(b, type=["commit"]),
    "map-type": lambda b: ref_body(b, type={"type": "commit"}),
    "empty-type": lambda b: ref_body(b, type=""),
    "the-other-branch-and-a-tag-object": lambda b: ref_body(b, ref=f"refs/heads/{OTHER_BRANCH[b]}", type="tag"),
    "neither-ref-nor-type": lambda b: {"object": {"sha": MERGE}},
}
BOUND = {  # answers that name the asked ref and a commit, with whatever else GitHub puts around those two members
    "plain": lambda b, sha: ref_body(b, sha),
    "members-around": lambda b, sha: {"node_id": "MDM6UmVm", "url": f"https://api.github.com/repos/{REAL}/git/refs/heads/{b}",
                                      **ref_body(b, sha), "extra": {"a": [1, None]}},
    "members-in-the-object": lambda b, sha: {"ref": f"refs/heads/{b}", "object": {"url": "https://api.github.com/x", "type": "commit", "sha": sha, "extra": 1}},
    "object-before-ref": lambda b, sha: {"object": {"type": "commit", "sha": sha}, "ref": f"refs/heads/{b}"},
}
RAW_BOUND = {  # the same, as the bytes of JSON in other spellings
    "pretty-printed": lambda b, sha: json.dumps(ref_body(b, sha), indent=4).encode(),
    "escaped-slashes": lambda b, sha: json.dumps(ref_body(b, sha)).replace("/", "\\/").encode(),
    "escaped-letters-in-a-value": lambda b, sha: json.dumps(ref_body(b, sha)).replace('"commit"', '"comm\\u0069t"').encode(),
    "escaped-letters-in-a-name": lambda b, sha: json.dumps(ref_body(b, sha)).replace('"type"', '"\\u0074ype"').replace('"ref"', '"r\\u0065f"').encode(),
}
RAW_UNBOUND = {  # an escape in the JSON that decodes to another ref than the one asked
    "an-escaped-upper-case-letter": lambda b, sha: json.dumps(ref_body(b, sha)).replace(f'/{b}"', f'/{b[:-1]}\\u00{ord(b[-1].upper()):02x}"').encode(),
    "an-escaped-nul": lambda b, sha: json.dumps(ref_body(b, sha)).replace(f'/{b}"', f'/{b}\\u0000"').encode(),
}


@pytest.mark.parametrize("branch", ["main", "live"])
@pytest.mark.parametrize("name", UNBOUND, ids=list(UNBOUND))
def test_a_ref_answer_that_does_not_bind_its_sha_to_the_asked_ref_and_a_commit_leaves_that_record_none_and_keeps_the_others(env, branch, name):
    env.hub.refs[branch] = (200, UNBOUND[name](branch), False)
    _only_that_ref_is_unavailable(env, branch)


@pytest.mark.parametrize("branch", ["main", "live"])
@pytest.mark.parametrize("name", BOUND, ids=list(BOUND))
def test_a_ref_answer_that_names_the_asked_ref_and_a_commit_is_read_whatever_else_it_carries(env, branch, name):
    env.hub.refs[branch] = (200, BOUND[name](branch, BRANCH_SHA[branch]), False)
    assert env.observe() == FULL and len(env.hub.gets) == 3 and env.wire.opened == 2


@pytest.mark.parametrize("main, live", [("the-other-branchs-whole-answer", "the-other-branchs-whole-answer"),
                                        ("the-other-branch", "a-tag-object"), ("neither-ref-nor-type", "no-ref")])
def test_when_neither_ref_binds_both_are_unavailable_the_marker_is_read_and_no_check_run_is_asked(env, main, live):
    env.hub.refs.update(main=(200, UNBOUND[main]("main"), False), live=(200, UNBOUND[live]("live"), False))
    result = env.observe()
    assert (result["main"], result["live"], result["served"]) == (None, None, served_rec(n=80))
    assert result["reasons"] == {"main": "main_unavailable", "live": "live_unavailable", "operation": NO_OP}
    assert len(env.hub.gets) == 2 and env.wire.opened == 2


@pytest.mark.parametrize("slot", ["main", "live"])
@pytest.mark.parametrize("name", UNBOUND, ids=list(UNBOUND))
def test_an_unbound_ref_answer_over_the_real_receiver_refuses_that_ref_alone_with_the_same_requests(env, raw_hub, slot, name):
    raw_hub.answers[slot] = _message(json.dumps(UNBOUND[name](slot)).encode())
    assert env.observe() == _left(slot)
    assert _routes(raw_hub) == ROUTES[slot] and (env.made, env.touched, env.hub.calls) == ([(("read_checks", REAL), {})], [], [])


@pytest.mark.parametrize("slot", ["main", "live"])
@pytest.mark.parametrize("name", RAW_UNBOUND, ids=list(RAW_UNBOUND))
def test_an_escape_that_decodes_to_another_ref_is_judged_after_decoding(env, raw_hub, slot, name):
    made = RAW_UNBOUND[name](slot, BRANCH_SHA[slot])
    assert made != json.dumps(ref_body(slot, BRANCH_SHA[slot])).encode()
    raw_hub.answers[slot] = _message(made)
    assert env.observe() == _left(slot) and _routes(raw_hub) == ROUTES[slot]


@pytest.mark.parametrize("slot", ["main", "live"])
@pytest.mark.parametrize("name", [*BOUND, *RAW_BOUND], ids=[*BOUND, *RAW_BOUND])
def test_a_bound_ref_answer_over_the_real_receiver_is_read_in_any_spelling_with_the_same_requests(env, raw_hub, slot, name):
    made = {**BOUND, **RAW_BOUND}[name](slot, BRANCH_SHA[slot])
    raw_hub.answers[slot] = _message(made if isinstance(made, bytes) else json.dumps(made).encode())
    assert env.observe() == FULL
    assert _routes(raw_hub) == [MINT_LINE, MAIN_LINE, LIVE_LINE, CHECKS_LINE] and (env.made, env.touched) == ([(("read_checks", REAL), {})], [])


# ---- The declared representation of a GitHub answer is judged before its JSON is read: a body in a coding nobody asked for is no evidence ----
# Every request says Accept-Encoding: identity. The shared receiver refuses a 2xx answer that declares another coding, or says it in a way
# that is not one identity token, as the reader refuses a coded marker: its bytes may well be JSON, and that is not enough. Only the record
# that the read carried is gone, with its fixed reason; the other reads, the requests and the token's permissions are those of an intact answer.

GITHUB_FRAMINGS = {
    "length": lambda body, code, fields: _message(body, code, fields=fields + b"Content-Length: %d\r\n" % len(body)),
    "chunked": lambda body, code, fields: _in_chunks(body, code=code, fields=fields + b"Transfer-Encoding: chunked\r\n")}
DECLARED = {  # the Content-Encoding fields of an answer that is not read
    "gzip": b"Content-Encoding: gzip\r\n", "brotli": b"Content-Encoding: br\r\n", "deflate": b"Content-Encoding: deflate\r\n",
    "upper-case-gzip": b"Content-Encoding: GZIP\r\n", "lower-case-name": b"content-encoding: gzip\r\n", "wildcard": b"Content-Encoding: *\r\n",
    "empty": b"Content-Encoding:\r\n", "blanks-only": b"Content-Encoding: \t \r\n", "identity-then-gzip": b"Content-Encoding: identity, gzip\r\n",
    "two-identities": b"Content-Encoding: identity, identity\r\n", "with-a-parameter": b"Content-Encoding: identity;q=1\r\n",
    "longer-token": b"Content-Encoding: identityx\r\n", "multibyte-text": "Content-Encoding: identité\r\n".encode(),
    "latin-1-letter": b"Content-Encoding: identit\xe9\r\n", "identity-in-two-fields": b"Content-Encoding: identity\r\nContent-Encoding: identity\r\n",
    "identity-and-gzip-in-two-fields": b"Content-Encoding: identity\r\nContent-Encoding: gzip\r\n",
    "gzip-in-two-fields": b"Content-Encoding: gzip\r\nContent-Encoding: gzip\r\n", "a-nul-in-the-value": b"Content-Encoding: identity\x00\r\n"}
READ_AS_IDENTITY = {  # the Content-Encoding fields of an answer that is read like any other
    "no-field": b"", "identity": b"Content-Encoding: identity\r\n", "upper-case": b"Content-Encoding: IDENTITY\r\n",
    "capitalized": b"Content-Encoding: Identity\r\n", "mixed-case": b"Content-Encoding: iDeNtItY\r\n",
    "blanks-around": b"Content-Encoding:   identity \t \r\n", "tabs-around": b"Content-Encoding:\tidentity\t\r\n",
    "no-blank-after-the-colon": b"Content-Encoding:identity\r\n", "lower-case-name": b"content-encoding: identity\r\n",
    "upper-case-name": b"CONTENT-ENCODING: identity\r\n",
    "among-other-fields": b"Server: GitHub.com\r\nContent-Encoding: identity\r\nX-Request-Id: 8A1B:2C3D\r\n",
    "other-fields-that-name-a-coding": b"Vary: Accept-Encoding\r\nX-Content-Encoding: gzip\r\nContent-Language: en\r\n"}


def _declared_in(framing, fields):
    """The answer of an endpoint carrying `fields` among its head, framed as the case says."""
    return lambda body, code: GITHUB_FRAMINGS[framing](body, code, fields)


@pytest.mark.parametrize("slot", SLOTS)
@pytest.mark.parametrize("framing", GITHUB_FRAMINGS)
@pytest.mark.parametrize("fields", DECLARED.values(), ids=list(DECLARED))
def test_an_answer_in_a_coding_that_was_not_asked_for_is_refused_whole_and_costs_the_receipt_only_what_that_read_carried(env, raw_hub, slot, framing, fields):
    _shape(raw_hub, [slot], _declared_in(framing, fields))
    assert env.observe() == _left(slot)
    assert _routes(raw_hub) == ROUTES[slot] and raw_hub.sockets == len(ROUTES[slot])
    assert (env.made, env.touched, env.hub.calls) == ([(("read_checks", REAL), {})], [], [])


@pytest.mark.parametrize("framing", GITHUB_FRAMINGS)
def test_a_coded_main_ref_read_leaves_main_none_with_its_reason_and_the_live_ref_and_the_marker_as_they_were(env, raw_hub, framing):
    _shape(raw_hub, ["main"], _declared_in(framing, DECLARED["gzip"]))
    result = closed(env.observe())
    assert result["main"] is None and result["reasons"] == {"main": "main_unavailable", "operation": NO_OP}
    assert result["live"] == live_rec(n=80) and result["served"] == served_rec(n=81)
    assert _routes(raw_hub) == [MINT_LINE, MAIN_LINE, LIVE_LINE] and env.made == [(("read_checks", REAL), {})]


@pytest.mark.parametrize("framing", GITHUB_FRAMINGS)
def test_a_coded_live_ref_read_leaves_live_none_with_its_reason_and_the_main_ref_and_the_marker_as_they_were(env, raw_hub, framing):
    _shape(raw_hub, ["live"], _declared_in(framing, DECLARED["gzip"]))
    result = closed(env.observe())
    assert result["live"] is None and result["reasons"] == {"live": "live_unavailable", "operation": NO_OP}
    assert result["main"] == main_rec() and result["served"] == served_rec(n=81)
    assert _routes(raw_hub) == [MINT_LINE, MAIN_LINE, LIVE_LINE, CHECKS_LINE] and env.made == [(("read_checks", REAL), {})]


@pytest.mark.parametrize("framing", GITHUB_FRAMINGS)
def test_a_coded_check_runs_read_keeps_the_main_ref_with_no_quality_and_its_reason(env, raw_hub, framing):
    _shape(raw_hub, ["checks"], _declared_in(framing, DECLARED["gzip"]))
    result = closed(env.observe())
    assert result["main"] == main_rec(quality=None) and result["reasons"] == {"quality": "quality_unavailable", "operation": NO_OP}
    assert result["live"] == live_rec() and result["served"] == served_rec()
    assert _routes(raw_hub) == [MINT_LINE, MAIN_LINE, LIVE_LINE, CHECKS_LINE] and env.made == [(("read_checks", REAL), {})]


def test_a_coded_token_answer_is_asked_again_for_the_second_ref_and_leaves_no_quality_read(env, raw_hub):
    _shape(raw_hub, SLOTS, _declared_in("length", DECLARED["gzip"]))
    result = closed(env.observe())
    assert (result["main"], result["live"], result["served"]) == (None, None, served_rec(n=80))
    assert result["reasons"] == {"main": "main_unavailable", "live": "live_unavailable", "operation": NO_OP}
    assert _routes(raw_hub) == ROUTES["mint"]


@pytest.mark.parametrize("slot", SLOTS)
@pytest.mark.parametrize("framing", GITHUB_FRAMINGS)
@pytest.mark.parametrize("fields", READ_AS_IDENTITY.values(), ids=list(READ_AS_IDENTITY))
def test_an_answer_that_declares_no_coding_or_exactly_one_identity_is_read_like_any_other_on_each_of_the_four_reads(env, raw_hub, slot, framing, fields):
    _shape(raw_hub, [slot], _declared_in(framing, fields))
    assert env.observe() == FULL
    assert _routes(raw_hub) == [MINT_LINE, MAIN_LINE, LIVE_LINE, CHECKS_LINE] and raw_hub.sockets == 4
    assert (env.made, env.touched, env.hub.calls) == ([(("read_checks", REAL), {})], [], [])


@pytest.mark.parametrize("slot", SLOTS)
def test_a_coded_answer_that_the_connection_cuts_inside_its_body_refuses_the_read_and_leaks_nothing(env, raw_hub, slot):
    _shape(raw_hub, [slot], lambda body, code: Dies(_declared_in("length", DECLARED["gzip"])(body, code)[:-7]))
    assert env.observe() == _left(slot) and _routes(raw_hub) == ROUTES[slot]
