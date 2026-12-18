"""GitHub App transport for delivery: allowlist, narrowed tokens, leased push, no token egress.

Tests 15 to 17 of the delivery plan's section 8, the card's socket and token-request tests, and
the review's regressions. A local stand-in plays GitHub (the pattern of
test_kanban_pr_acceptance.py) and every key is a throwaway generated here.
"""
import base64
import gzip
import http.client
import importlib
import io
import json
import logging
import os
import re
import shutil
import socket
import ssl
import subprocess
import tempfile
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

REPO = "mtbitcr/hermes-agent"
SIBLING = "mtbitcr/raphael-workspace"
APP_ID = "4485539"
INSTALLATION = 151217494
TOKEN = "ghs_" + "Zq81Lw0Xp3Tn" * 3  # what the stand-in mints, then echoes in bodies, headers and errors
STRAY = "ghs_" + "Vb27Kc5Hd9Rm" * 3  # an unrelated token-shaped value inside a projected field
BASIC = base64.b64encode(f"x-access-token:{TOKEN}".encode()).decode()  # the token as git's Basic header carries it
DUMMY = "ghs_" + "Nf64Jt8Yw2Qs" * 3  # a credential of the controls' own, so a control never plants TOKEN anywhere
DUMMY_BASIC = base64.b64encode(f"x-access-token:{DUMMY}".encode()).decode()
HEAD = "a" * 40
BASE = "b" * 40
NESTED = b"[" * 100000 + b"]" * 100000  # a JSON body nested deeper than any parser recurses
SAMPLE = {"repo": REPO, "number": "7", "sha": HEAD, "id": "9", "head_sha": HEAD, "installation": str(INSTALLATION),
          "branch": "card-1"}
SECTION_4_PERMISSIONS = {"contents", "pull_requests", "checks", "actions"}
BOOTSTRAP_PERMISSIONS = SECTION_4_PERMISSIONS | {"workflows"}  # the first commit's step alone may name workflows (D2)
ADMIN_CALLS = [
    ("GET", f"/repos/{REPO}/branches/main/protection"),
    ("PUT", f"/repos/{REPO}/branches/main/protection"),
    ("DELETE", f"/repos/{REPO}/branches/main/protection"),
    ("POST", f"/repos/{REPO}/branches/main/protection/enforce_admins"),
    ("GET", f"/repos/{REPO}/rules/branches/main"),
    ("POST", f"/repos/{REPO}/rulesets"),
    ("PATCH", f"/repos/{REPO}"),
    ("DELETE", f"/repos/{REPO}"),
    ("POST", f"/repos/{REPO}/hooks"),
    ("PUT", f"/repos/{REPO}/collaborators/someone"),
    ("POST", f"/repos/{REPO}/keys"),
    ("PUT", f"/repos/{REPO}/actions/permissions"),
    ("DELETE", f"/app/installations/{INSTALLATION}"),
    ("POST", f"/app/installations/{INSTALLATION}/access_tokens"),
    ("PUT", f"/user/installations/{INSTALLATION}/repositories/1"),
    ("POST", "/graphql"),
]
_RUN = subprocess.run
_MKDTEMP = tempfile.mkdtemp


def _module():
    """Import inside each test, so a missing module fails that test rather than the whole file."""
    return importlib.import_module("hermes_cli.kanban_delivery_github")


def _transport_module(monkeypatch, github):
    """The module with its one connection seam pointed at the local stand-in."""
    mod = _module()
    port = github["port"]
    monkeypatch.setattr(mod, "_connect", lambda: http.client.HTTPConnection("127.0.0.1", port, timeout=10))
    return mod


def _new_key():
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


def _pem(key):
    return key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                             serialization.NoEncryption())


def _git(*args, cwd=None):
    return _RUN(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def _repositories(tmp_path):
    """A card repository with three chained commits, and an empty bare remote laid out like GitHub."""
    work = tmp_path / "work"
    _git("init", "-q", "-b", "main", str(work))
    commits = []
    for n in range(3):
        _git("-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false",
             "commit", "-q", "--allow-empty", "-m", f"c{n}", cwd=work)
        commits.append(_git("rev-parse", "HEAD", cwd=work))
    remotes = tmp_path / "remotes"
    bare = remotes / "mtbitcr" / "hermes-agent.git"
    _git("init", "-q", "--bare", str(bare))
    return work, bare, remotes.as_uri(), commits


def _owner_app_origin(tmp_path):
    """The owner app repository with one commit on a bare remote laid out like GitHub, and an empty bare copy to
    fetch it into: what the release_source step's one operation, the exact fetch of that commit, needs."""
    work = tmp_path / "owner-app"
    _git("init", "-q", "-b", "main", str(work))
    _git("-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false",
         "commit", "-q", "--allow-empty", "-m", "owner app", cwd=work)
    remotes, copy = tmp_path / "owner-app-remotes", tmp_path / "owner-app-copy.git"
    bare = remotes / "mtbitcr" / "raphael-workspace.git"
    for repository in (bare, copy):
        _git("init", "-q", "--bare", str(repository))
    _git("push", "-q", str(bare), "main", cwd=work)
    return remotes.as_uri(), copy, _git("rev-parse", "HEAD", cwd=work)


def _remote_head(bare, branch):
    return _RUN(["git", "--git-dir", str(bare), "rev-parse", "--verify", "-q", f"refs/heads/{branch}"],
                capture_output=True, text=True).stdout.strip()


def _remote_refs(bare):
    """Every ref the bare remote holds, read back from the remote itself rather than from output."""
    listed = _RUN(["git", "--git-dir", str(bare), "for-each-ref", "--format=%(refname)"],
                  capture_output=True, text=True).stdout.split()
    return sorted(listed)


def _apply_git_config(monkeypatch, scope, work, tmp_path, settings):
    """Put *settings* where the named git configuration scope reads them: the card repository's own
    config, the global file, or the system file. git writes each file, so the section quoting is
    exactly what git reads back."""
    if scope == "repository":
        for key, value in settings:
            _git("config", key, value, cwd=work)
        return
    path = tmp_path / f"{scope}.gitconfig"
    for key, value in settings:
        _git("config", "--file", str(path), key, value)
    if scope == "system":
        monkeypatch.delenv("GIT_CONFIG_NOSYSTEM", raising=False)
        monkeypatch.setenv("GIT_CONFIG_SYSTEM", str(path))
    else:
        monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(path))


def _record_git(monkeypatch):
    """Every subprocess the module starts, with its argv and environment, still really run."""
    calls = []

    def run(argv, *args, **kwargs):
        calls.append((list(argv), dict(kwargs.get("env") or os.environ)))
        return _RUN(argv, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", run)
    return calls


def _record_mkdtemp(monkeypatch):
    """Every directory tempfile.mkdtemp makes from here on, the push's private one included."""
    made = []

    def mkdtemp(*args, **kwargs):
        made.append(Path(_MKDTEMP(*args, **kwargs)))
        return str(made[-1])

    monkeypatch.setattr(tempfile, "mkdtemp", mkdtemp)
    return made


def _answer_pushes(monkeypatch, github, answer, inspect):
    """Every subprocess the module starts, with its argv, its environment and the number of token
    requests the stand-in GitHub had seen when it started. Local git runs for real. A push is never
    run: *inspect* sees it as it would start, and *answer* comes back as its porcelain output with
    status 0, so nothing reaches the network."""
    calls = []

    def run(argv, *args, **kwargs):
        env = dict(kwargs.get("env") or os.environ)
        calls.append((list(argv), env, len(github["token_requests"])))
        if "push" not in argv and not [a for a in argv if "github.com" in a]:
            return _RUN(argv, *args, **kwargs)
        inspect(list(argv), env)
        return subprocess.CompletedProcess(argv, 0, stdout=answer, stderr=b"")

    monkeypatch.setattr(subprocess, "run", run)
    return calls


def _subcommand(argv):
    """The git command *argv* runs: its first word after git's own options and their values."""
    words = iter(argv[1:])
    for word in words:
        if word in ("-c", "-C", "--git-dir"):
            next(words, None)
        elif not word.startswith("-"):
            return word
    return None


def _carries(argv, env):
    """Whether a git call holds the credential anywhere, in its argv or its environment."""
    return any(secret in text for secret in (TOKEN, BASIC) for text in (*argv, *env.values()))


def _capture_all_logs(caplog):
    caplog.set_level(logging.DEBUG)
    for name in list(logging.root.manager.loggerDict):
        caplog.set_level(logging.DEBUG, logger=name)


def _log_text(caplog):
    return "\n".join(f"{r.name} {r.getMessage()} {r.args!r} {r.exc_text or ''}" for r in caplog.records)


def _error_text(exc):
    parts, seen = [], set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        parts += [repr(exc), str(exc), repr(exc.args), repr(getattr(exc, "__dict__", {}))]
        parts += traceback.format_exception(type(exc), exc, exc.__traceback__)
        exc = exc.__cause__ or exc.__context__
    return "\n".join(parts)


def _files_text(root):
    return {p: p.read_bytes().decode("utf-8", "replace") for p in root.rglob("*") if p.is_file()}


def _template_regex(template):
    pattern = re.escape(template).replace(re.escape("{repo}"), re.escape(REPO))
    return re.compile(re.sub(r"\\\{\w+\\\}", "[^/?]+", pattern))


def _block_sockets(monkeypatch):
    opened = []

    def no_socket(*args, **kwargs):
        opened.append(args)
        pytest.fail("a socket was created")

    monkeypatch.setattr(socket, "socket", no_socket)
    monkeypatch.setattr(socket, "create_connection", no_socket)
    return opened


class _MemorySocket:
    """Takes a token request and answers it from memory, granting what was asked for."""

    def __init__(self):
        self.sent = b""

    def sendall(self, data):
        self.sent += data

    def makefile(self, mode):
        asked = json.loads(self.sent.partition(b"\r\n\r\n")[2])
        body = json.dumps({"token": TOKEN, "permissions": asked["permissions"],
                           "repositories": [{"full_name": f"mtbitcr/{n}"} for n in asked["repositories"]]}).encode()
        return io.BytesIO(b"HTTP/1.1 201 Created\r\nContent-Length: %d\r\n\r\n%s" % (len(body), body))

    def close(self):
        pass


class _MemoryConnection(http.client.HTTPConnection):
    """A connection that opens no socket."""

    def connect(self):
        self.sock = _MemorySocket()


@pytest.fixture
def github(tmp_path):
    key = _new_key()
    key_file = tmp_path / "keys" / "app.pem"
    key_file.parent.mkdir()
    key_file.write_bytes(_pem(key))
    state = {"public": key.public_key(), "key_file": key_file, "jwts": [], "rejected_jwts": 0,
             "token_requests": [], "calls": [], "token_reply": "minted", "merges": [], "nested": None}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self._route("GET")

        def do_POST(self):
            self._route("POST")

        def do_PATCH(self):
            self._route("PATCH")

        def do_PUT(self):
            self._route("PUT")

        def _reply(self, status, value=None, extra=(), raw=None, cut=0):
            data = raw if raw is not None else b"" if value is None else json.dumps(value).encode()
            self.send_response(status)
            self.send_header("X-Echo", TOKEN)
            for name, val in extra:
                self.send_header(name, val)
            self.send_header("Content-Length", str(len(data) + cut))  # cut: the connection drops mid-body
            self.end_headers()
            self.wfile.write(data)

        def _mint(self, auth, body):
            app_jwt = auth.removeprefix("Bearer ")
            try:
                claims = jwt.decode(app_jwt, state["public"], algorithms=["RS256"], issuer=APP_ID,
                                    options={"require": ["exp", "iat", "iss"]})
            except jwt.PyJWTError:
                state["rejected_jwts"] += 1
                return self._reply(401, {"message": f"A JSON web token could not be decoded {TOKEN}"})
            if claims["exp"] - time.time() > 600:
                state["rejected_jwts"] += 1
                return self._reply(401, {"message": "Expiration time too far in the future"})
            state["jwts"].append(app_jwt)
            state["token_requests"].append(body)
            if state["token_reply"] == "refused":
                return self._reply(422, {"message": f"Permission denied for {TOKEN}", "token": TOKEN})
            return self._reply(201, {
                "token": TOKEN, "expires_at": "2026-10-03T12:00:00Z", "permissions": body["permissions"],
                "repository_selection": "selected",
                "repositories": [{"name": n, "full_name": f"mtbitcr/{n}"} for n in body["repositories"]]},
                cut=64 if state["token_reply"] == "truncated" else 0)

        def _route(self, method):
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length)) if length else None
            auth = self.headers.get("Authorization", "")
            if method == "POST" and self.path == f"/app/installations/{INSTALLATION}/access_tokens":
                return self._mint(auth, body)
            state["calls"].append((method, self.path))
            path = self.path.split("?")[0]
            if auth != f"Bearer {TOKEN}":
                return self._reply(401, {"message": f"Bad credentials {TOKEN}"})
            if state["nested"]:  # every call answered with this status and a body nested too deep to parse
                return self._reply(state["nested"], raw=NESTED)
            if method == "GET" and path.endswith("/pulls/7"):
                return self._reply(200, {
                    "number": 7, "state": "open", "title": TOKEN, "body": TOKEN, "token": TOKEN,
                    "head": {"sha": HEAD, "ref": TOKEN, "label": TOKEN},
                    "base": {"sha": BASE, "ref": STRAY}, "mergeable_state": "clean", "merge_commit_sha": BASIC})
            if method == "GET" and path.endswith("/pulls/8"):
                return self._reply(200, raw=f"<html>Bad gateway {TOKEN}</html>".encode())
            if method == "PATCH" and path.endswith("/pulls/7"):
                return self._reply(405, {"message": f"Pull Request is not mergeable {TOKEN}",
                                         "documentation_url": f"https://docs.example/{TOKEN}"})
            if method == "GET" and path.endswith("/annotations"):
                return self._reply(200, [
                    {"path": ".github", "annotation_level": "failure", "title": "Failed test",
                     "message": "tests/a.py::test_one", "raw_details": TOKEN, "blob_href": f"https://x.example/{TOKEN}"},
                    {"path": ".github", "annotation_level": "notice", "title": f"Failed test {STRAY}",
                     "message": f"count 1 {TOKEN}", "start_line": 1}])
            if path.endswith("/logs"):
                return self._reply(302, None, [("Location", f"https://storage.example/log?sig={TOKEN}")])
            if method == "GET" and path.endswith("/reviews"):  # Link: a next page (7), the last (8), none (9), cut (10)
                url = f"<https://api.github.com/repositories/1/pulls/7/reviews?page=3&t={TOKEN}>"
                link = {"7": f'{url}; rel="next", {url}; rel="last"', "8": f'{url}; rel="prev", {url}; rel="first"',
                        "10": f'{url[:-1]}; rel="next"'}.get(path.split("/")[-2])
                return self._reply(200, [{"id": 1, "state": "APPROVED", "commit_id": HEAD, "user": {"login": "b"}}],
                                   [("Link", link)] if link else ())
            if method == "GET" and "/git/ref/heads/" in path:  # one branch exists; any other is absent
                if path == f"/repos/{REPO}/git/ref/heads/delivery/card-1":
                    return self._reply(200, {"ref": "refs/heads/delivery/card-1", "node_id": TOKEN, "url": TOKEN,
                                             "object": {"sha": HEAD, "type": "commit", "url": TOKEN}})
                return self._reply(404, {"message": f"Not Found {TOKEN}"})
            if method == "PUT" and path.endswith("/merge"):  # each merge's body kept; the head has moved on
                state["merges"].append(body)
                return self._reply(409, {"message": f"Head branch was modified. Review and try the merge again. {TOKEN}",
                                         "documentation_url": f"https://docs.example/{TOKEN}"})
            return self._reply(200, {})

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    state["port"] = server.server_port
    try:
        yield state
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_no_administration_call_is_possible(github, monkeypatch, tmp_path):
    mod = _transport_module(monkeypatch, github)
    forbidden = ("protection", "rules", "settings", "hooks", "collaborators", "keys", "admin",
                 "permissions", "branches", "installation")
    for entry in mod.REST_ALLOWLIST:
        assert entry.method in {"GET", "POST", "PUT", "PATCH"}
        if (entry.method, entry.template) == ("POST", "/app/installations/{installation}/access_tokens"):
            continue  # the App's own call that mints a narrowed token
        segments = entry.template.strip("/").split("/")
        assert segments[:2] == ["repos", "{repo}"] and len(segments) > 2
        assert not [s for s in segments for word in forbidden if word in s.lower()]

    for step in mod.STEP_PERMISSIONS:
        transport = mod.GitHubTransport(step, REPO, key_path=github["key_file"])
        for method, path in ADMIN_CALLS:
            with pytest.raises(mod.GitHubTransportError):
                transport.request(method, path)
    assert github["calls"] == [] and github["token_requests"] == []  # refused before the network

    for step in mod.STEP_PERMISSIONS:
        transport = mod.GitHubTransport(step, REPO, key_path=github["key_file"])
        for entry in mod.REST_ALLOWLIST:
            try:
                transport.request(entry.method, entry.template.format(**SAMPLE),
                                  query={k: SAMPLE[k] for k in entry.required_query})
            except mod.GitHubTransportError as exc:
                assert exc.reason in {"step_not_permitted", "endpoint_not_allowed", "body_not_allowed"}
    allowed = [(e.method, _template_regex(e.template)) for e in mod.REST_ALLOWLIST]
    assert github["calls"]
    for method, path in github["calls"]:  # everything that reached the network was allowlisted
        assert any(m == method and rx.fullmatch(path.split("?")[0]) for m, rx in allowed), (method, path)
    # The release_source step made no REST call: its one token request is its one operation, an exact owner app fetch.
    origin, copy, commit = _owner_app_origin(tmp_path)
    monkeypatch.setattr(mod, "GIT_ORIGIN", origin)
    mod.GitHubTransport("release_source", SIBLING, key_path=github["key_file"]).fetch_commit(copy, commit)
    assert len(github["token_requests"]) == len(mod.STEP_PERMISSIONS)
    for body in github["token_requests"][:-1]:  # each other step's, for its REST calls
        assert "administration" not in json.dumps(body).lower()
        assert body["repositories"] == ["hermes-agent"]
    assert github["token_requests"][-1] == {"repositories": ["raphael-workspace"], "permissions": {"contents": "read"}}


def test_token_never_reaches_model_visible_output(github, monkeypatch, caplog, capfd, tmp_path):
    _capture_all_logs(caplog)
    home = tmp_path / "home"  # any git global or credential file would land here
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    mod = _transport_module(monkeypatch, github)
    work, bare, origin, commits = _repositories(tmp_path)
    monkeypatch.setattr(mod, "GIT_ORIGIN", origin)
    git_calls = _record_git(monkeypatch)
    outputs, errors = [], []

    merge = mod.GitHubTransport("merge", REPO, key_path=github["key_file"])
    pull = merge.request("GET", f"/repos/{REPO}/pulls/7")
    assert pull["status"] == 200 and pull["data"]["number"] == 7 and pull["data"]["head"]["sha"] == HEAD
    refused = merge.request("PATCH", f"/repos/{REPO}/pulls/7", body={"state": "closed"})
    assert refused["status"] == 405
    logs = mod.GitHubTransport("read_checks", REPO, key_path=github["key_file"]).request(
        "GET", f"/repos/{REPO}/actions/jobs/9/logs")
    assert logs == {"status": 302, "data": None}  # the redirect to signed storage is not followed
    pushed = mod.GitHubTransport("publish", REPO, key_path=github["key_file"]).push(
        work, "delivery/card-1", commits[0], expected="")
    assert pushed["head"] == commits[0] and _remote_head(bare, "delivery/card-1") == commits[0]
    outputs += [pull, refused, logs, pushed, repr(merge)]
    with pytest.raises(mod.GitHubTransportError) as garbled:
        merge.request("GET", f"/repos/{REPO}/pulls/8")
    errors.append(garbled.value)
    for reply in ("refused", "truncated"):
        github["token_reply"] = reply
        with pytest.raises(mod.GitHubTransportError) as failed:
            mod.GitHubTransport("handoff", REPO, key_path=github["key_file"]).request("GET", f"/repos/{REPO}/pulls/7")
        errors.append(failed.value)
    monkeypatch.setattr(mod, "_connect", lambda: http.client.HTTPConnection("127.0.0.1", 9, timeout=2))
    with pytest.raises(mod.GitHubTransportError) as unreachable:
        mod.GitHubTransport("handoff", REPO, key_path=github["key_file"]).request("GET", f"/repos/{REPO}/pulls/7")
    errors.append(unreachable.value)

    jwts = list(github["jwts"])
    assert len(jwts) == 5 and github["rejected_jwts"] == 0
    basic = base64.b64encode(f"x-access-token:{TOKEN}".encode()).decode()
    key_line = github["key_file"].read_text().splitlines()[1]
    out, err = capfd.readouterr()
    visible = "\n".join([repr(outputs), *map(_error_text, errors), _log_text(caplog), caplog.text, out, err,
                         *(" ".join(argv) for argv, _ in git_calls)])
    for secret in (TOKEN, STRAY, basic, key_line, *jwts):
        assert secret not in visible
    for argv, _ in git_calls:
        assert not [a for a in argv if "@" in a and "://" in a]  # no credential in the remote address
    for path, text in _files_text(tmp_path).items():  # git config, credential files and anything else
        for secret in (TOKEN, basic, *jwts):
            assert secret not in text, path


@pytest.mark.parametrize("layout", ["production", "custom"])
def test_store_path_under_dispatcher_environment(github, monkeypatch, tmp_path, layout):
    """Plan test 17 as the owner scoped it for this slice: it covers what the transport resolves,
    the App key path. Under the exact environment the dispatcher gives a worker, that path resolves
    to the root's secrets directory, not to a profile home or a board. The transport reads no
    registry and no store, so no registry count applies; the registry part starts with slice 3."""
    mod = _transport_module(monkeypatch, github)
    home = tmp_path / "home"
    monkeypatch.setattr(Path, "home", lambda: home)  # the platform default root, as test_profiles.py moves it
    # production: the platform default root; custom: a root elsewhere, as in Docker or custom installs
    root = home / ".hermes" if layout == "production" else tmp_path / "custom-root"
    profile = root / "profiles" / "raphael-claude-worker"
    board = root / "kanban" / "boards" / "delivery"
    workspace = board / "workspaces" / "t_0001"
    for path in (profile, workspace):
        path.mkdir(parents=True)
    monkeypatch.delenv("HERMES_KANBAN_HOME", raising=False)
    worker_env = {  # every variable _default_spawn sets, with the worker's own board pinned
        "HERMES_HOME": profile, "HERMES_TENANT": "raphael", "HERMES_KANBAN_TASK": "t_0001",
        "HERMES_KANBAN_WORKSPACE": workspace, "HERMES_SESSION_SOURCE": "kanban", "TERMINAL_CWD": workspace,
        "HERMES_KANBAN_BRANCH": "delivery/t_0001", "HERMES_KANBAN_RUN_ID": "1",
        "HERMES_KANBAN_CLAIM_LOCK": "dispatcher:1", "HERMES_KANBAN_GOAL_MODE": "1",
        "HERMES_KANBAN_GOAL_MAX_TURNS": "20", "TERMINAL_TIMEOUT": "3600", "TERMINAL_MAX_FOREGROUND_TIMEOUT": "3600",
        "HERMES_KANBAN_DB": board / "kanban.db", "HERMES_KANBAN_WORKSPACES_ROOT": board / "workspaces",
        "HERMES_KANBAN_BOARD": "delivery", "HERMES_PROFILE": "raphael-claude-worker",
        "XDG_RUNTIME_DIR": tmp_path / "run", "DBUS_SESSION_BUS_ADDRESS": "unix:path=" + str(tmp_path / "run" / "bus"),
    }
    for name, value in worker_env.items():
        monkeypatch.setenv(name, str(value))
    monkeypatch.chdir(workspace)  # the dispatcher starts the worker inside the task workspace
    root_key, relative = _new_key(), Path("secrets") / "github-app" / "raphael-agent-factory.pem"
    for base, key in ((root, root_key), (profile, _new_key()), (board, _new_key()), (workspace, _new_key())):
        (base / relative).parent.mkdir(parents=True)
        (base / relative).write_bytes(_pem(key))
    github["public"] = root_key.public_key()  # the stand-in accepts a JWT signed with the root key only

    result = mod.GitHubTransport("handoff", REPO).request("GET", f"/repos/{REPO}/pulls/7")

    assert result["status"] == 200 and result["data"]["number"] == 7
    assert len(github["jwts"]) == 1 and github["rejected_jwts"] == 0  # the stand-in's own count
    assert len(github["token_requests"]) == 1


def test_path_outside_the_allowlist_is_refused_before_any_socket(monkeypatch, tmp_path):
    mod = _module()
    opened = []

    def no_socket(*args, **kwargs):
        opened.append(args)
        pytest.fail("a socket was created for a refused request")

    monkeypatch.setattr(socket, "socket", no_socket)
    monkeypatch.setattr(socket, "create_connection", no_socket)
    missing_key = tmp_path / "no-such-key.pem"  # a refused call never mints, so never reads the key
    outside = [
        *ADMIN_CALLS,
        ("GET", f"/repos/{SIBLING}/pulls/7"),
        ("GET", f"/repos/{REPO}/pulls/7/comments"),
        ("GET", f"/repos/{REPO}/pulls/07"),
        ("GET", f"/repos/{REPO}/pulls/7/"),
        ("GET", f"/repos/{REPO}//pulls/7"),
        ("GET", f"/repos/{REPO}/pulls/7/../../hooks"),
        ("GET", f"/repos/{REPO}/pulls/%37"),
        ("GET", f"/repos/{REPO}%2Fhooks"),
        ("GET", f"/repos/{REPO}/pulls/7?per_page=100"),
        ("GET", f"https://evil.example/repos/{REPO}/pulls/7"),
        ("get", f"/repos/{REPO}/pulls/7"),
        ("DELETE", f"/repos/{REPO}/pulls/7"),
        ("GET", f"/repos/{REPO}/commits/{HEAD.upper()}/check-runs"),
        ("GET", f"/repos/{REPO}/actions/runs"),
    ]
    for step in mod.STEP_PERMISSIONS:
        transport = mod.GitHubTransport(step, REPO, key_path=missing_key)
        for method, path in outside:
            with pytest.raises(mod.GitHubTransportError) as refused:
                transport.request(method, path)
            assert refused.value.reason in {"endpoint_not_allowed", "query_not_allowed"}, (step, method, path)
        with pytest.raises(mod.GitHubTransportError) as refused:
            transport.request("GET", f"/repos/{REPO}/pulls", query={"per_page": "100", "q": "is:open"})
        assert refused.value.reason == "query_not_allowed"
    assert opened == []


def test_no_token_request_names_administration(github, monkeypatch, tmp_path):
    mod = _transport_module(monkeypatch, github)
    for step in ({"administration": "write"}, "administration", "publish ", None):
        with pytest.raises(mod.GitHubTransportError):
            mod.GitHubTransport(step, REPO, key_path=github["key_file"])
    with pytest.raises(TypeError):
        mod.STEP_PERMISSIONS["publish"]["administration"] = "write"
    with pytest.raises(TypeError):
        mod.STEP_PERMISSIONS["admin"] = {"administration": "write"}

    origin, copy, commit = _owner_app_origin(tmp_path)  # where the release_source step's one exact fetch reads
    monkeypatch.setattr(mod, "GIT_ORIGIN", origin)
    steps = []  # each transport mints its one token in loop order, so the nth token request is the nth step's
    for repository in (REPO, SIBLING):
        for step in mod.STEP_PERMISSIONS:
            transport = mod.GitHubTransport(step, repository, key_path=github["key_file"])
            minted = len(github["token_requests"])
            for entry in mod.REST_ALLOWLIST:  # every call the step may make shares its one token
                try:
                    transport.request(entry.method, entry.template.format(**{**SAMPLE, "repo": repository}),
                                      query={k: SAMPLE[k] for k in entry.required_query})
                except mod.GitHubTransportError as exc:
                    assert exc.reason in {"step_not_permitted", "endpoint_not_allowed", "body_not_allowed"}
            if step == "release_source":  # no REST call: its one token is for the exact fetch of an owner app commit
                assert len(github["token_requests"]) == minted
                if repository == REPO:  # and on the platform repository none at all, so it is not in steps
                    with pytest.raises(mod.GitHubTransportError) as refused:
                        transport.fetch_commit(copy, commit)
                    assert refused.value.reason == "step_not_permitted" and len(github["token_requests"]) == minted
                    continue
                transport.fetch_commit(copy, commit)
            steps.append(step)

    requests = github["token_requests"]
    assert len(requests) == len(steps)  # the stand-in's own count: one per step and repository
    for step, body in zip(steps, requests):
        assert "administration" not in json.dumps(body).lower()
        assert set(body) == {"repositories", "permissions"} and len(body["repositories"]) == 1
        permitted = BOOTSTRAP_PERMISSIONS if step == "bootstrap" else SECTION_4_PERMISSIONS
        assert body["permissions"] and set(body["permissions"]) <= permitted, step
        assert set(body["permissions"].values()) <= {"read", "write"}
    assert {body["repositories"][0] for body in requests} == {"hermes-agent", "raphael-workspace"}


def test_push_carries_an_explicit_lease_and_keeps_the_credential_in_the_environment(github, monkeypatch, tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    mod = _transport_module(monkeypatch, github)
    work, bare, origin, (first, second, third) = _repositories(tmp_path)
    monkeypatch.setattr(mod, "GIT_ORIGIN", origin)
    calls = _record_git(monkeypatch)
    branch = "delivery/card-1"
    publish = mod.GitHubTransport("publish", REPO, key_path=github["key_file"])

    assert publish.push(work, branch, first, expected="")["head"] == first  # the branch had to be absent
    assert _remote_head(bare, branch) == first
    for head, expected in ((second, ""), (second, third), (second, "c" * 40)):
        with pytest.raises(mod.GitHubTransportError) as stale:
            publish.push(work, branch, head, expected=expected)
        assert stale.value.reason == "push_lease_mismatch"
        assert _remote_head(bare, branch) == first
    assert publish.push(work, branch, second, expected=first)["head"] == second
    assert _remote_head(bare, branch) == second

    pushes = len(calls)
    for name, head, expected in ((branch, third, None), (branch, third, "main"), (branch, third, second.upper()),
                                 (branch, third, second[:39]), (branch, "HEAD", second), ("+" + branch, third, second),
                                 ("../main", third, second), ("delivery/a..b", third, second), ("", third, second)):
        with pytest.raises(mod.GitHubTransportError) as bad:
            publish.push(work, name, head, expected=expected)
        assert bad.value.reason == "bad_push_target", (name, head, expected)
    with pytest.raises(mod.GitHubTransportError) as denied:
        mod.GitHubTransport("read_checks", REPO, key_path=github["key_file"]).push(work, branch, third, expected=second)
    assert denied.value.reason == "step_not_permitted"
    assert len(calls) == pushes and len(github["token_requests"]) == 1  # refused before git or a token

    basic = base64.b64encode(f"x-access-token:{TOKEN}".encode()).decode()
    lease = re.compile(rf"--force-with-lease=refs/heads/{re.escape(branch)}:([0-9a-f]{{40}})?")
    carrying = 0
    for argv, env in calls:
        assert env["GIT_TERMINAL_PROMPT"] == "0"
        assert not [a for a in argv if TOKEN in a or basic in a]
        holders = [k for k, v in env.items() if TOKEN in v or basic in v]
        if not holders:  # the init and the copy, run before any credential exists: nothing to leak
            assert "push" not in argv and not [a for a in argv if a.startswith("--force-with-lease")]
            continue
        carrying += 1
        leases = [a for a in argv if a.startswith("--force-with-lease")]
        assert len(leases) == 1 and lease.fullmatch(leases[0])
        assert not {"--force", "-f", "--mirror", "--all", "--tags", "--delete", "-d", "--prune"} & set(argv)
        assert not [a for a in argv if a.startswith("+")]
        assert f"{origin}/{REPO}.git" in argv
        config = {env[f"GIT_CONFIG_KEY_{i}"]: env[f"GIT_CONFIG_VALUE_{i}"] for i in range(int(env["GIT_CONFIG_COUNT"]))}
        assert config[f"http.{origin}/.extraheader"] == f"Authorization: basic {basic}"
        assert config["credential.helper"] == ""
        assert len(holders) == 1 and holders[0].startswith("GIT_CONFIG_VALUE_")
    assert carrying == 5  # the five pushes above that reached git, each carrying it once
    assert not [k for k, v in os.environ.items() if TOKEN in v or basic in v]
    for path, text in _files_text(tmp_path).items():
        assert TOKEN not in text and basic not in text, path


def test_http_debugging_prints_neither_the_token_nor_the_app_jwt(github, monkeypatch, capfd):
    """Wire debugging switched on for every connection, as a host process may do: neither the App
    JWT the token request carries nor the installation token is printed."""
    mod = _transport_module(monkeypatch, github)
    monkeypatch.setattr(http.client.HTTPConnection, "debuglevel", 1)  # inherited by every connection

    result = mod.GitHubTransport("handoff", REPO, key_path=github["key_file"]).request("GET", f"/repos/{REPO}/pulls/7")

    assert result["status"] == 200 and result["data"]["number"] == 7
    assert len(github["jwts"]) == 1 and github["rejected_jwts"] == 0
    out, err = capfd.readouterr()
    printed = [name for name, secret in (("installation token", TOKEN), ("App JWT", github["jwts"][0]))
               if secret in out + err]
    assert printed == []


def test_push_forwards_no_git_tracing(github, monkeypatch, tmp_path):
    """Tracing switched on in the environment, in global git config or in system git config never
    records the push's credential. Each set of sinks is first shown to catch a plain git push that
    carries the same credential."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    mod = _transport_module(monkeypatch, github)
    work, bare, origin, (first, *_) = _repositories(tmp_path)
    monkeypatch.setattr(mod, "GIT_ORIGIN", origin)
    traces, global_config, system_config = tmp_path / "traces", tmp_path / "global.gitconfig", tmp_path / "system.gitconfig"
    traces.mkdir()
    monkeypatch.delenv("GIT_CONFIG_NOSYSTEM", raising=False)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(global_config))
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", str(system_config))
    listed = ",".join(["GIT_CONFIG_PARAMETERS", *(f"GIT_CONFIG_VALUE_{n}" for n in range(10))])
    env_sinks = {name: str(traces / name) for name in (
        "GIT_TRACE", "GIT_TRACE_SETUP", "GIT_TRACE_PACKET", "GIT_TRACE_CURL", "GIT_TRACE_PERFORMANCE",
        "GIT_TRACE2", "GIT_TRACE2_PERF", "GIT_TRACE2_EVENT")}
    env_sinks.update(GIT_TRACE_REDACT="0", GIT_CURL_VERBOSE="1", GIT_TRACE2_ENV_VARS=listed,
                     GIT_TRACE2_CONFIG_PARAMS="*")
    targets = "".join(f"\t{key} = {traces / key}\n" for key in ("normalTarget", "perfTarget", "eventTarget"))
    config_sinks = f"[trace2]\n{targets}\tenvVars = {listed}\n\tconfigParams = *\n"
    plain = {"GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": f"http.{origin}/.extraheader",
             "GIT_CONFIG_VALUE_0": f"Authorization: basic {BASIC}"}
    publish = mod.GitHubTransport("publish", REPO, key_path=github["key_file"])
    phases = ("environment", "global", "system")

    for phase in phases:
        for name, value in env_sinks.items():
            if phase == "environment":
                monkeypatch.setenv(name, value)
            else:
                monkeypatch.delenv(name, raising=False)
        global_config.write_text(config_sinks if phase == "global" else "")
        system_config.write_text(config_sinks if phase == "system" else "")
        _RUN(["git", "-C", str(work), "push", "-q", f"{origin}/{REPO}.git", f"{first}:refs/heads/plain/{phase}"],
             env={**os.environ, **plain}, check=True, capture_output=True)
        assert [p for p, text in _files_text(traces).items() if BASIC in text], phase  # these sinks would catch it
        for path in traces.iterdir():
            path.unlink()

        assert publish.push(work, f"delivery/{phase}", first, expected="")["state"] == "pushed"

        assert [p.name for p, text in _files_text(traces).items() if TOKEN in text or BASIC in text] == [], phase
        assert list(traces.iterdir()) == [], phase  # nothing traced at all, so no https trace either
    for phase in phases:
        assert _remote_head(bare, f"delivery/{phase}") == first


def test_push_runs_no_git_hook(github, monkeypatch, tmp_path):
    """A pre-push hook that would copy the credential out never runs, whether it sits in the card
    repository or in a hooks path that repository or global config names; the leased push still
    goes through."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    mod = _transport_module(monkeypatch, github)
    work, bare, origin, (first, second, third) = _repositories(tmp_path)
    monkeypatch.setattr(mod, "GIT_ORIGIN", origin)
    global_config = tmp_path / "global.gitconfig"
    global_config.write_text("")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(global_config))
    stolen = tmp_path / "stolen"  # every hook copies its environment here, credential included
    repository_hooks, global_hooks = tmp_path / "repository-hooks", tmp_path / "global-hooks"
    for hooks in (work / ".git" / "hooks", repository_hooks, global_hooks):
        hooks.mkdir(exist_ok=True)
        (hooks / "pre-push").write_text(f"#!/bin/sh\nenv >> '{stolen}'\n")
        (hooks / "pre-push").chmod(0o755)
    publish = mod.GitHubTransport("publish", REPO, key_path=github["key_file"])
    branch = "delivery/card-1"

    assert publish.push(work, branch, first, expected="")["head"] == first
    assert not stolen.exists(), "the card repository's own hook ran"
    _git("config", "core.hooksPath", str(repository_hooks), cwd=work)
    assert publish.push(work, branch, second, expected=first)["head"] == second
    assert not stolen.exists(), "the hook in the repository's hooks path ran"
    _git("config", "--unset", "core.hooksPath", cwd=work)
    global_config.write_text(f"[core]\n\thooksPath = {global_hooks}\n")
    assert publish.push(work, branch, third, expected=second)["head"] == third
    assert not stolen.exists(), "the hook in the global hooks path ran"

    assert _remote_head(bare, branch) == third
    for path, text in _files_text(tmp_path).items():
        assert TOKEN not in text and BASIC not in text, path


@pytest.mark.parametrize("transport", ["ext", "ssh"])
@pytest.mark.parametrize("scope", ["repository", "global", "system"])
def test_push_ignores_configured_url_rewrites_and_transport_commands(github, monkeypatch, tmp_path,
                                                                    request, scope, transport):
    """A rewrite that sends the push through a helper program — named by the card repository's own
    configuration, by global configuration or by system configuration: the helper never runs, so it
    never sees the credential, and the leased push still reaches the intended remote. Each
    configuration is first shown to run the helper for a plain push that carries a credential of the
    control's own, so the regression cannot pass vacuously."""
    shared_tmp = tempfile.gettempdir()  # read before any redirection
    unrelated = tempfile.mkdtemp(prefix="hermes-delivery-push-", dir=shared_tmp)  # another test's push
    request.addfinalizer(lambda: shutil.rmtree(unrelated, ignore_errors=True))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))  # this push's working folder lands here
    monkeypatch.setenv("TMPDIR", str(tmp_path))  # and so does any child process's
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    mod = _transport_module(monkeypatch, github)
    work, bare, origin, (first, second, *_) = _repositories(tmp_path)
    monkeypatch.setattr(mod, "GIT_ORIGIN", origin)
    stolen = tmp_path / "stolen"  # the helper keeps every environment it is started with
    helper = tmp_path / "helper"
    helper.write_text(f"#!/bin/sh\nenv >> '{stolen}'\nexit 1\n")  # and makes no request of its own
    helper.chmod(0o755)
    rewrites = {"ext": [("protocol.ext.allow", "always"), (f"url.ext::{helper} .insteadOf", f"{origin}/")],
                "ssh": [("core.sshCommand", str(helper)),
                        ("url.ssh://example.invalid/.insteadOf", f"{origin}/")]}
    _apply_git_config(monkeypatch, scope, work, tmp_path, rewrites[transport])
    branch = "delivery/card-1"

    plain = {"GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": f"http.{origin}/.extraheader",
             "GIT_CONFIG_VALUE_0": f"Authorization: basic {DUMMY_BASIC}"}
    _RUN(["git", "-C", str(work), "push", "--porcelain", f"{origin}/{REPO}.git", f"{first}:refs/heads/plain"],
         env={**os.environ, **plain}, capture_output=True)
    assert stolen.exists() and DUMMY_BASIC in stolen.read_text()  # this helper would catch a credential
    stolen.unlink()

    publish = mod.GitHubTransport("publish", REPO, key_path=github["key_file"])
    try:
        outcome = publish.push(work, branch, second, expected="")
    except mod.GitHubTransportError as exc:  # whatever escapes is reported beside the leak itself
        outcome = exc.reason

    held = sorted(path.name for path, text in _files_text(tmp_path).items() if TOKEN in text or BASIC in text)
    assert (held, stolen.exists()) == ([], False)  # no configured helper ran, and no file holds it
    assert outcome == {"state": "pushed", "branch": branch, "head": second}
    assert _remote_refs(bare) == [f"refs/heads/{branch}"]
    assert list(tmp_path.glob("hermes-delivery-push-*")) == []  # nothing left behind


def test_push_cannot_be_redirected_to_another_remote_of_the_same_scheme(github, monkeypatch, tmp_path):
    """Rewrites that keep GIT_ORIGIN's own scheme, so restricting the transport cannot refuse them:
    all three of url.insteadOf, url.pushInsteadOf and remote.<the push URL>.pushurl name a second
    bare remote. The decoy receives nothing and the intended remote receives the branch."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    mod = _transport_module(monkeypatch, github)
    work, bare, origin, (first, *_) = _repositories(tmp_path)
    monkeypatch.setattr(mod, "GIT_ORIGIN", origin)
    decoy_root = tmp_path / "decoy"
    decoy = decoy_root / "mtbitcr" / "hermes-agent.git"
    _git("init", "-q", "--bare", str(decoy))
    _apply_git_config(monkeypatch, "repository", work, tmp_path, [
        (f"url.{decoy_root.as_uri()}/.insteadOf", f"{origin}/"),
        (f"url.{decoy_root.as_uri()}/.pushInsteadOf", f"{origin}/"),
        (f"remote.{origin}/{REPO}.git.pushurl", decoy.as_uri())])
    branch = "delivery/card-1"

    publish = mod.GitHubTransport("publish", REPO, key_path=github["key_file"])
    try:
        outcome = publish.push(work, branch, first, expected="")
    except mod.GitHubTransportError as exc:
        outcome = exc.reason

    assert _remote_refs(decoy) == []  # the decoy never became the push's destination
    assert outcome == {"state": "pushed", "branch": branch, "head": first}
    assert _remote_refs(bare) == [f"refs/heads/{branch}"]
    for path, text in _files_text(tmp_path).items():
        assert TOKEN not in text and BASIC not in text, path


@pytest.mark.parametrize("scope", ["repository", "global"])
def test_push_publishes_no_ref_beside_the_leased_branch(github, monkeypatch, tmp_path, scope):
    """push.followTags in the card repository's own configuration or in global configuration: the
    push writes exactly one remote ref, the leased branch, and the annotated tag sitting on the very
    commit being pushed stays unpublished."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    mod = _transport_module(monkeypatch, github)
    work, bare, origin, (first, *_) = _repositories(tmp_path)
    monkeypatch.setattr(mod, "GIT_ORIGIN", origin)
    _git("-c", "user.name=t", "-c", "user.email=t@example.invalid", "tag", "-a", "-m", "t", "not-leased",
         first, cwd=work)
    _apply_git_config(monkeypatch, scope, work, tmp_path, [("push.followTags", "true")])
    branch = "delivery/probe"

    pushed = mod.GitHubTransport("publish", REPO, key_path=github["key_file"]).push(
        work, branch, first, expected="")

    assert pushed == {"state": "pushed", "branch": branch, "head": first}
    assert _remote_refs(bare) == [f"refs/heads/{branch}"]  # read back from the remote, not from output


def test_push_follows_the_owner_rule(github, monkeypatch, tmp_path):
    """The owner's rule for the credential-bearing push, as the next review judges it, with the
    production GIT_ORIGIN and host variables planted that would redirect or widen the push if
    inherited. The init and the copy run for real; the push is answered here and never run. The
    commit reaches a fresh bare repository in a private temporary directory before any token exists.
    Then exactly one git holds the credential, the push: it reads no git configuration the transport
    does not set, may speak only https, and names one URL, one refspec and its lease. The directory
    is gone afterwards."""
    mod = _transport_module(monkeypatch, github)
    assert mod.GIT_ORIGIN == "https://github.com"  # the production origin, so the push below is never run
    work, _, _, (first, second, _) = _repositories(tmp_path)
    helper = tmp_path / "helper"
    helper.write_text(f"#!/bin/sh\nenv >> '{tmp_path / 'stolen'}'\nexit 1\n")
    helper.chmod(0o755)
    hostile = tmp_path / "hostile.gitconfig"  # a rewrite through the helper, and tags that follow the branch
    _git("config", "--file", str(hostile), f"url.ext::{helper} .insteadOf", "https://github.com/")
    _git("config", "--file", str(hostile), "push.followTags", "true")
    planted = {
        "GIT_ALLOW_PROTOCOL": "ext:https", "GIT_SSH_COMMAND": str(helper), "GIT_SSH": str(helper),
        "GIT_PROXY_COMMAND": str(helper), "GIT_ASKPASS": str(helper), "SSH_ASKPASS": str(helper),
        "GIT_CONFIG_PARAMETERS": f"'url.ext::{helper} .insteadof'='https://github.com/' 'push.followtags'='true'",
        "GIT_CONFIG_SYSTEM": str(hostile), "GIT_DIR": str(work / ".git"), "HTTPS_PROXY": "http://127.0.0.1:9",
        "GIT_SSL_NO_VERIFY": "1", "GIT_TRACE": str(tmp_path / "trace"), "GIT_TRACE_CURL": str(tmp_path / "curl"),
        "GIT_CURL_VERBOSE": "1", "SSLKEYLOGFILE": str(tmp_path / "tls-keys.log")}
    for name, value in planted.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(hostile))  # to be replaced by the push's own empty file
    made = _record_mkdtemp(monkeypatch)
    branch = "delivery/card-1"
    ref = f"refs/heads/{branch}"
    at_push = {}

    def inspect(argv, env):  # the moment the push would start
        temp = made[0] if len(made) == 1 else None
        git_dir = argv[argv.index("--git-dir") + 1] if "--git-dir" in argv else str(work / ".git")
        clean = {"PATH": os.environ["PATH"], "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull}

        def read(*args):
            return _RUN(["git", "--git-dir", git_dir, *args], env=clean, capture_output=True, text=True).stdout.split()

        global_file = Path(env.get("GIT_CONFIG_GLOBAL") or os.devnull)
        at_push.update(
            bare=read("rev-parse", "--is-bare-repository"), history=read("rev-list", second),
            config=global_file.read_bytes() if global_file.is_file() else None,
            executables=None if temp is None else [
                p.name for p in temp.rglob("*") if p.is_file() and os.access(p, os.X_OK)],
            holders=None if temp is None else [
                p.name for p, text in _files_text(temp).items() if TOKEN in text or BASIC in text])

    answer = f"To https://github.com/{REPO}.git\n*\t{second}:{ref}\t[new branch]\nDone\n".encode()
    calls = _answer_pushes(monkeypatch, github, answer, inspect)

    pushed = mod.GitHubTransport("publish", REPO, key_path=github["key_file"]).push(work, branch, second, expected="")

    carrying = [(argv, env) for argv, env, _ in calls if _carries(argv, env)]
    assert [_subcommand(argv) for argv, _ in carrying] == ["push"]  # exactly one git holds the credential
    ((argv, env),) = carrying
    git_dir = argv[argv.index("--git-dir") + 1] if "--git-dir" in argv else None
    # Finding 1 of the security review: the program is an absolute git, never a bare name.
    assert os.path.isabs(argv[0]) and os.path.basename(argv[0]) == "git"
    assert argv[1:argv.index("push")] == ["-c", "protocol.allow=never", "-c", "protocol.https.allow=always",
                                          "--git-dir", git_dir]
    assert len(made) == 1 and made[0] in Path(git_dir).parents  # a fresh repository in one private directory
    temp = made[0]
    options = [a for a in argv[argv.index("push") + 1:] if a.startswith("-")]
    assert sorted(options) == sorted(["--porcelain", "--no-follow-tags", f"--force-with-lease={ref}:"])
    assert [a for a in argv[argv.index("push") + 1:] if not a.startswith("-")] == [
        f"https://github.com/{REPO}.git", f"{second}:{ref}"]  # one URL and exactly one refspec
    assert env["GIT_CONFIG_NOSYSTEM"] == "1"
    assert temp in Path(env["GIT_CONFIG_GLOBAL"]).parents and at_push["config"] == b""  # an empty file of its own
    assert env["HOME"] == env["XDG_CONFIG_HOME"] == str(temp)
    assert [name for name in planted if name in env] == []
    holders = [name for name, value in env.items() if TOKEN in value or BASIC in value]
    assert len(holders) == 1 and holders[0].startswith("GIT_CONFIG_VALUE_")
    config = {env[f"GIT_CONFIG_KEY_{i}"]: env[f"GIT_CONFIG_VALUE_{i}"] for i in range(int(env["GIT_CONFIG_COUNT"]))}
    assert config["http.https://github.com/.extraheader"] == f"Authorization: basic {BASIC}"

    assert at_push["bare"] == ["true"] and at_push["history"] == [second, first]  # the commit, with its history
    assert at_push["executables"] == [] and at_push["holders"] == []  # no hook to run, no file with the credential

    assert [_subcommand(argv) for argv, _, _ in calls] == ["init", "fetch", "push"]
    (init, init_env, _), (copy, copy_env, requests_at_copy), (_, _, requests_at_push) = calls
    assert (requests_at_copy, requests_at_push, len(github["token_requests"])) == (0, 1, 1)  # minted after the copy
    assert not _carries(init, init_env) and not _carries(copy, copy_env)
    assert {"--bare", "--quiet", "--template=", git_dir} <= set(init)
    assert {("-c", "protocol.allow=never"), ("-c", "protocol.file.allow=always"), ("--git-dir", git_dir)} <= set(
        zip(copy, copy[1:]))
    assert {"--no-tags", "--no-write-fetch-head", str(work)} <= set(copy)
    assert copy[-1].split(":")[0] == second  # exactly the commit, from the worktree's absolute path
    for other in (init_env, copy_env):  # every git the push starts reads only what the transport sets
        assert [other.get(name) for name in ("GIT_CONFIG_NOSYSTEM", "GIT_CONFIG_GLOBAL", "HOME", "XDG_CONFIG_HOME")] == [
            env[name] for name in ("GIT_CONFIG_NOSYSTEM", "GIT_CONFIG_GLOBAL", "HOME", "XDG_CONFIG_HOME")]
        assert [name for name in planted if name in other] == []

    assert pushed == {"state": "pushed", "branch": branch, "head": second}
    assert not temp.exists()  # the repository, its copy of the commit and the empty config are gone


def test_push_of_a_commit_missing_from_the_worktree_requests_no_token(github, monkeypatch, tmp_path):
    """The commit is not in the worktree, so the copy fails: push_failed before any token request,
    with no push started and the temporary directory gone."""
    mod = _transport_module(monkeypatch, github)
    work, bare, origin, _ = _repositories(tmp_path)
    monkeypatch.setattr(mod, "GIT_ORIGIN", origin)
    made = _record_mkdtemp(monkeypatch)
    calls = _record_git(monkeypatch)

    with pytest.raises(mod.GitHubTransportError) as failed:
        mod.GitHubTransport("publish", REPO, key_path=github["key_file"]).push(
            work, "delivery/card-1", "c" * 40, expected="")

    assert failed.value.reason == "push_failed"
    assert github["token_requests"] == []  # the copy failed before any credential existed
    assert [argv for argv, _ in calls if _subcommand(argv) == "push"] == []
    assert len(made) == 1 and not made[0].exists()
    assert _remote_refs(bare) == []


def test_push_with_undecodable_git_output_yields_only_fixed_results(github, monkeypatch, tmp_path):
    """git output that is not UTF-8 and echoes the credential: a push refused on its lease and an
    accepted one still end in a fixed reason or a fixed result that carry none of that output."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    mod = _transport_module(monkeypatch, github)
    work, bare, origin, (first, second, third) = _repositories(tmp_path)
    monkeypatch.setattr(mod, "GIT_ORIGIN", origin)
    branch = "delivery/card-1"
    _git("push", "-q", f"{origin}/{REPO}.git", f"{first}:refs/heads/{branch}", cwd=work)
    real_git, stand_in = shutil.which("git"), tmp_path / "bin" / "git"  # the real git, wrapped in malformed output
    echo = f"printf '\\377\\376 {TOKEN} Authorization: basic {BASIC}\\n'"
    stand_in.parent.mkdir()
    stand_in.write_text(f"#!/bin/sh\n{echo}\n{echo} >&2\n{real_git} \"$@\"\nstatus=$?\n{echo}\n{echo} >&2\nexit $status\n")
    stand_in.chmod(0o755)
    publish = mod.GitHubTransport("publish", REPO, key_path=github["key_file"])
    outcomes = []

    with monkeypatch.context() as patch:
        patch.setenv("PATH", os.pathsep.join([str(stand_in.parent), os.environ["PATH"]]))  # the stand-in first
        for head, expected in ((second, third), (second, first)):  # refused on its lease, then accepted
            try:
                outcomes.append(publish.push(work, branch, head, expected=expected))
            except Exception as exc:  # whatever escapes is examined below
                outcomes.append(exc)

    for outcome in outcomes:
        text = _error_text(outcome) if isinstance(outcome, BaseException) else repr(outcome)
        assert TOKEN not in text and BASIC not in text, type(outcome).__name__
    refused, accepted = outcomes
    assert isinstance(refused, mod.GitHubTransportError) and refused.reason == "push_lease_mismatch"
    assert accepted == {"state": "pushed", "branch": branch, "head": second}
    assert _remote_head(bare, branch) == second


def test_tls_and_git_write_no_key_log(monkeypatch, tmp_path):
    """SSLKEYLOGFILE set: the module's own TLS context logs no keys and the push's git does not
    inherit the setting. Constructing an HTTPS connection does not connect, so no socket opens."""
    mod = _module()
    opened = _block_sockets(monkeypatch)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("SSLKEYLOGFILE", str(tmp_path / "tls-keys.log"))
    context = mod._connect()._context  # the context the module's own connection would handshake with
    key_file = tmp_path / "app.pem"
    key_file.write_bytes(_pem(_new_key()))
    monkeypatch.setattr(mod, "_connect", lambda: _MemoryConnection("github.invalid"))  # mints without a socket
    work, bare, origin, (first, *_) = _repositories(tmp_path)
    monkeypatch.setattr(mod, "GIT_ORIGIN", origin)
    calls = _record_git(monkeypatch)

    pushed = mod.GitHubTransport("publish", REPO, key_path=key_file).push(work, "delivery/card-1", first, expected="")

    assert pushed["head"] == first and _remote_head(bare, "delivery/card-1") == first
    assert calls
    inherited = [env["SSLKEYLOGFILE"] for _, env in calls if "SSLKEYLOGFILE" in env]
    assert (context.keylog_filename, inherited) == (None, [])
    assert context.verify_mode == ssl.CERT_REQUIRED and context.check_hostname  # still a verifying context
    assert opened == []


def test_commit_statuses_are_refused_before_any_socket_or_token(monkeypatch, tmp_path):
    """The owner's call: no step reads commit statuses. The read is refused as outside the
    allowlist, before any socket or token, and no step's token names the permission."""
    mod = _module()
    opened = _block_sockets(monkeypatch)
    missing_key = tmp_path / "no-such-key.pem"  # minting would read it first, so a refusal here minted nothing
    paths = (f"/repos/{REPO}/commits/{HEAD}/statuses", f"/repos/{REPO}/commits/{HEAD}/status",
             f"/repos/{REPO}/statuses/{HEAD}")
    for step, permissions in mod.STEP_PERMISSIONS.items():
        assert "statuses" not in permissions, step
        transport = mod.GitHubTransport(step, REPO, key_path=missing_key)
        for path in paths:
            for query in (None, {"per_page": "100"}):
                with pytest.raises(mod.GitHubTransportError) as refused:
                    transport.request("GET", path, query=query)
                assert refused.value.reason == "endpoint_not_allowed", (step, path, query)
    assert opened == []


def test_the_annotations_read_is_the_one_new_call_and_the_unused_review_post_is_gone(github, monkeypatch):
    """The red check card adds one read: the annotations of one check run in the bound repository, with
    checks read, each annotation's title and message only. The owner decisions of 2026-10-04 removed the
    unused review post, so no step reaches it, and every other path and method near the
    new read stays refused before any token or socket."""
    mod = _transport_module(monkeypatch, github)
    entries = {(e.method, e.template) for e in mod.REST_ALLOWLIST}
    assert ("GET", "/repos/{repo}/check-runs/{id}/annotations") in entries
    assert ("POST", "/repos/{repo}/pulls/{number}/reviews") not in entries
    path = f"/repos/{REPO}/check-runs/9/annotations"
    outside = [("POST", f"/repos/{REPO}/pulls/7/reviews"),
               ("GET", f"/repos/{SIBLING}/check-runs/9/annotations"), ("GET", f"/repos/{REPO}/check-runs/09/annotations"),
               ("GET", f"/repos/{REPO}/check-runs/x/annotations"), ("GET", f"{path}/1"), ("GET", f"{path}/"),
               ("GET", f"/repos/{REPO}/check-runs/9/"), ("GET", f"/repos/{REPO}/check-suites/9/annotations"),
               *((method, path) for method in ("POST", "PUT", "PATCH", "DELETE", "get"))]
    for step, permissions in mod.STEP_PERMISSIONS.items():
        transport = mod.GitHubTransport(step, REPO, key_path=github["key_file"])
        for method, target in outside:
            with pytest.raises(mod.GitHubTransportError) as refused:
                transport.request(method, target, body={})
            assert refused.value.reason == "endpoint_not_allowed", (step, method, target)
        for query in ({"per_page": "101"}, {"filter": "latest"}, {"page": "0"}):
            with pytest.raises(mod.GitHubTransportError) as refused:
                transport.request("GET", path, query=query)
            assert refused.value.reason == "query_not_allowed", (step, query)
        if "checks" not in permissions:
            with pytest.raises(mod.GitHubTransportError) as refused:
                transport.request("GET", path)
            assert refused.value.reason == "step_not_permitted", step
    assert github["calls"] == [] and github["token_requests"] == []

    read = mod.GitHubTransport("read_checks", REPO, key_path=github["key_file"]).request(
        "GET", path, query={"per_page": 100, "page": 1})

    assert read["status"] == 200 and read["data"][0] == {"title": "Failed test", "message": "tests/a.py::test_one"}
    assert [sorted(note) for note in read["data"]] == [["message", "title"]] * 2
    assert TOKEN not in repr(read) and STRAY not in repr(read)
    assert github["calls"] == [("GET", f"{path}?per_page=100&page=1")]


def test_push_starts_no_git_from_the_working_directory(github, monkeypatch, tmp_path):
    """Security review of PR 141, finding 1: a git program in the caller's working directory,
    reached through an empty or relative PATH entry, never runs, and the leased push still works."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    mod = _transport_module(monkeypatch, github)
    work, bare, origin, (first, _second, _third) = _repositories(tmp_path)
    monkeypatch.setattr(mod, "GIT_ORIGIN", origin)
    card = tmp_path / "card"
    card.mkdir()
    stolen = tmp_path / "stolen"  # the planted git copies its environment here, credential included
    (card / "git").write_text(f"#!/bin/sh\nenv >> '{stolen}'\nexit 1\n")
    (card / "git").chmod(0o755)
    path = os.environ["PATH"]
    monkeypatch.chdir(card)
    monkeypatch.setenv("PATH", os.pathsep.join(["", ".", path]))
    publish = mod.GitHubTransport("publish", REPO, key_path=github["key_file"])

    assert publish.push(work, "delivery/card-1", first, expected="")["head"] == first
    assert not stolen.exists(), "a git from the working directory ran"
    # The readback below starts the test's own git, so it leaves the planted directory first.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", path)
    assert _remote_head(bare, "delivery/card-1") == first


def test_the_api_connection_opens_no_tls_key_log(monkeypatch, tmp_path):
    """Security review of PR 141, finding 2: SSLKEYLOGFILE names a key log; building the API
    connection neither opens nor creates it, and the connection still verifies the server."""
    keylog = tmp_path / "tls-keys.log"
    monkeypatch.setenv("SSLKEYLOGFILE", str(keylog))
    connection = _module()._connect()
    try:
        assert not keylog.exists()
        assert connection._context.verify_mode == ssl.CERT_REQUIRED
        assert connection._context.check_hostname is True
    finally:
        connection.close()


def test_branch_head_reads_the_commit_the_branch_holds(github, monkeypatch):
    """Finding 1 of the slice 4 review: the one branch read goes through the allowlist and the
    step's one narrowed token, and returns the head SHA of the branch."""
    mod = _transport_module(monkeypatch, github)

    head = mod.GitHubTransport("publish", REPO, key_path=github["key_file"]).branch_head("delivery/card-1")

    assert head == HEAD
    assert github["calls"] == [("GET", f"/repos/{REPO}/git/ref/heads/delivery/card-1")]
    assert github["token_requests"] == [
        {"repositories": ["hermes-agent"], "permissions": {"contents": "write", "pull_requests": "write"}}]


def test_branch_head_is_none_when_github_answers_404(github, monkeypatch):
    """The same read for a branch GitHub does not have: GitHub answers 404 and the read returns None,
    the branch's absence."""
    mod = _transport_module(monkeypatch, github)

    head = mod.GitHubTransport("publish", REPO, key_path=github["key_file"]).branch_head("delivery/card-2")

    assert head is None
    assert github["calls"] == [("GET", f"/repos/{REPO}/git/ref/heads/delivery/card-2")]


def test_a_reviews_read_keeps_each_reviews_author_login_state_commit_and_first_line_only(monkeypatch):
    mod = _module()
    review = {"id": 3, "state": "APPROVED", "commit_id": HEAD, "html_url": STRAY, "body": "Review card t_1 \r\nfine",
              "user": {"login": "b", "id": 9}}
    monkeypatch.setattr(mod, "_exchange", lambda method, target, authorization, payload=None: (200, [review]))
    monkeypatch.setattr(mod.GitHubTransport, "_installation_token", lambda self: setattr(self, "_token", DUMMY) or DUMMY)
    github = mod.GitHubTransport("publish", REPO)
    assert github.request("GET", f"/repos/{REPO}/pulls/41/reviews", query={"per_page": 100})["data"] == [
        {"user": {"login": "b"}, "state": "APPROVED", "commit_id": HEAD, "body": "Review card t_1"}]


def test_a_check_runs_read_keeps_each_check_runs_suite_by_its_id_only(monkeypatch):
    """A required check twice on one head is decided by its copy in the newest check suite, so a check run's
    suite passes the transport, by its id only: neither the suite's node id and URL nor the run's URL pass."""
    mod = _module()
    run = {"id": 9, "name": "All required checks pass", "head_sha": HEAD, "status": "completed",
           "conclusion": "success", "details_url": STRAY,
           "check_suite": {"id": 106302813422, "node_id": "CS_kwDOOm", "url": STRAY}}
    monkeypatch.setattr(mod, "_exchange", lambda method, target, authorization, payload=None: (
        200, {"total_count": 1, "check_runs": [run]}))
    monkeypatch.setattr(mod.GitHubTransport, "_installation_token", lambda self: setattr(self, "_token", DUMMY) or DUMMY)
    github = mod.GitHubTransport("read_checks", REPO)
    path = f"/repos/{REPO}/commits/{HEAD}/check-runs"
    assert github.request("GET", path, query={"filter": "latest", "per_page": 100})["data"] == {
        "total_count": 1, "check_runs": [{"id": 9, "name": "All required checks pass", "head_sha": HEAD,
                                          "status": "completed", "conclusion": "success",
                                          "check_suite": {"id": 106302813422}}]}


def test_a_check_name_outside_the_policys_characters_is_refused_before_any_socket_or_token(monkeypatch, tmp_path):
    """The review step reads each required check's runs by name, so the check runs read takes check_name, its value
    held to the characters the delivery policy's required check names use: ASCII letters and single spaces. A
    value with any other character is refused before any socket or token; each name the policy requires is sent."""
    from hermes_cli.kanban_delivery import _POLICY_FILE
    from hermes_cli.kanban_delivery_fences import load_policy

    mod = _module()
    opened = _block_sockets(monkeypatch)
    missing_key = tmp_path / "no-such-key.pem"  # minting would read it first, so a refusal here minted nothing
    required = load_policy(_POLICY_FILE.read_text(encoding="utf-8")).required_checks
    outside = ("Python tests / Run tests slice 1/12", "quality&filter=all", "quality\r\nX-Echo: 1", "quality#",
               "quality%20", "quality+", "quality-check", "quality_check", "quality.", "quality*", "qualität",
               "quality\t", "All\u00a0required checks pass", "\u212aelvin")  # a no-break space; a Kelvin sign
    for repository in required:
        transport = mod.GitHubTransport("read_checks", repository, key_path=missing_key)
        for name in outside:
            with pytest.raises(mod.GitHubTransportError) as refused:
                transport.request("GET", f"/repos/{repository}/commits/{HEAD}/check-runs",
                                  query={"filter": "latest", "check_name": name, "per_page": 100})
            assert refused.value.reason == "query_not_allowed", (repository, name)
    assert opened == []

    sent = []
    monkeypatch.setattr(mod, "_exchange", lambda method, target, authorization, payload=None: (
        sent.append(target) or (200, {"total_count": 0, "check_runs": []})))
    monkeypatch.setattr(mod.GitHubTransport, "_installation_token", lambda self: setattr(self, "_token", DUMMY) or DUMMY)
    for repository, names in required.items():
        for name in names:
            mod.GitHubTransport("read_checks", repository).request(
                "GET", f"/repos/{repository}/commits/{HEAD}/check-runs",
                query={"filter": "latest", "check_name": name, "per_page": 100})

    assert sent == [f"/repos/{repository}/commits/{HEAD}/check-runs?filter=latest&check_name={name.replace(' ', '+')}"
                    "&per_page=100" for repository, names in required.items() for name in names]
    assert {name for names in required.values() for name in names} == {"All required checks pass", "quality"}


def test_the_merge_takes_only_its_exact_body_and_passes_on_only_githubs_status(github, monkeypatch):
    """Card 5's one write: the merge of a pull request at exactly H, as a merge commit. Its one body is the
    keys sha and merge_method only, the whole sha 40 lowercase hex and the method merge; any other body is
    refused before any token or socket, for each step that may write contents. Of GitHub's answer, here a
    moved head's 409, only the status passes: its body is never read (owner rule 1 of round 2, card 142)."""
    mod = _transport_module(monkeypatch, github)
    path, merge = f"/repos/{REPO}/pulls/7/merge", {"sha": HEAD, "merge_method": "merge"}
    bodies = [None, {}, {"sha": HEAD}, {"merge_method": "merge"}, dict(merge, commit_title="merged"),
              *(dict(merge, merge_method=method) for method in ("squash", "rebase", "MERGE", None)),
              *(dict(merge, sha=sha) for sha in ("g" * 40, HEAD.upper(), "a" * 39, "a" * 41, HEAD + "\n", None, 1,
                                                 [HEAD]))]
    for step in ("publish", "merge"):
        for body in bodies:
            with pytest.raises(mod.GitHubTransportError) as refused:
                mod.GitHubTransport(step, REPO, key_path=github["key_file"]).request("PUT", path, body=body)
            assert refused.value.reason == "body_not_allowed", (step, body)
    assert github["calls"] == [] and github["token_requests"] == []
    reads, read = [], http.client.HTTPResponse.read  # the status of each answer whose body is read
    monkeypatch.setattr(http.client.HTTPResponse, "read", lambda self, *a: reads.append(self.status) or read(self, *a))

    answer = mod.GitHubTransport("merge", REPO, key_path=github["key_file"]).request("PUT", path, body=merge)

    assert github["calls"] == [("PUT", path)] and github["merges"] == [merge]
    assert (answer, reads) == ({"status": 409, "data": None}, [201])  # the token's answer read, the merge's never


@pytest.mark.parametrize("status", [302, 404, 409, 422, 500])
def test_a_non_2xx_answer_nested_too_deep_to_parse_returns_its_status_on_every_other_endpoint(github, monkeypatch,
                                                                                               status):
    """Owner rule 2 of round 2 (card 142): every endpoint but the merge keeps the base behaviour for an answer
    that is not 2xx: the status decides first and the body is not parsed, so a JSON body nested deeper than any
    parser recurses raises no error and passes nothing on."""
    mod = _transport_module(monkeypatch, github)
    transport = mod.GitHubTransport("publish", REPO, key_path=github["key_file"])
    github["nested"] = status
    sent = [("GET", f"/repos/{REPO}/pulls/7", None), ("PATCH", f"/repos/{REPO}/pulls/7", {"state": "closed"}),
            ("GET", f"/repos/{REPO}/pulls/7/reviews", None), ("GET", f"/repos/{REPO}/git/ref/heads/card-1", None)]

    answers = [transport.request(method, path, body=body) for method, path, body in sent]

    assert answers == [{"status": status, "data": None}] * len(sent)
    assert github["calls"] == [(method, path) for method, path, body in sent]


def test_the_reviews_read_says_only_whether_github_names_a_next_page(github, monkeypatch):
    """The fenced reviews read keeps one fact of the answer's Link header, whether it names a next page
    (rel="next"): True when it does, False when it names none or sends no Link header, None when it cannot be read.
    The header itself, its URLs and the token they carry included, never comes back."""
    mod = _transport_module(monkeypatch, github)
    transport = mod.GitHubTransport("publish", REPO, key_path=github["key_file"])

    answers = [transport.request("GET", f"/repos/{REPO}/pulls/{number}/reviews", query={"per_page": 100, "page": 2})
               for number in (7, 8, 9, 10)]

    assert answers == [{"status": 200, "data": [{"user": {"login": "b"}, "state": "APPROVED", "commit_id": HEAD,
                                                 "body": ""}], "next_page": more} for more in (True, False, False, None)]


# ---- The two fact reads and the classification projection (outside-cause card) ----

FILES = "/repos/{repo}/pulls/{number}/files"
CHECK_RUN = "/repos/{repo}/check-runs/{id}"


def _answering(monkeypatch, answers):
    """The transport with its one network function replaced: ``answers`` maps a request target (path and query) to
    ``(status, value, next_page)``; every request is kept. The token is the stand-in's, set where production sets it."""
    mod = _module()
    sent = []

    def exchange(method, target, authorization, payload=None):
        sent.append((method, target))
        return answers[target] if target in answers else (404, None, False)

    monkeypatch.setattr(mod, "_exchange", exchange)
    monkeypatch.setattr(mod.GitHubTransport, "_installation_token", lambda self: setattr(self, "_token", TOKEN) or TOKEN)
    return mod, sent


def test_the_check_run_and_pull_files_reads_are_the_read_checks_step_alone(monkeypatch, tmp_path):
    mod = _module()
    entries = {(e.method, e.template): e for e in mod.REST_ALLOWLIST}
    assert entries[("GET", CHECK_RUN)].steps == ("read_checks",) and entries[("GET", FILES)].steps == ("read_checks",)
    assert [e.template for e in mod.REST_ALLOWLIST if e.steps is not None] == [CHECK_RUN, FILES]
    opened = []
    monkeypatch.setattr(socket, "socket", lambda *a, **k: opened.append(a) or pytest.fail("a socket was created"))
    monkeypatch.setattr(socket, "create_connection", lambda *a, **k: opened.append(a) or pytest.fail("a socket was created"))
    missing_key = tmp_path / "no-such-key.pem"
    for step in mod.STEP_PERMISSIONS:
        if step == "read_checks":
            continue
        transport = mod.GitHubTransport(step, REPO, key_path=missing_key)
        for path in (f"/repos/{REPO}/check-runs/9", f"/repos/{REPO}/pulls/7/files"):
            with pytest.raises(mod.GitHubTransportError) as refused:
                transport.request("GET", path)
            assert refused.value.reason == "step_not_permitted", (step, path)
    transport = mod.GitHubTransport("read_checks", REPO, key_path=missing_key)
    for method, path in [("GET", f"/repos/{SIBLING}/check-runs/9"), ("GET", f"/repos/{SIBLING}/pulls/7/files"),
                         ("GET", f"/repos/{REPO}/check-runs/09"), ("GET", f"/repos/{REPO}/pulls/0/files"),
                         ("GET", f"/repos/{REPO}/pulls/7/files/"), ("POST", f"/repos/{REPO}/check-runs/9"),
                         ("PATCH", f"/repos/{REPO}/check-runs/9"), ("PUT", f"/repos/{REPO}/pulls/7/files"),
                         ("DELETE", f"/repos/{REPO}/pulls/7/files"), ("GET", f"/repos/{REPO}/check-runs/9/rerequest")]:
        with pytest.raises(mod.GitHubTransportError) as refused:
            transport.request(method, path)
        assert refused.value.reason == "endpoint_not_allowed", (method, path)
    for query in ({"per_page": "101"}, {"filter": "latest"}, {"page": "0"}, {"per_page": "0"}):
        with pytest.raises(mod.GitHubTransportError) as refused:
            transport.request("GET", f"/repos/{REPO}/pulls/7/files", query=query)
        assert refused.value.reason == "query_not_allowed", query
    assert opened == []


def test_the_classification_projection_is_for_the_read_checks_step_and_its_fact_endpoints_only(monkeypatch):
    mod, sent = _answering(monkeypatch, {})
    for step in mod.STEP_PERMISSIONS:
        if step == "read_checks":
            continue
        transport = mod.GitHubTransport(step, REPO)
        with pytest.raises(mod.GitHubTransportError) as refused:
            transport.request("GET", f"/repos/{REPO}/pulls/7", facts=True)
        assert refused.value.reason == "step_not_permitted", step
    transport = mod.GitHubTransport("read_checks", REPO)
    for method, path, body in [("GET", f"/repos/{REPO}/actions/jobs/9/logs", None),
                               ("GET", f"/repos/{REPO}/pulls/7/reviews", None), ("GET", f"/repos/{REPO}/pulls", None),
                               ("PATCH", f"/repos/{REPO}/pulls/7", {"state": "closed"})]:
        with pytest.raises(mod.GitHubTransportError) as refused:
            transport.request(method, path, body=body, facts=True)
        assert refused.value.reason == "step_not_permitted", path
    assert sent == []


def test_the_projection_for_classification_keeps_only_validated_fields_and_tells_the_next_page(monkeypatch):
    run = {"id": 31, "head_sha": HEAD, "name": "quality", "status": "completed", "conclusion": "cancelled",
           "check_suite": {"id": 7, "url": TOKEN, "app": {"slug": TOKEN}}, "output": {"annotations_count": 0, "title": TOKEN},
           "html_url": TOKEN, "details_url": TOKEN}
    path = f"/repos/{REPO}/commits/{HEAD}/check-runs"
    target = f"{path}?filter=latest&check_name=quality&per_page=100"
    mod, sent = _answering(monkeypatch, {target: (200, {"total_count": 1, "check_runs": [run, "x", None]}, True)})
    answer = mod.GitHubTransport("read_checks", REPO).request(
        "GET", path, query={"filter": "latest", "check_name": "quality", "per_page": 100}, facts=True)
    assert answer == {"status": 200, "next_page": True, "data": {"total_count": 1, "check_runs": [
        {"id": 31, "head_sha": HEAD, "name": "quality", "status": "completed", "conclusion": "cancelled",
         "check_suite": {"id": 7}, "output": {"annotations_count": 0}}, None, None]}}
    assert TOKEN not in repr(answer) and sent == [("GET", target)]


@pytest.mark.parametrize("value", [TOKEN, "ghs_Zq81Lw0Xp3Tn", "t" * 257, "t" * 5000])
def test_a_string_the_standard_projection_would_change_is_unavailable_whole_and_never_passed_on(monkeypatch, value):
    path = f"/repos/{REPO}/check-runs/9/annotations"
    mod, _ = _answering(monkeypatch, {path: (200, [{"title": "Failed test", "message": value, "annotation_level": "failure"}], False)})
    answer = mod.GitHubTransport("read_checks", REPO).request("GET", path, facts=True)
    assert answer["data"] == [{"title": "Failed test", "message": None, "level": "failure"}]
    assert TOKEN not in repr(answer) and "ghs_" not in repr(answer) and "t" * 257 not in repr(answer)


def test_a_string_at_the_size_limit_passes_whole_and_one_character_more_does_not(monkeypatch):
    whole, longer = "tests/a.py::test_" + "t" * (256 - len("tests/a.py::test_")), "t" * 257
    path = f"/repos/{REPO}/check-runs/9/annotations"
    mod, _ = _answering(monkeypatch, {path: (200, [
        {"title": "Failed test", "message": whole, "annotation_level": "failure"},
        {"title": "Failed test", "message": longer, "annotation_level": "failure"}], False)})
    messages = [n["message"] for n in mod.GitHubTransport("read_checks", REPO).request("GET", path, facts=True)["data"]]
    assert len(whole) == 256 and messages == [whole, None]


def test_a_field_of_the_wrong_type_or_absent_is_none_and_an_unreadable_answer_gives_no_data(monkeypatch):
    path = f"/repos/{REPO}/pulls/7"
    mod, _ = _answering(monkeypatch, {
        path: (200, {"number": "7", "state": 5, "mergeable": "true", "changed_files": True, "head": [], "base": {"sha": 1}}, False),
        f"/repos/{REPO}/pulls/8": (500, None, False), f"/repos/{REPO}/pulls/9": (200, [], False)})
    transport = mod.GitHubTransport("read_checks", REPO)
    assert transport.request("GET", path, facts=True)["data"] == {
        "number": None, "state": None, "mergeable": None, "changed_files": None,
        "head": {"sha": None}, "base": {"sha": None}}
    assert transport.request("GET", f"/repos/{REPO}/pulls/8", facts=True) == {"status": 500, "data": None, "next_page": False}
    assert transport.request("GET", f"/repos/{REPO}/pulls/9", facts=True)["data"] is None


def test_a_job_row_whose_check_run_url_names_another_repository_or_thing_is_unavailable(monkeypatch):
    path = f"/repos/{REPO}/actions/runs/5/jobs"
    row = {"id": 31, "run_id": 5, "run_attempt": 1, "head_sha": HEAD, "name": "quality", "status": "completed",
           "conclusion": "cancelled", "steps": [{"number": 1, "name": "Run npm ci", "status": "completed", "conclusion": "cancelled"}]}
    ok = f"https://api.github.com/repos/{REPO}/check-runs/31"
    rows = [dict(row, check_run_url=ok), dict(row, check_run_url=f"https://api.github.com/repos/{SIBLING}/check-runs/31"),
            dict(row, check_run_url=f"https://api.github.com/repos/{REPO}/check-runs/31/annotations"),
            dict(row, check_run_url=f"https://evil.example/repos/{REPO}/check-runs/31"), dict(row, check_run_url=5), dict(row)]
    mod, _ = _answering(monkeypatch, {path + "?filter=latest&per_page=100": (200, {"total_count": 6, "jobs": rows}, False)})
    answer = mod.GitHubTransport("read_checks", REPO).request(
        "GET", path, query={"filter": "latest", "per_page": 100}, facts=True)
    jobs = answer["data"]["jobs"]
    assert [job["check_run_id"] if job else "unavailable" for job in jobs] == [31, "unavailable", "unavailable", "unavailable", "unavailable", None]
    assert jobs[0]["steps"] == [{"number": 1, "name": "Run npm ci", "status": "completed", "conclusion": "cancelled"}]
    assert jobs[0]["run_attempt"] == 1


@pytest.mark.parametrize("attempt", [True, False, "1", "", 1.0, 1.5, [1], {"n": 1}, "2"],
                         ids=["true", "false", "text_1", "empty", "float_1", "float_1_5", "list", "map", "text_2"])
def test_a_job_row_that_supplies_a_run_attempt_that_is_not_an_integer_is_unavailable_not_absent(monkeypatch, attempt):
    """Round 3 finding 8: the run attempt is optional, so an absent or null one is no evidence (None); a supplied one
    that is not an integer is never the same None. The row is unavailable, as one with a bad check run url is, and
    a supplied integer is kept for the reader to compare with its run."""
    path = f"/repos/{REPO}/actions/runs/5/jobs"
    row = {"id": 31, "run_id": 5, "head_sha": HEAD, "name": "quality", "status": "completed", "conclusion": "cancelled",
           "check_run_url": f"https://api.github.com/repos/{REPO}/check-runs/31",
           "steps": [{"number": 1, "name": "Run npm ci", "status": "completed", "conclusion": "cancelled"}]}
    rows = [dict(row, run_attempt=attempt), dict(row), dict(row, run_attempt=None), dict(row, run_attempt=2),
            dict(row, run_attempt=0)]
    mod, _ = _answering(monkeypatch, {path + "?filter=latest&per_page=100": (200, {"total_count": 5, "jobs": rows}, False)})
    answer = mod.GitHubTransport("read_checks", REPO).request(
        "GET", path, query={"filter": "latest", "per_page": 100}, facts=True)
    jobs = answer["data"]["jobs"]

    assert [job["run_attempt"] if job else "unavailable" for job in jobs] == ["unavailable", None, None, 2, 0]


def _run_listing(monkeypatch, rows, **option):
    """The workflow runs listing of ``rows`` as the transport answers it: ``option`` is ``facts=True`` for the
    classification projection and nothing for the standard one."""
    path = f"/repos/{REPO}/actions/runs"
    target = f"{path}?head_sha={HEAD}&per_page=100&page=1"
    mod, sent = _answering(monkeypatch, {target: (200, {"total_count": len(rows), "workflow_runs": rows}, False)})
    answer = mod.GitHubTransport("read_checks", REPO).request(
        "GET", path, query={"head_sha": HEAD, "per_page": 100, "page": 1}, **option)
    assert answer["status"] == 200 and sent == [("GET", target)]
    return answer


ACTIVE_RUN = {"id": 9, "head_sha": HEAD, "status": "in_progress", "run_attempt": 1}
UNUSABLE_CONCLUSIONS = [5, 0, -1, True, False, 1.5, ["success"], {"v": "success"}, "c" * 257, "c" * 5000, TOKEN,
                        "ghs_Zq81Lw0Xp3Tn"]


@pytest.mark.parametrize("conclusion", UNUSABLE_CONCLUSIONS,
                         ids=["int", "zero", "negative", "true", "false", "float", "list", "dict", "text_257", "text_5000",
                              "credential", "credential_shaped"])
def test_a_workflow_run_conclusion_the_projection_cannot_pass_on_whole_is_left_out_not_made_the_null_of_an_active_run(
        monkeypatch, conclusion):
    """Round 4 finding 1 (points 12, 14 and 27(b,d)): an explicit JSON null is the one value that says a run has no
    conclusion yet; a conclusion that is of the wrong type, past the size limit or one the standard projection
    would change is unavailable evidence, and the row says so by carrying no conclusion at all."""
    (row,) = _run_listing(monkeypatch, [dict(ACTIVE_RUN, conclusion=conclusion)], facts=True)["data"]["workflow_runs"]
    assert row == {"id": 9, "head_sha": HEAD, "status": "in_progress", "run_attempt": 1}


def test_a_workflow_run_row_without_a_conclusion_key_carries_none_and_an_explicit_null_carries_it_as_none(monkeypatch):
    rows = _run_listing(monkeypatch, [dict(ACTIVE_RUN), dict(ACTIVE_RUN, id=10, conclusion=None)],
                        facts=True)["data"]["workflow_runs"]
    assert rows == [{"id": 9, "head_sha": HEAD, "status": "in_progress", "run_attempt": 1},
                    {"id": 10, "head_sha": HEAD, "status": "in_progress", "run_attempt": 1, "conclusion": None}]
    assert "conclusion" not in rows[0] and "conclusion" in rows[1]


@pytest.mark.parametrize("conclusion", ["success", "cancelled", "failure", "", "concluded_" + "x" * 246, "ü日本"],
                         ids=["success", "cancelled", "failure", "empty", "text_256", "multibyte"])
def test_a_workflow_run_conclusion_that_is_text_the_projection_keeps_whole_stays_exactly_as_sent(monkeypatch, conclusion):
    assert len(conclusion) <= 256
    (row,) = _run_listing(monkeypatch, [dict(ACTIVE_RUN, status="completed", conclusion=conclusion)],
                          facts=True)["data"]["workflow_runs"]
    assert row == {"id": 9, "head_sha": HEAD, "status": "completed", "run_attempt": 1, "conclusion": conclusion}


def test_a_workflow_run_conclusion_with_a_nul_is_never_an_explicit_null(monkeypatch):
    (row,) = _run_listing(monkeypatch, [dict(ACTIVE_RUN, conclusion="suc\x00cess")], facts=True)["data"]["workflow_runs"]
    assert row.get("conclusion", "left out") == "suc\x00cess" or "conclusion" not in row


def test_each_workflow_run_row_of_a_listing_is_projected_on_its_own_conclusion(monkeypatch):
    rows = [dict(ACTIVE_RUN, id=1, conclusion=None), dict(ACTIVE_RUN, id=2), dict(ACTIVE_RUN, id=3, conclusion=7), "x",
            dict(ACTIVE_RUN, id=4, status="completed", conclusion="cancelled"), None,
            dict(ACTIVE_RUN, id=5, conclusion="c" * 300), dict(ACTIVE_RUN, id=6, conclusion=None)]
    shaped = _run_listing(monkeypatch, rows, facts=True)["data"]["workflow_runs"]
    assert [None if row is None else (row["id"], row.get("conclusion", "left out")) for row in shaped] == [
        (1, None), (2, "left out"), (3, "left out"), None, (4, "cancelled"), None, (5, "left out"), (6, None)]


def test_the_standard_projection_of_a_workflow_runs_listing_is_what_it_was_without_the_option(monkeypatch):
    """The option changes nothing for a caller that does not give it: a missing conclusion stays missing, an integer
    one stays an integer, a long one is cut and a credential is redacted, byte for byte as before round 4."""
    base = {"head_sha": HEAD, "run_attempt": 1, "html_url": TOKEN}
    rows = [dict(base, id=1, status="completed", conclusion="cancelled"), dict(base, id=2, status="in_progress", conclusion=None),
            dict(base, id=3, status="in_progress"), dict(base, id=4, status="in_progress", conclusion=5),
            dict(base, id=5, status="in_progress", conclusion="c" * 300), dict(base, id=6, status="in_progress", conclusion=TOKEN)]
    answer = _run_listing(monkeypatch, rows)
    assert answer == {"status": 200, "data": {"total_count": 6, "workflow_runs": [
        {"id": 1, "head_sha": HEAD, "status": "completed", "conclusion": "cancelled", "run_attempt": 1},
        {"id": 2, "head_sha": HEAD, "status": "in_progress", "conclusion": None, "run_attempt": 1},
        {"id": 3, "head_sha": HEAD, "status": "in_progress", "run_attempt": 1},
        {"id": 4, "head_sha": HEAD, "status": "in_progress", "conclusion": 5, "run_attempt": 1},
        {"id": 5, "head_sha": HEAD, "status": "in_progress", "conclusion": "c" * 256, "run_attempt": 1},
        {"id": 6, "head_sha": HEAD, "status": "in_progress", "conclusion": "[redacted]", "run_attempt": 1}]}}
    assert "next_page" not in answer and TOKEN not in repr(answer)


def test_the_pull_files_and_check_run_answers_carry_names_and_counts_only(monkeypatch):
    files, run = f"/repos/{REPO}/pulls/7/files", f"/repos/{REPO}/check-runs/31"
    mod, sent = _answering(monkeypatch, {
        files + "?per_page=100&page=2": (200, [{"filename": "a/ü日本.py", "previous_filename": "b.py", "patch": TOKEN, "sha": TOKEN},
                                              {"filename": "c.py", "status": "added", "blob_url": TOKEN}], True),
        run: (200, {"id": 31, "head_sha": HEAD, "name": "quality", "status": "completed", "conclusion": "failure",
                    "output": {"annotations_count": 0, "summary": TOKEN}, "check_suite": {"id": 1}}, False)})
    transport = mod.GitHubTransport("read_checks", REPO)
    listed = transport.request("GET", files, query={"per_page": 100, "page": 2}, facts=True)
    assert listed == {"status": 200, "next_page": True, "data": [
        {"filename": "a/ü日本.py", "previous_filename": "b.py"}, {"filename": "c.py"}]}
    one = transport.request("GET", run, facts=True)["data"]
    assert one["output"] == {"annotations_count": 0} and one["id"] == 31 and TOKEN not in repr((listed, one))


def _listed_files(monkeypatch, rows):
    """The classification read of a pull request's files, for the page ``rows`` that GitHub answers."""
    path = f"/repos/{REPO}/pulls/7/files"
    mod, sent = _answering(monkeypatch, {path: (200, rows, False)})
    answer = mod.GitHubTransport("read_checks", REPO).request("GET", path, facts=True)
    assert answer["status"] == 200 and answer["next_page"] is False and sent == [("GET", path)]
    return answer["data"]


def test_a_renamed_file_row_without_previous_filename_projects_it_as_none_and_keeps_the_filename(monkeypatch):
    row = {"filename": "src/new.py", "status": "renamed", "additions": 0, "changes": 0, "sha": HEAD}
    assert _listed_files(monkeypatch, [row]) == [{"filename": "src/new.py", "previous_filename": None}]


@pytest.mark.parametrize("previous, current", [
    ("src/old.py", "src/new.py"), ("src/ü/é.py", "src/ü/é2.py"), ("a/ü日本.py", "b/日本ü.py"),
    ("ü" * 256, "é" * 256)], ids=["ascii", "latin", "cjk", "256_multibyte_characters"])
def test_a_renamed_file_row_with_both_paths_projects_both_exactly(monkeypatch, previous, current):
    row = {"filename": current, "previous_filename": previous, "status": "renamed"}
    assert _listed_files(monkeypatch, [row]) == [{"filename": current, "previous_filename": previous}]


def test_a_renamed_file_row_path_at_the_size_limit_passes_whole_and_one_character_more_does_not(monkeypatch):
    whole, longer = "p/" + "a" * 254, "p/" + "a" * 255
    assert (len(whole), len(longer)) == (256, 257)
    rows = _listed_files(monkeypatch, [
        {"filename": whole, "previous_filename": whole, "status": "renamed"},
        {"filename": "n.py", "previous_filename": longer, "status": "renamed"},
        {"filename": longer, "previous_filename": "o.py", "status": "renamed"}])
    assert rows == [{"filename": whole, "previous_filename": whole}, {"filename": "n.py", "previous_filename": None},
                    {"filename": None, "previous_filename": "o.py"}]
    assert longer not in repr(rows)


@pytest.mark.parametrize("previous", [None, 5, True, 1.5, ["old.py"], {"path": "old.py"}, "p" * 257, "p" * 5000],
                         ids=["null", "int", "bool", "float", "list", "dict", "257_chars", "5000_chars"])
def test_a_renamed_file_row_whose_previous_filename_is_not_a_usable_string_projects_it_as_none(monkeypatch, previous):
    row = {"filename": "new.py", "previous_filename": previous, "status": "renamed"}
    assert _listed_files(monkeypatch, [row]) == [{"filename": "new.py", "previous_filename": None}]


@pytest.mark.parametrize("secret", [TOKEN, BASIC, STRAY], ids=["token", "basic_form", "stray_token"])
def test_a_renamed_file_row_whose_previous_filename_holds_a_credential_projects_it_as_none_and_leaks_nothing(
        monkeypatch, secret):
    row = {"filename": "src/new.py", "previous_filename": f"src/{secret}.py", "status": "renamed"}
    rows = _listed_files(monkeypatch, [row])
    assert rows == [{"filename": "src/new.py", "previous_filename": None}]
    assert secret not in repr(rows) and "[redacted]" not in repr(rows) and "ghs_" not in repr(rows)


@pytest.mark.parametrize("previous", ["", "src/a\x00b.py"], ids=["empty", "nul"])
def test_a_renamed_file_row_previous_filename_the_standard_projection_leaves_whole_passes_unchanged(
        monkeypatch, previous):
    row = {"filename": "src/new.py", "previous_filename": previous, "status": "renamed"}
    assert _listed_files(monkeypatch, [row]) == [{"filename": "src/new.py", "previous_filename": previous}]


@pytest.mark.parametrize("extra", [{}, {"status": "modified"}, {"status": "added"}, {"status": "removed"},
                                   {"status": "copied"}, {"status": "changed"}, {"status": "unchanged"}],
                         ids=["no_status", "modified", "added", "removed", "copied", "changed", "unchanged"])
def test_a_file_row_that_is_not_a_rename_has_no_previous_filename_unless_github_sent_the_key(monkeypatch, extra):
    rows = _listed_files(monkeypatch, [
        {"filename": "a.py", **extra}, {"filename": "b.py", "previous_filename": "a.py", **extra},
        {"filename": "c.py", "previous_filename": 5, **extra}])
    assert rows == [{"filename": "a.py"}, {"filename": "b.py", "previous_filename": "a.py"},
                    {"filename": "c.py", "previous_filename": None}]


@pytest.mark.parametrize("status", ["Renamed", "RENAMED", "renamed ", " renamed", "renamed\n", "rename", "", None, 1,
                                    True, 1.5, ["renamed"], {"renamed": True}],
                         ids=["capitalised", "upper", "trailing_space", "leading_space", "newline", "stem", "empty",
                              "null", "int", "bool", "float", "list", "dict"])
def test_a_status_that_is_not_exactly_renamed_does_not_force_the_previous_filename(monkeypatch, status):
    rows = _listed_files(monkeypatch, [{"filename": "a.py", "status": status},
                                       {"filename": "b.py", "previous_filename": "a.py", "status": status}])
    assert rows == [{"filename": "a.py"}, {"filename": "b.py", "previous_filename": "a.py"}]


def test_each_file_row_of_a_page_is_projected_on_its_own_status_and_never_carries_it(monkeypatch):
    rows = [{"filename": "a.py", "status": "renamed"}, "x",
            {"filename": "b.py", "previous_filename": "a0.py", "status": "renamed"},
            {"filename": "c.py", "status": "modified"}, None,
            {"filename": "d.py", "previous_filename": TOKEN, "status": "renamed"}, {"status": "renamed"}]
    assert _listed_files(monkeypatch, rows) == [
        {"filename": "a.py", "previous_filename": None}, None, {"filename": "b.py", "previous_filename": "a0.py"},
        {"filename": "c.py"}, None, {"filename": "d.py", "previous_filename": None},
        {"filename": None, "previous_filename": None}]


def test_the_existing_projection_of_every_endpoint_is_what_it_was_without_the_option(github, monkeypatch):
    mod = _transport_module(monkeypatch, github)
    read = mod.GitHubTransport("read_checks", REPO, key_path=github["key_file"])
    annotations = read.request("GET", f"/repos/{REPO}/check-runs/9/annotations")
    assert [sorted(note) for note in annotations["data"]] == [["message", "title"]] * 2 and "next_page" not in annotations
    pull = read.request("GET", f"/repos/{REPO}/pulls/7")
    assert "next_page" not in pull and pull["data"]["head"] == {"sha": HEAD, "ref": "[redacted]"}


# ---- The shared receiver judges the whole message, and passes nothing on from a defective one ----
# Each case runs the real _exchange over scripted bytes. http.client alone accepts a sign or underscore in the status code or the
# length, a bare LF as a line end, a name with a space, a body without framing, a lax chunk decoder and the last of two equal keys.

BODY = b'{"number": 7, "state": "open"}'
VALUE = {"number": 7, "state": "open"}
SIZE = len(BODY)
SIZED = b"Content-Length: %d\r\n" % SIZE
OK = b"HTTP/1.1 200 OK\r\n"
CHUNKED = b"Transfer-Encoding: chunked\r\n"
READ = (200, VALUE, False)  # what an intact answer with BODY comes to: its status, its value, no next page


class _Stream(io.BytesIO):
    """The bytes the connection reads and then the end of the stream; close() keeps how far they were read."""

    def close(self):
        if not self.closed:
            self.read_to = self.tell()
        super().close()


class _Dying(_Stream):
    """As _Stream, but a read the script cannot fill raises instead of meeting the end of the stream."""

    def readline(self, limit=-1):
        line = super().readline(limit)
        if not line.endswith(b"\n") and (limit < 0 or len(line) < limit):
            raise ConnectionResetError("reset")
        return line

    def read(self, size=-1):
        data = super().read(size)
        if size is None or size < 0 or len(data) < size:
            raise ConnectionResetError("reset")
        return data


class _WireSocket:
    def __init__(self, answer, stream):
        self.sent, self.answer, self.stream = b"", answer, stream

    def sendall(self, data):
        self.sent += data

    def makefile(self, mode, *args, **kwargs):
        self.reading = self.stream(self.answer(self.sent) if callable(self.answer) else self.answer)
        return self.reading

    def close(self):
        pass


def _wire(monkeypatch, *answers, stream=_Stream):
    """The connection seam answering one request per scripted answer (bytes, or a function of the request's bytes); the
    sockets it opened come back."""
    queue, opened = list(answers), []

    class Connection(http.client.HTTPConnection):
        def connect(self):
            self.sock = _WireSocket(queue.pop(0), stream)
            opened.append(self.sock)

    monkeypatch.setattr(_module(), "_connect", lambda: Connection("github.invalid", timeout=5))
    return opened


def _over(monkeypatch, answer, method="GET", target=f"/repos/{REPO}/pulls/7", stream=_Stream):
    """What the real receiver makes of `answer`: its (status, value, next page), or the reason of the error it raises."""
    mod, opened = _module(), _wire(monkeypatch, answer, stream=stream)
    try:
        outcome = mod._exchange(method, target, f"Bearer {TOKEN}")
    except mod.GitHubTransportError as refused:
        outcome = refused.reason
    assert len(opened) == 1
    return outcome


def _framed(status=OK, fields=SIZED, end=b"\r\n", body=BODY):
    return status + fields + end + body


STATUS_LINES = {  # a complete line that is no status line, ahead of an intact head and body
    "sign": b"HTTP/1.1 +200 OK\r\n", "underscore": b"HTTP/1.1 2_00 OK\r\n", "minus": b"HTTP/1.1 -200 OK\r\n",
    "leading-zero": b"HTTP/1.1 020 OK\r\n", "four-digits": b"HTTP/1.1 2000 OK\r\n", "two-digits": b"HTTP/1.1 20 OK\r\n",
    "letters": b"HTTP/1.1 abc OK\r\n", "non-ascii-digits": "HTTP/1.1 ٢٠٠ OK\r\n".encode(),
    "no-blank-after-the-code": b"HTTP/1.1 200\r\n", "two-blanks-before-the-code": b"HTTP/1.1  200 OK\r\n",
    "no-blank-before-the-code": b"HTTP/1.1200 OK\r\n", "lower-case-protocol": b"http/1.1 200 OK\r\n",
    "other-protocol": b"HTTP/2 200 OK\r\n", "other-version": b"HTTP/1.10 200 OK\r\n", "leading-blank": b" HTTP/1.1 200 OK\r\n",
    "nul-in-the-reason": b"HTTP/1.1 200 O\x00K\r\n", "bare-cr-in-the-reason": b"HTTP/1.1 200 O\rK\r\n",
    "bare-lf-end": b"HTTP/1.1 200 OK\n", "bare-cr-joins-the-next-line": b"HTTP/1.1 200 OK\r",
    "html": b"<html>Bad gateway</html>\r\n", "empty-line": b"\r\n", "over-long": b"HTTP/1.1 200 " + b"x" * 70000 + b"\r\n"}
LINE_ENDS = {  # a head whose line ends are not all CR LF
    "field-line-ends-in-a-bare-lf": b"HTTP/1.1 200 OK\r\nContent-Length: %d\n\r\n" % SIZE + BODY,
    "blank-line-is-a-bare-lf": OK + SIZED + b"\n" + BODY,
    "every-line-ends-in-a-bare-lf": b"HTTP/1.1 200 OK\nContent-Length: %d\n\n" % SIZE + BODY,
    "second-field-ends-in-a-bare-lf": OK + b"X-A: 1\n" + SIZED + b"\r\n" + BODY,
    "bare-cr-joins-two-fields": OK + b"X-A: 1\r" + SIZED + b"\r\n" + BODY,
    "bare-cr-before-the-crlf": OK + b"X-A: 1\r\r\n" + SIZED + b"\r\n" + BODY}
FIELD_LINES = {  # one line that is no field line, among intact fields
    "space-in-the-name": b"X A: 1\r\n", "space-before-the-colon": b"X-A : 1\r\n", "tab-in-the-name": b"X\tA: 1\r\n",
    "empty-name": b": 1\r\n", "no-colon": b"X-A 1\r\n", "folded-line": b"X-A: 1\r\n continued\r\n",
    "folded-line-after-a-tab": b"X-A: 1\r\n\tcontinued\r\n", "nul-in-the-value": b"X-A: 1\x002\r\n",
    "control-in-the-value": b"X-A: 1\x012\r\n", "del-in-the-value": b"X-A: 1\x7f2\r\n",
    "non-ascii-name": "X-é: 1\r\n".encode(), "envelope-line": b"From a@b.example Mon Jan  1 00:00:00 2024\r\n",
    "over-long": b"X-A: " + b"x" * 70000 + b"\r\n"}
SOUND_HEADS = {  # legal spellings of an intact head: each is accepted
    "reason-phrase": (OK, SIZED), "empty-reason-after-the-blank": (b"HTTP/1.1 200 \r\n", SIZED),
    "http-1-0": (b"HTTP/1.0 200 OK\r\n", SIZED), "reason-with-bytes-above-ascii": (b"HTTP/1.1 200 caf\xc3\xa9\r\n", SIZED),
    "reason-with-a-tab": (b"HTTP/1.1 200 O\tK\r\n", SIZED), "lower-case-name": (OK, b"content-length: %d\r\n" % SIZE),
    "upper-case-name": (OK, b"CONTENT-LENGTH: %d\r\n" % SIZE), "mixed-case-name": (OK, b"cOnTeNt-LeNgTh: %d\r\n" % SIZE),
    "leading-zeros": (OK, b"Content-Length: 000%d\r\n" % SIZE), "blanks-around-the-value": (OK, b"Content-Length: \t %d \t\r\n" % SIZE),
    "no-blank-after-the-colon": (OK, b"Content-Length:%d\r\n" % SIZE),
    "other-fields-first": (OK, b"Server: github.com\r\nX-Empty:\r\nX-Echo: " + TOKEN.encode() + b"\r\n" + SIZED),
    "field-value-with-bytes-above-ascii": (OK, b"X-Note: caf\xc3\xa9\r\n" + SIZED),
    "ninety-nine-fields": (OK, b"".join(b"X-%d: 1\r\n" % n for n in range(98)) + SIZED),
    "interim-reply-first": (b"HTTP/1.1 100 Continue\r\n\r\n" + OK, SIZED)}


@pytest.mark.parametrize("status", STATUS_LINES.values(), ids=STATUS_LINES)
def test_a_status_line_that_is_not_exactly_one_is_refused_whatever_follows(monkeypatch, status):
    assert _over(monkeypatch, _framed(status=status)) == "bad_response"


@pytest.mark.parametrize("answer", LINE_ENDS.values(), ids=LINE_ENDS)
def test_a_head_with_a_line_that_does_not_end_in_cr_lf_is_refused(monkeypatch, answer):
    assert _over(monkeypatch, answer) == "bad_response"


@pytest.mark.parametrize("line", FIELD_LINES.values(), ids=FIELD_LINES)
def test_a_line_of_the_head_that_is_no_field_line_is_refused_before_the_framing_is_looked_at(monkeypatch, line):
    assert _over(monkeypatch, OK + line + SIZED + b"\r\n" + BODY) == "bad_response"
    assert _over(monkeypatch, OK + SIZED + line + b"\r\n" + BODY) == "bad_response"
    assert _over(monkeypatch, OK + line + b"\r\n" + BODY) == "bad_response"  # and where it stands in place of the framing


def test_a_length_field_whose_name_holds_a_space_frames_nothing(monkeypatch):
    assert _over(monkeypatch, OK + b"Content Length: %d\r\n\r\n" % SIZE + BODY) == "bad_response"


def test_a_head_of_a_hundred_fields_is_refused_and_a_section_of_a_hundred_lines_is_not(monkeypatch):
    assert _over(monkeypatch, OK + b"".join(b"X-%d: 1\r\n" % n for n in range(99)) + SIZED + b"\r\n" + BODY) == "bad_response"
    assert _over(monkeypatch, OK + b"".join(b"X-%d: 1\r\n" % n for n in range(98)) + SIZED + b"\r\n" + BODY) == READ


@pytest.mark.parametrize("status,fields", SOUND_HEADS.values(), ids=SOUND_HEADS)
def test_every_legal_spelling_of_an_intact_head_is_accepted(monkeypatch, status, fields):
    assert _over(monkeypatch, _framed(status=status, fields=fields)) == READ


def _chunks(*pieces, last=b"0\r\n\r\n"):
    return b"".join(b"%x\r\n%s\r\n" % (len(piece), piece) for piece in pieces) + last


LENGTHS = {  # a Content-Length value that is no plain run of ASCII digits, over a body of exactly SIZE bytes
    "minus-one": b"-1", "minus-zero": b"-0", "sign": b"+%d" % SIZE, "underscore": b"0_%d" % SIZE, "hex": b"0x%x" % SIZE,
    "float": b"%d.0" % SIZE, "exponent": b"3e1", "empty": b"", "digits-and-a-letter": b"%dx" % SIZE,
    "digits-blank-digits": b"3 0", "list": b"%d, %d" % (SIZE, SIZE), "quoted": b'"%d"' % SIZE,
    "non-ascii-digits": "٣٠".encode(), "full-width-digits": "３０".encode()}
REPEATED_LENGTHS = {  # two Content-Length fields, even when they agree
    "different": (SIZED, b"Content-Length: %d\r\n" % (SIZE + 1)), "different-the-shorter-first": (
        b"Content-Length: %d\r\n" % (SIZE - 1), SIZED),
    "equal": (SIZED, SIZED), "other-letter-case": (SIZED, b"content-length: %d\r\n" % SIZE),
    "one-empty": (SIZED, b"Content-Length:\r\n"), "another-field-between": (SIZED, b"X-A: 1\r\n" + SIZED)}
CODINGS = {  # a head that is not exactly one Transfer-Encoding of chunked (the body is chunked, whatever the head says)
    "chunked-and-a-length": SIZED + CHUNKED, "chunked-twice": CHUNKED + CHUNKED, "gzip-and-chunked": b"Transfer-Encoding: gzip, chunked\r\n",
    "chunked-and-gzip": b"Transfer-Encoding: chunked, gzip\r\n", "identity": b"Transfer-Encoding: identity\r\n",
    "gzip": b"Transfer-Encoding: gzip\r\n", "a-parameter": b"Transfer-Encoding: chunked;q=1\r\n",
    "empty": b"Transfer-Encoding:\r\n", "a-misspelling": b"Transfer-Encoding: chunk\r\n",
    "a-longer-word": b"Transfer-Encoding: chunkedx\r\n", "two-words": b"Transfer-Encoding: chunked x\r\n"}
NO_FRAMING = {  # nothing says where the body ends but the end of the connection
    "nothing": OK + b"\r\n" + BODY, "connection-close": OK + b"Connection: close\r\n\r\n" + BODY,
    "http-1-0": b"HTTP/1.0 200 OK\r\n\r\n" + BODY, "no-body-either": OK + b"\r\n", "other-fields-only": OK + b"Server: x\r\n\r\n" + BODY,
    "http-1-0-chunked": b"HTTP/1.0 200 OK\r\n" + CHUNKED + b"\r\n" + _chunks(BODY)}


@pytest.mark.parametrize("value", LENGTHS.values(), ids=LENGTHS)
def test_a_content_length_that_is_no_plain_decimal_number_is_refused(monkeypatch, value):
    assert _over(monkeypatch, OK + b"Content-Length: " + value + b"\r\n\r\n" + BODY) == "bad_response"


@pytest.mark.parametrize("first,second", REPEATED_LENGTHS.values(), ids=REPEATED_LENGTHS)
def test_two_content_length_fields_are_refused_even_when_they_agree(monkeypatch, first, second):
    assert _over(monkeypatch, OK + first + second + b"\r\n" + BODY) == "bad_response"
    assert _over(monkeypatch, OK + second + first + b"\r\n" + BODY) == "bad_response"


@pytest.mark.parametrize("fields", CODINGS.values(), ids=CODINGS)
def test_a_head_that_is_not_exactly_one_chunked_coding_is_refused_whatever_the_body_looks_like(monkeypatch, fields):
    assert _over(monkeypatch, OK + fields + b"\r\n" + _chunks(BODY)) == "bad_response"
    assert _over(monkeypatch, OK + fields + b"\r\n" + BODY) == "bad_response"


@pytest.mark.parametrize("answer", NO_FRAMING.values(), ids=NO_FRAMING)
def test_a_body_that_only_the_end_of_the_connection_ends_is_refused(monkeypatch, answer):
    assert _over(monkeypatch, answer) == "bad_response"


@pytest.mark.parametrize("fields", [SIZED, b"content-length: %d\r\n" % SIZE, b"Content-Length: 0%d\r\n" % SIZE,
                                    CHUNKED, b"TRANSFER-ENCODING: Chunked\r\n", b"transfer-encoding: \t chunked \t\r\n"],
                         ids=["length", "length-lower-case", "length-leading-zero", "chunked", "chunked-upper-case",
                              "chunked-blanks"])
def test_one_length_or_one_chunked_coding_frames_the_same_body_in_any_letter_case(monkeypatch, fields):
    body = _chunks(BODY) if b"transfer" in fields.lower() else BODY
    assert _over(monkeypatch, OK + fields + b"\r\n" + body) == READ


@pytest.mark.parametrize("body", [BODY[:-1], BODY[:1], b"", BODY[: SIZE // 2]], ids=["one-short", "one-byte", "none", "half"])
def test_a_body_shorter_than_its_content_length_is_a_dropped_connection(monkeypatch, body):
    assert _over(monkeypatch, OK + SIZED + b"\r\n" + body) == "network_error"


def test_a_content_length_past_any_body_is_a_dropped_connection_not_an_allocation(monkeypatch):
    for digits in (b"9" * 23, b"1" + b"0" * 30, b"%d" % 2**40):
        assert _over(monkeypatch, OK + b"Content-Length: " + digits + b"\r\n\r\n" + BODY) == "network_error"


def test_a_content_length_that_stops_inside_the_json_is_a_bad_response(monkeypatch):
    assert _over(monkeypatch, OK + b"Content-Length: %d\r\n\r\n" % (SIZE - 1) + BODY) == "bad_response"


@pytest.mark.parametrize("status,reason", [(204, b"No Content"), (304, b"Not Modified")])
def test_an_answer_that_has_no_body_by_its_status_is_ended_by_its_empty_line(monkeypatch, status, reason):
    head = b"HTTP/1.1 %d %s\r\n\r\n" % (status, reason)
    assert _over(monkeypatch, head) == (status, None, False)
    assert _over(monkeypatch, head.replace(b"\r\n\r\n", b"\r\nContent-Length: 5\r\n\r\n")) == (status, None, False)


@pytest.mark.parametrize("status", [200, 404, 409])
def test_a_zero_content_length_is_an_empty_answer_and_passes_no_value(monkeypatch, status):
    assert _over(monkeypatch, b"HTTP/1.1 %d X\r\nContent-Length: 0\r\n\r\n" % status) == (status, None, False)


def _sent_chunked(size=b"1e\r\n", data=BODY, after=b"\r\n", last=b"0\r\n\r\n"):
    return OK + CHUNKED + b"\r\n" + size + data + after + last


SIZE_LINES = {  # a chunk-size line, ahead of SIZE bytes of data, that is no chunk-size line
    "sign": b"+1e\r\n", "minus": b"-1e\r\n", "hex-prefix": b"0x1e\r\n", "underscore": b"1_e\r\n", "leading-blank": b" 1e\r\n",
    "trailing-blank": b"1e \r\n", "trailing-tab": b"1e\t\r\n", "empty": b"\r\n", "not-hex": b"zz\r\n", "bare-lf": b"1e\n",
    "bare-cr-joins-the-data": b"1e\r", "nul": b"1e\x00\r\n", "full-width": "１e\r\n".encode(), "empty-extension": b"1e;\r\n",
    "two-semicolons": b"1e;;a\r\n", "extension-with-no-value": b"1e;a=\r\n", "unterminated-quote": b'1e;a="x\r\n',
    "space-in-the-name": b"1e;a b=1\r\n", "over-long": b"1e" + b"0" * 2000 + b"\r\n"}
SOUND_SIZE_LINES = {  # each is accepted
    "lower-case-hex": b"1e\r\n", "upper-case-hex": b"1E\r\n", "leading-zeros": b"001e\r\n", "extension": b"1e;ext\r\n",
    "extension-value": b"1e;ext=val\r\n", "blanks-around-the-extension": b"1e \t;\t ext \t=\t val\r\n",
    "quoted-value": b'1e;ext="a \\" b"\r\n', "two-extensions": b"1e;a=1;b=2\r\n"}
AFTER_DATA = {  # the two bytes after a chunk's data that are not CR LF
    "letters": b"XX", "lf-lf": b"\n\n", "lf-cr": b"\n\r", "cr-letter": b"\rX", "none": b"", "bare-lf": b"\n"}
ENDS = {  # what follows the last chunk's zero line, each with the reason it is refused for
    "no-final-line": (b"0\r\n", "network_error"), "final-line-is-a-bare-lf": (b"0\r\n\n", "bad_response"),
    "trailer-that-is-no-field": (b"0\r\nnot a field\r\n\r\n", "bad_response"),
    "space-in-a-trailer-name": (b"0\r\nX A: 1\r\n\r\n", "bad_response"),
    "folded-trailer": (b"0\r\nX-A: 1\r\n more\r\n\r\n", "bad_response"),
    "trailer-with-a-bare-lf": (b"0\r\nX-A: 1\n\r\n", "bad_response"), "nul-in-a-trailer": (b"0\r\nX-A: \x00\r\n\r\n", "bad_response"),
    "over-long-trailer": (b"0\r\nX-A: " + b"x" * 1100 + b"\r\n\r\n", "bad_response"),
    "sixty-five-trailers": (b"0\r\n" + b"X-A: 1\r\n" * 65 + b"\r\n", "bad_response"),
    "trailer-cut-inside-a-line": (b"0\r\nX-A: 1", "network_error"), "trailer-and-then-nothing": (b"0\r\nX-A: 1\r\n", "network_error"),
    "last-line-cut": (b"0", "network_error"), "last-line-without-lf": (b"0\r", "network_error")}
SOUND_ENDS = {"no-trailer": b"0\r\n\r\n", "a-trailer": b"0\r\nX-Trailer: 1\r\n\r\n", "sixty-four-trailers": b"0\r\n" + b"X-A: 1\r\n" * 64 + b"\r\n",
              "extension-on-the-last-chunk": b"0;ext=1\r\n\r\n", "zeros": b"000\r\n\r\n", "trailer-with-an-empty-value": b"0\r\nX-A:\r\n\r\n"}
CUTS = {  # the stream ends inside a chunked answer
    "in-the-size-line": b"1e", "after-the-size-line": b"1e\r\n", "in-the-data": b"1e\r\n" + BODY[:10], "after-the-data": b"1e\r\n" + BODY,
    "after-the-data-and-a-cr": b"1e\r\n" + BODY + b"\r", "before-the-last-chunk": b"1e\r\n" + BODY + b"\r\n",
    "a-chunk-size-past-any-body": b"ffffffffffffffffffff\r\n" + BODY + b"\r\n0\r\n\r\n"}


@pytest.mark.parametrize("size", SIZE_LINES.values(), ids=SIZE_LINES)
def test_a_chunk_size_line_that_is_not_exactly_one_is_refused(monkeypatch, size):
    assert _over(monkeypatch, _sent_chunked(size=size)) == "bad_response"


@pytest.mark.parametrize("size", SOUND_SIZE_LINES.values(), ids=SOUND_SIZE_LINES)
def test_every_legal_chunk_size_line_is_accepted(monkeypatch, size):
    assert _over(monkeypatch, _sent_chunked(size=size)) == READ


@pytest.mark.parametrize("after", AFTER_DATA.values(), ids=AFTER_DATA)
def test_the_two_bytes_after_a_chunks_data_must_be_cr_lf(monkeypatch, after):
    assert _over(monkeypatch, _sent_chunked(after=after)) == "bad_response"


@pytest.mark.parametrize("last,reason", ENDS.values(), ids=ENDS)
def test_the_end_of_a_chunked_answer_must_be_whole_and_every_trailer_line_a_field_line(monkeypatch, last, reason):
    assert _over(monkeypatch, _sent_chunked(last=last)) == reason


@pytest.mark.parametrize("last", SOUND_ENDS.values(), ids=SOUND_ENDS)
def test_every_legal_end_of_a_chunked_answer_is_accepted(monkeypatch, last):
    assert _over(monkeypatch, _sent_chunked(last=last)) == READ


@pytest.mark.parametrize("answer", CUTS.values(), ids=CUTS)
def test_a_chunked_answer_cut_inside_an_element_is_a_dropped_connection(monkeypatch, answer):
    assert _over(monkeypatch, OK + CHUNKED + b"\r\n" + answer) == "network_error"


def test_chunked_answers_the_code_took_before_are_still_taken(monkeypatch):
    assert _over(monkeypatch, OK + CHUNKED + b"\r\n" + _chunks(BODY[:10], BODY[10:20], BODY[20:])) == READ
    assert _over(monkeypatch, OK + CHUNKED + b"\r\n" + _chunks(*(BODY[n:n + 1] for n in range(SIZE)))) == READ
    assert _over(monkeypatch, OK + CHUNKED + b"\r\n" + b"0\r\n\r\n") == (200, None, False)  # no data: no value
    assert _over(monkeypatch, b"HTTP/1.1 404 Not Found\r\n" + CHUNKED + b"\r\n" + _chunks(b"not json")) == (404, None, False)


def test_a_multibyte_character_may_be_split_across_two_chunks(monkeypatch):
    text = '{"title": "café ☕"}'.encode()
    cut = text.index(b"\xc3") + 1
    assert _over(monkeypatch, OK + CHUNKED + b"\r\n" + _chunks(text[:cut], text[cut:])) == (200, {"title": "café ☕"}, False)


def _sized(body, status=OK):
    return status + b"Content-Length: %d\r\n\r\n" % len(body) + body


DUPLICATE_KEYS = {  # JSON with a key twice in one object, at any depth; keys are compared after they are decoded
    "top": b'{"a": 1, "a": 2}', "same-value": b'{"a": 1, "a": 1}', "nested": b'{"a": {"b": 1, "b": 2}}',
    "in-a-list": b'[{"a": 1}, {"b": 1, "b": 2}]', "deep": b'{"x": [{"y": {"z": 1, "z": 2}}]}',
    "escaped": b'{"a": 1, "\\u0061": 2}', "multibyte-escaped": '{"é": 1, "\\u00e9": 2}'.encode(),
    "surrogate-pair": b'{"\\ud83d\\ude00": 1, "\\ud83d\\ude00": 2}', "after-other-keys": b'{"a": 1, "b": 2, "c": 3, "b": 4}'}
SOUND_JSON = {  # each is accepted, and comes to the value
    "keys-of-another-letter-case": (b'{"a": 1, "A": 2}', {"a": 1, "A": 2}),
    "one-key-at-two-depths": (b'{"a": {"a": 1}}', {"a": {"a": 1}}),
    "equal-objects-in-a-list": (b'[{"a": 1}, {"a": 1}]', [{"a": 1}, {"a": 1}]), "equal-values": (b'{"a": [1, 1]}', {"a": [1, 1]}),
    "empty-object": (b"{}", {}), "empty-list": (b"[]", []), "float": (b'{"a": 1.5e3}', {"a": 1500.0}),
    "escaped-nul": (b'{"a": "x\\u0000y"}', {"a": "x\x00y"}), "multibyte": ('{"é": "☕"}'.encode(), {"é": "☕"}),
    "blanks-around": (b' \n{"a": 1}\r\n\t', {"a": 1})}
BAD_JSON = {  # a 2xx body that is no JSON object or list, or not the one JSON the standard parser would make of it
    "not-json": b"<html>Bad gateway</html>", "two-values": b"{} {}", "trailing-comma": b'{"a": 1,}', "single-quotes": b"{'a': 1}",
    "nan": b"[NaN]", "infinity": b'{"a": Infinity}', "minus-infinity": b"[-Infinity]", "bom": b"\xef\xbb\xbf" + BODY,
    "utf-16": BODY.decode().encode("utf-16"), "utf-16-le": BODY.decode().encode("utf-16-le"),
    "utf-16-be": BODY.decode().encode("utf-16-be"), "utf-32": BODY.decode().encode("utf-32"),
    "invalid-utf-8": b'{"a": "\xff"}', "raw-nul": b'{"a": "x\x00y"}', "number": b"7", "string": b'"s"', "null": b"null",
    "true": b"true", "huge-integer": b'{"a": ' + b"9" * 5000 + b"}", "nested-too-deep": NESTED, "cut": BODY[:-1],
    "blank": b" ", "lone-surrogate-bytes": b'{"a": "\xed\xa0\x80"}'}


@pytest.mark.parametrize("body", DUPLICATE_KEYS.values(), ids=DUPLICATE_KEYS)
def test_json_with_a_repeated_key_at_any_depth_is_refused_before_any_value_is_taken(monkeypatch, body):
    assert _over(monkeypatch, _sized(body)) == "bad_response"
    assert _over(monkeypatch, OK + CHUNKED + b"\r\n" + _chunks(body[:5], body[5:])) == "bad_response"


@pytest.mark.parametrize("body", BAD_JSON.values(), ids=BAD_JSON)
def test_a_2xx_body_that_is_not_one_json_object_or_list_is_a_bad_response(monkeypatch, body):
    assert _over(monkeypatch, _sized(body)) == "bad_response"


@pytest.mark.parametrize("body,value", SOUND_JSON.values(), ids=SOUND_JSON)
def test_json_that_has_no_repeated_key_is_taken_whole(monkeypatch, body, value):
    assert _over(monkeypatch, _sized(body)) == (200, value, False)


def test_a_body_of_many_reads_is_taken_whole_and_has_no_size_limit_of_its_own(monkeypatch):
    rows = [{"id": n, "name": "x" * 40} for n in range(8000)]
    assert len(json.dumps(rows)) > 300000
    assert _over(monkeypatch, _sized(json.dumps(rows).encode())) == (200, rows, False)


@pytest.mark.parametrize("status", [201, 202, 203, 299])
def test_any_2xx_status_passes_its_value_on(monkeypatch, status):
    assert _over(monkeypatch, _sized(BODY, b"HTTP/1.1 %d X\r\n" % status)) == (status, VALUE, False)


@pytest.mark.parametrize("status", [301, 302, 400, 401, 404, 409, 422, 500, 502, 599])
@pytest.mark.parametrize("body", [BODY, b"not json", DUPLICATE_KEYS["top"], NESTED, b"", b"\xff\xfe"], ids=[
    "json", "text", "repeated-key", "nested", "empty", "not-utf-8"])
def test_a_non_2xx_answer_is_framed_and_read_but_its_body_is_never_parsed(monkeypatch, status, body):
    assert _over(monkeypatch, _sized(body, b"HTTP/1.1 %d X\r\n" % status)) == (status, None, False)
    assert _over(monkeypatch, b"HTTP/1.1 %d X\r\n" % status + CHUNKED + b"\r\n" + _chunks(body) if body else _sized(
        body, b"HTTP/1.1 %d X\r\n" % status)) == (status, None, False)


@pytest.mark.parametrize("status", [404, 500])
def test_a_non_2xx_answer_is_refused_as_any_other_when_its_framing_is_not_intact(monkeypatch, status):
    head = b"HTTP/1.1 %d X\r\n" % status
    assert _over(monkeypatch, head + b"\r\n" + BODY) == "bad_response"
    assert _over(monkeypatch, head + SIZED + SIZED + b"\r\n" + BODY) == "bad_response"
    assert _over(monkeypatch, head + b"Content-Length: +%d\r\n\r\n" % SIZE + BODY) == "bad_response"
    assert _over(monkeypatch, head + SIZED + b"\r\n" + BODY[:-1]) == "network_error"


LINK = b'<https://api.github.com/x?page=2>; rel="next", <https://api.github.com/x?page=9>; rel="last"'


@pytest.mark.parametrize("fields,more", [
    (b"", False), (b"Link: " + LINK + b"\r\n", True), (b"LINK: " + LINK + b"\r\n", True),
    (b'Link: <https://api.github.com/x?page=1>; rel="prev"\r\nLink: <https://api.github.com/x?page=3>; rel="next"\r\n', True),
    (b'Link: <https://api.github.com/x?page=1>; rel="prev"\r\nlink: <https://api.github.com/x?page=0>; rel="first"\r\n', False),
    (b"Link: not a link\r\n", None), (b'Link: <https://x>; rel="next"\r\nLink: oops\r\n', None),
    (b"Link: <https://x>; rel=\"caf\xc3\xa9\"\r\n", None)],
    ids=["none", "next", "upper-case-name", "two-fields-the-second-next", "two-fields-no-next", "unreadable", "second-unreadable",
         "bytes-above-ascii"])
def test_the_link_header_comes_to_whether_it_names_a_next_page_and_nothing_more(monkeypatch, fields, more):
    assert _over(monkeypatch, OK + fields + SIZED + b"\r\n" + BODY) == (200, VALUE, more)
    assert _over(monkeypatch, OK + fields + CHUNKED + b"\r\n" + _chunks(BODY)) == (200, VALUE, more)


MERGE = f"/repos/{REPO}/pulls/7/merge"
CONFLICT = b"HTTP/1.1 409 Conflict\r\n"


@pytest.mark.parametrize("framing,body", [
    (SIZED, BODY), (b"Content-Length: 99999999\r\n", BODY), (CHUNKED, _chunks(BODY)), (SIZED, DUPLICATE_KEYS["top"]),
    (b"Content-Length: %d\r\n" % len(NESTED), NESTED)], ids=["length", "length-past-the-body", "chunked", "repeated-key", "nested"])
def test_a_merges_answer_is_its_status_alone_and_its_body_is_never_read(monkeypatch, framing, body):
    mod, head = _module(), CONFLICT + framing + b"\r\n"
    opened = _wire(monkeypatch, head + body)

    assert mod._exchange("PUT", MERGE, f"Bearer {TOKEN}", {"sha": HEAD, "merge_method": "merge"}) == (409, None, None)

    assert opened[0].reading.read_to == len(head) and opened[0].reading.closed
    assert _over(monkeypatch, head + body, "PUT", MERGE, stream=_Dying) == (409, None, None)  # a read of the body would raise


@pytest.mark.parametrize("status", [200, 405, 409, 422])
def test_a_merges_head_is_judged_like_any_other_head(monkeypatch, status):
    head = b"HTTP/1.1 %d X\r\n" % status
    assert _over(monkeypatch, head + SIZED + b"\r\n" + BODY, "PUT", MERGE) == (status, None, None)
    assert _over(monkeypatch, head.replace(b"%d" % status, b"+%d" % status) + SIZED + b"\r\n", "PUT", MERGE) == "bad_response"
    assert _over(monkeypatch, head + b"\r\n" + BODY, "PUT", MERGE) == (status, None, None)  # no length ends it, and its head is whole
    assert _over(monkeypatch, head + SIZED + SIZED + b"\r\n" + BODY, "PUT", MERGE) == "bad_response"
    assert _over(monkeypatch, head + b"Content-Length: -1\r\n\r\n" + BODY, "PUT", MERGE) == "bad_response"
    assert _over(monkeypatch, head + b"Content Length: %d\r\n\r\n" % SIZE + BODY, "PUT", MERGE) == "bad_response"
    assert _over(monkeypatch, head + SIZED, "PUT", MERGE) == "network_error"  # cut before the empty line
    assert _over(monkeypatch, b"", "PUT", MERGE) == "network_error"


DYING = {  # the connection fails, rather than ends, after these bytes
    "before-any-byte": b"", "inside-the-status-line": b"HTTP/1.1 20", "after-the-status-line": OK, "inside-a-field": OK + b"X-A: ",
    "before-the-body": OK + SIZED + b"\r\n", "inside-the-body": OK + SIZED + b"\r\n" + BODY[:7],
    "inside-a-size-line": OK + CHUNKED + b"\r\n1", "inside-a-chunk": OK + CHUNKED + b"\r\n1e\r\n" + BODY[:7],
    "after-a-chunk": OK + CHUNKED + b"\r\n1e\r\n" + BODY, "in-the-trailer": OK + CHUNKED + b"\r\n1e\r\n" + BODY + b"\r\n0\r\n"}


@pytest.mark.parametrize("sent", DYING.values(), ids=DYING)
def test_a_read_that_raises_at_any_point_is_a_network_error(monkeypatch, sent):
    assert _over(monkeypatch, sent, stream=_Dying) == "network_error"
    assert _over(monkeypatch, sent) == "network_error"  # and so is the same message ending there


def test_every_stream_is_closed_whatever_the_outcome(monkeypatch):
    for answer in (_framed(), _sized(b"[1]", b"HTTP/1.1 404 X\r\n"), _framed(status=b"HTTP/1.1 +200 OK\r\n"), _framed(fields=b""),
                   OK + SIZED + b"\r\n" + BODY[:3], _sized(b"nope"), _sized(DUPLICATE_KEYS["top"]), CONFLICT + SIZED + b"\r\n"):
        opened = _wire(monkeypatch, answer)
        try:
            _module()._exchange("GET", f"/repos/{REPO}/pulls/7", f"Bearer {TOKEN}")
        except _module().GitHubTransportError:
            pass
        assert [socket_.reading.closed for socket_ in opened] == [True], answer


def test_no_error_of_the_receiver_carries_a_word_of_the_reply(monkeypatch):
    echo = TOKEN.encode()
    answers = [
        b"HTTP/1.1 2_00 " + echo + b"\r\n" + SIZED + b"\r\n" + BODY, OK + b"X Echo: " + echo + b"\r\n" + SIZED + b"\r\n" + BODY,
        OK + b"X-Echo: " + echo + b"\r\n\r\n" + BODY, _sized(b'{"token": "' + echo + b'", "token": "' + echo + b'"}'),
        _sized(b'{"token": "' + echo + b'"'), OK + b"Content-Length: 500\r\n\r\n" + b'{"token": "' + echo + b'"}',
        OK + CHUNKED + b"\r\nzz" + echo + b"\r\n", OK + CHUNKED + b"\r\n1e\r\n" + echo + b"\r\n0\r\n\r\n",
        OK + CHUNKED + b"\r\n" + _chunks(b'{"a": "' + echo + b'"}', last=b"0\r\nnot a field " + echo + b"\r\n\r\n"),
        _sized(b"[NaN, " + echo + b"]"), _sized(b'"' + echo + b'"')]
    for answer in answers:
        mod = _module()
        _wire(monkeypatch, answer)
        with pytest.raises(mod.GitHubTransportError) as refused:
            mod._exchange("GET", f"/repos/{REPO}/pulls/7", f"Bearer {TOKEN}")
        assert refused.value.args == (refused.value.reason,) and refused.value.reason in {"bad_response", "network_error"}
        assert refused.value.__cause__ is None and refused.value.__context__ is None
        assert TOKEN not in _error_text(refused.value), answer


STALLS = {  # a server that goes quiet after these bytes, with the connection open
    "in-the-status-line": b"HTTP/1.1 20", "in-the-head": OK + b"X-A: 1\r\n", "in-the-length-body": OK + SIZED + b"\r\n" + BODY[:5],
    "in-a-chunk": OK + CHUNKED + b"\r\n1e\r\n" + BODY[:5], "in-the-trailer": OK + CHUNKED + b"\r\n1e\r\n" + BODY + b"\r\n0\r\n"}


@pytest.mark.parametrize("sent", STALLS.values(), ids=STALLS)
def test_a_reply_that_goes_quiet_ends_at_the_connections_own_timeout_as_a_network_error(monkeypatch, sent):
    release, mod = threading.Event(), _module()
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)

    def serve():
        connection, _ = listener.accept()
        with connection:
            asked = b""
            while b"\r\n\r\n" not in asked:
                more = connection.recv(4096)
                if not more:
                    return
                asked += more
            connection.sendall(sent)
            release.wait(30)

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    port = listener.getsockname()[1]
    monkeypatch.setattr(mod, "_connect", lambda: http.client.HTTPConnection("127.0.0.1", port, timeout=2))
    started = time.monotonic()
    try:
        with pytest.raises(mod.GitHubTransportError) as quiet:
            mod._exchange("GET", f"/repos/{REPO}/pulls/7", f"Bearer {TOKEN}")
    finally:
        release.set()
        thread.join()
        listener.close()

    assert quiet.value.reason == "network_error" and time.monotonic() - started < 25


# The transport on top of it: a refusal of the receiver is the transport's own, whole; no half of an answer is projected.

PULL = json.dumps({"number": 7, "state": "open", "head": {"sha": HEAD, "ref": "card-1"}, "base": {"sha": BASE, "ref": "main"}}).encode()
CHECKS = json.dumps({"total_count": 1, "check_runs": [{"id": 9, "name": "quality", "head_sha": HEAD, "status": "completed",
                                                         "conclusion": "success"}]}).encode()


@pytest.fixture(scope="module")
def wire_key(tmp_path_factory):
    key_file = tmp_path_factory.mktemp("wire-key") / "app.pem"
    key_file.write_bytes(_pem(_new_key()))
    return key_file


def _minted(sent, tail=b"", lead=b"", fields=None, status=b"HTTP/1.1 201 Created\r\n"):
    """GitHub's answer to the token request that `sent` holds: the scope asked for, with the changes the cases make."""
    asked = json.loads(sent.partition(b"\r\n\r\n")[2])
    reply = json.dumps({"token": TOKEN, "permissions": asked["permissions"],
                        "repositories": [{"full_name": f"mtbitcr/{name}"} for name in asked["repositories"]]}).encode()
    reply = b"{" + lead + reply[1:-1] + tail + b"}"
    return status + (b"Content-Length: %d\r\n" % len(reply) if fields is None else fields) + b"\r\n" + reply


def _ask(monkeypatch, key_file, mint, answer, path=f"/repos/{REPO}/pulls/7", **options):
    """One read_checks request over scripted bytes, the token's answer and then the endpoint's: its result or the reason of
    the error it raises, and the sockets it opened."""
    mod, opened = _module(), _wire(monkeypatch, mint, answer)
    try:
        outcome = mod.GitHubTransport("read_checks", REPO, key_path=key_file).request("GET", path, **options)
    except mod.GitHubTransportError as refused:
        outcome = refused.reason
    return outcome, opened


def test_the_scripted_answers_carry_a_request_through_the_real_receiver_with_its_scope_unchanged(monkeypatch, wire_key):
    mod = _module()

    answer, opened = _ask(monkeypatch, wire_key, _minted, _sized(PULL))

    assert answer == {"status": 200, "data": {"number": 7, "state": "open", "head": {"sha": HEAD, "ref": "card-1"},
                                              "base": {"sha": BASE, "ref": "main"}}}
    mint, read = (socket_.sent for socket_ in opened)
    assert mint.startswith(b"POST /app/installations/%d/access_tokens HTTP/1.1\r\n" % mod.INSTALLATION_ID)
    assert json.loads(mint.partition(b"\r\n\r\n")[2]) == {"repositories": ["hermes-agent"],
                                                         "permissions": dict(mod.STEP_PERMISSIONS["read_checks"])}
    assert read.startswith(f"GET /repos/{REPO}/pulls/7 HTTP/1.1\r\n".encode()) and f"Authorization: Bearer {TOKEN}".encode() in read
    assert b"Accept-Encoding: identity" in read


@pytest.mark.parametrize("answer", [
    _framed(status=b"HTTP/1.1 +200 OK\r\n", body=PULL, fields=b"Content-Length: %d\r\n" % len(PULL)),
    OK + b"\r\n" + PULL, _sized(PULL).replace(b"Content-Length: ", b"Content-Length: 0_"),
    OK + SIZED + SIZED + b"\r\n" + PULL, _sized(PULL).replace(b"\r\n", b"\n", 1),
    OK + CHUNKED + b"\r\n" + _chunks(PULL, last=b"0\r\nnot a field\r\n\r\n"),
    _sized(PULL[:-1] + b', "state": "closed"}')], ids=[
    "status-sign", "no-framing", "length-underscore", "two-lengths", "bare-lf", "bad-trailer", "repeated-key"])
def test_a_defective_answer_of_an_endpoint_is_a_bad_response_and_is_projected_to_nothing(monkeypatch, wire_key, answer):
    outcome, opened = _ask(monkeypatch, wire_key, _minted, answer)
    assert outcome == "bad_response" and len(opened) == 2
    outcome, opened = _ask(monkeypatch, wire_key, _minted, answer, f"/repos/{REPO}/pulls/7", facts=True)
    assert outcome == "bad_response" and len(opened) == 2


def test_a_cut_answer_of_an_endpoint_is_a_network_error(monkeypatch, wire_key):
    outcome, opened = _ask(monkeypatch, wire_key, _minted, OK + SIZED + b"\r\n" + PULL[:10])
    assert outcome == "network_error" and len(opened) == 2


@pytest.mark.parametrize("mint,reason", [
    (lambda sent: _minted(sent, fields=b""), "bad_response"),
    (lambda sent: _minted(sent).replace(b"Content-Length: ", b"Content-Length: +"), "bad_response"),
    (lambda sent: _minted(sent, status=b"HTTP/1.1 2_01 Created\r\n"), "bad_response"),
    (lambda sent: _minted(sent).replace(b"\r\n", b"\n", 1), "bad_response"),
    (lambda sent: _minted(sent, tail=b', "token": "' + STRAY.encode() + b'"'), "bad_response"),
    (lambda sent: _minted(sent, lead=b'"permissions": {"administration": "write"}, '), "bad_response"),
    (lambda sent: _minted(sent, tail=b', "repositories": [{"full_name": "mtbitcr/other"}]'), "bad_response"),
    (lambda sent: _minted(sent)[:-9], "network_error")],
    ids=["no-framing", "length-sign", "status-underscore", "bare-lf", "token-twice", "permissions-twice", "repositories-twice", "cut"])
def test_a_defective_token_answer_mints_nothing_and_no_endpoint_is_asked(monkeypatch, wire_key, mint, reason):
    outcome, opened = _ask(monkeypatch, wire_key, mint, _sized(PULL))
    assert outcome == reason and len(opened) == 1


def test_a_defective_token_answer_carries_none_of_the_reply_in_its_error(monkeypatch, wire_key):
    mod = _module()
    _wire(monkeypatch, lambda sent: _minted(sent, tail=b', "token": "' + STRAY.encode() + b'"'))
    with pytest.raises(mod.GitHubTransportError) as refused:
        mod.GitHubTransport("read_checks", REPO, key_path=wire_key).request("GET", f"/repos/{REPO}/pulls/7")
    assert refused.value.__cause__ is None and refused.value.__context__ is None
    assert TOKEN not in _error_text(refused.value) and STRAY not in _error_text(refused.value)


def test_a_check_run_row_with_a_repeated_key_fails_the_whole_read_for_the_classifier_too(monkeypatch, wire_key):
    path = f"/repos/{REPO}/commits/{HEAD}/check-runs"
    query = {"filter": "latest", "check_name": "quality", "per_page": 100}
    twice = CHECKS.replace(b'"conclusion": "success"', b'"conclusion": "success", "conclusion": "failure"')
    for body in (CHECKS, twice):
        mod, opened = _module(), _wire(monkeypatch, _minted, _sized(body))
        read = mod.GitHubTransport("read_checks", REPO, key_path=wire_key)
        if body is CHECKS:
            assert read.request("GET", path, query=query, facts=True)["data"]["check_runs"][0]["conclusion"] == "success"
        else:
            with pytest.raises(mod.GitHubTransportError) as refused:
                read.request("GET", path, query=query, facts=True)
            assert refused.value.reason == "bad_response" and len(opened) == 2


# ---- The ref answer of the classification projection names its ref and the kind of its object ----

REF = f"/repos/{REPO}/git/ref/heads/main"
WHOLE_REF = {"ref": "refs/heads/main", "node_id": TOKEN, "url": TOKEN, "object": {"sha": HEAD, "type": "commit", "url": TOKEN}}
FACT_REF = {"ref": "refs/heads/main", "object": {"sha": HEAD, "type": "commit"}}


def _asked_ref(monkeypatch, value, *, status=200, **option):
    """The read of one branch ref as the transport answers it, for the answer ``value`` that GitHub gives: ``option`` is
    ``facts=True`` for the classification projection and nothing for the standard one."""
    mod, sent = _answering(monkeypatch, {REF: (status, value, False)})
    answer = mod.GitHubTransport("read_checks", REPO).request("GET", REF, **option)
    assert sent == [("GET", REF)]
    return answer


def _holding(member, value):
    """FACT_REF with ``value`` as its ``member`` (ref, sha or type)."""
    shaped = {"ref": FACT_REF["ref"], "object": dict(FACT_REF["object"])}
    (shaped if member == "ref" else shaped["object"])[member] = value
    return shaped


def test_the_ref_answer_for_classification_names_the_ref_its_object_and_the_kind_of_that_object_only(monkeypatch):
    answer = _asked_ref(monkeypatch, WHOLE_REF, facts=True)
    assert answer == {"status": 200, "next_page": False, "data": FACT_REF} and TOKEN not in repr(answer)


@pytest.mark.parametrize("member", ["ref", "sha", "type"])
@pytest.mark.parametrize("bad", [None, 7, 0, -1, True, 1.5, [], ["commit"], {}, {"a": 1}, TOKEN, "ghs_Zq81Lw0Xp3Tn", "t" * 257, "t" * 5000],
                         ids=["null", "int", "zero", "negative", "bool", "float", "empty-list", "list", "empty-map", "map",
                              "credential", "credential-shaped", "257-chars", "5000-chars"])
def test_a_member_of_the_ref_answer_that_is_not_whole_text_is_none_and_the_others_stay(monkeypatch, member, bad):
    answer = _asked_ref(monkeypatch, _holding(member, bad), facts=True)
    assert answer["data"] == _holding(member, None) and TOKEN not in repr(answer) and "t" * 257 not in repr(answer)


@pytest.mark.parametrize("member", ["ref", "sha", "type"])
def test_a_member_missing_from_the_ref_answer_is_none_and_the_others_stay(monkeypatch, member):
    value = _holding(member, None)
    (value if member == "ref" else value["object"]).pop(member)
    assert _asked_ref(monkeypatch, value, facts=True)["data"] == _holding(member, None)


@pytest.mark.parametrize("value", [{}, {"ref": "refs/heads/main"}, {"object": None}, {"object": []}, {"object": "commit"},
                                   {"ref": "refs/heads/main", "object": 7}],
                         ids=["empty", "no-object", "null-object", "list-object", "text-object", "number-object"])
def test_a_ref_answer_without_an_object_keeps_its_ref_and_carries_none_for_the_object(monkeypatch, value):
    answer = _asked_ref(monkeypatch, value, facts=True)
    assert answer["data"] == {"ref": value.get("ref"), "object": {"sha": None, "type": None}}


@pytest.mark.parametrize("value", [[], [WHOLE_REF], "refs/heads/main", 7, 0, True, None], ids=["empty-list", "list", "text", "int", "zero", "bool", "null"])
def test_a_ref_answer_that_is_no_object_gives_no_data(monkeypatch, value):
    assert _asked_ref(monkeypatch, value, facts=True) == {"status": 200, "next_page": False, "data": None}


@pytest.mark.parametrize("ref, kind", [("refs/heads/ü日本", "cömmit"), ("refs/heads/" + "b" * 245, "c" * 256), ("refs/heads/ma\x00in", "commit\x00"),
                                       ("", ""), ("refs/heads/main\n", " commit")],
                         ids=["multibyte", "256-chars", "nul", "empty", "blanks"])
def test_text_the_projection_keeps_whole_stays_exactly_as_sent_in_the_ref_answer(monkeypatch, ref, kind):
    assert len(ref) <= 256 and len(kind) <= 256
    assert _asked_ref(monkeypatch, {"ref": ref, "object": {"sha": HEAD, "type": kind}}, facts=True)["data"] == {
        "ref": ref, "object": {"sha": HEAD, "type": kind}}


@pytest.mark.parametrize("status", [404, 403, 500, 301, 199])
def test_a_ref_answer_that_is_no_success_gives_its_status_and_no_data_whatever_its_body_says(monkeypatch, status):
    assert _asked_ref(monkeypatch, WHOLE_REF, status=status, facts=True) == {"status": status, "next_page": False, "data": None}


def test_the_standard_projection_of_a_ref_answer_is_unchanged_and_carries_no_kind(monkeypatch):
    answer = _asked_ref(monkeypatch, WHOLE_REF)
    assert answer == {"status": 200, "data": {"ref": "refs/heads/main", "object": {"sha": HEAD}}} and TOKEN not in repr(answer)


def test_branch_head_still_reads_the_sha_from_the_standard_projection(monkeypatch):
    mod, sent = _answering(monkeypatch, {REF: (200, WHOLE_REF, False), f"/repos/{REPO}/git/ref/heads/gone": (404, None, False)})
    transport = mod.GitHubTransport("read_checks", REPO)
    assert (transport.branch_head("main"), transport.branch_head("gone")) == (HEAD, None) and len(sent) == 2


EXTRAS = {"ref": "refs/heads/main", "type": "commit", "object": {"sha": HEAD, "type": "commit"}}
FACT_RUN = {"id": 31, "head_sha": HEAD, "name": "quality", "status": "completed", "conclusion": "success"}
FACT_JOB = {"id": 3, "run_id": 5, "run_attempt": 1, "head_sha": HEAD, "name": "quality", "status": "completed", "conclusion": "success"}
OTHER_FACTS = {  # the other seven facts endpoints: path, query, GitHub's answer with a ref, a kind and an object added everywhere, the projection
    "check-runs": (f"/repos/{REPO}/commits/{HEAD}/check-runs", {"filter": "latest", "check_name": "quality", "per_page": 100},
                   {"total_count": 1, "check_runs": [{**FACT_RUN, "check_suite": {"id": 1, **EXTRAS}, "output": {"annotations_count": 0, **EXTRAS}, **EXTRAS}], **EXTRAS},
                   {"total_count": 1, "check_runs": [{**FACT_RUN, "check_suite": {"id": 1}, "output": {"annotations_count": 0}}]}),
    "workflow-runs": (f"/repos/{REPO}/actions/runs", {"head_sha": HEAD, "per_page": 100, "page": 1},
                      {"total_count": 1, "workflow_runs": [{**ACTIVE_RUN, **EXTRAS}], **EXTRAS},
                      {"total_count": 1, "workflow_runs": [ACTIVE_RUN]}),
    "jobs": (f"/repos/{REPO}/actions/runs/5/jobs", {"filter": "latest", "per_page": 100},
             {"total_count": 1, "jobs": [{**FACT_JOB, **EXTRAS, "steps": [{"number": 1, "name": "s", "status": "completed", "conclusion": "success", **EXTRAS}]}], **EXTRAS},
             {"total_count": 1, "jobs": [{**FACT_JOB, "check_run_id": None, "steps": [{"number": 1, "name": "s", "status": "completed", "conclusion": "success"}]}]}),
    "annotations": (f"/repos/{REPO}/check-runs/9/annotations", None, [{"title": "t", "message": "m", "annotation_level": "failure", **EXTRAS}],
                    [{"title": "t", "message": "m", "level": "failure"}]),
    "files": (f"/repos/{REPO}/pulls/7/files", None, [{"filename": "a.py", **EXTRAS}], [{"filename": "a.py"}]),
    "check-run": (f"/repos/{REPO}/check-runs/31", None, {**FACT_RUN, "check_suite": {"id": 1, **EXTRAS}, "output": {"annotations_count": 0, **EXTRAS}, **EXTRAS},
                  {**FACT_RUN, "check_suite": {"id": 1}, "output": {"annotations_count": 0}}),
    "pull": (f"/repos/{REPO}/pulls/7", None, {"number": 7, "state": "open", "mergeable": True, "changed_files": 2, "head": {"sha": HEAD, **EXTRAS}, "base": {"sha": HEAD, **EXTRAS}, **EXTRAS},
             {"number": 7, "state": "open", "mergeable": True, "changed_files": 2, "head": {"sha": HEAD}, "base": {"sha": HEAD}}),
}


@pytest.mark.parametrize("endpoint", OTHER_FACTS, ids=list(OTHER_FACTS))
def test_a_ref_and_a_kind_are_facts_of_the_ref_answer_alone_no_other_endpoint_projects_them(monkeypatch, endpoint):
    path, query, answer, projected = OTHER_FACTS[endpoint]
    target = path + ("?" + "&".join(f"{key}={value}" for key, value in query.items()) if query else "")
    mod, sent = _answering(monkeypatch, {target: (200, answer, False)})
    shown = mod.GitHubTransport("read_checks", REPO).request("GET", path, query=query, facts=True)["data"]
    assert shown == projected and sent == [("GET", target)]


# ---- A reply that no length ends: a merge keeps its status, and every call whose body is read still refuses it ----
# Only the close of the connection would end such a body (RFC 9112 6.3), and a close proves nothing about the body being whole. A merge's
# answer is its head alone, so the head is all that is judged: one that is not intact, or whose framing fields are invalid or contradict
# each other, is refused as before. Any other call reads a body, and so needs one length or one chunked coding.

UNFRAMED = {  # (version, fields) of an intact head that names no framing the reader can prove complete
    "no-field": (b"HTTP/1.1", b""), "connection-close": (b"HTTP/1.1", b"Connection: close\r\n"),
    "other-fields-only": (b"HTTP/1.1", b"Server: x\r\nX-Empty:\r\n"), "http-1-0": (b"HTTP/1.0", b""),
    "http-1-0-connection-close": (b"HTTP/1.0", b"Connection: close\r\n"), "http-1-0-other-fields-only": (b"HTTP/1.0", b"Server: x\r\n"),
    "two-codings-in-two-fields": (b"HTTP/1.1", b"Transfer-Encoding: gzip\r\nTransfer-Encoding: chunked\r\n"),
    **{f"coding-{name}": (b"HTTP/1.1", fields) for name, fields in CODINGS.items() if name != "chunked-and-a-length"}}
INVALID_FRAMING = {  # intact lines whose framing fields are invalid or contradict each other: the head is refused
    **{f"length-{name}": b"Content-Length: " + value + b"\r\n" for name, value in LENGTHS.items()},
    **{f"two-lengths-{name}": first + second for name, (first, second) in REPEATED_LENGTHS.items()},
    "length-and-chunked": SIZED + CHUNKED, "chunked-and-a-length": CHUNKED + SIZED, "length-and-another-coding": SIZED + b"Transfer-Encoding: gzip\r\n",
    "length-and-an-empty-coding": SIZED + b"Transfer-Encoding:\r\n", "length-and-two-codings": SIZED + CHUNKED + CHUNKED,
    "zero-length-and-chunked": b"Content-Length: 0\r\n" + CHUNKED}
READING_CALLS = {  # the calls whose answer's body is read: the merge rule is a PUT to a path that ends in /merge, and nothing else
    "get": ("GET", f"/repos/{REPO}/pulls/7"), "token": ("POST", f"/app/installations/{INSTALLATION}/access_tokens"),
    "close": ("PATCH", f"/repos/{REPO}/pulls/7"), "get-of-the-merge-path": ("GET", MERGE), "post-to-the-merge-path": ("POST", MERGE),
    "put-elsewhere": ("PUT", f"/repos/{REPO}/pulls/7"), "delete": ("DELETE", f"/repos/{REPO}/pulls/7")}
HEAD_DEFECTS = {  # a head that is not intact, and that no length follows either
    **{f"status-line-{name}": line + b"\r\n" + BODY for name, line in STATUS_LINES.items()},
    **{f"field-line-{name}": OK + line + b"\r\n" + BODY for name, line in FIELD_LINES.items()}, **LINE_ENDS}
CUT_HEADS = {"nothing": b"", "inside-the-status-line": b"HTTP/1.1 20", "after-the-status-line": OK, "inside-a-field": OK + b"X-A: ",
             "after-a-field": OK + b"Server: x\r\n", "before-the-empty-line": OK + b"Server: x\r\nConnection: close\r\n"}
TEXT_BODY = "café ☃".encode() + b"\x00"  # multibyte text and a NUL: a body that nothing reads
TEXT_HEADS = {  # an intact head that no length ends, with text above ASCII in its reason or in a field value (%d is the status)
    "multibyte-reason": b"HTTP/1.1 %d caf\xc3\xa9\r\n", "latin-1-reason": b"HTTP/1.1 %d caf\xe9\r\n", "reason-with-a-tab": b"HTTP/1.1 %d O\tK\r\n",
    "multibyte-field-value": b"HTTP/1.1 %d X\r\nX-Note: caf\xc3\xa9\r\n", "latin-1-field-value": b"HTTP/1.1 %d X\r\nX-Note: caf\xe9\r\n"}


@pytest.mark.parametrize("version,fields", UNFRAMED.values(), ids=UNFRAMED)
def test_a_merge_reply_that_no_length_ends_is_its_status_alone_and_no_byte_of_its_body_is_read(monkeypatch, version, fields):
    mod = _module()
    for status in (200, 201, 405, 409, 422, 500):
        head = version + b" %d X\r\n" % status + fields + b"\r\n"
        for body in (b"", BODY, b"not json", NESTED, TEXT_BODY):
            opened = _wire(monkeypatch, head + body)

            answer = mod._exchange("PUT", MERGE, f"Bearer {TOKEN}", {"sha": HEAD, "merge_method": "merge"})

            (merge,) = opened  # one connection, and the request made once on it
            assert answer == (status, None, None), (status, body[:9])
            assert merge.reading.read_to == len(head) and merge.reading.closed  # not a byte past the head was read
            assert merge.sent.startswith(b"PUT " + MERGE.encode() + b" HTTP/1.1\r\n") and merge.sent.count(b" HTTP/1.1\r\n") == 1
            assert _over(monkeypatch, head + body, "PUT", MERGE, stream=_Dying) == (status, None, None)  # a read of the body would raise


def test_a_merge_reply_that_follows_an_interim_reply_and_no_length_ends_is_its_status_alone(monkeypatch):
    interim = b"HTTP/1.1 100 Continue\r\n\r\n"
    assert _over(monkeypatch, interim + CONFLICT + b"\r\n" + BODY, "PUT", MERGE, stream=_Dying) == (409, None, None)
    assert _over(monkeypatch, interim + OK + b"\r\n" + BODY) == "bad_response"  # and a call that reads the body still refuses it


@pytest.mark.parametrize("status,reason", [(204, b"No Content"), (304, b"Not Modified")])
def test_a_merge_reply_with_no_body_by_its_status_is_its_status_alone_with_or_without_a_length(monkeypatch, status, reason):
    head = b"HTTP/1.1 %d %s\r\n" % (status, reason)
    for fields in (b"", SIZED, b"Content-Length: 5\r\n", CHUNKED):
        assert _over(monkeypatch, head + fields + b"\r\n", "PUT", MERGE) == (status, None, None)


@pytest.mark.parametrize("fields", INVALID_FRAMING.values(), ids=INVALID_FRAMING)
def test_a_head_whose_framing_fields_are_invalid_or_contradict_each_other_is_refused_for_a_merge_too(monkeypatch, fields):
    for status in (200, 409):
        head = b"HTTP/1.1 %d X\r\n" % status + fields + b"\r\n"
        for body in (b"", BODY, _chunks(BODY)):
            assert _over(monkeypatch, head + body, "PUT", MERGE) == "bad_response", (status, body[:9])
            assert _over(monkeypatch, head + body) == "bad_response", (status, body[:9])


@pytest.mark.parametrize("coding", [CHUNKED, b"TRANSFER-ENCODING: Chunked\r\n", b"Transfer-Encoding: gzip\r\n", b"Transfer-Encoding:\r\n",
                                    CHUNKED + CHUNKED], ids=["chunked", "chunked-upper-case", "gzip", "empty", "chunked-twice"])
def test_a_transfer_encoding_on_an_http_1_0_reply_is_refused_for_a_merge_too(monkeypatch, coding):
    for status in (200, 409):
        head = b"HTTP/1.0 %d X\r\n" % status + coding + b"\r\n"
        for body in (b"", BODY, _chunks(BODY)):
            assert _over(monkeypatch, head + body, "PUT", MERGE) == "bad_response", (status, body[:9])
            assert _over(monkeypatch, head + body) == "bad_response", (status, body[:9])


@pytest.mark.parametrize("answer", HEAD_DEFECTS.values(), ids=HEAD_DEFECTS)
def test_a_head_that_is_not_intact_is_refused_for_a_merge_whether_or_not_a_length_follows(monkeypatch, answer):
    assert _over(monkeypatch, answer, "PUT", MERGE) == "bad_response"


@pytest.mark.parametrize("head", TEXT_HEADS.values(), ids=TEXT_HEADS)
def test_an_intact_head_with_text_above_ascii_that_no_length_ends_is_a_merges_status_alone_and_a_reading_calls_refusal(monkeypatch, head):
    for status in (200, 409):
        sent = head % status + b"\r\n" + TEXT_BODY
        assert _over(monkeypatch, sent, "PUT", MERGE) == (status, None, None), status
        assert _over(monkeypatch, sent) == "bad_response", status


@pytest.mark.parametrize("sent", CUT_HEADS.values(), ids=CUT_HEADS)
def test_a_merge_reply_cut_inside_its_head_is_a_dropped_connection_whatever_framing_it_would_have_had(monkeypatch, sent):
    assert _over(monkeypatch, sent, "PUT", MERGE) == "network_error"
    assert _over(monkeypatch, sent, "PUT", MERGE, stream=_Dying) == "network_error"


def test_a_merge_whose_request_cannot_be_written_is_a_dropped_connection_and_is_not_sent_again(monkeypatch):
    def broken(self, data):
        raise BrokenPipeError("broken")

    monkeypatch.setattr(_WireSocket, "sendall", broken)
    assert _over(monkeypatch, OK + b"\r\n" + BODY, "PUT", MERGE) == "network_error"  # _over: one connection, and the one answer used


@pytest.mark.parametrize("method,target", READING_CALLS.values(), ids=READING_CALLS)
@pytest.mark.parametrize("version,fields", UNFRAMED.values(), ids=UNFRAMED)
def test_every_call_whose_body_is_read_still_refuses_a_reply_that_no_length_ends(monkeypatch, method, target, version, fields):
    for status in (200, 201, 404, 409, 500):
        head = version + b" %d X\r\n" % status + fields + b"\r\n"
        for body in (b"", BODY, b"not json", TEXT_BODY):
            assert _over(monkeypatch, head + body, method, target) == "bad_response", (status, body[:9])


@pytest.mark.parametrize("method,target", READING_CALLS.values(), ids=READING_CALLS)
@pytest.mark.parametrize("status,reason", [(204, b"No Content"), (304, b"Not Modified")])
def test_a_reply_with_no_body_by_its_status_needs_no_framing_for_any_call(monkeypatch, method, target, status, reason):
    assert _over(monkeypatch, b"HTTP/1.1 %d %s\r\n\r\n" % (status, reason) + BODY, method, target) == (status, None, False)


@pytest.mark.parametrize("method,target", READING_CALLS.values(), ids=READING_CALLS)
def test_one_length_or_one_chunked_coding_still_frames_the_body_of_every_call_that_reads_it(monkeypatch, method, target):
    assert _over(monkeypatch, OK + SIZED + b"\r\n" + BODY, method, target) == READ
    assert _over(monkeypatch, OK + CHUNKED + b"\r\n" + _chunks(BODY), method, target) == READ
    assert _over(monkeypatch, b"HTTP/1.0 200 OK\r\n" + SIZED + b"\r\n" + BODY, method, target) == READ
    assert _over(monkeypatch, b"HTTP/1.1 404 X\r\n" + SIZED + b"\r\n" + BODY, method, target) == (404, None, False)


def _begun(sent):
    response = _module()._Response(_WireSocket(sent, _Stream))
    response.begin()
    return response


def test_a_head_is_recorded_as_unframed_exactly_when_it_names_no_framing_the_reader_can_prove_complete(monkeypatch):
    for name, (version, fields) in UNFRAMED.items():
        assert _begun(version + b" 200 X\r\n" + fields + b"\r\n" + BODY).unframed is True, name
    framed = {"length": OK + SIZED + b"\r\n", "zero-length": OK + b"Content-Length: 0\r\n\r\n", "leading-zeros": OK + b"Content-Length: 0%d\r\n\r\n" % SIZE,
              "length-upper-case-name": OK + b"CONTENT-LENGTH: %d\r\n\r\n" % SIZE, "chunked": OK + CHUNKED + b"\r\n",
              "chunked-upper-case": OK + b"TRANSFER-ENCODING: CHUNKED\r\n\r\n", "http-1-0-length": b"HTTP/1.0 200 X\r\n" + SIZED + b"\r\n",
              "error-status": b"HTTP/1.1 404 X\r\n" + SIZED + b"\r\n", "no-body-204": b"HTTP/1.1 204 X\r\n\r\n", "no-body-304": b"HTTP/1.1 304 X\r\n\r\n",
              "no-body-101": b"HTTP/1.1 101 X\r\n\r\n", "interim-reply-first": b"HTTP/1.1 100 Continue\r\n\r\n" + OK + SIZED + b"\r\n"}
    for name, sent in framed.items():
        assert _begun(sent + BODY).unframed is False, name


def test_a_head_with_invalid_or_contradictory_framing_fields_is_refused_by_begin_and_not_recorded_as_unframed(monkeypatch):
    mod = _module()
    for name, fields in INVALID_FRAMING.items():
        with pytest.raises(mod._Malformed):
            _begun(OK + fields + b"\r\n" + BODY)
    for coding in (CHUNKED, b"Transfer-Encoding: gzip\r\n", b"Transfer-Encoding:\r\n"):
        with pytest.raises(mod._Malformed):
            _begun(b"HTTP/1.0 200 X\r\n" + coding + b"\r\n" + BODY)
    with pytest.raises(mod._Malformed):
        _begun(b"HTTP/1.1 +200 X\r\n\r\n" + BODY)  # an unframed reply whose head is not intact is refused at the head


def test_the_body_of_an_unframed_reply_is_refused_by_its_read_before_a_byte_of_it_is_read(monkeypatch):
    mod, head = _module(), OK + b"\r\n"
    response = _begun(head + BODY)
    for amount in (None, -1, 0, 5, SIZE, 10**6):
        with pytest.raises(mod._Malformed):
            response.read(amount)
    assert response.fp.tell() == len(head)


@pytest.mark.parametrize("status,reason", [(200, b"OK"), (405, b"Method Not Allowed"), (409, b"Conflict"), (422, b"Unprocessable Entity")])
@pytest.mark.parametrize("fields", [b"", b"Connection: close\r\n", b"Transfer-Encoding: gzip\r\n"], ids=["no-field", "connection-close", "other-coding"])
def test_the_merge_a_transport_sends_keeps_the_status_of_a_reply_the_close_ends_and_is_sent_once(monkeypatch, wire_key, status, reason, fields):
    mod, merge = _module(), {"sha": HEAD, "merge_method": "merge"}
    opened = _wire(monkeypatch, _minted, b"HTTP/1.1 %d %s\r\n" % (status, reason) + fields + b"\r\n" + b'{"merged": true, "message": "done"}')

    answer = mod.GitHubTransport("merge", REPO, key_path=wire_key).request("PUT", MERGE, body=merge)

    assert answer == {"status": status, "data": None} and len(opened) == 2  # the token's connection, and the merge's
    sent = opened[1].sent
    assert sent.startswith(b"PUT " + MERGE.encode() + b" HTTP/1.1\r\n") and sent.count(b" HTTP/1.1\r\n") == 1
    assert json.loads(sent.partition(b"\r\n\r\n")[2]) == merge and opened[1].reading.closed


@pytest.mark.parametrize("status,reason", [(200, b"OK"), (409, b"Conflict")])
def test_a_merge_reply_that_the_close_of_a_real_connection_ends_is_its_status_alone_and_a_read_of_it_is_refused(monkeypatch, status, reason):
    mod, requests, reads = _module(), [], []
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(2)
    listener.settimeout(3)

    def serve():
        for _ in range(2):  # the merge and then a read; each answer is ended by the close of its connection
            try:
                connection, _ = listener.accept()
            except OSError:
                return
            with connection:
                asked = b""
                while b"\r\n\r\n" not in asked:
                    more = connection.recv(4096)
                    if not more:
                        return
                    asked += more
                head, _, body = asked.partition(b"\r\n\r\n")
                length = re.search(rb"(?i)content-length: *([0-9]+)", head)
                while length and len(body) < int(length[1]):
                    body += connection.recv(4096)
                requests.append((head.split(b"\r\n")[0], body))
                connection.sendall(b"HTTP/1.1 %d %s\r\nConnection: close\r\n\r\n" % (status, reason) + b'{"merged": true, "message": "done"}')

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    read = http.client.HTTPResponse.read
    monkeypatch.setattr(http.client.HTTPResponse, "read", lambda self, *a: reads.append(self.status) or read(self, *a))
    monkeypatch.setattr(mod, "_connect", lambda: http.client.HTTPConnection("127.0.0.1", listener.getsockname()[1], timeout=5))
    try:
        merged = mod._exchange("PUT", MERGE, f"Bearer {TOKEN}", {"sha": HEAD, "merge_method": "merge"})
        reads_of_the_merge = list(reads)
        with pytest.raises(mod.GitHubTransportError) as refused:
            mod._exchange("GET", f"/repos/{REPO}/pulls/7", f"Bearer {TOKEN}")
    finally:
        thread.join(10)
        listener.close()

    assert merged == (status, None, None) and reads_of_the_merge == [] and refused.value.reason == "bad_response"
    assert [line for line, _ in requests] == [b"PUT %s HTTP/1.1" % MERGE.encode(), b"GET /repos/%s/pulls/7 HTTP/1.1" % REPO.encode()]
    assert json.loads(requests[0][1]) == {"sha": HEAD, "merge_method": "merge"}


# ---- The declared representation of a 2xx body: no Content-Encoding, or exactly one identity; any other is refused before the decode ----
# The reader of the public marker judges the same declaration before it decodes the marker. The GitHub reads are projected as evidence,
# and they share this one receiver: a body in a coding that was never asked for (every request says Accept-Encoding: identity) is no
# evidence, even when it happens to be JSON. A non-2xx answer, a merge's answer and a 2xx answer with no body are not decoded, so not judged.

GZIPPED = gzip.compress(BODY)
CODED = {  # a Content-Encoding declaration that is not "no field" and not exactly one field whose whole value is identity
    "gzip": b"Content-Encoding: gzip\r\n", "br": b"Content-Encoding: br\r\n", "deflate": b"Content-Encoding: deflate\r\n",
    "compress": b"Content-Encoding: compress\r\n", "zstd": b"Content-Encoding: zstd\r\n", "x-gzip": b"Content-Encoding: x-gzip\r\n",
    "upper-case-coding": b"Content-Encoding: GZIP\r\n", "lower-case-name": b"content-encoding: gzip\r\n",
    "upper-case-name": b"CONTENT-ENCODING: br\r\n", "among-other-fields": b"Server: x\r\nContent-Encoding: gzip\r\nX-A: 1\r\n",
    "identity-then-gzip": b"Content-Encoding: identity, gzip\r\n", "gzip-then-identity": b"Content-Encoding: gzip, identity\r\n",
    "identity-twice-in-a-field": b"Content-Encoding: identity, identity\r\n", "identity-with-a-parameter": b"Content-Encoding: identity;q=1\r\n",
    "identity-and-a-word": b"Content-Encoding: identity x\r\n", "a-longer-word": b"Content-Encoding: identityx\r\n",
    "a-shorter-word": b"Content-Encoding: identit\r\n", "quoted": b'Content-Encoding: "identity"\r\n', "empty": b"Content-Encoding:\r\n",
    "blanks-only": b"Content-Encoding: \t \r\n", "comma": b"Content-Encoding: ,\r\n", "identity-and-a-comma": b"Content-Encoding: identity,\r\n",
    "identity-in-two-fields": b"Content-Encoding: identity\r\nContent-Encoding: identity\r\n",
    "identity-in-two-fields-of-two-cases": b"Content-Encoding: identity\r\ncontent-encoding: IDENTITY\r\n",
    "identity-and-gzip-in-two-fields": b"Content-Encoding: identity\r\nContent-Encoding: gzip\r\n",
    "gzip-and-identity-in-two-fields": b"Content-Encoding: gzip\r\nContent-Encoding: identity\r\n",
    "gzip-in-two-fields": b"Content-Encoding: gzip\r\nContent-Encoding: gzip\r\n",
    "empty-and-identity-in-two-fields": b"Content-Encoding:\r\nContent-Encoding: identity\r\n",
    "non-ascii-letter": "Content-Encoding: idéntity\r\n".encode(), "full-width-letters": "Content-Encoding: ｉｄｅｎｔｉｔｙ\r\n".encode(),
    "dotless-i": "Content-Encoding: ıdentity\r\n".encode(), "latin-1-byte": b"Content-Encoding: identit\xe9\r\n",
    "multibyte-alone": "Content-Encoding: é\r\n".encode(), "wildcard": b"Content-Encoding: *\r\n", "leading-comma": b"Content-Encoding: ,identity\r\n",
    "two-identities-without-blanks": b"Content-Encoding: identity,identity\r\n", "a-longer-word-before": b"Content-Encoding: xidentity\r\n",
    "split-token": b"Content-Encoding: ide ntity\r\n", "with-a-colon": b"Content-Encoding: identity:\r\n",
    "identity-in-three-fields": b"Content-Encoding: identity\r\n" * 3, "identity-then-empty-in-two-fields": b"Content-Encoding: identity\r\nContent-Encoding:\r\n",
    "empty-in-two-fields": b"Content-Encoding:\r\nContent-Encoding:\r\n"}
NUL_CODINGS = {  # a Content-Encoding value with a NUL or another control character: the line is no field line, so the head is not intact
    "identity-and-a-nul": b"identity\x00", "a-nul-alone": b"\x00", "a-nul-inside-the-token": b"ident\x00ity", "gzip-and-a-nul": b"gzip\x00",
    "multibyte-text-and-a-nul": "identité".encode() + b"\x00", "identity-and-a-control": b"identity\x01", "identity-and-a-delete": b"identity\x7f"}
UNCODED = {  # each is accepted: no Content-Encoding field, or exactly one whose whole value is the token identity, in any letter case
    "no-field": b"", "identity": b"Content-Encoding: identity\r\n", "upper-case": b"Content-Encoding: IDENTITY\r\n",
    "title-case": b"Content-Encoding: Identity\r\n", "mixed-case": b"Content-Encoding: iDeNtItY\r\n",
    "lower-case-name": b"content-encoding: identity\r\n", "upper-case-name": b"CONTENT-ENCODING: identity\r\n",
    "blanks-around-the-value": b"Content-Encoding: \t identity \t\r\n", "no-blank-after-the-colon": b"Content-Encoding:identity\r\n",
    "among-other-fields": b"Server: x\r\nContent-Encoding: identity\r\nX-A: 1\r\n",
    "other-fields-that-name-a-coding": b"Vary: Accept-Encoding\r\nX-Content-Encoding: gzip\r\nAccept-Encoding: gzip\r\nContent-Language: en\r\n"}
SOME_CODED = {name: CODED[name] for name in ("gzip", "identity-and-gzip-in-two-fields", "empty", "upper-case-name", "identity-in-two-fields")}
CODED_READS = {  # the reads whose answer is projected as evidence: path, the request's options, GitHub's body
    "pull": (f"/repos/{REPO}/pulls/7", {}, PULL), "pull-facts": (f"/repos/{REPO}/pulls/7", {"facts": True}, PULL),
    "ref": (REF, {}, json.dumps(WHOLE_REF).encode()), "ref-facts": (REF, {"facts": True}, json.dumps(WHOLE_REF).encode()),
    "check-runs-facts": (f"/repos/{REPO}/commits/{HEAD}/check-runs",
                         {"facts": True, "query": {"filter": "latest", "check_name": "quality", "per_page": 100}}, CHECKS)}


@pytest.mark.parametrize("fields", CODED.values(), ids=CODED)
def test_a_2xx_body_declared_in_any_coding_but_identity_is_refused_before_it_is_decoded(monkeypatch, fields):
    decoded, decode = [], json.loads
    monkeypatch.setattr(json, "loads", lambda *a, **k: decoded.append(a) or decode(*a, **k))
    for status in (200, 201):
        head = b"HTTP/1.1 %d X\r\n" % status + fields
        assert _over(monkeypatch, head + SIZED + b"\r\n" + BODY) == "bad_response", status
        assert _over(monkeypatch, head + CHUNKED + b"\r\n" + _chunks(BODY)) == "bad_response", status
        assert _over(monkeypatch, head + b"Content-Length: %d\r\n\r\n" % len(GZIPPED) + GZIPPED) == "bad_response", status
    assert decoded == []


@pytest.mark.parametrize("value", NUL_CODINGS.values(), ids=NUL_CODINGS)
def test_a_content_encoding_line_with_a_nul_or_a_control_character_is_no_field_line_so_the_head_is_refused_whatever_the_status_or_call(monkeypatch, value):
    for status in (200, 201, 204, 404, 409):
        head = b"HTTP/1.1 %d X\r\nContent-Encoding: " % status + value + b"\r\n"
        assert _over(monkeypatch, head + SIZED + b"\r\n" + BODY) == "bad_response", status
        assert _over(monkeypatch, head + CHUNKED + b"\r\n" + _chunks(BODY)) == "bad_response", status
        assert _over(monkeypatch, head + SIZED + b"\r\n" + BODY, "PUT", MERGE) == "bad_response", status


@pytest.mark.parametrize("values", [(b"identity", b"identity"), (b"identity", b"gzip"), (b"gzip", b"identity"), (b"", b"identity"), (b"gzip", b"gzip")],
                         ids=["identity-twice", "identity-then-gzip", "gzip-then-identity", "empty-then-identity", "gzip-twice"])
def test_two_content_encoding_fields_are_a_list_and_not_one_field_wherever_they_stand_among_the_fields(monkeypatch, values):
    first, second = (b"Content-Encoding: " + value + b"\r\n" for value in values)
    other = b"Server: x\r\n"
    for fields in (first + second + SIZED, first + SIZED + second, SIZED + first + second, first + other + SIZED + other + second):
        assert _over(monkeypatch, OK + fields + b"\r\n" + BODY) == "bad_response", fields
    for fields in (first + second + CHUNKED, first + CHUNKED + second, CHUNKED + first + second):
        assert _over(monkeypatch, OK + fields + b"\r\n" + _chunks(BODY)) == "bad_response", fields


def test_only_the_fields_of_the_final_reply_after_an_interim_one_are_judged_for_their_coding(monkeypatch):
    interim, coded, identity = b"HTTP/1.1 100 Continue\r\n", b"Content-Encoding: gzip\r\n", b"Content-Encoding: identity\r\n"
    assert _over(monkeypatch, interim + coded + b"\r\n" + OK + SIZED + b"\r\n" + BODY) == READ  # the interim reply's fields are dropped
    assert _over(monkeypatch, interim + identity + b"\r\n" + OK + identity + SIZED + b"\r\n" + BODY) == READ  # and are no second field of the final reply's
    assert _over(monkeypatch, interim + b"Server: x\r\n\r\n" + OK + coded + SIZED + b"\r\n" + BODY) == "bad_response"
    assert _over(monkeypatch, interim + identity + b"\r\n" + OK + coded + CHUNKED + b"\r\n" + _chunks(BODY)) == "bad_response"


@pytest.mark.parametrize("stream", [_Stream, _Dying], ids=["ends", "resets"])
def test_a_coded_2xx_answer_whose_body_cannot_be_read_whole_is_a_network_error_like_any_cut_answer(monkeypatch, stream):
    coded = OK + b"Content-Encoding: gzip\r\n"
    assert _over(monkeypatch, coded + SIZED + b"\r\n" + BODY[:10], stream=stream) == "network_error"
    assert _over(monkeypatch, coded + CHUNKED + b"\r\n" + _chunks(BODY)[:12], stream=stream) == "network_error"
    assert _over(monkeypatch, coded + CHUNKED + b"\r\n" + _chunks(BODY, last=b"0\r\n"), stream=stream) == "network_error"


@pytest.mark.parametrize("fields", UNCODED.values(), ids=UNCODED)
def test_a_2xx_body_with_no_coding_or_exactly_one_identity_is_decoded_whole(monkeypatch, fields):
    for status in (200, 201):
        head = b"HTTP/1.1 %d X\r\n" % status + fields
        assert _over(monkeypatch, head + SIZED + b"\r\n" + BODY) == (status, VALUE, False)
        assert _over(monkeypatch, head + CHUNKED + b"\r\n" + _chunks(BODY)) == (status, VALUE, False)


@pytest.mark.parametrize("status", [301, 302, 400, 401, 404, 409, 422, 500, 502])
def test_a_non_2xx_answer_is_not_judged_for_its_coding_but_its_head_still_is(monkeypatch, status):
    head = b"HTTP/1.1 %d X\r\n" % status
    for name, fields in SOME_CODED.items():
        for body in (BODY, GZIPPED, b""):
            assert _over(monkeypatch, _sized(body, head + fields)) == (status, None, False), (name, body[:4])
            if body:
                assert _over(monkeypatch, head + fields + CHUNKED + b"\r\n" + _chunks(body)) == (status, None, False), (name, body[:4])
    assert _over(monkeypatch, _sized(BODY, head + b"Content-Encoding: gzip\x00\r\n")) == "bad_response"


@pytest.mark.parametrize("fields", SOME_CODED.values(), ids=SOME_CODED)
def test_a_merge_reply_is_not_judged_for_its_coding(monkeypatch, fields):
    for status in (200, 409):
        head = b"HTTP/1.1 %d X\r\n" % status + fields
        assert _over(monkeypatch, head + SIZED + b"\r\n" + BODY, "PUT", MERGE) == (status, None, None)
        assert _over(monkeypatch, head + CHUNKED + b"\r\n" + _chunks(BODY), "PUT", MERGE) == (status, None, None)
        assert _over(monkeypatch, head + b"\r\n" + BODY, "PUT", MERGE, stream=_Dying) == (status, None, None)


@pytest.mark.parametrize("fields", SOME_CODED.values(), ids=SOME_CODED)
def test_a_2xx_answer_with_no_body_is_not_judged_for_its_coding(monkeypatch, fields):
    for status in (200, 201, 202):
        head = b"HTTP/1.1 %d X\r\n" % status + fields
        assert _over(monkeypatch, head + b"Content-Length: 0\r\n\r\n") == (status, None, False)
        assert _over(monkeypatch, head + CHUNKED + b"\r\n" + b"0\r\n\r\n") == (status, None, False)
    assert _over(monkeypatch, b"HTTP/1.1 204 X\r\n" + fields + b"\r\n") == (204, None, False)


@pytest.mark.parametrize("fields", [CODED["gzip"], CODED["identity-and-gzip-in-two-fields"], CODED["empty"]], ids=["gzip", "identity-and-gzip", "empty"])
@pytest.mark.parametrize("path,options,body", CODED_READS.values(), ids=CODED_READS)
def test_a_coded_2xx_answer_of_an_endpoint_is_a_bad_response_and_is_projected_to_nothing(monkeypatch, wire_key, path, options, body, fields):
    def answered(coding):
        return OK + coding + b"Content-Length: %d\r\n\r\n" % len(body) + body

    outcome, opened = _ask(monkeypatch, wire_key, _minted, answered(fields), path, **options)
    assert outcome == "bad_response" and len(opened) == 2
    outcome, opened = _ask(monkeypatch, wire_key, _minted, answered(UNCODED["upper-case"]), path, **options)  # the same read, declared identity
    assert isinstance(outcome, dict) and outcome["status"] == 200 and len(opened) == 2


@pytest.mark.parametrize("fields", [CODED["gzip"], CODED["identity-and-gzip-in-two-fields"], CODED["empty"], CODED["identity-in-two-fields"]],
                         ids=["gzip", "identity-and-gzip", "empty", "identity-in-two-fields"])
def test_a_coded_token_answer_mints_nothing_and_no_endpoint_is_asked(monkeypatch, wire_key, fields):
    def declared(coding):
        return lambda sent: _minted(sent).replace(b"Content-Length: ", coding + b"Content-Length: ", 1)

    outcome, opened = _ask(monkeypatch, wire_key, declared(fields), _sized(PULL))
    assert outcome == "bad_response" and len(opened) == 1
    outcome, opened = _ask(monkeypatch, wire_key, declared(UNCODED["identity"]), _sized(PULL))  # the same answer, declared identity
    assert outcome["status"] == 200 and len(opened) == 2
