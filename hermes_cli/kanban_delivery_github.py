"""GitHub App access for delivery: narrowed installation tokens, a fixed REST allowlist and leased
pushes, with no token in any result, error, log or file.

Nothing calls this yet. A transport serves one step on one repository. It signs the App JWT
in-process from the key file and mints one installation token naming only that step's permissions
and that repository. Every call is checked against REST_ALLOWLIST before any token or connection
exists, and results carry fixed fields only.

The push that carries the credential runs from a fresh bare repository in a private temporary
directory, made for that one push and removed after it. The commit is copied in from the card worktree
before any credential exists. The push then reads no git configuration the transport does not set,
inherits no variable from the host beyond what starting a process needs, may speak only GIT_ORIGIN's
own protocol, and names one URL, one refspec and its lease. So no hook, trace, URL rewrite, custom
transport or push setting of the worktree can reach it.

A fetch of main (GitHubTransport.fetch_main) runs the same way: the checkout's HEAD is copied in first,
the git that carries the credential fetches main alone, and the commit goes on from that copy into the
checkout's remote-tracking ref, with no credential.

A clone of main (GitHubTransport.clone_main) fetches main the same way into a fresh copy, then clones that
copy into a missing or empty folder, with no credential, and names the repository on GitHub as its origin.

A fetch of one commit (GitHubTransport.fetch_commit) runs the same way: the git that carries the credential fetches
that commit alone, named by its 40 hex digits, into a fresh copy, and the commit goes on from that copy into a bare
repository's one ref, with no credential. That exact fetch of one owner app commit is the release_source step's one
operation, and no other step's: the step makes no REST call, fetches no main and reads no other repository. One
transport fetches one commit, the first it is asked for, so its one token serves that commit alone.
"""
from __future__ import annotations

import base64
import http.client
import json
import os
import re
import shutil
import ssl
import subprocess
import tempfile
import time
from pathlib import Path
from types import MappingProxyType
from typing import NamedTuple
from urllib.parse import urlencode, urlsplit

import jwt

from agent.redact import redact_sensitive_text
from hermes_cli._subprocess_compat import noninteractive_git_env
from hermes_constants import get_default_hermes_root

APP_ID = "4485539"  # a string: GitHub requires the JWT issuer to be one
INSTALLATION_ID = 151217494
API_HOST = "api.github.com"
GIT_ORIGIN = "https://github.com"

# The only schemes a push may speak, and the only ones its git is allowed to use: https in
# production, file where a test points GIT_ORIGIN at a local root. ext::, ssh, git and plain http are
# refused, so no configured rewrite or helper program can stand in for the transport.
_PUSH_SCHEMES = ("https", "file")
# The whole environment of every git this module starts is built from these names: locations the
# operating system needs to start a process at all. Nothing git reads as policy is carried over: no
# configuration, transport, proxy, trust-store, askpass or trace variable can arrive from the host.
_GIT_ENV_NAMES = ("PATH", "SYSTEMROOT", "COMSPEC", "TEMP", "TMP", "TMPDIR")
# A fetch brings one ref, the admitted main, and writes one in the bound checkout, its remote-tracking ref,
# so the checkout's HEAD, branches, index and working tree never move.
_MAIN = "refs/heads/main"
_MAIN_TRACKING = "refs/remotes/origin/main"
# The origin a clone names: the bound repository on GitHub, never the copy it was made from, a test's
# GIT_ORIGIN or a credential.
_CLONE_ORIGIN = "https://github.com/{repository}.git"
# A commit fetch writes one ref in the bare repository it fills: the commit fetched, its history with it.
_FETCHED = "refs/heads/fetched"
# The one step that fetches a commit by its name (fetch_commit), and so the one step that fetches no main.
_COMMIT_STEP = "release_source"
# The one repository that step reads, the owner app: a fetch_commit bound to any other is refused before any token.
_COMMIT_REPOSITORY = "mtbitcr/raphael-workspace"

# Callers name a step, never a permission map, so these are the only token requests there are.
# On GitHub write includes read, and every token gets metadata read without asking.
STEP_PERMISSIONS = MappingProxyType({
    "publish": MappingProxyType({"contents": "write", "pull_requests": "write"}),  # T1
    "read_checks": MappingProxyType({  # T2; contents read: card A's read of main's ref before CI on the head is read
        "checks": "read", "actions": "read", "pull_requests": "read", "contents": "read"}),
    "merge": MappingProxyType({"contents": "write", "pull_requests": "write"}),  # T6
    "handoff": MappingProxyType({"pull_requests": "read"}),  # T7
    # The first commit of an empty repository (repo_bootstrap), owner decision D2: the only step that may
    # write workflows, so publish and merge can never change the workflow file it writes.
    "bootstrap": MappingProxyType({"contents": "write", "workflows": "write"}),
    # The release host's fetch of one exact owner app commit (owner app release plan card 2, the owner's answer to
    # Q1): contents read and nothing more. That fetch (fetch_commit, which no other step may make) is the step's one
    # operation, and one transport makes it for one commit: it makes no REST call, not even a branch head, fetches no
    # main and reads no other repository.
    "release_source": MappingProxyType({"contents": "read"}),
})

_COMPONENT = r"[A-Za-z0-9_](?:[A-Za-z0-9._-]*[A-Za-z0-9_-])?"
_BRANCH = re.compile(rf"(?!.*\.\.)(?!.*\.lock(?:/|$)){_COMPONENT}(?:/{_COMPONENT})*")
_SHA = re.compile(r"[0-9a-f]{40}")
_REPOSITORY = re.compile(r"[A-Za-z0-9-]+/(?!\.\.?$)[A-Za-z0-9_.-]+")
_TOKEN = re.compile(r"[A-Za-z0-9_.-]+")  # it travels in a header, so nothing that could split one
_SEGMENTS = {"number": r"[1-9][0-9]{0,9}", "id": r"[1-9][0-9]{0,19}", "sha": _SHA.pattern, "branch": _BRANCH.pattern}
_PAGE = {"per_page": r"[1-9][0-9]?|100", "page": r"[1-9][0-9]{0,3}"}
# The review step reads each required check of the delivery policy by its name, and those names ("All required
# checks pass", "quality") are ASCII letters in words split by single spaces: a check_name holds nothing else.
_CHECK_NAME = r"[A-Za-z]+(?: [A-Za-z]+)*"


class Endpoint(NamedTuple):
    method: str
    template: str
    permission: tuple[str, str] | None  # what the step must hold; None for the App's own token call
    query: MappingProxyType = MappingProxyType({})  # allowed parameters, each with its value pattern
    required_query: tuple[str, ...] = ()
    body: object = None  # when set, the one test a body must pass: the call sends nothing else
    steps: tuple[str, ...] | None = None  # when set, the only steps that may call it, whatever they hold


_TOKEN_ENDPOINT = Endpoint("POST", "/app/installations/{installation}/access_tokens", None)


def _close_body(body) -> bool:
    return isinstance(body, dict) and body == {"state": "closed"}


def _merge_body(body) -> bool:
    return (isinstance(body, dict) and body.keys() == {"sha", "merge_method"} and _is_sha(body["sha"])
            and body["merge_method"] == "merge")


# The plan's endpoint list and nothing else: no protection, rules, settings, hooks, collaborators,
# keys or installation management, and no GraphQL. Commit statuses are left out by the owner's call:
# the required checks of both repositories are check runs and the App holds no commit-statuses
# permission, so the transport offers no statuses read and a later merge fence takes an empty
# statuses list.
REST_ALLOWLIST = (
    Endpoint("GET", "/repos/{repo}/pulls", ("pull_requests", "read"), MappingProxyType(
        {"state": "open|closed|all", "head": rf"[A-Za-z0-9-]+:{_BRANCH.pattern}", "base": _BRANCH.pattern, **_PAGE})),
    Endpoint("POST", "/repos/{repo}/pulls", ("pull_requests", "write")),
    Endpoint("GET", "/repos/{repo}/pulls/{number}", ("pull_requests", "read")),
    # The close of a pull request a rework card replaced: its state, and no other field.
    Endpoint("PATCH", "/repos/{repo}/pulls/{number}", ("pull_requests", "write"), body=_close_body),
    # The merge, as a merge commit, of a pull request at exactly its approved head: that sha and method only.
    Endpoint("PUT", "/repos/{repo}/pulls/{number}/merge", ("contents", "write"), body=_merge_body),
    # The reviews a merge is decided on, read through this same fence.
    Endpoint("GET", "/repos/{repo}/pulls/{number}/reviews", ("pull_requests", "read"), MappingProxyType(_PAGE)),
    # T1's one branch read: the commit a head branch holds, and 404 when the branch does not exist.
    Endpoint("GET", "/repos/{repo}/git/ref/heads/{branch}", ("contents", "read")),
    Endpoint("GET", "/repos/{repo}/commits/{sha}/check-runs", ("checks", "read"),
             MappingProxyType({"filter": "latest|all", "check_name": _CHECK_NAME, **_PAGE})),
    # The failed tests a red slice job names on its own check run (an Actions job's id is its check run's).
    Endpoint("GET", "/repos/{repo}/check-runs/{id}/annotations", ("checks", "read"), MappingProxyType(_PAGE)),
    # The two reads of the outside-cause fact reader, and only its step's: the count of one check run's
    # annotations, and the files of one pull request.
    Endpoint("GET", "/repos/{repo}/check-runs/{id}", ("checks", "read"), steps=("read_checks",)),
    Endpoint("GET", "/repos/{repo}/pulls/{number}/files", ("pull_requests", "read"), MappingProxyType(_PAGE),
             steps=("read_checks",)),
    Endpoint("GET", "/repos/{repo}/actions/runs", ("actions", "read"),
             MappingProxyType({"head_sha": _SHA.pattern, **_PAGE}), ("head_sha",)),
    Endpoint("GET", "/repos/{repo}/actions/runs/{id}/jobs", ("actions", "read"),
             MappingProxyType({"filter": "latest|all", **_PAGE})),
    # GitHub answers with a redirect to signed log storage, which is never followed.
    Endpoint("GET", "/repos/{repo}/actions/jobs/{id}/logs", ("actions", "read")),
    _TOKEN_ENDPOINT,
)

# Fixed fields only: ids, SHAs, refs, states and counts, and of a user only its login (a review's
# author). Titles, bodies (but a listed review's first line), messages (but a check run annotation's
# title and message) and URLs never pass, nor headers.
_FIELDS = frozenset({
    "id", "number", "name", "state", "status", "conclusion", "merged", "mergeable", "mergeable_state",
    "sha", "head_sha", "merge_commit_sha", "commit_id", "ref", "head", "base", "app", "object", "check_suite",
    "total_count", "check_runs", "workflow_runs", "jobs", "steps", "run_id", "run_attempt", "user", "login",
})
_MAX_TEXT = 256
# The endpoints request(facts=True) answers: where the rows of the answer are (None: the answer is the
# list) and the method that projects one row. A pull, a check run and a ref are one object each.
_FACT_ROWS = MappingProxyType({
    "/repos/{repo}/commits/{sha}/check-runs": ("check_runs", "_check_run"),
    "/repos/{repo}/actions/runs": ("workflow_runs", "_workflow_run"),
    "/repos/{repo}/actions/runs/{id}/jobs": ("jobs", "_job"),
    "/repos/{repo}/check-runs/{id}/annotations": (None, "_annotation_fact"),
    "/repos/{repo}/pulls/{number}/files": (None, "_file"),
    "/repos/{repo}/check-runs/{id}": None,
    "/repos/{repo}/pulls/{number}": None,
    "/repos/{repo}/git/ref/heads/{branch}": None,
})


class GitHubTransportError(Exception):
    """A refusal or failure named by a fixed reason code, never by a request, response or token."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def _connect() -> http.client.HTTPConnection:
    # http.client follows no redirect and reads no proxy or netrc setting; httpcore's DEBUG trace
    # would log response headers. Its wire debugging is switched off in _exchange.
    # Built directly: create_default_context opens the file that SSLKEYLOGFILE names. This context
    # checks the hostname and requires a verified certificate, as create_default_context does.
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.load_default_certs()
    return http.client.HTTPSConnection(API_HOST, timeout=30, context=context)


def _names_next_page(link: str | None) -> bool | None:
    """Whether GitHub's Link header names a next page (rel="next"): False when it names none or
    there is none, None when it cannot be read. Only this fact leaves the transport, never the header."""
    if link is None:
        return False
    rels = [re.fullmatch(r'\s*<[^<>]*>\s*;\s*rel="([\w ]+)"\s*', value) for value in link.split(",")]
    if not all(rels):
        return None
    return any("next" in rel[1].lower().split() for rel in rels)


# An answer is read as raw bytes (RFC 9112 2.2, 4, 5, 6.3, 7.1.1; RFC 9110 5.6, 8.4, 8.6) and matched whole, line by line: http.client's parser
# and the email package normalize what they read (a sign or underscore in the status code or the length, a bare LF as a line end, a
# name with a space, a body no framing ends, a lax chunk decoder) and so hide a malformed message. The head is judged whole when it is
# read, and so are framing fields that are invalid or contradict each other; whether the framing proves a body complete is judged where the
# body is read (a merge's never is), and the coding it declares where it would be decoded. Comparisons are on bytes, ASCII only.
_WIRE_TOKEN = rb"[!#$%&'*+.^_`|~0-9A-Za-z-]+"
_WIRE_QUOTED = rb'"(?:[\t\x20\x21\x23-\x5b\x5d-\x7e\x80-\xff]|\\[\t\x20-\x7e\x80-\xff])*"'
_WIRE_TEXT = rb"[\t\x20-\x7e\x80-\xff]*"
_STATUS_LINE = re.compile(rb"HTTP/1\.([0-9]) ([1-9][0-9]{2}) " + _WIRE_TEXT + rb"\r\n")  # the reason may be empty, the blank after the code may not
_FIELD_LINE = re.compile(rb"(" + _WIRE_TOKEN + rb"):(" + _WIRE_TEXT + rb")\r\n")  # also each trailer line
_LENGTH_DIGITS = re.compile(rb"[0-9]+")
_CHUNKED_CODING = re.compile(rb"chunked", re.IGNORECASE)
# A chunk line is the hex size and then extensions (blanks only around ";" and "="; a value is a token or a quoted string).
_CHUNK_LINE = re.compile(rb"([0-9A-Fa-f]+)(?:[ \t]*;[ \t]*" + _WIRE_TOKEN + rb"(?:[ \t]*=[ \t]*(?:" + _WIRE_TOKEN + rb"|" + _WIRE_QUOTED
                         + rb"))?)*\r\n")
_MAX_LINE, _MAX_TRAILER = 1024, 64  # a chunk-size or trailer line with its CR LF; trailer lines
_MAX_HEAD_LINE, _MAX_HEAD_LINES, _MAX_INTERIM = 65536, 100, 8  # as http.client: a status or field line; the lines of a section; interim replies


class _Malformed(Exception):
    """A complete answer line, head or body that is not intact. Neither an OSError nor an HTTPException: a dropped or short
    connection is another failure."""


def _wire_line(fp, limit: int) -> bytes:
    line = fp.readline(limit + 1)
    if len(line) > limit:
        raise _Malformed
    if not line.endswith(b"\n"):  # the stream ended inside the line; a line that holds a bare CR or LF is judged by its caller
        raise http.client.IncompleteRead(b"")
    return line


def _head(fp):
    """One reply's status line and header section: (version 10 or 11, status, fields), the fields as a list of (lower-case name,
    value without its outer blanks). A line that is no status line or no field line, or a section of too many lines, is malformed."""
    status = _STATUS_LINE.fullmatch(_wire_line(fp, _MAX_HEAD_LINE))
    if status is None:
        raise _Malformed
    fields = []
    for _ in range(_MAX_HEAD_LINES):
        line = _wire_line(fp, _MAX_HEAD_LINE)
        if line == b"\r\n":
            return (10 if status[1] == b"0" else 11), int(status[2]), fields
        field = _FIELD_LINE.fullmatch(line)
        if field is None:
            raise _Malformed
        fields.append((field[1].lower(), field[2].strip(b" \t")))
    raise _Malformed


def _no_duplicate_keys(pairs):
    if len({key for key, _ in pairs}) != len(pairs):  # keys are compared after decoding
        raise ValueError("duplicate key")
    return dict(pairs)


def _refuse_constant(name):
    raise ValueError(name)  # NaN and the infinities are no JSON


def _uncoded(fields) -> bool:
    """True when the reply has no Content-Encoding field, or exactly one whose whole value is the token identity (any letter case)."""
    codings = [value for name, value in fields if name == b"content-encoding"]
    return not codings or (len(codings) == 1 and codings[0].lower() == b"identity")


class _Response(http.client.HTTPResponse):
    """An answer that this module reads: http.client's own parsing of the status line, the fields and the framing is not used."""

    def begin(self):
        for _ in range(_MAX_INTERIM + 1):
            version, status, fields = _head(self.fp)
            if status != 100:  # the interim reply that http.client skips too, with a section of its own
                break
        else:
            raise _Malformed
        lengths = [value for name, value in fields if name == b"content-length"]  # a repeated field is not one length
        codings = [value for name, value in fields if name == b"transfer-encoding"]
        self.version, self.status, self.reason, self.fields = version, status, "", fields
        self.chunked, self.length, self.will_close, self.unframed = False, None, True, False  # one request per connection
        if status < 200 or status in (204, 304):
            self.length = 0  # no body, whatever the fields say
        elif len(lengths) > 1 or (lengths and codings) or (codings and version == 10) or (lengths and not _LENGTH_DIGITS.fullmatch(lengths[0])):
            raise _Malformed  # framing fields that are invalid or contradict each other: no head to trust, whatever call it answers
        elif lengths:
            self.length = int(lengths[0].lstrip(b"0")[:19] or b"0")  # 19 digits are past any body; int() refuses thousands
        elif len(codings) == 1 and _CHUNKED_CODING.fullmatch(codings[0]):
            self.chunked = True
        else:
            self.unframed = True  # only the end of the connection, or a coding that does not end in chunked, ends the body

    def read(self, amt=None):
        if self.unframed:  # a cut body would look whole; a call that never reads its body (a merge's) does not come here
            raise _Malformed
        return super().read(amt)

    def getheader(self, name, default=None):
        values = [value.decode("latin-1") for field, value in self.fields if field == name.lower().encode("latin-1")]
        return ", ".join(values) if values else default

    def _safe_read(self, amt):
        data = []
        while amt > 0:  # in pieces: a length is a claim, not an allocation
            piece = self.fp.read(min(amt, 65536))
            if not piece:
                raise http.client.IncompleteRead(b"")
            data.append(piece)
            amt -= len(piece)
        return b"".join(data)

    def _read_chunked(self, amt=None):
        data = []
        while True:
            size = _CHUNK_LINE.fullmatch(_wire_line(self.fp, _MAX_LINE))
            if size is None:
                raise _Malformed
            left = int(size[1], 16)
            if not left:
                break
            data.append(self._safe_read(left))
            if self._safe_read(2) != b"\r\n":
                raise _Malformed
        for _ in range(_MAX_TRAILER + 1):  # trailer lines are dropped; the empty line ends the body
            line = _wire_line(self.fp, _MAX_LINE)
            if line == b"\r\n":
                self._close_conn()
                return b"".join(data)
            if _FIELD_LINE.fullmatch(line) is None:
                raise _Malformed
        raise _Malformed


def _exchange(method: str, target: str, authorization: str, payload=None) -> tuple[int, object, bool | None]:
    """One request to GitHub: the status, the decoded body of a 2xx answer (else None), and whether
    its Link header names a next page (:func:`_names_next_page`). No header is passed on. The whole
    message is judged before any of it is used: a status line, field lines, framing, body or JSON
    that is not intact and unambiguous is a "bad_response", a dropped or short one a "network_error".
    So is a 2xx body that declares a content coding (:func:`_uncoded`): every request asks for
    identity, and a body in another coding is no evidence even when it parses. A body is read only
    when a length or chunks end it. A merge's answer is its head alone: its body is never read, so
    nothing need end it (the close of the connection may), but its head and its framing fields must
    be intact."""
    body = None if payload is None else json.dumps(payload).encode()
    headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28",
               "User-Agent": "hermes-kanban-delivery", "Authorization": authorization}
    if body is not None:
        headers["Content-Type"] = "application/json"
    connection = _connect()
    # Any level above 0, which a host process may set as the class default, prints every header,
    # Authorization included; the response takes its level from the connection.
    connection.set_debuglevel(0)
    connection.response_class = _Response
    response = failure = status = raw = more = None
    try:
        connection.request(method, target, body=body, headers=headers)
        response = connection.getresponse()
        status = response.status  # kept before any body is read
        if not (method == "PUT" and target.endswith("/merge")):
            raw, more = response.read(), _names_next_page(response.getheader("Link"))
    except _Malformed:
        failure = "bad_response"
    except (OSError, http.client.HTTPException):
        failure = "network_error"
    finally:
        if response is not None:
            response.close()
        connection.close()
    # Raised after the handler, not inside it: a chained IncompleteRead or JSONDecodeError would
    # carry the body, which for the token call holds the token.
    if failure is not None:
        raise GitHubTransportError(failure)
    if not 200 <= status < 300 or not raw:
        return status, None, more  # GitHub's error text and redirect targets are never passed on
    if not _uncoded(response.fields):  # only a body that is about to be decoded is judged for its coding
        raise GitHubTransportError("bad_response")
    try:
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=_no_duplicate_keys, parse_constant=_refuse_constant)
    except (ValueError, RecursionError):
        value = None
    if not isinstance(value, (dict, list)):
        raise GitHubTransportError("bad_response")
    return status, value, more


def _app_jwt(key_path: Path) -> str:
    """The App's JWT, signed here from the key file: no helper program and no copy of the key."""
    now = int(time.time())
    try:
        key = key_path.read_bytes()
    except OSError:
        raise GitHubTransportError("app_key_unavailable") from None
    try:
        # Backdated for clock drift; GitHub refuses a JWT that lives longer than ten minutes.
        return jwt.encode({"iat": now - 60, "exp": now + 540, "iss": APP_ID}, key, algorithm="RS256")
    except (ValueError, TypeError, jwt.PyJWTError):
        raise GitHubTransportError("app_key_invalid") from None


def _path_pattern(template: str, repository: str) -> re.Pattern[str]:
    """An anchored pattern for one template, where {repo} matches only the bound repository."""
    pattern = re.escape(template).replace(re.escape("{repo}"), re.escape(repository))
    for name, segment in _SEGMENTS.items():
        pattern = pattern.replace(re.escape(f"{{{name}}}"), segment)
    return re.compile(pattern)


def _holds(permissions, needed: tuple[str, str]) -> bool:
    name, level = needed
    return permissions.get(name) in ("write", level)


def _is_sha(value) -> bool:
    return isinstance(value, str) and _SHA.fullmatch(value) is not None


def _basic(token: str) -> str:
    """The token as git's Basic authorization header carries it."""
    return base64.b64encode(f"x-access-token:{token}".encode()).decode()


def _git_base_env(home: str) -> dict[str, str]:
    """The environment of every git a push starts, built name by name rather than as a copy of
    os.environ with entries removed. *home* is the push's private directory, and the only git
    configuration file read there is the empty one the transport made."""
    env = noninteractive_git_env({name: os.environ[name] for name in _GIT_ENV_NAMES if name in os.environ})
    env["GIT_CONFIG_NOSYSTEM"] = "1"  # the system file is not read, whatever GIT_CONFIG_SYSTEM says
    env["GIT_CONFIG_GLOBAL"] = os.path.join(home, ".gitconfig")  # nor ~/.gitconfig: this empty file instead
    env["HOME"] = env["XDG_CONFIG_HOME"] = home  # nor the XDG file, nor the ~/.netrc that curl reads
    return env


def _run_git(argv: list[str], env: dict[str, str]) -> subprocess.CompletedProcess | None:
    """One git with nothing to read on stdin; None when it could not start or did not finish.

    The program is the absolute git found on the absolute PATH entries only, and it runs in the
    push's private directory (*env*'s HOME), so no git in the caller's working directory or in a
    relative PATH entry can start."""
    search = os.pathsep.join(entry for entry in env.get("PATH", "").split(os.pathsep) if os.path.isabs(entry))
    program = shutil.which("git", path=search)
    if not program or not os.path.isabs(program):
        return None
    try:
        return subprocess.run([program, *argv[1:]], env=env, cwd=env["HOME"], stdin=subprocess.DEVNULL,
                              capture_output=True, timeout=300)
    except (OSError, subprocess.SubprocessError):
        return None


def _copy_commit(home: str, worktree: str | Path, sha: str, ref: str) -> str:
    """A fresh bare repository in *home* holding commit *sha* and its history under *ref*, copied
    from the worktree before any credential exists. Of the gits a push starts, only the one that
    serves this copy reads the worktree's own configuration."""
    env = _git_base_env(home)
    repository = os.path.join(home, "push.git")
    try:
        Path(env["GIT_CONFIG_GLOBAL"]).touch(exist_ok=False)  # the global configuration: empty
    except OSError:
        raise GitHubTransportError("push_failed") from None
    # An empty --template= copies no sample hook or other file: the repository holds what init writes.
    init = ["git", "init", "--bare", "--quiet", "--template=", repository]
    # Only the file protocol, from the worktree's absolute path, for exactly this commit and no tag.
    fetch = ["git", "-c", "protocol.allow=never", "-c", "protocol.file.allow=always", "--git-dir", repository,
             "fetch", "--no-tags", "--no-write-fetch-head", os.path.abspath(worktree), f"{sha}:{ref}"]
    for argv in (init, fetch):
        result = _run_git(argv, env)
        if result is None or result.returncode != 0:
            raise GitHubTransportError("push_failed")
    return repository


def _commit_of(result: subprocess.CompletedProcess | None) -> str:
    """The commit a successful ``rev-parse --verify`` printed, or "" when it printed none."""
    text = result.stdout.decode("utf-8", "replace").strip() if result is not None and result.returncode == 0 else ""
    return text if _is_sha(text) else ""


class GitHubTransport:
    """One step's GitHub access to one repository, through one narrowed installation token."""

    def __init__(self, step: str, repository: str, *, key_path: str | Path | None = None):
        if not isinstance(step, str) or step not in STEP_PERMISSIONS:
            raise GitHubTransportError("unknown_step")
        if not isinstance(repository, str) or not _REPOSITORY.fullmatch(repository):
            raise GitHubTransportError("bad_repository")
        self.step = step
        self.repository = repository
        self._permissions = STEP_PERMISSIONS[step]
        # One App key serves the whole machine, so it lives under the Hermes root, never under the
        # profile HERMES_HOME a worker runs with.
        self._key_path = Path(key_path) if key_path is not None else (
            get_default_hermes_root() / "secrets" / "github-app" / "raphael-agent-factory.pem")
        self._routes = [(e, _path_pattern(e.template, repository)) for e in REST_ALLOWLIST if e.permission]
        self._token: str | None = None
        self._commit: str | None = None  # the one commit fetch_commit serves, bound at its first call

    def request(self, method: str, path: str, *, query=None, body=None, facts: bool = False) -> dict:
        """Call one allowlisted endpoint. Returns {"status", "data"}, where data holds the fixed
        fields of a 2xx JSON answer and is None for anything else. A listed page of reviews also
        says whether GitHub names a next page: "next_page" is True, False, or None when unknown.
        A merge's answer is its status alone: its body is never read.

        With facts=True, only the read_checks step's GET of an endpoint of _FACT_ROWS, the answer is
        projected for the outside-cause classifier instead: only the fields it reads, each validated
        as it leaves, with None for a field that is absent, of the wrong type, or that the standard
        projection would change (a masked credential, a string past _MAX_TEXT), and "next_page" on
        every answer. A branch ref's answer carries its "ref" and its object's "sha" and "type"."""
        endpoint = next((e for e, pattern in self._routes if e.method == method
                         and isinstance(path, str) and pattern.fullmatch(path)), None)
        if endpoint is None:
            raise GitHubTransportError("endpoint_not_allowed")
        values = {key: str(value) for key, value in (query or {}).items()}
        if not set(endpoint.required_query) <= values.keys() or not all(
                key in endpoint.query and re.fullmatch(endpoint.query[key], value) for key, value in values.items()):
            raise GitHubTransportError("query_not_allowed")
        if self.step == _COMMIT_STEP or not _holds(self._permissions, endpoint.permission) or (
                endpoint.steps is not None and self.step not in endpoint.steps):
            raise GitHubTransportError("step_not_permitted")  # release_source's one operation is fetch_commit
        if facts and (self.step != "read_checks" or method != "GET" or endpoint.template not in _FACT_ROWS):
            raise GitHubTransportError("step_not_permitted")
        if endpoint.body is not None and not endpoint.body(body):
            raise GitHubTransportError("body_not_allowed")
        target = f"{path}?{urlencode(values)}" if values else path
        status, value, *paging = _exchange(method, target, f"Bearer {self._installation_token()}", body)
        value = value if 200 <= status < 300 else None  # no error's body is passed on
        if facts:
            return {"status": status, "data": None if value is None else self._facts(endpoint.template, value),
                    "next_page": paging[0] if paging and isinstance(paging[0], bool) else None}
        if endpoint.template.endswith("/reviews") and method == "GET" and isinstance(value, list):
            return {"status": status, "data": [self._review(review) for review in value],
                    "next_page": paging[0] if paging and isinstance(paging[0], bool) else None}
        if endpoint.template.endswith("/annotations") and isinstance(value, list):
            return {"status": status, "data": [self._annotation(annotation) for annotation in value]}
        data = None if value is None else self._project(value)
        return {"status": status, "data": data}

    def branch_head(self, branch: str) -> str | None:
        """The commit `branch` holds now, or None when GitHub answers 404: the branch does not exist."""
        answer = self.request("GET", f"/repos/{self.repository}/git/ref/heads/{branch}")
        if answer["status"] == 404:
            return None
        target = answer["data"].get("object") if isinstance(answer["data"], dict) else None
        sha = target.get("sha") if isinstance(target, dict) else None
        if answer["status"] != 200 or not _is_sha(sha):
            raise GitHubTransportError("bad_response")
        return sha

    def push(self, worktree: str | Path, branch: str, sha: str, *, expected: str) -> dict:
        """Push commit `sha` to `branch`, leased on what the branch holds now: the commit `expected`,
        or "" when the branch must not exist yet."""
        if not (isinstance(branch, str) and _BRANCH.fullmatch(branch) and _is_sha(sha)
                and (expected == "" or _is_sha(expected))):
            raise GitHubTransportError("bad_push_target")
        if not _holds(self._permissions, ("contents", "write")):
            raise GitHubTransportError("step_not_permitted")
        ref = f"refs/heads/{branch}"
        url, scheme = self._push_url()  # the destination, fixed before any credential exists
        try:
            home = tempfile.mkdtemp(prefix="hermes-delivery-push-")  # mode 0700, for this one push
        except OSError:
            raise GitHubTransportError("push_failed") from None
        try:
            repository = _copy_commit(home, worktree, sha, ref)
            # Only GIT_ORIGIN's own protocol, so no rewrite to ext:: or ssh:// can be carried out. One
            # URL, one refspec and its lease, and --no-follow-tags, so nothing adds a ref beside them.
            argv = ["git", "-c", "protocol.allow=never", "-c", f"protocol.{scheme}.allow=always",
                    "--git-dir", repository, "push", "--porcelain", "--no-follow-tags",
                    f"--force-with-lease={ref}:{expected}", url, f"{sha}:{ref}"]
            result = _run_git(argv, self._git_env(_git_base_env(home)))  # the token is minted here
        finally:
            shutil.rmtree(home, ignore_errors=True)  # the repository, its copy of the commit and the config
        if result is None:
            raise GitHubTransportError("push_failed")
        # Bytes, decoded here with replacement: a strict decode fails with an error that carries git's
        # output, and with it whatever git echoed of the credential.
        lines = result.stdout.decode("utf-8", "replace").splitlines()
        line = next((fields for fields in (text.split("\t") for text in lines)
                     if len(fields) == 3 and fields[1].endswith(f":{ref}")), None)
        if line and line[0] == "!" and line[2].endswith("(stale info)"):
            raise GitHubTransportError("push_lease_mismatch")
        if result.returncode != 0 or not line or line[0] not in {"*", " ", "+", "="}:
            raise GitHubTransportError("push_failed")
        return {"state": "up_to_date" if line[0] == "=" else "pushed", "branch": branch, "head": sha}

    def fetch_main(self, checkout: str | Path) -> str:
        """Fetch the commit main holds now into the repository at `checkout` as its
        refs/remotes/origin/main, and nothing else, and return it: the checkout's HEAD, branches, index and
        working tree never move. As in a push, the git that carries the credential runs in a fresh bare
        repository in a private temporary directory, here seeded with the checkout's HEAD so only the newer
        history travels, and the commit goes on into the checkout from that copy with no credential."""
        if self.step == _COMMIT_STEP or not _holds(self._permissions, ("contents", "read")):
            raise GitHubTransportError("step_not_permitted")
        url, scheme = self._push_url()  # the source, fixed before any credential exists
        checkout = os.path.abspath(checkout)
        try:
            home = tempfile.mkdtemp(prefix="hermes-delivery-fetch-")  # mode 0700, for this one fetch
        except OSError:
            raise GitHubTransportError("fetch_failed") from None
        try:
            env = _git_base_env(home)
            head = _commit_of(_run_git(["git", "-C", checkout, "rev-parse", "--verify", "HEAD^{commit}"], env))
            try:
                repository = _copy_commit(home, checkout, head, "refs/heads/seed") if head else None
            except GitHubTransportError:
                repository = None
            if repository is None:
                raise GitHubTransportError("fetch_failed")
            # Only GIT_ORIGIN's own protocol, one URL and one refspec, main into its remote-tracking ref, and
            # no tag, FETCH_HEAD or maintenance run beside it.
            argv = ["git", "-c", "protocol.allow=never", "-c", f"protocol.{scheme}.allow=always",
                    "--git-dir", repository, "fetch", "--no-tags", "--no-write-fetch-head", "--no-auto-maintenance",
                    url, f"+{_MAIN}:{_MAIN_TRACKING}"]
            fetched = _run_git(argv, self._git_env(_git_base_env(home)))  # the token is minted here
            if fetched is None or fetched.returncode != 0:
                raise GitHubTransportError("fetch_failed")
            sha = _commit_of(_run_git(
                ["git", "--git-dir", repository, "rev-parse", "--verify", f"{_MAIN_TRACKING}^{{commit}}"], env))
            # Into the checkout from that copy, with no credential: only the file protocol, this one commit into
            # its one ref, and no tag, prune, FETCH_HEAD, submodule fetch or maintenance run.
            copy = ["git", "-c", "protocol.allow=never", "-c", "protocol.file.allow=always", "-C", checkout,
                    "fetch", "--no-tags", "--no-prune", "--no-write-fetch-head", "--no-recurse-submodules",
                    "--no-auto-maintenance", repository, f"+{sha}:{_MAIN_TRACKING}"]
            copied = _run_git(copy, env) if sha else None
            if copied is None or copied.returncode != 0:
                raise GitHubTransportError("fetch_failed")
        finally:
            shutil.rmtree(home, ignore_errors=True)  # the copy, the history fetched into it and the config
        return sha

    def clone_main(self, target: str | Path) -> str:
        """Clone the commit main holds now into `target`, a folder that is missing or empty, and return it:
        the clone's HEAD is its main at that commit, and its origin is the repository on GitHub with no
        credential. fetch_main cannot do this, as it needs the HEAD a fresh clone does not have yet. As there,
        the git that carries the credential fetches main alone into a fresh bare repository in a private
        temporary directory, and the clone is made from that copy with no credential."""
        if self.step == _COMMIT_STEP or not _holds(self._permissions, ("contents", "read")):
            raise GitHubTransportError("step_not_permitted")
        url, scheme = self._push_url()  # the source, fixed before any credential exists
        target = os.path.abspath(target)
        try:
            occupied = os.path.lexists(target) and bool(os.listdir(target))
        except OSError:  # a file, or a folder that cannot be listed
            occupied = True
        if occupied:
            raise GitHubTransportError("clone_target_not_empty")  # before any git runs or a token exists
        try:
            home = tempfile.mkdtemp(prefix="hermes-delivery-clone-")  # mode 0700, for this one clone
        except OSError:
            raise GitHubTransportError("clone_failed") from None
        try:
            env = _git_base_env(home)
            repository = os.path.join(home, "clone.git")
            try:
                Path(env["GIT_CONFIG_GLOBAL"]).touch(exist_ok=False)  # the global configuration: empty
            except OSError:
                raise GitHubTransportError("clone_failed") from None
            init = _run_git(["git", "init", "--bare", "--quiet", "--template=", repository], env)
            if init is None or init.returncode != 0:
                raise GitHubTransportError("clone_failed")
            # Only GIT_ORIGIN's own protocol, one URL and one refspec, main alone, and no tag, FETCH_HEAD or
            # maintenance run beside it.
            argv = ["git", "-c", "protocol.allow=never", "-c", f"protocol.{scheme}.allow=always",
                    "--git-dir", repository, "fetch", "--no-tags", "--no-write-fetch-head", "--no-auto-maintenance",
                    url, f"{_MAIN}:{_MAIN}"]
            fetched = _run_git(argv, self._git_env(_git_base_env(home)))  # the token is minted here
            if fetched is None or fetched.returncode != 0:
                raise GitHubTransportError("clone_failed")
            sha = _commit_of(_run_git(["git", "--git-dir", repository, "rev-parse", "--verify", f"{_MAIN}^{{commit}}"],
                                      env))
            if not sha:
                raise GitHubTransportError("clone_failed")
            # Into the folder from that copy, with no credential: only the file protocol, main checked out, and an
            # empty --template=, so no sample hook. A clone git cannot finish is removed by git itself. Then the
            # copy's path, gone with this directory, gives way to GitHub's address as the origin.
            clone = ["git", "-c", "protocol.allow=never", "-c", "protocol.file.allow=always", "clone", "--quiet",
                     "--template=", "--branch", "main", repository, target]
            origin = ["git", "-C", target, "remote", "set-url", "origin",
                      _CLONE_ORIGIN.format(repository=self.repository)]
            for argv in (clone, origin):
                result = _run_git(argv, env)
                if result is None or result.returncode != 0:
                    raise GitHubTransportError("clone_failed")
        finally:
            shutil.rmtree(home, ignore_errors=True)  # the copy, the history fetched into it and the config
        return sha

    def fetch_commit(self, copy: str | Path, sha: str) -> str:
        """Fetch the one commit `sha`, named by its 40 lowercase hex digits, into the bare repository at `copy` as its
        one ref, with the commit's history and nothing else, and return it: no short, symbolic or relative name
        reaches a git. Only the release_source step fetches this way, the release host's fetch of one exact owner app
        commit. As in fetch_main, the git that carries the credential runs in a fresh bare repository in a private
        temporary directory, and the commit goes on into `copy` from that repository with no credential."""
        if self.step != _COMMIT_STEP or self.repository != _COMMIT_REPOSITORY:
            raise GitHubTransportError("step_not_permitted")  # the owner app's commits alone: before any token or git
        if not _is_sha(sha):
            raise GitHubTransportError("bad_commit")  # before any token, folder or git exists
        if self._commit is None:
            self._commit = sha  # bound before any credential exists, and kept though this fetch fails
        elif self._commit != sha:
            raise GitHubTransportError("step_not_permitted")  # one credential, one commit: another needs a transport
        url, scheme = self._push_url()  # the source, fixed before any credential exists
        copy = os.path.abspath(copy)
        try:
            home = tempfile.mkdtemp(prefix="hermes-delivery-commit-")  # mode 0700, for this one fetch
        except OSError:
            raise GitHubTransportError("fetch_failed") from None
        try:
            env = _git_base_env(home)
            repository = os.path.join(home, "commit.git")
            try:
                Path(env["GIT_CONFIG_GLOBAL"]).touch(exist_ok=False)  # the global configuration: empty
            except OSError:
                raise GitHubTransportError("fetch_failed") from None
            bare = _run_git(["git", "--git-dir", copy, "rev-parse", "--is-bare-repository"], env)
            if bare is None or bare.returncode != 0 or bare.stdout.strip() != b"true":
                raise GitHubTransportError("fetch_failed")  # no bare repository at `copy`: before any credential exists
            init = _run_git(["git", "init", "--bare", "--quiet", "--template=", repository], env)
            if init is None or init.returncode != 0:
                raise GitHubTransportError("fetch_failed")
            # Only GIT_ORIGIN's own protocol, one URL and one refspec, this commit alone by its name, and no tag,
            # FETCH_HEAD or maintenance run beside it.
            argv = ["git", "-c", "protocol.allow=never", "-c", f"protocol.{scheme}.allow=always",
                    "--git-dir", repository, "fetch", "--no-tags", "--no-write-fetch-head", "--no-auto-maintenance",
                    url, f"{sha}:{_FETCHED}"]
            fetched = _run_git(argv, self._git_env(_git_base_env(home)))  # the token is minted here
            if fetched is None or fetched.returncode != 0:
                raise GitHubTransportError("fetch_failed")
            # Into the copy from that repository, with no credential: only the file protocol, this one commit into
            # its one ref, and no tag, prune, FETCH_HEAD, submodule fetch or maintenance run.
            copied = _run_git(["git", "-c", "protocol.allow=never", "-c", "protocol.file.allow=always",
                               "--git-dir", copy, "fetch", "--no-tags", "--no-prune", "--no-write-fetch-head",
                               "--no-recurse-submodules", "--no-auto-maintenance", repository, f"+{sha}:{_FETCHED}"],
                              env)
            held = _run_git(["git", "--git-dir", copy, "rev-parse", "--verify", f"{_FETCHED}^{{commit}}"], env)
            if copied is None or copied.returncode != 0 or _commit_of(held) != sha:
                raise GitHubTransportError("fetch_failed")
        finally:
            shutil.rmtree(home, ignore_errors=True)  # the fetch's repository, the history in it and the config
        return sha

    def _installation_token(self) -> str:
        if self._token is None:
            self._token = self._mint()
        return self._token

    def _mint(self) -> str:
        """One installation token naming only this step's permissions and this one repository."""
        request = {"repositories": [self.repository.split("/")[1]], "permissions": dict(self._permissions)}
        target = _TOKEN_ENDPOINT.template.format(installation=INSTALLATION_ID)
        status, value, *_ = _exchange("POST", target, f"Bearer {_app_jwt(self._key_path)}", request)
        token = value.get("token") if status == 201 and isinstance(value, dict) else None
        if not isinstance(token, str) or not _TOKEN.fullmatch(token):
            raise GitHubTransportError("token_request_failed")
        granted = value.get("permissions")
        names = [r.get("full_name") for r in value.get("repositories") or () if isinstance(r, dict)]
        if names != [self.repository] or not isinstance(granted, dict) or {
                key: level for key, level in granted.items() if key != "metadata"} != request["permissions"]:
            raise GitHubTransportError("token_scope_mismatch")
        return token

    def _push_url(self) -> tuple[str, str]:
        """The one address this push may reach, built from GIT_ORIGIN and the bound repository, and
        the one scheme its git may speak. Checked here, before a credential is minted."""
        origin = urlsplit(GIT_ORIGIN)
        if origin.scheme not in _PUSH_SCHEMES or origin.query or origin.fragment or "@" in origin.netloc:
            raise GitHubTransportError("bad_push_target")
        return f"{GIT_ORIGIN}/{self.repository}.git", origin.scheme

    def _git_env(self, env: dict[str, str]) -> dict[str, str]:
        """The push's environment: *env* and the credential, which lives only here, as with_git_auth
        does it."""
        # Command scope outranks every file git could still read, though the push reads only the empty
        # global file and the config its fresh repository was made with: no hooks path, helper or
        # redirect is in force.
        config = {"credential.helper": "", "core.askPass": "", "core.hooksPath": os.devnull,
                  "http.followRedirects": "false",
                  f"http.{GIT_ORIGIN}/.extraheader": f"Authorization: basic {_basic(self._installation_token())}"}
        for index, (key, value) in enumerate(config.items()):
            env[f"GIT_CONFIG_KEY_{index}"] = key
            env[f"GIT_CONFIG_VALUE_{index}"] = value
        env["GIT_CONFIG_COUNT"] = str(len(config))
        return env

    def _review(self, review) -> dict:
        """A listed review: its author's login, state, commit and its body's first line only."""
        review = review if isinstance(review, dict) else {}
        user, body = review.get("user"), review.get("body")
        line = body.split("\n", 1)[0].rstrip() if isinstance(body, str) else ""
        return {"user": {"login": self._project((user if isinstance(user, dict) else {}).get("login"))},
                "state": self._project(review.get("state")), "commit_id": self._project(review.get("commit_id")),
                "body": self._project(line)}

    def _annotation(self, annotation) -> dict:
        """A check run's annotation: its title and message only."""
        annotation = annotation if isinstance(annotation, dict) else {}
        return {"title": self._project(annotation.get("title")), "message": self._project(annotation.get("message"))}

    def _text(self, value) -> str | None:
        """A string as the classifier may read it: whole, or None when the standard projection would
        redact or cut it. The changed text and the original are both withheld."""
        if isinstance(value, str) and len(value) <= _MAX_TEXT and self._project(value) == value:
            return value
        return None

    def _id(self, value) -> int | None:
        return value if type(value) is int else None

    def _nested(self, value, key):
        inner = value.get(key) if isinstance(value, dict) else None
        return inner if isinstance(inner, dict) else {}

    def _check_run(self, row) -> dict | None:
        if not isinstance(row, dict):
            return None
        return {"id": self._id(row.get("id")), "head_sha": self._text(row.get("head_sha")),
                "name": self._text(row.get("name")), "status": self._text(row.get("status")),
                "conclusion": self._text(row.get("conclusion")),
                "check_suite": {"id": self._id(self._nested(row, "check_suite").get("id"))},
                "output": {"annotations_count": self._id(self._nested(row, "output").get("annotations_count"))}}

    def _workflow_run(self, row) -> dict | None:
        if not isinstance(row, dict):
            return None
        run = {"id": self._id(row.get("id")), "head_sha": self._text(row.get("head_sha")),
               "status": self._text(row.get("status")), "run_attempt": self._id(row.get("run_attempt"))}
        # Only an explicit null says a run has no conclusion yet. A conclusion that is missing, of the wrong type
        # or that the standard projection would change is left out, so that it cannot read as that null.
        if "conclusion" in row and (row["conclusion"] is None or self._text(row["conclusion"]) is not None):
            run["conclusion"] = row["conclusion"]
        return run

    def _job(self, row) -> dict | None:
        if not isinstance(row, dict):
            return None
        steps = row.get("steps")
        url = row.get("check_run_url")
        prefix = f"https://{API_HOST}/repos/{self.repository}/check-runs/"
        found = re.fullmatch(r"[1-9][0-9]{0,19}", url[len(prefix):]) if isinstance(url, str) and url.startswith(prefix) else None
        if url is not None and not found:
            return None  # a URL that names another repository or another thing than a check run
        attempt = row.get("run_attempt")
        if attempt is not None and type(attempt) is not int:
            return None  # an attempt that is supplied but is no integer is no absent one: the row is unavailable
        return {"id": self._id(row.get("id")), "run_id": self._id(row.get("run_id")),
                "run_attempt": attempt,
                "head_sha": self._text(row.get("head_sha")), "name": self._text(row.get("name")),
                "status": self._text(row.get("status")), "conclusion": self._text(row.get("conclusion")),
                "check_run_id": int(found[0]) if found else None,
                "steps": None if not isinstance(steps, list) else [
                    None if not isinstance(step, dict) else {
                        "number": self._id(step.get("number")), "name": self._text(step.get("name")),
                        "status": self._text(step.get("status")), "conclusion": self._text(step.get("conclusion"))}
                    for step in steps]}

    def _annotation_fact(self, row) -> dict | None:
        if not isinstance(row, dict):
            return None
        return {"title": self._text(row.get("title")), "message": self._text(row.get("message")),
                "level": self._text(row.get("annotation_level"))}

    def _file(self, row) -> dict | None:
        if not isinstance(row, dict):
            return None
        out = {"filename": self._text(row.get("filename"))}
        # a rename missing either whole path must not read as one ordinary path
        if "previous_filename" in row or row.get("status") == "renamed":
            out["previous_filename"] = self._text(row.get("previous_filename"))
        return out

    def _facts(self, template: str, value):
        """The answer of one endpoint for the classifier: see request(facts=True)."""
        if template.endswith("/check-runs/{id}"):
            return self._check_run(value)
        if template.endswith("/pulls/{number}"):
            if not isinstance(value, dict):
                return None
            return {"number": self._id(value.get("number")), "state": self._text(value.get("state")),
                    "mergeable": value.get("mergeable") if isinstance(value.get("mergeable"), bool) else None,
                    "changed_files": self._id(value.get("changed_files")),
                    "head": {"sha": self._text(self._nested(value, "head").get("sha"))},
                    "base": {"sha": self._text(self._nested(value, "base").get("sha"))}}
        if template.endswith("/git/ref/heads/{branch}"):
            if not isinstance(value, dict):
                return None
            target = self._nested(value, "object")
            return {"ref": self._text(value.get("ref")),
                    "object": {"sha": self._text(target.get("sha")), "type": self._text(target.get("type"))}}
        key, row = _FACT_ROWS[template]
        rows = value if key is None else value.get(key) if isinstance(value, dict) else None
        if not isinstance(rows, list):
            return None
        shaped = [getattr(self, row)(item) for item in rows]
        if key is None:
            return shaped
        return {"total_count": self._id(value.get("total_count")), key: shaped}

    def _project(self, value):
        if isinstance(value, dict):
            return {key: self._project(item) for key, item in value.items() if key in _FIELDS}
        if isinstance(value, list):
            return [self._project(item) for item in value]
        if isinstance(value, str):
            for secret in (self._token, _basic(self._token)):  # the token, and git's Basic form of it
                value = value.replace(secret, "[redacted]")
            return redact_sensitive_text(value, force=True)[:_MAX_TEXT]
        return value
