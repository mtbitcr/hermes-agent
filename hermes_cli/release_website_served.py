"""Read-only reader of the website's main and live refs, the quality check on main and the served version marker (release card 2)."""
import contextlib
import http.client
import json
import re
import socket
import ssl
import threading
import time

from hermes_cli.kanban_delivery_github import GitHubTransport

# Copied, not imported: the receipt checker and the ledger are dormant modules. A test pins every value equal to theirs.
REPOSITORY = "mtbitcr/raphael-first-project"
ORIGIN = "https://raphael.agentsbridge.net"
MAIN_REF, LIVE_REF, CHECK_NAME = "refs/heads/main", "refs/heads/live", "quality"
_CONCLUSIONS = frozenset({"success", "failure", "cancelled", "skipped", "neutral", "timed_out", "action_required", "stale",
                          "startup_failure"})
_HOST, _PATH, _MAX_BODY = "raphael.agentsbridge.net", "/version.json", 1024
# _TIMEOUT: total seconds of one sample (and each socket operation's, a backstop); _GRACE: wait for a cancelled worker's close.
_TIMEOUT, _GRACE = 10, 0.5
_HEADERS = {"Accept": "application/json", "Cache-Control": "no-cache", "User-Agent": "hermes-release-website-reader"}
_SHA, _DEPLOYMENT = re.compile(r"[0-9a-f]{40}"), re.compile(r"[0-9a-f]{8}")
# The reply is read as raw bytes (RFC 9112 4, 5, 7.1.1; RFC 9110 5.6, 8.3.1) and matched whole, line by line: http.client's parser and
# the email package normalize what they read (a sign or underscore in the status code, a bare CR or LF as a line end, an envelope
# line, folding, any name or control character in a field) and so hide a malformed reply. Comparisons are on bytes, ASCII only.
_TOKEN = rb"[!#$%&'*+.^_`|~0-9A-Za-z-]+"
_QUOTED = rb'"(?:[\t\x20\x21\x23-\x5b\x5d-\x7e\x80-\xff]|\\[\t\x20-\x7e\x80-\xff])*"'
_VALUE = rb"[\t\x20-\x7e\x80-\xff]*"
_STATUS = re.compile(rb"HTTP/1\.([0-9]) ([1-9][0-9]{2}) " + _VALUE + rb"\r\n")  # the reason may be empty, the blank after the code may not
_FIELD = re.compile(rb"(" + _TOKEN + rb"):(" + _VALUE + rb")\r\n")  # also each trailer line
_DIGITS = re.compile(rb"[0-9]+")
_CHUNKED = re.compile(rb"chunked", re.IGNORECASE)
# A chunk line is the hex size and then extensions (blanks only around ";" and "="; a value is a token or a quoted string).
_EXTENSION = rb"(?:[ \t]*;[ \t]*" + _TOKEN + rb"(?:[ \t]*=[ \t]*(?:" + _TOKEN + rb"|" + _QUOTED + rb"))?)*"
_CHUNK_SIZE = re.compile(rb"([0-9A-Fa-f]+)" + _EXTENSION + rb"\r\n")
_ASSIGNMENT = rb"(" + _TOKEN + rb")=(" + _TOKEN + rb"|" + _QUOTED + rb")"
_PARAMETER = re.compile(_ASSIGNMENT)
_MEDIA_TYPE = re.compile(rb"application/json((?:[ \t]*;(?:[ \t]*" + _ASSIGNMENT + rb")?)*)", re.IGNORECASE)  # a lone semicolon is an empty parameter
_MAX_LINE, _MAX_TRAILER = 1024, 64  # one size or trailer line with its CR LF; trailer lines
_MAX_HEAD_LINE, _MAX_HEAD_LINES, _MAX_INTERIM = 65536, 100, 8  # as http.client: a status or field line; the section's lines, the empty one too; 100 replies


class _Stop(Exception):
    """One failed marker read; its only argument is the fixed reason code, never text from a reply."""


def _utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _monotonic():
    return time.monotonic()


def _is_sha(value):
    return isinstance(value, str) and _SHA.fullmatch(value) is not None and value != "0" * 40


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _is_name(value):
    # A check name that can be read whole: text that is not blank and holds no control, format or surrogate character.
    return isinstance(value, str) and value != "" and not value.isspace() and value.isprintable()


def _open_marker():
    # Built as the GitHub transport builds its connection: verified certificate and host name, no redirect, no proxy.
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.load_default_certs()
    return http.client.HTTPSConnection(_HOST, 443, timeout=_TIMEOUT, context=context)


def _no_duplicates(pairs):
    if len({key for key, _ in pairs}) != len(pairs):
        raise ValueError("duplicate key")
    return dict(pairs)


def _body(response):
    """At most _MAX_BODY bytes, read in chunks."""
    body = b""
    while True:
        chunk = response.read1(_MAX_BODY + 1 - len(body))
        if not chunk:
            break
        body += chunk
        if len(body) > _MAX_BODY:
            raise _Stop("served_invalid_marker")
    if response.length:
        raise http.client.IncompleteRead(body, response.length)
    return body


def _line(fp, limit=_MAX_LINE):
    line = fp.readline(limit + 1)
    if len(line) > limit or not line.endswith(b"\n"):  # a line that stops short, or is too long, is no line; the callers match its CR LF
        raise _Stop("served_unavailable")
    return line


def _head(fp):
    """One reply's status line and header section, read as raw bytes: (version 10 or 11, status, fields), the fields as a list of
    (lower-case name, value without its outer blanks), or None when a line of the section is no field line or the section is too long.
    A status line that is no status line, and a line that is cut off or too long, are _Stop."""
    status = _STATUS.fullmatch(_line(fp, _MAX_HEAD_LINE))
    if status is None:
        raise _Stop("served_unavailable")
    version, code, fields = (10 if status[1] == b"0" else 11), int(status[2]), []
    for _ in range(_MAX_HEAD_LINES):
        line = _line(fp, _MAX_HEAD_LINE)
        if line == b"\r\n":
            return version, code, fields
        field = _FIELD.fullmatch(line)
        if field is None:
            break
        fields.append((field[1].lower(), field[2].strip(b" \t")))
    return version, code, None


class _Response(http.client.HTTPResponse):
    """A reply that this module has read: http.client's own reading of the status line and the header section is not used."""

    def begin(self):
        for _ in range(_MAX_INTERIM + 1):
            version, status, fields = _head(self.fp)
            if status != 100:  # the interim reply that http.client skips too, with a section of its own
                self.version, self.status, self.fields = version, status, fields
                self.chunked, self.length, self.will_close = False, None, True  # the body is read here; one GET, so never kept alive
                return
            if fields is None:
                break
        raise _Stop("served_unavailable")


def _framing(response):
    """How the header fields frame the body: "length" (response.length is then the number) or "chunked" when exactly one of the two
    proves it complete, else _Stop. Judged before any body byte is read, and never on HTTP/1.0 for a coding."""
    if response.fields is None:
        raise _Stop("served_unavailable")
    lengths = [value for name, value in response.fields if name == b"content-length"]  # a repeated field is not one length
    codings = [value for name, value in response.fields if name == b"transfer-encoding"]
    if len(lengths) == 1 and not codings and _DIGITS.fullmatch(lengths[0]):
        response.length = int(lengths[0].lstrip(b"0")[:19] or b"0")  # 19 digits are far past _MAX_BODY; int() refuses thousands
        return "length"
    if len(codings) == 1 and not lengths and response.version == 11 and _CHUNKED.fullmatch(codings[0]):
        return "chunked"
    raise _Stop("served_unavailable")


def _utf8_json(value):
    """Whether a Content-Type value is application/json with no parameter but, at most, one charset of utf-8: bare or quoted, a
    quoted-pair standing for the character after its backslash (RFC 9110 sections 5.6.4, 5.6.6, 8.3.1)."""
    media = _MEDIA_TYPE.fullmatch(value)
    if media is None:
        return False
    parameters = _PARAMETER.findall(media[1])
    if not parameters:
        return True
    if len(parameters) > 1:
        return False
    name, text = parameters[0]
    if text.startswith(b'"'):
        text = re.sub(rb"\\(.)", rb"\1", text[1:-1])
    return name.lower() == b"charset" and text.lower() == b"utf-8"


def _chunked(fp):
    """The body of a chunked reply, decoded from the stream here: the standard decoder takes a sign, an underscore or blanks as a
    size, never looks at the two bytes after the data, takes the end of the stream for the end of the trailer and passes whatever
    stands in an extension or a trailer line."""
    body = b""
    while True:
        size = _CHUNK_SIZE.fullmatch(_line(fp))
        if size is None:
            raise _Stop("served_unavailable")
        left = int(size[1], 16)
        if not left:
            break
        while left:
            data = fp.read(min(left, _MAX_BODY + 1 - len(body)))
            if not data:
                raise _Stop("served_unavailable")
            body += data
            left -= len(data)
            if len(body) > _MAX_BODY:
                raise _Stop("served_invalid_marker")
        if fp.read(2) != b"\r\n":
            raise _Stop("served_unavailable")
    for _ in range(_MAX_TRAILER + 1):  # trailer lines are dropped; the empty line ends the body
        line = _line(fp)
        if line == b"\r\n":
            return body
        if _FIELD.fullmatch(line) is None:
            raise _Stop("served_unavailable")
    raise _Stop("served_unavailable")


def _identity(body):
    try:
        marker = json.loads(body.decode("utf-8"), object_pairs_hook=_no_duplicates)
    except (ValueError, RecursionError):
        raise _Stop("served_invalid_marker") from None
    if not isinstance(marker, dict) or set(marker) != {"commit", "deployment"}:
        raise _Stop("served_invalid_marker")
    commit, deployment = marker["commit"], marker["deployment"]
    if not _is_sha(commit) or not isinstance(deployment, str) or not _DEPLOYMENT.fullmatch(deployment):
        raise _Stop("served_invalid_marker")
    return commit, deployment


def _stopped(state, cancelled):
    return cancelled.is_set() or _monotonic() > state["deadline"]


def _uncoded(fields):
    """True when the reply has no Content-Encoding field, or exactly one whose whole value is the token identity (any letter case)."""
    codings = [value for name, value in fields if name == b"content-encoding"]
    return not codings or (len(codings) == 1 and codings[0].lower() == b"identity")


def _get(state, cancelled):
    """The whole GET on the worker thread; its marker or fixed reason goes into state. Nothing escapes or prints: the default
    thread hook would print the exception text."""
    connection = response = None
    try:
        connection = state["connection"] = _open_marker()
        connection.response_class = _Response
        if connection.sock is None:
            connection.connect()  # request() would connect on its own and send at once, however late the connect ended
        state["sock"] = connection.sock  # a closing reply hands the socket over to the response
        if _stopped(state, cancelled):
            return
        connection.request("GET", _PATH, headers=_HEADERS)
        if cancelled.is_set():
            return
        response = connection.getresponse()
        if _stopped(state, cancelled):
            return
        if not isinstance(response, _Response):
            raise _Stop("served_unavailable")
        if response.status != 200:
            raise _Stop("served_http_status")
        framing = _framing(response)
        types = [value for name, value in response.fields if name == b"content-type"]  # one field, not several joined
        if len(types) != 1 or not _utf8_json(types[0]) or not _uncoded(response.fields):
            raise _Stop("served_invalid_marker")
        state["marker"] = _identity(_body(response) if framing == "length" else _chunked(response.fp))
    except _Stop as stop:
        state["reason"] = stop.args[0]
    except TimeoutError:
        state["reason"] = "served_timeout"
    except Exception:
        state["reason"] = "served_unavailable"
    finally:
        for closing in (response, connection):  # a closing reply leaves the socket to the response
            if closing is not None:
                with contextlib.suppress(Exception):
                    closing.close()
        state["finished"] = _monotonic()  # the very last thing the worker does


def _abort(state):
    """Make a call blocked on the sample's socket fail at once, best effort. The base-class shutdown leaves an SSL socket's TLS
    object alone; close() is the worker's own job, because closing a response that is blocked in a read waits for that read."""
    sock = state.get("sock") or getattr(state.get("connection"), "sock", None)
    if sock is not None:
        with contextlib.suppress(Exception):
            socket.socket.shutdown(sock, socket.SHUT_RDWR)


def _sample():
    """One GET of the marker on a connection and a worker thread of its own: (commit, deployment), or _Stop with the reason."""
    deadline = _monotonic() + _TIMEOUT
    state, cancelled = {"deadline": deadline}, threading.Event()
    # The deadline lives on a thread: a socket timeout bounds inactivity, not the whole read.
    worker = threading.Thread(target=_get, args=(state, cancelled), daemon=True)
    try:
        worker.start()
    except RuntimeError:
        raise _Stop("served_unavailable") from None
    worker.join(max(0.0, deadline - _monotonic()))
    if worker.is_alive():
        cancelled.set()
        _abort(state)
        worker.join(_GRACE)
        raise _Stop("served_timeout")
    finished = state.get("finished")
    if finished is not None and finished > deadline:  # a sample that ended late is none, whatever it ended with
        raise _Stop("served_timeout")
    if "marker" in state:
        return state["marker"]
    raise _Stop(state.get("reason", "served_unavailable"))


def _served(key):
    first, last = _sample(), _sample()  # the second read is not made once the first failed
    if first[0] == last[0] and first[1] != last[1]:
        raise _Stop("served_deployment_changed")
    return {"attempt": key, "source": "public-version-json", "at": _utc_now(), "origin": ORIGIN,
            "heads": list(dict.fromkeys((first[0], last[0]))), "deployment": last[1], "build": last[1]}


def _ref(transport, key, name, ref):
    """The record of one ref as GitHub holds it now, stamped when the read completed; None for a ref not read validly: the
    answer must be a 200 that names exactly this ref and says that its object is a commit, and its sha must be one."""
    if transport is None:
        return None
    try:
        answer = transport.request("GET", f"/repos/{REPOSITORY}/git/ref/heads/{name}", facts=True)
        data = answer["data"]
        target = data.get("object") if isinstance(data, dict) else None
        if not (answer["status"] == 200 and isinstance(target, dict) and data.get("ref") == ref and target.get("type") == "commit"):
            return None
        head = target.get("sha")
    except Exception:
        return None
    if not _is_sha(head):
        return None
    return {"attempt": key, "source": f"github-ref-{name}", "at": _utc_now(), "repository": REPOSITORY, "ref": ref, "head": head}


def _quality(transport, head):
    """{name, head, conclusion} of the one run chosen for the head, or None unless that run is complete and known."""
    try:
        answer = transport.request("GET", f"/repos/{REPOSITORY}/commits/{head}/check-runs", facts=True,
                                   query={"filter": "latest", "check_name": CHECK_NAME, "per_page": 100})
        data = answer["data"]
        if answer["status"] != 200 or answer["next_page"] is not False or not isinstance(data, dict):
            return None
        rows, count = data.get("check_runs"), data.get("total_count")
        # Every row is judged before any is selected: the transport turns a name it cannot show whole into None and keeps
        # a name that is empty, blank or made of control characters; such a row may be the newest quality run that
        # selecting by name would silently skip.
        if not (isinstance(rows, list) and _is_int(count) and 0 <= count <= 100 and count == len(rows)
                and all(isinstance(row, dict) and _is_int(row.get("id")) and row["id"] > 0 and _is_name(row.get("name"))
                        and row.get("head_sha") == head for row in rows)
                and len({row["id"] for row in rows}) == len(rows)):
            return None
        runs = [row for row in rows if row["name"] == CHECK_NAME]
        if len(runs) > 1:
            suites = [(row.get("check_suite") or {}).get("id") for row in runs]
            if not all(_is_int(suite) and suite > 0 for suite in suites):
                return None
            runs = [row for row, suite in zip(runs, suites) if suite == max(suites)]
        if len(runs) != 1:
            return None
        run = runs[0]
        if run.get("status") != "completed" or run.get("conclusion") not in _CONCLUSIONS:
            return None
        return {"name": CHECK_NAME, "head": head, "conclusion": run["conclusion"]}
    except Exception:
        return None


def observe(attempt):
    """The main, live and served records of one attempt, each None under a fixed reason when its read fails. operation is
    always None: nothing here reads the hosting account."""
    reasons = {"operation": "hosting_read_disabled"}
    result = {"main": None, "live": None, "served": None, "operation": None, "reasons": reasons, "incomplete": True}
    parts = attempt.split("|") if isinstance(attempt, str) else []
    if not (len(parts) == 3 and parts[:2] == [REPOSITORY, ORIGIN] and _is_sha(parts[2])):
        reasons["attempt"] = "invalid_target_or_attempt"
        return result
    try:
        transport = GitHubTransport("read_checks", REPOSITORY)
    except Exception:
        transport = None
    result["main"], result["live"] = _ref(transport, attempt, "main", MAIN_REF), _ref(transport, attempt, "live", LIVE_REF)
    reasons.update({slot: f"{slot}_unavailable" for slot in ("main", "live") if result[slot] is None})
    if result["main"] is not None:
        result["main"]["quality"] = _quality(transport, result["main"]["head"])
        if result["main"]["quality"] is None:
            reasons["quality"] = "quality_unavailable"
    try:
        result["served"] = _served(attempt)
    except _Stop as stop:
        reasons["served"] = stop.args[0]
    return result
