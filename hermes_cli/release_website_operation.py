"""Hosting build status of a website merge from one read-only Cloudflare Pages list (website card 2b); dormant, no writer."""

from __future__ import annotations

import errno
import http.client
import json
import os
import re
import ssl
import stat
from datetime import datetime, timedelta, timezone
from typing import NamedTuple

from hermes_constants import get_default_hermes_root

WEBSITE_REPOSITORY = "mtbitcr/raphael-first-project"
PRODUCTION_ORIGIN = "https://raphael.agentsbridge.net"
LIVE_REF = "refs/heads/live"
VERSION = 6
SOURCE = "cloudflare-pages-list"
PROJECT = "raphael-first-project"
ENVIRONMENT = "production"
ACCOUNT_ENV = "HERMES_WEBSITE_PAGES_ACCOUNT_ID"
API_HOST = "api.cloudflare.com"
PER_PAGE = 25
MAX_PAGES = 4
MAX_ROWS = PER_PAGE * MAX_PAGES
TIMEOUT = 10
MAX_BODY = 2 * 1024 * 1024
MAX_TOKEN = 512

_SHA = re.compile(r"[0-9a-f]{40}")
_SHORT = re.compile(r"[0-9a-f]{8}")
_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
_ACCOUNT = re.compile(r"[0-9a-f]{32}")
_VISIBLE = re.compile(r"[\x21-\x7e]{1,200}")
_NAME = re.compile(r"[a-z][a-z_]{0,31}")
_TOKEN_BYTES = re.compile(rb"[\x21-\x7e]{1,512}")
_TIME = re.compile(r"([0-9]{4})-([0-9]{2})-([0-9]{2})T([0-9]{2}):([0-9]{2}):([0-9]{2})(\.[0-9]{1,30})?(Z|\+00:00)")
_LENGTH = re.compile(r"[0-9]{1,16}")
_CHUNK = re.compile(rb"([0-9A-Fa-f]+)(?:;[\t\x20-\x7e]*)?\r\n")
_TRAILER = re.compile(rb"[!#$%&'*+.^_`|~0-9A-Za-z-]+:[\t\x20-\x7e]*\r\n")
_LINE = 65536
_TRAILERS = 100

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_SECOND = timedelta(seconds=1)
_MICROSECOND = timedelta(microseconds=1)
_DIGITS = 30
_TICKS = 10**_DIGITS

_WORK = ("queued", "initialize", "clone_repo", "build", "deploy")
_PIPELINE = _WORK[1:]
_STAGE_STATE = {
    **{("queued", status): "queued" for status in ("idle", "active", "success")},
    **{(name, status): "running" for name in ("initialize", "clone_repo", "build") for status in ("active", "success")},
    ("deploy", "active"): "running",
    ("deploy", "success"): "succeeded",
    **{(name, status): "failed" for name in _WORK for status in ("failure", "canceled")},
}
_ISSUED = (["move_live"], ["move_live", "publish"])
_BRANCH_TYPES = ("push", "github:push")
_EVIDENCE = ("trigger", "binding", "actor")


class Reading(NamedTuple):
    operation: dict | None
    reason: str | None


class _Refusal(Exception):
    """A fixed reason to give no record. It never carries provider, token or file text."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def _need(condition: object, reason: str) -> None:
    if not condition:
        raise _Refusal(reason)


def _is(value: object, pattern: re.Pattern) -> bool:
    return isinstance(value, str) and pattern.fullmatch(value) is not None


def _sha(value: object) -> bool:
    return _is(value, _SHA) and value != "0" * 40


def _ticks(value: object, *, whole: bool = False) -> int | None:
    """Integer ticks (10**-30 s) since the epoch of a UTC time such as 2026-12-01T10:00:52.845202Z, or None.

    A provider's time is a fraction of up to 30 digits and `Z` or the numeric zero offset, compared exactly as integers;
    `whole` is the receipt's own form: whole seconds and `Z` only.
    """
    match = _TIME.fullmatch(value) if isinstance(value, str) else None
    if match is None or (whole and (match.group(7) or match.group(8) != "Z")) or int(match.group(1)) < 1970:
        return None
    year, month, day, hour, minute, second = (int(match.group(i)) for i in range(1, 7))
    try:
        moment = datetime(year, month, day, hour, minute, second, tzinfo=timezone.utc)
    except ValueError:
        return None
    fraction = (match.group(7) or ".")[1:].ljust(_DIGITS, "0")
    return (moment - _EPOCH) // _SECOND * _TICKS + int(fraction)


def _stamp(ticks: int) -> str:
    """The receipt's whole-second form of a time, floored."""
    moment = _EPOCH + timedelta(seconds=ticks // _TICKS)
    return (f"{moment.year:04d}-{moment.month:02d}-{moment.day:02d}T"
            f"{moment.hour:02d}:{moment.minute:02d}:{moment.second:02d}Z")


class _Exchange(http.client.HTTPSConnection):
    """One HTTPS exchange whose closes never raise, not even when the library closes it itself.

    http.client keeps no hold on a `Connection: close` response, so closing the connection never reaches the
    response's stream: `release` closes the response too. The first failure of any close is kept as the fixed reason
    it stands for; the reader applies it after every outcome of the exchange, so a failed close never replaces an
    earlier failure and never leaves as raw text.
    """

    closing: str | None = None

    def _closed(self, close) -> None:
        try:
            close()
        except TimeoutError:
            self.closing = self.closing or "hosting_timeout"
        except Exception:
            self.closing = self.closing or "hosting_read_error"

    def close(self) -> None:
        self._closed(super().close)

    def release(self, response: http.client.HTTPResponse | None) -> None:
        if response is not None:
            self._closed(response.close)
        self.close()


def _connect() -> _Exchange:
    # A plain client context: ssl.create_default_context() would open SSLKEYLOGFILE.
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.load_default_certs()
    return _Exchange(API_HOST, timeout=TIMEOUT, context=context)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _open_token(path: str) -> int:
    # O_NONBLOCK so a pipe in the token's place cannot wait for a writer.
    return os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0))


def _read_token(fd: int, size: int) -> bytes:
    return os.read(fd, size)


# --- input, configuration and scope: all decided before the token or a socket is touched (points 4, 5) ---


def _check_input(entry: object, merge: object, publisher: object, evidence: object) -> dict:
    unbound = "hosting_input_unbound"
    _need(_sha(merge), unbound)
    key = f"{WEBSITE_REPOSITORY}|{PRODUCTION_ORIGIN}|{merge}"
    _need(isinstance(entry, dict) and type(entry.get("version")) is int and entry["version"] == VERSION, unbound)
    _need(entry.get("key") == key and entry.get("state") in ("recorded", "verified"), unbound)
    _need(entry.get("trigger") == "branch" and entry.get("target") == PRODUCTION_ORIGIN, unbound)
    _need(_sha(entry.get("live")) and _ticks(entry.get("at"), whole=True) is not None, unbound)
    _need(_is(entry.get("operation"), _VISIBLE), unbound)
    authority = entry.get("authority")
    _need(isinstance(authority, dict), unbound)
    for name, action in (("move", "move_live"), ("publish", "publish")):
        grant = authority.get(name)
        _need(isinstance(grant, dict) and grant.get("repository") == WEBSITE_REPOSITORY
              and grant.get("ref") == LIVE_REF and grant.get("action") == action and _is(grant.get("actor"), _VISIBLE), unbound)
    _need(isinstance(publisher, dict) and publisher.get("attempt") == key and publisher.get("merge") == merge
          and publisher.get("origin") == PRODUCTION_ORIGIN and publisher.get("trigger") == "branch"
          and publisher.get("repository") == WEBSITE_REPOSITORY and publisher.get("ref") == LIVE_REF, unbound)
    return _check_evidence(evidence)


def _check_evidence(evidence: object) -> dict:
    """The caller's facts for one deployment, each None or a record naming that deployment by its full UUID."""
    unbound = "hosting_input_unbound"
    if evidence is None:
        return dict.fromkeys(_EVIDENCE)
    _need(isinstance(evidence, dict) and set(evidence) <= set(_EVIDENCE), unbound)
    parts = {name: evidence.get(name) for name in _EVIDENCE}
    for part in parts.values():
        _need(part is None or (isinstance(part, dict) and _is(part.get("deployment"), _UUID)), unbound)
    if parts["trigger"] is not None:
        _need(isinstance(parts["trigger"].get("trigger"), str), unbound)
    if parts["actor"] is not None:
        _need(isinstance(parts["actor"].get("actor"), str), unbound)
    binding = parts["binding"]
    if binding is not None:
        move = binding.get("move")
        _need(isinstance(binding.get("operation"), str) and isinstance(move, dict), unbound)
        _need(_ticks(move.get("changed_at"), whole=True) is not None, unbound)
    return parts


def _configured_account() -> str:
    value = os.environ.get(ACCOUNT_ENV)
    _need(value, "hosting_account_unconfigured")
    _need(_is(value, _ACCOUNT), "hosting_account_invalid")
    return value


def _check_scope(entry: dict, publisher: dict, account: str) -> None:
    """Everything that names an account, environment or project must name the configured one, production, the fixed project."""
    unproved = "hosting_scope_unproved"
    _need(publisher.get("account") == account and publisher.get("environment") == ENVIRONMENT
          and publisher.get("project") == PROJECT, unproved)
    pins = [entry.get("scope"), entry["authority"]["move"], entry["authority"]["publish"]]
    if entry["state"] == "verified":
        proof = entry.get("proof")
        pins.append(proof.get("scope") if isinstance(proof, dict) else None)
    for pin in pins:
        _need(isinstance(pin, dict) and pin.get("account") == account and pin.get("environment") == ENVIRONMENT, unproved)


def _load_token() -> str:
    """The platform's read-only token: one regular file, at most 512 visible ASCII bytes, read once and closed."""
    path = os.fspath(get_default_hermes_root() / "secrets" / "website-hosting" / "cloudflare-pages-read.token")
    reason = None
    try:
        fd = _open_token(path)
    except OSError as error:
        missing = error.errno in (errno.ENOENT, errno.ENOTDIR)
        reason = "hosting_token_missing" if missing else "hosting_token_unreadable"
    if reason is not None:
        raise _Refusal(reason)
    data = None
    try:
        try:
            if stat.S_ISREG(os.fstat(fd).st_mode):
                data = b""
                while len(data) <= MAX_TOKEN:
                    chunk = _read_token(fd, MAX_TOKEN + 1 - len(data))
                    if not chunk:
                        break
                    data += chunk
        finally:
            os.close(fd)
    except OSError:
        reason = "hosting_token_unreadable"
    if reason is not None:
        raise _Refusal(reason)
    _need(data is not None and _TOKEN_BYTES.fullmatch(data), "hosting_token_malformed")
    return data.decode("ascii")


# --- one page of the list: a fixed GET, the status before any body, a capped and strictly parsed body (points 6, 7, 14) ---


def _reject_constant(name: str) -> None:
    raise ValueError(name)


def _object(pairs: list) -> dict:
    """An object with every key once: no copy of a repeated key may win silently, at any depth."""
    if len({key for key, _ in pairs}) != len(pairs):
        raise ValueError("repeated key")
    return dict(pairs)


def _chunked(stream: object) -> bytes | None:
    """The data of a chunked body whose last chunk and trailer section were read to their end, or None."""
    parts, total = [], 0
    while True:
        match = _CHUNK.fullmatch(stream.readline(_LINE + 1))
        if match is None:
            return None
        size = int(match.group(1), 16)
        if size == 0:
            break
        if size > MAX_BODY - total:
            return None
        data = stream.read(size)
        if len(data) != size or stream.read(2) != b"\r\n":
            return None
        parts.append(data)
        total += size
    for _ in range(_TRAILERS + 1):
        line = stream.readline(_LINE + 1)
        if line == b"\r\n":
            return b"".join(parts)
        if _TRAILER.fullmatch(line) is None:
            return None
    return None


def _read_body(response: http.client.HTTPResponse) -> bytes | None:
    """The body of a page, or None unless exactly one framing proves it whole and it is within the cap.

    http.client is lenient about framing, so this reads the stream itself: a Content-Length of plain digits met exactly,
    or chunks up to a well-formed last chunk and trailer section, or (without either) the stream read to its end.
    Several framing fields, even equal ones, and a header line the parser dropped are refused, as is any length with chunking.
    """
    headers, stream = response.headers, response.fp
    codings, lengths = headers.get_all("Transfer-Encoding", []), headers.get_all("Content-Length", [])
    if headers.defects or len(codings) + len(lengths) > 1:
        return None
    if codings:
        return _chunked(stream) if codings[0].lower() == "chunked" and response.version == 11 else None
    if lengths:
        if _LENGTH.fullmatch(lengths[0]) is None or int(lengths[0]) > MAX_BODY:
            return None
        data = stream.read(int(lengths[0]))
        return data if len(data) == int(lengths[0]) else None
    data = stream.read(MAX_BODY + 1)
    return data if len(data) <= MAX_BODY else None


def _fetch(account: str, token: str, page: int) -> tuple[object, str | None]:
    """The parsed body of one page and the fixed reason of a failed close (or None). Only a fixed reason can leave."""
    path = (f"/client/v4/accounts/{account}/pages/projects/{PROJECT}/deployments"
            f"?env={ENVIRONMENT}&page={page}&per_page={PER_PAGE}")
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json", "User-Agent": "hermes-website-release"}
    reason = status = data = connection = response = None
    try:
        connection = _connect()
        connection.set_debuglevel(0)
        connection.request("GET", path, headers=headers)
        response = connection.getresponse()
        status = response.status
        if status == 200:
            data = _read_body(response)
    except TimeoutError:
        reason = "hosting_timeout"
    except http.client.IncompleteRead:
        reason = "hosting_body_malformed"
    except Exception:
        reason = "hosting_read_error"
    finally:
        if connection is not None:
            connection.release(response)
    if reason is not None:
        raise _Refusal(reason)
    _need(status != 429, "hosting_rate_limited")
    _need(status not in (401, 403), "hosting_auth_refused")
    _need(status == 200, "hosting_http_error")
    _need(data is not None, "hosting_body_malformed")
    parsed = False
    try:
        body = json.loads(data.decode("utf-8"), object_pairs_hook=_object, parse_constant=_reject_constant)
        parsed = True
    except (ValueError, RecursionError):
        body = None
    _need(parsed, "hosting_body_malformed")
    return body, connection.closing


def _envelope(body: object) -> list:
    """The page's rows; a refusal in a 200 envelope, or anything but the documented envelope, gives no rows."""
    malformed = "hosting_body_malformed"
    _need(isinstance(body, dict) and isinstance(body.get("success"), bool), malformed)
    _need("errors" not in body or isinstance(body["errors"], list), malformed)
    errors = body.get("errors")
    if not body["success"]:
        _need(errors and all(isinstance(e, dict) and type(e.get("code")) is int and isinstance(e.get("message"), str)
                             for e in errors), malformed)
        raise _Refusal("hosting_http_error")
    rows = body.get("result")
    _need(not errors and isinstance(rows, list) and all(isinstance(row, dict) for row in rows), malformed)
    return rows


def _commit(row: dict) -> object:
    trigger = row.get("deployment_trigger")
    metadata = trigger.get("metadata") if isinstance(trigger, dict) else None
    return metadata.get("commit_hash") if isinstance(metadata, dict) else None


def _check_rows(rows: list) -> None:
    """A row in another environment or project conflicts with the request's scope; one without a usable identity voids the list."""
    for row in rows:
        for name, wanted in (("environment", ENVIRONMENT), ("project_name", PROJECT)):
            _need(not isinstance(row.get(name), str) or row[name] == wanted, "hosting_scope_unproved")
    for row in rows:
        _need(_is(row.get("id"), _UUID) and (row.get("short_id") is None or _is(row["short_id"], _SHORT))
              and row.get("environment") == ENVIRONMENT and row.get("project_name", PROJECT) == PROJECT
              and _sha(_commit(row)), "hosting_body_malformed")


def _page_info(body: dict) -> dict:
    """result_info with its counts as plain non-negative integers: a missing proof is incomplete, an invalid one malformed."""
    _need("result_info" in body, "hosting_list_incomplete")
    info = body["result_info"]
    _need(isinstance(info, dict), "hosting_body_malformed")
    for name in ("page", "per_page", "count", "total_count", "total_pages"):
        _need(name not in info or (type(info[name]) is int and info[name] >= 0), "hosting_body_malformed")
    _need(all(name in info for name in ("page", "per_page", "count", "total_count")), "hosting_list_incomplete")
    return info


def _prove_page(info: dict, page: int, batch: list, first_total: int | None) -> int:
    """The requested page and size, a count that fits the rows and one total for the whole list, which the cap bounds."""
    total = info["total_count"]
    expected = min(PER_PAGE, max(0, total - PER_PAGE * (page - 1)))
    pages = -(-total // PER_PAGE)
    _need(total <= MAX_ROWS and (first_total is None or total == first_total)
          and info["page"] == page and info["per_page"] == PER_PAGE and info["count"] == len(batch) == expected
          and info.get("total_pages", pages) in (pages, max(1, pages)), "hosting_list_incomplete")
    return total


def _read_list(account: str, token: str) -> list:
    """Every production deployment, page by page, each page and the whole list proved before anything is concluded."""
    rows, seen, total = [], set(), None
    for page in range(1, MAX_PAGES + 1):
        body, closing = _fetch(account, token, page)
        batch = _envelope(body)
        _check_rows(batch)
        total = _prove_page(_page_info(body), page, batch, total)
        ids = [row["id"] for row in batch]
        _need(len(set(ids)) == len(ids) and seen.isdisjoint(ids), "hosting_list_incomplete")
        _need(closing is None, closing)
        seen.update(ids)
        rows.extend(batch)
        if page * PER_PAGE >= total:
            return rows
    raise _Refusal("hosting_list_incomplete")


# --- the one deployment of the merge: its stages, times and trigger, parsed strictly (points 10, 11, 12) ---


class _Deployment(NamedTuple):
    row: dict
    created: int
    branch: str | None
    kind: str | None
    stage: tuple
    started: int | None
    finished: int | None
    earliest: int | None


def _time_or_unknown(value: object) -> int | None:
    """None when the provider reports no time; a time that is present must be valid."""
    ticks = None if value is None else _ticks(value)
    _need(value is None or ticks is not None, "hosting_body_malformed")
    return ticks


def _stage(value: object) -> tuple:
    """(name, status, started, ended) of one stage; names and statuses are lowercase identifiers."""
    _need(isinstance(value, dict) and _is(value.get("name"), _NAME) and _is(value.get("status"), _NAME),
          "hosting_body_malformed")
    return value["name"], value["status"], _time_or_unknown(value.get("started_on")), _time_or_unknown(value.get("ended_on"))


def _optional_text(container: dict, name: str) -> str | None:
    value = container.get(name)
    _need(name not in container or isinstance(value, str), "hosting_body_malformed")
    return value


def _parse_deployment(row: dict, now: int) -> _Deployment:
    malformed = "hosting_body_malformed"
    trigger, created = row["deployment_trigger"], _ticks(row.get("created_on"))
    _need(created is not None, malformed)
    stages = row.get("stages", [])
    _need(isinstance(stages, list), malformed)
    stages = [_stage(item) for item in stages]
    latest = _stage(row.get("latest_stage"))
    by_name = {stage[0]: stage for stage in stages}
    _need(len(by_name) == len(stages), malformed)
    spans = {name: stage[2:] for name, stage in by_name.items()}
    same = by_name.get(latest[0])
    if same is not None:
        _need(same[1] == latest[1], malformed)
        _need(all(a is None or b is None or a == b for a, b in zip(same[2:], latest[2:], strict=True)), malformed)
    spans[latest[0]] = latest[2:] if same is None else tuple(b if a is None else a for a, b in zip(same[2:], latest[2:], strict=True))
    known = [t for span in spans.values() for t in span if t is not None]
    _need(created <= now and all(t <= now for t in known) and all(a is None or b is None or a <= b for a, b in spans.values()),
          malformed)
    floor = created
    for name in _PIPELINE:
        times = [t for t in spans.get(name, ()) if t is not None]
        _need(all(t >= floor for t in times), malformed)
        floor = max([floor, *times])
    return _Deployment(row, created, _optional_text(trigger["metadata"], "branch"), _optional_text(trigger, "type"),
                       latest[:2], spans.get("initialize", (None,))[0], latest[3], min(known, default=None))


def _bind(entry: dict, merge: str, evidence: dict, found: _Deployment) -> None:
    """The deployment is the live-branch build of this attempt's confirmed move: first trigger, then move binding."""
    uuid = found.row["id"]
    trigger, binding = evidence["trigger"], evidence["binding"]
    _need(found.branch == "live" and found.kind in (None, *_BRANCH_TYPES) and trigger is not None
          and trigger["deployment"] == uuid and trigger["trigger"] == "branch", "hosting_trigger_unproved")
    unproved = "hosting_attempt_unproved"
    _need(binding is not None and binding["deployment"] == uuid and binding["operation"] == entry["operation"], unproved)
    move = binding["move"]
    wanted = {"repository": WEBSITE_REPOSITORY, "ref": LIVE_REF, "action": "move_live", "actor": entry["authority"]["move"]["actor"],
              "operation": entry["operation"], "old": entry["live"], "new": merge}
    _need(all(move.get(name) == value for name, value in wanted.items()) and entry.get("move") in (None, move), unproved)
    # What the checker holds of any confirmed move: the entry issued it, it names a source and an observed time, and the intent,
    # the ref change and the observation follow one another (a tie is in order).
    source = move.get("source")
    _need(entry.get("issued") in _ISSUED and type(source) is str and _VISIBLE.fullmatch(source) is not None, unproved)
    intent, changed, observed = (_ticks(value, whole=True) for value in (entry["at"], move["changed_at"], move.get("at")))
    _need(observed is not None and intent <= changed <= observed, unproved)
    _need(found.created >= changed, unproved)
    _need(found.earliest is None or found.earliest >= changed, "hosting_body_malformed")


def _frame(entry: dict, account: str, now: int, state: str, result: dict | None) -> dict:
    return {"attempt": entry["key"], "source": SOURCE, "at": _stamp(now), "operation": entry["operation"], "state": state,
            "result": result, "account": account, "environment": ENVIRONMENT}


def _observation(entry: dict, evidence: dict, found: _Deployment, account: str, now: int) -> dict:
    """The record of the bound deployment: its state, then the publisher actor, then the facts a success needs."""
    state = _STAGE_STATE.get(found.stage)
    _need(state is not None, "hosting_stage_unsupported")
    actor = evidence["actor"]
    _need(actor is None or (actor["deployment"] == found.row["id"] and actor["actor"] == entry["authority"]["publish"]["actor"]),
          "hosting_actor_unproved")
    _need(state != "succeeded" or actor is not None, "hosting_actor_unproved")
    short = found.row.get("short_id")
    _need(state != "succeeded" or (found.started is not None and found.finished is not None and short is not None),
          "hosting_result_incomplete")
    result = None
    if state in ("succeeded", "failed"):
        times = [None if t is None else _stamp(t) for t in (found.started, found.finished)]
        result = {"deployment": short, "build": short, "source_head": _commit(found.row), "target": PRODUCTION_ORIGIN,
                  "actor": None if actor is None else actor["actor"], "started": times[0], "finished": times[1]}
    return _frame(entry, account, now, state, result)


def _release(record: dict, token: str) -> dict:
    """The one check at the record boundary: no variable value of a record that leaves may contain the token."""
    values = [record[name] for name in ("attempt", "at", "operation", "account", "environment")]
    values += (record["result"] or {}).values()
    _need(not any(token in value for value in values if value is not None), "hosting_body_malformed")
    return record


def _read(entry: object, merge: object, publisher: object, evidence: object) -> dict:
    parts = _check_input(entry, merge, publisher, evidence)
    account = _configured_account()
    _check_scope(entry, publisher, account)
    token = _load_token()
    rows = _read_list(account, token)
    now = (_now() - _EPOCH) // _MICROSECOND * (_TICKS // 1_000_000)
    matched = [row for row in rows if _commit(row) == merge]
    if not matched:
        record = _frame(entry, account, now, "absent", None)
    else:
        label = matched[0].get("short_id")
        shared = [row for row in rows if label is not None and row.get("short_id") == label]
        _need(len(matched) == 1 and len(shared) <= 1, "hosting_deployment_ambiguous")
        found = _parse_deployment(matched[0], now)
        _bind(entry, merge, parts, found)
        record = _observation(entry, parts, found, account, now)
    return _release(record, token)


def read_operation(*, entry: object, merge: object, publisher: object, evidence: object = None) -> Reading:
    """The receipt's operation record for one website merge, or None and a fixed reason; it makes no store call."""
    try:
        return Reading(_read(entry, merge, publisher, evidence), None)
    except _Refusal as refusal:
        return Reading(None, refusal.reason)
