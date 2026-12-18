"""Fixture proof for the hosting build status reader (hermes_cli/release_website_operation.py), website card 2b.

Every exchange here is in memory: the reader's own HTTPS connection object runs over a socket made of bytes, so
no socket opens and no network is reached. The token is synthetic and sits in a temporary platform root, the
clock is fake, and counters on the exchange prove what was sent. The receipt builders are copied from the pinned
receipt tests, trimmed to the branch trigger, so the emitted shapes can go through the real decide().
"""

from __future__ import annotations

import copy
import hashlib
import http.client
import io
import json
import logging
import os
import shutil
import socket
import ssl
import subprocess
import sys
import threading
import traceback
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone

import pytest

from hermes_cli import release_website_ledger as ledger
from hermes_cli import release_website_operation as reader
from hermes_cli import release_website_receipt as checker

REPO = "mtbitcr/raphael-first-project"
ORIGIN = "https://raphael.agentsbridge.net"
TARGET = {"repository": REPO, "origin": ORIGIN}
LIVE_REF = "refs/heads/live"
MAIN_REF = "refs/heads/main"
PROJECT = "raphael-first-project"
ENVIRONMENT = "production"
ACCOUNT = "5f0c1e2d3b4a69788796a5b4c3d2e1f0"
ACCOUNT_VAR = "HERMES_WEBSITE_PAGES_ACCOUNT_ID"
TOKEN = "synthetic-pages-read_0123456789.ABCDEFxyz-token"
OPERATION = "op-1"
MOVER, PUBLISHER_ACTOR = "owner", "publisher-bot"
T0 = 10 * 3600
HOST = "api.cloudflare.com"


def sha(n: int) -> str:
    return f"{n:040x}"


MERGE, OLD_LIVE, OLD_SERVED = sha(0xC0FFEE), sha(0x10), sha(0x50)
KEY = f"{REPO}|{ORIGIN}|{MERGE}"


def T(n: int) -> str:
    """A UTC timestamp n seconds after 10:00:00 on 2026-12-01."""
    seconds = T0 + n
    return f"2026-12-01T{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}Z"


def Z(n: int, fraction: str = "") -> str:
    """A provider time: T(n) with an optional fraction of a second such as '.845202'."""
    return T(n)[:-1] + fraction + "Z"


def uuid(n: int) -> str:
    return f"{n:08x}-0a0b-4c0d-8e0f-{n:012x}"


def short(n: int) -> str:
    return f"{0xE1BA0000 + n:08x}"


DROP = object()


def edit(value: object, changes: dict) -> object:
    """A deep copy with dotted paths set (digits index lists); DROP removes the item, a function maps the old value."""
    out = copy.deepcopy(value)
    for path, new in changes.items():
        *head, last = path.split(".")
        node = out
        for part in head:
            node = node[int(part)] if isinstance(node, list) else node[part]
        key = int(last) if isinstance(node, list) else last
        if new is DROP:
            del node[key]
        else:
            node[key] = new(node[key]) if callable(new) else new
    return out


WORK = ("queued", "initialize", "clone_repo", "build", "deploy")


def stages_of(name: str, status: str, created: int, started: int, finished: int) -> list:
    """The stages a provider lists for a deployment now at (name, status): earlier ones done, later ones idle."""
    begin = {"queued": created, "initialize": started, "clone_repo": started + 2, "build": started + 4, "deploy": started + 6}
    end = {"queued": started, "initialize": started + 2, "clone_repo": started + 4, "build": started + 6, "deploy": finished}
    out = []
    for stage in WORK:
        state = "success" if WORK.index(stage) < WORK.index(name) else status if stage == name else "idle"
        done = state in ("success", "failure", "canceled")
        out.append({"name": stage, "status": state, "started_on": None if state == "idle" else Z(begin[stage]),
                    "ended_on": Z(end[stage]) if done else None})
    return out


def row(n: int = 1, commit: str = MERGE, *, created: int = 52, started: int = 60, finished: int = 70,
        stage: tuple = ("deploy", "success"), branch: str = "live", kind: str | None = "push", **over: object) -> dict:
    """One deployment as the provider lists it; the default is the successful production build of the merge."""
    stages = stages_of(stage[0], stage[1], created, started, finished)
    metadata = {"branch": branch, "commit_hash": commit, "commit_message": "Publish the site – naïve 日本語",
                "commit_dirty": False}
    trigger = {"metadata": metadata} if kind is None else {"type": kind, "metadata": metadata}
    value = {
        "id": uuid(n), "short_id": short(n), "project_id": uuid(0x900), "project_name": PROJECT, "environment": ENVIRONMENT,
        "created_on": Z(created, ".845202"), "modified_on": Z(finished + 5, ".1"), "url": f"https://{short(n)}.{PROJECT}.pages.dev",
        "deployment_trigger": trigger, "stages": stages, "latest_stage": dict(stages[WORK.index(stage[0])]),
    }
    value.update(over)
    return value


def prior(count: int, start: int = 100) -> list:
    """Earlier deployments of other merges: no match for the merge, all finished before the intent."""
    return [row(start + i, sha(0xB000 + i), created=20, started=22, finished=30) for i in range(count)]


def body_of(rows: list, page: int = 1, total: int | None = None) -> dict:
    total = len(rows) if total is None else total
    info = {"page": page, "per_page": 25, "count": len(rows), "total_count": total, "total_pages": -(-total // 25)}
    return {"result": rows, "result_info": info, "success": True, "errors": [], "messages": []}


def listing(rows: list) -> list:
    """The bodies of the whole list, 25 rows to a page; an empty list is one empty page."""
    chunks = [rows[i:i + 25] for i in range(0, len(rows), 25)] or [[]]
    return [body_of(chunk, i + 1, len(rows)) for i, chunk in enumerate(chunks)]


@dataclass
class Reply:
    """One scripted answer; `at` says where it goes wrong when `error` is set: connect, send or read.
    `close_error` is what closing the socket raises, whatever else happened; `stream_close_error` is what closing the
    answer's own stream raises."""

    data: bytes = b""
    error: BaseException | None = None
    at: str = "read"
    close_error: BaseException | None = None
    stream_close_error: BaseException | None = None


def http_bytes(body: object = b"", status: int = 200, reason: str = "OK", headers: tuple = (), length: int | None = None) -> bytes:
    data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode("utf-8")
    lines = [f"HTTP/1.1 {status} {reason}", "Content-Type: application/json",
             f"Content-Length: {len(data) if length is None else length}", *headers]
    return "\r\n".join(lines).encode() + b"\r\n\r\n" + data


def ok(body: object) -> Reply:
    return Reply(http_bytes(body))


def served(*bodies: object) -> list:
    return [ok(body) for body in bodies]


class _Stream(io.RawIOBase):
    """The bytes of an answer, then the error (if any) instead of the end of the stream."""

    def __init__(self, data: bytes, error: BaseException | None, close_error: BaseException | None = None):
        super().__init__()
        self.data, self.error, self.pos = data, error, 0
        self.close_error, self.closes = close_error, 0

    def readable(self) -> bool:
        return True

    def close(self) -> None:
        self.closes += 1
        super().close()
        if self.close_error is not None:
            raise self.close_error

    @property
    def unread(self) -> int:
        return len(self.data) - self.pos

    def readinto(self, buffer) -> int:
        if not self.unread:
            if self.error is not None:
                raise self.error
            return 0
        count = min(len(buffer), self.unread)
        buffer[:count] = self.data[self.pos:self.pos + count]
        self.pos += count
        return count


class _Reader(io.BufferedReader):
    """The buffered answer. `body_reads` counts what is asked of it once the answer's header block has been taken."""

    def __init__(self, stream: _Stream):
        super().__init__(stream)
        end = stream.data.find(b"\r\n\r\n")
        self.head, self.taken, self.body_reads = (end + 4 if end >= 0 else len(stream.data)), 0, 0

    def _ask(self, name: str, consumes: bool, *args: object):
        self.body_reads += self.taken >= self.head
        got = getattr(super(), name)(*args)
        if consumes and got:
            self.taken += got if isinstance(got, int) else len(got)
        return got

    def read(self, *args: object):
        return self._ask("read", True, *args)

    def read1(self, *args: object):
        return self._ask("read1", True, *args)

    def readline(self, *args: object):
        return self._ask("readline", True, *args)

    def readinto(self, *args: object):
        return self._ask("readinto", True, *args)

    def peek(self, *args: object):
        return self._ask("peek", False, *args)


class _Socket:
    def __init__(self, wire: "Wire", reply: Reply):
        self.wire, self.reply, self.request = wire, reply, b""

    def settimeout(self, value) -> None:
        pass

    def sendall(self, data: bytes) -> None:
        if self.reply.at == "send":
            raise self.reply.error
        self.request += data

    def makefile(self, mode: str = "rb", *args: object, **kwargs: object):
        self.stream = _Stream(self.reply.data, self.reply.error if self.reply.at == "read" else None, self.reply.stream_close_error)
        self.fp = _Reader(self.stream)
        return self.fp

    def close(self) -> None:
        self.wire.closed += 1
        if self.reply.close_error is not None:
            raise self.reply.close_error


class Wire:
    """The fake HTTPS exchange: scripted answers in request order, and a count of everything the reader did."""

    def __init__(self):
        self.script: list[Reply] = []
        self.sockets: list[_Socket] = []
        self.connects = self.closed = 0
        self.hosts: list = []
        self.timeouts: list = []
        self.contexts: list = []
        self.tunnels: list = []

    def queue(self, *replies: Reply) -> "Wire":
        self.script.extend(replies)
        return self

    def connect(self, connection: http.client.HTTPSConnection) -> None:
        self.connects += 1
        self.hosts.append((connection.host, connection.port))
        self.timeouts.append(connection.timeout)
        self.contexts.append(connection._context)
        self.tunnels.append(connection._tunnel_host)
        if not self.script:
            pytest.fail("the reader made a request nobody scripted")
        reply = self.script.pop(0)
        if reply.at == "connect":
            raise reply.error
        connection.sock = _Socket(self, reply)
        self.sockets.append(connection.sock)

    @property
    def requests(self) -> list:
        return [s.request for s in self.sockets]

    @property
    def lines(self) -> list:
        return [r.split(b"\r\n")[0].decode() for r in self.requests]

    @property
    def writes(self) -> int:
        """Requests that are anything but a plain GET with no body."""
        return sum(1 for r in self.requests if not r.startswith(b"GET ") or r.partition(b"\r\n\r\n")[2])

    def unread(self, index: int = 0) -> int:
        """Bytes of the answer the reader never pulled off the stream."""
        return self.sockets[index].stream.unread

    def headers(self, index: int = 0) -> dict:
        head = self.requests[index].partition(b"\r\n\r\n")[0].decode().split("\r\n")[1:]
        return {line.partition(":")[0].lower(): line.partition(":")[2].strip() for line in head}


def url_of(page: int, account: str = ACCOUNT) -> str:
    return (f"GET /client/v4/accounts/{account}/pages/projects/{PROJECT}/deployments"
            f"?env=production&page={page}&per_page=25 HTTP/1.1")


# --- the attempt the reader is asked about: copied from the pinned receipt fixtures, trimmed to the branch trigger ---


def obs(n: int, source: str = "fixture") -> dict:
    return {"attempt": KEY, "source": source, "at": T(n)}


def permission_record(action: str = "move_live", n: int = 40, **over: object) -> dict:
    actor = MOVER if action == "move_live" else PUBLISHER_ACTOR
    record = {**obs(n, "permission"), "reference": f"perm-{action}", "actor": actor, "repository": REPO, "ref": LIVE_REF,
              "revision": MERGE, "action": action, "account": ACCOUNT, "environment": ENVIRONMENT}
    record.update(over)
    return record


def grant_of(record: dict) -> dict:
    return {name: value for name, value in record.items() if name not in ("attempt", "source", "at")}


def authority_pin(**over: object) -> dict:
    pin = {"move": grant_of(permission_record("move_live")), "publish": grant_of(permission_record("publish")), "ancestor": True}
    pin.update(over)
    return pin


def move_entry(n: int = 50, changed: int | None = None, **over: object) -> dict:
    """The independent confirmation of the live update: changed_at is when the ref changed, at when it was observed."""
    return {"source": "live-ref-update-record", "at": T(n), "changed_at": T(n - 2 if changed is None else changed),
            "old": OLD_LIVE, "new": MERGE, "repository": REPO, "ref": LIVE_REF, "actor": MOVER, "action": "move_live",
            "operation": OPERATION, **over}


def entry_for(**over: object) -> dict:
    """The ledger entry of the attempt after its branch move: version 6, pinned scope and authority."""
    entry = {"version": 6, "key": KEY, "state": "recorded", "at": T(45), "operation": OPERATION, "approval": "approval-42",
             "approval_version": "v1", "live": OLD_LIVE, "served": OLD_SERVED, "trigger": "branch", "target": ORIGIN,
             "scope": {"account": ACCOUNT, "environment": ENVIRONMENT}, "authority": authority_pin(),
             "issued": ["move_live"], "move": move_entry(), "proof": None}
    entry.update(over)
    return entry


def publisher_for(n: int = 75, **over: object) -> dict:
    """The caller's own read of the publisher: the receipt's record plus the project, repository and branch it builds."""
    record = {**obs(n, "ci-configuration"), "reference": "publisher-config-3", "merge": MERGE, "origin": ORIGIN,
              "trigger": "branch", "account": ACCOUNT, "environment": ENVIRONMENT,
              "project": PROJECT, "repository": REPO, "ref": LIVE_REF}
    record.update(over)
    return record


def evidence_for(n: int = 1, **over: object) -> dict:
    """The trusted caller's facts for deployment n: its trigger, its binding to the confirmed move and its publisher actor."""
    parts = {"trigger": {"deployment": uuid(n), "trigger": "branch"},
             "binding": {"deployment": uuid(n), "operation": OPERATION, "move": move_entry()},
             "actor": {"deployment": uuid(n), "actor": PUBLISHER_ACTOR}}
    parts.update(over)
    return parts


DEFAULT = object()


class World:
    """One test's surroundings: a temporary platform root holding the synthetic token, the account setting,
    a fake clock and the fake exchange. Nothing here reaches a real socket, process or token."""

    def __init__(self, tmp_path, monkeypatch, caplog):
        self.monkeypatch = monkeypatch
        self.root = tmp_path / "platform"
        self.token_file = self.root / "secrets" / "website-hosting" / "cloudflare-pages-read.token"
        self.token_file.parent.mkdir(parents=True)
        self.token_file.write_bytes(TOKEN.encode())
        self.wire = Wire()
        self.now = datetime(2026, 12, 1, 10, 1, 20, tzinfo=timezone.utc)
        self.opened: list = []
        self.commands: list = []
        self.entry: dict | None = None
        monkeypatch.setenv("HERMES_HOME", str(self.root))
        monkeypatch.setenv(ACCOUNT_VAR, ACCOUNT)
        monkeypatch.setattr(reader, "_now", lambda: self.now)
        monkeypatch.setattr(http.client.HTTPSConnection, "connect", lambda connection: self.wire.connect(connection))
        real_open = reader._open_token

        def spy(path):
            self.opened.append(path)
            return real_open(path)

        monkeypatch.setattr(reader, "_open_token", spy)
        monkeypatch.setattr(subprocess, "Popen", self._no_command)
        monkeypatch.setattr(os, "system", self._no_command)
        _block_sockets(monkeypatch)
        caplog.set_level(logging.DEBUG)
        for name in list(logging.root.manager.loggerDict):
            caplog.set_level(logging.DEBUG, logger=name)
        self.caplog = caplog

    def _no_command(self, *args: object, **kwargs: object):
        self.commands.append(args)
        pytest.fail("the reader started a command")

    def read(self, *, entry: object = DEFAULT, publisher: object = DEFAULT, evidence: object = DEFAULT, merge: object = MERGE):
        return reader.read_operation(
            entry=(self.entry or entry_for()) if entry is DEFAULT else entry, merge=merge,
            publisher=publisher_for() if publisher is DEFAULT else publisher,
            evidence=evidence_for() if evidence is DEFAULT else evidence)

    def serve(self, rows: list) -> list:
        bodies = listing(rows)
        self.wire.queue(*served(*bodies))
        return bodies

    def read_list(self, rows: list, **kwargs: object):
        self.serve(rows)
        return self.read(**kwargs)

    def assert_untouched(self) -> None:
        assert (self.wire.connects, self.opened, self.commands) == (0, [], [])


def _block_sockets(monkeypatch) -> None:
    def no_socket(*args: object, **kwargs: object):
        pytest.fail("a socket was created")

    monkeypatch.setattr(socket, "socket", no_socket)
    monkeypatch.setattr(socket, "create_connection", no_socket)


@pytest.fixture
def world(tmp_path, monkeypatch, caplog):
    return World(tmp_path, monkeypatch, caplog)


def refused(reading, reason: str) -> None:
    assert reading == reader.Reading(None, reason)


def log_text(caplog) -> str:
    return "\n".join(f"{r.name} {r.getMessage()} {r.args!r} {r.exc_text or ''}" for r in caplog.records)


# --- 1. an input that is not the website attempt is refused before the token or a socket is touched (point 4) ---

BAD_KEY = {"other repository": f"acme/other|{ORIGIN}|{MERGE}", "other origin": f"{REPO}|https://example.com|{MERGE}",
           "other merge": f"{REPO}|{ORIGIN}|{sha(1)}", "no merge": f"{REPO}|{ORIGIN}|"}
BAD_TOKENS = {"empty": "", "with a space": "op 1", "multibyte": "op-é", "with a NUL": "op-\x00", "over 200 characters": "o" * 201,
              "not text": 7, "with a newline": "op-1\n"}
UNBOUND = {
    "entry is not a record": {"entry": None},
    "entry from the previous version": {"entry": entry_for(version=5)},
    "entry version is a float": {"entry": entry_for(version=6.0)},
    "entry has no version": {"entry": edit(entry_for(), {"version": DROP})},
    "entry state is not a state of the ledger": {"entry": entry_for(state="pending")},
    "entry state is not text": {"entry": entry_for(state=None)},
    "entry has no state": {"entry": edit(entry_for(), {"state": DROP})},
    "entry trigger is separate": {"entry": entry_for(trigger="separate")},
    "entry origin is another origin": {"entry": entry_for(target="https://example.com")},
    "entry old live head is not a hash": {"entry": entry_for(live="not-a-hash")},
    "entry old live head is 40 zeros": {"entry": entry_for(live="0" * 40)},
    "entry intent time is not a time": {"entry": entry_for(at="yesterday")},
    "move grant names another repository": {"entry": edit(entry_for(), {"authority.move.repository": "acme/other"})},
    "publish grant names another ref": {"entry": edit(entry_for(), {"authority.publish.ref": MAIN_REF})},
    "move grant has the publish action": {"entry": edit(entry_for(), {"authority.move.action": "publish"})},
    "publish grant has no actor": {"entry": edit(entry_for(), {"authority.publish.actor": DROP})},
    "authority is not a record": {"entry": entry_for(authority=None)},
    "publisher is not a record": {"publisher": None},
    "publisher is for another attempt": {"publisher": publisher_for(attempt=f"acme/other|{ORIGIN}|{MERGE}")},
    "publisher is for another merge": {"publisher": publisher_for(merge=sha(1))},
    "publisher origin is another origin": {"publisher": publisher_for(origin="https://example.com")},
    "publisher trigger is separate": {"publisher": publisher_for(trigger="separate")},
    "publisher repository is another repository": {"publisher": publisher_for(repository="acme/other")},
    "publisher builds another ref": {"publisher": publisher_for(ref=MAIN_REF)},
    "publisher has no repository": {"publisher": edit(publisher_for(), {"repository": DROP})},
    "publisher has no ref": {"publisher": edit(publisher_for(), {"ref": DROP})},
    "merge is short": {"merge": MERGE[:39]},
    "merge is 41 characters": {"merge": MERGE + "0"},
    "merge is uppercase": {"merge": MERGE.upper()},
    "merge is 40 zeros": {"merge": "0" * 40},
    "merge is not text": {"merge": 12},
    "merge is multibyte": {"merge": "é" * 40},
    "merge has a NUL": {"merge": MERGE[:39] + "\x00"},
    "evidence is not a record": {"evidence": "branch"},
    "evidence part is not a record": {"evidence": evidence_for(trigger="branch")},
    "evidence names a part nobody defined": {"evidence": {**evidence_for(), "extra": {}}},
    "evidence deployment is not a UUID": {"evidence": evidence_for(actor={"deployment": short(1), "actor": PUBLISHER_ACTOR})},
    "evidence deployment is an uppercase UUID": {"evidence": evidence_for(trigger={"deployment": uuid(1).upper(), "trigger": "branch"})},
    "binding has no move": {"evidence": edit(evidence_for(), {"binding.move": DROP})},
    "binding move is not a record": {"evidence": edit(evidence_for(), {"binding.move": "moved"})},
    "binding move time is not a time": {"evidence": edit(evidence_for(), {"binding.move.changed_at": "later"})},
    "binding has no deployment": {"evidence": edit(evidence_for(), {"binding.deployment": DROP})},
    "binding has no operation": {"evidence": edit(evidence_for(), {"binding.operation": DROP})},
    "binding operation is not text": {"evidence": edit(evidence_for(), {"binding.operation": 7})},
    "actor evidence has no actor": {"evidence": edit(evidence_for(), {"actor.actor": DROP})},
    **{f"entry key: {name}": {"entry": entry_for(key=key)} for name, key in BAD_KEY.items()},
    **{f"operation is {name}": {"entry": entry_for(operation=value)} for name, value in BAD_TOKENS.items()},
}


BAD_MERGES = {"short": MERGE[:39], "41 characters": MERGE + "0", "uppercase": MERGE.upper(), "40 zeros": "0" * 40,
              "multibyte": "é" * 40, "a NUL": MERGE[:39] + "\x00", "a newline": MERGE[:39] + "\n", "a branch name": "live",
              "empty": "", "not text": 12}


def naming(merge: object) -> dict:
    """Every record of the attempt names the same merge, so only the merge itself can be wrong."""
    key = f"{REPO}|{ORIGIN}|{merge}"
    return {"merge": merge, "entry": entry_for(key=key), "publisher": publisher_for(attempt=key, merge=merge)}


@pytest.mark.parametrize("kwargs", UNBOUND.values(), ids=UNBOUND.keys())
def test_an_unbound_input_is_refused_before_any_io(world, kwargs):
    refused(world.read(**kwargs), "hosting_input_unbound")
    world.assert_untouched()


@pytest.mark.parametrize("merge", BAD_MERGES.values(), ids=BAD_MERGES.keys())
def test_a_merge_that_is_not_a_full_nonzero_lowercase_hash_is_unbound_even_when_every_record_names_it(world, merge):
    refused(world.read(**naming(merge)), "hosting_input_unbound")
    world.assert_untouched()


def test_an_entry_without_an_operation_is_unbound(world):
    refused(world.read(entry=edit(entry_for(), {"operation": DROP})), "hosting_input_unbound")
    world.assert_untouched()


# --- 2. the account setting (point 5) ---


@pytest.mark.parametrize("unset", [True, False], ids=["unset", "empty"])
def test_an_unset_or_empty_account_setting_is_unconfigured_before_any_io(world, unset):
    if unset:
        world.monkeypatch.delenv(ACCOUNT_VAR)
    else:
        world.monkeypatch.setenv(ACCOUNT_VAR, "")
    refused(world.read(), "hosting_account_unconfigured")
    world.assert_untouched()


BAD_ACCOUNTS = {"blank": " ", "uppercase": ACCOUNT.upper(), "31 characters": ACCOUNT[:-1], "33 characters": ACCOUNT + "0",
                "not hexadecimal": "g" * 32, "multibyte": "é" * 32, "trailing newline": ACCOUNT + "\n",
                "leading space": " " + ACCOUNT, "a UUID": "5f0c1e2d-3b4a-6978-8796-a5b4c3d2e1f0"}


@pytest.mark.parametrize("value", BAD_ACCOUNTS.values(), ids=BAD_ACCOUNTS.keys())
def test_a_malformed_account_setting_is_invalid_before_any_io(world, value):
    world.monkeypatch.setenv(ACCOUNT_VAR, value)
    refused(world.read(), "hosting_account_invalid")
    world.assert_untouched()


# --- 3. the effective publisher scope, the scope pin and the grants (point 5) ---

OTHER = "a" * 32
SCOPE = {
    "publisher account is another account": {"publisher": publisher_for(account=OTHER)},
    "publisher has no account": {"publisher": edit(publisher_for(), {"account": DROP})},
    "publisher account is not text": {"publisher": publisher_for(account=5)},
    "publisher environment is preview": {"publisher": publisher_for(environment="preview")},
    "publisher has no environment": {"publisher": edit(publisher_for(), {"environment": DROP})},
    "publisher builds another project": {"publisher": publisher_for(project="other-project")},
    "publisher has no project": {"publisher": edit(publisher_for(), {"project": DROP})},
    "scope pin names another account": {"entry": edit(entry_for(), {"scope.account": OTHER})},
    "scope pin names preview": {"entry": edit(entry_for(), {"scope.environment": "preview"})},
    "scope pin is missing": {"entry": edit(entry_for(), {"scope": DROP})},
    "scope pin is not a record": {"entry": entry_for(scope=None)},
    "move grant names another account": {"entry": edit(entry_for(), {"authority.move.account": OTHER})},
    "publish grant names preview": {"entry": edit(entry_for(), {"authority.publish.environment": "preview"})},
    "publish grant has no account": {"entry": edit(entry_for(), {"authority.publish.account": DROP})},
    "stored proof was made in another account": {
        "entry": entry_for(state="verified", proof={"scope": {"account": OTHER, "environment": ENVIRONMENT}})},
    "stored proof was made in preview": {
        "entry": entry_for(state="verified", proof={"scope": {"account": ACCOUNT, "environment": "preview"}})},
    "stored proof has no scope": {"entry": entry_for(state="verified", proof={})},
}


@pytest.mark.parametrize("kwargs", SCOPE.values(), ids=SCOPE.keys())
def test_a_missing_or_conflicting_scope_is_unproved_before_any_io(world, kwargs):
    refused(world.read(**kwargs), "hosting_scope_unproved")
    world.assert_untouched()


def test_a_configured_account_that_is_not_the_pinned_one_is_unproved_before_any_io(world):
    world.monkeypatch.setenv(ACCOUNT_VAR, OTHER)
    refused(world.read(), "hosting_scope_unproved")
    world.assert_untouched()


# --- 4. the token file: one regular file, read once per observation (points 7, 14) ---

BAD_TOKEN_FILES = {
    "empty": b"", "only a newline": b"\n", "only blanks": b"   ", "a trailing newline": TOKEN.encode() + b"\n",
    "a carriage return": TOKEN.encode() + b"\r", "a space inside": b"synthetic token", "a leading space": b" " + TOKEN.encode(),
    "a tab": b"synthetic\ttoken", "a NUL": TOKEN.encode() + b"\x00", "a DEL": TOKEN.encode() + b"\x7f",
    "a multibyte character": TOKEN.encode() + "é".encode(), "a byte above 127": TOKEN.encode() + b"\xff",
    "513 bytes": b"t" * 513, "a huge file": b"t" * 200_000,
}


def test_the_token_is_read_once_per_observation_from_the_platform_secrets_path(world):
    assert world.read_list(prior(60)).operation["state"] == "absent"
    assert len(world.wire.requests) == 3
    assert [os.fspath(path) for path in world.opened] == [os.fspath(world.token_file)]


@pytest.mark.parametrize("token", [b"~", b"t" * 512, bytes(range(0x21, 0x7F))], ids=["one byte", "512 bytes", "every visible character"])
def test_a_token_of_one_to_512_visible_ascii_bytes_is_accepted(world, token):
    world.token_file.write_bytes(token)
    assert world.read_list(prior(2)).operation["state"] == "absent"
    assert world.wire.headers()["authorization"] == "Bearer " + token.decode()


@pytest.mark.parametrize("content", BAD_TOKEN_FILES.values(), ids=BAD_TOKEN_FILES.keys())
def test_a_malformed_token_file_is_refused_before_any_request(world, content):
    world.token_file.write_bytes(content)
    refused(world.read(), "hosting_token_malformed")
    assert world.wire.connects == 0


def test_a_token_path_that_is_a_directory_is_malformed(world):
    world.token_file.unlink()
    world.token_file.mkdir()
    refused(world.read(), "hosting_token_malformed")
    assert world.wire.connects == 0


def test_a_token_path_that_is_a_pipe_is_malformed_without_waiting_for_a_writer(world):
    world.token_file.unlink()
    os.mkfifo(world.token_file)
    done, writers = threading.Event(), []

    def rescue_a_reader_stuck_in_open():
        if not done.wait(3):
            writers.append(os.open(world.token_file, os.O_WRONLY | os.O_NONBLOCK))

    watchdog = threading.Thread(target=rescue_a_reader_stuck_in_open)
    watchdog.start()
    try:
        reading = world.read()
    finally:
        done.set()
        watchdog.join()
        for fd in writers:
            os.close(fd)
    assert writers == []
    refused(reading, "hosting_token_malformed")
    assert world.wire.connects == 0


def short_reads(world, limit: int) -> None:
    """Make every read of the token file return at most `limit` bytes."""
    real = reader._read_token
    world.monkeypatch.setattr(reader, "_read_token", lambda fd, size: real(fd, min(size, limit)))


@pytest.mark.parametrize("limit", [1, 7, 100, 511], ids=lambda n: f"{n} bytes at a time")
def test_a_token_that_arrives_in_short_reads_is_assembled(world, limit):
    token = (TOKEN.encode() * 30)[:512]
    world.token_file.write_bytes(token)
    short_reads(world, limit)
    assert world.read_list(prior(2)).operation["state"] == "absent"
    assert world.wire.headers()["authorization"] == "Bearer " + token.decode()


@pytest.mark.parametrize("limit", [1, 100, 512], ids=lambda n: f"{n} bytes at a time")
def test_a_token_one_byte_too_long_is_refused_whatever_the_size_of_each_read(world, limit):
    world.token_file.write_bytes(b"t" * 513)
    short_reads(world, limit)
    refused(world.read(), "hosting_token_malformed")
    assert world.wire.connects == 0


def test_a_huge_token_file_is_read_no_further_than_513_bytes(world):
    world.token_file.write_bytes(b"t" * 200_000)
    got, real = [], reader._read_token

    def read(fd, size):
        got.append(real(fd, size))
        return got[-1]

    world.monkeypatch.setattr(reader, "_read_token", read)
    refused(world.read(), "hosting_token_malformed")
    assert sum(len(piece) for piece in got) == 513


def test_a_missing_token_file_is_missing(world):
    world.token_file.unlink()
    refused(world.read(), "hosting_token_missing")
    assert world.wire.connects == 0


def test_a_missing_secrets_folder_is_missing(world):
    shutil.rmtree(world.root / "secrets")
    refused(world.read(), "hosting_token_missing")
    assert world.wire.connects == 0


def test_a_secrets_folder_that_is_a_file_is_missing(world):
    shutil.rmtree(world.root / "secrets" / "website-hosting")
    (world.root / "secrets" / "website-hosting").write_bytes(b"x")
    refused(world.read(), "hosting_token_missing")
    assert world.wire.connects == 0


UNREADABLE = {"permission denied": PermissionError(13, "Permission denied"), "input output error": OSError(5, "Input/output error"),
              "symbolic link loop": OSError(40, "Too many levels of symbolic links")}


@pytest.mark.parametrize("error", UNREADABLE.values(), ids=UNREADABLE.keys())
def test_a_token_file_that_cannot_be_opened_is_unreadable(world, error):
    def deny(path):
        raise error

    world.monkeypatch.setattr(reader, "_open_token", deny)
    refused(world.read(), "hosting_token_unreadable")
    assert world.wire.connects == 0


@pytest.mark.parametrize("error", UNREADABLE.values(), ids=UNREADABLE.keys())
def test_a_token_read_that_raises_is_unreadable(world, error):
    def fail(fd, size):
        raise error

    world.monkeypatch.setattr(reader, "_read_token", fail)
    refused(world.read(), "hosting_token_unreadable")
    assert world.wire.connects == 0


def _break_the_read(w) -> None:
    def fail(fd, size):
        raise OSError(5, "Input/output error")

    w.monkeypatch.setattr(reader, "_read_token", fail)


DESCRIPTOR_CASES = {
    "a good token": lambda w: None,
    "a malformed token": lambda w: w.token_file.write_bytes(b"two words"),
    "a directory": lambda w: (w.token_file.unlink(), w.token_file.mkdir()),
    "a failed read": _break_the_read,
}


@pytest.mark.parametrize("prepare", DESCRIPTOR_CASES.values(), ids=DESCRIPTOR_CASES.keys())
def test_the_token_descriptor_is_closed_whatever_happens(world, prepare):
    fds, real = [], reader._open_token

    def open_and_note(path):
        fds.append(real(path))
        return fds[-1]

    world.monkeypatch.setattr(reader, "_open_token", open_and_note)
    prepare(world)
    world.serve(prior(1))
    world.read()
    assert len(fds) == 1
    with pytest.raises(OSError):
        os.fstat(fds[0])


# --- 5. the request: one fixed GET per page, the token only in its header (points 6, 7, 23) ---

MAX_BODY = 2 * 1024 * 1024


def in_account(account: str) -> dict:
    """The entry and publisher of the same attempt, pinned to another Cloudflare account."""
    entry = edit(entry_for(), {"scope.account": account, "authority.move.account": account, "authority.publish.account": account})
    return {"entry": entry, "publisher": publisher_for(account=account)}


def test_each_page_is_one_exact_get_with_no_body_in_order(world):
    world.read_list(prior(60))
    assert world.wire.lines == [url_of(1), url_of(2), url_of(3)]
    assert world.wire.writes == 0
    assert world.wire.hosts == [(HOST, 443)] * 3 and world.wire.tunnels == [None] * 3


def test_the_account_in_the_path_is_the_configured_one(world):
    other = "0123456789abcdef0123456789abcdef"
    world.monkeypatch.setenv(ACCOUNT_VAR, other)
    reading = world.read_list(prior(2), **in_account(other))
    assert world.wire.lines == [url_of(1, other)]
    assert reading.operation["account"] == other


def test_the_token_reaches_only_the_authorization_header(world):
    world.read_list(prior(30))
    assert len(world.wire.requests) == 2
    for index, request in enumerate(world.wire.requests):
        assert world.wire.headers(index) == {
            "host": HOST, "accept-encoding": "identity", "authorization": f"Bearer {TOKEN}",
            "accept": "application/json", "user-agent": "hermes-website-release"}
        assert request.count(TOKEN.encode()) == 1
        assert request.partition(b"\r\n\r\n")[2] == b""


def test_the_socket_timeout_is_ten_seconds_on_every_page(world):
    world.read_list(prior(60))
    assert world.wire.timeouts == [10, 10, 10]


def test_the_real_connection_checks_the_certificate_and_the_host(tmp_path, monkeypatch):
    keylog = tmp_path / "keys.log"
    monkeypatch.setenv("SSLKEYLOGFILE", str(keylog))
    connection = reader._connect()
    context = connection._context
    assert (connection.host, connection.port, connection.timeout) == (HOST, 443, 10)
    assert context.verify_mode == ssl.CERT_REQUIRED and context.check_hostname is True
    assert context.keylog_filename is None and not keylog.exists()


def test_the_real_connection_trusts_the_system_certificate_store(monkeypatch):
    loaded, real = [], ssl.SSLContext.load_default_certs

    def note(context, purpose=ssl.Purpose.SERVER_AUTH):
        loaded.append(purpose)
        real(context, purpose)

    monkeypatch.setattr(ssl.SSLContext, "load_default_certs", note)
    reader._connect()
    assert loaded == [ssl.Purpose.SERVER_AUTH]


def test_wire_debug_is_off_even_when_the_library_default_is_on(world, monkeypatch, capsys):
    monkeypatch.setattr(http.client.HTTPConnection, "debuglevel", 5)
    world.read_list(prior(2))
    assert capsys.readouterr() == ("", "")


def test_every_connection_is_closed_after_its_page(world):
    world.read_list(prior(60))
    assert (world.wire.connects, world.wire.closed) == (3, 3)


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_a_redirect_is_refused_and_never_followed(world, status):
    location = "Location: https://elsewhere.example/deployments"
    world.wire.queue(Reply(http_bytes(b"", status, "Moved", (location,))), *served(*listing([])))
    refused(world.read(), "hosting_http_error")
    assert world.wire.lines == [url_of(1)] and world.wire.closed == 1


def chunked(data: bytes, size: int = 65536) -> bytes:
    head = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n"
    parts = [data[i:i + size] for i in range(0, len(data), size)]
    return head + b"".join(f"{len(p):x}\r\n".encode() + p + b"\r\n" for p in parts) + b"0\r\n\r\n"


def until_close(data: bytes) -> bytes:
    return b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n" + data


FRAMINGS = {"declared length": http_bytes, "chunked": chunked, "until close": until_close}


def padded(body: object, size: int) -> bytes:
    data = json.dumps(body).encode()
    return data + b" " * (size - len(data))


@pytest.mark.parametrize("frame", FRAMINGS.values(), ids=FRAMINGS.keys())
def test_a_page_of_exactly_two_mebibytes_is_read(world, frame):
    world.wire.queue(Reply(frame(padded(body_of(prior(2)), MAX_BODY))))
    assert world.read().operation["state"] == "absent"


@pytest.mark.parametrize("frame", FRAMINGS.values(), ids=FRAMINGS.keys())
def test_a_page_over_two_mebibytes_is_refused_without_reading_it_all(world, frame):
    world.wire.queue(Reply(frame(padded(body_of(prior(2)), 3 * MAX_BODY))))
    refused(world.read(), "hosting_body_malformed")
    assert world.wire.unread() > MAX_BODY - 65536 and world.wire.closed == 1


def test_a_page_one_byte_over_two_mebibytes_is_refused(world):
    world.wire.queue(Reply(http_bytes(padded(body_of(prior(2)), MAX_BODY + 1))))
    refused(world.read(), "hosting_body_malformed")


def test_a_declared_length_over_the_cap_is_refused_before_a_body_byte_is_read(world):
    world.wire.queue(Reply(http_bytes(padded(body_of(prior(2)), 200_000), length=MAX_BODY + 1)))
    refused(world.read(), "hosting_body_malformed")
    assert world.wire.unread() > 100_000 and world.wire.closed == 1


def test_a_list_of_101_rows_is_refused_after_the_first_page(world):
    world.serve(prior(101))
    refused(world.read(), "hosting_list_incomplete")
    assert world.wire.lines == [url_of(1)]


def test_a_list_of_exactly_100_rows_takes_four_pages(world):
    assert world.read_list(prior(100)).operation["state"] == "absent"
    assert world.wire.lines == [url_of(n) for n in (1, 2, 3, 4)]


# --- 6. the list is read page by page and proved complete before anything is concluded (points 8, 9, 14) ---

LISTS = {"empty": 0, "one row": 1, "24 rows": 24, "one full page": 25, "26 rows": 26, "two full pages": 50, "51 rows": 51,
         "three full pages": 75, "76 rows": 76, "100 rows": 100}


@pytest.mark.parametrize("count", LISTS.values(), ids=LISTS.keys())
def test_a_valid_list_of_any_size_up_to_100_is_read_to_its_last_page_and_no_further(world, count):
    reading = world.read_list(prior(count))
    assert reading.reason is None and reading.operation["state"] == "absent"
    assert world.wire.lines == [url_of(n) for n in range(1, max(1, -(-count // 25)) + 1)]


@pytest.mark.parametrize("pages", [0, 1], ids=["zero total pages", "one total page"])
def test_an_explicitly_empty_list_is_complete_at_page_one(world, pages):
    body = edit(body_of([]), {"result_info.total_pages": pages})
    world.wire.queue(*served(body))
    assert world.read().operation["state"] == "absent"
    assert world.wire.lines == [url_of(1)]


def test_a_list_without_total_pages_is_complete_by_its_counts(world):
    bodies = [edit(body, {"result_info.total_pages": DROP}) for body in listing(prior(60))]
    world.wire.queue(*served(*bodies))
    assert world.read().operation["state"] == "absent"
    assert len(world.wire.lines) == 3


def test_a_match_only_on_the_last_page_is_found(world):
    reading = world.read_list(prior(50) + [row(1)])
    assert reading.operation["state"] == "succeeded" and reading.operation["result"]["deployment"] == short(1)
    assert len(world.wire.lines) == 3


def test_a_match_on_the_first_page_still_reads_the_rest_of_the_list(world):
    reading = world.read_list([row(1)] + prior(59))
    assert reading.operation["state"] == "succeeded"
    assert len(world.wire.lines) == 3


LIST_PROBLEMS = {
    "total grows on page two": {"1.result_info.total_count": 61},
    "total shrinks on page two": {"1.result_info.total_count": 59},
    "total drifts only on the last page": {"2.result_info.total_count": 61},
    "total is 100 on page two": {"1.result_info.total_count": 100},
    "page two repeats page one": {"1.result_info.page": 1},
    "page two reports page three": {"1.result_info.page": 3},
    "page one reports page zero": {"0.result_info.page": 0},
    "page size is 50": {"0.result_info.per_page": 50},
    "page size changes on page two": {"1.result_info.per_page": 24},
    "count is below the rows": {"0.result_info.count": 24},
    "count is above the rows": {"1.result_info.count": 26},
    "total pages is too many": {"0.result_info.total_pages": 4},
    "total pages is too few": {"2.result_info.total_pages": 2},
    "total pages is zero": {"0.result_info.total_pages": 0},
    "page one is short": {"0.result": lambda rows: rows[:-1], "0.result_info.count": 24},
    "page two is short": {"1.result": lambda rows: rows[:-1], "1.result_info.count": 24},
    "the last page is short": {"2.result": lambda rows: rows[:-1], "2.result_info.count": 9},
    "the last page is long": {"2.result": lambda rows: rows + [row(900, sha(0xB900))], "2.result_info.count": 11},
    "the total is smaller than the rows": {"0.result_info.total_count": 10},
    "no result_info on page one": {"0.result_info": DROP},
    "no result_info on page two": {"1.result_info": DROP},
    "no page": {"0.result_info.page": DROP},
    "no per_page": {"0.result_info.per_page": DROP},
    "no count": {"1.result_info.count": DROP},
    "no total_count": {"2.result_info.total_count": DROP},
}


@pytest.mark.parametrize("changes", LIST_PROBLEMS.values(), ids=LIST_PROBLEMS.keys())
def test_a_missing_or_inconsistent_page_proof_is_an_incomplete_list(world, changes):
    world.wire.queue(*served(*edit(listing(prior(60)), changes)))
    refused(world.read(), "hosting_list_incomplete")


def test_a_repeated_deployment_across_pages_is_an_incomplete_list(world):
    bodies = listing(prior(60))
    bodies[1]["result"][3] = bodies[0]["result"][7]
    world.wire.queue(*served(*bodies))
    refused(world.read(), "hosting_list_incomplete")


def test_a_repeated_deployment_within_a_page_is_an_incomplete_list(world):
    bodies = listing(prior(30))
    bodies[0]["result"][5] = bodies[0]["result"][2]
    world.wire.queue(*served(*bodies))
    refused(world.read(), "hosting_list_incomplete")


def test_a_total_over_100_is_refused_at_once_whatever_the_page_holds(world):
    world.wire.queue(*served(*edit(listing(prior(60)), {"0.result_info.total_count": 101, "0.result_info.total_pages": 5})))
    refused(world.read(), "hosting_list_incomplete")
    assert world.wire.lines == [url_of(1)]


BAD_INFO = {
    "page is text": {"0.result_info.page": "1"}, "page is a boolean": {"0.result_info.page": True},
    "per_page is a float": {"0.result_info.per_page": 25.0}, "per_page is null": {"0.result_info.per_page": None},
    "count is text": {"0.result_info.count": "25"}, "count is negative": {"0.result_info.count": -25},
    "count is a list": {"0.result_info.count": [25]},
    "total_count is a boolean": {"0.result_info.total_count": True}, "total_count is negative": {"0.result_info.total_count": -60},
    "total_count is null": {"0.result_info.total_count": None}, "total_count is a float": {"0.result_info.total_count": 60.0},
    "total_pages is text": {"0.result_info.total_pages": "3"}, "total_pages is negative": {"0.result_info.total_pages": -3},
    "total_pages is a boolean": {"0.result_info.total_pages": True},
    "result_info is a list": {"0.result_info": [1, 25, 25, 60]}, "result_info is text": {"0.result_info": "page 1"},
    "result_info is null": {"0.result_info": None},
}


@pytest.mark.parametrize("changes", BAD_INFO.values(), ids=BAD_INFO.keys())
def test_page_metadata_of_the_wrong_type_is_a_malformed_body_not_a_missing_one(world, changes):
    world.wire.queue(*served(*edit(listing(prior(60)), changes)))
    refused(world.read(), "hosting_body_malformed")


def status_reply(status: int, reason: str = "Error", body: object = b'{"success": false}') -> Reply:
    return Reply(http_bytes(body, status, reason))


PARTIAL = http_bytes(b"partial", 500, "Internal Server Error", length=1000)
FAILURES = {
    "timeout while reading": (Reply(error=TimeoutError("timed out")), "hosting_timeout"),
    "timeout while connecting": (Reply(error=TimeoutError("timed out"), at="connect"), "hosting_timeout"),
    "timeout while sending": (Reply(error=TimeoutError("timed out"), at="send"), "hosting_timeout"),
    "socket timeout": (Reply(error=socket.timeout("timed out")), "hosting_timeout"),
    "connection refused": (Reply(error=ConnectionRefusedError(111, "refused"), at="connect"), "hosting_read_error"),
    "connection reset": (Reply(error=ConnectionResetError(104, "reset")), "hosting_read_error"),
    "broken pipe while sending": (Reply(error=BrokenPipeError(32, "broken"), at="send"), "hosting_read_error"),
    "certificate failure": (Reply(error=ssl.SSLCertVerificationError(1, "verify failed"), at="connect"), "hosting_read_error"),
    "TLS failure": (Reply(error=ssl.SSLError(1, "handshake failure"), at="connect"), "hosting_read_error"),
    "name lookup failure": (Reply(error=socket.gaierror(-2, "unknown name"), at="connect"), "hosting_read_error"),
    "no answer at all": (Reply(b""), "hosting_read_error"),
    "an answer that is not HTTP": (Reply(b"NOT HTTP\r\n\r\n"), "hosting_read_error"),
    "429": (status_reply(429, "Too Many Requests"), "hosting_rate_limited"),
    "429 with a garbage body": (status_reply(429, "Too Many Requests", b"\xff\xfe not json"), "hosting_rate_limited"),
    "401": (status_reply(401, "Unauthorized"), "hosting_auth_refused"),
    "403": (status_reply(403, "Forbidden"), "hosting_auth_refused"),
    **{str(code): (status_reply(code), "hosting_http_error") for code in (201, 204, 206, 300, 304, 400, 404, 409, 418, 500, 502, 503, 504)},
    "500 whose body breaks off": (Reply(PARTIAL, ConnectionResetError(104, "reset")), "hosting_http_error"),
    "reset in the body of a 200": (Reply(http_bytes(b'{"result"', 200, "OK", length=1000), ConnectionResetError(104, "reset")),
                                   "hosting_read_error"),
    "timeout in the body of a 200": (Reply(http_bytes(b'{"result"', 200, "OK", length=1000), TimeoutError("timed out")),
                                     "hosting_timeout"),
    "500 with an oversize body": (Reply(http_bytes(b"e" * (3 * MAX_BODY), 500, "Internal Server Error")), "hosting_http_error"),
    "200 refusal in the envelope": (ok({"success": False, "errors": [{"code": 10000, "message": "Authentication error"}],
                                        "messages": [], "result": None}), "hosting_http_error"),
}


@pytest.mark.parametrize(("reply", "reason"), FAILURES.values(), ids=FAILURES.keys())
def test_a_failure_on_the_first_page_gives_its_reason_after_one_request(world, reply, reason):
    world.wire.queue(reply, *served(*listing(prior(30))))
    refused(world.read(), reason)
    assert world.wire.connects == 1 and world.wire.closed == len(world.wire.sockets)


@pytest.mark.parametrize(("reply", "reason"), FAILURES.values(), ids=FAILURES.keys())
def test_a_failure_on_a_later_page_voids_the_read_even_with_the_match_in_hand(world, reply, reason):
    first = listing([row(1)] + prior(49))[0]
    world.wire.queue(*served(first), reply)
    refused(world.read(), reason)
    assert world.wire.connects == 2 and world.wire.closed == len(world.wire.sockets)


# --- 7. a body that is not the documented list is a malformed body (points 8, 9, 14) ---

GOOD = json.dumps(body_of(prior(3))).encode()
BAD_CHUNK = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\n{}\r\n0\r\n\r\n"
CUT_CHUNK = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n" + f"{len(GOOD):x}\r\n".encode() + GOOD[:40]
BODY_FAILURES = {
    "an empty body": Reply(http_bytes(b"")),
    "not JSON": Reply(http_bytes(b"<html>Bad gateway</html>")),
    "JSON cut short": Reply(http_bytes(GOOD[:-25])),
    "bytes that are not UTF-8": Reply(http_bytes(b'{"result": "\xff\xfe"}')),
    "a list": Reply(http_bytes(b"[]")),
    "null": Reply(http_bytes(b"null")),
    "a number": Reply(http_bytes(b"1")),
    "a string": Reply(http_bytes(b'"ok"')),
    "nesting deeper than the parser allows": Reply(http_bytes(b"[" * 200_000 + b"]" * 200_000)),
    "fewer bytes than Content-Length declares": Reply(http_bytes(GOOD, length=len(GOOD) + 50)),
    "a chunked body that ends early": Reply(CUT_CHUNK),
    "a chunk size that is not hexadecimal": Reply(BAD_CHUNK),
}


@pytest.mark.parametrize("reply", BODY_FAILURES.values(), ids=BODY_FAILURES.keys())
def test_an_unusable_body_is_malformed_on_any_page(world, reply):
    world.wire.queue(reply)
    refused(world.read(), "hosting_body_malformed")
    first = listing(prior(30))[0]
    world.wire.queue(*served(first), reply)
    refused(world.read(), "hosting_body_malformed")
    assert world.wire.connects == 3 and world.wire.closed == len(world.wire.sockets)


ENVELOPES = {
    "success is text": {"success": "true"}, "success is 1": {"success": 1}, "success is null": {"success": None},
    "no success": {"success": DROP},
    "success is false with no errors": {"success": False},
    "success is false with errors that are not records": {"success": False, "errors": ["boom"]},
    "success is false with an error without a code": {"success": False, "errors": [{"message": "no"}]},
    "success is false with a text code": {"success": False, "errors": [{"code": "10000", "message": "no"}]},
    "success is true with an error": {"errors": [{"code": 10000, "message": "partial"}]},
    "errors is text": {"errors": "none"}, "errors is a record": {"errors": {"code": 1}}, "errors is null": {"errors": None},
    "no result": {"result": DROP}, "result is null": {"result": None}, "result is a record": {"result": {}},
    "result is text": {"result": "rows"},
    "a row that is null": {"result": [None]}, "a row that is text": {"result": ["x"]}, "a row that is a list": {"result": [[]]},
}


@pytest.mark.parametrize("changes", ENVELOPES.values(), ids=ENVELOPES.keys())
def test_a_malformed_envelope_is_a_malformed_body(world, changes):
    body = edit(body_of(prior(3)), changes)
    world.wire.queue(ok(body))
    refused(world.read(), "hosting_body_malformed")


def test_a_provider_refusal_in_a_200_envelope_is_an_http_error_whatever_else_it_carries(world):
    refusal = {"success": False, "errors": [{"code": 7003, "message": "no route"}, {"code": 7000, "message": "x"}],
               "messages": [], "result": [], "result_info": None}
    world.wire.queue(ok(refusal))
    refused(world.read(), "hosting_http_error")


def test_extra_fields_everywhere_are_ignored(world):
    bodies = edit(listing([row(1)] + prior(5)), {"0.extra": 1, "0.result_info.extra": [1], "0.messages": [{"code": 1}],
                                                  "0.result.0.aliases": ["a.example"], "0.result.0.source": {"type": "github"},
                                                  "0.result.0.deployment_trigger.metadata.extra": None})
    world.wire.queue(*served(*bodies))
    assert world.read().operation["state"] == "succeeded"


ROW_FIELDS = {
    "id is missing": ("id", DROP), "id is a number": ("id", 5), "id is null": ("id", None), "id is uppercase": ("id", uuid(5).upper()),
    "id is a short id": ("id", short(5)), "id has braces": ("id", "{" + uuid(5) + "}"),
    "id has no hyphens": ("id", uuid(5).replace("-", "")), "id is empty": ("id", ""), "id is multibyte": ("id", "é" * 36),
    "id ends with a NUL": ("id", uuid(5)[:35] + "\x00"),
    "short_id is 7 characters": ("short_id", short(5)[:7]),
    "short_id is 9 characters": ("short_id", short(5) + "0"), "short_id is uppercase": ("short_id", short(5).upper()),
    "short_id is not hex": ("short_id", "zzzzzzzz"), "short_id is a number": ("short_id", 12345678),
    "short_id is multibyte": ("short_id", "é" * 8),
    "environment is missing": ("environment", DROP), "environment is a number": ("environment", 1),
    "project_name is a number": ("project_name", 5),
    "deployment_trigger is missing": ("deployment_trigger", DROP), "deployment_trigger is null": ("deployment_trigger", None),
    "metadata is missing": ("deployment_trigger.metadata", DROP), "metadata is a list": ("deployment_trigger.metadata", []),
    "commit_hash is missing": ("deployment_trigger.metadata.commit_hash", DROP),
    "commit_hash is uppercase": ("deployment_trigger.metadata.commit_hash", sha(0xABCDEF).upper()),
    "commit_hash is 39 characters": ("deployment_trigger.metadata.commit_hash", sha(5)[:39]),
    "commit_hash is 41 characters": ("deployment_trigger.metadata.commit_hash", sha(5) + "0"),
    "commit_hash is 40 zeros": ("deployment_trigger.metadata.commit_hash", "0" * 40),
    "commit_hash is not hex": ("deployment_trigger.metadata.commit_hash", "g" * 40),
    "commit_hash is abbreviated": ("deployment_trigger.metadata.commit_hash", MERGE[:8]),
    "commit_hash is empty": ("deployment_trigger.metadata.commit_hash", ""),
    "commit_hash is null": ("deployment_trigger.metadata.commit_hash", None),
    "commit_hash is a number": ("deployment_trigger.metadata.commit_hash", 5),
    "commit_hash is multibyte": ("deployment_trigger.metadata.commit_hash", "é" * 40),
}
WHERE = {"first page": "0.result.3", "second page": "1.result.1"}


@pytest.mark.parametrize("where", WHERE.values(), ids=WHERE.keys())
@pytest.mark.parametrize(("path", "value"), ROW_FIELDS.values(), ids=ROW_FIELDS.keys())
def test_a_row_with_a_missing_or_malformed_identity_voids_the_list(world, where, path, value):
    world.wire.queue(*served(*edit(listing(prior(30)), {f"{where}.{path}": value})))
    refused(world.read(), "hosting_body_malformed")


ROW_SCOPES = {"a preview deployment": ("environment", "preview"), "Production in capitals": ("environment", "Production"),
              "an empty environment": ("environment", ""), "another project": ("project_name", "other-project"),
              "an empty project name": ("project_name", ""), "a project name with a suffix": ("project_name", PROJECT + "-2")}


@pytest.mark.parametrize("where", WHERE.values(), ids=WHERE.keys())
@pytest.mark.parametrize(("path", "value"), ROW_SCOPES.values(), ids=ROW_SCOPES.keys())
def test_a_row_outside_the_requested_scope_conflicts_with_it(world, where, path, value):
    world.wire.queue(*served(*edit(listing(prior(30)), {f"{where}.{path}": value})))
    refused(world.read(), "hosting_scope_unproved")


@pytest.mark.parametrize(("path", "value"), ROW_SCOPES.values(), ids=ROW_SCOPES.keys())
def test_a_matching_row_outside_the_requested_scope_is_not_a_match_and_not_an_absence(world, path, value):
    refused(world.read_list([edit(row(1), {path: value})] + prior(4)), "hosting_scope_unproved")


def test_a_row_without_a_project_name_is_in_scope(world):
    assert world.read_list([edit(row(1), {"project_name": DROP})] + prior(2)).operation["state"] == "succeeded"


# --- 8. absence, the record's frame and the clock (points 9, 11) ---


def expected(state: str, result: dict | None = None, at: int = 80, account: str = ACCOUNT) -> dict:
    return {"attempt": KEY, "source": "cloudflare-pages-list", "at": T(at), "operation": OPERATION, "state": state,
            "result": result, "account": account, "environment": ENVIRONMENT}


def result_of(n: int = 1, **over: object) -> dict:
    value = {"deployment": short(n), "build": short(n), "source_head": MERGE, "target": ORIGIN, "actor": PUBLISHER_ACTOR,
             "started": T(60), "finished": T(70)}
    value.update(over)
    return value


def test_a_complete_list_with_no_deployment_of_the_merge_is_absent(world):
    assert world.read_list(prior(30)) == reader.Reading(expected("absent"), None)


def test_an_empty_list_is_absent(world):
    assert world.read_list([]) == reader.Reading(expected("absent"), None)


NEAR_MISSES = {"last character differs": MERGE[:-1] + "d", "first character differs": "d" + MERGE[1:], "another merge": sha(1)}


@pytest.mark.parametrize("commit", NEAR_MISSES.values(), ids=NEAR_MISSES.keys())
def test_only_the_full_hash_is_a_match(world, commit):
    assert world.read_list([row(2, commit)] + prior(3)).operation == expected("absent")


def test_the_branch_trigger_and_times_of_other_merges_are_never_used(world):
    junk = edit(row(2, sha(0xB1)), {"created_on": "yesterday", "stages": "none", "latest_stage": None,
                                     "deployment_trigger.type": 5, "deployment_trigger.metadata.branch": ["x"]})
    assert world.read_list([junk] + prior(3)).operation == expected("absent")


def test_a_shared_short_id_between_unrelated_rows_is_not_a_problem(world):
    twins = [row(2, sha(0xB2)), row(3, sha(0xB3), short_id=short(2))]
    assert world.read_list(twins + prior(3)).operation == expected("absent")


def test_at_is_the_clock_after_the_last_page_floored_to_whole_seconds(world):
    start = world.now
    world.monkeypatch.setattr(reader, "_now", lambda: start + timedelta(seconds=10 * world.wire.connects, microseconds=999999))
    assert world.read_list(prior(60)).operation["at"] == T(110)


def test_the_clock_is_read_once_the_list_is_complete(world):
    reads = []
    world.monkeypatch.setattr(reader, "_now", lambda: reads.append(world.wire.connects) or world.now)
    world.read_list(prior(60))
    assert reads and set(reads) == {3}


# --- 9. two deployments of one merge, or a short ID that is not unique (points 9, 14) ---

PAIRS = {
    "two successes": [row(1), row(2)],
    "a success then a failure": [row(1), row(2, stage=("build", "failure"))],
    "a failure then a success": [row(2, stage=("build", "failure")), row(1)],
    "an old success and a pending one": [row(2, created=10, started=12, finished=20), row(1, stage=("queued", "active"))],
    "a pending one and an old success": [row(1, stage=("queued", "active")), row(2, created=10, started=12, finished=20)],
    "a branch deployment and a manual one": [row(1), row(2, kind="ad_hoc", branch="main")],
    "a manual one and a branch deployment": [row(2, kind="ad_hoc", branch="main"), row(1)],
    "on different pages": [row(1)] + prior(30, 300) + [row(2)],
    "on different pages the other way": [row(2)] + prior(30, 300) + [row(1)],
}


@pytest.mark.parametrize("rows", PAIRS.values(), ids=PAIRS.keys())
@pytest.mark.parametrize("evidence", [DEFAULT, None], ids=["with evidence", "without evidence"])
def test_two_deployments_of_the_merge_are_ambiguous_in_either_order(world, rows, evidence):
    refused(world.read_list(rows + prior(3), evidence=evidence), "hosting_deployment_ambiguous")


@pytest.mark.parametrize("selected_first", [True, False], ids=["selected first", "selected last"])
def test_a_selected_short_id_shared_by_another_row_is_ambiguous(world, selected_first):
    selected, other = row(1), row(2, sha(0xB2), short_id=short(1))
    refused(world.read_list(([selected, other] if selected_first else [other, selected]) + prior(3)), "hosting_deployment_ambiguous")


# --- 10. the branch trigger: the row's branch and type, and the trusted caller's evidence (points 10, 14) ---

BRANCHES = {"main": "main", "capitalised": "Live", "trailing space": "live ", "a ref name": "refs/heads/live", "empty": "",
            "multibyte": "livé", "lookalike": "live2"}


@pytest.mark.parametrize("branch", BRANCHES.values(), ids=BRANCHES.keys())
def test_a_known_other_branch_is_an_unproved_trigger(world, branch):
    refused(world.read_list([row(1, branch=branch)] + prior(3)), "hosting_trigger_unproved")


def test_a_match_that_reports_no_branch_is_an_unproved_trigger(world):
    refused(world.read_list([edit(row(1), {"deployment_trigger.metadata.branch": DROP})]), "hosting_trigger_unproved")


@pytest.mark.parametrize("branch", [5, None, ["live"], {"name": "live"}, True], ids=["number", "null", "list", "record", "boolean"])
def test_a_branch_that_is_not_text_is_a_malformed_body(world, branch):
    refused(world.read_list([row(1, branch=branch)]), "hosting_body_malformed")


@pytest.mark.parametrize("kind", ["push", "github:push", None], ids=["push", "github push", "no type"])
def test_a_row_that_agrees_with_the_branch_evidence_is_bound(world, kind):
    assert world.read_list([row(1, kind=kind)] + prior(3)).operation["state"] == "succeeded"


TYPES = {"ad hoc": "ad_hoc", "manual": "manual", "deploy hook": "deploy_hook", "empty": "", "capitalised": "PUSH", "padded": "push "}


@pytest.mark.parametrize("kind", TYPES.values(), ids=TYPES.keys())
def test_a_manual_or_unknown_trigger_type_cannot_qualify(world, kind):
    refused(world.read_list([row(1, kind=kind)] + prior(3)), "hosting_trigger_unproved")


@pytest.mark.parametrize("kind", [5, None, ["push"], True], ids=["number", "null", "list", "boolean"])
def test_a_trigger_type_that_is_not_text_is_a_malformed_body(world, kind):
    refused(world.read_list([edit(row(1), {"deployment_trigger.type": kind})]), "hosting_body_malformed")


TRIGGER_EVIDENCE = {
    "none at all": None,
    "for another deployment": {"deployment": uuid(2), "trigger": "branch"},
    "saying manual": {"deployment": uuid(1), "trigger": "manual"},
    "saying separate": {"deployment": uuid(1), "trigger": "separate"},
}


@pytest.mark.parametrize("trigger", TRIGGER_EVIDENCE.values(), ids=TRIGGER_EVIDENCE.keys())
def test_a_branch_trigger_the_trusted_caller_does_not_prove_is_unproved(world, trigger):
    refused(world.read_list([row(1)] + prior(3), evidence=evidence_for(trigger=trigger)), "hosting_trigger_unproved")


def test_no_evidence_at_all_leaves_the_trigger_unproved_before_the_binding(world):
    refused(world.read_list([row(1)] + prior(3), evidence=None), "hosting_trigger_unproved")


@pytest.mark.parametrize("trigger", [{"deployment": uuid(1)}, {"deployment": uuid(1), "trigger": 5}, {"trigger": "branch"}],
                         ids=["no trigger", "trigger not text", "no deployment"])
def test_trigger_evidence_of_the_wrong_shape_is_an_unbound_input_before_any_io(world, trigger):
    refused(world.read(evidence=evidence_for(trigger=trigger)), "hosting_input_unbound")
    world.assert_untouched()


# --- 11. the binding of the deployment to the confirmed move (point 10) ---


def bound(**over: object) -> dict:
    return {"deployment": uuid(1), "operation": OPERATION, "move": move_entry(), **over}


MOVE_CHANGES = {"repository": "acme/other", "ref": MAIN_REF, "action": "publish", "actor": "intruder", "operation": "op-2",
                "old": OLD_SERVED, "new": sha(1), "changed_at": T(49)}
BINDINGS = {
    "no binding": None,
    "a binding for another deployment": bound(deployment=uuid(2)),
    "a binding for another operation": bound(operation="op-2"),
    **{f"a move with another {name}": bound(move=move_entry(**{name: value})) for name, value in MOVE_CHANGES.items()
       if name != "changed_at"},
}


@pytest.mark.parametrize("binding", BINDINGS.values(), ids=BINDINGS.keys())
def test_a_missing_or_conflicting_binding_to_the_confirmed_move_is_unproved(world, binding):
    refused(world.read_list([row(1)] + prior(3), evidence=evidence_for(binding=binding)), "hosting_attempt_unproved")


@pytest.mark.parametrize("name", MOVE_CHANGES, ids=MOVE_CHANGES.keys())
def test_a_stored_move_that_differs_from_the_binding_is_unproved(world, name):
    stored = move_entry(**{name: MOVE_CHANGES[name]})
    refused(world.read_list([row(1)] + prior(3), entry=entry_for(move=stored)), "hosting_attempt_unproved")


def test_a_binding_alone_is_enough_when_no_move_is_stored_yet(world):
    assert world.read_list([row(1)] + prior(3), entry=entry_for(move=None)).operation["state"] == "succeeded"


@pytest.mark.parametrize(("created", "reason"), [(Z(40), "hosting_attempt_unproved"), (Z(47, ".999999"), "hosting_attempt_unproved"),
                                                  (Z(48), None), (Z(48, ".000001"), None), (Z(52, ".845202"), None)],
                         ids=["well before the ref change", "just before the ref change", "at the ref change",
                              "just after the ref change", "later"])
def test_a_deployment_created_before_the_ref_change_is_not_this_attempts(world, created, reason):
    reading = world.read_list([timed(row(1, created=48), created=created)] + prior(3))
    assert reading.reason == reason


@pytest.mark.parametrize(("created", "reason"), [(Z(43), "hosting_attempt_unproved"), (Z(44, ".999999"), "hosting_attempt_unproved"),
                                                  (Z(45), None), (Z(45, ".5"), None)],
                         ids=["well before the intent", "just before the intent", "at the intent", "just after the intent"])
def test_a_deployment_created_before_the_recorded_intent_is_not_this_attempts(world, created, reason):
    move = move_entry(changed=45)
    reading = world.read_list([timed(row(1, created=45), created=created)] + prior(3), entry=entry_for(move=move),
                              evidence=evidence_for(binding=bound(move=move)))
    assert reading.reason == reason


# --- 12. times: provider times are compared whole, then emitted in whole seconds (point 11) ---


def timed(source: dict, *, created: object = DEFAULT, started: object = DEFAULT, ended: object = DEFAULT) -> dict:
    """The row with its creation time, initialize start and final stage end replaced (that stage is the latest one)."""
    changes = {}
    if created is not DEFAULT:
        changes["created_on"] = created
    if started is not DEFAULT:
        changes["stages.1.started_on"] = started
    if ended is not DEFAULT:
        changes[f"stages.{WORK.index(source['latest_stage']['name'])}.ended_on"] = ended
        changes["latest_stage.ended_on"] = ended
    return edit(source, changes)


@pytest.mark.parametrize("fraction", ["", ".5", ".000001", ".123456", ".999999999", ".1234567"])
def test_provider_times_with_any_fraction_are_emitted_in_whole_seconds(world, fraction):
    source = timed(row(1), created=Z(52, fraction), started=Z(60, fraction), ended=Z(70, fraction))
    result = world.read_list([source]).operation["result"]
    assert (result["started"], result["finished"]) == (T(60), T(70))


TIES = {
    "created equals started": timed(row(1, created=60, started=60, finished=66), created=Z(60)),
    "started equals finished": edit(row(1), {"stages.4.started_on": Z(66), "latest_stage.started_on": Z(66),
                                             "stages.4.ended_on": Z(66), "latest_stage.ended_on": Z(66)}),
    "finished equals the clock": row(1, finished=80),
    "created equals the ref change": timed(row(1, created=48), created=Z(48)),
}


@pytest.mark.parametrize("source", TIES.values(), ids=TIES.keys())
def test_equal_times_are_allowed(world, source):
    assert world.read_list([source]).operation["state"] == "succeeded"


def test_the_upper_bound_is_the_clock_at_full_precision_before_flooring(world):
    world.now += timedelta(microseconds=500000)
    reading = world.read_list([timed(row(1), ended=Z(80, ".5"))])
    assert (reading.operation["at"], reading.operation["result"]["finished"]) == (T(80), T(80))


TIME_FIELDS = {
    "the creation time": lambda r, v: timed(r, created=v),
    "the initialize start": lambda r, v: timed(r, started=v),
    "the final stage end": lambda r, v: timed(r, ended=v),
    "a clone start": lambda r, v: edit(r, {"stages.2.started_on": v}),
    "a build end": lambda r, v: edit(r, {"stages.3.ended_on": v}),
    "the latest stage start": lambda r, v: edit(r, {"latest_stage.started_on": v, "stages.4.started_on": v}),
}
BAD_TIMES = {
    "text": "yesterday", "no zone": "2026-12-01T10:00:52", "a space": "2026-12-01 10:00:52Z",
    "lowercase z": "2026-12-01T10:00:52z", "month 13": "2026-13-01T10:00:52Z", "February 30": "2026-02-30T10:00:52Z",
    "hour 24": "2026-12-01T24:00:52Z", "second 60": "2026-12-01T10:00:60Z",
    "an empty fraction": "2026-12-01T10:00:52.Z", "year 1969": "1969-12-31T23:59:59Z", "a number": 1796119252, "a boolean": True,
    "a list": ["2026-12-01T10:00:52Z"], "wide digits": "２０２６-12-01T10:00:52Z", "a NUL": "2026-12-01T10:00:52Z\x00",
    "a newline": "2026-12-01T10:00:52Z\n", "empty": "",
    "a lowercase t": "2026-12-01t10:00:52Z", "an offset east of UTC": "2026-12-01T10:00:52+01:00",
    "an offset west of UTC": "2026-12-01T10:00:52-05:00", "an offset of one minute": "2026-12-01T10:00:52+00:01",
    "a negative zero offset": "2026-12-01T10:00:52-00:00", "an offset without a colon": "2026-12-01T10:00:52+0000",
    "an hour-only offset": "2026-12-01T10:00:52+00", "an offset and a Z": "2026-12-01T10:00:52+00:00Z",
    "a Z and an offset": "2026-12-01T10:00:52Z+00:00", "a fraction after the offset": "2026-12-01T10:00:52+00:00.5",
    "a comma fraction": "2026-12-01T10:00:52,5Z", "a space before the offset": "2026-12-01T10:00:52 +00:00",
    "a leading space": " 2026-12-01T10:00:52Z", "a trailing space": "2026-12-01T10:00:52Z ", "a date only": "2026-12-01",
    "a trailing newline after an offset": "2026-12-01T10:00:52+00:00\n", "a fullwidth plus in the offset": "2026-12-01T10:00:52＋00:00",
    "31 fraction digits": "2026-12-01T10:00:52." + "1" * 31 + "Z",
    "31 fraction digits and an offset": "2026-12-01T10:00:52." + "1" * 31 + "+00:00",
}


@pytest.mark.parametrize("field", TIME_FIELDS.values(), ids=TIME_FIELDS.keys())
@pytest.mark.parametrize("bad", BAD_TIMES.values(), ids=BAD_TIMES.keys())
def test_an_invalid_provider_time_is_a_malformed_body_not_a_missing_fact(world, field, bad):
    refused(world.read_list([field(row(1), bad)] + prior(3)), "hosting_body_malformed")


@pytest.mark.parametrize("missing", [DROP, None], ids=["absent", "null"])
def test_a_matching_row_without_a_creation_time_is_malformed(world, missing):
    refused(world.read_list([timed(row(1), created=missing)]), "hosting_body_malformed")


ORDER = {
    "started before created": timed(row(1), started=Z(51)),
    "started a microsecond before created": timed(row(1), created=Z(60, ".000002"), started=Z(60, ".000001")),
    "finished before started": timed(row(1), ended=Z(59)),
    "finished a nanosecond before started": timed(row(1), started=Z(70, ".000000002"), ended=Z(70, ".000000001")),
    "the latest stage ends before it starts": edit(row(1), {"latest_stage.ended_on": Z(65), "stages.4.ended_on": Z(65)}),
    "finished after the clock": timed(row(1), ended=Z(81)),
    "finished a microsecond after the clock": timed(row(1), ended=Z(80, ".000001")),
    "created after the clock": timed(row(1), created=Z(81)),
    "a stage that ends after the clock": edit(row(1), {"stages.3.ended_on": Z(85)}),
}


@pytest.mark.parametrize("source", ORDER.values(), ids=ORDER.keys())
def test_times_out_of_order_or_in_the_future_are_a_malformed_body(world, source):
    refused(world.read_list([source] + prior(3)), "hosting_body_malformed")


# --- 13. the closed stage table: one state per supported pair (point 12) ---

STAGE_STATES = {
    **{("queued", status): "queued" for status in ("idle", "active", "success")},
    **{(name, status): "running" for name in ("initialize", "clone_repo", "build") for status in ("active", "success")},
    ("deploy", "active"): "running",
    ("deploy", "success"): "succeeded",
    **{(name, status): "failed" for name in WORK for status in ("failure", "canceled")},
}
PENDING = [pair for pair, state in STAGE_STATES.items() if state in ("queued", "running")]
FAILED_TIMES = {"queued": (None, 60), "initialize": (60, 62), "clone_repo": (60, 64), "build": (60, 66), "deploy": (60, 70)}


def pair_ids(pairs) -> list:
    return ["-".join(pair) for pair in pairs]


@pytest.mark.parametrize("pair", STAGE_STATES, ids=pair_ids(STAGE_STATES))
def test_every_supported_stage_pair_maps_to_its_one_state(world, pair):
    reading = world.read_list([row(1, stage=pair)] + prior(3))
    assert (reading.reason, reading.operation["state"]) == (None, STAGE_STATES[pair])


@pytest.mark.parametrize("pair", PENDING, ids=pair_ids(PENDING))
def test_a_queued_or_running_deployment_has_no_result_and_needs_no_actor(world, pair):
    reading = world.read_list([row(1, stage=pair)], evidence=evidence_for(actor=None))
    assert reading == reader.Reading(expected(STAGE_STATES[pair]), None)


def test_a_successful_deploy_takes_each_result_field_from_its_own_source(world):
    assert world.read_list([row(1)] + prior(3)) == reader.Reading(expected("succeeded", result_of()), None)


@pytest.mark.parametrize("url", ["https://evil.example/", None, 7, ""], ids=["another site", "null", "a number", "empty"])
def test_the_target_is_the_approved_origin_never_the_pages_url(world, url):
    assert world.read_list([row(1, url=url)]).operation["result"]["target"] == ORIGIN


def test_the_deployment_and_build_are_the_short_id_never_a_cut_of_the_uuid(world):
    result = world.read_list([row(7)], evidence=evidence_for(7)).operation["result"]
    assert (result["deployment"], result["build"]) == (short(7), short(7))


@pytest.mark.parametrize("status", ["failure", "canceled"])
@pytest.mark.parametrize("name", WORK)
def test_a_failed_stage_keeps_each_known_fact_and_leaves_the_rest_unknown(world, name, status):
    began, ended = FAILED_TIMES[name]
    result = result_of(started=None if began is None else T(began), finished=T(ended))
    assert world.read_list([row(1, stage=(name, status))]).operation == expected("failed", result)


def test_a_failed_operation_without_actor_evidence_keeps_the_actor_unknown(world):
    reading = world.read_list([row(1, stage=("build", "failure"))], evidence=evidence_for(actor=None))
    assert reading.operation == expected("failed", result_of(actor=None, finished=T(66)))


def test_a_failed_operation_with_no_reported_times_leaves_both_unknown_and_fills_none(world):
    source = edit(row(1, stage=("initialize", "failure")), {"stages.1.started_on": None, "latest_stage.started_on": None,
                                                           "stages.1.ended_on": None, "latest_stage.ended_on": None})
    reading = world.read_list([source], evidence=evidence_for(actor=None))
    assert reading.operation == expected("failed", result_of(actor=None, started=None, finished=None))


UNSUPPORTED = [("initialize", "idle"), ("clone_repo", "idle"), ("build", "idle"), ("deploy", "idle"), ("queued", "skipped"),
               ("initialize", "pending"), ("deploy", "skipped"), ("deploy", "unknown"), ("preview", "success"),
               ("cleanup", "active"), ("cleanup", "failure"), ("deploy_hook", "canceled"), ("a", "b")]


def with_latest(pair: tuple) -> dict:
    if pair[0] in WORK:
        return row(1, stage=pair)
    return edit(row(1), {"latest_stage": {"name": pair[0], "status": pair[1], "started_on": Z(60), "ended_on": Z(70)}})


@pytest.mark.parametrize("pair", UNSUPPORTED, ids=pair_ids(UNSUPPORTED))
def test_a_work_stage_with_idle_or_any_other_well_formed_pair_is_unsupported(world, pair):
    refused(world.read_list([with_latest(pair)] + prior(3)), "hosting_stage_unsupported")


MISSING_FACTS = {
    "initialize start is null": {"stages.1.started_on": None},
    "initialize start is absent": {"stages.1.started_on": DROP},
    "there is no initialize entry": {"stages.1": DROP},
    "stages are empty": {"stages": []},
    "stages are absent": {"stages": DROP},
    "deploy end is null": {"latest_stage.ended_on": None, "stages.4.ended_on": None},
    "deploy end is absent": {"latest_stage.ended_on": DROP, "stages.4.ended_on": DROP},
    "no time is reported": {"stages.1.started_on": None, "latest_stage.ended_on": None, "stages.4.ended_on": None},
}


@pytest.mark.parametrize("changes", MISSING_FACTS.values(), ids=MISSING_FACTS.keys())
def test_a_successful_deploy_missing_a_result_time_is_incomplete_not_filled_in(world, changes):
    refused(world.read_list([edit(row(1), changes)] + prior(3)), "hosting_result_incomplete")


@pytest.mark.parametrize(("changes", "unknown"), [
    ({"stages.1.started_on": None}, {"started": None}), ({"stages": []}, {"started": None}),
    ({"latest_stage.ended_on": None, "stages.4.ended_on": None}, {"finished": None})], ids=["start", "no stages", "end"])
def test_a_failed_deploy_keeps_what_is_known_when_a_time_is_missing(world, changes, unknown):
    source = edit(row(1, stage=("deploy", "failure")), changes)
    assert world.read_list([source]).operation == expected("failed", result_of(**unknown))


def test_the_initialize_start_comes_from_the_latest_stage_when_the_list_leaves_it_out(world):
    source = edit(row(1, stage=("initialize", "failure")), {"stages.1.started_on": None})
    assert world.read_list([source]).operation["result"]["started"] == T(60)


def test_the_end_comes_from_the_latest_stage_when_its_own_entry_leaves_it_out(world):
    assert world.read_list([edit(row(1), {"stages.4.ended_on": None})]).operation["result"]["finished"] == T(70)


def test_stages_in_any_order_and_unknown_stage_names_are_read_by_name(world):
    extra = {"name": "cleanup", "status": "success", "started_on": Z(71), "ended_on": Z(72)}
    source = edit(row(1), {"stages": lambda stages: [extra] + stages[::-1]})
    assert world.read_list([source]).operation == expected("succeeded", result_of())


BAD_STAGES = {
    "latest stage is absent": {"latest_stage": DROP}, "latest stage is null": {"latest_stage": None},
    "latest stage is a list": {"latest_stage": []}, "latest stage is text": {"latest_stage": "deploy/success"},
    "latest stage has no name": {"latest_stage.name": DROP}, "latest stage has no status": {"latest_stage.status": DROP},
    "name is a number": {"latest_stage.name": 5}, "name is null": {"latest_stage.name": None},
    "name is empty": {"latest_stage.name": ""}, "name is uppercase": {"latest_stage.name": "Deploy"},
    "name has a space": {"latest_stage.name": "de ploy"}, "name has a NUL": {"latest_stage.name": "deploy\x00"},
    "name is multibyte": {"latest_stage.name": "déploy"}, "name is over 32 characters": {"latest_stage.name": "d" * 33},
    "status is a number": {"latest_stage.status": 1}, "status is null": {"latest_stage.status": None},
    "status is empty": {"latest_stage.status": ""}, "status is uppercase": {"latest_stage.status": "SUCCESS"},
    "status has a NUL": {"latest_stage.status": "success\x00"}, "status is multibyte": {"latest_stage.status": "succès"},
    "stages is null": {"stages": None}, "stages is an object": {"stages": {}}, "stages is text": {"stages": "none"},
    "a stage is null": {"stages.2": None}, "a stage is text": {"stages.2": "build"},
    "a stage has no name": {"stages.2.name": DROP}, "a stage has a bad name": {"stages.2.name": "Build"},
    "a stage has no status": {"stages.2.status": DROP}, "a stage has a bad status": {"stages.2.status": 3},
    "two stages share a name": {"stages.2.name": "initialize"},
    "the latest status differs from its stage": {"latest_stage.status": "active"},
    "the latest start differs from its stage": {"latest_stage.started_on": Z(61)},
    "the latest end differs from its stage": {"latest_stage.ended_on": Z(71)},
}


@pytest.mark.parametrize("changes", BAD_STAGES.values(), ids=BAD_STAGES.keys())
def test_a_malformed_or_conflicting_stage_is_a_malformed_body_not_a_missing_fact(world, changes):
    refused(world.read_list([edit(row(1), changes)] + prior(3)), "hosting_body_malformed")


def test_two_initialize_start_times_that_disagree_are_a_malformed_stage(world):
    source = edit(row(1, stage=("initialize", "success")), {"latest_stage.started_on": Z(61)})
    refused(world.read_list([source]), "hosting_body_malformed")


def test_the_stages_of_other_merges_are_never_read(world):
    junk = edit(row(2, sha(0xB1)), {"stages": [None, 5, {"name": "Deploy"}], "latest_stage": {"name": 3}})
    assert world.read_list([row(1), junk]).operation["state"] == "succeeded"


# --- 14. the actor of the effective publisher (points 11, 14) ---

ACTORS = {
    "evidence for another deployment": {"deployment": uuid(2), "actor": PUBLISHER_ACTOR},
    "the ref mover": {"deployment": uuid(1), "actor": MOVER},
    "another actor": {"deployment": uuid(1), "actor": "someone-else"},
    "the actor in another case": {"deployment": uuid(1), "actor": PUBLISHER_ACTOR.upper()},
    "the actor with a trailing space": {"deployment": uuid(1), "actor": PUBLISHER_ACTOR + " "},
    "an empty actor": {"deployment": uuid(1), "actor": ""},
    "a multibyte actor": {"deployment": uuid(1), "actor": "publisher-bøt"},
}
SPREAD = [("queued", "active"), ("build", "active"), ("build", "failure"), ("deploy", "success")]


@pytest.mark.parametrize("pair", SPREAD, ids=pair_ids(SPREAD))
@pytest.mark.parametrize("actor", ACTORS.values(), ids=ACTORS.keys())
def test_an_actor_not_bound_to_the_uuid_or_not_the_publish_grants_gives_no_record(world, pair, actor):
    refused(world.read_list([row(1, stage=pair)], evidence=evidence_for(actor=actor)), "hosting_actor_unproved")


@pytest.mark.parametrize("evidence", [evidence_for(actor=None), {k: v for k, v in evidence_for().items() if k != "actor"}],
                         ids=["a null part", "a missing part"])
def test_a_successful_deploy_without_actor_evidence_is_unproved(world, evidence):
    refused(world.read_list([row(1)] + prior(3), evidence=evidence), "hosting_actor_unproved")


def test_actor_evidence_that_is_not_text_is_an_unbound_input_before_any_io(world):
    refused(world.read(evidence=evidence_for(actor={"deployment": uuid(1), "actor": 7})), "hosting_input_unbound")
    world.assert_untouched()


def test_the_actor_is_compared_with_the_entrys_publish_grant_whatever_it_names(world):
    entry = edit(entry_for(), {"authority.publish.actor": "other-publisher"})
    reading = world.read_list([row(1)], entry=entry, evidence=evidence_for(actor={"deployment": uuid(1), "actor": "other-publisher"}))
    assert reading.operation["result"]["actor"] == "other-publisher"
    refused(world.read_list([row(1)], entry=entry), "hosting_actor_unproved")


# --- 15. the first applicable failure in read order wins (point 14) ---

PRECEDENCE = {
    "a malformed row before the branch": (edit(row(1, branch="main"), {"created_on": "yesterday"}), DEFAULT, "hosting_body_malformed"),
    "the branch before the binding": (row(1, branch="main"), evidence_for(binding=None), "hosting_trigger_unproved"),
    "the binding before the stage": (row(1, stage=("deploy", "skipped")), evidence_for(binding=None), "hosting_attempt_unproved"),
    "the stage before the actor": (row(1, stage=("deploy", "skipped")), evidence_for(actor=None), "hosting_stage_unsupported"),
    "the actor before the result": (edit(row(1), {"stages.1.started_on": None}), evidence_for(actor=None), "hosting_actor_unproved"),
}


@pytest.mark.parametrize(("source", "evidence", "reason"), PRECEDENCE.values(), ids=PRECEDENCE.keys())
def test_when_two_failures_apply_the_earlier_one_in_read_order_is_returned(world, source, evidence, reason):
    refused(world.read_list([source] + prior(3), evidence=evidence), reason)


def test_two_deployments_of_the_merge_are_called_ambiguous_before_a_malformed_candidate_is_parsed(world):
    refused(world.read_list([row(1), edit(row(2), {"created_on": "yesterday"})] + prior(3)), "hosting_deployment_ambiguous")


# --- 16. secrets: the token and the provider's text never leave the reader (points 7, 23, 26) ---

SECRET = "response-secret-ZXCV0987qwerty"
REASONS = frozenset({
    "hosting_input_unbound", "hosting_account_unconfigured", "hosting_account_invalid", "hosting_scope_unproved",
    "hosting_token_missing", "hosting_token_unreadable", "hosting_token_malformed", "hosting_timeout", "hosting_read_error",
    "hosting_rate_limited", "hosting_auth_refused", "hosting_http_error", "hosting_body_malformed", "hosting_list_incomplete",
    "hosting_deployment_ambiguous", "hosting_trigger_unproved", "hosting_attempt_unproved", "hosting_stage_unsupported",
    "hosting_actor_unproved", "hosting_result_incomplete"})


def echo(label: str, nul: bool = True) -> str:
    """Text that carries both secrets, multibyte characters and (unless asked not to) a NUL."""
    return f"{label} {TOKEN} {SECRET} naïve 日本語" + (" \x00 end" if nul else " end")


def planted(n: int = 1, commit: str = MERGE, **over: object) -> dict:
    """A row whose free-text fields, and fields the reader never reads, all echo the secrets."""
    return edit(row(n, commit, **over), {
        "deployment_trigger.metadata.commit_message": echo("message"), "url": echo("url"), "project_id": echo("project"),
        "env_vars": {"TOKEN": {"value": echo("variable")}}, "aliases": [echo("alias")]})


def scripted(*replies: Reply):
    def run(world):
        world.wire.queue(*replies)
        return world.read()
    return run


def raising(error_type: type, at: str, *args: object):
    def run(world):
        world.wire.queue(Reply(error=error_type(*args), at=at))
        return world.read()
    return run


def failing_seam(name: str, error_type: type, *args: object):
    def run(world):
        def boom(*unused: object) -> None:
            raise error_type(*args)

        world.monkeypatch.setattr(reader, name, boom)
        return world.read()
    return run


def refusing_row(**changes: object):
    return scripted(ok(body_of([edit(row(1), changes)])))


LEAKS = {
    "a success with planted provider text": lambda w: w.read_list([planted()] + prior(3)),
    "a failed deploy with planted provider text": lambda w: w.read_list([planted(stage=("build", "failure"))]),
    "an absence with planted text in other merges' rows": lambda w: w.read_list([planted(2, sha(0xB5))] + prior(3)),
    "a refusal in a 200 envelope": scripted(ok({"success": False, "errors": [{"code": 10000, "message": echo("refusal")}], "result": None})),
    "an authentication refusal": scripted(Reply(http_bytes(echo("body").encode(), 401, echo("reason", False),
                                                           (f"WWW-Authenticate: Bearer {TOKEN}", f"Set-Cookie: s={SECRET}")))),
    "a server error": scripted(Reply(http_bytes(echo("body").encode(), 500, echo("reason", False), (f"X-Echo: {echo('h', False)}",)))),
    "a rate limit": scripted(Reply(http_bytes(echo("body").encode(), 429, "Too Many", (f"Retry-After: {SECRET}",)))),
    "a redirect to a URL holding the token": scripted(Reply(http_bytes(b"", 302, "Found", (f"Location: https://x.example/?t={TOKEN}",)))),
    "a body that is not JSON": scripted(Reply(http_bytes(echo("garbage").encode()))),
    "a body that is not UTF-8": scripted(Reply(http_bytes(TOKEN.encode() + b"\xff\xfe" + SECRET.encode()))),
    "a body that is JSON but not the list": scripted(ok({"echo": echo("json")})),
    "an envelope whose errors echo": scripted(ok({"success": True, "errors": [{"message": echo("e")}], "result": []})),
    "an identity that echoes": refusing_row(id=echo("id")),
    "an environment that echoes": refusing_row(environment=echo("environment")),
    "a project that echoes": refusing_row(project_name=echo("project")),
    "a hash that echoes": refusing_row(**{"deployment_trigger.metadata.commit_hash": echo("hash")}),
    "a time that echoes": refusing_row(created_on=echo("time")),
    "a stage that echoes": refusing_row(**{"latest_stage": {"name": echo("stage"), "status": echo("status")}}),
    "a branch that echoes": refusing_row(**{"deployment_trigger.metadata.branch": echo("branch")}),
    "a trigger type that echoes": refusing_row(**{"deployment_trigger.type": echo("type")}),
    "a close that fails and echoes": scripted(Reply(http_bytes(body_of(prior(3))), close_error=OSError(5, echo("close")))),
    "a close timeout that echoes": scripted(Reply(http_bytes(body_of(prior(3))), close_error=TimeoutError(echo("close")))),
    "a close that fails after a failed read and echoes": scripted(Reply(error=ConnectionResetError(104, echo("reset")),
                                                                      close_error=OSError(5, echo("close")))),
    "a close that fails after a refusal and echoes": scripted(Reply(http_bytes(echo("body").encode(), 401, echo("reason", False)),
                                                                   close_error=OSError(5, echo("close")))),
    "an OS error that echoes": raising(OSError, "connect", echo("os")),
    "a timeout that echoes": raising(TimeoutError, "read", echo("timeout")),
    "a TLS error that echoes": raising(ssl.SSLError, "connect", 1, echo("tls")),
    "a reset that echoes": raising(ConnectionResetError, "read", 104, echo("reset")),
    "a broken pipe that echoes": raising(BrokenPipeError, "send", 32, echo("pipe")),
    "a name failure that echoes": raising(socket.gaierror, "connect", -2, echo("name")),
    "a bad status line that echoes": raising(http.client.BadStatusLine, "read", echo("status")),
    "a short read that echoes": raising(http.client.IncompleteRead, "read", echo("partial").encode(), 10),
    "an unexpected error at connect that echoes": raising(RuntimeError, "connect", echo("odd")),
    "an unexpected error at send that echoes": raising(ValueError, "send", echo("odd")),
    "an unexpected error at read that echoes": raising(UnicodeError, "read", echo("odd")),
    "a token that cannot be opened and echoes": failing_seam("_open_token", PermissionError, 13, echo("open")),
    "a token that cannot be read and echoes": failing_seam("_read_token", OSError, 5, echo("read")),
    "an account setting that echoes": lambda w: (w.monkeypatch.setenv(ACCOUNT_VAR, echo("account", False)), w.read())[1],
}
Leak = pytest.mark.parametrize("scenario", LEAKS.values(), ids=LEAKS.keys())


@Leak
def test_neither_the_token_nor_provider_text_leaves_the_reader(world, capsys, scenario):
    reading = scenario(world)
    printed = capsys.readouterr()
    text = "\n".join([repr(reading), log_text(world.caplog), printed.out, printed.err, repr(world.commands)])
    parts = [secret[i:i + 12] for secret in (TOKEN, SECRET) for i in range(len(secret) - 11)]
    assert [part for part in parts if part in text] == []
    assert all(TOKEN not in value and SECRET not in value for name, value in os.environ.items() if name != ACCOUNT_VAR)
    assert world.commands == []


@Leak
def test_every_scenario_ends_in_a_record_or_one_fixed_reason_and_never_an_exception(world, scenario):
    reading = scenario(world)
    assert isinstance(reading, reader.Reading)
    assert (reading.operation is None) == (reading.reason in REASONS)
    assert world.wire.closed == len(world.wire.sockets)


@Leak
def test_the_token_is_only_ever_in_the_authorization_header(world, scenario):
    scenario(world)
    for request in filter(None, world.wire.requests):
        assert request.count(TOKEN.encode()) == 1 and request.partition(b"\r\n\r\n")[2] == b""
        assert request.split(b"\r\n")[0].decode().startswith("GET /client/v4/accounts/")
        assert f"Authorization: Bearer {TOKEN}".encode() in request.split(b"\r\n")


def test_provider_text_is_not_copied_into_the_record(world):
    assert world.read_list([planted()] + prior(3)).operation == expected("succeeded", result_of())
    assert world.read_list([planted(stage=("build", "failure"))]).operation == expected("failed", result_of(finished=T(66)))


def tree(root) -> dict:
    return {str(path.relative_to(root)): path.read_bytes() if path.is_file() else None for path in sorted(root.rglob("*"))}


@pytest.mark.parametrize("pages", [prior(2), [row(1)] + prior(2)], ids=["an absence", "a success"])
def test_a_read_writes_no_file_changes_no_environment_and_sends_only_gets(world, pages):
    files, environment = tree(world.root), dict(os.environ)
    world.read_list(pages)
    assert (tree(world.root), dict(os.environ)) == (files, environment)
    assert world.wire.writes == 0


VALID_PAGE = json.dumps(body_of(prior(2))).encode()
NUMBERS = {
    "NaN": json.dumps({**body_of(prior(2)), "extra": float("nan")}).encode(),
    "Infinity": json.dumps({**body_of(prior(2)), "extra": float("inf")}).encode(),
    "minus Infinity": json.dumps({**body_of(prior(2)), "extra": float("-inf")}).encode(),
    "an integer of 5000 digits": VALID_PAGE[:-1] + b', "extra": ' + b"9" * 5000 + b"}",
}


@pytest.fixture
def digit_limit():
    old = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(4300)
    yield
    sys.set_int_max_str_digits(old)


@pytest.mark.parametrize("body", NUMBERS.values(), ids=NUMBERS.keys())
def test_numbers_that_json_does_not_carry_are_a_malformed_body_not_a_crash(world, digit_limit, body):
    world.wire.queue(Reply(http_bytes(body)))
    refused(world.read(), "hosting_body_malformed")


# --- 17. the emitted record through the real receipt checker: builders copied from the pinned receipt tests (point 13) ---

NOW = 75  # the stage's own rechecks: after the intent at 45 and before the reads at 80
BASE, HEAD, TREE = sha(0xBA5E), sha(0xA11CE), sha(0x7EE)
PAGES = ("/", "/how-it-works/", "/what-you-decide/", "/contact/", "/privacy/")
FORMS = ("desktop", "mobile")
CATEGORIES = ("performance", "accessibility", "best-practices", "seo")
LABELS = [(page, form) for page in PAGES for form in FORMS]


def served_record(n: int, *, head: str = MERGE, deployment: str = short(1), build: str = short(1)) -> dict:
    return {**obs(n, "public-readback"), "origin": ORIGIN, "heads": [head], "deployment": deployment, "build": build}


def live_record(n: int, head: str = MERGE) -> dict:
    return {**obs(n, "ref-readback"), "repository": REPO, "ref": LIVE_REF, "head": head}


def main_record(n: int = 80, head: str = MERGE) -> dict:
    return {**obs(n, "hosting"), "repository": REPO, "ref": MAIN_REF, "head": head,
            "quality": {"name": "quality", "head": head, "conclusion": "success"}}


def lighthouse_report(page: str, form: str, n: int) -> bytes:
    body = {"lighthouseVersion": "12.2.0", "userAgent": "Chrome/126.0", "fetchTime": T(n), "requestedUrl": ORIGIN + page,
            "finalUrl": ORIGIN + page, "configSettings": {"formFactor": form},
            "categories": {name: {"id": name, "score": 1} for name in CATEGORIES},
            "disposableDeployment": {"deployment": short(1), "build": short(1), "head": MERGE}}
    return json.dumps(body, sort_keys=True).encode()


def row_record(page: str, form: str, n: int) -> dict:
    raw = lighthouse_report(page, form, n)
    parsed = json.loads(raw)
    return {**obs(n, "lighthouse"), "page": page, "form_factor": form, "measured": form, "outcome": "success",
            "requested_url": parsed["requestedUrl"], "final_url": parsed["finalUrl"], "status": 200, "head": MERGE,
            "deployment": short(1), "build": short(1), "lighthouse": parsed["lighthouseVersion"], "browser": parsed["userAgent"],
            "report": hashlib.sha256(raw).hexdigest(), "report_missing": None, "content": {"identity": page, "state": "match"},
            "scores": {name: 1 for name in CATEGORIES}}


def audit_record(first: int = 85) -> dict:
    """before at first, window first+5..first+15, ten rows inside it, after at first+25."""
    return {"before": served_record(first), "after": served_record(first + 25), "live": live_record(first + 25),
            "batch": {"lighthouse": "12.2.0", "browser": "Chrome/126.0", "start": T(first + 5), "end": T(first + 15)},
            "pages": [row_record(page, form, first + 6 + i) for i, (page, form) in enumerate(LABELS)]}


def review_record() -> dict:
    return {**obs(10, "delivery-fence"),
            "delivery": {"reference": "delivery-7", "repository": REPO, "pull_request": 17, "base_branch": "main",
                         "reviewed_base": BASE, "reviewed_tree": TREE, "head": HEAD},
            "implementer": "implementer-bot",
            "check": {"reference": "check-run-1", "name": "quality", "head": HEAD, "conclusion": "success"},
            "verdicts": [{"reference": "verdict-1", "lens": "correctness", "reviewer": "reviewer-a", "head": HEAD, "verdict": "approve"},
                         {"reference": "verdict-2", "lens": "safety", "reviewer": "reviewer-b", "head": HEAD, "verdict": "approve"}]}


def merge_record() -> dict:
    return {**obs(20, "hosting"), "kind": "merge_commit", "merge": MERGE, "parents": [BASE, HEAD], "tree": TREE, "actor": "merger",
            "readback": {"repository": REPO, "pull_request": 17, "merged": True, "head": HEAD, "merge_commit": MERGE, "base_branch": "main"}}


def approval_record() -> dict:
    return {**obs(30, "owner-approval"), "decision": "approval-42", "version": "v1", "actor": MOVER, "authenticated": True,
            "merge": MERGE, "expected_live": OLD_LIVE, "expected_served": OLD_SERVED, "origin": ORIGIN, "operation": OPERATION,
            "trigger": "branch", "actions": ["move_live", "publish"]}


def delivery_approval_record() -> dict:
    return {**obs(10, "delivery-approval"), "reference": "delivery-7", "repository": REPO, "pull_request": 17, "base_branch": "main",
            "reviewed_base": BASE, "reviewed_tree": TREE, "head": HEAD, "check": "check-run-1", "verdicts": ["verdict-1", "verdict-2"]}


def receipt_publisher(n: int = NOW) -> dict:
    """The receipt keeps the caller's publisher record without the three fields only this reader needs."""
    return {name: value for name, value in publisher_for(n).items() if name not in ("project", "repository", "ref")}


def blank(request: str) -> dict:
    names = ("approval", "review", "delivery_approval", "merge", "permission", "publish_permission", "fast_forward", "publisher",
             "move", "main", "live", "served", "operation", "audit")
    return {"version": 6, "request": request, "target": dict(TARGET), "attempt": {"key": KEY, "merge": MERGE}, "log": [],
            **{name: None for name in names}}


def receipt_of(stage: str, operation: object) -> dict:
    """The branch attempt at 'intent' (live not moved), 'moved' (live moved, nothing served yet), 'published' or 'verified'."""
    moved, published = stage != "intent", stage in ("published", "verified")
    receipt = blank("reconcile")
    receipt.update(
        approval=approval_record(), review=review_record(), merge=merge_record(), delivery_approval=delivery_approval_record(),
        publisher=receipt_publisher(), main=main_record(), live=live_record(80, MERGE if moved else OLD_LIVE),
        served=served_record(80) if published else served_record(80, head=OLD_SERVED, deployment="deploy-0", build="build-0"),
        log=[entry_for(issued=["move_live"] if moved else [], move=move_entry() if moved else None)], operation=operation)
    if stage == "intent":
        receipt.update(permission=permission_record(n=NOW), fast_forward={**obs(NOW, "git"), "old": OLD_LIVE, "new": MERGE, "ancestor": True})
    if stage in ("intent", "moved"):
        receipt["publish_permission"] = permission_record("publish", n=NOW)
    if stage == "verified":
        receipt["audit"] = audit_record()
    return receipt


def stored_proof() -> dict:
    """The proof the checker itself gives a verified attempt whose publication is deployment short(1) from 60 to 70."""
    decision = checker.decide(receipt_of("verified", expected("succeeded", result_of())), TARGET)
    assert decision.code == "verified", decision
    return decision.proof


def verified_entry() -> dict:
    return entry_for(state="verified", proof=stored_proof())


def repeat_of(operation: object, at: int = 200) -> dict:
    """A verified attempt read again: the stored proof is the checker's own, the fresh reads follow it."""
    receipt = blank("repeat")
    receipt.update(log=[verified_entry()], main=main_record(at), live=live_record(at), served=served_record(at), operation=operation)
    return receipt


def stopped(decision, code: str, step: str | None = None) -> None:
    assert not decision.allowed, decision
    assert decision.code == code, (decision.code, decision.detail)
    assert decision.proof is None
    if step is not None:
        assert decision.evidence["step"] == step, decision.evidence


def allowed(decision, code: str, action: str = "none") -> None:
    assert decision.allowed, (decision.code, decision.detail, decision.evidence)
    assert (decision.code, decision.action) == (code, action)


# --- 18. the emitted record in each state, through the real decide() (point 24) ---

NEWER, STALE = sha(0xF00D), sha(0xDEAD)


def moment(n: int) -> datetime:
    return datetime(2026, 12, 1, 10, 0, 0, tzinfo=timezone.utc) + timedelta(seconds=n)


def emitted(world, rows: list, at: int = 80, **kwargs: object):
    """What the reader says about a fixture list when its read completes at second `at`."""
    world.now = moment(at)
    return world.read_list(rows, **kwargs)


def checked(stage: str, reading, changes: dict | None = None):
    """The real checker's decision on the attempt at `stage` holding the reader's record, or its empty slot."""
    return checker.decide(edit(receipt_of(stage, reading.operation), changes or {}), TARGET)


def without_token(world):
    world.token_file.unlink()
    return world.read()


def unconfigured(world):
    world.monkeypatch.delenv(ACCOUNT_VAR)
    return world.read()


FAILED_READS = {
    "an account that is not configured": unconfigured,
    "a missing token file": without_token,
    "a timeout": raising(TimeoutError, "read", "slow"),
    "a refused token": scripted(Reply(http_bytes(b"{}", 403, "Forbidden"))),
    "an incomplete list": scripted(ok(body_of(prior(10), 1, 30))),
    "two deployments of the merge": lambda w: w.read_list([row(1), row(2)]),
    "a deployment the move does not bind": lambda w: w.read_list([row(1)] + prior(3), evidence=evidence_for(binding=None)),
    "a stage pair the table does not know": lambda w: w.read_list([row(1, stage=("deploy", "idle"))]),
}
PENDING_LISTS = {
    "absent": lambda: prior(3),
    "queued": lambda: [row(1, stage=("queued", "active"))] + prior(3),
    "running": lambda: [row(1, stage=("build", "active"))] + prior(3),
}
SERVED_CONFLICTS = {
    "an unrelated head": [NEWER], "an old head": [STALE], "the baseline mixed with an unrelated head": [OLD_SERVED, NEWER],
    "the merge mixed with an unrelated head": [MERGE, NEWER], "the baseline mixed with the merge": [OLD_SERVED, MERGE],
}


@pytest.mark.parametrize("count", [0, 30, 100], ids=["an empty list", "two pages", "the page cap"])
def test_a_complete_absence_before_the_move_lets_the_move_proceed(world, count):
    reading = emitted(world, prior(count), entry=entry_for(issued=[], move=None), evidence=None)
    assert reading == reader.Reading(expected("absent"), None)
    allowed(checked("intent", reading), "move_live_eligible", "move_live")


@pytest.mark.parametrize("stage", ["intent", "moved", "published", "verified"])
@pytest.mark.parametrize("failure", FAILED_READS.values(), ids=FAILED_READS.keys())
def test_a_failed_read_leaves_the_slot_empty_and_the_checker_stops_on_the_missing_operation(world, failure, stage):
    reading = failure(world)
    assert reading.operation is None and reading.reason in REASONS
    decision = checked(stage, reading)
    stopped(decision, "stopped_missing_authority_or_proof", "operation")
    assert decision.evidence["missing"] == ["operation"]


@pytest.mark.parametrize("failure", FAILED_READS.values(), ids=FAILED_READS.keys())
def test_a_failed_fresh_read_stops_a_repeat_and_the_stored_proof_does_not_stand_in_for_it(world, failure):
    world.entry, world.now = verified_entry(), moment(200)
    reading = failure(world)
    assert reading.operation is None and reading.reason in REASONS
    decision = checker.decide(repeat_of(reading.operation), TARGET)
    stopped(decision, "stopped_missing_authority_or_proof", "operation")
    assert decision.evidence["missing"] == ["operation"]


@pytest.mark.parametrize("heads", [[OLD_SERVED], [MERGE]], ids=["the approved old head", "the merge"])
@pytest.mark.parametrize("state", PENDING_LISTS)
def test_after_the_move_an_absent_queued_or_running_operation_awaits_publication(world, state, heads):
    reading = emitted(world, PENDING_LISTS[state]())
    assert reading.operation["state"] == state and reading.operation["result"] is None
    allowed(checked("moved", reading, {"served.heads": heads}), "await_publication", "observe_publication")


@pytest.mark.parametrize("heads", SERVED_CONFLICTS.values(), ids=SERVED_CONFLICTS.keys())
@pytest.mark.parametrize("state", PENDING_LISTS)
def test_a_pending_publication_stops_on_mixed_or_unrelated_served_heads(world, state, heads):
    decision = checked("moved", emitted(world, PENDING_LISTS[state]()), {"served.heads": heads})
    stopped(decision, "stopped_stale_head", "served")
    assert decision.evidence["observed"]["served"] == heads


def reported(result: dict) -> dict:
    return {name: "unknown" if value is None else value for name, value in result.items()}


FAILED = {
    "a build that failed": ([row(1, stage=("build", "failure"))], evidence_for(1), result_of(finished=T(66))),
    "a build that failed with no actor evidence": ([row(1, stage=("build", "failure"))], evidence_for(1, actor=None),
                                                  result_of(actor=None, finished=T(66))),
    "a queue that failed before any work": ([row(1, stage=("queued", "failure"))], evidence_for(1), result_of(started=None, finished=T(60))),
    "an initialization that was canceled": ([row(1, stage=("initialize", "canceled"))], evidence_for(1), result_of(finished=T(62))),
    "a deploy that failed": ([row(1, stage=("deploy", "failure"))], evidence_for(1), result_of()),
}


@pytest.mark.parametrize("stage", ["moved", "published"])
@pytest.mark.parametrize("case", FAILED)
def test_a_bound_failed_operation_stops_publication_and_keeps_every_known_fact(world, case, stage):
    rows, evidence, result = FAILED[case]
    reading = emitted(world, rows + prior(2), evidence=evidence)
    assert reading.operation == expected("failed", result)
    decision = checked(stage, reading)
    stopped(decision, "stopped_publication", "publication")
    facts = decision.evidence["provider_reported"]
    assert facts["state"] == "failed" and {name: facts[name] for name in result} == reported(result)
    assert (decision.evidence["deployment"], decision.evidence["build"]) == (short(1), short(1))


def test_a_complete_success_awaits_the_page_results(world):
    reading = emitted(world, [row(1)] + prior(3))
    assert reading.operation == expected("succeeded", result_of())
    allowed(checked("published", reading), "await_page_results", "run_page_checks")


SERVED_IDENTITY = {"another deployment": {"served.deployment": short(2)}, "another build": {"served.build": short(2)},
                   "another deployment and build": {"served.deployment": short(2), "served.build": short(2)}}
OTHER_HEADS = {**SERVED_CONFLICTS, "the old head alone": [OLD_SERVED]}


@pytest.mark.parametrize("changes", SERVED_IDENTITY.values(), ids=SERVED_IDENTITY.keys())
def test_a_served_deployment_or_build_other_than_the_reported_one_stops_the_readback(world, changes):
    decision = checked("published", emitted(world, [row(1)] + prior(3)), changes)
    stopped(decision, "stopped_publication", "readback")
    assert (decision.evidence["deployment"], decision.evidence["build"]) == (short(1), short(1))
    served = decision.evidence["served_readback"]
    assert (served["deployment"], served["build"]) == (changes.get("served.deployment", short(1)), changes.get("served.build", short(1)))


@pytest.mark.parametrize("heads", OTHER_HEADS.values(), ids=OTHER_HEADS.keys())
def test_after_success_only_the_merge_alone_is_an_acceptable_served_head(world, heads):
    stopped(checked("published", emitted(world, [row(1)] + prior(3)), {"served.heads": heads}), "stopped_publication", "readback")


def test_a_deployment_the_public_marker_does_not_show_stops_the_readback(world):
    reading = emitted(world, [row(2)] + prior(3), evidence=evidence_for(2))
    assert reading.operation["result"]["deployment"] == short(2)
    stopped(checked("published", reading), "stopped_publication", "readback")


def test_a_verified_attempt_gives_the_checkers_proof_with_the_readers_facts(world):
    decision = checked("verified", emitted(world, [row(1)] + prior(3)))
    allowed(decision, "verified", "store_proof")
    proof = decision.proof
    assert (proof["deployment"], proof["build"], proof["actor"], proof["operation"], proof["target"]) == (
        short(1), short(1), PUBLISHER_ACTOR, OPERATION, ORIGIN)
    assert (proof["started_at"], proof["published_at"]) == (T(60), T(70))
    assert proof["scope"] == {"account": ACCOUNT, "environment": ENVIRONMENT} and len(proof["rows"]) == 10


def test_without_the_operation_every_audit_row_stays_unverified(world):
    decision = checked("verified", raising(TimeoutError, "read", "slow")(world))
    stopped(decision, "stopped_missing_authority_or_proof", "operation")
    assert [row_["pass"] for row_ in decision.evidence["rows"]] == [False] * 10
    assert decision.evidence["verification"] == {"state": "unverified", "unknown": ["publisher"]}


def test_a_deployment_the_audit_did_not_run_against_leaves_every_row_unverified(world):
    decision = checked("verified", emitted(world, [row(2)] + prior(3), evidence=evidence_for(2)))
    stopped(decision, "stopped_publication", "readback")
    assert [row_["pass"] for row_ in decision.evidence["rows"]] == [False] * 10


AUDITED = {**PENDING_LISTS, "failed": lambda: [row(1, stage=("build", "failure"))] + prior(3)}


@pytest.mark.parametrize("state", AUDITED)
def test_page_results_cannot_exist_before_the_reader_reports_a_success(world, state):
    reading = emitted(world, AUDITED[state]())
    assert reading.operation["state"] == state
    stopped(checked("verified", reading), "refused_ordering", "audit")


# The read follows the intent and the ref change; a branch attempt's read may precede the confirmation of the move.
@pytest.mark.parametrize("at", [48, 49, 50, 80])
def test_a_branch_read_at_or_after_the_ref_change_is_accepted_even_before_the_move_confirmation(world, at):
    reading = emitted(world, prior(3), at=at)
    assert reading.operation["at"] == T(at)
    allowed(checked("moved", reading), "await_publication", "observe_publication")


@pytest.mark.parametrize("at", [44, 47])
def test_a_read_before_the_ref_change_is_out_of_order(world, at):
    stopped(checked("moved", emitted(world, prior(3), at=at)), "refused_ordering", "timestamps")


@pytest.mark.parametrize("at,code", [(44, "refused_ordering"), (45, "move_live_eligible"), (75, "move_live_eligible")])
def test_a_pre_move_read_must_follow_the_intent(world, at, code):
    reading = emitted(world, prior(3), at=at, entry=entry_for(issued=[], move=None), evidence=None)
    assert checked("intent", reading).code == code


def test_a_deployment_created_at_the_ref_change_and_read_before_the_confirmation_is_accepted(world):
    reading = emitted(world, [row(1, created=48, stage=("queued", "active"))] + prior(2), at=49)
    assert reading.operation["state"] == "queued"
    allowed(checked("moved", reading), "await_publication", "observe_publication")


def test_a_success_read_at_the_moment_it_finished_is_accepted(world):
    reading = emitted(world, [row(1)] + prior(3), at=70)
    assert reading.operation["at"] == T(70)
    allowed(checked("published", reading), "await_page_results", "run_page_checks")


@pytest.mark.parametrize("at", [84, 90, 100, 120])
def test_a_read_outside_the_page_runs_can_verify(world, at):
    allowed(checked("verified", emitted(world, [row(1)] + prior(3), at=at)), "verified", "store_proof")


@pytest.mark.parametrize("at", [91, 95, 99])
def test_a_read_while_the_page_runs_are_in_progress_is_out_of_order(world, at):
    stopped(checked("verified", emitted(world, [row(1)] + prior(3), at=at)), "refused_ordering", "timestamps")


# --- 19. a repeat: the stored proof is history, the fresh read decides (point 24) ---

CHANGED = {
    "another start time": ([row(1, started=61)], None),
    "another finish time": ([row(1, finished=71)], None),
    "another deployment": ([row(2)], evidence_for(2)),
}
NO_LONGER = {**PENDING_LISTS, "failed": lambda: [row(1, stage=("build", "failure"))] + prior(3)}


def repeated(world, rows: list, at: int = 200, **kwargs: object):
    world.entry = verified_entry()
    return emitted(world, rows, at=at, **kwargs)


def test_a_fresh_read_of_the_same_operation_repeats_as_already_verified(world):
    reading = repeated(world, [row(1)] + prior(3))
    assert reading.operation == expected("succeeded", result_of(), at=200)
    decision = checker.decide(repeat_of(reading.operation), TARGET)
    allowed(decision, "already_verified")
    assert decision.proof == stored_proof()


@pytest.mark.parametrize("at", [111, 150])
def test_a_read_newer_than_the_stored_verification_can_repeat(world, at):
    reading = repeated(world, [row(1)] + prior(3), at=at)
    allowed(checker.decide(repeat_of(reading.operation), TARGET), "already_verified")


@pytest.mark.parametrize("at", [105, 110])
def test_a_read_not_newer_than_the_stored_verification_cannot_repeat(world, at):
    reading = repeated(world, [row(1)] + prior(3), at=at)
    decision = checker.decide(repeat_of(reading.operation), TARGET)
    stopped(decision, "stopped_missing_authority_or_proof", "operation")
    assert decision.evidence["missing"] == ["operation"]


@pytest.mark.parametrize("case", CHANGED)
def test_a_changed_identity_or_publication_time_cannot_repeat_the_stored_proof(world, case):
    rows, evidence = CHANGED[case]
    reading = repeated(world, rows + prior(3), evidence=evidence_for() if evidence is None else evidence)
    assert reading.operation is not None and reading.operation["state"] == "succeeded"
    stopped(checker.decide(repeat_of(reading.operation), TARGET), "stopped_publication", "result")


@pytest.mark.parametrize("state", NO_LONGER)
def test_an_operation_that_no_longer_succeeded_cannot_repeat_the_stored_proof(world, state):
    reading = repeated(world, NO_LONGER[state]())
    stopped(checker.decide(repeat_of(reading.operation), TARGET), "stopped_publication", "publication")


# --- 20. an earlier record is history: it never fills in or replaces a fresh read (points 16, 28) ---


def test_a_stored_proof_never_fills_in_a_fresh_read(world):
    assert repeated(world, prior(3)).operation == expected("absent", at=200)
    changed = emitted(world, [row(1, started=61, finished=71)] + prior(3), at=200)
    assert changed.operation == expected("succeeded", result_of(started=T(61), finished=T(71)), at=200)


@pytest.mark.parametrize("reason,evidence", [("hosting_actor_unproved", evidence_for(actor=None)),
                                              ("hosting_attempt_unproved", evidence_for(binding=None)),
                                              ("hosting_trigger_unproved", evidence_for(trigger=None))],
                         ids=["the stored actor", "the stored move", "the stored trigger"])
def test_a_stored_fact_does_not_stand_in_for_missing_evidence_of_the_fresh_read(world, reason, evidence):
    refused(repeated(world, [row(1)] + prior(3), evidence=evidence), reason)


# --- 21. the constants copied from the receipt checker and the ledger (point 4) ---


def test_the_constants_the_reader_copies_agree_with_the_checker_and_the_ledger():
    assert reader.WEBSITE_REPOSITORY == ledger.WEBSITE_REPOSITORY == REPO
    assert reader.PRODUCTION_ORIGIN == ledger.PRODUCTION_ORIGIN == checker.PRODUCTION_ORIGIN == ORIGIN
    assert reader.LIVE_REF == checker.LIVE_REF == LIVE_REF
    assert reader.VERSION == checker.VERSION == ledger.RECEIPT_VERSION == 6


# --- 22. a missing short ID leaves only the label unknown: selection is the full UUID, scope and hash (finding F4; points 9, 11, 12) ---

MISSING = {"absent": DROP, "null": None}
FAILED_PAIRS = [pair for pair, state in STAGE_STATES.items() if state == "failed"]


def unlabeled(source: dict, missing: object = DROP) -> dict:
    """The row with its short ID left out, or null, or replaced by the given value."""
    return edit(source, {"short_id": missing})


def failed_without_label(pair: tuple) -> dict:
    began, ended = FAILED_TIMES[pair[0]]
    return expected("failed", result_of(deployment=None, build=None, started=None if began is None else T(began), finished=T(ended)))


@pytest.mark.parametrize("missing", MISSING.values(), ids=MISSING.keys())
@pytest.mark.parametrize("pair", FAILED_PAIRS, ids=pair_ids(FAILED_PAIRS))
def test_a_missing_short_id_keeps_the_bound_failed_result_with_deployment_and_build_unknown(world, pair, missing):
    reading = world.read_list([unlabeled(row(1, stage=pair), missing)] + prior(3))
    assert reading == reader.Reading(failed_without_label(pair), None)


def test_a_failed_match_that_reports_only_its_identity_keeps_exactly_the_bound_facts(world):
    nothing = {"short_id": DROP, "stages.1.started_on": None, "latest_stage.started_on": None,
               "stages.1.ended_on": None, "latest_stage.ended_on": None}
    reading = world.read_list([edit(row(1, stage=("initialize", "failure")), nothing)], evidence=evidence_for(actor=None))
    assert reading.operation == expected("failed", result_of(deployment=None, build=None, actor=None, started=None, finished=None))


@pytest.mark.parametrize("missing", MISSING.values(), ids=MISSING.keys())
def test_a_missing_short_id_on_a_success_is_an_incomplete_result_and_nothing_fills_it_in(world, missing):
    refused(world.read_list([unlabeled(row(1), missing)] + prior(3)), "hosting_result_incomplete")
    refused(world.read_list([unlabeled(row(1), missing)], evidence=evidence_for(actor=None)), "hosting_actor_unproved")


@pytest.mark.parametrize("missing", MISSING.values(), ids=MISSING.keys())
@pytest.mark.parametrize("pair", PENDING, ids=pair_ids(PENDING))
def test_a_missing_short_id_on_a_queued_or_running_deployment_still_gives_the_state_and_no_result(world, pair, missing):
    reading = world.read_list([unlabeled(row(1, stage=pair), missing)] + prior(3))
    assert reading == reader.Reading(expected(STAGE_STATES[pair]), None)


@pytest.mark.parametrize("where", WHERE.values(), ids=WHERE.keys())
@pytest.mark.parametrize("missing", MISSING.values(), ids=MISSING.keys())
def test_an_unmatched_row_without_a_short_id_does_not_void_a_complete_list(world, where, missing):
    world.wire.queue(*served(*edit(listing(prior(30)), {f"{where}.short_id": missing})))
    assert world.read() == reader.Reading(expected("absent"), None)


def test_rows_that_lack_a_short_id_do_not_collide_with_each_other_or_with_the_match(world):
    others = [unlabeled(row(2, sha(0xB6))), unlabeled(row(3, sha(0xB7)), None)]
    assert world.read_list([row(1)] + others + prior(3)).operation == expected("succeeded", result_of())
    failed = unlabeled(row(1, stage=("build", "failure")), None)
    assert world.read_list([failed, unlabeled(row(2, sha(0xB6)))] + prior(3)).operation == failed_without_label(("build", "failure"))


@pytest.mark.parametrize("selected_first", [True, False], ids=["selected first", "selected last"])
@pytest.mark.parametrize("pair", SPREAD, ids=pair_ids(SPREAD))
def test_a_real_short_id_collision_is_still_ambiguous_in_every_state(world, pair, selected_first):
    selected, other = row(1, stage=pair), row(2, sha(0xB2), short_id=short(1))
    rows = [selected, other] if selected_first else [other, selected]
    refused(world.read_list(rows + prior(3)), "hosting_deployment_ambiguous")


BAD_LABELS = {
    "empty": "", "a space": " ", "7 characters": short(1)[:7], "9 characters": short(1) + "0", "uppercase": short(1).upper(),
    "not hex": "zzzzzzzz", "a trailing newline": short(1) + "\n", "a NUL": short(1)[:7] + "\x00", "multibyte": "é" * 8,
    "wide digits": "１２３４５６７８", "zero": 0, "a negative number": -1, "a number": 12345678, "false": False, "true": True,
    "a list": [short(1)], "a record": {"id": short(1)}, "a UUID": uuid(1),
}


@pytest.mark.parametrize("bad", BAD_LABELS.values(), ids=BAD_LABELS.keys())
@pytest.mark.parametrize("pair", SPREAD, ids=pair_ids(SPREAD))
def test_a_present_malformed_short_id_is_a_malformed_body_never_a_missing_one(world, pair, bad):
    refused(world.read_list([unlabeled(row(1, stage=pair), bad)] + prior(3)), "hosting_body_malformed")


@pytest.mark.parametrize("missing", MISSING.values(), ids=MISSING.keys())
@pytest.mark.parametrize("stage", ["moved", "published"])
def test_a_failed_record_without_a_short_id_stops_publication_like_any_partial_failed_record(world, stage, missing):
    reading = emitted(world, [unlabeled(row(1, stage=("build", "failure")), missing)] + prior(2))
    result = result_of(deployment=None, build=None, finished=T(66))
    assert reading.operation == expected("failed", result)
    decision = checked(stage, reading)
    stopped(decision, "stopped_publication", "publication")
    facts = decision.evidence["provider_reported"]
    assert facts["state"] == "failed" and {name: facts[name] for name in result} == reported(result)


@pytest.mark.parametrize("pair", [("queued", "active"), ("build", "active")], ids=["queued-active", "build-active"])
def test_a_queued_or_running_record_without_a_short_id_awaits_publication_in_the_real_checker(world, pair):
    reading = emitted(world, [unlabeled(row(1, stage=pair))] + prior(3))
    assert reading.operation["state"] == STAGE_STATES[pair] and reading.operation["result"] is None
    allowed(checked("moved", reading, {"served.heads": [OLD_SERVED]}), "await_publication", "observe_publication")


def test_a_success_without_a_short_id_gives_the_checker_no_operation_and_never_verifies(world):
    reading = emitted(world, [unlabeled(row(1))] + prior(3))
    assert reading == reader.Reading(None, "hosting_result_incomplete")
    stopped(checked("verified", reading), "stopped_missing_authority_or_proof", "operation")


# --- 23. a value the provider echoes never carries the token into the record, even a valid short ID or time (finding F3; points 7, 11) ---

ECHOED = b"badcab00"
RESULT_PAIRS = [("deploy", "success"), ("queued", "failure"), ("initialize", "failure"), ("clone_repo", "canceled"),
                ("build", "failure"), ("deploy", "failure")]
EMITTED = [(pair, name) for pair in RESULT_PAIRS for name in ("deployment", "build", "started", "finished")
           if (pair[0], name) != ("queued", "started")]
PARTS = {"all of it": lambda text: text, "its first character": lambda text: text[:1], "its last character": lambda text: text[-1:],
         "its middle": lambda text: text[2:-2]}
CONTRACT_TOKENS = {"one byte": b"~", "512 bytes": b"t" * 512, "every visible character": bytes(range(0x21, 0x7F)), "eight hex digits": ECHOED}


def with_token(world, token: bytes, rows: list, **kwargs: object):
    """The reading when the token file holds `token` and the provider's list is `rows`."""
    world.token_file.write_bytes(token)
    return world.read_list(rows, **kwargs)


@pytest.mark.parametrize("pair", RESULT_PAIRS, ids=pair_ids(RESULT_PAIRS))
def test_a_token_echoed_as_a_valid_short_id_is_refused_and_appears_nowhere(world, capsys, pair):
    reading = with_token(world, ECHOED, [row(1, stage=pair, short_id=ECHOED.decode())] + prior(3))
    refused(reading, "hosting_body_malformed")
    assert world.wire.headers()["authorization"] == "Bearer " + ECHOED.decode()
    printed = capsys.readouterr()
    text = "\n".join([repr(reading), log_text(world.caplog), printed.out, printed.err, repr(world.commands)])
    assert ECHOED.decode() not in text and world.commands == []


@pytest.mark.parametrize("part", PARTS.values(), ids=PARTS.keys())
@pytest.mark.parametrize(("pair", "name"), EMITTED, ids=[f"{'-'.join(pair)}-{name}" for pair, name in EMITTED])
def test_a_token_found_in_any_provider_derived_value_of_the_record_is_refused(world, pair, name, part):
    rows = [row(1, stage=pair)] + prior(3)
    value = world.read_list(rows).operation["result"][name]
    refused(with_token(world, part(value).encode(), rows), "hosting_body_malformed")


def test_a_token_equal_to_the_whole_second_stamp_of_a_fractional_provider_time_is_refused(world):
    fractional = edit(row(1), {"stages.1.started_on": Z(60, ".75"), "stages.4.ended_on": Z(70, ".5"), "latest_stage.ended_on": Z(70, ".5")})
    assert T(60) not in fractional["stages"][1]["started_on"] and T(70) not in fractional["latest_stage"]["ended_on"]
    for token in (T(60), T(70)):
        refused(with_token(world, token.encode(), [fractional] + prior(3)), "hosting_body_malformed")


@pytest.mark.parametrize("token", CONTRACT_TOKENS.values(), ids=CONTRACT_TOKENS.keys())
def test_a_token_the_provider_does_not_echo_leaves_a_success_and_a_failure_intact(world, token):
    assert with_token(world, token, [row(1)] + prior(3)).operation == expected("succeeded", result_of())
    assert world.wire.headers()["authorization"] == "Bearer " + token.decode()
    failed = world.read_list([row(1, stage=("build", "failure"))] + prior(3))
    assert failed.operation == expected("failed", result_of(finished=T(66)))


@pytest.mark.parametrize("pair", PENDING, ids=pair_ids(PENDING))
def test_a_queued_or_running_deployment_emits_no_provider_value_so_an_echo_changes_nothing(world, pair):
    reading = with_token(world, ECHOED, [row(1, stage=pair, short_id=ECHOED.decode())] + prior(3))
    assert reading == reader.Reading(expected(STAGE_STATES[pair]), None)
    assert ECHOED.decode() not in repr(reading)


def test_a_row_of_another_merge_that_echoes_the_token_is_never_used(world):
    other = row(2, sha(0xB5), short_id=ECHOED.decode())
    assert with_token(world, ECHOED, [other] + prior(3)) == reader.Reading(expected("absent"), None)
    reading = world.read_list([row(1), other] + prior(3))
    assert reading.operation == expected("succeeded", result_of()) and ECHOED.decode() not in repr(reading)


@pytest.mark.parametrize("stage", ["intent", "moved", "published", "verified"])
def test_a_refused_echo_leaves_the_real_checker_no_operation_and_the_decision_never_carries_the_token(world, stage):
    reading = with_token(world, ECHOED, [row(1, short_id=ECHOED.decode())] + prior(3))
    refused(reading, "hosting_body_malformed")
    decision = checked(stage, reading)
    stopped(decision, "stopped_missing_authority_or_proof", "operation")
    assert decision.evidence["missing"] == ["operation"] and ECHOED.decode() not in repr(decision)


# --- 24. a stage's known times are reconciled and every one is bounded: intent, ref change, read completion (finding F2; point 11) ---


def split_times(pair: tuple, began: object, ended: object, reverse: bool = False) -> dict:
    """Give the latest stage's start to one of its two descriptions and its end to the other (stage list or latest stage)."""
    index = WORK.index(pair[0])
    return {f"stages.{index}.started_on": None if reverse else began, f"stages.{index}.ended_on": ended if reverse else None,
            "latest_stage.started_on": began if reverse else None, "latest_stage.ended_on": None if reverse else ended}


def stage_times(index: int, began: object, ended: object) -> dict:
    return {f"stages.{index}.started_on": began, f"stages.{index}.ended_on": ended}


NS = 1_000_000_000
DESCRIBED = {
    "in both descriptions": lambda began, ended: ((began, ended), (began, ended)),
    "in the stage list only": lambda began, ended: ((began, ended), (None, None)),
    "in the latest stage only": lambda began, ended: ((None, None), (began, ended)),
    "start in the list, end in the latest stage": lambda began, ended: ((began, None), (None, ended)),
    "end in the list, start in the latest stage": lambda began, ended: ((None, ended), (began, None)),
}


def Zn(ns: int) -> str:
    """The provider time `ns` nanoseconds after T(0), written with nine fraction digits."""
    seconds, nanos = divmod(ns, NS)
    return Z(seconds, f".{nanos:09d}")


def only(field: str, value: str) -> tuple:
    return (value, None) if field == "start" else (None, value)


def shaped(latest: str, times: dict, where: str = "in both descriptions", **over: object) -> dict:
    """A failed deployment now at `latest` that reports only `times` (stage -> start, end): the latest stage's own times
    are spread over its stage-list entry and its latest_stage object as `where` says. `over` replaces row fields."""
    changes = {}
    for index, name in enumerate(WORK):
        began, ended = times.get(name, (None, None))
        if name == latest:
            (began, ended), (late_began, late_ended) = DESCRIBED[where](began, ended)
            changes.update({"latest_stage.started_on": late_began, "latest_stage.ended_on": late_ended})
        changes.update(stage_times(index, began, ended))
    return edit(row(1, stage=(latest, "failure"), **over), changes)


def judged(reading, contradiction: bool) -> None:
    """A contradiction gives no record and the malformed-body reason; anything else is the failed deployment with its facts."""
    if contradiction:
        refused(reading, "hosting_body_malformed")
    else:
        assert reading.reason is None and reading.operation["state"] == "failed", reading


DIRECTIONS = {"start in the stage list, end in the latest stage": False, "end in the stage list, start in the latest stage": True}
EARLY_INDEXES = [0, 1, 2, 3]
EARLY_TIMES = {"its start only": (Z(20), None), "its end only": (None, Z(30)), "its start and end": (Z(20), Z(30))}
EARLY_LATEST = ["both descriptions", "the stage list only", "the latest stage only"]
LATEST_PAIRS = [("queued", "active"), ("initialize", "failure"), ("clone_repo", "canceled"), ("build", "success"), ("deploy", "success")]
OFFSETS = {"a nanosecond before": -1, "exactly at": 0, "a nanosecond after": 1}


@pytest.mark.parametrize("reverse", DIRECTIONS.values(), ids=DIRECTIONS.keys())
@pytest.mark.parametrize("pair", STAGE_STATES, ids=pair_ids(STAGE_STATES))
def test_the_times_one_stage_gets_from_its_two_descriptions_are_ordered_as_one_interval(world, pair, reverse):
    source = edit(row(1, stage=pair), split_times(pair, Z(75), Z(70), reverse))
    refused(world.read_list([source] + prior(3)), "hosting_body_malformed")


@pytest.mark.parametrize("reverse", DIRECTIONS.values(), ids=DIRECTIONS.keys())
@pytest.mark.parametrize("pair", STAGE_STATES, ids=pair_ids(STAGE_STATES))
def test_times_that_agree_across_a_stages_two_descriptions_are_not_a_malformed_body(world, pair, reverse):
    source = edit(row(1, stage=pair), split_times(pair, Z(66), Z(70), reverse))
    assert world.read_list([source] + prior(3)).reason != "hosting_body_malformed"


@pytest.mark.parametrize("reverse", DIRECTIONS.values(), ids=DIRECTIONS.keys())
def test_split_deploy_times_in_the_wrong_order_never_verify_through_the_real_checker(world, reverse):
    reading = world.read_list([edit(row(1), split_times(("deploy", "success"), Z(75), Z(70), reverse))])
    refused(reading, "hosting_body_malformed")
    stopped(checked("verified", reading), "stopped_missing_authority_or_proof", "operation")


def test_a_time_known_only_to_one_description_is_checked_but_never_changes_where_the_emitted_times_come_from(world):
    no_finish = edit(row(1, stage=("build", "failure")), {"latest_stage.ended_on": None})
    assert world.read_list([no_finish] + prior(3)).operation == expected("failed", result_of(finished=None))
    no_start = edit(row(1, stage=("build", "failure")), {"stages.1.started_on": None})
    assert world.read_list([no_start] + prior(3)).operation == expected("failed", result_of(started=None, finished=T(66)))
    latest_start = edit(row(1, stage=("initialize", "failure")), {"stages.1.started_on": None})
    assert world.read_list([latest_start] + prior(3)).operation == expected("failed", result_of(started=T(60), finished=T(62)))


@pytest.mark.parametrize("known", EARLY_TIMES.values(), ids=EARLY_TIMES.keys())
@pytest.mark.parametrize("index", EARLY_INDEXES, ids=[WORK[i] for i in EARLY_INDEXES])
def test_a_known_stage_time_before_the_intent_and_the_ref_change_is_a_malformed_body(world, index, known):
    source = edit(row(1), stage_times(index, *known))
    refused(world.read_list([source] + prior(3)), "hosting_body_malformed")


@pytest.mark.parametrize("known", [("1970-01-01T00:00:00Z", None), (None, "1970-01-01T00:00:00Z"), ("1970-01-01T00:00:00.000000001Z", None)],
                         ids=["a start at the epoch", "an end at the epoch", "a start a nanosecond after the epoch"])
@pytest.mark.parametrize("index", EARLY_INDEXES, ids=[WORK[i] for i in EARLY_INDEXES])
def test_a_stage_time_at_the_epoch_is_a_known_time_before_the_attempt_never_a_missing_one(world, index, known):
    refused(world.read_list([edit(row(1), stage_times(index, *known))] + prior(3)), "hosting_body_malformed")


@pytest.mark.parametrize("where", EARLY_LATEST)
@pytest.mark.parametrize("pair", LATEST_PAIRS, ids=pair_ids(LATEST_PAIRS))
def test_a_latest_stage_that_began_before_the_attempt_is_a_malformed_body_whichever_description_holds_the_start(world, pair, where):
    index, began = WORK.index(pair[0]), Z(20)
    changes = {f"stages.{index}.started_on": None if where == EARLY_LATEST[2] else began,
               "latest_stage.started_on": None if where == EARLY_LATEST[1] else began}
    refused(world.read_list([edit(row(1, stage=pair), changes)] + prior(3)), "hosting_body_malformed")


def test_a_latest_stage_the_stage_list_does_not_describe_still_has_its_known_times_checked(world):
    source = edit(row(1), {"stages": lambda stages: stages[:4], "latest_stage.started_on": Z(20)})
    refused(world.read_list([source] + prior(3)), "hosting_body_malformed")


def test_a_stage_the_table_does_not_know_still_has_its_known_times_checked(world):
    extra = {"name": "cleanup", "status": "success", "started_on": Z(20), "ended_on": Z(30)}
    refused(world.read_list([edit(row(1), {"stages": lambda stages: [*stages, extra]})] + prior(3)), "hosting_body_malformed")


@pytest.mark.parametrize("index", EARLY_INDEXES, ids=[WORK[i] for i in EARLY_INDEXES])
def test_a_stage_that_began_before_the_attempt_never_verifies_through_the_real_checker(world, index):
    reading = world.read_list([edit(row(1), stage_times(index, Z(20), Z(30)))])
    refused(reading, "hosting_body_malformed")
    stopped(checked("verified", reading), "stopped_missing_authority_or_proof", "operation")


def at_offset(second: int, offset: int) -> str:
    """The provider time one nanosecond before, at, or one nanosecond after whole second `second`."""
    return Z(second - 1, ".999999999") if offset < 0 else Z(second, ".000000001") if offset > 0 else Z(second)


INTENT_AND_CHANGE = [(None, None, 48), (46, 46, 46)]
INTENT_AND_CHANGE_IDS = ["the ref change after the intent", "the ref change at the intent"]


def moved_at(intent: int | None, changed: int | None) -> dict:
    """Entry and binding for a confirmed move whose ref change is at second `changed` and whose intent is at `intent` (None: default)."""
    move = move_entry(changed=changed)
    return {"entry": entry_for(move=move) if intent is None else entry_for(move=move, at=T(intent)),
            "evidence": evidence_for(binding=bound(move=move))}


@pytest.mark.parametrize("offset", OFFSETS.values(), ids=OFFSETS.keys())
@pytest.mark.parametrize("field", ["start", "end"])
@pytest.mark.parametrize("index", [0, 2, 3], ids=[WORK[i] for i in (0, 2, 3)])
@pytest.mark.parametrize(("intent", "changed", "limit"), INTENT_AND_CHANGE, ids=INTENT_AND_CHANGE_IDS)
def test_every_known_stage_time_is_compared_at_full_precision_with_the_later_of_the_intent_and_the_ref_change(
        world, intent, changed, limit, index, field, offset):
    source = shaped("deploy", {WORK[index]: only(field, at_offset(limit, offset))}, created_on=Z(limit))
    reading = world.read_list([source] + prior(3), **moved_at(intent, changed))
    assert reading.reason == ("hosting_body_malformed" if offset < 0 else None)


@pytest.mark.parametrize("offset", OFFSETS.values(), ids=OFFSETS.keys())
@pytest.mark.parametrize(("intent", "changed", "limit"), INTENT_AND_CHANGE, ids=INTENT_AND_CHANGE_IDS)
def test_the_start_of_the_latest_stage_is_compared_at_full_precision_with_the_same_bound(world, intent, changed, limit, offset):
    source = shaped("queued", {"queued": (at_offset(limit, offset), None)}, created_on=Z(limit))
    reading = world.read_list([source] + prior(3), **moved_at(intent, changed))
    assert (reading.reason == "hosting_body_malformed") == (offset < 0)


@pytest.mark.parametrize("field", ["start", "end"])
@pytest.mark.parametrize("index", range(len(WORK)), ids=WORK)
def test_every_known_stage_time_a_nanosecond_after_the_read_completion_is_a_malformed_body(world, index, field):
    source = shaped("deploy", {WORK[index]: only(field, Z(80, ".000000001"))})
    refused(world.read_list([source] + prior(3)), "hosting_body_malformed")


@pytest.mark.parametrize("field", ["start", "end"])
@pytest.mark.parametrize("index", range(len(WORK)), ids=WORK)
def test_a_known_stage_time_exactly_at_the_read_completion_is_not_a_body_defect(world, index, field):
    judged(world.read_list([shaped("deploy", {WORK[index]: only(field, Z(80))})] + prior(3)), False)


def test_a_deployment_created_before_the_attempt_is_still_unproved_whatever_its_stage_times_are(world):
    reading = world.read_list([row(1, created=20, started=22, finished=30)] + prior(3))
    refused(reading, "hosting_attempt_unproved")


def test_split_or_early_stage_times_of_a_row_of_another_merge_are_never_used(world):
    junk = edit(row(2, sha(0xB1), created=20, started=22, finished=30),
                {**split_times(("deploy", "success"), Z(75), Z(70)), **stage_times(0, Z(1), Z(2))})
    assert world.read_list([junk] + prior(3)) == reader.Reading(expected("absent"), None)


# --- 25. a key repeated anywhere in the JSON text is a malformed body: no copy of it is chosen (finding F2; points 8, 9, 12, 14) ---


class Pairs(list):
    """An object kept as (key, value) pairs, so that its JSON text can hold one key twice."""


def raw_json(value: object) -> bytes:
    """The JSON text of value; a Pairs object is written exactly as given, repeated keys included."""
    def text(node: object) -> str:
        if isinstance(node, Pairs):
            return "{" + ", ".join(f"{json.dumps(key)}: {text(item)}" for key, item in node) + "}"
        if isinstance(node, dict):
            return "{" + ", ".join(f"{json.dumps(key)}: {text(item)}" for key, item in node.items()) + "}"
        if isinstance(node, list):
            return "[" + ", ".join(text(item) for item in node) + "]"
        return json.dumps(node, ensure_ascii=False)
    return text(value).encode("utf-8")


def repeated_keys(raw: bytes) -> list:
    """The keys that some object of the JSON text holds more than once (proof that a fixture really has a repeat)."""
    found: list = []

    def hook(pairs: list) -> dict:
        names = [name for name, _ in pairs]
        found.extend(sorted({name for name in names if names.count(name) > 1}))
        return dict(pairs)

    json.loads(raw, object_pairs_hook=hook)
    return found


def twice(node: dict, key: str, other: object, *, first: bool) -> Pairs:
    """The items of node with `key` written twice: the other value before the real one when first, else after it."""
    pairs = Pairs()
    for name, value in node.items():
        pairs.extend(([(key, other), (key, value)] if first else [(key, value), (key, other)]) if name == key else [(name, value)])
    return pairs


def serve_raw(world, bodies: list, **kwargs: object):
    """Serve each body as the JSON text raw_json gives, then read."""
    world.wire.queue(*(Reply(http_bytes(raw_json(body))) for body in bodies))
    return world.read(**kwargs)


# (the object, the key it holds twice, the other value): the three that the reviewer showed, then one for each place that decides
REPEATS = {
    "the commit hash of the match": ("0.result.0.deployment_trigger.metadata", "commit_hash", sha(0xB9)),
    "the page's total count": ("0.result_info", "total_count", 99),
    "the status of the latest stage": ("0.result.0.latest_stage", "status", "failure"),
    "the status of a stage": ("0.result.0.stages.4", "status", "failure"),
    "the end of the deploy stage": ("0.result.0.stages.4", "ended_on", Z(75)),
    "the start of the initialize stage": ("0.result.0.stages.1", "started_on", Z(52)),
    "the creation time": ("0.result.0", "created_on", Z(40)),
    "the deployment id": ("0.result.0", "id", uuid(9)),
    "the short id": ("0.result.0", "short_id", short(9)),
    "the environment": ("0.result.0", "environment", "preview"),
    "the project name": ("0.result.0", "project_name", "other-project"),
    "the branch": ("0.result.0.deployment_trigger.metadata", "branch", "main"),
    "the trigger type": ("0.result.0.deployment_trigger", "type", "manual"),
    "the trigger itself": ("0.result.0", "deployment_trigger", {"metadata": {"branch": "main", "commit_hash": sha(1)}}),
    "the stages": ("0.result.0", "stages", []),
    "the latest stage": ("0.result.0", "latest_stage", {"name": "build", "status": "active"}),
    "the page number": ("0.result_info", "page", 2),
    "the page size": ("0.result_info", "per_page", 50),
    "the row count": ("0.result_info", "count", 0),
    "the result": ("0", "result", []),
    "the result info": ("0", "result_info", {"page": 1, "per_page": 25, "count": 0, "total_count": 0}),
    "the success flag": ("0", "success", False),
    "the errors": ("0", "errors", [{"code": 1000, "message": "refused"}]),
    "a row of another merge": ("0.result.1", "id", uuid(8)),
    "a field the reader never uses": ("0.result.0", "modified_on", Z(1)),
    "a field of the metadata the reader never uses": ("0.result.0.deployment_trigger.metadata", "commit_message", "other"),
}


def with_a_repeat(path: str, key: str, other: object, first: bool, rows: list | None = None) -> list:
    bodies = listing(rows if rows is not None else [row(1)] + prior(3))
    return edit(bodies, {path: lambda node: twice(node, key, other, first=first)})


@pytest.mark.parametrize("first", [False, True], ids=["the other copy last", "the other copy first"])
@pytest.mark.parametrize(("path", "key", "other"), REPEATS.values(), ids=REPEATS.keys())
def test_a_repeated_key_is_a_malformed_body_whichever_copy_comes_first(world, path, key, other, first):
    bodies = with_a_repeat(path, key, other, first)
    assert repeated_keys(raw_json(bodies[0])) == [key]
    refused(serve_raw(world, bodies), "hosting_body_malformed")
    assert world.wire.connects == 1 and world.wire.closed == 1


@pytest.mark.parametrize("key", ["commit_hash", "status"], ids=["the hash", "the status"])
def test_a_key_repeated_with_the_same_value_is_still_a_malformed_body(world, key):
    path = {"commit_hash": "0.result.0.deployment_trigger.metadata", "status": "0.result.0.latest_stage"}[key]
    bodies = edit(listing([row(1)] + prior(3)), {path: lambda node: twice(node, key, node[key], first=False)})
    assert repeated_keys(raw_json(bodies[0])) == [key]
    refused(serve_raw(world, bodies), "hosting_body_malformed")


def test_a_repeat_on_a_later_page_voids_the_whole_read_even_with_the_match_in_hand(world):
    rows = [row(1)] + prior(29)
    bodies = edit(listing(rows), {"1.result.2": lambda node: twice(node, "id", uuid(9), first=False)})
    refused(serve_raw(world, bodies), "hosting_body_malformed")
    assert world.wire.connects == 2 and world.wire.closed == 2


def test_a_repeat_is_refused_before_a_scope_or_identity_defect_on_the_same_page_is_judged(world):
    rows = [edit(row(1), {"environment": "preview"})] + prior(3)
    bodies = edit(listing(rows), {"0.result.1": lambda node: twice(node, "id", uuid(9), first=False)})
    refused(serve_raw(world, bodies), "hosting_body_malformed")


def test_a_repeat_nested_deep_inside_an_ignored_object_is_refused(world):
    ignored = {"source": {"type": "github", "config": Pairs([("deploy", True), ("deploy", False)])}, "aliases": [Pairs([("a", 1), ("a", 1)])]}
    refused(serve_raw(world, listing([row(1, **ignored)] + prior(3))), "hosting_body_malformed")


ODD_KEYS = {"an empty key": "", "a multibyte key": "日本語", "a key with a NUL": "a\x00b", "a key with a newline": "a\nb",
            "a key outside the basic plane": "\U0001F600", "a key of 2000 characters": "k" * 2000}


@pytest.mark.parametrize("key", ODD_KEYS.values(), ids=ODD_KEYS.keys())
def test_a_repeat_of_an_unusual_key_in_an_ignored_object_is_refused_and_one_copy_is_not(world, key):
    once = {"aliases": [{key: 1, "other": 2}]}
    assert serve_raw(world, listing([row(1, **once)] + prior(3))).operation == expected("succeeded", result_of())
    twice_over = {"aliases": [Pairs([(key, 1), ("other", 2), (key, 1)])]}
    assert repeated_keys(raw_json(listing([row(1, **twice_over)])[0])) == [key]
    refused(serve_raw(world, listing([row(1, **twice_over)] + prior(3))), "hosting_body_malformed")


def test_a_key_spelled_with_an_escape_is_the_same_key_as_the_plain_one(world):
    raw = raw_json(with_a_repeat("0.result.0.latest_stage", "status", "failure", True)[0])
    escaped = raw.replace(b'"status": "failure"', b'"\\u0073tatus": "failure"')
    assert escaped != raw and repeated_keys(escaped) == ["status"]
    world.wire.queue(Reply(http_bytes(escaped)))
    refused(world.read(), "hosting_body_malformed")


def test_keys_that_differ_only_in_case_or_sit_in_different_objects_are_not_repeats(world):
    extra = {"Status": "x", "STATUS": "y", "latest_stage_copy": {"status": "success"}}
    bodies = edit(listing([row(1)] + prior(3)), {"0.result.0": lambda node: {**node, **extra}})
    assert repeated_keys(raw_json(bodies[0])) == []
    assert serve_raw(world, bodies).operation == expected("succeeded", result_of())


def test_the_three_conflicts_the_reviewer_showed_give_the_checker_no_operation(world):
    for path, key, other in [REPEATS[name] for name in ("the commit hash of the match", "the page's total count",
                                                         "the status of the latest stage")]:
        bodies = with_a_repeat(path, key, other, first=True)
        reading = serve_raw(world, bodies, entry=entry_for(issued=[], move=None), evidence=None)
        refused(reading, "hosting_body_malformed")
        stopped(checked("intent", reading), "stopped_missing_authority_or_proof")
    assert world.wire.connects == 3


def test_a_page_without_a_repeat_still_gives_the_same_record_when_written_as_raw_text(world):
    bodies = listing([row(1)] + prior(3))
    assert serve_raw(world, bodies).operation == expected("succeeded", result_of())


# --- 26. a page is accepted only with proof of one, complete framing: its length, or its chunks and their end (finding F1; points 7, 8, 14) ---

EMPTY_PAGE = json.dumps(listing([])[0]).encode()
MATCH_PAGE = json.dumps(listing([row(1)] + prior(3))[0]).encode()
MULTIBYTE_PAGE = json.dumps(listing([planted()] + prior(3))[0], ensure_ascii=False).encode("utf-8")
FRAMED_PAGES = {
    "an empty page": (EMPTY_PAGE, expected("absent")),
    "the page of the match": (MATCH_PAGE, expected("succeeded", result_of())),
    "a page with multibyte text": (MULTIBYTE_PAGE, expected("succeeded", result_of())),
}
CHUNKED = "Transfer-Encoding: chunked"


def message(*headers: str | bytes, wire: bytes = b"", version: str = "HTTP/1.1") -> Reply:
    """A 200 answer with exactly these header lines and these bytes behind the blank line."""
    lines = [f"{version} 200 OK".encode(), b"Content-Type: application/json"]
    lines += [line if isinstance(line, bytes) else line.encode("latin-1") for line in headers]
    return Reply(b"\r\n".join(lines) + b"\r\n\r\n" + wire)


def chunks(data: bytes, size: int | None = None, *, spell=lambda n: f"{n:x}", eol: bytes = b"\r\n", after: bytes = b"\r\n",
           end: bytes = b"0\r\n\r\n") -> bytes:
    """data in chunks of `size` bytes (one chunk when None): spell writes a chunk's size, eol ends that line,
    after follows the chunk's data and end is the last chunk with its trailer section."""
    step = size or len(data)
    parts = [data[i:i + step] for i in range(0, len(data), step)]
    return b"".join(spell(len(part)).encode("utf-8") + eol + part + after for part in parts) + end


def underscored(size: int) -> str:
    digits = f"{size:x}"
    return digits[0] + "_" + digits[1:]


def digits_of(size: int, zero: int) -> bytes:
    """The decimal digits of size written with the digits that start at code point `zero`, as UTF-8 bytes."""
    return "".join(chr(zero + int(digit)) for digit in str(size)).encode("utf-8")


def chunked_wire(page: bytes, size: int | None = None, **kwargs: object) -> Reply:
    return message(CHUNKED, wire=chunks(page, size, **kwargs))


CHUNK_DEFECTS = {
    "a chunked page cut off before the final trailer delimiter": lambda page: chunked_wire(page, end=b"0\r\n"),
    "a chunked page with no last chunk": lambda page: chunked_wire(page, end=b""),
    "a last chunk cut after its digit": lambda page: chunked_wire(page, end=b"0"),
    "a last chunk cut after its CR": lambda page: chunked_wire(page, end=b"0\r"),
    "a trailer section that ends inside a field line": lambda page: chunked_wire(page, end=b"0\r\nX-Sum: 1"),
    "a trailer section that ends after a field line": lambda page: chunked_wire(page, end=b"0\r\nX-Sum: 1\r\n"),
    "a trailer section that ends after the CR of its empty line": lambda page: chunked_wire(page, end=b"0\r\n\r"),
    "a trailer section ended by a bare LF": lambda page: chunked_wire(page, end=b"0\r\n\n"),
    "a trailer line that is not a field": lambda page: chunked_wire(page, end=b"0\r\nnot a field\r\n\r\n"),
    "a trailer field with a NUL": lambda page: chunked_wire(page, end=b"0\r\nX-Sum: 1\x00\r\n\r\n"),
    "a trailer field with multibyte text": lambda page: chunked_wire(page, end="0\r\nX-Sum: 日本語\r\n\r\n".encode("utf-8")),
    "chunk data followed by two bytes that are no CRLF": lambda page: chunked_wire(page, after=b"XX"),
    "chunk data followed by a bare LF": lambda page: chunked_wire(page, after=b"\n"),
    "chunk data followed by nothing": lambda page: chunked_wire(page, after=b""),
    "chunk data cut short": lambda page: message(CHUNKED, wire=f"{len(page):x}\r\n".encode() + page[:40]),
    "the data of the last chunk without its CRLF": lambda page: message(CHUNKED, wire=f"{len(page):x}\r\n".encode() + page),
    "a chunk size that is not hexadecimal": lambda page: chunked_wire(page, spell=lambda n: "zz"),
    "a chunk size with a plus sign": lambda page: chunked_wire(page, spell=lambda n: f"+{n:x}"),
    "a chunk size with a minus sign": lambda page: chunked_wire(page, spell=lambda n: f"-{n:x}"),
    "a chunk size with a space before it": lambda page: chunked_wire(page, spell=lambda n: f" {n:x}"),
    "a chunk size with a space after it": lambda page: chunked_wire(page, spell=lambda n: f"{n:x} "),
    "a chunk size with an underscore": lambda page: chunked_wire(page, spell=underscored),
    "a chunk size with a 0x prefix": lambda page: chunked_wire(page, spell=lambda n: f"0x{n:x}"),
    "a chunk size line that is empty": lambda page: chunked_wire(page, spell=lambda n: ""),
    "a chunk size line ended by a bare LF": lambda page: chunked_wire(page, eol=b"\n"),
    "a chunk extension with a NUL": lambda page: chunked_wire(page, spell=lambda n: f"{n:x};x=\x00"),
    "a chunk extension with multibyte text": lambda page: chunked_wire(page, spell=lambda n: f"{n:x};x=日本語"),
    "a chunk extension with a bare CR": lambda page: chunked_wire(page, spell=lambda n: f"{n:x};x\ry"),
}


def lengthened(*values: str | bytes, page: bytes, **kwargs: object) -> Reply:
    lines = [value if isinstance(value, bytes) else f"Content-Length: {value}".encode("latin-1") for value in values]
    return message(*lines, wire=page, **kwargs)


LENGTH_DEFECTS = {
    "a Content-Length that is not a number": lambda page: lengthened("abc", page=page),
    "an empty Content-Length": lambda page: lengthened("", page=page),
    "a Content-Length with a plus sign": lambda page: lengthened(f"+{len(page)}", page=page),
    "a Content-Length with a minus sign": lambda page: lengthened(f"-{len(page)}", page=page),
    "a Content-Length with a space inside": lambda page: lengthened(f"{str(len(page))[:1]} {str(len(page))[1:]}", page=page),
    "a Content-Length with a space after it": lambda page: lengthened(f"{len(page)} ", page=page),
    "a Content-Length with an underscore": lambda page: lengthened(f"{str(len(page))[:1]}_{str(len(page))[1:]}", page=page),
    "a Content-Length in hexadecimal": lambda page: lengthened(f"0x{len(page):x}", page=page),
    "a Content-Length with a decimal point": lambda page: lengthened(f"{len(page)}.0", page=page),
    "a Content-Length that is a list": lambda page: lengthened(f"{len(page)}, {len(page)}", page=page),
    "a Content-Length in fullwidth digits": lambda page: lengthened(b"Content-Length: " + digits_of(len(page), 0xFF10), page=page),
    "a Content-Length in Arabic-Indic digits": lambda page: lengthened(b"Content-Length: " + digits_of(len(page), 0x0660), page=page),
    "a Content-Length with a NUL": lambda page: lengthened(f"{len(page)}\x00", page=page),
    "a Content-Length continued on a folded line": lambda page: lengthened(f"{len(page)}\r\n 0", page=page),
    "a Content-Length of thousands of digits": lambda page: lengthened("9" * 5000, page=page),
    "two different lengths, the right one first": lambda page: lengthened(len(page), len(page) + 7, page=page),
    "two different lengths, the right one last": lambda page: lengthened(len(page) + 7, len(page), page=page),
    "two different lengths, both too short": lambda page: lengthened(3, 5, page=page),
    "the same length twice": lambda page: lengthened(len(page), len(page), page=page),
    "the same length twice in two letter cases": lambda page: message(f"Content-Length: {len(page)}", f"content-length: {len(page)}", wire=page),
    "a length together with chunked encoding": lambda page: message(CHUNKED, f"Content-Length: {len(page)}", wire=chunks(page)),
    "a length that is wrong together with chunked encoding": lambda page: message(CHUNKED, "Content-Length: abc", wire=chunks(page)),
    "chunked encoding twice": lambda page: message(CHUNKED, CHUNKED, wire=chunks(page)),
    "chunked after another coding": lambda page: message("Transfer-Encoding: gzip, chunked", wire=chunks(page)),
    "a coding that is not chunked": lambda page: message("Transfer-Encoding: identity", wire=page),
    "an empty transfer coding": lambda page: message("Transfer-Encoding:", wire=page),
    "chunked with a space after it": lambda page: message("Transfer-Encoding: chunked ", wire=chunks(page)),
    "chunked in an HTTP/1.0 answer": lambda page: message(CHUNKED, wire=chunks(page), version="HTTP/1.0"),
    "a header line with a space before its colon that hides the length": lambda page: message(f"Content-Length : {len(page)}", wire=page),
    "a header line without a colon in front of the length": lambda page: message("bogus", f"Content-Length: {len(page)}", wire=page),
    "a first header line that is a continuation": lambda page: Reply(b"HTTP/1.1 200 OK\r\n continued\r\nContent-Length: %d\r\n\r\n" % len(page) + page),
}
DEFECTS = {**CHUNK_DEFECTS, **LENGTH_DEFECTS}


@pytest.mark.parametrize(("page", "outcome"), FRAMED_PAGES.values(), ids=FRAMED_PAGES.keys())
@pytest.mark.parametrize("build", DEFECTS.values(), ids=DEFECTS.keys())
def test_a_page_without_one_complete_framing_is_a_malformed_body(world, build, page, outcome):
    world.wire.queue(build(page))
    refused(world.read(), "hosting_body_malformed")
    assert world.wire.connects == 1 and world.wire.closed == len(world.wire.sockets)


VALID_FRAMINGS = {
    "a declared length": lambda page: lengthened(len(page), page=page),
    "a declared length in lower case": lambda page: message(f"content-length: {len(page)}", wire=page),
    "a declared length with leading zeros": lambda page: lengthened(f"000{len(page)}", page=page),
    "a declared length in an HTTP/1.0 answer": lambda page: lengthened(len(page), page=page, version="HTTP/1.0"),
    "the end of the stream in an HTTP/1.1 answer": lambda page: message("Connection: close", wire=page),
    "the end of the stream in an HTTP/1.0 answer": lambda page: message(wire=page, version="HTTP/1.0"),
    "one chunk": lambda page: chunked_wire(page),
    "chunks of seven bytes": lambda page: chunked_wire(page, 7),
    "chunks of one byte": lambda page: chunked_wire(page, 1),
    "chunked in other letter case": lambda page: message("transfer-encoding: CHUNKED", wire=chunks(page)),
    "upper case hexadecimal sizes": lambda page: chunked_wire(page, 50, spell=lambda n: f"{n:X}"),
    "zero-padded sizes": lambda page: chunked_wire(page, 50, spell=lambda n: f"{n:08x}"),
    "chunk extensions": lambda page: chunked_wire(page, 50, spell=lambda n: f"{n:x};name=value;flag"),
    "a trailer section": lambda page: chunked_wire(page, end=b"0\r\nX-Sum: abc\r\nX-Empty:\r\n\r\n"),
}


@pytest.mark.parametrize(("page", "outcome"), FRAMED_PAGES.values(), ids=FRAMED_PAGES.keys())
@pytest.mark.parametrize("build", VALID_FRAMINGS.values(), ids=VALID_FRAMINGS.keys())
def test_every_supported_framing_of_a_complete_page_gives_the_same_record(world, build, page, outcome):
    world.wire.queue(build(page))
    assert world.read() == reader.Reading(outcome, None)
    assert world.wire.connects == 1 and world.wire.closed == len(world.wire.sockets)


ZERO_AND_EMPTY = {
    "a declared length of zero": message("Content-Length: 0"),
    "a declared length of zero with a page behind it": message("Content-Length: 0", wire=EMPTY_PAGE),
    "a chunked body of no chunks": message(CHUNKED, wire=b"0\r\n\r\n"),
    "an empty body to the end of the stream": message("Connection: close"),
    "a NUL after the page, declared": lengthened(len(EMPTY_PAGE) + 1, page=EMPTY_PAGE + b"\x00"),
    "a NUL in front of the page, chunked": message(CHUNKED, wire=chunks(b"\x00" + EMPTY_PAGE)),
}


@pytest.mark.parametrize("reply", ZERO_AND_EMPTY.values(), ids=ZERO_AND_EMPTY.keys())
def test_an_empty_or_nul_body_in_valid_framing_is_a_malformed_body(world, reply):
    world.wire.queue(reply)
    refused(world.read(), "hosting_body_malformed")
    assert world.wire.closed == len(world.wire.sockets)


@pytest.mark.parametrize("build", DEFECTS.values(), ids=DEFECTS.keys())
def test_a_defective_framing_on_a_later_page_voids_the_whole_read_even_with_the_match_in_hand(world, build):
    first = listing([row(1)] + prior(49))[0]
    world.wire.queue(*served(first), build(json.dumps(listing([row(1)] + prior(49))[1]).encode()))
    refused(world.read(), "hosting_body_malformed")
    assert world.wire.connects == 2 and world.wire.closed == 2


def test_the_three_framings_the_reviewer_showed_give_the_checker_no_operation(world):
    shown = (CHUNK_DEFECTS["a chunked page cut off before the final trailer delimiter"],
             LENGTH_DEFECTS["a Content-Length that is not a number"], LENGTH_DEFECTS["two different lengths, the right one first"])
    for build in shown:
        world.wire.queue(build(EMPTY_PAGE))
        reading = world.read(entry=entry_for(issued=[], move=None), evidence=None)
        refused(reading, "hosting_body_malformed")
        stopped(checked("intent", reading), "stopped_missing_authority_or_proof")
    assert world.wire.connects == 3


BAD_FRAMES = {
    "an invalid length": ("Content-Length: abc",),
    "two different lengths": ("Content-Length: 5", "Content-Length: 9"),
    "a length with chunked encoding": ("Content-Length: 5", CHUNKED),
    "chunked encoding that is cut off": (CHUNKED,),
}
STATUSES = {429: "hosting_rate_limited", 401: "hosting_auth_refused", 403: "hosting_auth_refused", 404: "hosting_http_error",
            500: "hosting_http_error", 503: "hosting_http_error"}


@pytest.mark.parametrize("headers", BAD_FRAMES.values(), ids=BAD_FRAMES.keys())
@pytest.mark.parametrize(("status", "reason"), STATUSES.items(), ids=[str(status) for status in STATUSES])
def test_a_status_is_judged_before_the_framing_of_its_error_body(world, status, reason, headers):
    head = f"HTTP/1.1 {status} Refused\r\n".encode() + "".join(f"{line}\r\n" for line in headers).encode() + b"\r\n"
    world.wire.queue(Reply(head + b"3\r\nabc" + b"x" * 200_000))
    refused(world.read(), reason)
    assert world.wire.connects == 1 and world.wire.closed == 1 and world.wire.unread() > 100_000


@pytest.mark.parametrize("size", [MAX_BODY + 1, 2 ** 64, 10 ** 40], ids=["one byte over the cap", "2 to the 64", "10 to the 40"])
def test_a_chunk_that_declares_more_than_the_cap_is_refused_before_its_data_is_read(world, size):
    world.wire.queue(message(CHUNKED, wire=f"{size:x}\r\n".encode() + b"x" * 200_000))
    refused(world.read(), "hosting_body_malformed")
    assert world.wire.unread() > 100_000 and world.wire.closed == 1


def test_chunks_that_add_up_to_more_than_the_cap_are_refused_at_the_first_byte_over(world):
    world.wire.queue(message(CHUNKED, wire=chunks(b"x" * (MAX_BODY + 1), 1_000_000)))
    refused(world.read(), "hosting_body_malformed")
    assert world.wire.unread() > 0 and world.wire.closed == 1


def test_a_page_of_exactly_two_mebibytes_in_a_few_chunks_is_read(world):
    world.wire.queue(chunked_wire(padded(body_of(prior(2)), MAX_BODY), 700_000))
    assert world.read().operation["state"] == "absent"


@pytest.mark.parametrize("end", [b"0\r\n" + b"X: 1\r\n" * 100_000 + b"\r\n", b"0\r\nX: " + b"a" * 1_000_000 + b"\r\n\r\n"],
                         ids=["a hundred thousand trailer fields", "a trailer field a megabyte long"])
def test_a_trailer_section_without_an_end_in_sight_is_refused_without_reading_it_all(world, end):
    world.wire.queue(chunked_wire(EMPTY_PAGE, end=end))
    refused(world.read(), "hosting_body_malformed")
    assert world.wire.unread() > 0 and world.wire.closed == 1


HEADER_BYTES = len(message(CHUNKED).data)

# (the answer, how many of its bytes arrive before the error, the error, the reason): the error comes where the reader asks for more
RAISED = {
    "a timeout before the first chunk size": (chunked_wire, HEADER_BYTES, lambda: TimeoutError("slow"), "hosting_timeout"),
    "a timeout inside a chunk": (chunked_wire, HEADER_BYTES + 100, lambda: TimeoutError("slow"), "hosting_timeout"),
    "a reset inside a chunk": (chunked_wire, HEADER_BYTES + 100, lambda: ConnectionResetError(104, "reset"), "hosting_read_error"),
    "a short read inside a chunk": (chunked_wire, HEADER_BYTES + 100, lambda: http.client.IncompleteRead(b"x", 5), "hosting_body_malformed"),
    "a timeout after the data of the last chunk": (lambda page: chunked_wire(page, end=b""), None, lambda: TimeoutError("slow"), "hosting_timeout"),
    "a timeout in the trailer section": (lambda page: chunked_wire(page, end=b"0\r\nX-Sum: 1"), None, lambda: TimeoutError("slow"), "hosting_timeout"),
    "a reset in the trailer section": (lambda page: chunked_wire(page, end=b"0\r\nX-Sum: 1"), None, lambda: OSError(5, "io"), "hosting_read_error"),
    "a TLS error inside a declared length": (lambda page: lengthened(len(page), page=page), HEADER_BYTES + 100, lambda: ssl.SSLError(1, "tls"), "hosting_read_error"),
    "a timeout inside a body that ends with the stream": (lambda page: message("Connection: close", wire=page), HEADER_BYTES + 100,
                                                          lambda: TimeoutError("slow"), "hosting_timeout"),
}


@pytest.mark.parametrize(("build", "keep", "error", "reason"), RAISED.values(), ids=RAISED.keys())
def test_a_read_that_raises_inside_the_body_gives_its_own_fixed_reason(world, build, keep, error, reason):
    world.wire.queue(Reply(build(MATCH_PAGE).data[:keep], error()))
    refused(world.read(), reason)
    assert world.wire.connects == 1 and world.wire.closed == len(world.wire.sockets)


ECHOED_FRAMING = echo("framing").encode("utf-8")
LEAKY_FRAMINGS = {
    "a length that echoes": Reply(b"HTTP/1.1 200 OK\r\nContent-Length: " + ECHOED_FRAMING + b"\r\n\r\n{}"),
    "two lengths that echo": Reply(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nContent-Length: " + ECHOED_FRAMING + b"\r\n\r\n{}"),
    "a coding that echoes": Reply(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: " + ECHOED_FRAMING + b"\r\n\r\n{}"),
    "a chunk size that echoes": message(CHUNKED, wire=ECHOED_FRAMING + b"\r\n{}\r\n0\r\n\r\n"),
    "a chunk extension that echoes": message(CHUNKED, wire=b"2;" + ECHOED_FRAMING + b"\r\n{}\r\n0\r\n\r\n"),
    "a trailer that echoes": message(CHUNKED, wire=b"2\r\n{}\r\n0\r\nX-Echo: " + ECHOED_FRAMING),
    "a header line that echoes and hides the length": Reply(b"HTTP/1.1 200 OK\r\n" + ECHOED_FRAMING + b"\r\nContent-Length: 2\r\n\r\n{}"),
}


@pytest.mark.parametrize("reply", LEAKY_FRAMINGS.values(), ids=LEAKY_FRAMINGS.keys())
def test_a_refused_framing_echoes_nothing_of_the_exchange(world, capsys, reply):
    world.wire.queue(reply)
    reading = world.read()
    printed = capsys.readouterr()
    refused(reading, "hosting_body_malformed")
    text = "\n".join([repr(reading), log_text(world.caplog), printed.out, printed.err, repr(world.commands)])
    parts = [secret[i:i + 12] for secret in (TOKEN, SECRET) for i in range(len(secret) - 11)]
    assert [part for part in parts if part in text] == []


# --- 27. the reconciled times of every work stage are bounded by the creation, by the stage's own start and by the pipeline order (finding F3; point 11) ---

CREATED_NS = 52 * NS + 845_202_000  # the default row's created_on, in nanoseconds after T(0)
BASE_NS = 60 * NS + 123_456_789
PIPELINE = WORK[1:]
ORDERED = [(early, late) for index, early in enumerate(PIPELINE) for late in PIPELINE[index + 1:]]
SINGLE = list(DESCRIBED)[:3]
FIELD_PAIRS = {"a start and a start": ("start", "start"), "a start and an end": ("start", "end"),
               "an end and a start": ("end", "start"), "an end and an end": ("end", "end")}


@pytest.mark.parametrize("offset", OFFSETS.values(), ids=OFFSETS.keys())
@pytest.mark.parametrize("field", ["start", "end"])
@pytest.mark.parametrize("where", SINGLE)
@pytest.mark.parametrize("name", PIPELINE)
def test_a_time_of_the_latest_work_stage_is_compared_at_full_precision_with_the_creation(world, name, where, field, offset):
    source = shaped(name, {name: only(field, Zn(CREATED_NS + offset))}, where)
    judged(world.read_list([source] + prior(3)), offset < 0)


@pytest.mark.parametrize("offset", OFFSETS.values(), ids=OFFSETS.keys())
@pytest.mark.parametrize("field", ["start", "end"])
@pytest.mark.parametrize("name", PIPELINE[:-1])
def test_a_time_of_an_earlier_work_stage_is_compared_at_full_precision_with_the_creation(world, name, field, offset):
    source = shaped("deploy", {name: only(field, Zn(CREATED_NS + offset))})
    judged(world.read_list([source] + prior(3)), offset < 0)


@pytest.mark.parametrize("offset", OFFSETS.values(), ids=OFFSETS.keys())
@pytest.mark.parametrize("where", DESCRIBED)
@pytest.mark.parametrize("name", PIPELINE)
def test_the_end_of_the_latest_work_stage_is_compared_at_full_precision_with_its_own_start(world, name, where, offset):
    source = shaped(name, {name: (Zn(BASE_NS), Zn(BASE_NS + offset))}, where)
    judged(world.read_list([source] + prior(3)), offset < 0)


@pytest.mark.parametrize("offset", OFFSETS.values(), ids=OFFSETS.keys())
@pytest.mark.parametrize("name", PIPELINE[:-1])
def test_the_end_of_an_earlier_work_stage_is_compared_at_full_precision_with_its_own_start(world, name, offset):
    source = shaped("deploy", {name: (Zn(BASE_NS), Zn(BASE_NS + offset))})
    judged(world.read_list([source] + prior(3)), offset < 0)


@pytest.mark.parametrize("offset", OFFSETS.values(), ids=OFFSETS.keys())
@pytest.mark.parametrize("where", SINGLE)
@pytest.mark.parametrize("fields", FIELD_PAIRS.values(), ids=FIELD_PAIRS.keys())
@pytest.mark.parametrize("pair", ORDERED, ids=pair_ids(ORDERED))
def test_no_known_time_of_a_later_work_stage_is_before_a_known_time_of_an_earlier_one(world, pair, fields, where, offset):
    (early, late), (first, second) = pair, fields
    times = {early: only(first, Zn(BASE_NS)), late: only(second, Zn(BASE_NS + offset))}
    judged(world.read_list([shaped(late, times, where)] + prior(3)), offset < 0)


@pytest.mark.parametrize("offset", OFFSETS.values(), ids=OFFSETS.keys())
@pytest.mark.parametrize("fields", FIELD_PAIRS.values(), ids=FIELD_PAIRS.keys())
@pytest.mark.parametrize("pair", ORDERED, ids=pair_ids(ORDERED))
def test_the_pipeline_order_holds_whichever_work_stage_the_provider_calls_the_latest(world, pair, fields, offset):
    (early, late), (first, second) = pair, fields
    times = {early: only(first, Zn(BASE_NS)), late: only(second, Zn(BASE_NS + offset))}
    judged(world.read_list([shaped(early, times)] + prior(3)), offset < 0)


REVIEWED = {
    "a clone start a nanosecond before the creation": lambda: edit(row(1), {"stages.2.started_on": Zn(CREATED_NS - 1)}),
    "a build start a nanosecond before the creation": lambda: edit(row(1), {"stages.3.started_on": Zn(CREATED_NS - 1)}),
    "a deploy start a nanosecond before the creation": lambda: edit(row(1), {"stages.4.started_on": Zn(CREATED_NS - 1),
                                                                             "latest_stage.started_on": Zn(CREATED_NS - 1)}),
    "a build end a nanosecond after the deploy end": lambda: edit(row(1), {"stages.3.ended_on": Zn(70 * NS + 1)}),
    "a failed deploy whose only known end is in the stage list, before the initialize start": lambda: edit(
        row(1, stage=("deploy", "failure")), {"stages.4.started_on": None, "latest_stage.started_on": None,
                                              "latest_stage.ended_on": None, "stages.4.ended_on": Z(58)}),
}


@pytest.mark.parametrize("stage", ["moved", "verified"])
@pytest.mark.parametrize("case", REVIEWED.values(), ids=REVIEWED.keys())
def test_the_reviewers_contradictory_deployments_give_no_record_and_never_verify_through_the_real_checker(world, case, stage):
    reading = world.read_list([case()] + prior(3))
    refused(reading, "hosting_body_malformed")
    stopped(checked(stage, reading), "stopped_missing_authority_or_proof", "operation")


def test_every_work_stage_at_one_instant_is_allowed_and_gives_that_instant(world):
    flat = edit(row(1), {**{f"stages.{i}.{field}": Z(60) for i in range(len(WORK)) for field in ("started_on", "ended_on")},
                         "latest_stage.started_on": Z(60), "latest_stage.ended_on": Z(60), "created_on": Z(60)})
    assert world.read_list([flat] + prior(3)).operation == expected("succeeded", result_of(started=T(60), finished=T(60)))


def test_stages_that_end_where_the_next_begins_are_allowed(world):
    assert world.read_list([row(1)] + prior(3)).operation == expected("succeeded", result_of())


def test_the_queued_stage_and_an_unknown_stage_are_not_ordered_against_the_work_stages_or_the_creation(world):
    extra = {"name": "cleanup", "status": "success", "started_on": Z(50), "ended_on": Z(79)}
    source = edit(row(1), {**stage_times(0, Z(50), Z(79)), "stages": lambda stages: [*stages, extra]})
    assert world.read_list([source] + prior(3)).operation == expected("succeeded", result_of())


@pytest.mark.parametrize("name", ["queued", "an unknown stage"])
def test_an_ancillary_stage_still_ends_no_earlier_than_it_starts(world, name):
    stage = {"name": "cleanup", "status": "success", "started_on": Z(60), "ended_on": Z(59)}
    source = edit(row(1), stage_times(0, Z(60), Z(59)) if name == "queued" else {"stages": lambda stages: [*stages, stage]})
    refused(world.read_list([source] + prior(3)), "hosting_body_malformed")


@pytest.mark.parametrize("name", PIPELINE)
def test_the_finish_of_a_failed_stage_is_never_filled_in_from_the_stage_list(world, name):
    source = edit(row(1, stage=(name, "failure")), {"latest_stage.ended_on": None})
    assert world.read_list([source] + prior(3)).operation == expected("failed", result_of(finished=None))


# --- 28. a record needs an issued, confirmed move of this attempt in the checker's order: intent, ref change, observation (finding F4; points 4, 10) ---


def altered(name: str, value: object) -> dict:
    """The default confirmed move with one field replaced, or removed when the value is DROP."""
    return {key: field for key, field in {**move_entry(), name: value}.items() if field is not DROP}


def entry_with(move: object, **over: object) -> dict:
    """The attempt's ledger entry holding `move` (None: not stored yet), with fields replaced or, for DROP, removed."""
    return {name: value for name, value in {**entry_for(move=move), **over}.items() if value is not DROP}


HOLDERS = {
    "stored in the entry": lambda move, **over: {"entry": entry_with(move, **over), "evidence": evidence_for(binding=bound(move=move))},
    "incoming and not stored yet": lambda move, **over: {"entry": entry_with(None, **over), "evidence": evidence_for(binding=bound(move=move))},
}


def moved_read(world, how: str, move: dict, rows: list | None = None, **over: object):
    """The reader's answer for a list holding the merge's deployment (or `rows`) when the confirmed move is `move`, held as `how`."""
    return world.read_list([row(1)] + prior(3) if rows is None else rows, **HOLDERS[how](move, **over))


def unproved(reading) -> None:
    refused(reading, "hosting_attempt_unproved")


def recorded(reading) -> None:
    assert reading.reason is None and reading.operation["state"] == "succeeded", reading


def judged_move(reading, fine: bool) -> None:
    recorded(reading) if fine else unproved(reading)


@pytest.mark.parametrize("how", list(HOLDERS))
@pytest.mark.parametrize(("changed", "fine"), [(20, False), (40, False), (44, False), (45, True), (46, True), (48, True)],
                         ids=["25 seconds before the intent", "5 seconds before", "a second before", "at the intent", "a second after", "3 seconds after"])
def test_a_ref_change_before_the_recorded_intent_gives_no_record(world, how, changed, fine):
    judged_move(moved_read(world, how, move_entry(changed=changed)), fine)


@pytest.mark.parametrize("how", list(HOLDERS))
@pytest.mark.parametrize(("intent", "fine"), [(60, False), (51, False), (49, False), (48, True), (47, True)],
                         ids=["after the deployment was created", "a second before it", "a second after the ref change", "at the ref change",
                              "before the ref change"])
def test_a_recorded_intent_after_the_ref_change_gives_no_record(world, how, intent, fine):
    judged_move(moved_read(world, how, move_entry(), at=T(intent)), fine)


@pytest.mark.parametrize("how", list(HOLDERS))
@pytest.mark.parametrize(("seen", "fine"), [(20, False), (46, False), (47, False), (48, True), (49, True), (50, True)],
                         ids=["28 seconds before the ref change", "2 seconds before", "a second before", "at the ref change", "a second after",
                              "2 seconds after"])
def test_a_confirmation_observed_before_the_ref_change_it_reports_gives_no_record(world, how, seen, fine):
    judged_move(moved_read(world, how, move_entry(n=seen, changed=48)), fine)


BAD_SOURCES = {"missing": DROP, "null": None, "empty": "", "with a space": "live ref", "with a tab": "live\tref", "with a newline": "live-ref\n",
               "over 200 characters": "s" * 201, "a number": 5, "a list": ["live-ref"], "non-ASCII": "live-réf", "a NUL": "live\x00ref",
               "a DEL": "live\x7fref"}
GOOD_SOURCES = {"one visible character": "!", "the last visible character": "~", "200 characters": "s" * 200}
BAD_OBSERVED = {
    "missing": DROP, "null": None, "empty": "", "text": "yesterday", "a fraction": "2026-12-01T10:00:50.5Z", "no zone": "2026-12-01T10:00:50",
    "an offset": "2026-12-01T10:00:50+00:00", "a space": "2026-12-01 10:00:50Z", "lowercase z": "2026-12-01T10:00:50z",
    "month 13": "2026-13-01T10:00:50Z", "February 30": "2026-02-30T10:00:50Z", "hour 24": "2026-12-01T24:00:50Z", "second 60": "2026-12-01T10:00:60Z",
    "year 1969": "1969-12-31T23:59:59Z", "a number": 1796119250, "a boolean": True, "a list": [T(50)], "wide digits": "２０２６-12-01T10:00:50Z",
    "a newline": T(50) + "\n",
}


@pytest.mark.parametrize("how", list(HOLDERS))
@pytest.mark.parametrize("source", BAD_SOURCES.values(), ids=BAD_SOURCES.keys())
def test_a_confirmation_without_a_valid_source_gives_no_record(world, how, source):
    unproved(moved_read(world, how, altered("source", source)))


@pytest.mark.parametrize("how", list(HOLDERS))
@pytest.mark.parametrize("source", GOOD_SOURCES.values(), ids=GOOD_SOURCES.keys())
def test_a_confirmation_with_any_valid_source_token_is_taken(world, how, source):
    recorded(moved_read(world, how, altered("source", source)))


@pytest.mark.parametrize("how", list(HOLDERS))
@pytest.mark.parametrize("seen", BAD_OBSERVED.values(), ids=BAD_OBSERVED.keys())
def test_a_confirmation_without_a_valid_observed_time_gives_no_record(world, how, seen):
    unproved(moved_read(world, how, altered("at", seen)))


UNISSUED = {"nothing issued": [], "only publish": ["publish"], "publish before the move": ["publish", "move_live"],
            "the move twice": ["move_live", "move_live"], "text": "move_live", "a tuple": ("move_live",), "null": None, "missing": DROP}
ISSUED = {"the move": ["move_live"], "the move and then publish": ["move_live", "publish"]}


@pytest.mark.parametrize("how", list(HOLDERS))
@pytest.mark.parametrize("issued", UNISSUED.values(), ids=UNISSUED.keys())
def test_an_entry_that_never_issued_move_live_gives_no_record(world, how, issued):
    unproved(moved_read(world, how, move_entry(), issued=issued))


@pytest.mark.parametrize("how", list(HOLDERS))
@pytest.mark.parametrize("issued", ISSUED.values(), ids=ISSUED.keys())
def test_an_entry_that_issued_move_live_in_the_checkers_order_is_taken(world, how, issued):
    recorded(moved_read(world, how, move_entry(), issued=issued))


DEFECT_MOVES = {
    "a ref change before the intent": (move_entry(changed=44), {}),
    "an intent after the ref change": (move_entry(), {"at": T(49)}),
    "a confirmation observed before the ref change": (move_entry(n=47, changed=48), {}),
    "a confirmation without a source": (altered("source", DROP), {}),
    "a confirmation without an observed time": (altered("at", DROP), {}),
    "an entry that never issued move_live": (move_entry(), {"issued": []}),
}
DEFECTS = {f"{name}, {how}": (how, move, over) for name, (move, over) in DEFECT_MOVES.items() for how in HOLDERS}


@pytest.mark.parametrize("defect", DEFECTS.values(), ids=DEFECTS.keys())
def test_each_defect_gives_no_record_for_the_deployment_of_the_merge(world, defect):
    how, move, over = defect
    unproved(moved_read(world, how, move, **over))


@pytest.mark.parametrize("defect", DEFECTS.values(), ids=DEFECTS.keys())
def test_a_negative_read_is_independent_of_the_move_whatever_its_defects(world, defect):
    how, move, over = defect
    assert moved_read(world, how, move, rows=prior(3), **over) == reader.Reading(expected("absent"), None)


@pytest.mark.parametrize("stage", ["intent", "moved", "published", "verified"])
@pytest.mark.parametrize("defect", DEFECTS.values(), ids=DEFECTS.keys())
def test_a_defective_confirmation_leaves_the_slot_empty_and_the_checker_stops_on_the_missing_operation(world, defect, stage):
    how, move, over = defect
    reading = moved_read(world, how, move, **over)
    unproved(reading)
    decision = checked(stage, reading)
    stopped(decision, "stopped_missing_authority_or_proof", "operation")
    assert decision.evidence["missing"] == ["operation"]


# --- 29. the token is checked once, at the final record boundary, in every variable value of every record (finding F5; point 7) ---

PATHS = {
    "a success": ([row(1)] + prior(3), expected("succeeded", result_of())),
    "a failure": ([row(1, stage=("build", "failure"))] + prior(3), expected("failed", result_of(finished=T(66)))),
    "a running deployment": ([row(1, stage=("build", "active"))] + prior(3), expected("running")),
    "a queued deployment": ([row(1, stage=("queued", "active"))] + prior(3), expected("queued")),
    "no deployment of the merge": (prior(3), expected("absent")),
}
VARIABLE = ("attempt", "at", "operation", "account", "environment")
PIECES = {"all of it": lambda text: text, "its first character": lambda text: text[:1], "its last character": lambda text: text[-1:],
          "its middle": lambda text: text[1:-1]}
ORDINARY = {"40 hex digits": sha(0xDEADBEEF), "53 characters": "cfat_" + "A1b2C3d4E5f6G7h8" * 3, "the default synthetic token": TOKEN}
PLANTED = "planted-credential-7f3a9c41"


def variable_values(record: dict) -> dict:
    """The values of a record that come from the entry, the clock, the configuration or the provider: not the label or the state."""
    return {**{name: record[name] for name in VARIABLE},
            **{f"result.{name}": value for name, value in (record["result"] or {}).items() if value is not None}}


FIELDS = [(path, field) for path, (_, record) in PATHS.items() for field in variable_values(record)]
FIELD_IDS = [f"{path}, {field}" for path, field in FIELDS]


def plant(world, field: str, token: str) -> None:
    """Make the record the reader has just built carry `token` in `field`, as if every earlier step had let it through."""
    real = reader._frame

    def frame(*args: object, **kwargs: object) -> dict:
        record = real(*args, **kwargs)
        (record["result"] if field.startswith("result.") else record)[field.removeprefix("result.")] = f"x-{token}-y"
        return record

    world.monkeypatch.setattr(reader, "_frame", frame)


def test_the_table_covers_every_variable_value_of_every_kind_of_record():
    assert set(variable_values(PATHS["a success"][1])) == {*VARIABLE, *(f"result.{name}" for name in result_of())}
    assert set(variable_values(PATHS["a failure"][1])) == set(variable_values(PATHS["a success"][1]))
    assert set(variable_values(PATHS["a running deployment"][1])) == set(variable_values(PATHS["no deployment of the merge"][1])) == set(VARIABLE)
    assert len(ORDINARY["53 characters"]) == 53 and len(ORDINARY["40 hex digits"]) == 40 and ORDINARY["40 hex digits"] != MERGE


@pytest.mark.parametrize("piece", PIECES.values(), ids=PIECES.keys())
@pytest.mark.parametrize(("path", "field"), FIELDS, ids=FIELD_IDS)
def test_a_token_found_in_any_variable_value_of_any_record_gives_no_record(world, path, field, piece):
    rows, record = PATHS[path]
    token = piece(variable_values(record)[field])
    assert token and token in variable_values(record)[field]
    refused(with_token(world, token.encode(), rows), "hosting_body_malformed")


@pytest.mark.parametrize("path", PATHS)
def test_a_token_equal_to_the_merge_gives_no_record_on_every_path_and_appears_nowhere(world, capsys, path):
    reading = with_token(world, MERGE.encode(), PATHS[path][0])
    refused(reading, "hosting_body_malformed")
    assert world.wire.headers()["authorization"] == "Bearer " + MERGE
    printed = capsys.readouterr()
    assert MERGE not in "\n".join([repr(reading), log_text(world.caplog), printed.out, printed.err, repr(world.commands)])


@pytest.mark.parametrize(("path", "field"), FIELDS, ids=FIELD_IDS)
def test_a_token_that_reaches_any_field_of_the_built_record_is_stopped_at_the_boundary(world, path, field):
    plant(world, field, PLANTED)
    reading = with_token(world, PLANTED.encode(), PATHS[path][0])
    refused(reading, "hosting_body_malformed")
    assert PLANTED not in repr(reading)


@pytest.mark.parametrize(("path", "field"), FIELDS, ids=FIELD_IDS)
def test_the_same_plant_without_the_token_in_it_is_returned_so_the_boundary_checks_containment(world, path, field):
    plant(world, field, PLANTED)
    reading = with_token(world, TOKEN.encode(), PATHS[path][0])
    assert reading.reason is None and f"x-{PLANTED}-y" in variable_values(reading.operation)[field]


@pytest.mark.parametrize("token", ORDINARY.values(), ids=ORDINARY.keys())
@pytest.mark.parametrize("path", PATHS)
def test_an_ordinary_token_leaves_the_record_of_every_path_unchanged(world, path, token):
    rows, record = PATHS[path]
    assert with_token(world, token.encode(), rows) == reader.Reading(record, None)
    assert world.wire.headers()["authorization"] == "Bearer " + token


@pytest.mark.parametrize("path", PATHS)
def test_the_fixed_source_label_and_the_state_name_are_not_checked(world, path):
    rows, record = PATHS[path]
    for token in ("cloudflare-pages-list", record["state"]):
        assert with_token(world, token.encode(), rows) == reader.Reading(record, None)


@pytest.mark.parametrize("stage", ["intent", "moved", "published", "verified"])
def test_a_refused_merge_token_on_the_absent_path_leaves_the_real_checker_no_operation(world, stage):
    reading = with_token(world, MERGE.encode(), prior(3))
    refused(reading, "hosting_body_malformed")
    decision = checked(stage, reading)
    stopped(decision, "stopped_missing_authority_or_proof", "operation")
    assert decision.evidence["missing"] == ["operation"]


# --- 30. a close that fails is inside the fixed-result boundary: only a fixed reason leaves, and an earlier outcome stands (finding F6; points 7, 14) ---

CLOSE_FAILURES = {
    "a timeout": (TimeoutError("close timed out"), "hosting_timeout"),
    "a socket timeout": (socket.timeout("close timed out"), "hosting_timeout"),
    "an OS error": (OSError(5, "close failed"), "hosting_read_error"),
    "a connection reset": (ConnectionResetError(104, "reset while closing"), "hosting_read_error"),
    "a broken pipe": (BrokenPipeError(32, "broken while closing"), "hosting_read_error"),
    "a TLS error": (ssl.SSLError(1, "bad close notify"), "hosting_read_error"),
    "an unexpected error": (RuntimeError("odd close"), "hosting_read_error"),
    "a multibyte message": (OSError(5, "naïve 日本語 close"), "hosting_read_error"),
    "a NUL in the message": (OSError(5, "close\x00failed"), "hosting_read_error"),
    "an empty message": (OSError(5, ""), "hosting_read_error"),
}
GOOD_PAGE = http_bytes(body_of([row(1)] + prior(3)))


def closing_badly(error: BaseException, data: bytes = GOOD_PAGE) -> Reply:
    return Reply(data, close_error=error)


def test_the_page_the_close_fixtures_use_is_a_record_when_the_close_is_fine(world):
    world.wire.queue(Reply(GOOD_PAGE))
    assert world.read().operation == expected("succeeded", result_of())


@pytest.mark.parametrize(("error", "reason"), CLOSE_FAILURES.values(), ids=CLOSE_FAILURES.keys())
def test_a_close_that_fails_after_a_normal_page_gives_a_fixed_reason_and_no_record(world, error, reason):
    world.wire.queue(closing_badly(error))
    refused(world.read(), reason)
    assert world.wire.connects == 1 and world.wire.closed == len(world.wire.sockets) == 1


@pytest.mark.parametrize(("error", "reason"), CLOSE_FAILURES.values(), ids=CLOSE_FAILURES.keys())
def test_a_close_that_fails_after_a_later_page_voids_the_read_with_the_match_in_hand(world, error, reason):
    first, last = listing([row(1)] + prior(49))
    world.wire.queue(*served(first), closing_badly(error, http_bytes(last)))
    refused(world.read(), reason)
    assert world.wire.connects == 2 and world.wire.closed == len(world.wire.sockets) == 2


@pytest.mark.parametrize(("error", "reason"), CLOSE_FAILURES.values(), ids=CLOSE_FAILURES.keys())
def test_a_close_that_fails_after_the_first_of_two_pages_stops_the_read_there(world, error, reason):
    first = listing([row(1)] + prior(49))[0]
    world.wire.queue(closing_badly(error, http_bytes(first)), *served(listing([row(1)] + prior(49))[1]))
    refused(world.read(), reason)
    assert world.wire.connects == 1 and world.wire.closed == 1


@pytest.mark.parametrize(("error", "reason"), CLOSE_FAILURES.values(), ids=CLOSE_FAILURES.keys())
def test_a_close_that_fails_while_the_response_is_taken_is_part_of_the_same_boundary(world, error, reason):
    page = http_bytes(body_of([row(1)] + prior(3)), headers=("Connection: close",))
    world.wire.queue(closing_badly(error, page))
    refused(world.read(), reason)
    assert world.wire.closed == len(world.wire.sockets) == 1


@pytest.mark.parametrize("close_error", [OSError(5, "close failed"), TimeoutError("close timed out")], ids=["an OS error", "a timeout"])
@pytest.mark.parametrize(("reply", "reason"), FAILURES.values(), ids=FAILURES.keys())
def test_a_close_that_fails_after_an_earlier_outcome_never_replaces_it(world, reply, reason, close_error):
    world.wire.queue(replace(reply, close_error=close_error), *served(*listing(prior(30))))
    refused(world.read(), reason)
    assert world.wire.connects == 1 and world.wire.closed == len(world.wire.sockets)


@pytest.mark.parametrize("close_error", [OSError(5, "close failed"), TimeoutError("close timed out")], ids=["an OS error", "a timeout"])
@pytest.mark.parametrize("reply", BODY_FAILURES.values(), ids=BODY_FAILURES.keys())
def test_a_close_that_fails_after_a_malformed_body_leaves_the_body_reason(world, reply, close_error):
    world.wire.queue(replace(reply, close_error=close_error))
    refused(world.read(), "hosting_body_malformed")
    assert world.wire.closed == len(world.wire.sockets) == 1


@pytest.mark.parametrize(("error", "reason"), CLOSE_FAILURES.values(), ids=CLOSE_FAILURES.keys())
def test_a_failed_close_after_a_normal_page_leaves_only_a_refusal_without_context_or_text(world, error, reason):
    world.wire.queue(closing_badly(error))
    with pytest.raises(reader._Refusal) as caught:
        reader._read_list(ACCOUNT, TOKEN)
    refusal = caught.value
    assert (refusal.args, refusal.reason) == ((reason,), reason)
    assert refusal.__cause__ is None and refusal.__context__ is None and not refusal.__suppress_context__
    assert str(error) not in repr(refusal) and world.wire.closed == 1


@pytest.mark.parametrize("stage", ["intent", "moved", "published", "verified"])
def test_a_failed_close_leaves_the_real_checker_no_operation(world, stage):
    world.wire.queue(closing_badly(OSError(5, "close failed")))
    reading = world.read()
    refused(reading, "hosting_read_error")
    stopped(checked(stage, reading), "stopped_missing_authority_or_proof", "operation")


# --- 31. the matches of the merge are counted before any of them is parsed (finding F7; points 9, 10) ---

UNPARSEABLE = {
    "an unavailable latest stage": {"latest_stage": None},
    "a missing latest stage": {"latest_stage": DROP},
    "a latest stage that is not an object": {"latest_stage": "deploy"},
    "stages that are not a list": {"stages": "none"},
    "a stage that is not an object": {"stages.1": "initialize"},
    "a stage listed twice": {"stages.2.name": "initialize"},
    "an unreadable creation time": {"created_on": "yesterday"},
    "a missing creation time": {"created_on": DROP},
    "an unreadable stage time": {"stages.1.started_on": "soon"},
    "a stage time after the read": {"stages.4.ended_on": Z(81), "latest_stage.ended_on": Z(81)},
    "a stage that began before the row was created": {"stages.1.started_on": Z(51)},
    "a stage that ends before it begins": {"stages.1.ended_on": Z(59)},
    "a later stage that began before an earlier one ended": {"stages.3.started_on": Z(61)},
}
ORDERS = [True, False]
ORDER_IDS = ["the defective row first", "the defective row last"]


def defective(n: int, changes: dict, **over: object) -> dict:
    return edit(row(n, **over), changes)


@pytest.mark.parametrize("changes", UNPARSEABLE.values(), ids=UNPARSEABLE.keys())
def test_each_defect_of_the_table_alone_is_a_malformed_body_for_the_one_match(world, changes):
    refused(world.read_list([defective(1, changes)] + prior(3)), "hosting_body_malformed")


@pytest.mark.parametrize("first", ORDERS, ids=ORDER_IDS)
@pytest.mark.parametrize("evidence", [DEFAULT, None], ids=["with evidence", "without evidence"])
@pytest.mark.parametrize("changes", UNPARSEABLE.values(), ids=UNPARSEABLE.keys())
def test_two_deployments_of_the_merge_are_ambiguous_when_one_cannot_be_parsed(world, changes, evidence, first):
    pair = [defective(2, changes), row(1)] if first else [row(1), defective(2, changes)]
    refused(world.read_list(pair + prior(3), evidence=evidence), "hosting_deployment_ambiguous")


@pytest.mark.parametrize("first", ORDERS, ids=ORDER_IDS)
@pytest.mark.parametrize("changes", UNPARSEABLE.values(), ids=UNPARSEABLE.keys())
def test_two_deployments_of_the_merge_on_different_pages_are_ambiguous_when_one_cannot_be_parsed(world, changes, first):
    good, bad = row(1), defective(2, changes)
    refused(world.read_list(([bad] + prior(30, 300) + [good]) if first else ([good] + prior(30, 300) + [bad])), "hosting_deployment_ambiguous")


def test_two_deployments_of_the_merge_that_both_cannot_be_parsed_are_ambiguous(world):
    first, second = defective(1, {"latest_stage": None}), defective(2, {"created_on": "yesterday"})
    refused(world.read_list([first, second] + prior(3)), "hosting_deployment_ambiguous")
    refused(world.read_list([second, first] + prior(3)), "hosting_deployment_ambiguous")


def test_three_deployments_of_the_merge_are_ambiguous_with_one_that_cannot_be_parsed(world):
    refused(world.read_list([row(1), defective(2, {"latest_stage": None}), row(3)] + prior(3)), "hosting_deployment_ambiguous")


@pytest.mark.parametrize("first", ORDERS, ids=["the selected row first", "the selected row last"])
@pytest.mark.parametrize("changes", UNPARSEABLE.values(), ids=UNPARSEABLE.keys())
def test_a_selected_row_that_cannot_be_parsed_and_shares_its_short_id_is_ambiguous(world, changes, first):
    selected, other = defective(1, changes), row(2, sha(0xB2), short_id=short(1))
    refused(world.read_list(([selected, other] if first else [other, selected]) + prior(3)), "hosting_deployment_ambiguous")


@pytest.mark.parametrize("first", ORDERS, ids=["the selected row first", "the selected row last"])
@pytest.mark.parametrize("changes", UNPARSEABLE.values(), ids=UNPARSEABLE.keys())
def test_the_row_that_only_shares_the_short_id_is_never_parsed(world, changes, first):
    selected, other = row(1), defective(2, changes, commit=sha(0xB2), short_id=short(1))
    refused(world.read_list(([selected, other] if first else [other, selected]) + prior(3)), "hosting_deployment_ambiguous")


IDENTITY_DEFECTS = {
    "an id that is not a UUID": ({"id": "not-a-uuid"}, "hosting_body_malformed"),
    "a missing id": ({"id": DROP}, "hosting_body_malformed"),
    "the id of the first match again": ({"id": uuid(1)}, "hosting_list_incomplete"),
    "a short id that is not a short id": ({"short_id": "zzzzzzzz"}, "hosting_body_malformed"),
    "a missing environment": ({"environment": DROP}, "hosting_body_malformed"),
    "another environment": ({"environment": "preview"}, "hosting_scope_unproved"),
    "another project": ({"project_name": "other-project"}, "hosting_scope_unproved"),
}


@pytest.mark.parametrize("first", ORDERS, ids=["the defective row first", "the defective row last"])
@pytest.mark.parametrize(("changes", "reason"), IDENTITY_DEFECTS.values(), ids=IDENTITY_DEFECTS.keys())
def test_a_second_match_without_a_usable_identity_voids_the_list_before_the_matches_are_counted(world, changes, reason, first):
    second = defective(2, changes)
    refused(world.read_list(([second, row(1)] if first else [row(1), second]) + prior(3)), reason)


PARSES = {
    "two good matches": ([row(1), row(2)] + prior(3), 0),
    "a good match and an unparseable one": ([row(1), defective(2, {"latest_stage": None})] + prior(3), 0),
    "an unparseable match and a good one": ([defective(2, {"latest_stage": None}), row(1)] + prior(3), 0),
    "a selected row and another row of its short id": ([row(1), row(2, sha(0xB2), short_id=short(1))] + prior(3), 0),
    "no match": (prior(3), 0),
    "one match": ([row(1)] + prior(3), 1),
    "one unparseable match": ([defective(1, {"latest_stage": None})] + prior(3), 1),
}


@pytest.mark.parametrize(("rows", "calls"), PARSES.values(), ids=PARSES.keys())
def test_a_row_is_parsed_only_when_it_is_the_one_match_of_the_merge(world, rows, calls):
    seen, real = [], reader._parse_deployment
    world.monkeypatch.setattr(reader, "_parse_deployment", lambda found, now: seen.append(found["id"]) or real(found, now))
    world.read_list(rows)
    assert seen == [uuid(1)] * calls


# --- 32. provider times: any valid UTC spelling, compared exactly; the receipt's own format is unchanged (finding F8; point 11) ---

CAP = 30
ZONES = {"Z": "Z", "a zero offset": "+00:00"}
ZONE_PAIRS = {"Z and Z": ("Z", "Z"), "Z and an offset": ("Z", "+00:00"), "an offset and Z": ("+00:00", "Z"),
              "an offset and an offset": ("+00:00", "+00:00")}


def spelled(second: int, fraction: str = "", zone: str = "Z") -> str:
    """T(second) written with `fraction` (the digits after the point) and `zone`."""
    return T(second)[:-1] + ("." + fraction if fraction else "") + zone


SLOTS = {
    "the creation time": (lambda r, v: timed(r, created=v), 52),
    "the initialize start": (lambda r, v: timed(r, started=v), 60),
    "the final stage end": (lambda r, v: timed(r, ended=v), 70),
    "a clone start": (lambda r, v: edit(r, {"stages.2.started_on": v}), 62),
    "a build end": (lambda r, v: edit(r, {"stages.3.ended_on": v}), 65),
    "the latest stage start": (lambda r, v: edit(r, {"latest_stage.started_on": v, "stages.4.started_on": v}), 66),
}
FRACTIONS = {"no fraction": "", "one digit": "5", "nine digits": "123456789", "ten digits": "1234567890",
             "twelve digits": "123456789012", "the cap": "9" * CAP}


@pytest.mark.parametrize("zone", ZONES.values(), ids=ZONES.keys())
@pytest.mark.parametrize("fraction", FRACTIONS.values(), ids=FRACTIONS.keys())
@pytest.mark.parametrize("slot", SLOTS.values(), ids=SLOTS.keys())
def test_a_valid_utc_spelling_of_a_provider_time_is_taken_and_emitted_in_whole_seconds(world, slot, fraction, zone):
    setter, second = slot
    reading = world.read_list([setter(row(1), spelled(second, fraction, zone))] + prior(3))
    assert reading == reader.Reading(expected("succeeded", result_of()), None)


def test_the_two_spellings_the_review_named_are_taken_on_the_success_fixture(world):
    offset = edit(row(1), {"stages.1.started_on": "2026-12-01T10:01:00+00:00"})
    assert world.read_list([offset] + prior(3)) == reader.Reading(expected("succeeded", result_of()), None)
    ten = edit(row(1), {"stages.1.started_on": "2026-12-01T10:01:00.1234567890Z"})
    assert world.read_list([ten] + prior(3)) == reader.Reading(expected("succeeded", result_of()), None)


def test_every_time_of_a_row_may_use_the_offset_spelling_at_once(world):
    source = edit(row(1), {
        "created_on": Z(52, ".845202").replace("Z", "+00:00"),
        **{f"stages.{i}.{field}": value.replace("Z", "+00:00") for i, stage in enumerate(row(1)["stages"])
           for field, value in (("started_on", stage["started_on"]), ("ended_on", stage["ended_on"])) if value is not None},
        **{f"latest_stage.{field}": row(1)["latest_stage"][field].replace("Z", "+00:00") for field in ("started_on", "ended_on")},
    })
    assert world.read_list([source] + prior(3)) == reader.Reading(expected("succeeded", result_of()), None)


EQUAL_SPELLINGS = {
    "a fraction and the same fraction padded": (spelled(60, "5"), spelled(60, "500000000000", "+00:00")),
    "a whole second and a zero fraction": (spelled(60), spelled(60, "0" * CAP, "+00:00")),
    "nine digits and thirty digits": (spelled(60, "123456789"), spelled(60, "123456789" + "0" * 21, "+00:00")),
    "an offset and Z": (spelled(60, "25", "+00:00"), spelled(60, "250", "Z")),
}


@pytest.mark.parametrize(("early", "late"), EQUAL_SPELLINGS.values(), ids=EQUAL_SPELLINGS.keys())
def test_equal_instants_in_different_spellings_are_in_order_either_way(world, early, late):
    for created, started in ((early, late), (late, early)):
        assert world.read_list([timed(row(1), created=created, started=started)] + prior(3)).reason is None


ORDER_RELATIONS = {
    "the creation before the initialize start": (lambda r, lo, hi: timed(r, created=lo, started=hi), 60),
    "a stage start before its end": (lambda r, lo, hi: edit(r, {"stages.1.started_on": lo, "stages.1.ended_on": hi}), 61),
    "an earlier stage end before the next stage start": (lambda r, lo, hi: edit(r, {"stages.1.ended_on": lo, "stages.2.started_on": hi}), 62),
    "the build end before the deploy start": (lambda r, lo, hi: edit(
        r, {"stages.3.ended_on": lo, "stages.4.started_on": hi, "latest_stage.started_on": hi}), 66),
    "the latest stage start before its end": (lambda r, lo, hi: edit(
        r, {"stages.4.started_on": lo, "latest_stage.started_on": lo, "stages.4.ended_on": hi, "latest_stage.ended_on": hi}), 68),
}
DIGITS = {"the tenth fraction digit": 10, "the twelfth fraction digit": 12, "the thirtieth fraction digit": CAP}


@pytest.mark.parametrize("zones", ZONE_PAIRS.values(), ids=ZONE_PAIRS.keys())
@pytest.mark.parametrize("digits", DIGITS.values(), ids=DIGITS.keys())
@pytest.mark.parametrize("relation", ORDER_RELATIONS.values(), ids=ORDER_RELATIONS.keys())
def test_times_that_differ_only_in_the_last_digit_are_ordered_exactly_in_every_relation(world, relation, digits, zones):
    make, second = relation
    low, high = "0" * digits, "0" * (digits - 1) + "1"
    lo, hi, same = spelled(second, low, zones[0]), spelled(second, high, zones[1]), spelled(second, low, zones[1])
    for before, after in ((lo, hi), (lo, same)):
        ordered = world.read_list([make(row(1), before, after)] + prior(3))
        assert (ordered.reason, ordered.operation["state"]) == (None, "succeeded")
    refused(world.read_list([make(row(1), hi, lo)] + prior(3)), "hosting_body_malformed")


@pytest.mark.parametrize("zone", ZONES.values(), ids=ZONES.keys())
@pytest.mark.parametrize("digits", [10, 12, CAP], ids=["ten digits", "twelve digits", "the cap"])
def test_a_creation_time_in_the_last_digit_before_the_ref_change_is_not_this_attempts(world, digits, zone):
    move = moved_at(None, 48)
    unproved(world.read_list([timed(row(1), created=spelled(47, "9" * digits, zone))] + prior(3), **move))
    recorded(world.read_list([timed(row(1), created=spelled(48, "0" * digits, zone))] + prior(3), **move))
    recorded(world.read_list([timed(row(1), created=spelled(48, "0" * (digits - 1) + "1", zone))] + prior(3), **move))


@pytest.mark.parametrize("zone", ZONES.values(), ids=ZONES.keys())
@pytest.mark.parametrize("microseconds", [0, 999999], ids=["a whole-second clock", "a clock with microseconds"])
@pytest.mark.parametrize("digits", [10, 12, CAP], ids=["ten digits", "twelve digits", "the cap"])
def test_a_time_in_the_last_digit_after_the_read_is_a_malformed_body(world, digits, microseconds, zone):
    world.now += timedelta(microseconds=microseconds)
    clock = f"{microseconds:06d}".ljust(digits, "0")
    after = f"{microseconds:06d}".ljust(digits - 1, "0")[: digits - 1] + "1"
    assert world.read_list([timed(row(1), ended=spelled(80, clock, zone))] + prior(3)).reason is None
    refused(world.read_list([timed(row(1), ended=spelled(80, after, zone))] + prior(3)), "hosting_body_malformed")


BEYOND = {"one past the cap": "1" * (CAP + 1), "twice the cap": "1" * (2 * CAP), "5000 digits": "1" * 5000,
          "200000 digits": "1" * 200_000}


@pytest.mark.parametrize("zone", ZONES.values(), ids=ZONES.keys())
@pytest.mark.parametrize("fraction", BEYOND.values(), ids=BEYOND.keys())
@pytest.mark.parametrize("slot", SLOTS.values(), ids=SLOTS.keys())
def test_a_fraction_longer_than_the_cap_is_a_malformed_body(world, slot, fraction, zone):
    setter, second = slot
    refused(world.read_list([setter(row(1), spelled(second, fraction, zone))] + prior(3)), "hosting_body_malformed")


PLATFORM_SPELLINGS = {
    "a zero offset": T(45)[:-1] + "+00:00", "a fraction": T(45)[:-1] + ".5Z", "ten fraction digits": T(45)[:-1] + ".1234567890Z",
    "a fraction and an offset": T(45)[:-1] + ".5+00:00",
}


@pytest.mark.parametrize("spelling", PLATFORM_SPELLINGS.values(), ids=PLATFORM_SPELLINGS.keys())
def test_the_intent_time_keeps_the_receipts_whole_second_form(world, spelling):
    refused(world.read_list([row(1)] + prior(3), entry=entry_for(at=spelling)), "hosting_input_unbound")


@pytest.mark.parametrize("spelling", [s.replace("T10:00:45", "T10:00:48") for s in PLATFORM_SPELLINGS.values()], ids=PLATFORM_SPELLINGS.keys())
def test_the_ref_change_time_keeps_the_receipts_whole_second_form(world, spelling):
    move = move_entry(changed_at=spelling)
    refused(world.read_list([row(1)] + prior(3), entry=entry_for(move=move), evidence=evidence_for(binding=bound(move=move))),
            "hosting_input_unbound")


EPOCH = "1970-01-01T00:00:00Z"
EPOCH_SPELLINGS = {"whole seconds": EPOCH, "a zero offset": "1970-01-01T00:00:00+00:00", "one zero digit": "1970-01-01T00:00:00.0Z",
                   "the cap of zeros and an offset": "1970-01-01T00:00:00." + "0" * CAP + "+00:00"}


@pytest.mark.parametrize("spelling", EPOCH_SPELLINGS.values(), ids=EPOCH_SPELLINGS.keys())
@pytest.mark.parametrize("slot", SLOTS.values(), ids=SLOTS.keys())
def test_a_provider_time_at_the_epoch_in_any_spelling_is_a_known_time_before_the_attempt(world, slot, spelling):
    setter, second = slot
    reading = world.read_list([setter(row(1), spelling)] + prior(3))
    refused(reading, "hosting_attempt_unproved" if setter is SLOTS["the creation time"][0] else "hosting_body_malformed")


@pytest.mark.parametrize("spelling", EPOCH_SPELLINGS.values(), ids=EPOCH_SPELLINGS.keys())
def test_an_attempt_whose_every_time_is_the_epoch_is_in_order_and_is_read(world, spelling):
    changes = {"created_on": spelling, "latest_stage.started_on": spelling, "latest_stage.ended_on": spelling}
    for index in range(len(WORK)):
        changes[f"stages.{index}.started_on"] = changes[f"stages.{index}.ended_on"] = spelling
    move = move_entry(at=EPOCH, changed_at=EPOCH)
    reading = world.read_list([edit(row(1), changes)] + prior(3), entry=entry_for(at=EPOCH, move=move),
                              evidence=evidence_for(binding=bound(move=move)))
    assert reading == reader.Reading(expected("succeeded", result_of(started=EPOCH, finished=EPOCH)), None)


# --- 33. a response that announces Connection: close is detached by http.client, so the reader closes it itself: a close that fails is one fixed reason (round 3 finding 3; points 7, 14) ---

DETACHING = "Connection: close"


def detaching(reply: Reply, error: BaseException | None = None) -> Reply:
    """The same answer announcing Connection: close, so http.client hands the response over and keeps no hold on it.
    Closing the response's own stream raises `error` (nothing when it is None); closing the socket is fine."""
    head, delimiter, rest = reply.data.partition(b"\r\n\r\n")
    assert delimiter, "an answer with a header block"
    return replace(reply, data=head + b"\r\n" + DETACHING.encode() + delimiter + rest, stream_close_error=error)


def detached_list(world, rows: list, error: BaseException | None = None, at: int | None = None) -> None:
    """Serve the list with every page announcing Connection: close; only page `at` (the last by default) fails to close."""
    bodies = listing(rows)
    at = len(bodies) if at is None else at
    world.wire.queue(*[detaching(ok(body), error if number == at else None) for number, body in enumerate(bodies, 1)])


def cause_of(error: BaseException, cause: BaseException) -> BaseException:
    error.__cause__ = cause
    return error


def close_reason(error: BaseException) -> str:
    return "hosting_timeout" if isinstance(error, TimeoutError) else "hosting_read_error"


def leaked(text: str) -> list:
    return [part for secret in (TOKEN, SECRET) for i in range(len(secret) - 11) if (part := secret[i:i + 12]) in text]


class Closes:
    """What the reader itself asks to be closed, as (page, what, outcome) in call order. The library's own closes inside
    getresponse() are left out. Every response handed over is kept here, so only an explicit close can close it."""

    def __init__(self):
        self.answers: list = []
        self.events: list = []
        self.inside = False

    def note(self, what: str, outcome: str) -> None:
        if not self.inside:
            self.events.append((len(self.answers), what, outcome))


@pytest.fixture
def closes(world, monkeypatch):
    log = Closes()
    getresponse, close_response, close_exchange = http.client.HTTPConnection.getresponse, http.client.HTTPResponse.close, reader._Exchange.close

    def handing_over(connection):
        log.inside = True
        try:
            answer = getresponse(connection)
        finally:
            log.inside = False
        log.answers.append(answer)
        return answer

    def watching(what: str, real):
        def close(self):
            outcome = "raised"
            try:
                real(self)
                outcome = "closed"
            finally:
                if what == "connection" or any(self is held for held in log.answers):
                    log.note(what, outcome)
        return close

    monkeypatch.setattr(http.client.HTTPConnection, "getresponse", handing_over)
    monkeypatch.setattr(http.client.HTTPResponse, "close", watching("response", close_response))
    monkeypatch.setattr(reader._Exchange, "close", watching("connection", close_exchange))
    yield log
    for answer in log.answers:
        try:
            close_response(answer)
        except Exception:
            pass


STREAM_CLOSE_ERRORS = {
    **{name: error for name, (error, _) in CLOSE_FAILURES.items()},
    "an error that echoes the token": OSError(5, echo("close")),
    "a timeout that echoes the token": TimeoutError(echo("close")),
    "an error with a negative number": OSError(-1, "negative close"),
    "an error with the number zero": OSError(0, "zero close"),
    "an error with no arguments": OSError(),
    "a timeout with no message": TimeoutError(),
    "an error with a cause": cause_of(OSError(5, "close failed"), RuntimeError(echo("cause"))),
}
TIMEOUT_ERRORS = {name: error for name, error in STREAM_CLOSE_ERRORS.items() if isinstance(error, TimeoutError)}
READ_ERRORS = {name: error for name, error in STREAM_CLOSE_ERRORS.items() if not isinstance(error, TimeoutError)}
CLOSE_PAIR = {"an OS error": OSError(5, "close failed"), "a timeout": TimeoutError("close timed out")}
CHECKED_ERRORS = {name: STREAM_CLOSE_ERRORS[name] for name in
                  ("an OS error", "a timeout", "an error that echoes the token", "a multibyte message", "a NUL in the message", "an empty message")}
DETACHED_LISTS = {"a page with the match": [row(1)] + prior(3), "a page without it": prior(3), "a list with no row": [],
                  "two pages without it": prior(30)}
ABSENCES = {name: rows for name, rows in DETACHED_LISTS.items() if name != "a page with the match"}
DETACHED_FRAMES = {
    "a declared length": lambda page: http_bytes(page, headers=(DETACHING,)),
    "chunks": lambda page: message(CHUNKED, DETACHING, wire=chunks(page)).data,
    "no length at all": until_close,
    "an HTTP/1.0 answer": lambda page: message(f"Content-Length: {len(page)}", wire=page, version="HTTP/1.0").data,
}
PERSISTENT_FRAMES = {"a declared length": http_bytes, "chunks": chunked}
DETACHED_PAGES = {
    "the page of the match": (MATCH_PAGE, expected("succeeded", result_of())),
    "a page with multibyte and NUL text": (MULTIBYTE_PAGE, expected("succeeded", result_of())),
    "an empty page": (EMPTY_PAGE, expected("absent")),
}
DETACHED_EARLIER = {
    **{name: FAILURES[name] for name in ("429", "401", "403", "500", "500 whose body breaks off", "200 refusal in the envelope",
                                          "reset in the body of a 200", "timeout in the body of a 200")},
    **{name: (BODY_FAILURES[name], "hosting_body_malformed")
       for name in ("an empty body", "not JSON", "fewer bytes than Content-Length declares", "a chunked body that ends early")},
    "a malformed envelope": (ok(edit(body_of(prior(3)), ENVELOPES["success is text"])), "hosting_body_malformed"),
    "a missing page proof": (ok(body_of(prior(10), 1, 30)), "hosting_list_incomplete"),
}
DETACHED_LATER = {name: pair for name, pair in DETACHED_EARLIER.items() if name != "a missing page proof"}
REFUSING_STATUSES = {name: DETACHED_EARLIER[name] for name in ("429", "401", "403", "500", "500 whose body breaks off")}
NO_RESPONSE = {name: FAILURES[name] for name in ("timeout while connecting", "timeout while sending", "connection refused",
                                                  "broken pipe while sending", "TLS failure", "no answer at all", "an answer that is not HTTP")}


@pytest.mark.parametrize("rows", DETACHED_LISTS.values(), ids=DETACHED_LISTS.keys())
@pytest.mark.parametrize("error", READ_ERRORS.values(), ids=READ_ERRORS.keys())
def test_detached_response_close_failure_on_a_valid_200_list_gives_hosting_read_error_and_no_operation(world, error, rows):
    detached_list(world, rows, error)
    refused(world.read(), "hosting_read_error")
    assert world.wire.connects == len(world.wire.sockets) == world.wire.closed == len(listing(rows))


@pytest.mark.parametrize("rows", DETACHED_LISTS.values(), ids=DETACHED_LISTS.keys())
@pytest.mark.parametrize("error", TIMEOUT_ERRORS.values(), ids=TIMEOUT_ERRORS.keys())
def test_detached_response_close_timeout_on_a_valid_200_list_gives_hosting_timeout_and_no_operation(world, error, rows):
    detached_list(world, rows, error)
    refused(world.read(), "hosting_timeout")
    assert world.wire.connects == len(world.wire.sockets) == world.wire.closed == len(listing(rows))


@pytest.mark.parametrize("rows", ABSENCES.values(), ids=ABSENCES.keys())
@pytest.mark.parametrize("error", CHECKED_ERRORS.values(), ids=CHECKED_ERRORS.keys())
def test_detached_response_close_failure_gives_the_real_checker_no_absence_evidence_before_the_move(world, error, rows):
    detached_list(world, rows, error)
    reading = world.read(entry=entry_for(issued=[], move=None), evidence=None)
    refused(reading, close_reason(error))
    decision = checked("intent", reading)
    stopped(decision, "stopped_missing_authority_or_proof", "operation")
    assert decision.code != "move_live_eligible" and decision.evidence["missing"] == ["operation"]


@pytest.mark.parametrize("stage", ["moved", "published", "verified"])
@pytest.mark.parametrize("error", CHECKED_ERRORS.values(), ids=CHECKED_ERRORS.keys())
def test_detached_response_close_failure_gives_the_real_checker_no_operation_after_the_move(world, error, stage):
    detached_list(world, [row(1)] + prior(3), error)
    reading = world.read()
    refused(reading, close_reason(error))
    decision = checked(stage, reading)
    stopped(decision, "stopped_missing_authority_or_proof", "operation")
    assert decision.evidence["missing"] == ["operation"]


@pytest.mark.parametrize("state", PENDING_LISTS)
def test_detached_response_close_failure_gives_the_real_checker_no_pending_evidence_after_the_move(world, state):
    detached_list(world, PENDING_LISTS[state](), OSError(5, "close failed"))
    reading = world.read()
    refused(reading, "hosting_read_error")
    stopped(checked("moved", reading), "stopped_missing_authority_or_proof", "operation")


@pytest.mark.parametrize(("error", "reason"), [(e, close_reason(e)) for e in STREAM_CLOSE_ERRORS.values()], ids=STREAM_CLOSE_ERRORS.keys())
def test_detached_response_close_failure_leaves_only_a_refusal_without_context_or_text(world, error, reason):
    detached_list(world, [row(1)] + prior(3), error)
    with pytest.raises(reader._Refusal) as caught:
        reader._read_list(ACCOUNT, TOKEN)
    refusal = caught.value
    assert (refusal.args, refusal.reason) == ((reason,), reason)
    assert refusal.__cause__ is None and refusal.__context__ is None and not refusal.__suppress_context__
    assert not str(error) or str(error) not in repr(refusal)
    assert world.wire.closed == 1


FORBIDDEN_ERRORS = {"an OS error": OSError(5, "close failed"), "a timeout": TimeoutError("close timed out"),
                    "an error that echoes": OSError(5, echo("close"))}


@pytest.mark.parametrize("error", FORBIDDEN_ERRORS.values(), ids=FORBIDDEN_ERRORS.keys())
def test_detached_response_close_failure_after_a_403_keeps_the_auth_refusal_and_reads_no_error_body(world, closes, error):
    world.wire.queue(detaching(Reply(http_bytes(echo("denied").encode(), 403, "Forbidden")), error))
    refused(world.read(), "hosting_auth_refused")
    assert [answer.status for answer in closes.answers] == [403]
    assert [sock.fp.body_reads for sock in world.wire.sockets] == [0]
    assert world.wire.connects == len(world.wire.sockets) == world.wire.closed == 1


@pytest.mark.parametrize(("reply", "reason"), REFUSING_STATUSES.values(), ids=REFUSING_STATUSES.keys())
def test_detached_response_close_failure_after_a_refusing_status_reads_no_body(world, closes, reply, reason):
    world.wire.queue(detaching(reply, OSError(5, "close failed")))
    refused(world.read(), reason)
    assert [sock.fp.body_reads for sock in world.wire.sockets] == [0]


def test_detached_response_close_counts_the_body_reads_of_a_200_page(world, closes):
    detached_list(world, [row(1)] + prior(3))
    assert world.read().operation == expected("succeeded", result_of())
    assert [sock.fp.body_reads > 0 for sock in world.wire.sockets] == [True]


@pytest.mark.parametrize("error", CLOSE_PAIR.values(), ids=CLOSE_PAIR.keys())
@pytest.mark.parametrize(("reply", "reason"), DETACHED_EARLIER.values(), ids=DETACHED_EARLIER.keys())
def test_detached_response_close_failure_never_replaces_an_earlier_failure(world, reply, reason, error):
    world.wire.queue(detaching(reply, error), *served(*listing(prior(30))))
    refused(world.read(), reason)
    assert world.wire.connects == len(world.wire.sockets) == world.wire.closed == 1


@pytest.mark.parametrize("error", CLOSE_PAIR.values(), ids=CLOSE_PAIR.keys())
@pytest.mark.parametrize(("reply", "reason"), DETACHED_LATER.values(), ids=DETACHED_LATER.keys())
def test_detached_response_close_failure_never_replaces_an_earlier_failure_on_a_later_page(world, reply, reason, error):
    first = listing([row(1)] + prior(49))[0]
    world.wire.queue(*served(first), detaching(reply, error))
    refused(world.read(), reason)
    assert world.wire.connects == len(world.wire.sockets) == world.wire.closed == 2


@pytest.mark.parametrize(("error", "reason"), [(e, close_reason(e)) for e in STREAM_CLOSE_ERRORS.values()], ids=STREAM_CLOSE_ERRORS.keys())
def test_detached_response_close_failure_on_the_second_page_voids_the_read_with_the_match_in_hand(world, error, reason):
    detached_list(world, [row(1)] + prior(49), error)
    refused(world.read(), reason)
    assert world.wire.connects == len(world.wire.sockets) == world.wire.closed == 2


@pytest.mark.parametrize(("error", "reason"), [(e, close_reason(e)) for e in STREAM_CLOSE_ERRORS.values()], ids=STREAM_CLOSE_ERRORS.keys())
def test_detached_response_close_failure_on_the_first_of_two_pages_stops_the_read_there(world, error, reason):
    detached_list(world, [row(1)] + prior(49), error, at=1)
    refused(world.read(), reason)
    assert world.wire.connects == len(world.wire.sockets) == world.wire.closed == 1


@pytest.mark.parametrize("frame", DETACHED_FRAMES.values(), ids=DETACHED_FRAMES.keys())
def test_detached_response_close_is_asked_of_the_response_and_of_the_connection_once_per_page(world, closes, frame):
    first, last = listing([row(1)] + prior(49))
    world.wire.queue(*[Reply(frame(json.dumps(body).encode())) for body in (first, last)])
    assert world.read().operation == expected("succeeded", result_of())
    assert sorted(closes.events) == [(1, "connection", "closed"), (1, "response", "closed"),
                                     (2, "connection", "closed"), (2, "response", "closed")]
    assert [answer.isclosed() for answer in closes.answers] == [True, True]
    assert [sock.stream.closes for sock in world.wire.sockets] == [1, 1]
    assert world.wire.closed == 2


@pytest.mark.parametrize("error", CLOSE_PAIR.values(), ids=CLOSE_PAIR.keys())
def test_detached_response_close_that_raises_still_closes_the_connection(world, closes, error):
    detached_list(world, [row(1)] + prior(3), error)
    refused(world.read(), close_reason(error))
    assert closes.events == [(1, "response", "raised"), (1, "connection", "closed")]
    assert [answer.isclosed() for answer in closes.answers] == [True]
    assert [sock.stream.closes for sock in world.wire.sockets] == [1]


@pytest.mark.parametrize(("reply", "reason"), DETACHED_EARLIER.values(), ids=DETACHED_EARLIER.keys())
def test_detached_response_close_is_attempted_after_every_outcome_and_the_connection_close_follows_a_failure(world, closes, reply, reason):
    world.wire.queue(detaching(reply, OSError(5, "close failed")))
    refused(world.read(), reason)
    assert closes.events == [(1, "response", "raised"), (1, "connection", "closed")]
    assert [answer.isclosed() for answer in closes.answers] == [True]


@pytest.mark.parametrize("error", CLOSE_PAIR.values(), ids=CLOSE_PAIR.keys())
@pytest.mark.parametrize("frame", PERSISTENT_FRAMES.values(), ids=PERSISTENT_FRAMES.keys())
def test_detached_response_close_control_a_persistent_response_keeps_its_fixed_reason(world, frame, error):
    world.wire.queue(Reply(frame(MATCH_PAGE), stream_close_error=error))
    refused(world.read(), close_reason(error))
    assert world.wire.closed == 1 and [sock.stream.closes for sock in world.wire.sockets] == [1]


@pytest.mark.parametrize("frame", PERSISTENT_FRAMES.values(), ids=PERSISTENT_FRAMES.keys())
def test_detached_response_close_control_a_persistent_response_that_closes_cleanly_is_read(world, frame):
    world.wire.queue(Reply(frame(MATCH_PAGE)))
    assert world.read() == reader.Reading(expected("succeeded", result_of()), None)
    assert world.wire.closed == 1


@pytest.mark.parametrize("error", CLOSE_PAIR.values(), ids=CLOSE_PAIR.keys())
@pytest.mark.parametrize("page", DETACHED_PAGES.values(), ids=DETACHED_PAGES.keys())
@pytest.mark.parametrize("frame", DETACHED_FRAMES.values(), ids=DETACHED_FRAMES.keys())
def test_detached_response_close_failure_gives_the_fixed_reason_in_every_framing(world, frame, page, error):
    world.wire.queue(Reply(frame(page[0]), stream_close_error=error))
    refused(world.read(), close_reason(error))


@pytest.mark.parametrize("page", DETACHED_PAGES.values(), ids=DETACHED_PAGES.keys())
@pytest.mark.parametrize("frame", DETACHED_FRAMES.values(), ids=DETACHED_FRAMES.keys())
def test_detached_response_close_control_a_stream_that_closes_cleanly_is_read_in_every_framing(world, frame, page):
    world.wire.queue(Reply(frame(page[0])))
    assert world.read() == reader.Reading(page[1], None)


@pytest.mark.parametrize(("reply", "reason"), NO_RESPONSE.values(), ids=NO_RESPONSE.keys())
def test_detached_response_close_with_no_response_to_close_keeps_the_earlier_reason(world, closes, reply, reason):
    world.wire.queue(replace(reply, close_error=OSError(5, "close failed")))
    refused(world.read(), reason)
    assert closes.answers == [] and world.wire.connects == 1


ECHOING_CLOSES = {
    "a close that fails and echoes": OSError(5, echo("close")),
    "a close timeout that echoes": TimeoutError(echo("close")),
    "a TLS close failure that echoes": ssl.SSLError(1, echo("tls close")),
    "an unexpected close failure that echoes": RuntimeError(echo("odd close")),
    "a close failure whose cause echoes": cause_of(OSError(5, "close failed"), RuntimeError(echo("cause"))),
}
CARRIERS = {
    "a page with the match and planted text": lambda error: detaching(ok(body_of([planted()] + prior(3))), error),
    "a page without the match and planted text": lambda error: detaching(ok(body_of([planted(2, sha(0xB5))] + prior(3))), error),
    "a 403 with an echoing body": lambda error: detaching(Reply(http_bytes(echo("body").encode(), 403, echo("reason", False))), error),
    "a 500 with an echoing body": lambda error: detaching(Reply(http_bytes(echo("body").encode(), 500, echo("reason", False))), error),
    "a body that is not JSON": lambda error: detaching(Reply(http_bytes(echo("garbage").encode())), error),
}


@pytest.mark.parametrize("error", ECHOING_CLOSES.values(), ids=ECHOING_CLOSES.keys())
@pytest.mark.parametrize("carrier", CARRIERS.values(), ids=CARRIERS.keys())
def test_detached_response_close_leaks_neither_the_token_nor_provider_text(world, capsys, carrier, error):
    world.wire.queue(carrier(error))
    reading = world.read()
    printed = capsys.readouterr()
    assert leaked("\n".join([repr(reading), log_text(world.caplog), printed.out, printed.err, repr(world.commands)])) == []
    assert isinstance(reading, reader.Reading) and reading.operation is None and reading.reason in REASONS
    assert world.commands == [] and world.wire.closed == len(world.wire.sockets)


@pytest.mark.parametrize("error", ECHOING_CLOSES.values(), ids=ECHOING_CLOSES.keys())
@pytest.mark.parametrize("carrier", CARRIERS.values(), ids=CARRIERS.keys())
def test_detached_response_close_leaves_no_exception_text_or_cause(world, carrier, error):
    world.wire.queue(carrier(error))
    with pytest.raises(reader._Refusal) as caught:
        reader._read_list(ACCOUNT, TOKEN)
    refusal = caught.value
    text = "".join(traceback.format_exception(type(refusal), refusal, refusal.__traceback__)) + repr(refusal) + str(refusal)
    assert leaked(text) == [] and refusal.reason in REASONS
    assert refusal.__cause__ is None and refusal.__context__ is None and not refusal.__suppress_context__


BOTH_CLOSES = {
    "two OS errors": (OSError(5, "stream close"), OSError(5, "socket close"), {"hosting_read_error"}),
    "two timeouts": (TimeoutError("stream close"), TimeoutError("socket close"), {"hosting_timeout"}),
    "a timeout and an OS error": (TimeoutError("stream close"), OSError(5, "socket close"), {"hosting_timeout", "hosting_read_error"}),
    "an OS error and a timeout": (OSError(5, "stream close"), TimeoutError("socket close"), {"hosting_timeout", "hosting_read_error"}),
    "a close that echoes and an OS error": (OSError(5, echo("stream")), OSError(5, echo("socket")), {"hosting_read_error"}),
}


@pytest.mark.parametrize(("stream_error", "socket_error", "reasons"), BOTH_CLOSES.values(), ids=BOTH_CLOSES.keys())
def test_detached_response_close_and_socket_close_that_both_fail_give_one_fixed_reason_and_both_are_attempted(
        world, closes, capsys, stream_error, socket_error, reasons):
    world.wire.queue(replace(detaching(ok(body_of([row(1)] + prior(3))), stream_error), close_error=socket_error))
    reading = world.read()
    printed = capsys.readouterr()
    assert reading.operation is None and reading.reason in reasons
    assert closes.events == [(1, "response", "raised"), (1, "connection", "closed")]
    assert world.wire.closed == 1 and [sock.stream.closes for sock in world.wire.sockets] == [1]
    assert leaked("\n".join([repr(reading), log_text(world.caplog), printed.out, printed.err])) == []
