"""Website release record: every merge of the website repository, and the receipt check's log for it.

The website goes live by Raphael only on the owner's Accept (MASTER_PLAN item 245). The release record
(``release_ledger``) takes pull requests of the platform and the owner app only, so the website's merges need a
record of their own: one row per merge, and for the one website target the attempt log entries and proofs that the
receipt check (``release_website_receipt.decide``) takes and returns, so that a restart or a second worker reads the
same history.

The store is one SQLite file at the kanban root beside the release record, reached through ``kanban_home`` and never
through a board's or a profile's home: a dispatcher worker (``HERMES_KANBAN_DB`` and ``HERMES_KANBAN_BOARD`` pinned
to its board, ``HERMES_HOME`` at a profile home) must reach the file the dispatcher does. The file is created on the
first merge of the website and never for another repository.

A merge row holds what the merge step is given and what its caller's GitHub read established (the merge is on main):
the pull request number and the reviewed base, head and tree. The delivery approval and review references are not
given to the merge step, so they stay empty; nothing is invented. The newest waiting merge is the candidate: a newer
merge raises the record's version (the number of merges) and the older waiting merges become superseded. A merge seen
again writes nothing.

A log entry or proof is kept as canonical JSON and read back equal in value and in type. This module judges the form
and the binding of what it keeps: the exact keys and types of an entry, of a proof and of the records they nest, one
attempt per recorded merge of the target, entries that only move forward, a proof that belongs to its entry. A
proof's observation records (page rows, served and live readbacks, the four protected records) are kept whole as
plain data that names an attempt, a source and a time; the receipt check judges their content each time it reads the
log. The receipt module is not imported here (it is dormant, tests/fork_freeze lists it, and this module is live),
so its constants are copied and a test compares them.

Every failure raises and leaves nothing written: input is checked before any transaction opens, each write is one
``write_txn``, and every SQL statement is parameterised.
"""

from __future__ import annotations

import calendar
import json
import math
import os
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from hermes_cli.kanban_db import kanban_home
from hermes_cli.kanban_db_connect import DEFAULT_BUSY_TIMEOUT_MS, write_txn

STORE_NAME = "release_website_ledger.db"
# The one repository and origin of this store, compared byte for byte; copies of the receipt check's own.
WEBSITE_REPOSITORY = "mtbitcr/raphael-first-project"
PRODUCTION_ORIGIN = "https://raphael.agentsbridge.net"
RECEIPT_VERSION = 6
_KEY_PREFIX = f"{WEBSITE_REPOSITORY}|{PRODUCTION_ORIGIN}|"
_SHA = re.compile(r"[0-9a-f]{40}", re.ASCII)
_TOKEN = re.compile(r"[\x21-\x7e]{1,200}", re.ASCII)
_TIME = re.compile(r"([0-9]{4})-([0-9]{2})-([0-9]{2})T([0-9]{2}):([0-9]{2}):([0-9]{2})Z", re.ASCII)
_REPO = re.compile(r"([A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?)/([A-Za-z0-9._-]{1,100})", re.ASCII)
_ALNUM = re.compile(r"[A-Za-z0-9]", re.ASCII)
_ISSUED = ([], ["move_live"], ["move_live", "publish"])
_MAX_ITEMS = 200
_MAX_DEPTH = 16
_MAX_TEXT = 1 << 20

_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS website_merges (
        merge_commit TEXT NOT NULL PRIMARY KEY CHECK (length(merge_commit) = 40),
        position INTEGER NOT NULL UNIQUE CHECK (position > 0),
        state TEXT NOT NULL CHECK (state IN ('waiting', 'superseded')),
        pull_request INTEGER NOT NULL CHECK (pull_request BETWEEN 1 AND 1000000000),
        reviewed_base TEXT NOT NULL CHECK (length(reviewed_base) = 40),
        reviewed_head TEXT NOT NULL CHECK (length(reviewed_head) = 40),
        reviewed_tree TEXT NOT NULL CHECK (length(reviewed_tree) = 40),
        delivery_approval_ref TEXT,
        review_ref TEXT,
        base_branch TEXT NOT NULL CHECK (base_branch = 'main')
    )""",
    "CREATE UNIQUE INDEX IF NOT EXISTS website_one_waiting ON website_merges (state) WHERE state = 'waiting'",
    """CREATE TABLE IF NOT EXISTS website_log (
        position INTEGER PRIMARY KEY,
        merge_commit TEXT NOT NULL UNIQUE REFERENCES website_merges (merge_commit),
        operation TEXT NOT NULL UNIQUE,
        state TEXT NOT NULL CHECK (state IN ('recorded', 'verified')),
        entry TEXT NOT NULL
    )""",
    "CREATE UNIQUE INDEX IF NOT EXISTS website_one_open ON website_log (state) WHERE state = 'recorded'",
)


# The receipt check's own small checks, as it makes them: type() never calls a method of the value.
def _token(value: object) -> bool:
    return type(value) is str and _TOKEN.fullmatch(value) is not None


def _sha(value: object) -> bool:
    return type(value) is str and _SHA.fullmatch(value) is not None and value != "0" * 40


def _repo(value: object) -> bool:
    match = _REPO.fullmatch(value) if type(value) is str else None
    return match is not None and _ALNUM.search(match.group(2)) is not None and match.group(2) not in (".", "..")


def _time(value: object) -> bool:
    match = _TIME.fullmatch(value) if type(value) is str else None
    if match is None:
        return False
    year, month, day, hour, minute, second = (int(part) for part in match.groups())
    return (1970 <= year <= 9999 and 1 <= month <= 12 and 1 <= day <= calendar.monthrange(year, month)[1]
            and hour < 24 and minute < 60 and second < 60)


def _number(value: object) -> bool:
    return type(value) is int and 1 <= value <= 10**9


def _bool(value: object) -> bool:
    return type(value) is bool


def _version(value: object) -> bool:
    return type(value) is int and value == RECEIPT_VERSION


def _one_of(*allowed: str):
    return lambda value: type(value) is str and value in allowed


def _plain(value: object, depth: int = 0) -> bool:
    """What JSON keeps unchanged: None, a bool, an int, a finite float, a token, and lists and records of them."""
    if value is None or type(value) in (bool, int):
        return True
    if type(value) is float:
        return math.isfinite(value)
    if type(value) is str:
        return _token(value)
    if depth >= _MAX_DEPTH:
        return False
    if type(value) is list:
        return len(value) <= _MAX_ITEMS and all(_plain(item, depth + 1) for item in value)
    return type(value) is dict and len(value) <= _MAX_ITEMS and all(
        _token(key) and _plain(item, depth + 1) for key, item in value.items())


def _observed(value: object) -> bool:
    """A record the receipt check observed and the proof keeps whole: plain data that names its attempt, source, time."""
    return (type(value) is dict and _plain(value) and _token(value.get("attempt")) and _token(value.get("source"))
            and _time(value.get("at")))


_ACTION, _TRIGGER = _one_of("move_live", "publish"), _one_of("branch", "separate")
_SCOPE = {"account": _token, "environment": _token}
_GRANT = {"reference": _token, "actor": _token, "repository": _repo, "ref": _token, "revision": _sha, "action": _ACTION, **_SCOPE}
_AUTHORITY = {"move": _GRANT, "publish": _GRANT, "ancestor": _bool}
_MOVE = {"source": _token, "at": _time, "changed_at": _time, "old": _sha, "new": _sha, "repository": _repo, "ref": _token,
         "actor": _token, "action": _ACTION, "operation": _token}
_PROOF = {
    "attempt": _token, "head": _sha, "merge": _sha, "live": _sha, "served": _sha, "deployment": _token, "build": _token,
    "operation": _token, "target": _token, "actor": _token, "approval": {"reference": _token, "version": _token},
    "review": {"delivery": _token, "check": _token, "verdicts": [_token]},
    "change": {"pull_request": _number, "kind": _one_of("merge_commit", "squash"), "tree": _sha},
    "audit": {"start": _time, "end": _time, "lighthouse": _token, "browser": _token,
              "before": _observed, "after": _observed, "live": _observed},
    "rows": [_observed], "records": {name: _observed for name in ("review", "delivery_approval", "merge", "approval")},
    "started_at": _time, "published_at": _time, "verified_at": _time, "intent_at": _time, "trigger": _TRIGGER,
    "scope": _SCOPE, "move": _MOVE, "authority": _AUTHORITY,
}
_ENTRY = {
    "version": _version, "key": _token, "state": _one_of("recorded", "verified"), "at": _time, "operation": _token,
    "approval": _token, "approval_version": _token, "live": _sha, "served": _sha, "trigger": _TRIGGER, "target": _token,
    "scope": _SCOPE, "authority": _AUTHORITY, "issued": [_ACTION], "move": ("opt", _MOVE), "proof": ("opt", _PROOF),
}
# What a proof repeats of its entry, and what an entry keeps once recorded.
_BOUND = {"attempt": "key", "target": "target", "operation": "operation", "trigger": "trigger", "scope": "scope",
          "move": "move", "authority": "authority", "intent_at": "at"}
_FROZEN = tuple(name for name in _ENTRY if name not in ("state", "issued", "move", "proof"))


def ledger_path() -> Path:
    """The one root file, beside the release record; never HERMES_KANBAN_DB and never a profile home."""
    return kanban_home() / "kanban" / STORE_NAME


def connect() -> sqlite3.Connection:
    """Open the store (creating it) with its tables in place and foreign keys on; every write is an explicit transaction."""
    path = ledger_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), isolation_level=None, timeout=DEFAULT_BUSY_TIMEOUT_MS / 1000)
    conn.row_factory = sqlite3.Row
    try:
        with write_txn(conn):
            for statement in _SCHEMA:
                conn.execute(statement)
        conn.execute("PRAGMA foreign_keys=ON")
    except Exception:
        conn.close()
        raise
    return conn


def _own_store(conn: sqlite3.Connection) -> None:
    """Refuse any connection that is not the one root file (a copy, memory, an attachment, shadowing temp tables)."""
    cursor = conn.cursor()
    cursor.row_factory = None
    databases = {row[1]: row[2] for row in cursor.execute("PRAGMA database_list")}
    own = ledger_path()
    if set(databases) != {"main"} or databases["main"] not in (str(own), os.path.realpath(own)):
        raise PermissionError("the website release record works only on a connection to its own store")


def _rows(conn: sqlite3.Connection, sql: str, params: tuple = ()) -> list[dict]:
    cursor = conn.cursor()
    cursor.row_factory = sqlite3.Row
    return [dict(row) for row in cursor.execute(sql, params)]


def _merge_row(conn: sqlite3.Connection, merge_commit: str) -> dict | None:
    rows = _rows(conn, "SELECT * FROM website_merges WHERE merge_commit = ?", (merge_commit,))
    return rows[0] if rows else None


def _log_row(conn: sqlite3.Connection, merge_commit: str) -> dict | None:
    rows = _rows(conn, "SELECT merge_commit, operation, state, entry FROM website_log WHERE merge_commit = ?", (merge_commit,))
    return rows[0] if rows else None


def _text(value: Any) -> str:
    """The canonical text of a record: one text per value, so equal text is equal value and equal type."""
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if len(text) > _MAX_TEXT:
        raise ValueError(f"a stored record is at most {_MAX_TEXT} characters")
    return text


def _fits(path: str, value: object, spec: object) -> None:
    """Raise ValueError unless value is what spec describes: the receipt check's own rule, exact types and exact keys."""
    kind = type(spec)
    if kind is tuple:
        if value is not None:
            _fits(path, value, spec[1])
    elif kind is list:
        if type(value) is not list or len(value) > _MAX_ITEMS:
            raise ValueError(f"{path} is not a list of at most {_MAX_ITEMS}")
        for index, item in enumerate(value):
            _fits(f"{path}[{index}]", item, spec[0])
    elif kind is dict:
        if type(value) is not dict or any(type(key) is not str for key in value) or set(value) != set(spec):
            raise ValueError(f"{path} does not have exactly the documented keys")
        for key, inner in spec.items():
            _fits(f"{path}.{key}", value[key], inner)
    elif not spec(value):
        raise ValueError(f"{path} is invalid")


def _check_merge(merge_commit: object, number: object, base: object, head: object, tree: object, on_main: object) -> None:
    if on_main is not True:
        raise ValueError("a website merge is recorded only once GitHub shows it on main")
    if not all(_sha(value) for value in (merge_commit, base, head, tree)):
        raise ValueError("the merge, base, head and tree are each 40 lowercase hex characters, not all zero")
    if not _number(number):
        raise ValueError("the pull request number is an int from 1 to 1000000000")


def record_merge(
    conn: sqlite3.Connection, *, merge_commit: str, pr_number: int, reviewed_base: str, reviewed_head: str,
    reviewed_tree: str, on_main: bool = False,
) -> dict:
    """Record a merge of the website once, as the newest waiting merge; the older waiting merges become superseded.

    A merge seen again, with whatever values, writes nothing and answers ``recorded`` False: the delivery step retries
    after a failure and must not wedge on its own earlier write. Returns ``recorded``, the merge's ``member`` row and
    ``batch`` None (a website merge is its own release candidate), the shape of ``release_ledger.record_merge``.
    """
    _own_store(conn)
    _check_merge(merge_commit, pr_number, reviewed_base, reviewed_head, reviewed_tree, on_main)
    with write_txn(conn):
        member = _merge_row(conn, merge_commit)
        recorded = member is None
        if recorded:
            conn.execute("UPDATE website_merges SET state = 'superseded' WHERE state = 'waiting'")
            conn.execute(
                "INSERT INTO website_merges (merge_commit, position, state, pull_request, reviewed_base, reviewed_head,"
                " reviewed_tree, base_branch) VALUES (?, (SELECT COALESCE(MAX(position), 0) + 1 FROM website_merges),"
                " 'waiting', ?, ?, ?, ?, 'main')",
                (merge_commit, pr_number, reviewed_base, reviewed_head, reviewed_tree))
            member = _merge_row(conn, merge_commit)
    return {"recorded": recorded, "member": member, "batch": None}


def record_website_merge(
    *, repository: str, number: int, merge_commit: str, reviewed_base: str, reviewed_head: str, reviewed_tree: str,
) -> dict:
    """The merge step's call for a merge of the website repository that its caller's GitHub read showed on main.

    Everything is checked before the store is opened, so a refused merge creates no file.
    """
    if type(repository) is not str or repository != WEBSITE_REPOSITORY:
        raise ValueError("only a merge of the website repository is recorded in the website release record")
    _check_merge(merge_commit, number, reviewed_base, reviewed_head, reviewed_tree, True)
    with closing(connect()) as conn:
        return record_merge(conn, merge_commit=merge_commit, pr_number=number, reviewed_base=reviewed_base,
                            reviewed_head=reviewed_head, reviewed_tree=reviewed_tree, on_main=True)


def read_record(conn: sqlite3.Connection) -> dict:
    """The record: its version (the merges so far), the candidate (the newest waiting merge) and every merge in order."""
    _own_store(conn)
    merges = _rows(conn, "SELECT * FROM website_merges ORDER BY position")
    waiting = [merge for merge in merges if merge["state"] == "waiting"]
    return {"version": len(merges), "candidate": waiting[-1] if waiting else None, "merges": merges}


def _check_entry(entry: object) -> str:
    """Raise ValueError unless entry is a whole entry of one attempt of the target; return the merge it belongs to."""
    _fits("entry", entry, _ENTRY)
    merge = entry["key"][len(_KEY_PREFIX):]
    if not entry["key"].startswith(_KEY_PREFIX) or not _sha(merge) or entry["target"] != PRODUCTION_ORIGIN:
        raise ValueError("an entry belongs to one merge of the website at the production origin")
    if entry["issued"] not in _ISSUED or (entry["state"] == "verified") is not (entry["proof"] is not None):
        raise ValueError("an entry's issued steps follow the receipt check's order, and a verified entry holds its proof")
    if entry["proof"] is not None:
        _bind(entry, entry["proof"])
    return merge


def _bind(entry: dict, proof: dict) -> None:
    if proof["merge"] != entry["key"][len(_KEY_PREFIX):] or any(proof[name] != entry[mine] for name, mine in _BOUND.items()):
        raise ValueError("a proof repeats the key, target, operation, trigger, scope, move, authority and time of its entry")


def _stored(row: dict) -> dict:
    """An entry as stored: this version's shape, in canonical text, bound to its row; anything else is refused."""
    text = row["entry"]
    entry = json.loads(text) if type(text) is str else None
    merge = _check_entry(entry)
    if text != _text(entry) or (merge, entry["operation"], entry["state"]) != (row["merge_commit"], row["operation"], row["state"]):
        raise ValueError("a stored entry is not canonical or does not match its row")
    return entry


def _check_new_attempt(conn: sqlite3.Connection, entry: dict) -> None:
    if _rows(conn, "SELECT 1 FROM website_log WHERE state = 'recorded'"):
        raise ValueError("another attempt is open: the target takes one attempt at a time")
    if _rows(conn, "SELECT 1 FROM website_log WHERE operation = ?", (entry["operation"],)):
        raise ValueError("the operation id belongs to an earlier attempt")


def _check_successor(old: dict, new: dict) -> None:
    if old["state"] != "recorded":
        raise ValueError("a verified attempt's entry is final")
    if any(new[name] != old[name] for name in _FROZEN):
        raise ValueError("an attempt keeps its key, time, operation, approval, heads, trigger, target, scope and authority")
    if _ISSUED.index(new["issued"]) < _ISSUED.index(old["issued"]) or (old["move"] is not None and new["move"] != old["move"]):
        raise ValueError("an attempt's issued steps and confirmed move are not taken back or changed")


def put_entry(conn: sqlite3.Connection, entry: dict) -> bool:
    """Keep the log entry of an attempt: True when written (a new attempt, or its next step), False for an identical repeat."""
    _own_store(conn)
    merge = _check_entry(entry)
    if entry["state"] != "recorded":
        raise ValueError("a verified entry is stored with its proof, by store_proof")
    text = _text(entry)
    with write_txn(conn):
        if _merge_row(conn, merge) is None:
            raise ValueError("the attempt is for a merge that is not recorded")
        row = _log_row(conn, merge)
        if row is None:
            _check_new_attempt(conn, entry)
            conn.execute("INSERT INTO website_log (merge_commit, operation, state, entry) VALUES (?, ?, 'recorded', ?)",
                         (merge, entry["operation"], text))
            return True
        old = _stored(row)
        if row["entry"] == text:
            return False
        _check_successor(old, entry)
        conn.execute("UPDATE website_log SET entry = ? WHERE merge_commit = ?", (text, merge))
        return True


def store_proof(conn: sqlite3.Connection, proof: dict) -> bool:
    """Keep the proof that verifies an attempt: True when written, False for the identical proof again."""
    _own_store(conn)
    _fits("proof", proof, _PROOF)
    proof_text = _text(proof)
    with write_txn(conn):
        row = _log_row(conn, proof["merge"])
        if row is None:
            raise ValueError("no attempt is stored for the proof's merge")
        entry = _stored(row)
        if entry["state"] == "verified":
            if _text(entry["proof"]) == proof_text:
                return False
            raise ValueError("another proof is already stored for this attempt")
        _bind(entry, proof)
        conn.execute("UPDATE website_log SET state = 'verified', entry = ? WHERE merge_commit = ?",
                     (_text({**entry, "state": "verified", "proof": proof}), proof["merge"]))
        return True


def read_log(conn: sqlite3.Connection) -> list[dict]:
    """The receipt log of the one target, as the receipt check takes it: every attempt's entry, oldest first."""
    _own_store(conn)
    return [_stored(row) for row in _rows(
        conn, "SELECT merge_commit, operation, state, entry FROM website_log ORDER BY position")]


def read_proof(conn: sqlite3.Connection, merge_commit: str) -> dict | None:
    """The proof stored for the merge's attempt, or None while it has none."""
    _own_store(conn)
    if not _sha(merge_commit):
        raise ValueError("a merge is 40 lowercase hex characters, not all zero")
    row = _log_row(conn, merge_commit)
    return None if row is None else _stored(row)["proof"]
