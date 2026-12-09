"""Card 1 of the website release: every website merge is recorded once in the website release store, beside the
release record, together with the receipt check's log entries and proofs for the one website target.

Each test reaches the module as ``store.<name>``. What the tests count they read straight from the one root file
with plain read-only sqlite3, never through the module under test."""

from __future__ import annotations

import json
import shutil
import sqlite3
import threading
from pathlib import Path

import pytest

from hermes_cli import release_intake, release_ledger
from hermes_cli import release_website_ledger as store
from tests.hermes_cli import test_release_website_receipt as built
from tests.hermes_cli.test_kanban_delivery import (  # noqa: F401  (board is a fixture)
    IMPLEMENTER, _become, _spawned_worker_env, _write_config, board,
)

WEBSITE = "mtbitcr/raphael-first-project"
PLATFORM = "mtbitcr/hermes-agent"
OWNER_APP = "mtbitcr/raphael-workspace"
ORIGIN = built.ORIGIN
TARGET = {"repository": WEBSITE, "origin": ORIGIN}
RELEASE_RECORD = "release_ledger.db"
MERGES = ("SELECT merge_commit, position, state, pull_request, reviewed_base, reviewed_head, reviewed_tree, "
          "delivery_approval_ref, review_ref, base_branch FROM website_merges ORDER BY position")


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A Hermes root at ``<tmp>/.hermes``; nothing can resolve to the real home or to a pinned worker board."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    for name in ("HERMES_KANBAN_HOME", "HERMES_KANBAN_DB", "HERMES_KANBAN_BOARD", "HERMES_KANBAN_TASK"):
        monkeypatch.delenv(name, raising=False)
    return home


@pytest.fixture
def opened(root: Path):
    connections: list[sqlite3.Connection] = []

    def _open() -> sqlite3.Connection:
        connections.append(store.connect())
        return connections[-1]

    yield _open
    for conn in connections:
        conn.close()


def counted(root: Path, statement: str, name: str = store.STORE_NAME) -> list[tuple]:
    """The independent count: one root file read straight with plain sqlite3, read-only ([] when it is absent)."""
    path = root / "kanban" / name
    if not path.is_file():
        return []
    raw = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    try:
        return raw.execute(statement).fetchall()
    finally:
        raw.close()


def dump(root: Path, name: str = store.STORE_NAME) -> dict[str, list[tuple]]:
    """Every row of every table of one root file, read the same way."""
    tables = [row[0] for row in counted(root, "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name", name)]
    return {table: counted(root, f'SELECT * FROM "{table}" ORDER BY rowid', name) for table in tables}


def sha(n: int) -> str:
    return f"{n:040x}"


def record(n: int = 1, **over: object) -> dict:
    """The merge record of pull request ``n``: the keyword arguments of ``store.record_merge`` but ``on_main``."""
    return {"merge_commit": sha(0x1000 + n), "pr_number": n, "reviewed_base": sha(0x2000 + n),
            "reviewed_head": sha(0x3000 + n), "reviewed_tree": sha(0x4000 + n), **over}


def intake(n: int = 1, repository: str = WEBSITE, **over: object) -> dict:
    """What the delivery step calls once GitHub shows pull request ``n`` merged into main."""
    given = record(n, **over)
    return release_intake.record_merged_change(
        repository=repository, number=given["pr_number"], merge_commit=given["merge_commit"],
        reviewed_base=given["reviewed_base"], reviewed_head=given["reviewed_head"], reviewed_tree=given["reviewed_tree"],
        tier=2, card_id=f"t_site{n}", title="site change", board="default")


def test_a_website_merge_is_recorded_once_and_a_repeat_adds_no_row(root):
    assert intake(1)["recorded"] is True

    path = root / "kanban" / store.STORE_NAME
    assert counted(root, MERGES) == [(sha(0x1001), 1, "waiting", 1, sha(0x2001), sha(0x3001), sha(0x4001), None, None, "main")]
    before, written = dump(root), path.read_bytes()

    assert intake(1)["recorded"] is False
    assert intake(1, reviewed_head=sha(0x9999))["recorded"] is False  # the same merge with another value: still a repeat
    assert (dump(root), path.read_bytes()) == (before, written)
    assert len(counted(root, "SELECT * FROM website_merges")) == 1
    assert not (root / "kanban" / RELEASE_RECORD).exists()


def test_the_newest_waiting_merge_is_the_candidate_and_a_newer_one_supersedes_the_older(root, opened):
    conn = opened()
    assert store.read_record(conn) == {"version": 0, "candidate": None, "merges": []}
    for n in (1, 2, 3):
        assert store.record_merge(conn, **record(n), on_main=True)["recorded"] is True
        assert [row[2] for row in counted(root, MERGES)] == ["superseded"] * (n - 1) + ["waiting"]
        current = store.read_record(conn)
        assert (current["version"], current["candidate"]["merge_commit"]) == (n, sha(0x1000 + n))
        assert [m["merge_commit"] for m in current["merges"]] == [sha(0x1000 + i) for i in range(1, n + 1)]

    before = dump(root)
    assert store.record_merge(conn, **record(1), on_main=True)["recorded"] is False  # an old merge is neither revived
    assert dump(root) == before
    assert store.read_record(conn)["version"] == 3  # nor does it raise the version


def test_a_platform_merge_lands_only_in_the_release_record(root):
    assert intake(1, PLATFORM)["recorded"] is True

    assert not (root / "kanban" / store.STORE_NAME).exists()
    assert len(counted(root, "SELECT * FROM release_members", RELEASE_RECORD)) == 1


@pytest.mark.parametrize("repository", [
    OWNER_APP, "", WEBSITE.upper(), WEBSITE + " ", WEBSITE + "\n", WEBSITE + "\x00", "other/raphael-first-project",
    "mtbitcr/raphaël-first-project", WEBSITE + "-2",
])
def test_a_merge_of_any_other_repository_writes_nothing_and_creates_no_file(root, repository):
    answer = intake(1, repository)

    assert answer == {"recorded": False, "member": None, "batch": None}
    assert list(root.rglob("*")) == []


def test_a_website_merge_never_changes_the_release_record(root):
    intake(1, PLATFORM)
    before = dump(root, RELEASE_RECORD)
    assert [len(before[table]) for table in ("release_batches", "release_members")] == [1, 1]

    assert intake(2)["recorded"] is True

    assert dump(root, RELEASE_RECORD) == before
    assert len(counted(root, MERGES)) == 1


FACTS = built.FACTS
MISSING = object()


class _Disguised(str):
    """Text whose characters pass a check while SQLite stores another value."""

    def __conform__(self, protocol):
        return "0" * 40


def website(value):
    """A builders' value for the website repository: the builders' own repository text replaced throughout."""
    return json.loads(json.dumps(value).replace(built.REPO, WEBSITE))


def stage(name: str, trigger: str = "separate") -> dict:
    return website(built.build(name, FACTS, trigger))


def entry_of(name: str = "intent", trigger: str = "separate") -> dict:
    return stage(name, trigger)["log"][0]


def proof_of(trigger: str = "separate") -> dict:
    decision = built._mod().decide(stage("verified", trigger), TARGET)
    assert (decision.code, decision.action) == ("verified", "store_proof")
    return decision.proof


def own_merge(conn) -> dict:
    """Record the merge the builders' receipts are about, as the merge step would."""
    return store.record_merge(conn, merge_commit=FACTS.merge, pr_number=17, reviewed_base=FACTS.base,
                              reviewed_head=FACTS.head, reviewed_tree=FACTS.tree, on_main=True)


def _merge_call(**over):
    given = {"on_main": True, **record(9), **over}
    return lambda conn: store.record_merge(conn, **{name: value for name, value in given.items() if value is not MISSING})


def _repository_call(repository):
    return lambda conn: store.record_website_merge(
        repository=repository, number=9, merge_commit=sha(0x1009), reviewed_base=sha(0x2009),
        reviewed_head=sha(0x3009), reviewed_tree=sha(0x4009))


def _unbound_cases() -> dict:
    shas = {"missing": MISSING, "none": None, "empty": "", "short": sha(1)[:39], "long": sha(1) + "0", "uppercase": sha(0xABC).upper(),
            "not hex": "g" * 40, "bytes": sha(1).encode(), "all zero": "0" * 40, "NUL": "0" * 39 + "\x00",
            "multibyte": "é" * 40, "newline": sha(1) + "\n", "number": 5, "disguised": _Disguised(sha(1))}
    numbers = {"missing": MISSING, "zero": 0, "negative": -1, "true": True, "false": False, "float": 1.0, "text": "17",
               "none": None, "too big": 10**9 + 1, "list": [17]}
    mains = {"false": False, "none": None, "one": 1, "text": "yes", "missing": MISSING}
    repositories = {"platform": PLATFORM, "owner app": OWNER_APP, "empty": "", "none": None, "bytes": WEBSITE.encode(),
                    "NUL": WEBSITE + "\x00", "multibyte": "mtbitcr/raphaël-first-project", "disguised": _Disguised(WEBSITE)}
    cases = {f"{name} {label}": _merge_call(**{name: bad}) for name in
             ("merge_commit", "reviewed_base", "reviewed_head", "reviewed_tree") for label, bad in shas.items()}
    cases |= {f"pr_number {label}": _merge_call(pr_number=bad) for label, bad in numbers.items()}
    cases |= {f"on_main {label}": _merge_call(on_main=bad) for label, bad in mains.items()}
    cases |= {f"repository {label}": _repository_call(bad) for label, bad in repositories.items()}
    cases["extra value"] = _merge_call(pr_url=f"https://github.com/{WEBSITE}/pull/9")
    # a log entry or a proof that is not bound to a recorded merge of the one target
    other = sha(0xDEAD)
    key = f"{WEBSITE}|{ORIGIN}|{other}"
    cases["entry of an unrecorded merge"] = lambda conn: store.put_entry(conn, {**entry_of(), "key": key})
    cases["proof of an unrecorded merge"] = lambda conn: store.store_proof(conn, {**proof_of(), "merge": other, "attempt": key})
    cases["entry of another repository"] = lambda conn: store.put_entry(conn, built.build("intent")["log"][0])
    cases["entry of another origin"] = lambda conn: store.put_entry(conn, {
        **entry_of(), "key": f"{WEBSITE}|https://example.com|{FACTS.merge}", "target": "https://example.com"})
    cases["proof of another repository"] = lambda conn: store.store_proof(conn, {
        **proof_of(), "attempt": f"{built.REPO}|{ORIGIN}|{FACTS.merge}"})
    cases["proof of another origin"] = lambda conn: store.store_proof(conn, {**proof_of(), "target": "https://example.com"})
    return cases


UNBOUND = _unbound_cases()


@pytest.mark.parametrize("call", UNBOUND.values(), ids=list(UNBOUND))
def test_refuse_unbound_merge(root, opened, call):
    conn = opened()
    own_merge(conn)
    store.put_entry(conn, entry_of("dispatched"))
    path = root / "kanban" / store.STORE_NAME
    before, written = dump(root), path.read_bytes()

    with pytest.raises((ValueError, TypeError)):
        call(conn)

    assert (dump(root), path.read_bytes()) == (before, written)
    assert not conn.in_transaction


@pytest.mark.parametrize("over", [{"merge_commit": "g" * 40}, {"reviewed_tree": "0" * 40}, {"pr_number": 0}, {"pr_number": True},
                                  {"reviewed_base": sha(1)[:39]}], ids=repr)
def test_a_refused_website_merge_creates_no_store_file(root, over):
    with pytest.raises(ValueError):
        intake(1, **over)

    assert list(root.rglob("*")) == []


def same(a, b) -> bool:
    """Equal in value and in type all the way down (1, 1.0 and True are equal in Python, not here)."""
    if type(a) is not type(b):
        return False
    if type(a) is dict:
        return a.keys() == b.keys() and all(same(a[name], b[name]) for name in a)
    if type(a) is list:
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


@pytest.mark.parametrize("trigger", ["separate", "branch"])
def test_a_stored_attempt_decides_as_before_at_every_stage(root, opened, trigger):
    conn = opened()
    own_merge(conn)
    decide = built._mod().decide
    assert decide(stage("new", trigger), TARGET).action == "record_intent"
    previous = None
    for name in ("intent", "moved", "dispatched", "published"):
        receipt = stage(name, trigger)
        original = decide(receipt, TARGET)
        assert original.allowed, original

        assert store.put_entry(conn, receipt["log"][0]) is (receipt["log"][0] != previous)
        previous = receipt["log"][0]

        log = store.read_log(conn)
        assert same(log, receipt["log"])
        assert decide({**receipt, "log": log}, TARGET) == original
        before = dump(root)
        assert store.put_entry(conn, receipt["log"][0]) is False  # an identical repeat writes nothing
        assert dump(root) == before


@pytest.mark.parametrize("trigger", ["separate", "branch"])
def test_a_stored_proof_decides_as_before_after_it_is_read_back(root, opened, trigger):
    conn = opened()
    own_merge(conn)
    receipt = stage("verified", trigger)
    original = built._mod().decide(receipt, TARGET)
    assert (original.code, original.action) == ("verified", "store_proof")
    assert store.read_proof(conn, FACTS.merge) is None
    store.put_entry(conn, receipt["log"][0])
    assert store.read_proof(conn, FACTS.merge) is None

    assert store.store_proof(conn, original.proof) is True

    [stored] = store.read_log(conn)
    assert same(stored, {**receipt["log"][0], "state": "verified", "proof": original.proof})
    assert same(store.read_proof(conn, FACTS.merge), original.proof)
    repeat = website(built.build_repeat(FACTS, trigger))
    again = built._mod().decide(repeat, TARGET)
    assert again.code == "already_verified"
    assert built._mod().decide({**repeat, "log": store.read_log(conn)}, TARGET) == again
    before = dump(root)
    assert store.store_proof(conn, original.proof) is False  # the same proof again writes nothing
    assert dump(root) == before


def lifecycle(conn, entry: str | None = None, verified: bool = False) -> None:
    """Two merges recorded (the second is the newest), the first one's entry of stage ``entry`` stored, and its proof."""
    own_merge(conn)
    store.record_merge(conn, **record(2), on_main=True)
    if entry:
        store.put_entry(conn, entry_of(entry))
    if verified:
        store.store_proof(conn, proof_of())


def _put(entry):
    return lambda conn: store.put_entry(conn, entry)


def _second_attempt(**over):
    return _put({**entry_of("intent"), "key": f"{WEBSITE}|{ORIGIN}|{sha(0x1002)}", "operation": "op-2", **over})


def _ordering_cases() -> dict:
    cases = {
        "an older entry after a newer one": ("dispatched", False, _put(entry_of("intent"))),
        "the move confirmation taken back": ("moved", False, _put({**entry_of("moved"), "move": None})),
        "the issued steps taken back": ("dispatched", False, _put({**entry_of("dispatched"), "issued": ["move_live"]})),
        "a second open attempt": ("intent", False, _second_attempt()),
        "an operation id used before": ("dispatched", True, _second_attempt(operation="op-1")),
        "a verified entry put as an entry": ("dispatched", False, lambda conn: store.put_entry(
            conn, {**entry_of("verified"), "state": "verified", "proof": proof_of()})),
        "a proof before its entry": (None, False, lambda conn: store.store_proof(conn, proof_of())),
        "a proof of another operation": ("dispatched", False, lambda conn: store.store_proof(conn, {**proof_of(), "operation": "op-9"})),
        "a different second proof": ("dispatched", True, lambda conn: store.store_proof(conn, {**proof_of(), "build": "build-9"})),
        "an entry after its proof": ("dispatched", True, _put(entry_of("dispatched"))),
        "a changed entry after its proof": ("dispatched", True, _put({**entry_of("dispatched"), "issued": ["move_live"]})),
    }
    changes = {"at": built.T(46), "operation": "op-2", "approval": "approval-43", "approval_version": "v2", "live": sha(1),
               "served": sha(2), "trigger": "branch", "scope": {"account": "other", "environment": "production"},
               "authority": {**entry_of()["authority"], "ancestor": False}}
    cases |= {f"{name} changed": ("intent", False, _put({**entry_of("moved"), name: value})) for name, value in changes.items()}
    return cases


ORDERING = _ordering_cases()


@pytest.mark.parametrize("stored, verified, call", ORDERING.values(), ids=list(ORDERING))
def test_refuse_an_entry_or_proof_out_of_order(root, opened, stored, verified, call):
    conn = opened()
    lifecycle(conn, stored, verified)
    path = root / "kanban" / store.STORE_NAME
    before, written = dump(root), path.read_bytes()

    with pytest.raises(ValueError):
        call(conn)

    assert (dump(root), path.read_bytes()) == (before, written)
    assert not conn.in_transaction


JUNK = [None, "", "é", "a\x00b", "x y", "x" * 201, True, 0, -1, 5, 1.5, float("nan"), b"x", [], {}, ("a",), {"a": 1}, _Disguised("x")]


def mutants(value, depth):
    """Every one-step corruption of a record: a field replaced by junk or dropped, a key added, ``depth`` levels down."""
    yield from JUNK
    if type(value) is list:
        yield from ([bad] for bad in JUNK)
    if type(value) is dict and depth:
        yield {**value, "extra": 1}
        for name, inner in value.items():
            yield {key: kept for key, kept in value.items() if key != name}
            yield from ({**value, name: bad} for bad in mutants(inner, depth - 1))


def refused(call, *args) -> bool:
    try:
        call(*args)
    except ValueError:
        return True
    return False


def survivors_of(conn, kind: str, good: dict, depth: int) -> tuple[int, list]:
    """How many corruptions of ``good`` the receipt check's own shape check refuses, and those the store took anyway."""
    receipt = built._mod()
    spec, put = {"entry": (receipt._ENTRY, store.put_entry), "proof": (receipt._PROOF, store.store_proof)}[kind]
    invalid = [bad for bad in mutants(good, depth) if receipt._problem(kind, bad, spec)]
    return len(invalid), [bad for bad in invalid if not refused(put, conn, bad)]


def test_an_entry_the_receipt_check_would_refuse_is_refused(root, opened):
    conn = opened()
    own_merge(conn)
    before = dump(root)

    checked, survivors = survivors_of(conn, "entry", entry_of("moved"), 3)

    assert (checked > 500, survivors) == (True, [])
    assert dump(root) == before


def test_a_proof_the_receipt_check_would_refuse_is_refused(root, opened):
    conn = opened()
    own_merge(conn)
    store.put_entry(conn, entry_of("dispatched"))
    before = dump(root)

    checked, survivors = survivors_of(conn, "proof", proof_of(), 2)

    assert (checked > 1000, survivors) == (True, [])
    assert dump(root) == before


def _nested(depth: int) -> dict:
    value: dict = {}
    for _ in range(depth):
        value = {"a": value}
    return value


def _in(field: str, name: str, value):
    return lambda proof: {**proof, field: {**proof[field], name: value}}


def _record(name: str, **over):
    """The proof with its real record ``name`` changed in exactly the fields of ``over``."""
    return lambda proof: _in("records", name, {**proof["records"][name], **over})(proof)


def _row(copies: int = 1, **over):
    """The proof with its first real row changed in the fields of ``over``, repeated ``copies`` times."""
    return lambda proof: {**proof, "rows": [{**proof["rows"][0], **over}] * copies}


PULL_REQUEST, RECORD, ROW = r"change\.pull_request is invalid", r"records\.merge is invalid", r"rows\[0\] is invalid"
PROOF_FORMS = {
    "pull request zero": (_in("change", "pull_request", 0), PULL_REQUEST),
    "pull request negative": (_in("change", "pull_request", -1), PULL_REQUEST),
    "pull request true": (_in("change", "pull_request", True), PULL_REQUEST),
    "a record too deep": (_record("merge", deep=_nested(100)), RECORD),
    "a record with multibyte text": (_record("merge", actor="é"), RECORD),
    "a record with NUL text": (_record("merge", actor="a\x00b"), RECORD),
    "a score that is NaN": (_row(scores={"performance": float("nan")}), ROW),
    "a list too wide": (lambda proof: {**proof, "rows": [proof["rows"][0]] * 201}, r"rows is not a list of at most 200"),
    "a proof too large": (_row(200, **{f"k{i}": "x" * 200 for i in range(150)}), r"a stored record is at most"),
}


@pytest.mark.parametrize("make, why", PROOF_FORMS.values(), ids=list(PROOF_FORMS))
def test_refuse_a_proof_of_the_wrong_form(root, opened, make, why):
    """Each case is the real proof with one field corrupted, so the refusal is for that field; the real proof is then taken."""
    conn = opened()
    own_merge(conn)
    store.put_entry(conn, entry_of("dispatched"))
    before = dump(root)

    with pytest.raises(ValueError, match=why):
        store.store_proof(conn, make(proof_of()))

    assert dump(root) == before
    assert store.store_proof(conn, proof_of()) is True


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


DAMAGED = {
    "version 5": lambda e: ("recorded", canonical({**e, "version": 5})),
    "not json": lambda e: ("recorded", "not json"),
    "empty": lambda e: ("recorded", ""),
    "not an object": lambda e: ("recorded", "[]"),
    "not canonical": lambda e: ("recorded", json.dumps(e, sort_keys=True)),
    "key missing": lambda e: ("recorded", canonical({k: v for k, v in e.items() if k != "scope"})),
    "another merge": lambda e: ("recorded", canonical({**e, "key": f"{WEBSITE}|{ORIGIN}|{sha(0xDEAD)}"})),
    "another state": lambda e: ("verified", canonical(e)),
    "NaN": lambda e: ("recorded", canonical({**e, "scope": {"account": "x"}}).replace('"x"', "NaN")),
    "multibyte": lambda e: ("recorded", json.dumps({**e, "approval": "é"}, sort_keys=True, separators=(",", ":"), ensure_ascii=False)),
    "NUL": lambda e: ("recorded", canonical({**e, "approval": "a\x00b"})),
}


@pytest.mark.parametrize("damage", DAMAGED.values(), ids=list(DAMAGED))
def test_a_stored_entry_that_is_not_this_versions_is_refused_on_read(opened, damage):
    conn = opened()
    own_merge(conn)
    state, text = damage(entry_of("dispatched"))
    conn.execute("INSERT INTO website_log (merge_commit, operation, state, entry) VALUES (?, 'op-1', ?, ?)", (FACTS.merge, state, text))

    with pytest.raises(ValueError):
        store.read_log(conn)
    with pytest.raises(ValueError):
        store.read_proof(conn, FACTS.merge)


@pytest.mark.parametrize("read", [store.read_record, store.read_log, lambda conn: store.read_proof(conn, FACTS.merge)], ids=["record", "log", "proof"])
def test_a_read_that_raises_is_not_hidden(opened, read):
    conn = opened()
    own_merge(conn)
    other = opened()
    other.execute("DROP TABLE website_log")
    other.execute("DROP TABLE website_merges")

    with pytest.raises(sqlite3.OperationalError):
        read(conn)


WRITE_FAILS = {
    "merge": (None, "BEFORE INSERT ON website_merges", lambda conn: store.record_merge(conn, **record(3), on_main=True)),
    "entry": (None, "BEFORE INSERT ON website_log", _put(entry_of("intent"))),
    "entry successor": ("intent", "BEFORE UPDATE ON website_log", _put(entry_of("moved"))),
    "proof": ("dispatched", "BEFORE UPDATE ON website_log", lambda conn: store.store_proof(conn, proof_of())),
}


@pytest.mark.parametrize("stored, trigger, call", WRITE_FAILS.values(), ids=list(WRITE_FAILS))
def test_a_write_that_fails_after_the_open_leaves_nothing_written(root, opened, stored, trigger, call):
    conn = opened()
    lifecycle(conn, stored)
    before = dump(root)
    conn.execute(f"CREATE TRIGGER boom {trigger} BEGIN SELECT RAISE(ABORT, 'boom'); END")

    with pytest.raises(sqlite3.DatabaseError, match="boom"):
        call(conn)

    assert dump(root) == before  # a merge's supersede step is rolled back with the failed insert
    assert not conn.in_transaction


@pytest.mark.parametrize("make", [lambda path: path.write_bytes(b"not a database" * 100), lambda path: path.mkdir()], ids=["junk", "directory"])
def test_a_store_path_that_cannot_be_opened_raises_and_is_left_as_it_is(root, make):
    path = root / "kanban" / store.STORE_NAME
    path.parent.mkdir()
    make(path)
    before = path.read_bytes() if path.is_file() else None

    for call in (store.connect, intake):
        with pytest.raises(sqlite3.DatabaseError):
            call()

    assert (path.read_bytes() if path.is_file() else None) == before


def _between(conn, rival) -> list:
    """Run ``rival`` to its end just before ``conn`` begins its write transaction (the first time only)."""
    seen: list = []

    def trace(statement: str) -> None:
        if statement == "BEGIN IMMEDIATE" and not seen:
            seen.append(rival())

    conn.set_trace_callback(trace)
    return seen


RACES = {
    "merge": (None, lambda conn: store.record_merge(conn, **record(3), on_main=True)["recorded"], "website_merges", 3),
    "entry": (None, lambda conn: store.put_entry(conn, entry_of("intent")), "website_log", 1),
    "proof": ("dispatched", lambda conn: store.store_proof(conn, proof_of()), "website_log", 1),
}


@pytest.mark.parametrize("stored, call, table, rows", RACES.values(), ids=list(RACES))
def test_two_passes_recording_the_same_thing_at_once_leave_one_row(root, opened, stored, call, table, rows):
    first, second = opened(), opened()
    lifecycle(first, stored)
    seen = _between(first, lambda: call(second))

    answer = call(first)

    assert (seen, answer) == ([True], False)  # the pass that began second found the other's row inside its own transaction
    assert counted(root, f"SELECT COUNT(*) FROM {table}") == [(rows,)]


def test_two_merge_passes_started_together_leave_one_row(root):
    start, answers = threading.Barrier(2, timeout=30), []

    def one_pass() -> None:
        start.wait()
        answers.append(intake(1)["recorded"])

    passes = [threading.Thread(target=one_pass) for _ in range(2)]
    for each in passes:
        each.start()
    for each in passes:
        each.join(timeout=60)

    assert sorted(answers) == [False, True]
    assert len(counted(root, MERGES)) == 1


def test_the_store_is_the_one_root_file_under_the_dispatcher_worker_environment(board, monkeypatch):
    """The worker's environment (board, task and database pinned to its own board, HERMES_HOME a profile home) and the
    dispatcher's reach the same root file, counted here straight from the file with plain read-only sqlite3."""
    kb, root, repo = board
    kb.create_board("proj-a")
    kb.create_board("other")
    own_db, other_db = (root / "kanban" / "boards" / name / "kanban.db" for name in ("proj-a", "other"))
    profile_home = root / "profiles" / IMPLEMENTER
    profile_home.mkdir(parents=True)
    _write_config(profile_home, enabled=True)
    wanted = root / "kanban" / "release_website_ledger.db"
    dispatcher = store.ledger_path()
    conn = kb.connect(board="proj-a")
    try:
        claimed = kb.claim_task(conn, kb.create_task(conn, title="plain work", assignee=IMPLEMENTER))
        workspace = kb.resolve_workspace(claimed, board="proj-a")
        kb.set_workspace_path(conn, claimed.id, str(workspace))
        env = _spawned_worker_env(kb, claimed, workspace, "proj-a", monkeypatch)
    finally:
        conn.close()
    assert (env["HERMES_KANBAN_TASK"], env["HERMES_KANBAN_DB"], env["HERMES_KANBAN_BOARD"], env["HERMES_HOME"]) == (
        claimed.id, str(own_db), "proj-a", str(profile_home))

    _become(env, monkeypatch)

    assert dispatcher == store.ledger_path() == wanted
    assert store.ledger_path().parent == release_ledger.ledger_path().parent == root / "kanban"
    assert intake(1)["recorded"] is True and intake(1)["recorded"] is False and intake(2, PLATFORM)["recorded"] is True
    assert counted(root, "SELECT merge_commit FROM website_merges", "release_website_ledger.db") == [(sha(0x1001),)]
    assert counted(root, "SELECT COUNT(*) FROM release_members", "release_ledger.db") == [(1,)]
    assert sorted(path for path in root.rglob("*") if "release" in path.name) == [root / "kanban" / "release_ledger.db", wanted]
    assert not (profile_home / "kanban").exists() and not any(own_db.parent.glob("release*"))
    assert kb.kanban_home() == root and kb.register_db_path() == root / "kanban" / "board_register.db"
    assert kb.get_register_entry("proj-a") is not None and kb.get_register_entry("other") is not None
    assert {"default", "proj-a", "other"} <= {entry["slug"] for entry in kb.list_boards()}
    assert kb.board_dir("other") / "kanban.db" == other_db


def _claim_own_path(cursor, row):
    return (row[0], row[1], str(store.ledger_path())) if len(row) == 3 and row[1] == "main" else sqlite3.Row(cursor, row)


def foreign(kind: str, tmp_path: Path) -> sqlite3.Connection:
    """The store's tables reached by another route: a copy of the file, memory, the file with another database attached,
    the file with temporary tables that shadow its own, or a copy whose rows claim the own path."""
    if kind in ("copy", "forged-rows"):
        (tmp_path / "copy").mkdir()
        shutil.copyfile(store.ledger_path(), tmp_path / "copy" / store.STORE_NAME)
        conn = sqlite3.connect(str(tmp_path / "copy" / store.STORE_NAME), isolation_level=None)
    else:
        conn = sqlite3.connect(":memory:" if kind == "memory" else str(store.ledger_path()), isolation_level=None)
    if kind == "attached":
        conn.execute("ATTACH DATABASE ? AS other", (str(tmp_path / "other.db"),))
    if kind == "temp":
        for table in ("website_merges", "website_log"):
            conn.execute(f"CREATE TEMP TABLE {table} AS SELECT * FROM main.{table} WHERE 0")
    conn.row_factory = _claim_own_path if kind == "forged-rows" else sqlite3.Row
    return conn


NOT_OWN = {
    "record_merge": lambda conn: store.record_merge(conn, **record(3), on_main=True), "put_entry": _put(entry_of("intent")),
    "store_proof": lambda conn: store.store_proof(conn, proof_of()), "read_record": store.read_record, "read_log": store.read_log,
    "read_proof": lambda conn: store.read_proof(conn, FACTS.merge),
}


@pytest.mark.parametrize("kind", ["copy", "memory", "attached", "temp", "forged-rows"])
@pytest.mark.parametrize("call", NOT_OWN.values(), ids=list(NOT_OWN))
def test_a_connection_that_is_not_the_own_store_is_refused(root, opened, tmp_path, kind, call):
    lifecycle(opened(), "dispatched")
    before = dump(root)
    other = foreign(kind, tmp_path)
    try:
        with pytest.raises(PermissionError):
            call(other)
    finally:
        other.close()
    assert dump(root) == before


SAMPLES = [
    None, True, False, 0, 1, 5, 6, 10**9, 10**9 + 1, -1, 1.5, [], {}, "", "é", "a\x00b", "x y", "x" * 200, "x" * 201, "0" * 40, "a" * 40,
    "A" * 40, "a" * 41, "a/b", "a/.", "a/..", "a/---", "-a/b", "a-/b", "a" * 39 + "/b", "a" * 40 + "/b", "é/b", WEBSITE, _Disguised("a" * 40),
    "2024-02-29T00:00:00Z", "2026-02-29T00:00:00Z", "1969-12-31T23:59:59Z", "2026-12-01T24:00:00Z", "2026-12-01T10:60:00Z",
    "2026-12-01T10:00:60Z", "2026-13-01T10:00:00Z", "2026-00-10T10:00:00Z", "9999-12-31T23:59:59Z", "2026-12-01T10:01:30Z",
    "move_live", "publish", "branch", "separate", "merge_commit", "squash", "recorded", "verified",
]


def drift(ours, theirs, path: str = "") -> list[str]:
    """Where the store's copy of a shape differs from the receipt check's: keys, kinds, and each small check on SAMPLES.

    The store keeps the receipt check's deep observed records whole instead of copying their shapes, so those are skipped."""
    if ours is store._observed:
        return []
    if callable(ours) and callable(theirs):
        return [] if [ours(value) for value in SAMPLES] == [theirs(value) for value in SAMPLES] else [path]
    if type(ours) is not type(theirs):
        return [path]
    if type(ours) is dict:
        return [path] * (set(ours) != set(theirs)) + [
            bad for key in ours.keys() & theirs.keys() for bad in drift(ours[key], theirs[key], f"{path}.{key}")]
    if type(ours) in (list, tuple):
        return [path] * (len(ours) != len(theirs)) + [bad for a, b in zip(ours, theirs) for bad in drift(a, b, path)]
    return [] if ours == theirs else [path]


def test_the_copies_of_the_receipt_checks_contract_match_it():
    receipt = built._mod()
    assert (store.PRODUCTION_ORIGIN, store.RECEIPT_VERSION, store._MAX_ITEMS) == (receipt.PRODUCTION_ORIGIN, receipt.VERSION, receipt.MAX_ITEMS)
    assert [list(steps) for steps in store._ISSUED] == [list(steps) for steps in receipt._ISSUED_ORDER]
    assert [pattern.pattern for pattern in (store._TOKEN, store._SHA, store._TIME, store._REPO, store._ALNUM)] == [
        pattern.pattern for pattern in (receipt._TOKEN, receipt._SHA, receipt._TIME, receipt._REPO, receipt._ALNUM)]
    assert (drift(store._ENTRY, receipt._ENTRY), drift(store._PROOF, receipt._PROOF)) == ([], [])
    assert store.WEBSITE_REPOSITORY == release_intake._WEBSITE_REPOSITORY


def test_the_drift_check_sees_a_changed_copy():
    receipt = built._mod()
    assert drift({"a": store._sha}, {"a": receipt._is_token}) == [".a"]
    assert drift({"a": store._sha, "b": store._sha}, {"a": receipt._is_sha}) == [""]
    assert drift([store._token], [receipt._is_token, receipt._is_token]) == [""]
    assert drift({"a": store._sha}, {"a": receipt._is_sha}) == []
