"""A follow-on card keeps each owner-added file of its source card as one exact file (owner facts 4291, points 7 to 9).

``_continuation`` makes the one follow-on card of a red-check return, a review return, an update card and the return
of an update. In the write transaction that creates the card it copies each ``owned_path_added`` event of the source
card, kind and stored payload unchanged, in the order of the event ids: the follow-on card then grants the files its
source grants, reads a damaged record as its source does, and refuses a second owner addition. Real boards and git,
built as the existing tests of each kind build them; the direct scenes call ``_continuation`` itself."""

from __future__ import annotations

import contextlib
import json
import sqlite3
import time
import types

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_delivery as kd
from hermes_cli.kanban_added_test_file import OWNED_PATH_ADDED_EVENT_KIND as KIND, check_added_test_file
from hermes_cli.kanban_owned_file_grant import granted_files, outside_paths
from hermes_cli.kanban_owned_path_addition import add_owned_path, add_owned_paths
from tests.hermes_cli.test_kanban_delivery import _git, board  # noqa: F401  (board is a fixture)
from tests.hermes_cli.test_kanban_delivery_auto_merge import armed  # noqa: F401  (armed is a fixture)
from tests.hermes_cli.test_kanban_delivery_exact_base_arm import _setting, exact  # noqa: F401  (exact is a fixture)
from tests.hermes_cli.test_kanban_delivery_publish_step import _approved, _tick
from tests.hermes_cli.test_kanban_delivery_red_check import UNLISTED, red  # noqa: F401  (red is a fixture)
from tests.hermes_cli.test_kanban_delivery_review_cards import _raw, world  # noqa: F401  (world is a fixture)
from tests.hermes_cli.test_kanban_delivery_review_return import (
    CONTINUED, UNLOCKABLE, _branch, _changes_requested, _governed, _ready, _registered,
)
from tests.hermes_cli.test_kanban_delivery_update import _approved_head, _main_moves, _moved_on
from tests.hermes_cli.test_kanban_owned_file_grant import (
    DAMAGED, MULTIBYTE, NOT_STRICT, NOT_UTF8_TEXT, STRICT_AND_ACCEPTED, UNREADABLE, _deny_read, _event,
)
from tests.hermes_cli.test_kanban_owned_file_grant import ADDED as GRANT_ADDED

ADDED = "tests/hermes_cli/test_follow_on_added_one.py"
ADDED_TWO = "tests/hermes_cli/test_follow_on_added_two.py"
NEW = "tests/hermes_cli/test_follow_on_second.py"
BELOW, BELOW_TWO = f"{ADDED}/below.py", f"{ADDED_TWO}/below.py"
BLOB, BLOB_TWO = "b" * 40, "c" * 40
STOP, ACTOR, WHEN = "stop-ref-1", "the-owner", "2026-12-08T10:00:00Z"
REFUSED = ("refused", UNREADABLE)
# What each kind of follow-on card is made from, by the fixture that builds the scene of its existing tests.
FIXTURES = {"red_check": "red", "review_return": "armed", "update_card": "exact", "update_returned": "exact"}
KINDS = list(FIXTURES)
# The rows of the events of one kind of a card, the payload as the bytes the store holds, beside its storage class.
ROWS = ("SELECT id, task_id, run_id, kind, typeof(payload) AS stored, CAST(payload AS BLOB) AS payload, created_at "
        "FROM task_events WHERE task_id = ? AND kind = ? ORDER BY id")
EVERY_ROW = ("SELECT id, task_id, run_id, kind, typeof(payload) AS stored, CAST(payload AS BLOB) AS payload, "
             "created_at FROM task_events ORDER BY id")
ALL_ADDED = EVERY_ROW.replace("ORDER BY id", "WHERE kind = ? ORDER BY id")
DAMAGE = {
    "not_utf8": "UPDATE task_events SET payload = CAST(CAST(payload AS BLOB) || X'FF' AS TEXT) "
                "WHERE task_id = ? AND kind = ?",
    "duplicate_key": "UPDATE task_events SET payload = replace(payload, '{\"path\": ', '{\"path\": \"x\", \"path\": ') "
                     "WHERE task_id = ? AND kind = ?",
}


def _at_base(worktree, base, path):
    """The read of git: the path is a plain file at the base of the card."""
    return "100644", BLOB


def _record(path, blob=BLOB, **more):
    """The payload text of one ``owned_path_added`` event, as the kernel's writer stores it."""
    return json.dumps({"path": path, "blob": blob, "stop_ref": STOP, "actor": ACTOR, "added_at": WHEN, **more},
                      ensure_ascii=False)


def _read(conn, card):
    """What the kernel's read of a card's owner-added files gives: the set, or the refusal and its words."""
    try:
        return granted_files(conn, card)
    except kb.WorktreeScopeError as refusal:
        return ("refused", str(refusal))


def _reads(db, *cards):
    with kb.connect_closing(db_path=db) as conn:
        return [_read(conn, card) for card in cards]


def _owned(db, card):
    with kb.connect_closing(db_path=db) as conn:
        return list(kb.get_task(conn, card).owned_paths)


def _added(db, card):
    return _raw(db, ROWS, card, KIND)


def _stored(rows):
    """What a copy must keep of its source: the kind, the storage class and the bytes of the payload, in order."""
    return [(row["kind"], row["stored"], row["payload"]) for row in rows]


def _dump(db):
    return _raw(db, "SELECT * FROM tasks ORDER BY id"), _raw(db, EVERY_ROW), _raw(db, "SELECT * FROM task_links")


def _grant(db, tid, *files):
    """The owner adds one file, or two with addition_size 2, to the source card, written by the kernel's own writers;
    they take a blocked card only, so the card is blocked while they run."""
    with kb.connect_closing(db_path=db) as conn, kb.write_txn(conn):
        status = conn.execute("SELECT status FROM tasks WHERE id = ?", (tid,)).fetchone()[0]
        conn.execute("UPDATE tasks SET status = 'blocked' WHERE id = ?", (tid,))
        if len(files) == 1:
            added = add_owned_path(conn, tid, files[0], blob=BLOB, stop_ref=STOP, actor=ACTOR, added_at=WHEN)
        else:
            added = add_owned_paths(conn, tid, list(files), blobs=[BLOB, BLOB_TWO][:len(files)], stop_ref=STOP,
                                    actor=ACTOR, added_at=WHEN)
        conn.execute("UPDATE tasks SET status = ? WHERE id = ?", (status, tid))
    assert added is True


def _scene(request, kind, setup=lambda db, tid: None):
    """H of a source card is ready to go back to its builder the way ``kind`` does it, as the existing tests of that
    kind build it; ``setup(db, tid)`` changes the source card first. Nothing has run yet."""
    scene = request.getfixturevalue(FIXTURES[kind])
    _, root, repo, gh = scene
    if kind == "red_check":
        tid, head = _ready(scene)
    elif kind == "review_return":
        tid, head, _ = _changes_requested(scene)
    elif kind == "update_card":
        tid, head, _, _ = _moved_on(scene)
    else:
        tid, head, _ = _approved_head(scene)
        _main_moves(scene, "src/impl/feature.py", "ok = True\n")
        _setting(root, "true")
    db = kb.kanban_db_path()
    setup(db, tid)
    if kind == "red_check":
        gh["tests"] = [UNLISTED]
    return types.SimpleNamespace(kind=kind, db=db, tid=tid, head=head, gh=gh, root=root, repo=repo)


def _follow(db, tid):
    [card] = _raw(db, CONTINUED, tid)
    return card


def _go(scene):
    """One pass of the delivery step; the follow-on card of the source card, as the row of its table."""
    _tick(kb)
    card = _follow(scene.db, scene.tid)
    assert card["branch_name"].startswith("delivery-update/" if scene.kind == "update_card" else "delivery-return/")
    return card


# ---------------------------------------------------------------------------
# The follow-on card of each of the four kinds: point 13, cases a to e
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
def test_a_one_owner_added_file_is_granted_alone_by_the_follow_on_card_and_a_path_below_it_is_outside(request, kind):
    scene = _scene(request, kind, lambda db, tid: _grant(db, tid, ADDED))

    follow = _go(scene)

    source, followed = _reads(scene.db, scene.tid, follow["id"])
    assert source == frozenset({ADDED})
    assert followed == frozenset({ADDED})
    owned = _owned(scene.db, follow["id"])
    assert owned == _owned(scene.db, scene.tid) == ["src/impl", ADDED]
    paths = [ADDED, BELOW, "src/impl/inside.py", "tests/hermes_cli/test_other.py"]
    assert outside_paths(paths, owned, followed) == [BELOW, "tests/hermes_cli/test_other.py"]
    assert _stored(_added(scene.db, follow["id"])) == _stored(_added(scene.db, scene.tid))
    assert len(_added(scene.db, follow["id"])) == 1


@pytest.mark.parametrize("kind", KINDS)
def test_b_two_owner_added_files_with_addition_size_2_are_both_granted_alone_by_the_follow_on_card(request, kind):
    scene = _scene(request, kind, lambda db, tid: _grant(db, tid, ADDED, ADDED_TWO))

    follow = _go(scene)

    source, followed = _reads(scene.db, scene.tid, follow["id"])
    assert source == frozenset({ADDED, ADDED_TWO})
    assert followed == frozenset({ADDED, ADDED_TWO})
    owned = _owned(scene.db, follow["id"])
    assert owned == _owned(scene.db, scene.tid) == ["src/impl", ADDED, ADDED_TWO]
    assert outside_paths([ADDED, ADDED_TWO, BELOW, BELOW_TWO], owned, followed) == [BELOW, BELOW_TWO]
    copies = _added(scene.db, follow["id"])
    assert _stored(copies) == _stored(_added(scene.db, scene.tid))
    assert [json.loads(row["payload"])["addition_size"] for row in copies] == [2, 2]


@pytest.mark.parametrize("damage", list(DAMAGE))
@pytest.mark.parametrize("kind", KINDS)
def test_c_a_damaged_record_of_the_source_card_refuses_the_read_of_the_follow_on_card(request, kind, damage):
    def damaged(db, tid):
        _grant(db, tid, ADDED)
        _raw(db, DAMAGE[damage], tid, KIND)

    scene = _scene(request, kind, damaged)

    follow = _go(scene)

    source, followed = _reads(scene.db, scene.tid, follow["id"])
    assert source == REFUSED
    assert followed == REFUSED
    assert _stored(_added(scene.db, follow["id"])) == _stored(_added(scene.db, scene.tid))


@pytest.mark.parametrize("kind", KINDS)
def test_d_a_source_card_with_no_owner_added_file_gives_a_follow_on_card_with_none(request, kind):
    scene = _scene(request, kind)

    follow = _go(scene)

    assert _added(scene.db, scene.tid) == _added(scene.db, follow["id"]) == []
    assert _raw(scene.db, "SELECT id FROM task_events WHERE kind = ?", KIND) == []
    assert _reads(scene.db, scene.tid, follow["id"]) == [frozenset(), frozenset()]
    assert _owned(scene.db, follow["id"]) == ["src/impl"]
    # Nothing changed for it: its own first addition is taken as before and is then its one file.
    _raw(scene.db, "UPDATE tasks SET status = 'blocked' WHERE id = ?", follow["id"])
    with kb.connect_closing(db_path=scene.db) as conn, kb.write_txn(conn):
        assert add_owned_path(conn, follow["id"], NEW, blob=BLOB, stop_ref=STOP, actor=ACTOR, added_at=WHEN) is True
    assert _reads(scene.db, follow["id"]) == [frozenset({NEW})]


@pytest.mark.parametrize("kind", KINDS)
def test_e_the_blocked_follow_on_card_refuses_a_second_addition_as_its_source_card_does(request, kind):
    scene = _scene(request, kind, lambda db, tid: _grant(db, tid, ADDED))
    follow = _go(scene)
    cards = (scene.tid, follow["id"])
    _raw(scene.db, "UPDATE tasks SET status = 'blocked' WHERE id IN (?, ?)", *cards)
    before = _dump(scene.db)

    with kb.connect_closing(db_path=scene.db) as conn:
        codes = [check_added_test_file(conn, card, NEW, read_base_entry=_at_base).code for card in cards]
    with kb.connect_closing(db_path=scene.db) as conn, kb.write_txn(conn):
        written = [add_owned_path(conn, card, NEW, blob=BLOB, stop_ref=STOP, actor=ACTOR, added_at=WHEN)
                   for card in cards]

    assert (codes[0], written[0]) == ("second_addition", False)
    assert (codes[1], written[1]) == ("second_addition", False)
    assert _dump(scene.db) == before


@pytest.mark.parametrize("kind", KINDS)
def test_f_a_second_pass_for_the_same_source_card_and_head_writes_no_further_event(request, kind, monkeypatch):
    scene = _scene(request, kind, lambda db, tid: _grant(db, tid, ADDED, ADDED_TWO))
    real, calls = kd._continuation, []

    def spy(conn, db_path, row, body, branch):
        calls.append((db_path, dict(row), body, branch))
        return real(conn, db_path, row, body, branch)

    monkeypatch.setattr(kd, "_continuation", spy)
    follow = _go(scene)
    first = _raw(scene.db, ALL_ADDED, KIND)
    assert calls
    assert [row["task_id"] for row in first] == [scene.tid, scene.tid, follow["id"], follow["id"]]

    _tick(kb)
    with kb.connect_closing(db_path=scene.db) as conn, kb.write_txn(conn):
        again = real(conn, *calls[0])

    assert again["rework"] == follow["id"]
    assert _raw(scene.db, ALL_ADDED, KIND) == first
    assert _follow(scene.db, scene.tid)["id"] == follow["id"]


def _refusal_after_create_task(monkeypatch, tid):
    """Once create_task has made the follow-on card of ``tid``, its workspace stands elsewhere, so that the check of
    _continuation itself refuses the pass. ``seen["copies"]`` is what the transaction held of the card's owner-added
    events when that check read the card; with ``seen["on"]`` false the next pass goes through."""
    seen, make, read = {"on": True}, kb.create_task, kb.get_task

    def create_task(conn, *args, **kwargs):
        card = make(conn, *args, **kwargs)
        if seen["on"] and tid in (kwargs.get("parents") or []):
            seen["card"] = card
            conn.execute("UPDATE tasks SET workspace_path = '/elsewhere' WHERE id = ?", (card,))
        return card

    def get_task(conn, task_id, *args, **kwargs):
        if seen["on"] and task_id == seen.get("card") and "copies" not in seen:
            seen["copies"] = conn.execute("SELECT COUNT(*) FROM task_events WHERE task_id = ? AND kind = ?",
                                          (task_id, KIND)).fetchone()[0]
        return read(conn, task_id, *args, **kwargs)

    monkeypatch.setattr(kb, "create_task", create_task)
    monkeypatch.setattr(kb, "get_task", get_task)
    return seen


def _not_committing(monkeypatch, tid):
    """The outermost write transaction that holds the follow-on card of ``tid`` raises as it ends, so it rolls back.
    ``seen["copies"]`` is what it held of the card's owner-added events; with ``seen["on"]`` false the next pass
    goes through."""
    seen, real = {"on": True, "depth": {}}, kb.write_txn

    @contextlib.contextmanager
    def write_txn(conn, *args, **kwargs):
        seen["depth"][id(conn)] = seen["depth"].get(id(conn), 0) + 1
        try:
            with real(conn, *args, **kwargs) as held:
                yield held
                card = conn.execute("SELECT id FROM tasks WHERE id IN (SELECT child_id FROM task_links "
                                    "WHERE parent_id = ?) AND idempotency_key IS NULL", (tid,)).fetchone()
                if seen["on"] and seen["depth"][id(conn)] == 1 and card:
                    seen["card"] = card[0]
                    seen["copies"] = conn.execute("SELECT COUNT(*) FROM task_events WHERE task_id = ? AND kind = ?",
                                                  (card[0], KIND)).fetchone()[0]
                    raise RuntimeError("the write transaction that made the follow-on card does not commit")
        finally:
            seen["depth"][id(conn)] -= 1

    monkeypatch.setattr(kb, "write_txn", write_txn)
    return seen


def _nothing_stays_then_the_next_pass_copies(scene, seen):
    """After the failed pass: no card and no copy of the owner-added events; then, the seam off, the next pass makes
    the follow-on card with exactly the copies of its source card."""
    assert seen.get("card"), "the follow-on card was made in the pass"
    assert seen.get("copies") == 2
    assert _raw(scene.db, CONTINUED, scene.tid) == []
    assert _raw(scene.db, "SELECT id FROM tasks WHERE id = ?", seen["card"]) == []
    assert [row["task_id"] for row in _raw(scene.db, ALL_ADDED, KIND)] == [scene.tid, scene.tid]
    seen["on"] = False

    follow = _go(scene)

    assert follow["id"] != seen["card"]
    assert len(_added(scene.db, follow["id"])) == 2
    assert _stored(_added(scene.db, follow["id"])) == _stored(_added(scene.db, scene.tid))
    assert _reads(scene.db, scene.tid, follow["id"]) == [frozenset({ADDED, ADDED_TWO})] * 2


@pytest.mark.parametrize("kind", KINDS)
def test_g_a_refusal_after_create_task_leaves_no_new_card_and_no_copied_event(request, kind, monkeypatch):
    scene = _scene(request, kind, lambda db, tid: _grant(db, tid, ADDED, ADDED_TWO))
    seen = _refusal_after_create_task(monkeypatch, scene.tid)

    _tick(kb)

    _nothing_stays_then_the_next_pass_copies(scene, seen)


@pytest.mark.parametrize("kind", KINDS)
def test_g_a_creating_transaction_that_does_not_commit_leaves_no_new_card_and_no_copied_event(
        request, kind, monkeypatch):
    scene = _scene(request, kind, lambda db, tid: _grant(db, tid, ADDED, ADDED_TWO))
    seen = _not_committing(monkeypatch, scene.tid)

    _tick(kb)

    _nothing_stays_then_the_next_pass_copies(scene, seen)


# ---------------------------------------------------------------------------
# _continuation called itself, on a source card whose events are set as each case needs them
# ---------------------------------------------------------------------------


def _direct(board):
    """The source card of a board with a repository, its H and the branch of the return made at H: what the callers
    of _continuation hold when they call it."""
    _, _, repo = board
    db = kb.kanban_db_path()
    tid, head = _approved(kb, repo)
    _registered(db, tid, repo)
    name = _branch(tid, head)
    _git(repo, "branch", name, head)
    return types.SimpleNamespace(db=db, tid=tid, head=head, repo=repo, name=name)


def _own(scene, *files):
    """The owned paths of the source card: its folder, then the owner-added ``files``, which come last."""
    _raw(scene.db, "UPDATE tasks SET owned_paths = ? WHERE id = ?", json.dumps(["src/impl", *files]), scene.tid)


def _put(scene, *payloads, kind=KIND, card=None, as_text=False):
    """The events as given, one row each in this order, on the source card (or ``card``)."""
    with kb.connect_closing(db_path=scene.db) as conn:
        for payload in payloads:
            _event(conn, card or scene.tid, payload, kind, as_text=as_text)


def _call(scene, head=None, name=None, setup=lambda conn: None):
    """_continuation as its callers call it: in a write transaction of its own, which commits when the call returns;
    ``setup`` first prepares the connection."""
    with kb.connect_closing(db_path=scene.db) as conn:
        setup(conn)
        with kb.write_txn(conn):
            row = {"source_task_id": scene.tid, "pull_request_head": head or scene.head}
            return kd._continuation(conn, scene.db, row, "the body", (scene.repo, name or scene.name))


def _shape(*payloads, files=(GRANT_ADDED,), as_text=False):
    return list(payloads), files, as_text


SECOND = "tests/test_added_second.py"
_PAIR = {"addition_size": 2}
ACCEPTED = {
    "one-file": _shape(_record(ADDED), files=(ADDED,)),
    "two-files-with-addition-size-2": _shape(_record(ADDED, **_PAIR), _record(ADDED_TWO, BLOB_TWO, **_PAIR),
                                             files=(ADDED, ADDED_TWO)),
    "stored-by-the-previous-version-the-path-only": _shape(json.dumps({"path": ADDED}), files=(ADDED,)),
    "stored-by-the-previous-version-the-path-repeated": _shape(*[json.dumps({"path": ADDED})] * 3, files=(ADDED,)),
    "a-multibyte-path-as-utf-8": _shape(_record(MULTIBYTE), files=(MULTIBYTE,)),
    "a-multibyte-path-escaped": _shape(json.dumps({"path": MULTIBYTE, "stop_ref": STOP}, ensure_ascii=True),
                                       files=(MULTIBYTE,)),
    "extra-keys-spaces-and-newlines": _shape("\n  " + _record(ADDED, note="a", n=1, x=1.5, ok=True, none=None,
                                                              list=[1, {"a": 2}]) + "  \n", files=(ADDED,)),
    "an-escaped-nul-in-an-extra-key": _shape(_record(ADDED, note="a\u0000b"), files=(ADDED,)),
    "a-blob-holding-utf-8-json": _shape(_record(ADDED).encode(), files=(ADDED,)),
    **{f"strict-{name}": _shape(payload) for name, payload in STRICT_AND_ACCEPTED.items()},
}
# Records the read of the source card refuses, each named with the files its owned list ends with.
CUT = _record(GRANT_ADDED, **_PAIR)
REFUSED_SHAPES = {
    **{f"damaged-{name}": _shape(payload) for name, payload in DAMAGED.items()},
    **{f"not-strict-{name}": _shape(payload) for name, payload in NOT_STRICT.items()},
    "text-that-is-not-utf-8": _shape(NOT_UTF8_TEXT, as_text=True),
    "valid-json-then-a-nul": _shape(_record(GRANT_ADDED) + "\x00"),
    "valid-json-then-a-nul-then-text": _shape(_record(GRANT_ADDED) + "\x00" + _record(GRANT_ADDED)),
    "a-multibyte-path-cut-in-the-middle-of-a-character": _shape(_record(MULTIBYTE).encode()[:-30] + b"\xc3"),
    "addition-size-0": _shape(_record(GRANT_ADDED, addition_size=0)),
    "addition-size-negative": _shape(_record(GRANT_ADDED, addition_size=-2)),
    "addition-size-as-text": _shape(_record(GRANT_ADDED, addition_size="2")),
    "a-pair-cut-to-one-event": _shape(CUT),
    "a-pair-with-two-stop-references": _shape(
        _record(ADDED, **_PAIR), _record(ADDED_TWO, BLOB_TWO, stop_ref="x", **_PAIR), files=(ADDED, ADDED_TWO)),
    "a-pair-naming-one-file-twice": _shape(_record(ADDED, **_PAIR), _record(ADDED, BLOB_TWO, **_PAIR), files=(ADDED,)),
    "two-records-of-one-file-each": _shape(_record(ADDED), _record(ADDED_TWO, BLOB_TWO), files=(ADDED, ADDED_TWO)),
    "stored-by-the-previous-version-two-paths": _shape(json.dumps({"path": ADDED}), json.dumps({"path": ADDED_TWO}),
                                                       files=(ADDED, ADDED_TWO)),
}


@pytest.mark.parametrize("name", list(ACCEPTED))
def test_the_copy_of_a_record_the_read_accepts_keeps_its_stored_bytes_and_the_follow_on_grants_what_its_source_does(
        board, name):
    payloads, files, as_text = ACCEPTED[name]
    scene = _direct(board)
    _own(scene, *files)
    _put(scene, *payloads, as_text=as_text)
    source = _added(scene.db, scene.tid)
    assert _reads(scene.db, scene.tid) == [frozenset(files)]

    follow = _call(scene)["rework"]

    copies = _added(scene.db, follow)
    assert _stored(copies) == _stored(source)
    assert [row["task_id"] for row in copies] == [follow] * len(payloads)
    assert _added(scene.db, scene.tid) == source
    assert _owned(scene.db, follow) == _owned(scene.db, scene.tid)
    assert _reads(scene.db, follow) == [frozenset(files)]


@pytest.mark.parametrize("name", list(REFUSED_SHAPES))
def test_the_copy_of_a_record_the_read_refuses_stays_as_damaged_so_the_follow_on_refuses_as_its_source_does(
        board, name):
    payloads, files, as_text = REFUSED_SHAPES[name]
    scene = _direct(board)
    _own(scene, *files)
    _put(scene, *payloads, as_text=as_text)
    source = _added(scene.db, scene.tid)
    assert _reads(scene.db, scene.tid) == [REFUSED]

    follow = _call(scene)["rework"]

    copies = _added(scene.db, follow)
    assert _stored(copies) == _stored(source)
    assert _added(scene.db, scene.tid) == source
    assert _reads(scene.db, follow) == [REFUSED]


PAIR_PAYLOADS, PAIR_FILES, _ = ACCEPTED["two-files-with-addition-size-2"]
NEW_TWO = "tests/hermes_cli/test_follow_on_second_two.py"
DECOYS = ("owned_path_removed", f"{KIND}_x", f"{KIND} ", KIND.upper(), "comment")


def _pair_scene(board):
    scene = _direct(board)
    _own(scene, *PAIR_FILES)
    _put(scene, *PAIR_PAYLOADS)
    return scene


def test_the_copies_follow_the_order_of_the_event_ids_though_the_times_of_the_events_run_the_other_way(board):
    scene = _pair_scene(board)
    _raw(scene.db, "UPDATE task_events SET created_at = 1000 - id WHERE task_id = ? AND kind = ?", scene.tid, KIND)
    source = _added(scene.db, scene.tid)
    assert source[0]["created_at"] > source[1]["created_at"]
    assert _reads(scene.db, scene.tid) == [frozenset(PAIR_FILES)]

    follow = _call(scene)["rework"]

    copies = _added(scene.db, follow)
    assert [json.loads(row["payload"])["path"] for row in copies] == list(PAIR_FILES)
    assert _stored(copies) == _stored(source)
    assert [row["id"] for row in copies] == sorted(row["id"] for row in copies)
    assert _reads(scene.db, follow) == [frozenset(PAIR_FILES)]


def test_only_the_owner_added_events_of_the_source_card_are_copied(board):
    scene = _direct(board)
    _own(scene, ADDED)
    with kb.connect_closing(db_path=scene.db) as conn:
        other = kb.create_task(conn, title="another card", assignee="worker")
    for kind in DECOYS:
        _put(scene, _record(ADDED), kind=kind)
    _put(scene, _record(ADDED))
    for kind in DECOYS:
        _put(scene, _record(ADDED), kind=kind)
    _put(scene, _record(ADDED_TWO, BLOB_TWO), card=other)
    _put(scene, None, kind=KIND, card=other)
    events = "SELECT id, task_id, kind FROM task_events WHERE task_id IN (?, ?) AND id <= ? ORDER BY id"
    sources = _raw(scene.db, events, scene.tid, other, 10 ** 9)

    follow = _call(scene)["rework"]

    assert _raw(scene.db, events, scene.tid, other, sources[-1]["id"]) == sources
    kinds = [row["kind"] for row in _raw(scene.db, "SELECT kind FROM task_events WHERE task_id = ?", follow)]
    assert kinds == ["created", KIND]
    assert not set(kinds) & set(DECOYS)
    assert _stored(_added(scene.db, follow)) == _stored(_added(scene.db, scene.tid))
    assert _reads(scene.db, follow) == [frozenset({ADDED})]


def test_a_copy_is_a_new_row_of_the_new_card_with_no_run_made_at_the_time_of_the_copy(board):
    scene = _pair_scene(board)
    _raw(scene.db, "UPDATE task_events SET created_at = 1, run_id = (SELECT MIN(id) FROM task_runs WHERE task_id = ?) "
         "WHERE task_id = ? AND kind = ?", scene.tid, scene.tid, KIND)
    source = _added(scene.db, scene.tid)
    assert [row["run_id"] is not None for row in source] == [True, True]
    assert {row["created_at"] for row in source} == {1}

    before = int(time.time())
    follow = _call(scene)["rework"]
    after = int(time.time())

    copies = _added(scene.db, follow)
    assert len(copies) == 2
    assert [row["run_id"] for row in copies] == [None, None]
    assert all(before <= row["created_at"] <= after for row in copies)
    assert min(row["id"] for row in copies) > max(row["id"] for row in source)
    assert _added(scene.db, scene.tid) == source


def test_a_read_of_the_events_that_raises_leaves_no_card_and_no_copied_event(board, monkeypatch):
    scene = _pair_scene(board)
    source = _added(scene.db, scene.tid)
    make = kb.create_task

    def create_task(conn, *args, **kwargs):
        card = make(conn, *args, **kwargs)
        _deny_read(conn, "task_events", "payload")
        return card

    monkeypatch.setattr(kb, "create_task", create_task)
    with pytest.raises(sqlite3.Error):
        _call(scene)
    monkeypatch.setattr(kb, "create_task", make)

    assert _raw(scene.db, CONTINUED, scene.tid) == []
    assert _raw(scene.db, ALL_ADDED, KIND) == source
    assert _call(scene)["rework"] == _follow(scene.db, scene.tid)["id"]
    assert _stored(_added(scene.db, _follow(scene.db, scene.tid)["id"])) == _stored(source)


@pytest.mark.parametrize("copy", [0, 1], ids=["the-first-copy", "the-second-copy"])
def test_a_write_of_a_copy_that_fails_after_the_card_is_made_leaves_no_card_and_no_copied_event(board, copy):
    scene = _pair_scene(board)
    source = _added(scene.db, scene.tid)

    def failing(conn):
        conn.execute(f"CREATE TEMP TRIGGER copy_fails BEFORE INSERT ON main.task_events WHEN NEW.kind = '{KIND}' "
                     f"AND NEW.task_id != '{scene.tid}' AND (SELECT COUNT(*) FROM main.task_events WHERE "
                     f"kind = '{KIND}' AND task_id = NEW.task_id) = {copy} BEGIN SELECT RAISE(ABORT, 'disk full'); END")

    with pytest.raises(sqlite3.Error, match="disk full"):
        _call(scene, setup=failing)

    assert _raw(scene.db, CONTINUED, scene.tid) == []
    assert _raw(scene.db, ALL_ADDED, KIND) == source
    follow = _call(scene)["rework"]
    assert _stored(_added(scene.db, follow)) == _stored(source)


def test_a_caller_that_does_not_commit_leaves_neither_the_card_nor_its_copies_to_another_connection(board):
    scene = _pair_scene(board)
    source = _added(scene.db, scene.tid)
    witness = sqlite3.connect(scene.db)
    held = ("SELECT (SELECT COUNT(*) FROM tasks WHERE id = :card), "
            "(SELECT COUNT(*) FROM task_events WHERE task_id = :card)")
    try:
        with kb.connect_closing(db_path=scene.db) as conn:
            with pytest.raises(RuntimeError, match="no commit"), kb.write_txn(conn):
                row = {"source_task_id": scene.tid, "pull_request_head": scene.head}
                card = kd._continuation(conn, scene.db, row, "the body", (scene.repo, scene.name))["rework"]
                assert tuple(conn.execute(held, {"card": card}).fetchone()) == (1, 3)  # the card: its event, 2 copies
                assert tuple(witness.execute(held, {"card": card}).fetchone()) == (0, 0)
                raise RuntimeError("no commit")
        assert tuple(witness.execute(held, {"card": card}).fetchone()) == (0, 0)
        assert _raw(scene.db, CONTINUED, scene.tid) == []
        assert _raw(scene.db, ALL_ADDED, KIND) == source

        follow = _call(scene)["rework"]

        assert tuple(witness.execute(held, {"card": follow}).fetchone()) == (1, 3)
        assert _stored(_added(scene.db, follow)) == _stored(source)
    finally:
        witness.close()


def test_a_follow_on_card_that_is_found_gets_no_copy_though_its_source_holds_the_events_now(board):
    scene = _direct(board)
    _own(scene, ADDED)
    follow = _call(scene)["rework"]
    assert _added(scene.db, follow) == []
    _put(scene, _record(ADDED))
    source = _added(scene.db, scene.tid)
    assert len(source) == 1

    again = _call(scene)["rework"]

    assert again == follow
    assert _added(scene.db, follow) == []
    assert _added(scene.db, scene.tid) == source
    assert _raw(scene.db, ALL_ADDED, KIND) == source


def test_a_second_call_for_the_same_source_card_and_head_writes_no_further_event(board):
    scene = _pair_scene(board)
    follow = _call(scene)["rework"]
    rows = _raw(scene.db, ALL_ADDED, KIND)
    assert [row["task_id"] for row in rows] == [scene.tid, scene.tid, follow, follow]

    again = _call(scene)["rework"]
    _put(scene, _record(ADDED, BLOB_TWO))
    last = _call(scene)["rework"]

    assert (again, last) == (follow, follow)
    assert _raw(scene.db, ALL_ADDED, KIND)[:4] == rows
    every = [row["task_id"] for row in _raw(scene.db, ALL_ADDED, KIND)]
    assert every == [scene.tid, scene.tid, follow, follow, scene.tid]


def test_another_head_of_the_source_card_gets_its_own_follow_on_card_with_the_copies_too(board):
    scene = _pair_scene(board)
    first = _call(scene)["rework"]
    _git(scene.repo, "commit", "--allow-empty", "-m", "another head")
    head = _git(scene.repo, "rev-parse", "HEAD")
    name = _branch(scene.tid, head)
    _git(scene.repo, "branch", name, head)

    second = _call(scene, head=head, name=name)["rework"]

    assert second != first
    source = _added(scene.db, scene.tid)
    assert _stored(_added(scene.db, first)) == _stored(source) == _stored(_added(scene.db, second))
    assert _reads(scene.db, scene.tid, first, second) == [frozenset(PAIR_FILES)] * 3


@pytest.mark.parametrize("shape", ["one-file", "two-files-with-addition-size-2"])
def test_the_blocked_follow_on_card_refuses_a_second_addition_by_the_check_and_by_both_writers(board, shape):
    payloads, files, _ = ACCEPTED[shape]
    scene = _direct(board)
    _own(scene, *files)
    _put(scene, *payloads)
    follow = _call(scene)["rework"]
    _raw(scene.db, "UPDATE tasks SET status = 'blocked' WHERE id = ?", follow)
    before = _dump(scene.db)

    with kb.connect_closing(db_path=scene.db) as conn, kb.write_txn(conn):
        code = check_added_test_file(conn, follow, NEW, read_base_entry=_at_base).code
        one = add_owned_path(conn, follow, NEW, blob=BLOB, stop_ref=STOP, actor=ACTOR, added_at=WHEN)
        two = add_owned_paths(conn, follow, [NEW, NEW_TWO], blobs=[BLOB, BLOB_TWO], stop_ref=STOP, actor=ACTOR,
                              added_at=WHEN)

    assert (code, one, two) == ("second_addition", False, False)
    assert _dump(scene.db) == before


def test_a_source_card_with_no_owner_added_event_gives_a_follow_on_card_with_none_though_other_events_look_like_one(
        board):
    scene = _direct(board)
    _own(scene, ADDED)
    with kb.connect_closing(db_path=scene.db) as conn:
        other = kb.create_task(conn, title="another card", assignee="worker")
    for kind in DECOYS:
        _put(scene, _record(ADDED), kind=kind)
    _put(scene, _record(ADDED), card=other)

    follow = _call(scene)["rework"]

    assert _added(scene.db, follow) == []
    kinds = _raw(scene.db, "SELECT kind FROM task_events WHERE task_id = ?", follow)
    assert [row["kind"] for row in kinds] == ["created"]
    assert _reads(scene.db, follow) == [frozenset()]


@pytest.mark.parametrize("route", ["unadmitted", "lock_only"])
def test_a_follow_on_card_made_parked_has_the_copies_of_its_source_card_too(request, route):
    change, _ = UNLOCKABLE[route]

    def governed(db, tid):
        _grant(db, tid, ADDED, ADDED_TWO)
        _governed(kb, tid, "routine")
        _raw(db, f"UPDATE tasks SET {change} WHERE id = ?", tid)

    scene = _scene(request, "review_return", governed)

    follow = _go(scene)

    parked = _raw(scene.db, "SELECT id FROM task_events WHERE task_id = ? AND kind = 'model_route_unapproved'",
                  follow["id"])
    assert len(parked) == 1
    assert _stored(_added(scene.db, follow["id"])) == _stored(_added(scene.db, scene.tid))
    assert len(_added(scene.db, follow["id"])) == 2
    assert _reads(scene.db, scene.tid, follow["id"]) == [frozenset({ADDED, ADDED_TWO})] * 2
