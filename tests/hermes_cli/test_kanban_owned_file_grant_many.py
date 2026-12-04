"""Up to two owner-added test files on one card are exact owned files at the kernel's two scope checks.

The kernel reads each owned path as a prefix. The one or two files the owner added to a card in one
addition (its ``owned_path_added`` events) admit only themselves, every other owned path keeps its
prefix meaning, and a record that is not one such addition refuses: a pair with one of its two events
gone (it carries ``addition_size``), and approval events that are repeated or in another count than
the writer leaves. ``add_owned_paths`` is the writer of the new record and ``add_owned_path`` the
writer of the one-file record, so the tests also run the writers and the reader against each other.
"""

from __future__ import annotations

import inspect
import json
import sqlite3
import subprocess
import threading
import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_owned_file_grant as grant
from hermes_cli import kanban_owned_path_addition as addition
from hermes_cli.kanban_added_test_file import OWNED_PATH_ADDED_EVENT_KIND

FIRST = "tests/test_first.py"
SECOND = "tests/test_second.py"
THIRD = "tests/test_third.py"
FOURTH = "tests/test_fourth.py"
FOLDER = "src/owned"
OWNED = [FOLDER, FIRST, SECOND]  # the list of a card after one addition of two files
BELOW_FIRST = f"{FIRST}/child.py"
BELOW_SECOND = f"{SECOND}/child.py"
BELOW_FOLDER = f"{FOLDER}/new.py"
MULTIBYTE = ["tests/tëst_ünï.py", "tests/测试_文件.py"]
STOP = "stop_" + "2" * 32
OTHER_STOP = "stop_" + "3" * 32
UNREADABLE = "an owner-added path of this card could not be read"
ROUTES = ["handoff", "completion"]
BLOBS = {FIRST: "ab" * 20, SECOND: "cd" * 20, THIRD: "ef" * 20}
SPARE_BLOB = "12" * 20
GIVEN = {"stop_ref": STOP, "actor": "Ménü 🙂", "added_at": "2026-01-01T00:00:00Z"}
MISSING = object()


def _git(cwd: Path, *args: str) -> str:
    result = subprocess.run(
        [
            "git",
            "-C",
            str(cwd),
            "-c",
            "user.name=Test User",
            "-c",
            "user.email=test@example.com",
            "-c",
            "commit.gpgsign=false",
            *args,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(
        ["git", "init", "-b", "main", str(repo)], check=True, capture_output=True, text=True
    )
    files = {
        "README.md": "base\n",
        f"{FOLDER}/keep.py": "keep = 1\n",
        FIRST: "first = 1\n",
        SECOND: "second = 1\n",
        THIRD: "third = 1\n",
    }
    for name, text in files.items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(text, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "init")
    return repo


def _materialize(conn, task_id: str) -> Path:
    claimed = kb.claim_task(conn, task_id, claimer=f"claim-{task_id}")
    assert claimed is not None
    workspace, branch = kb._resolve_worktree_workspace(claimed)
    kb.set_workspace_path(conn, task_id, workspace)
    kb.set_branch_name(conn, task_id, branch)
    kb.record_worktree_base(conn, task_id, workspace)
    return workspace


def _record(path, **changes) -> str:
    """The payload text the writer leaves for *path*; ``MISSING`` drops one of its five keys."""
    payload = {
        "path": path,
        "blob": BLOBS.get(path, SPARE_BLOB),
        "stop_ref": STOP,
        "actor": GIVEN["actor"],
        "added_at": GIVEN["added_at"],
    }
    for key, value in changes.items():
        if value is MISSING:
            payload.pop(key, None)
        else:
            payload[key] = value
    return json.dumps(payload, ensure_ascii=False)


def _only_path(path, **keys) -> str:
    """The shortest record: what a version before the stop reference left, or a hand-made event; *keys* adds keys."""
    return json.dumps({"path": path, **keys}, ensure_ascii=False)


def _sized(path, size=2, **changes) -> str:
    """One event of a two-file addition as the writer leaves it: the five keys and ``addition_size``."""
    return _record(path, addition_size=size, **changes)


def _pair(**changes) -> list[str]:
    """The two events of one addition of FIRST and SECOND."""
    return [_sized(FIRST, **changes), _sized(SECOND, **changes)]


def _written(paths) -> list[str]:
    """The events the writers leave for one or two paths: a size on each event of a pair, none on a single file."""
    return [_sized(path) if len(paths) == 2 else _record(path) for path in paths]


def _event(conn, task_id, payload, kind=OWNED_PATH_ADDED_EVENT_KIND, *, as_text=False, created_at=1):
    """Insert one event row as given; ``as_text`` stores bytes as TEXT, which need not be UTF-8."""
    marker = "CAST(? AS TEXT)" if as_text else "?"
    with kb.write_txn(conn):
        conn.execute(
            "INSERT INTO task_events (task_id, kind, payload, created_at) "
            f"VALUES (?, ?, {marker}, ?)",
            (task_id, kind, payload, created_at),
        )


def _plain_card(conn, owned=OWNED) -> str:
    return kb.create_task(
        conn,
        title="owner-added test files",
        assignee="worker",
        workspace_kind="worktree",
        owned_paths=list(owned),
    )


def _blocked_card(conn, owned=(FOLDER,)) -> str:
    """A card the owner can answer: a worker claimed it, then blocked it."""
    task_id = _plain_card(conn, owned)
    assert kb.claim_task(conn, task_id, claimer="worker-claim") is not None
    assert kb.block_task(conn, task_id, reason="needs a test file the card does not own")
    assert kb.get_task(conn, task_id).status == "blocked"
    return task_id


def _set_owned(conn, task_id, raw):
    """Store the owned list as TEXT as given (None is NULL, bytes need not be UTF-8)."""
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET owned_paths = CAST(? AS TEXT) WHERE id = ?", (raw, task_id))


def _set_status(conn, task_id, status):
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET status = ? WHERE id = ?", (status, task_id))


def _owned(conn, task_id):
    return json.loads(conn.execute("SELECT owned_paths FROM tasks WHERE id = ?", (task_id,)).fetchone()[0])


def _event_texts(conn, task_id):
    """The stored text of each owned_path_added event of the card, in the order of their ids."""
    rows = conn.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND kind = ? ORDER BY id",
        (task_id, OWNED_PATH_ADDED_EVENT_KIND),
    )
    return [row[0] for row in rows]


def _events_of(conn, task_id):
    return [json.loads(text) for text in _event_texts(conn, task_id)]


def _expected_events(paths, blobs, **given):
    """What a writer leaves: five keys per event, and ``addition_size`` 2 on each event of a pair only."""
    size = {"addition_size": 2} if len(paths) == 2 else {}
    return [{"path": path, "blob": blob, **{**GIVEN, **given}, **size} for path, blob in zip(paths, blobs)]


def _rows(conn):
    return [tuple(row) for row in conn.execute("SELECT * FROM task_events ORDER BY id")]


def _cards(conn):
    return [tuple(row) for row in conn.execute("SELECT * FROM tasks ORDER BY id")]


def _state(conn):
    """Everything a refused addition must leave as it was."""
    return (_rows(conn), _cards(conn), conn.total_changes)


def _watch(conn):
    """Record (action, table, column) of every statement the connection runs from now on."""
    seen = []

    def record(action, table, column, database, trigger):
        seen.append((action, table, column))
        return sqlite3.SQLITE_OK

    conn.set_authorizer(record)
    return seen


def _deny_read(conn, table, column):
    """Make every read of one column fail, as a store error does."""

    def deny(action, arg1, arg2, database, trigger):
        if action == sqlite3.SQLITE_READ and (arg1, arg2) == (table, column):
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    conn.set_authorizer(deny)


def _expected_outside(paths, original, granted):
    """The rule of the card: a granted file admits only itself, an original entry keeps its prefix meaning."""
    return [
        p
        for p in paths
        if p not in granted and not any(p == o or p.startswith(f"{o}/") for o in original)
    ]


def _outside_text(route: str, outside) -> str:
    shown = ", ".join(outside[:8])
    if route == "handoff":
        return f"patch changes paths outside declared ownership: {shown}"
    suffix = " …" if len(outside) > 8 else ""
    return f"commit changes paths outside declared ownership: {shown}{suffix}"


def _refused_text(conn, task_id) -> str:
    with pytest.raises(kb.WorktreeScopeError) as refused:
        grant.granted_files(conn, task_id)
    return str(refused.value)


@pytest.fixture
def db_path(tmp_path):
    db = tmp_path / "store" / "kanban.db"
    db.parent.mkdir()
    kb.init_db(db_path=db)
    return db


@pytest.fixture
def conn(db_path):
    c = kb.connect(db_path)
    yield c
    c.close()


@pytest.fixture
def task_id(conn):
    return _plain_card(conn)


# ---------------------------------------------------------------------------
# The two real checks, driven on a real git worktree
# ---------------------------------------------------------------------------


class Card:
    """A scoped card with a real worktree, and a way to run each real check on a change."""

    def __init__(self, conn, repo, tmp_path, task_id, workspace):
        self.conn, self.repo, self.tmp_path = conn, repo, tmp_path
        self.task_id, self.workspace = task_id, workspace
        self.base = kb.get_task(conn, task_id).base_commit

    def head(self) -> str:
        return _git(self.workspace, "rev-parse", "HEAD")

    def landed(self):
        return _git(
            self.workspace, "diff", "--name-only", "--no-renames", f"{self.base}..HEAD"
        ).splitlines()

    def run(self, route: str, change):
        """Make ``change`` for the card, then run the real check of ``route`` on it."""
        if route == "completion":
            change(self.workspace)
            _git(self.workspace, "add", "-A")
            _git(self.workspace, "commit", "-m", "change")
            return kb._verify_scoped_worktree_completion(self.conn, self.task_id)
        source = self.tmp_path / "patch-source"
        _git(self.tmp_path, "clone", "--quiet", str(self.repo), str(source))
        change(source)
        _git(source, "add", "-A")
        patch = subprocess.run(
            [
                "git",
                "-C",
                str(source),
                "diff",
                "--cached",
                "--binary",
                "--no-renames",
                "--src-prefix=a/",
                "--dst-prefix=b/",
            ],
            check=True,
            capture_output=True,
        ).stdout
        attachment_id = kb.store_attachment_bytes(
            self.conn,
            self.task_id,
            "sandbox-result.patch",
            patch,
            content_type="text/x-diff",
            uploaded_by="agent",
        )
        task = kb.get_task(self.conn, self.task_id)
        return kb._materialize_remote_worktree_handoff(
            self.conn,
            self.task_id,
            patch_attachment_id=attachment_id,
            merge_parent_heads=False,
            expected_run_id=task.current_run_id,
        )

    def outcome(self, route: str, change):
        try:
            self.run(route, change)
        except kb.WorktreeScopeError as refused:
            return "refused", str(refused)
        return "admitted", self.landed()

    def assert_restored(self, head: str) -> None:
        assert self.head() == head
        assert _git(self.workspace, "status", "--porcelain") == ""
        assert all((self.workspace / name).is_file() for name in (FIRST, SECOND, THIRD))
        assert not (self.workspace / BELOW_FIRST).exists()
        assert not (self.workspace / BELOW_SECOND).exists()


@pytest.fixture
def make_card(tmp_path, monkeypatch, conn):
    monkeypatch.setenv("HERMES_KANBAN_ATTACHMENTS_ROOT", str(tmp_path / "attachments"))
    (tmp_path / "attachments").mkdir()

    def make(owned, *payloads):
        repo = _repo(tmp_path)
        task_id = kb.create_task(
            conn,
            title="owner-added test files",
            assignee="worker",
            workspace_kind="worktree",
            workspace_path=str(repo),
            branch_name="feature/owner-added",
            owned_paths=list(owned),
        )
        workspace = _materialize(conn, task_id)
        for payload in payloads:
            _event(conn, task_id, payload)
        return Card(conn, repo, tmp_path, task_id, workspace)

    return make


def _write(root: Path, name: str, text: str) -> None:
    (root / name).parent.mkdir(parents=True, exist_ok=True)
    (root / name).write_text(text, encoding="utf-8")


def _edit(*names):
    def change(root: Path) -> None:
        for name in names:
            _write(root, name, "edited = 1\n")

    return change


def _folder_for(*names):
    """Replace each file by a folder of the same name: what a prefix reading of a granted name would admit."""

    def change(root: Path) -> None:
        for name in names:
            if (root / name).is_file():
                (root / name).unlink()
            _write(root, f"{name}/child.py", "child = 1\n")

    return change


TWO_FILE_CHANGES = {
    "edit-the-first": (_edit(FIRST), [FIRST]),
    "edit-the-second": (_edit(SECOND), [SECOND]),
    "edit-both": (_edit(FIRST, SECOND), [FIRST, SECOND]),
    "below-the-original-folder": (_edit(BELOW_FOLDER), [BELOW_FOLDER]),
    "both-and-below-the-folder": (
        _edit(FIRST, SECOND, BELOW_FOLDER),
        [BELOW_FOLDER, FIRST, SECOND],
    ),
    "folder-for-the-first": (_folder_for(FIRST), [FIRST, BELOW_FIRST]),
    "folder-for-the-second": (_folder_for(SECOND), [SECOND, BELOW_SECOND]),
    "folder-for-each": (
        _folder_for(FIRST, SECOND),
        [FIRST, BELOW_FIRST, SECOND, BELOW_SECOND],
    ),
    "a-file-nobody-approved": (_edit(THIRD), [THIRD]),
    "approved-and-unapproved-files": (_edit(FIRST, THIRD), [FIRST, THIRD]),
    "a-new-sibling-of-the-files": (_edit("tests/test_new.py"), ["tests/test_new.py"]),
    "outside": (_edit("src/outside.py"), ["src/outside.py"]),
}


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("name", list(TWO_FILE_CHANGES))
def test_two_granted_files_admit_only_themselves_at_both_checks(route, name, make_card):
    change, paths = TWO_FILE_CHANGES[name]
    card = make_card(OWNED, *_pair())
    head = card.head()
    outside = _expected_outside(paths, [FOLDER], {FIRST, SECOND})

    outcome = card.outcome(route, change)

    if outside:
        assert outcome == ("refused", _outside_text(route, outside))
        if route == "handoff":
            card.assert_restored(head)
    else:
        assert outcome == ("admitted", paths)


ONE_FILE_CHANGES = {
    "edit-the-file": (_edit(FIRST), [FIRST]),
    "folder-for-the-file": (_folder_for(FIRST), [FIRST, BELOW_FIRST]),
    "below-the-original-folder": (_edit(BELOW_FOLDER), [BELOW_FOLDER]),
    "the-file-and-below-the-folder": (_edit(FIRST, BELOW_FOLDER), [BELOW_FOLDER, FIRST]),
    "a-file-nobody-approved": (_edit(SECOND), [SECOND]),
    "outside": (_edit("src/outside.py"), ["src/outside.py"]),
}

ONE_FILE_RECORDS = {
    "the-record-of-today": [_record(FIRST)],
    "a-record-of-only-the-path": [_only_path(FIRST)],
    "the-record-of-only-the-path-twice": [_only_path(FIRST)] * 2,
    "the-record-of-only-the-path-three-times": [_only_path(FIRST)] * 3,
}


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("records", list(ONE_FILE_RECORDS.values()), ids=list(ONE_FILE_RECORDS))
@pytest.mark.parametrize("name", list(ONE_FILE_CHANGES))
def test_one_granted_file_behaves_as_before(route, records, name, make_card):
    change, paths = ONE_FILE_CHANGES[name]
    card = make_card([FOLDER, FIRST], *records)
    head = card.head()
    outside = _expected_outside(paths, [FOLDER], {FIRST})

    outcome = card.outcome(route, change)

    if outside:
        assert outcome == ("refused", _outside_text(route, outside))
        if route == "handoff":
            card.assert_restored(head)
    else:
        assert outcome == ("admitted", paths)


# What the size of one event of a pair must not be: only the whole number 2 is a pair of two files.
WRONG_SIZES = {
    "a-float": 2.0,
    "true": True,
    "the-text-two": "2",
    "one": 1,
    "three": 3,
    "zero": 0,
    "minus-one": -1,
    "null": None,
    "empty-text": "",
    "a-list": [2],
    "an-empty-list": [],
    "an-object": {"size": 2},
    "an-empty-object": {},
    "a-fullwidth-digit": "２",
    "an-arabic-indic-digit": "٢",
    "a-multibyte-letter": "é2",
    "a-nul-after-the-digit": "2\x00",
    "a-nul-before-the-digit": "\x002",
    "a-nul-alone": "\x00",
    "a-number-beyond-any-count": 10**30,
}

REFUSED_ON_A_CARD = {
    # The record is not one addition of one or two files.
    "three-files-with-sizes": (
        [FOLDER, FIRST, SECOND, THIRD],
        [_sized(FIRST), _sized(SECOND), _sized(THIRD)],
    ),
    "three-files-without-sizes": (
        [FOLDER, FIRST, SECOND, THIRD],
        [_record(FIRST), _record(SECOND), _record(THIRD)],
    ),
    "a-repeat-of-one-of-two-files": (OWNED, [_sized(FIRST), _sized(SECOND), _sized(FIRST)]),
    "events-in-the-other-order": (OWNED, [_sized(SECOND), _sized(FIRST)]),
    "mixed-stop-refs": (OWNED, [_sized(FIRST), _sized(SECOND, stop_ref=OTHER_STOP)]),
    "two-files-without-stop-refs": (OWNED, [_only_path(FIRST), _only_path(SECOND)]),
    "a-damaged-second-event": (OWNED, [_sized(FIRST), "not json"]),
    "a-file-that-is-not-in-the-list": (OWNED, [_sized(FIRST), _sized(THIRD)]),
    # Finding 1: a pair is both of its events. The half that is left is no single file, whichever half it is.
    "the-first-event-of-the-pair-is-missing": (OWNED, [_sized(SECOND)]),
    "the-second-event-of-the-pair-is-missing": (OWNED, [_sized(FIRST)]),
    "the-first-event-of-a-pair-in-the-other-order-is-missing": ([FOLDER, SECOND, FIRST], [_sized(FIRST)]),
    "the-second-event-of-a-pair-in-the-other-order-is-missing": ([FOLDER, SECOND, FIRST], [_sized(SECOND)]),
    "a-size-on-the-only-event-of-a-list-of-one": ([FOLDER, FIRST], [_sized(FIRST)]),
    "the-size-on-the-first-event-only": (OWNED, [_sized(FIRST), _record(SECOND)]),
    "the-size-on-the-second-event-only": (OWNED, [_record(FIRST), _sized(SECOND)]),
    "the-size-and-an-event-of-only-the-path": (OWNED, [_sized(FIRST), _only_path(SECOND)]),
    "two-files-without-the-size": (OWNED, [_record(FIRST), _record(SECOND)]),
    "a-pair-of-one-file-twice": ([FOLDER, SECOND], [_sized(SECOND), _sized(SECOND)]),
    # A record that carries the size is read only when every event carries it, with or without a stop reference.
    "a-file-recorded-twice-with-the-size-on-the-second-event-only": (
        [FOLDER, SECOND],
        [_only_path(SECOND), _only_path(SECOND, addition_size=2)],
    ),
    "a-file-recorded-twice-with-the-size-on-the-first-event-only": (
        [FOLDER, SECOND],
        [_only_path(SECOND, addition_size=2), _only_path(SECOND)],
    ),
    "the-size-on-the-only-event-of-only-the-path": ([FOLDER, SECOND], [_only_path(SECOND, addition_size=2)]),
    **{
        f"the-size-is-{name}-on-both-events": (OWNED, [_sized(FIRST, size), _sized(SECOND, size)])
        for name, size in WRONG_SIZES.items()
    },
    # Finding 2: an approval that carries a stop reference is one event; a repeat or another count is damage.
    "one-file-recorded-twice": (OWNED, [_record(SECOND), _record(SECOND)]),
    "one-file-recorded-three-times": (OWNED, [_record(SECOND)] * 3),
    "one-file-recorded-twice-with-two-stop-refs": (
        OWNED,
        [_record(SECOND), _record(SECOND, stop_ref=OTHER_STOP)],
    ),
    "one-file-recorded-twice-with-and-without-a-stop-ref": (
        OWNED,
        [_record(SECOND), _record(SECOND, stop_ref=MISSING)],
    ),
    "one-file-recorded-twice-with-a-null-and-a-text": (
        OWNED,
        [_record(SECOND, stop_ref=None), _record(SECOND)],
    ),
    "a-record-with-a-stop-ref-and-a-record-of-only-the-path": (
        OWNED,
        [_record(SECOND), _only_path(SECOND)],
    ),
    "a-record-of-only-the-path-and-a-record-with-a-stop-ref": (
        OWNED,
        [_only_path(SECOND), _record(SECOND)],
    ),
}


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize(
    "owned, payloads", list(REFUSED_ON_A_CARD.values()), ids=list(REFUSED_ON_A_CARD)
)
def test_a_record_that_is_not_one_addition_refuses_the_change_at_both_checks(
    route, owned, payloads, make_card
):
    card = make_card(owned, *payloads)
    head = card.head()

    with pytest.raises(kb.WorktreeScopeError) as refused:
        card.run(route, _edit(FIRST))

    assert str(refused.value) == UNREADABLE
    if route == "handoff":
        card.assert_restored(head)


# ---------------------------------------------------------------------------
# granted_files, read directly: what one addition looks like
# ---------------------------------------------------------------------------


def _put_events(conn, card, payloads):
    for payload in payloads:
        _event(conn, card, payload)


def test_the_signatures_of_the_two_functions_are_unchanged():
    assert list(inspect.signature(grant.granted_files).parameters) == ["conn", "task_id"]
    assert list(inspect.signature(grant.outside_paths).parameters) == ["paths", "owned", "granted"]


ACCEPTED = {
    "two-files": (OWNED, _pair(), {FIRST, SECOND}),
    "two-files-behind-more-entries": ([FOLDER, "docs", FIRST, SECOND], _pair(), {FIRST, SECOND}),
    "two-files-and-nothing-else": ([FIRST, SECOND], _pair(), {FIRST, SECOND}),
    "two-files-in-the-other-order": (
        [FOLDER, SECOND, FIRST],
        [_sized(SECOND), _sized(FIRST)],
        {FIRST, SECOND},
    ),
    "two-files-with-another-stop-ref": (OWNED, _pair(stop_ref=OTHER_STOP), {FIRST, SECOND}),
    "two-files-with-extra-keys-and-spaces": (
        OWNED,
        [
            json.dumps({"note": "x", "path": FIRST, "stop_ref": STOP, "addition_size": 2}),
            f"\n  {_sized(SECOND, note=['kept', 1])}  \n",
        ],
        {FIRST, SECOND},
    ),
    "two-files-with-another-layout-of-the-text": (
        OWNED,
        [
            json.dumps(json.loads(_sized(FIRST)), indent=4),
            json.dumps(json.loads(_sized(SECOND)), separators=(",", ":")),
        ],
        {FIRST, SECOND},
    ),
    "one-file-at-the-end-of-the-list": (OWNED, [_record(SECOND)], {SECOND}),
    "one-file-in-a-list-of-one": ([FIRST], [_record(FIRST)], {FIRST}),
    "one-file-with-extra-keys": (OWNED, [_record(SECOND, note=["kept", 1])], {SECOND}),
    "one-file-and-a-record-of-only-the-path": (OWNED, [_only_path(SECOND)], {SECOND}),
    "one-file-and-two-records-of-only-the-path": (OWNED, [_only_path(SECOND)] * 2, {SECOND}),
    "one-file-and-three-records-of-only-the-path": (OWNED, [_only_path(SECOND)] * 3, {SECOND}),
    "one-file-and-a-null-stop-ref": (OWNED, [_record(SECOND, stop_ref=None)], {SECOND}),
    "one-file-and-an-empty-stop-ref": (OWNED, [_record(SECOND, stop_ref="")], {SECOND}),
    "one-file-and-a-number-as-stop-ref": (OWNED, [_record(SECOND, stop_ref=5)], {SECOND}),
}


@pytest.mark.parametrize(
    "owned, payloads, expected", list(ACCEPTED.values()), ids=list(ACCEPTED)
)
def test_one_or_two_files_of_one_addition_are_granted(conn, owned, payloads, expected):
    card = _plain_card(conn, owned)
    _put_events(conn, card, payloads)

    granted = grant.granted_files(conn, card)

    assert granted == frozenset(expected)
    assert type(granted) is frozenset


def test_records_stored_by_the_previous_version_are_read(conn):
    """The version before two files wrote one event of five keys, and tests wrote events of only the path."""
    kind = OWNED_PATH_ADDED_EVENT_KIND
    five_keys = _plain_card(conn, [FOLDER, FIRST])
    only_the_path = _plain_card(conn, [FOLDER, SECOND])
    with kb.write_txn(conn):
        kb._append_event(
            conn,
            five_keys,
            kind,
            {
                "path": FIRST,
                "blob": BLOBS[FIRST],
                "stop_ref": STOP,
                "actor": GIVEN["actor"],
                "added_at": GIVEN["added_at"],
            },
        )
        kb._append_event(conn, only_the_path, kind, {"path": SECOND})

    assert grant.granted_files(conn, five_keys) == frozenset({FIRST})
    assert grant.granted_files(conn, only_the_path) == frozenset({SECOND})


def test_records_of_only_the_path_do_not_make_two_files(conn, task_id):
    """Two files need the stop reference that ties them to one addition: a path alone proves nothing."""
    _put_events(conn, task_id, [_only_path(FIRST), _only_path(SECOND)])

    assert _refused_text(conn, task_id) == UNREADABLE


@pytest.mark.parametrize("count", [1, 2, 3, 5])
def test_repeated_records_of_only_the_path_are_still_one_grant(conn, task_id, count):
    """The shape of the older tests: no stop reference and no size. Repeats of one path give that path once."""
    _put_events(conn, task_id, [_only_path(SECOND)] * count)

    assert grant.granted_files(conn, task_id) == frozenset({SECOND})


THREE_EVENTS = {
    "three-files": ([FOLDER, FIRST, SECOND, THIRD], [FIRST, SECOND, THIRD]),
    "four-files": ([FOLDER, FIRST, SECOND, THIRD, FOURTH], [FIRST, SECOND, THIRD, FOURTH]),
    "a-repeat-of-the-first-file": (OWNED, [FIRST, SECOND, FIRST]),
    "a-repeat-of-the-second-file": (OWNED, [FIRST, SECOND, SECOND]),
    "the-first-file-twice-then-the-second": (OWNED, [FIRST, FIRST, SECOND]),
    "two-files-and-a-third-that-the-list-does-not-end-with": (OWNED, [FIRST, SECOND, THIRD]),
}


@pytest.mark.parametrize("sized", [True, False], ids=["with-the-size", "without-the-size"])
@pytest.mark.parametrize("owned, paths", list(THREE_EVENTS.values()), ids=list(THREE_EVENTS))
def test_three_events_are_refused(conn, owned, paths, sized):
    card = _plain_card(conn, owned)
    _put_events(conn, card, [_sized(path) if sized else _record(path) for path in paths])

    assert _refused_text(conn, card) == UNREADABLE


NOT_THE_LAST_ENTRIES = {
    "events-in-the-reverse-order-of-the-list": (OWNED, [SECOND, FIRST]),
    "a-list-with-the-two-files-in-the-reverse-order": ([FOLDER, SECOND, FIRST], [FIRST, SECOND]),
    "two-files-that-are-not-next-to-each-other": ([FIRST, FOLDER, SECOND], [FIRST, SECOND]),
    "an-original-entry-and-a-file": (OWNED, [FOLDER, FIRST]),
    "only-the-file-before-the-last-entry": (OWNED, [FIRST]),
    "only-an-original-entry": (OWNED, [FOLDER]),
    "a-file-that-is-not-in-the-list": (OWNED, [FIRST, THIRD]),
    "two-files-for-a-list-ending-in-one": ([FOLDER, FIRST], [FIRST, SECOND]),
    "a-path-below-the-last-entry": (OWNED, [FIRST, BELOW_SECOND]),
    "a-path-above-the-last-entries": (OWNED, ["tests", SECOND]),
    "another-case": (OWNED, [FIRST, SECOND.upper()]),
    "a-trailing-slash": (OWNED, [FIRST, f"{SECOND}/"]),
    "a-leading-dot-slash": (OWNED, [FIRST, f"./{SECOND}"]),
    "a-leading-space": (OWNED, [FIRST, f" {SECOND}"]),
    "a-doubled-slash": (OWNED, [FIRST, "tests//test_second.py"]),
    "the-whole-repository-as-an-event": (OWNED, [FIRST, "."]),
    "the-whole-repository-among-the-entries": ([".", FIRST, SECOND], [FIRST, SECOND]),
    "the-whole-repository-alone": (["."], ["."]),
}


@pytest.mark.parametrize(
    "owned, paths", list(NOT_THE_LAST_ENTRIES.values()), ids=list(NOT_THE_LAST_ENTRIES)
)
def test_events_not_equal_to_the_last_entries_are_refused(conn, task_id, owned, paths):
    _set_owned(conn, task_id, json.dumps(owned))
    _put_events(conn, task_id, _written(paths))

    assert _refused_text(conn, task_id) == UNREADABLE


PATH_ONLY_NOT_THE_LAST_ENTRY = {
    "the-file-before-the-last-entry": (OWNED, [_only_path(FIRST)]),
    "the-file-before-the-last-entry-three-times": (OWNED, [_only_path(FIRST)] * 3),
    "an-original-entry": (OWNED, [_only_path(FOLDER)]),
    "a-file-that-is-not-in-the-list": (OWNED, [_only_path(THIRD)]),
    "the-whole-repository": (["."], [_only_path(".")]),
}


@pytest.mark.parametrize(
    "owned, payloads", list(PATH_ONLY_NOT_THE_LAST_ENTRY.values()), ids=list(PATH_ONLY_NOT_THE_LAST_ENTRY)
)
def test_records_of_only_the_path_that_are_not_the_last_entry_are_refused(conn, task_id, owned, payloads):
    _set_owned(conn, task_id, json.dumps(owned))
    _put_events(conn, task_id, payloads)

    assert _refused_text(conn, task_id) == UNREADABLE


MIXED_STOP_REFS = {
    "two-files-with-two-stop-refs": [_sized(FIRST), _sized(SECOND, stop_ref=OTHER_STOP)],
    "the-second-file-without-a-stop-ref": [_sized(FIRST), _sized(SECOND, stop_ref=MISSING)],
    "the-first-file-without-a-stop-ref": [_sized(FIRST, stop_ref=MISSING), _sized(SECOND)],
    "two-files-without-stop-refs": [_sized(FIRST, stop_ref=MISSING), _sized(SECOND, stop_ref=MISSING)],
    "two-files-with-empty-stop-refs": [_sized(FIRST, stop_ref=""), _sized(SECOND, stop_ref="")],
    "two-files-with-null-stop-refs": [_sized(FIRST, stop_ref=None), _sized(SECOND, stop_ref=None)],
    "two-files-with-the-same-number": [_sized(FIRST, stop_ref=5), _sized(SECOND, stop_ref=5)],
    "two-files-with-the-same-list": [_sized(FIRST, stop_ref=[STOP]), _sized(SECOND, stop_ref=[STOP])],
    "a-text-and-the-same-text-in-a-list": [_sized(FIRST), _sized(SECOND, stop_ref=[STOP])],
    "a-text-and-the-same-text-as-an-object": [_sized(FIRST), _sized(SECOND, stop_ref={"ref": STOP})],
    "two-stop-refs-that-differ-by-a-nul": [_sized(FIRST), _sized(SECOND, stop_ref=STOP + "\u0000")],
    "two-files-of-only-the-path": [_only_path(FIRST), _only_path(SECOND)],
}


@pytest.mark.parametrize("payloads", list(MIXED_STOP_REFS.values()), ids=list(MIXED_STOP_REFS))
def test_mixed_stop_refs_are_refused(conn, task_id, payloads):
    _put_events(conn, task_id, payloads)

    assert _refused_text(conn, task_id) == UNREADABLE


def test_two_granted_files_admit_nothing_below_them():
    owned = [FOLDER, FIRST, SECOND]
    paths = [FIRST, SECOND, BELOW_FIRST, BELOW_SECOND, BELOW_FOLDER, THIRD, FOLDER, "README.md"]

    outside = grant.outside_paths(paths, owned, frozenset({FIRST, SECOND}))

    assert outside == [BELOW_FIRST, BELOW_SECOND, THIRD, "README.md"]
    assert grant.outside_paths(paths, owned, frozenset()) == [THIRD, "README.md"]


# ---------------------------------------------------------------------------
# granted_files, read directly: damaged records, order, text, store errors
# ---------------------------------------------------------------------------


def _object(path, tail):
    """A payload text: the path first, then ``tail`` inside the same object."""
    return f'{{"path": "{path}", {tail}}}'


DAMAGED_FORMS = {
    "null": lambda path: None,
    "empty": lambda path: "",
    "blank": lambda path: "   ",
    "not-json": lambda path: path,
    "truncated": lambda path: f'{{"path": "{path}"',
    "array": lambda path: json.dumps([path]),
    "string": lambda path: json.dumps(path),
    "number": lambda path: "5",
    "json-null": lambda path: "null",
    "json-true": lambda path: "true",
    "no-path": lambda path: json.dumps({"file": path, "stop_ref": STOP}),
    "path-null": lambda path: '{"path": null}',
    "path-number": lambda path: '{"path": 5}',
    "path-true": lambda path: '{"path": true}',
    "path-list": lambda path: json.dumps({"path": [path], "stop_ref": STOP}),
    "path-object": lambda path: '{"path": {"a": 1}}',
    "path-empty": lambda path: json.dumps({"path": "", "stop_ref": STOP}),
    "raw-nul": lambda path: '{"path": "tests/a\x00b.py"}',
    "deep-nesting": lambda path: "[" * 100_000,
    "huge-number": lambda path: '{"path": ' + "1" * 5000 + "}",
    "invalid-bytes": lambda path: b"\xff\xfe\x00",
    "nan-in-an-extra-key": lambda path: _object(path, '"n": NaN'),
    "infinity-in-an-extra-key": lambda path: _object(path, '"n": Infinity'),
    "minus-infinity-in-an-extra-key": lambda path: _object(path, '"n": -Infinity'),
    "nan-before-the-path": lambda path: f'{{"n": NaN, "path": "{path}"}}',
    "nan-in-a-list": lambda path: _object(path, '"n": [1, NaN]'),
    "nan-as-the-path": lambda path: '{"path": NaN}',
    "nan-as-the-stop-ref": lambda path: _object(path, '"stop_ref": NaN'),
    "repeated-path-with-the-same-value": lambda path: _object(path, f'"path": "{path}"'),
    "repeated-path-the-last-is-right": lambda path: (
        f'{{"path": "tests/test_other.py", "path": "{path}"}}'
    ),
    "repeated-path-the-first-is-right": lambda path: _object(path, '"path": "tests/test_other.py"'),
    "repeated-stop-ref": lambda path: _object(path, f'"stop_ref": "{STOP}", "stop_ref": "{STOP}"'),
    "repeated-key-in-a-nested-object": lambda path: _object(path, '"n": {"a": 1, "a": 2}'),
    "repeated-key-in-a-list": lambda path: _object(path, '"n": [{"a": 1, "a": 1}]'),
    "byte-order-mark-in-text": lambda path: "\ufeff" + _only_path(path),
    "byte-order-mark-in-bytes": lambda path: b"\xef\xbb\xbf" + _only_path(path).encode(),
    "utf-16-with-a-mark": lambda path: _only_path(path).encode("utf-16"),
    "utf-32": lambda path: _only_path(path).encode("utf-32"),
}

# Where a damaged event sits among good ones: (the card list, the good events, the place of the bad event, its path).
# The good events alone are a record the reader accepts, so a reader that skipped the damaged event would accept
# the card; each arrangement therefore refuses for the damaged event and for nothing else it could tell apart.
POSITIONS = {
    "alone": ([FOLDER, FIRST], [], 0, FIRST),
    "before-a-one-file-record": ([FOLDER, FIRST], [_record(FIRST)], 0, FIRST),
    "after-a-one-file-record": ([FOLDER, FIRST], [_record(FIRST)], 1, FIRST),
    "before-the-pair": (OWNED, _pair(), 0, FIRST),
    "between-the-pair": (OWNED, _pair(), 1, SECOND),
    "after-the-pair": (OWNED, _pair(), 2, SECOND),
    "among-records-of-only-the-path": ([FOLDER, FIRST], [_only_path(FIRST)] * 2, 1, FIRST),
}


def _around(rest, at, bad):
    return [*rest[:at], bad, *rest[at:]]


@pytest.mark.parametrize("where", list(POSITIONS))
def test_the_events_around_a_damaged_one_are_a_good_record_without_it(conn, where):
    owned, rest, _, _ = POSITIONS[where]
    card = _plain_card(conn, owned)
    _put_events(conn, card, rest)

    assert grant.granted_files(conn, card) == frozenset(json.loads(text)["path"] for text in rest)


@pytest.mark.parametrize("where", list(POSITIONS))
@pytest.mark.parametrize("form", list(DAMAGED_FORMS))
def test_damaged_event_payload_is_refused(conn, form, where):
    owned, rest, at, path = POSITIONS[where]
    card = _plain_card(conn, owned)
    _put_events(conn, card, _around(rest, at, DAMAGED_FORMS[form](path)))

    assert _refused_text(conn, card) == UNREADABLE


def _not_utf8(path) -> bytes:
    return b'{"path": "' + path.encode() + b'", "stop_ref": "' + STOP.encode() + b'", "note": "\xff"}'


@pytest.mark.parametrize("where", list(POSITIONS))
def test_a_text_payload_that_is_not_utf8_refuses_instead_of_raising_a_driver_error(
    conn, where
):
    owned, rest, at, path = POSITIONS[where]
    card = _plain_card(conn, owned)
    for payload in _around(rest, at, _not_utf8(path)):
        _event(conn, card, payload, as_text=True)
    stored = conn.execute(
        "SELECT typeof(payload) FROM task_events WHERE kind = ?", (OWNED_PATH_ADDED_EVENT_KIND,)
    )

    assert {row[0] for row in stored} == {"text"}
    assert _refused_text(conn, card) == UNREADABLE


DAMAGED_LISTS = {
    "null": None,
    "empty-list": "[]",
    "the-whole-repository": '["."]',
    "empty-text": "",
    "not-json": "not json",
    "json-null": "null",
    "object": f'{{"{FIRST}": 1}}',
    "string": json.dumps(FIRST),
    "number": "5",
    "number-entry": json.dumps([5, FIRST, SECOND]),
    "empty-entry": json.dumps(["", FIRST, SECOND]),
    "nul-entry": json.dumps([f"{FOLDER}\x00", FIRST, SECOND]),
    "dot-slash-entry": json.dumps([f"./{FOLDER}", FIRST, SECOND]),
    "dot-among-entries": json.dumps([".", FIRST, SECOND]),
    "too-many-entries": json.dumps([f"dir{n}" for n in range(63)] + [FIRST, SECOND]),
    "deep-nesting": "[" * 100_000,
}


@pytest.mark.parametrize("raw", list(DAMAGED_LISTS.values()), ids=list(DAMAGED_LISTS))
def test_a_card_list_that_is_missing_or_damaged_refuses_two_granted_files(conn, task_id, raw):
    _put_events(conn, task_id, _pair())
    _set_owned(conn, task_id, raw)

    assert _refused_text(conn, task_id) == UNREADABLE


def test_a_text_card_list_that_is_not_utf8_refuses_instead_of_raising_a_driver_error(conn, task_id):
    _put_events(conn, task_id, _pair())
    _set_owned(conn, task_id, b'["src/owned\xff", "tests/test_first.py", "tests/test_second.py"]')
    stored = conn.execute("SELECT typeof(owned_paths) FROM tasks WHERE id = ?", (task_id,))

    assert stored.fetchone()[0] == "text"
    assert _refused_text(conn, task_id) == UNREADABLE


def test_events_of_a_card_that_has_no_row_refuse(conn):
    _put_events(conn, "ghost-card", _pair())

    assert _refused_text(conn, "ghost-card") == UNREADABLE


def test_events_of_other_cards_and_other_kinds_are_not_read(conn, task_id):
    other = _plain_card(conn, [FOLDER, THIRD])
    _put_events(conn, task_id, _pair())
    _event(conn, task_id, "not json", kind="comment")
    _event(conn, task_id, _sized(THIRD), kind="owned_path_removed")
    _event(conn, task_id, _sized(THIRD), kind=f"{OWNED_PATH_ADDED_EVENT_KIND}_x")
    _event(conn, other, "not json")
    _event(conn, other, _sized(FOURTH, stop_ref=OTHER_STOP))

    assert grant.granted_files(conn, task_id) == frozenset({FIRST, SECOND})


def test_events_are_read_in_the_order_of_their_ids_not_of_their_creation_time(conn, task_id):
    """The index of the event table follows creation time, which can run against the order the events were written."""
    _event(conn, task_id, _sized(FIRST), created_at=200)
    _event(conn, task_id, _sized(SECOND), created_at=100)

    assert grant.granted_files(conn, task_id) == frozenset({FIRST, SECOND})


def test_events_written_in_the_reverse_order_are_refused_whatever_their_creation_time(conn, task_id):
    _event(conn, task_id, _sized(SECOND), created_at=200)
    _event(conn, task_id, _sized(FIRST), created_at=100)

    assert _refused_text(conn, task_id) == UNREADABLE


@pytest.mark.parametrize("how", ["utf8-text", "escaped-text", "kernel-writer"])
def test_multibyte_paths_and_stop_ref_come_back_unchanged(conn, how):
    card = _plain_card(conn, [FOLDER, *MULTIBYTE])
    stop_ref = "stop_é测🙂"
    for path in MULTIBYTE:
        payload = {"path": path, "stop_ref": stop_ref, "addition_size": 2}
        if how == "kernel-writer":
            with kb.write_txn(conn):
                kb._append_event(conn, card, OWNED_PATH_ADDED_EVENT_KIND, payload)
        else:
            _event(conn, card, json.dumps(payload, ensure_ascii=how == "escaped-text"))

    assert grant.granted_files(conn, card) == frozenset(MULTIBYTE)


def test_a_nul_in_the_stop_ref_is_only_text(conn, task_id):
    _put_events(conn, task_id, _pair(stop_ref="stop\x00"))

    assert grant.granted_files(conn, task_id) == frozenset({FIRST, SECOND})


def test_a_path_with_a_nul_refuses_because_no_owned_list_can_hold_it(conn, task_id):
    nul_path = "tests/a\x00b.py"
    _put_events(conn, task_id, [_sized(FIRST), _sized(nul_path)])
    _set_owned(conn, task_id, json.dumps([FOLDER, FIRST, nul_path]))

    assert _refused_text(conn, task_id) == UNREADABLE


READ_ONLY_ACTIONS = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION}


@pytest.mark.parametrize(
    "table, column",
    [("task_events", "payload"), ("tasks", "owned_paths")],
    ids=["event-read", "owned-list-read"],
)
def test_a_store_error_at_either_read_goes_through_and_is_never_a_refusal(
    conn, task_id, table, column
):
    _put_events(conn, task_id, _pair())
    _deny_read(conn, table, column)

    with pytest.raises(sqlite3.DatabaseError, match=f"{table}.{column}"):
        grant.granted_files(conn, task_id)


@pytest.mark.parametrize(
    "raw",
    [json.dumps(OWNED), *DAMAGED_LISTS.values()],
    ids=["a-valid-list", *DAMAGED_LISTS],
)
def test_a_card_without_such_an_event_gives_nothing_and_reads_only_the_event_table(
    conn, task_id, raw
):
    _set_owned(conn, task_id, raw)
    _event(conn, task_id, "not json", kind="comment")
    seen = _watch(conn)

    assert grant.granted_files(conn, task_id) == frozenset()

    conn.set_authorizer(None)
    assert {table for action, table, _ in seen if action == sqlite3.SQLITE_READ} == {"task_events"}


def test_two_granted_files_are_read_with_no_statement_but_selects(conn, task_id):
    _put_events(conn, task_id, _pair())
    seen = _watch(conn)

    assert grant.granted_files(conn, task_id) == frozenset({FIRST, SECOND})

    conn.set_authorizer(None)
    assert {action for action, _, _ in seen} <= READ_ONLY_ACTIONS
    assert not conn.in_transaction


@pytest.mark.parametrize("row_factory", [None, sqlite3.Row], ids=["tuple-rows", "row-objects"])
def test_rows_are_read_by_position(conn, task_id, row_factory):
    _put_events(conn, task_id, _pair())
    conn.row_factory = row_factory

    assert grant.granted_files(conn, task_id) == frozenset({FIRST, SECOND})


@pytest.mark.parametrize(
    "owned, payloads", list(REFUSED_ON_A_CARD.values()), ids=list(REFUSED_ON_A_CARD)
)
def test_a_refusal_writes_nothing_and_leaves_no_transaction_open(conn, owned, payloads):
    card = _plain_card(conn, owned)
    _put_events(conn, card, payloads)
    before = _state(conn)
    seen = _watch(conn)

    assert _refused_text(conn, card) == UNREADABLE

    conn.set_authorizer(None)
    assert _state(conn) == before
    assert not conn.in_transaction
    assert {action for action, _, _ in seen} <= READ_ONLY_ACTIONS


# ---------------------------------------------------------------------------
# add_owned_paths: what it adds, and which inputs and cards it turns away
# ---------------------------------------------------------------------------


def _add(conn, task_id, paths, blobs=None, **given):
    """Run the writer the way its caller does, inside the caller's transaction."""
    if blobs is None:
        blobs = [BLOBS.get(path, SPARE_BLOB) for path in paths]
    with kb.write_txn(conn):
        return addition.add_owned_paths(conn, task_id, paths, blobs=blobs, **{**GIVEN, **given})


ADDITIONS = {
    "one-file": [FIRST],
    "two-files": [FIRST, SECOND],
    "two-files-in-the-other-order": [SECOND, FIRST],
    "two-multibyte-files": MULTIBYTE,
}


@pytest.mark.parametrize("paths", list(ADDITIONS.values()), ids=list(ADDITIONS))
def test_the_writer_and_the_reader_agree_on_one_and_two_files(conn, paths):
    card = _blocked_card(conn)

    assert _add(conn, card, paths) is True

    stored = conn.execute("SELECT owned_paths FROM tasks WHERE id = ?", (card,)).fetchone()[0]
    assert stored == json.dumps([FOLDER, *paths])
    assert grant.granted_files(conn, card) == frozenset(paths)
    assert kb.get_task(conn, card).status == "blocked"


@pytest.mark.parametrize("paths", [[FIRST], [SECOND, FIRST]], ids=["one-path", "two-paths"])
def test_one_event_per_path_in_path_order_each_with_its_own_blob(conn, paths):
    card = _blocked_card(conn)
    blobs = ["b1" * 20, "b2" * 20][: len(paths)]

    assert _add(conn, card, paths, blobs) is True

    assert _events_of(conn, card) == _expected_events(paths, blobs)


@pytest.mark.parametrize("paths_form", [list, tuple])
@pytest.mark.parametrize("blobs_form", [list, tuple])
@pytest.mark.parametrize("count", [1, 2])
def test_a_list_or_a_tuple_of_one_or_two_paths_is_taken(conn, paths_form, blobs_form, count):
    names = [FIRST, SECOND][:count]
    card = _blocked_card(conn)
    paths, blobs = paths_form(names), blobs_form(BLOBS[name] for name in names)

    assert _add(conn, card, paths, blobs) is True

    assert _owned(conn, card) == [FOLDER, *names]


def _generator(*items):
    return lambda: (item for item in items)


UNLISTED_FORMS = {
    "a-string": (lambda: "a", lambda: ["blob"]),
    "bytes": (lambda: b"a", lambda: ["blob"]),
    "a-set": (lambda: {"a"}, lambda: ["blob"]),
    "a-frozenset": (lambda: frozenset({"a"}), lambda: ["blob"]),
    "a-dict": (lambda: {"a": 1}, lambda: ["blob"]),
    "a-generator": (_generator("a"), lambda: ["blob"]),
    "an-iterator": (lambda: iter(["a"]), lambda: ["blob"]),
    "none": (lambda: None, lambda: ["blob"]),
    "an-empty-list": (lambda: [], lambda: []),
    "an-empty-tuple": (lambda: (), lambda: ()),
    "three-paths": (lambda: [FIRST, SECOND, THIRD], lambda: ["b1", "b2", "b3"]),
    "the-same-path-twice": (lambda: [FIRST, FIRST], lambda: ["b1", "b2"]),
    "a-none-item": (lambda: [FIRST, None], lambda: ["b1", "b2"]),
    "a-number-item": (lambda: [5], lambda: ["b1"]),
    "a-bytes-item": (lambda: [b"a"], lambda: ["b1"]),
    "a-list-item": (lambda: [["a"]], lambda: ["b1"]),
    "fewer-blobs-than-paths": (lambda: [FIRST, SECOND], lambda: ["b1"]),
    "more-blobs-than-paths": (lambda: [FIRST], lambda: ["b1", "b2"]),
    "no-blobs": (lambda: [FIRST], lambda: []),
    "blobs-as-a-string": (lambda: ["a"], lambda: "b"),
    "blobs-as-bytes": (lambda: ["a"], lambda: b"b"),
    "blobs-as-a-set": (lambda: ["a"], lambda: {"b"}),
    "blobs-as-a-generator": (lambda: ["a"], _generator("b")),
    "blobs-as-an-iterator": (lambda: ["a"], lambda: iter(["b"])),
    "blobs-as-none": (lambda: ["a"], lambda: None),
}


def _crowded(count):
    return [f"dir{number}" for number in range(count)]


# Paths and lists the writer can only turn away after it read the card: name -> (paths, the card's list).
UNLISTED_ON_A_CARD = {
    "a-directory": ([f"{FOLDER}/"], [FOLDER]),
    "a-pattern": (["tests/*.py"], [FOLDER]),
    "a-path-leaving-the-repository": (["../x.py"], [FOLDER]),
    "a-protected-path": ([".git/config"], [FOLDER]),
    "a-directory-and-a-file": (["tests/", SECOND], [FOLDER]),
    "a-file-and-a-pattern": ([FIRST, "tests/*.py"], [FOLDER]),
    "a-file-and-a-path-leaving-the-repository": ([FIRST, "../x.py"], [FOLDER]),
    "a-protected-path-and-a-file": ([".git/hooks/pre-commit", SECOND], [FOLDER]),
    "a-card-with-an-empty-list": ([FIRST], []),
    "a-card-with-an-empty-list-and-two-files": ([FIRST, SECOND], []),
    "one-file-after-63-entries": ([FIRST], _crowded(63)),
    "one-file-after-64-entries": ([FIRST], _crowded(64)),
    "two-files-after-63-entries": ([FIRST, SECOND], _crowded(63)),
    "two-files-after-64-entries": ([FIRST, SECOND], _crowded(64)),
}


@pytest.mark.parametrize("form", [*UNLISTED_FORMS, *UNLISTED_ON_A_CARD])
def test_unlisted_input_form_adds_nothing(conn, form):
    """A form the writer does not list adds nothing and changes nothing. A form of type or number is turned away
    before the writer reads the store or its input; a path that is no canonical exact file, or a list that cannot
    take the paths, is turned away after it read the card."""
    on_a_card = form in UNLISTED_ON_A_CARD
    if on_a_card:
        names, owned = UNLISTED_ON_A_CARD[form]
        paths, blobs = list(names), [BLOBS.get(name, SPARE_BLOB) for name in names]
    else:
        make_paths, make_blobs = UNLISTED_FORMS[form]
        paths, blobs, owned = make_paths(), make_blobs(), [FOLDER]
    card = _blocked_card(conn)
    _set_owned(conn, card, json.dumps(owned))
    before = _state(conn)
    seen = _watch(conn)

    added = addition.add_owned_paths(conn, card, paths, blobs=blobs, **GIVEN)

    conn.set_authorizer(None)
    assert added is False
    if not on_a_card:
        assert seen == []
    assert _state(conn) == before
    for given in (paths, blobs):
        if hasattr(given, "__next__"):
            assert next(given, MISSING) is not MISSING


@pytest.mark.parametrize("paths", [[FIRST], [FIRST, SECOND]], ids=["one-path", "two-paths"])
@pytest.mark.parametrize("status", sorted(kb.VALID_STATUSES - {"blocked"}))
def test_a_card_that_is_not_blocked_takes_nothing(conn, status, paths):
    card = _plain_card(conn, [FOLDER])
    _set_status(conn, card, status)
    before = _state(conn)

    assert _add(conn, card, paths) is False

    assert _state(conn) == before


def test_a_card_that_does_not_exist_takes_nothing(conn, task_id):
    before = _state(conn)

    assert _add(conn, "no-such-card", [FIRST]) is False
    assert _add(conn, "no-such-card", [FIRST, SECOND]) is False

    assert _state(conn) == before


UNUSABLE_LISTS = {name: raw for name, raw in DAMAGED_LISTS.items() if name != "deep-nesting"}


@pytest.mark.parametrize("raw", list(UNUSABLE_LISTS.values()), ids=list(UNUSABLE_LISTS))
def test_a_card_whose_list_is_not_a_list_with_entries_takes_nothing(conn, raw):
    card = _blocked_card(conn)
    _set_owned(conn, card, raw)
    before = _state(conn)

    assert _add(conn, card, [THIRD]) is False
    assert _add(conn, card, [THIRD, FOURTH]) is False

    assert _state(conn) == before


@pytest.mark.parametrize(
    "paths",
    [[FIRST], [FOLDER], [SECOND, FIRST], [FIRST, SECOND], [FOLDER, FIRST]],
    ids=["a-held-file", "a-held-folder", "held-second", "held-first", "both-held"],
)
def test_a_path_the_card_holds_adds_nothing_not_even_the_other_path(conn, paths):
    card = _blocked_card(conn, [FOLDER, FIRST])
    before = _state(conn)

    assert _add(conn, card, paths) is False

    assert _state(conn) == before


@pytest.mark.parametrize(
    "paths",
    [[SECOND], [BELOW_FOLDER], [SECOND, BELOW_FOLDER]],
    ids=["a-new-file", "a-file-below-a-held-folder", "both"],
)
def test_only_an_exact_entry_is_held_so_a_path_below_one_is_added(conn, paths):
    card = _blocked_card(conn, [FOLDER, FIRST])

    assert _add(conn, card, paths) is True

    assert _owned(conn, card) == [FOLDER, FIRST, *paths]


SECOND_ADDITIONS = {
    "one-file-then-one-file": ([FIRST], [SECOND]),
    "one-file-then-two-files": ([FIRST], [SECOND, THIRD]),
    "two-files-then-one-file": ([FIRST, SECOND], [THIRD]),
    "two-files-then-two-files": ([FIRST, SECOND], [THIRD, FOURTH]),
}


@pytest.mark.parametrize(
    "first, later", list(SECOND_ADDITIONS.values()), ids=list(SECOND_ADDITIONS)
)
def test_second_addition_is_refused(conn, first, later):
    card = _blocked_card(conn)
    assert _add(conn, card, first) is True
    before = _state(conn)

    assert _add(conn, card, later) is False

    assert _state(conn) == before
    assert _owned(conn, card) == [FOLDER, *first]
    assert grant.granted_files(conn, card) == frozenset(first)


def test_any_earlier_event_of_the_kind_refuses_whatever_its_payload(conn):
    card = _blocked_card(conn)
    _event(conn, card, "not json")
    before = _state(conn)

    assert _add(conn, card, [FIRST]) is False

    assert _state(conn) == before


def test_events_of_other_kinds_and_other_cards_are_no_earlier_addition(conn):
    other = _blocked_card(conn)
    _event(conn, other, _record(THIRD))
    card = _blocked_card(conn)
    _event(conn, card, "not an addition", kind="comment")

    assert _add(conn, card, [FIRST, SECOND]) is True

    assert _owned(conn, card) == [FOLDER, FIRST, SECOND]


# ---------------------------------------------------------------------------
# add_owned_paths: paths that are no exact file, the size limit, the guarded update
# ---------------------------------------------------------------------------

REFUSED_PATHS = {
    "a-folder-with-a-slash": "tests/",
    "a-folder-by-a-dot": "tests/.",
    "a-folder-by-a-dot-slash": "./",
    "the-whole-repository": ".",
    "the-parent": "..",
    "a-path-leaving-the-repository": "../x.py",
    "a-path-leaving-in-the-middle": "tests/../../x.py",
    "a-path-climbing-and-staying": "tests/../x.py",
    "an-absolute-path": "/abs/x.py",
    "a-star-pattern": "tests/*.py",
    "a-question-mark-pattern": "tests/test_?.py",
    "a-bracket-pattern": "tests/[ab].py",
    "a-recursive-pattern": "**/x.py",
    "a-backslash": "tests\\a.py",
    "a-colon": "tests/a:b.py",
    "a-drive": "C:/x.py",
    "the-git-folder": ".git",
    "a-file-in-the-git-folder": ".git/config",
    "a-hook": ".git/hooks/pre-commit",
    "a-nul": "tests/a\x00b.py",
    "a-newline": "tests/a\nb.py",
    "a-tab": "tests/a\tb.py",
    "a-del": "tests/a\x7fb.py",
    "empty": "",
    "blank": "   ",
    "a-leading-space": "  tests/a.py ",
    "a-dot-slash-spelling": "./tests/a.py",
    "a-doubled-slash": "tests//a.py",
    "a-dot-in-the-middle": "tests/./a.py",
    "a-trailing-slash": "tests/a.py/",
    "too-long": "tests/" + "a" * 520 + ".py",
}


@pytest.mark.parametrize("where", ["alone", "before-a-good-path", "after-a-good-path"])
@pytest.mark.parametrize("bad", list(REFUSED_PATHS.values()), ids=list(REFUSED_PATHS))
def test_a_path_that_is_no_exact_file_in_its_canonical_spelling_adds_nothing(conn, bad, where):
    paths = {"alone": [bad], "before-a-good-path": [bad, THIRD], "after-a-good-path": [THIRD, bad]}[where]
    card = _blocked_card(conn)
    before = _state(conn)

    assert _add(conn, card, paths) is False

    assert _state(conn) == before


LIMITS = {
    "one-path-after-62-entries": (62, [FIRST], True),
    "two-paths-after-62-entries": (62, [FIRST, SECOND], True),
    "one-path-after-63-entries": (63, [FIRST], False),
    "two-paths-after-63-entries": (63, [FIRST, SECOND], False),
    "one-path-after-64-entries": (64, [FIRST], False),
    "two-paths-after-64-entries": (64, [FIRST, SECOND], False),
}


@pytest.mark.parametrize("held, paths, added", list(LIMITS.values()), ids=list(LIMITS))
def test_the_new_route_takes_a_list_of_up_to_62_entries(conn, held, paths, added):
    card = _blocked_card(conn, _crowded(held))
    before = _state(conn)

    assert _add(conn, card, paths) is added

    if added:
        assert _owned(conn, card) == [*_crowded(held), *paths]
        assert _events_of(conn, card) == _expected_events(paths, [BLOBS[path] for path in paths])
    else:
        assert _state(conn) == before
        assert _owned(conn, card) == _crowded(held)
        assert _events_of(conn, card) == []


def _add_one(conn, task_id, path, blob=None, **given):
    """Run the one-file entry point the way the owner-answer code does, inside its transaction."""
    blob = BLOBS.get(path, SPARE_BLOB) if blob is None else blob
    with kb.write_txn(conn):
        return addition.add_owned_path(conn, task_id, path, blob=blob, **{**GIVEN, **given})


ONE_PATH_LIMITS = {
    "after-1-entry": (1, True),
    "after-62-entries": (62, True),
    "after-63-entries": (63, True),
    "after-64-entries": (64, False),
}


@pytest.mark.parametrize("held, added", list(ONE_PATH_LIMITS.values()), ids=list(ONE_PATH_LIMITS))
def test_the_old_route_keeps_its_limit_and_uses_the_last_place_of_the_list(conn, held, added):
    card = _blocked_card(conn, _crowded(held))
    before = _state(conn)

    assert _add_one(conn, card, FIRST) is added

    if added:
        assert _owned(conn, card) == [*_crowded(held), FIRST]
        assert _events_of(conn, card) == _expected_events([FIRST], [BLOBS[FIRST]])
        assert grant.granted_files(conn, card) == frozenset({FIRST})
    else:
        assert _state(conn) == before
        assert _events_of(conn, card) == []


@pytest.mark.parametrize("held, added", [(62, True), (63, False)], ids=["62-entries", "63-entries"])
def test_the_limit_counts_entries_and_not_characters_or_bytes(conn, held, added):
    crowd = [f"dossiê/测试_{number}" for number in range(held)]
    card = _blocked_card(conn, crowd)
    before = _state(conn)

    assert _add(conn, card, [FIRST]) is added

    if added:
        assert _owned(conn, card) == [*crowd, FIRST]
    else:
        assert _state(conn) == before


@pytest.mark.parametrize("paths", [[FIRST], [FIRST, SECOND]], ids=["one-path", "two-paths"])
def test_an_update_that_changes_no_row_adds_no_event(conn, paths):
    card = _blocked_card(conn)
    conn.execute(
        "CREATE TRIGGER ignore_the_widening BEFORE UPDATE OF owned_paths ON tasks "
        "BEGIN SELECT RAISE(IGNORE); END"
    )
    before = _state(conn)

    assert _add(conn, card, paths) is False

    assert _state(conn) == before


def _fire_when_widened(monkeypatch, widened, action):
    """Run ``action`` when the writer normalizes its widened list: after its card read, before its update."""
    real = kb.normalize_owned_paths
    fired = []

    def normalize(paths):
        result = real(paths)
        if list(paths) == widened and not fired:
            fired.append(True)
            action()
        return result

    monkeypatch.setattr(kb, "normalize_owned_paths", normalize)
    return fired


@pytest.mark.parametrize("paths", [[FIRST], [FIRST, SECOND]], ids=["one-path", "two-paths"])
@pytest.mark.parametrize("status", ["ready", "running", "todo", "done", "archived"])
def test_status_change_during_addition_adds_nothing(conn, monkeypatch, paths, status):
    card = _blocked_card(conn)
    fired = _fire_when_widened(
        monkeypatch,
        [FOLDER, *paths],
        lambda: conn.execute("UPDATE tasks SET status = ? WHERE id = ?", (status, card)),
    )

    assert _add(conn, card, paths) is False

    assert fired == [True]
    assert kb.get_task(conn, card).status == status
    assert _owned(conn, card) == [FOLDER]
    assert _events_of(conn, card) == []


@pytest.mark.parametrize("paths", [[FIRST], [FIRST, SECOND]], ids=["one-path", "two-paths"])
def test_a_list_changed_during_addition_adds_nothing(conn, monkeypatch, paths):
    card = _blocked_card(conn)
    other_list = json.dumps([FOLDER, "docs"])
    fired = _fire_when_widened(
        monkeypatch,
        [FOLDER, *paths],
        lambda: conn.execute("UPDATE tasks SET owned_paths = ? WHERE id = ?", (other_list, card)),
    )

    assert _add(conn, card, paths) is False

    assert fired == [True]
    assert _owned(conn, card) == [FOLDER, "docs"]
    assert _events_of(conn, card) == []


CONCURRENT = {
    "two-single-files": ([FIRST], [SECOND]),
    "two-pairs": ([FIRST, SECOND], [THIRD, FOURTH]),
    "pairs-sharing-a-file": ([FIRST, SECOND], [SECOND, THIRD]),
    "a-file-and-a-pair": ([FIRST], [SECOND, THIRD]),
}


@pytest.mark.parametrize("left, right", list(CONCURRENT.values()), ids=list(CONCURRENT))
def test_concurrent_additions_add_once(db_path, conn, left, right):
    card = _blocked_card(conn)
    barrier = threading.Barrier(2)
    results, errors = [], []

    def worker(paths):
        own = kb.connect(db_path)
        try:
            barrier.wait(timeout=30)
            blobs = [BLOBS.get(path, SPARE_BLOB) for path in paths]
            with kb.write_txn(own):
                added = addition.add_owned_paths(own, card, paths, blobs=blobs, **GIVEN)
            results.append((paths, added))
        except BaseException as error:
            errors.append(error)
        finally:
            own.close()

    threads = [threading.Thread(target=worker, args=(paths,)) for paths in (left, right)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=120)

    assert errors == []
    winners = [paths for paths, added in results if added]
    assert len(results) == 2
    assert len(winners) == 1
    assert _owned(conn, card) == [FOLDER, *winners[0]]
    assert [event["path"] for event in _events_of(conn, card)] == winners[0]
    assert grant.granted_files(conn, card) == frozenset(winners[0])


# ---------------------------------------------------------------------------
# add_owned_paths: store errors, the caller's transaction, and the store helpers it calls
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "table, column",
    [("tasks", "owned_paths"), ("tasks", "status"), ("task_events", "kind")],
    ids=["card-list", "card-status", "earlier-event"],
)
def test_a_store_error_at_a_read_goes_through_and_writes_nothing(conn, table, column):
    card = _blocked_card(conn)
    before = (_rows(conn), _cards(conn))
    _deny_read(conn, table, column)

    with pytest.raises(sqlite3.DatabaseError, match=f"{table}.{column}"):
        _add(conn, card, [FIRST, SECOND])

    conn.set_authorizer(None)
    assert (_rows(conn), _cards(conn)) == before
    assert not conn.in_transaction


UPDATE_FAULT = "BEFORE UPDATE OF owned_paths ON tasks"
FIRST_EVENT_FAULT = (
    f"BEFORE INSERT ON task_events WHEN NEW.kind = 'owned_path_added' AND instr(NEW.payload, '{FIRST}') > 0"
)
SECOND_EVENT_FAULT = (
    f"BEFORE INSERT ON task_events WHEN NEW.kind = 'owned_path_added' AND instr(NEW.payload, '{SECOND}') > 0"
)

WRITE_FAILURES = {
    "one-path-the-update": ([FIRST], UPDATE_FAULT),
    "one-path-its-event": ([FIRST], FIRST_EVENT_FAULT),
    "two-paths-the-update": ([FIRST, SECOND], UPDATE_FAULT),
    "two-paths-the-first-event": ([FIRST, SECOND], FIRST_EVENT_FAULT),
    "two-paths-the-second-event": ([FIRST, SECOND], SECOND_EVENT_FAULT),
}


@pytest.mark.parametrize("paths, fault", list(WRITE_FAILURES.values()), ids=list(WRITE_FAILURES))
def test_a_write_that_fails_after_the_card_was_read_goes_through_and_leaves_no_partial_state(
    conn, paths, fault
):
    card = _blocked_card(conn)
    before = (_rows(conn), _cards(conn))
    conn.execute(f"CREATE TRIGGER disk_fault {fault} BEGIN SELECT RAISE(ABORT, 'disk fault'); END")

    with pytest.raises(sqlite3.DatabaseError, match="disk fault"):
        _add(conn, card, paths)

    assert not conn.in_transaction
    assert (_rows(conn), _cards(conn)) == before
    conn.execute("DROP TRIGGER disk_fault")
    assert _add(conn, card, paths) is True
    assert grant.granted_files(conn, card) == frozenset(paths)


def test_each_event_is_written_by_the_store_helper_after_the_update_and_in_path_order(conn, monkeypatch):
    card = _blocked_card(conn)
    real = kb._append_event
    calls = []

    def record(connection, task, kind, payload=None, **rest):
        calls.append((task, kind, payload, _owned(connection, task), len(_events_of(connection, task))))
        return real(connection, task, kind, payload, **rest)

    monkeypatch.setattr(kb, "_append_event", record)

    assert _add(conn, card, [SECOND, FIRST]) is True

    widened = [FOLDER, SECOND, FIRST]
    expected = _expected_events([SECOND, FIRST], [BLOBS[SECOND], BLOBS[FIRST]])
    assert calls == [
        (card, OWNED_PATH_ADDED_EVENT_KIND, expected[0], widened, 0),
        (card, OWNED_PATH_ADDED_EVENT_KIND, expected[1], widened, 1),
    ]
    runs = conn.execute(
        "SELECT run_id FROM task_events WHERE task_id = ? AND kind = ? ORDER BY id",
        (card, OWNED_PATH_ADDED_EVENT_KIND),
    ).fetchall()
    assert [run[0] for run in runs] == [None, None]


DECODED_AS = {
    "damaged": None,
    "empty": [],
    "already-holding-the-first-file": [FOLDER, FIRST],
}


@pytest.mark.parametrize("decoded", list(DECODED_AS.values()), ids=list(DECODED_AS))
def test_the_writer_goes_by_what_the_store_decoder_returns_for_the_card_list(conn, monkeypatch, decoded):
    card = _blocked_card(conn)
    before = _state(conn)
    monkeypatch.setattr(kb, "_decode_owned_paths", lambda raw: decoded)

    assert _add(conn, card, [FIRST, SECOND]) is False

    assert _state(conn) == before


def test_the_store_decoder_gets_the_stored_text_of_the_card_list(conn, monkeypatch):
    card = _blocked_card(conn)
    stored = conn.execute("SELECT owned_paths FROM tasks WHERE id = ?", (card,)).fetchone()[0]
    real = kb._decode_owned_paths
    raws = []

    def record(raw):
        raws.append(raw)
        return real(raw)

    monkeypatch.setattr(kb, "_decode_owned_paths", record)

    assert _add(conn, card, [FIRST, SECOND]) is True

    assert raws[:1] == [stored]


NORMALIZED_AS = {
    "refused": ValueError("not a list of paths"),
    "one-entry-fewer": [FOLDER, FIRST],
    "the-paths-reversed": [FOLDER, SECOND, FIRST],
    "a-spelling-changed": [FOLDER, FIRST.upper(), SECOND],
    "none": None,
}


@pytest.mark.parametrize("outcome", list(NORMALIZED_AS.values()), ids=list(NORMALIZED_AS))
def test_the_writer_adds_only_what_the_store_normalizer_returns_unchanged(conn, monkeypatch, outcome):
    card = _blocked_card(conn)
    before = _state(conn)
    real = kb.normalize_owned_paths
    asked = []

    def normalize(paths):
        if list(paths) != [FOLDER, FIRST, SECOND]:
            return real(paths)
        asked.append(True)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(kb, "normalize_owned_paths", normalize)

    assert _add(conn, card, [FIRST, SECOND]) is False

    assert asked == [True]
    assert _state(conn) == before


def _arrange_missing_card(conn):
    return "no-such-card", [FIRST]


def _arrange_not_blocked(conn):
    card = _blocked_card(conn)
    _set_status(conn, card, "ready")
    return card, [FIRST]


def _arrange_empty_list(conn):
    card = _blocked_card(conn)
    _set_owned(conn, card, "[]")
    return card, [FIRST]


def _arrange_held_path(conn):
    return _blocked_card(conn), [FOLDER, FIRST]


def _arrange_crowded_list(conn):
    return _blocked_card(conn, _crowded(63)), [FIRST]


def _arrange_crowded_list_and_two_paths(conn):
    return _blocked_card(conn, _crowded(63)), [FIRST, SECOND]


def _arrange_earlier_addition(conn):
    card = _blocked_card(conn)
    _event(conn, card, _record(THIRD))
    return card, [FIRST]


def _arrange_refused_by_the_store(conn):
    return _blocked_card(conn), [".git"]


GUARD_READS = {
    "no-such-card": (_arrange_missing_card, {"tasks"}),
    "not-blocked": (_arrange_not_blocked, {"tasks"}),
    "empty-list": (_arrange_empty_list, {"tasks"}),
    "a-held-path": (_arrange_held_path, {"tasks"}),
    "a-list-of-63-entries": (_arrange_crowded_list, {"tasks"}),
    "a-list-of-63-entries-and-two-paths": (_arrange_crowded_list_and_two_paths, {"tasks"}),
    "an-earlier-addition": (_arrange_earlier_addition, {"tasks", "task_events"}),
    "a-path-the-store-refuses": (_arrange_refused_by_the_store, {"tasks", "task_events"}),
}
DATA_WRITES = {sqlite3.SQLITE_UPDATE, sqlite3.SQLITE_INSERT, sqlite3.SQLITE_DELETE}


@pytest.mark.parametrize("arrange, tables", list(GUARD_READS.values()), ids=list(GUARD_READS))
def test_each_guard_refuses_before_the_next_read_and_nothing_is_written(conn, arrange, tables):
    card, paths = arrange(conn)
    before = _state(conn)
    seen = _watch(conn)

    assert _add(conn, card, paths) is False

    conn.set_authorizer(None)
    assert {table for action, table, _ in seen if action == sqlite3.SQLITE_READ} == tables
    assert not DATA_WRITES & {action for action, _, _ in seen}
    assert _state(conn) == before


def test_an_addition_changes_only_the_card_list_and_adds_one_event_per_path(conn):
    card = _blocked_card(conn)
    columns = [column[1] for column in conn.execute("PRAGMA table_info(tasks)")]
    cards_before, rows_before = _cards(conn), _rows(conn)

    assert _add(conn, card, [FIRST, SECOND]) is True

    (card_before,), (card_after,) = cards_before, _cards(conn)
    assert [c for c, was, now in zip(columns, card_before, card_after) if was != now] == ["owned_paths"]
    rows_after = _rows(conn)
    assert rows_after[: len(rows_before)] == rows_before
    assert [row[1:4] for row in rows_after[len(rows_before):]] == [
        (card, None, OWNED_PATH_ADDED_EVENT_KIND)
    ] * 2


def test_the_writer_runs_in_the_callers_transaction_and_opens_none(conn):
    card = _blocked_card(conn)
    before = (_rows(conn), _cards(conn))

    with pytest.raises(RuntimeError, match="the caller changed its mind"):
        with kb.write_txn(conn):
            seen = _watch(conn)
            added = addition.add_owned_paths(
                conn, card, [FIRST, SECOND], blobs=[BLOBS[FIRST], BLOBS[SECOND]], **GIVEN
            )
            conn.set_authorizer(None)
            assert added is True
            assert conn.in_transaction
            raise RuntimeError("the caller changed its mind")

    assert not {sqlite3.SQLITE_TRANSACTION, sqlite3.SQLITE_SAVEPOINT} & {action for action, _, _ in seen}
    assert (_rows(conn), _cards(conn)) == before


def test_a_card_list_that_is_not_utf8_text_is_a_store_error_and_nothing_is_written(conn):
    card = _blocked_card(conn)
    _set_owned(conn, card, b'["\xff"]')
    raw_list = "SELECT CAST(owned_paths AS BLOB) FROM tasks WHERE id = ?"
    before = (_rows(conn), conn.execute(raw_list, (card,)).fetchone()[0])

    with pytest.raises(sqlite3.DatabaseError):
        _add(conn, card, [FIRST, SECOND])

    assert (_rows(conn), conn.execute(raw_list, (card,)).fetchone()[0]) == before


TEXTS = {
    "multibyte": {"stop_ref": "stop_é测🙂", "actor": "Ménü 🙂", "added_at": "2026-01-01 日本語"},
    "nul-and-controls": {"stop_ref": "stop_\x00end", "actor": "a\x00b\x1f\x7f", "added_at": "t\x00"},
    "quotes-and-backslashes": {
        "stop_ref": 'st"op\\',
        "actor": "'; DROP TABLE tasks; --",
        "added_at": "\\u0000",
    },
}


@pytest.mark.parametrize("given", list(TEXTS.values()), ids=list(TEXTS))
def test_the_given_texts_are_stored_unchanged_and_read_back(conn, given):
    card = _blocked_card(conn)

    assert _add(conn, card, [FIRST, SECOND], **given) is True

    assert _events_of(conn, card) == _expected_events(
        [FIRST, SECOND], [BLOBS[FIRST], BLOBS[SECOND]], **given
    )
    assert grant.granted_files(conn, card) == frozenset({FIRST, SECOND})


# ---------------------------------------------------------------------------
# The size of a pair: what the writers leave, and what the reader makes of a half
# ---------------------------------------------------------------------------

EVENT_KEYS = {"path", "blob", "stop_ref", "actor", "added_at"}


@pytest.mark.parametrize(
    "paths", [[FIRST, SECOND], [SECOND, FIRST], MULTIBYTE], ids=["in-order", "reversed", "multibyte"]
)
def test_a_pair_is_written_with_the_whole_number_two_on_each_of_its_two_events(conn, paths):
    card = _blocked_card(conn)

    assert _add(conn, card, paths) is True

    events = _events_of(conn, card)
    assert [event["path"] for event in events] == paths
    assert [event["addition_size"] for event in events] == [2, 2]
    assert [type(event["addition_size"]) for event in events] == [int, int]
    assert [set(event) for event in events] == [EVENT_KEYS | {"addition_size"}] * 2


def test_a_one_file_addition_writes_the_event_of_today_by_either_route(conn):
    by_old_route, by_new_route = _blocked_card(conn), _blocked_card(conn)

    assert _add_one(conn, by_old_route, FIRST) is True
    assert _add(conn, by_new_route, [FIRST]) is True

    assert _event_texts(conn, by_old_route) == [_record(FIRST)]
    assert _event_texts(conn, by_new_route) == [_record(FIRST)]
    assert set(_events_of(conn, by_old_route)[0]) == EVENT_KEYS
    assert set(_events_of(conn, by_new_route)[0]) == EVENT_KEYS


WRONG_SIZE_PLACES = {
    "on-both-events": lambda size: [_sized(FIRST, size), _sized(SECOND, size)],
    "on-the-first-event-only": lambda size: [_sized(FIRST, size), _sized(SECOND)],
    "on-the-second-event-only": lambda size: [_sized(FIRST), _sized(SECOND, size)],
}


@pytest.mark.parametrize("place", list(WRONG_SIZE_PLACES))
@pytest.mark.parametrize("size", list(WRONG_SIZES.values()), ids=list(WRONG_SIZES))
def test_a_size_that_is_not_the_whole_number_two_refuses_wherever_it_stands(conn, size, place):
    card = _plain_card(conn, OWNED)
    _put_events(conn, card, WRONG_SIZE_PLACES[place](size))

    assert _refused_text(conn, card) == UNREADABLE


def _spelled(path, spelling) -> str:
    """The record of *path* with ``addition_size`` written in the given raw JSON spelling."""
    return _record(path)[:-1] + f', "addition_size": {spelling}}}'


RAW_SIZES = {
    "two": ("2", True),
    "two-point-zero": ("2.0", False),
    "two-point-two-zeros": ("2.00", False),
    "two-by-an-exponent": ("2e0", False),
    "two-by-a-capital-exponent": ("2E0", False),
    "twenty-by-a-negative-exponent": ("20e-1", False),
    "a-fifth-by-an-exponent": ("0.2e1", False),
    "an-exponent-beyond-any-number": ("1e400", False),
    "minus-zero": ("-0", False),
    "a-plus-sign": ("+2", False),
    "a-leading-zero": ("02", False),
    "hexadecimal": ("0x2", False),
    "a-trailing-point": ("2.", False),
    "not-a-number": ("NaN", False),
    "infinity": ("Infinity", False),
    "the-text-two": ('"2"', False),
}


@pytest.mark.parametrize("spelling, read", list(RAW_SIZES.values()), ids=list(RAW_SIZES))
def test_only_the_integer_two_is_the_size_whatever_its_spelling(conn, spelling, read):
    card = _plain_card(conn, OWNED)
    _put_events(conn, card, [_spelled(FIRST, spelling), _spelled(SECOND, spelling)])

    if read:
        assert grant.granted_files(conn, card) == frozenset({FIRST, SECOND})
    else:
        assert _refused_text(conn, card) == UNREADABLE


def _written_pair(card):
    """Write a real two-file addition on a worktree card: the writer wants it blocked. Returns the ids of its events."""
    _set_status(card.conn, card.task_id, "blocked")
    assert _add(card.conn, card.task_id, [FIRST, SECOND]) is True
    rows = card.conn.execute(
        "SELECT id FROM task_events WHERE task_id = ? AND kind = ? ORDER BY id",
        (card.task_id, OWNED_PATH_ADDED_EVENT_KIND),
    )
    return [row[0] for row in rows]


def _retained(card, aged_ids) -> int:
    """Finish the card, make the events ``aged_ids`` older than the retention limit, run the real
    ``gc_events``, and let the card run again. Returns how many rows the pass deleted."""
    conn = card.conn
    limit = inspect.signature(kb.gc_events).parameters["older_than_seconds"].default
    _set_status(conn, card.task_id, "done")
    with kb.write_txn(conn):
        for event_id in aged_ids:
            conn.execute(
                "UPDATE task_events SET created_at = ? WHERE id = ?",
                (int(time.time()) - limit - 3600, event_id),
            )
    deleted = kb.gc_events(conn)
    _set_status(conn, card.task_id, "running")
    return deleted


@pytest.mark.parametrize("aged", ["the-first-event", "the-second-event"])
@pytest.mark.parametrize("route", ROUTES)
def test_a_pair_that_the_retention_pass_cut_in_two_is_refused_at_both_checks(route, aged, make_card):
    card = make_card([FOLDER])
    ids = _written_pair(card)
    lost, kept = (FIRST, SECOND) if aged == "the-first-event" else (SECOND, FIRST)

    assert _retained(card, [ids[0] if aged == "the-first-event" else ids[1]]) == 1

    assert [event["path"] for event in _events_of(card.conn, card.task_id)] == [kept]
    head = card.head()
    with pytest.raises(kb.WorktreeScopeError) as refused:
        card.run(route, _folder_for(lost))
    assert str(refused.value) == UNREADABLE
    if route == "handoff":
        card.assert_restored(head)


@pytest.mark.parametrize("route", ROUTES)
def test_a_pair_that_the_retention_pass_kept_whole_still_grants_both_files(route, make_card):
    card = make_card([FOLDER])
    _written_pair(card)

    assert _retained(card, []) == 0

    assert card.outcome(route, _edit(FIRST, SECOND)) == ("admitted", [FIRST, SECOND])


@pytest.mark.parametrize("route", ROUTES)
def test_a_card_whose_whole_history_the_retention_pass_removed_reads_as_before(route, make_card):
    card = make_card([FOLDER])
    ids = _written_pair(card)

    assert _retained(card, ids) == 2

    assert _events_of(card.conn, card.task_id) == []
    assert grant.granted_files(card.conn, card.task_id) == frozenset()
    assert card.outcome(route, _edit(FIRST)) == ("admitted", [FIRST])


# ---------------------------------------------------------------------------
# add_owned_path: the one-path writer keeps today's limit and shares its guards with the many-path writer
# ---------------------------------------------------------------------------


def _shape(function):
    """Name, kind and whether it is required, for every parameter of a function."""
    return [
        (parameter.name, parameter.kind, parameter.default is parameter.empty)
        for parameter in inspect.signature(function).parameters.values()
    ]


def test_the_signatures_of_the_two_writers():
    either = inspect.Parameter.POSITIONAL_OR_KEYWORD
    named = inspect.Parameter.KEYWORD_ONLY

    assert _shape(addition.add_owned_path) == [
        ("conn", either, True),
        ("task_id", either, True),
        ("path", either, True),
        ("blob", named, True),
        ("stop_ref", named, True),
        ("actor", named, True),
        ("added_at", named, True),
    ]
    assert _shape(addition.add_owned_paths) == [
        ("conn", either, True),
        ("task_id", either, True),
        ("paths", either, True),
        ("blobs", named, True),
        ("stop_ref", named, True),
        ("actor", named, True),
        ("added_at", named, True),
    ]


@pytest.mark.parametrize("stand_in", ["raises", "refuses"])
@pytest.mark.parametrize("held", [1, 63], ids=["a-short-list", "a-list-with-one-place-left"])
def test_add_owned_path_does_not_go_through_the_new_entry_point(conn, monkeypatch, held, stand_in):
    card = _blocked_card(conn, _crowded(held))

    def new_entry_point(*args, **kwargs):
        if stand_in == "raises":
            raise AssertionError("add_owned_path called add_owned_paths")
        return False

    monkeypatch.setattr(addition, "add_owned_paths", new_entry_point)

    assert _add_one(conn, card, FIRST) is True

    assert _owned(conn, card) == [*_crowded(held), FIRST]
    assert _events_of(conn, card) == _expected_events([FIRST], [BLOBS[FIRST]])


PARITY = {
    "a-file": ((FOLDER,), FIRST, True, True),
    "a-file-after-62-entries": (tuple(_crowded(62)), FIRST, True, True),
    "a-file-after-63-entries": (tuple(_crowded(63)), FIRST, True, False),
    "a-file-after-64-entries": (tuple(_crowded(64)), FIRST, False, False),
    "a-held-entry": ((FOLDER,), FOLDER, False, False),
    "a-folder": ((FOLDER,), "tests/", False, False),
    "a-pattern": ((FOLDER,), "tests/*.py", False, False),
    "a-path-in-the-git-folder": ((FOLDER,), ".git/config", False, False),
    "a-path-leaving-the-repository": ((FOLDER,), "../x.py", False, False),
    "a-non-canonical-spelling": ((FOLDER,), "./tests/a.py", False, False),
    "empty": ((FOLDER,), "", False, False),
    "not-a-string": ((FOLDER,), 5, False, False),
    "none": ((FOLDER,), None, False, False),
}


@pytest.mark.parametrize("owned, path, by_single, by_many", list(PARITY.values()), ids=list(PARITY))
def test_the_two_writers_agree_on_one_path_except_for_the_last_place_of_the_list(
    conn, owned, path, by_single, by_many
):
    single, many = _blocked_card(conn, owned), _blocked_card(conn, owned)

    with kb.write_txn(conn):
        got_single = addition.add_owned_path(conn, single, path, blob=SPARE_BLOB, **GIVEN)
    with kb.write_txn(conn):
        got_many = addition.add_owned_paths(conn, many, [path], blobs=[SPARE_BLOB], **GIVEN)

    assert got_single is by_single
    assert got_many is by_many
    if by_single == by_many:
        assert _owned(conn, single) == _owned(conn, many)
        assert _events_of(conn, single) == _events_of(conn, many)


def test_the_old_route_adds_no_event_when_its_update_changes_no_row(conn):
    card = _blocked_card(conn)
    conn.execute(
        "CREATE TRIGGER ignore_the_widening BEFORE UPDATE OF owned_paths ON tasks "
        "BEGIN SELECT RAISE(IGNORE); END"
    )
    before = _state(conn)

    assert _add_one(conn, card, FIRST) is False

    assert _state(conn) == before


@pytest.mark.parametrize("status", ["ready", "running", "todo", "done", "archived"])
def test_the_old_route_adds_nothing_when_the_card_changes_status_during_the_addition(
    conn, monkeypatch, status
):
    card = _blocked_card(conn)
    fired = _fire_when_widened(
        monkeypatch,
        [FOLDER, FIRST],
        lambda: conn.execute("UPDATE tasks SET status = ? WHERE id = ?", (status, card)),
    )

    assert _add_one(conn, card, FIRST) is False

    assert fired == [True]
    assert kb.get_task(conn, card).status == status
    assert _owned(conn, card) == [FOLDER]
    assert _events_of(conn, card) == []


def test_the_old_route_adds_nothing_when_the_list_changes_during_the_addition(conn, monkeypatch):
    card = _blocked_card(conn)
    other_list = json.dumps([FOLDER, "docs"])
    fired = _fire_when_widened(
        monkeypatch,
        [FOLDER, FIRST],
        lambda: conn.execute("UPDATE tasks SET owned_paths = ? WHERE id = ?", (other_list, card)),
    )

    assert _add_one(conn, card, FIRST) is False

    assert fired == [True]
    assert _owned(conn, card) == [FOLDER, "docs"]
    assert _events_of(conn, card) == []


@pytest.mark.parametrize(
    "fault", [UPDATE_FAULT, FIRST_EVENT_FAULT], ids=["the-update", "its-event"]
)
def test_the_old_route_leaves_no_partial_state_when_a_write_fails_after_the_card_was_read(conn, fault):
    card = _blocked_card(conn)
    before = (_rows(conn), _cards(conn))
    conn.execute(f"CREATE TRIGGER disk_fault {fault} BEGIN SELECT RAISE(ABORT, 'disk fault'); END")

    with pytest.raises(sqlite3.DatabaseError, match="disk fault"):
        _add_one(conn, card, FIRST)

    assert not conn.in_transaction
    assert (_rows(conn), _cards(conn)) == before
    conn.execute("DROP TRIGGER disk_fault")
    assert _add_one(conn, card, FIRST) is True
    assert grant.granted_files(conn, card) == frozenset({FIRST})


@pytest.mark.parametrize("table, column", [("tasks", "owned_paths"), ("tasks", "status"), ("task_events", "kind")])
def test_a_store_error_at_a_read_of_the_old_route_goes_through_and_writes_nothing(conn, table, column):
    card = _blocked_card(conn)
    before = (_rows(conn), _cards(conn))
    _deny_read(conn, table, column)

    with pytest.raises(sqlite3.DatabaseError, match=f"{table}.{column}"):
        _add_one(conn, card, FIRST)

    conn.set_authorizer(None)
    assert (_rows(conn), _cards(conn)) == before
    assert not conn.in_transaction


@pytest.mark.parametrize("held", [62, 63], ids=["after-62-entries", "after-63-entries"])
def test_the_old_route_refuses_a_second_addition_and_a_held_path_on_a_long_list(conn, held):
    card = _blocked_card(conn, _crowded(held))
    before = _state(conn)

    assert _add_one(conn, card, _crowded(held)[0]) is False
    assert _state(conn) == before

    assert _add_one(conn, card, FIRST) is True
    after_the_first = _state(conn)
    assert _add_one(conn, card, SECOND) is False
    assert _state(conn) == after_the_first


@pytest.mark.parametrize("key", ["blob", "stop_ref"])
@pytest.mark.parametrize(
    "value", [None, "", 5, ["x"], {"k": "v"}], ids=["none", "empty", "number", "list", "dict"]
)
def test_the_one_path_writer_stores_the_blob_and_the_stop_reference_as_given(conn, key, value):
    card = _blocked_card(conn)
    given = {"blob": SPARE_BLOB, **GIVEN, key: value}

    with kb.write_txn(conn):
        assert addition.add_owned_path(conn, card, FIRST, **given) is True

    assert _events_of(conn, card) == [{"path": FIRST, **given}]
    assert grant.granted_files(conn, card) == frozenset({FIRST})
