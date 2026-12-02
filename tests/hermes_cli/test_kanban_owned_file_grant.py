"""An owner-added test file is one exact file at the kernel's two scope checks.

The kernel reads each owned path as a prefix. A path the owner added to a card
(the card's ``owned_path_added`` event) admits only itself, every other owned
path keeps its prefix meaning, and a damaged record of an added path refuses.
"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli.kanban_added_test_file import OWNED_PATH_ADDED_EVENT_KIND

ADDED = "tests/test_added.py"
FOLDER = "src/owned"
CHILD = f"{ADDED}/child.py"
BELOW = f"{FOLDER}/new.py"
OWNED = [FOLDER, ADDED]
UNREADABLE = "an owner-added path of this card could not be read"
ROUTES = ["handoff", "completion"]


def _payload(path: str) -> str:
    return json.dumps({"path": path}, ensure_ascii=False)


def _object(tail: str) -> str:
    """A payload text: the added path first, then ``tail`` inside the same object."""
    return f'{{"path": "{ADDED}", {tail}}}'


GOOD = _payload(ADDED)
MULTIBYTE = "tests/tëst_ünï_测试.py"
NOT_UTF8_TEXT = b'{"path": "tests/test_added.py", "note": "\xff"}'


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


def _repo(tmp_path: Path, *, with_added: bool = True) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(
        ["git", "init", "-b", "main", str(repo)],
        check=True,
        capture_output=True,
        text=True,
    )
    files = {"README.md": "base\n", f"{FOLDER}/keep.py": "keep = 1\n"}
    if with_added:
        files[ADDED] = "added = 1\n"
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


def _event(conn, task_id, payload, kind=OWNED_PATH_ADDED_EVENT_KIND, *, as_text=False):
    """Insert one event row as given; ``as_text`` stores bytes as TEXT, which need not be UTF-8."""
    marker = "CAST(? AS TEXT)" if as_text else "?"
    with kb.write_txn(conn):
        conn.execute(
            "INSERT INTO task_events (task_id, kind, payload, created_at) "
            f"VALUES (?, ?, {marker}, 1)",
            (task_id, kind, payload),
        )


def _plain_card(conn, owned=OWNED) -> str:
    return kb.create_task(
        conn,
        title="owner-added test file",
        assignee="worker",
        workspace_kind="worktree",
        owned_paths=list(owned),
    )


def _set_owned(conn, task_id, raw):
    """Store the owned list as TEXT as given (None is NULL, bytes need not be UTF-8)."""
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET owned_paths = CAST(? AS TEXT) WHERE id = ?", (raw, task_id))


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


def _main_outside(paths, owned):
    """Reference copy of the rule of main: owned means equal to or below an owned path."""
    if "." in owned:
        return []
    return [p for p in paths if not any(p == o or p.startswith(f"{o}/") for o in owned)]


def _outside_text(route: str, outside) -> str:
    shown = ", ".join(outside[:8])
    if route == "handoff":
        return f"patch changes paths outside declared ownership: {shown}"
    suffix = " …" if len(outside) > 8 else ""
    return f"commit changes paths outside declared ownership: {shown}{suffix}"


@pytest.fixture
def grant():
    from hermes_cli import kanban_owned_file_grant

    return kanban_owned_file_grant


@pytest.fixture
def conn(tmp_path):
    db = tmp_path / "store" / "kanban.db"
    db.parent.mkdir()
    kb.init_db(db_path=db)
    c = kb.connect(db)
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

    def __init__(self, conn, repo, tmp_path, task_id, workspace, with_added):
        self.conn, self.repo, self.tmp_path = conn, repo, tmp_path
        self.task_id, self.workspace, self.with_added = task_id, workspace, with_added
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
        assert (self.workspace / ADDED).is_file() == self.with_added
        assert not (self.workspace / CHILD).exists()


@pytest.fixture
def make_card(tmp_path, monkeypatch, conn):
    monkeypatch.setenv("HERMES_KANBAN_ATTACHMENTS_ROOT", str(tmp_path / "attachments"))
    (tmp_path / "attachments").mkdir()

    def make(owned, *payloads, with_added=True):
        repo = _repo(tmp_path, with_added=with_added)
        task_id = kb.create_task(
            conn,
            title="owner-added test file",
            assignee="worker",
            workspace_kind="worktree",
            workspace_path=str(repo),
            branch_name="feature/owner-added",
            owned_paths=list(owned),
        )
        workspace = _materialize(conn, task_id)
        for payload in payloads:
            _event(conn, task_id, payload)
        return Card(conn, repo, tmp_path, task_id, workspace, with_added)

    return make


def _edit_added(root: Path) -> None:
    (root / ADDED).write_text("added = 2\n", encoding="utf-8")


def _folder_for_added(root: Path) -> None:
    if (root / ADDED).is_file():
        (root / ADDED).unlink()
    (root / CHILD).parent.mkdir(parents=True)
    (root / CHILD).write_text("child = 1\n", encoding="utf-8")


def _below_folder(root: Path) -> None:
    (root / BELOW).write_text("new = 1\n", encoding="utf-8")


def _edit_and_below(root: Path) -> None:
    _edit_added(root)
    _below_folder(root)


def _outside(root: Path) -> None:
    (root / "src" / "outside.py").write_text("outside = 1\n", encoding="utf-8")


def _inside_and_outside(root: Path) -> None:
    _below_folder(root)
    _outside(root)


def _nine_outside(root: Path) -> None:
    folder = root / "src" / "out"
    folder.mkdir()
    for number in range(1, 10):
        (folder / f"f{number}.py").write_text(f"n = {number}\n", encoding="utf-8")


@pytest.mark.parametrize("route", ROUTES)
def test_a_change_of_the_added_file_itself_is_admitted(route, make_card):
    card = make_card(OWNED, GOOD)

    card.run(route, _edit_added)

    assert card.landed() == [ADDED]


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("with_added", [True, False], ids=["replaces-the-file", "folder-for-a-new-file"])
def test_a_folder_in_place_of_the_added_file_is_refused_with_its_path(route, with_added, make_card):
    card = make_card(OWNED, GOOD, with_added=with_added)
    head = card.head()

    with pytest.raises(kb.WorktreeScopeError) as refused:
        card.run(route, _folder_for_added)

    assert str(refused.value) == _outside_text(route, [CHILD])
    if route == "handoff":
        card.assert_restored(head)


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize(
    "change, landed",
    [(_below_folder, [BELOW]), (_edit_and_below, sorted([ADDED, BELOW]))],
    ids=["below-the-folder", "file-and-folder-together"],
)
def test_a_file_below_an_original_owned_folder_stays_admitted(route, change, landed, make_card):
    card = make_card(OWNED, GOOD)

    card.run(route, change)

    assert card.landed() == landed


NO_GRANT_CHANGES = {
    "edit-the-file": (_edit_added, [ADDED]),
    "folder-for-the-file": (_folder_for_added, [ADDED, CHILD]),
    "below-the-folder": (_below_folder, [BELOW]),
    "outside": (_outside, ["src/outside.py"]),
    "inside-and-outside": (_inside_and_outside, ["src/outside.py", BELOW]),
    "nine-outside": (_nine_outside, [f"src/out/f{n}.py" for n in range(1, 10)]),
}


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("name", list(NO_GRANT_CHANGES))
def test_a_card_without_a_grant_event_gets_the_result_of_main(route, name, make_card):
    change, paths = NO_GRANT_CHANGES[name]
    card = make_card(OWNED)
    outside = _main_outside(paths, OWNED)

    expected = ("refused", _outside_text(route, outside)) if outside else ("admitted", paths)

    assert card.outcome(route, change) == expected


DAMAGED_ON_A_CARD = {
    "null": None,
    "not-json": ADDED,
    "array": json.dumps([ADDED]),
    "empty-path": json.dumps({"path": ""}),
    "nan-in-an-extra-key": f'{{"path": "{ADDED}", "n": NaN}}',
    "repeated-path-key": f'{{"path": "{ADDED}", "path": "{ADDED}"}}',
}


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("payload", list(DAMAGED_ON_A_CARD.values()), ids=list(DAMAGED_ON_A_CARD))
def test_a_malformed_grant_event_refuses_the_change_it_would_have_admitted(route, payload, make_card):
    card = make_card(OWNED, payload)
    head = card.head()

    with pytest.raises(kb.WorktreeScopeError) as refused:
        card.run(route, _edit_added)

    assert str(refused.value) == UNREADABLE
    if route == "handoff":
        card.assert_restored(head)


@pytest.mark.parametrize("route", ROUTES)
def test_one_malformed_grant_event_among_good_ones_refuses(route, make_card):
    card = make_card(OWNED, GOOD, "not json", _payload(ADDED))

    with pytest.raises(kb.WorktreeScopeError) as refused:
        card.run(route, _edit_added)

    assert str(refused.value) == UNREADABLE


@pytest.mark.parametrize("route", ROUTES)
def test_a_text_grant_event_that_is_not_utf8_refuses_the_change_it_would_have_admitted(
    route, make_card
):
    card = make_card(OWNED)
    _event(card.conn, card.task_id, NOT_UTF8_TEXT, as_text=True)
    head = card.head()

    with pytest.raises(kb.WorktreeScopeError) as refused:
        card.run(route, _edit_added)

    assert str(refused.value) == UNREADABLE
    if route == "handoff":
        card.assert_restored(head)


NOT_THE_LAST_ENTRY_ON_A_CARD = {
    "an-original-entry": (OWNED, [_payload(FOLDER)]),
    "a-path-that-is-not-in-the-list": (OWNED, [_payload("tests/test_other.py")]),
    "two-different-paths": (OWNED, [GOOD, _payload(FOLDER)]),
    "the-added-path-is-not-the-last-entry": ([ADDED, FOLDER], [GOOD]),
}


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize(
    "owned, payloads",
    list(NOT_THE_LAST_ENTRY_ON_A_CARD.values()),
    ids=list(NOT_THE_LAST_ENTRY_ON_A_CARD),
)
def test_a_grant_event_that_is_not_the_last_list_entry_refuses_the_change_it_would_have_admitted(
    route, owned, payloads, make_card
):
    card = make_card(owned, *payloads)
    head = card.head()

    with pytest.raises(kb.WorktreeScopeError) as refused:
        card.run(route, _edit_added)

    assert str(refused.value) == UNREADABLE
    if route == "handoff":
        card.assert_restored(head)


@pytest.mark.parametrize("route", ROUTES)
def test_a_grant_event_for_a_path_outside_the_card_does_not_admit_that_path(route, make_card):
    card = make_card(OWNED, _payload("src/outside.py"))
    head = card.head()

    with pytest.raises(kb.WorktreeScopeError) as refused:
        card.run(route, _outside)

    assert str(refused.value) == UNREADABLE
    if route == "handoff":
        card.assert_restored(head)


@pytest.mark.parametrize("route", ROUTES)
def test_a_store_error_at_the_grant_read_refuses_the_change(route, make_card, grant, monkeypatch):
    card = make_card(OWNED, GOOD)
    head = card.head()

    def locked(conn, task_id):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(grant, "granted_files", locked)

    with pytest.raises((kb.WorktreeScopeError, sqlite3.OperationalError), match="database is locked"):
        card.run(route, _edit_added)

    if route == "handoff":
        card.assert_restored(head)


# ---------------------------------------------------------------------------
# granted_files, read directly
# ---------------------------------------------------------------------------

DAMAGED = {
    "null": None,
    "empty": "",
    "blank": "   ",
    "not-json": "tests/test_a.py",
    "truncated": '{"path": "tests/test_a.py"',
    "array": '["tests/test_a.py"]',
    "string": '"tests/test_a.py"',
    "number": "5",
    "json-null": "null",
    "json-true": "true",
    "no-path": '{"file": "tests/test_a.py"}',
    "path-null": '{"path": null}',
    "path-number": '{"path": 5}',
    "path-true": '{"path": true}',
    "path-list": '{"path": ["tests/test_a.py"]}',
    "path-object": '{"path": {"a": 1}}',
    "path-empty": '{"path": ""}',
    "raw-nul": '{"path": "tests/a\x00b.py"}',
    "deep-nesting": "[" * 100_000,
    "huge-number": '{"path": ' + "1" * 5000 + "}",
    "invalid-bytes": b"\xff\xfe\x00",
}


def _rows(conn):
    return [tuple(row) for row in conn.execute("SELECT * FROM task_events ORDER BY id")]


def _cards(conn):
    return [tuple(row) for row in conn.execute("SELECT * FROM tasks ORDER BY id")]


def _refused_text(grant, conn, task_id) -> str:
    with pytest.raises(kb.WorktreeScopeError) as refused:
        grant.granted_files(conn, task_id)
    return str(refused.value)


def test_a_card_without_events_and_an_unknown_card_grant_nothing(grant, conn, task_id):
    assert grant.granted_files(conn, task_id) == frozenset()
    assert grant.granted_files(conn, "no-such-card") == frozenset()
    assert type(grant.granted_files(conn, task_id)) is frozenset


def test_each_event_of_the_card_gives_its_path_once(grant, conn, task_id):
    for _ in range(3):
        _event(conn, task_id, GOOD)

    assert grant.granted_files(conn, task_id) == frozenset({ADDED})


def test_extra_keys_other_kinds_and_other_cards_are_ignored(grant, conn, task_id):
    other = _plain_card(conn)
    _event(conn, task_id, json.dumps({"path": ADDED, "note": "kept apart", "n": 1}))
    _event(conn, task_id, "not json", kind="comment")
    _event(conn, task_id, None, kind="owned_path_removed")
    _event(conn, other, "not json")
    _event(conn, other, _payload("tests/test_other.py"))

    assert grant.granted_files(conn, task_id) == frozenset({ADDED})


def test_the_event_kind_read_is_the_one_of_the_added_test_file_module(grant, conn, task_id):
    _event(conn, task_id, _payload(ADDED), kind=OWNED_PATH_ADDED_EVENT_KIND)
    _event(conn, task_id, _payload("tests/test_b.py"), kind=f"{OWNED_PATH_ADDED_EVENT_KIND}_x")
    _event(conn, task_id, _payload("tests/test_c.py"), kind=OWNED_PATH_ADDED_EVENT_KIND.upper())
    _event(conn, task_id, _payload("tests/test_d.py"), kind="comment")

    assert grant.granted_files(conn, task_id) == frozenset({ADDED})


@pytest.mark.parametrize("payload", list(DAMAGED.values()), ids=list(DAMAGED))
def test_a_payload_that_is_not_an_object_with_a_path_refuses(grant, conn, task_id, payload):
    _event(conn, task_id, payload)

    with pytest.raises(kb.WorktreeScopeError) as refused:
        grant.granted_files(conn, task_id)

    assert str(refused.value) == UNREADABLE


def test_a_damaged_payload_among_good_ones_refuses_instead_of_giving_the_good_ones(
    grant, conn, task_id
):
    _event(conn, task_id, GOOD)
    _event(conn, task_id, "not json")
    _event(conn, task_id, GOOD)

    with pytest.raises(kb.WorktreeScopeError, match=UNREADABLE):
        grant.granted_files(conn, task_id)


@pytest.mark.parametrize("ascii_only", [False, True], ids=["utf8-text", "escaped-text"])
def test_a_multibyte_path_comes_back_unchanged(grant, conn, ascii_only):
    card = _plain_card(conn, [FOLDER, MULTIBYTE])
    _event(conn, card, json.dumps({"path": MULTIBYTE}, ensure_ascii=ascii_only))

    assert grant.granted_files(conn, card) == frozenset({MULTIBYTE})


def test_a_path_with_a_nul_refuses_because_no_owned_list_can_hold_it(grant, conn, task_id):
    nul_path = "tests/a\x00b.py"
    _event(conn, task_id, json.dumps({"path": nul_path}))
    _set_owned(conn, task_id, json.dumps([FOLDER, nul_path]))

    assert _refused_text(grant, conn, task_id) == UNREADABLE


def test_a_record_of_the_kernel_event_writer_is_read(grant, conn):
    card = _plain_card(conn, [FOLDER, MULTIBYTE])
    kind = OWNED_PATH_ADDED_EVENT_KIND
    with kb.write_txn(conn):
        kb._append_event(conn, card, kind, {"path": MULTIBYTE})
        kb._append_event(conn, card, kind, {"path": MULTIBYTE, "note": "again"})

    assert grant.granted_files(conn, card) == frozenset({MULTIBYTE})


@pytest.mark.parametrize("row_factory", [None, sqlite3.Row], ids=["tuple-rows", "row-objects"])
def test_rows_are_read_by_position(grant, conn, task_id, row_factory):
    _event(conn, task_id, GOOD)
    conn.row_factory = row_factory

    assert grant.granted_files(conn, task_id) == frozenset({ADDED})


def test_reading_the_grants_writes_nothing_even_when_it_refuses(grant, conn, task_id):
    _event(conn, task_id, GOOD)
    before = (_rows(conn), conn.total_changes)

    grant.granted_files(conn, task_id)

    assert (_rows(conn), conn.total_changes) == before
    assert not conn.in_transaction

    _event(conn, task_id, "not json")
    before = (_rows(conn), conn.total_changes)
    with pytest.raises(kb.WorktreeScopeError):
        grant.granted_files(conn, task_id)

    assert (_rows(conn), conn.total_changes) == before
    assert not conn.in_transaction


def test_a_store_error_goes_through_and_is_never_an_empty_set(grant, conn, task_id):
    conn.close()

    with pytest.raises(sqlite3.Error):
        grant.granted_files(conn, task_id)


def test_a_store_without_the_event_table_raises_instead_of_granting_nothing(grant):
    bare = sqlite3.connect(":memory:")
    try:
        with pytest.raises(sqlite3.OperationalError):
            grant.granted_files(bare, "t1")
    finally:
        bare.close()


# ---------------------------------------------------------------------------
# granted_files: the events must name the last entry of the card's own owned list
# ---------------------------------------------------------------------------

LISTS_ENDING_IN_THE_ADDED_PATH = {
    "two-entries": [FOLDER, ADDED],
    "three-entries": [FOLDER, "docs", ADDED],
    "one-entry": [ADDED],
    "multibyte": [FOLDER, MULTIBYTE],
}


@pytest.mark.parametrize(
    "owned",
    list(LISTS_ENDING_IN_THE_ADDED_PATH.values()),
    ids=list(LISTS_ENDING_IN_THE_ADDED_PATH),
)
def test_events_naming_the_last_entry_of_the_card_list_give_that_path(grant, conn, owned):
    card = _plain_card(conn, owned)
    _event(conn, card, _payload(owned[-1]))
    _event(conn, card, _payload(owned[-1]))

    assert grant.granted_files(conn, card) == frozenset({owned[-1]})


def test_the_card_list_is_compared_the_way_the_kernel_reads_it(grant, conn, task_id):
    _set_owned(conn, task_id, json.dumps([FOLDER, f"  {ADDED}  "]))
    _event(conn, task_id, GOOD)

    assert kb.get_task(conn, task_id).owned_paths == [FOLDER, ADDED]
    assert grant.granted_files(conn, task_id) == frozenset({ADDED})


NOT_THE_LAST_ENTRY = {
    "an-original-entry": (OWNED, [FOLDER]),
    "the-first-of-three-entries": ([FOLDER, "docs", ADDED], [FOLDER]),
    "the-added-path-is-not-the-last-entry": ([ADDED, FOLDER], [ADDED]),
    "a-path-that-is-not-in-the-list": (OWNED, ["tests/test_other.py"]),
    "a-path-below-the-last-entry": (OWNED, [CHILD]),
    "a-path-above-the-last-entry": (OWNED, ["tests"]),
    "two-paths-of-the-list": (OWNED, [ADDED, FOLDER]),
    "two-paths-one-of-them-not-in-the-list": (OWNED, [ADDED, "tests/test_other.py"]),
    "the-last-two-entries-of-three": ([FOLDER, "docs", ADDED], ["docs", ADDED]),
    "another-case": (OWNED, [ADDED.upper()]),
    "a-trailing-slash": (OWNED, [f"{ADDED}/"]),
    "a-leading-dot-slash": (OWNED, [f"./{ADDED}"]),
    "a-leading-space": (OWNED, [f" {ADDED}"]),
    "a-doubled-slash": (OWNED, ["tests//test_added.py"]),
    "the-whole-repository-on-a-card-with-folders": (OWNED, ["."]),
    "the-whole-repository-on-a-card-of-the-whole-repository": (["."], ["."]),
}


@pytest.mark.parametrize(
    "owned, paths", list(NOT_THE_LAST_ENTRY.values()), ids=list(NOT_THE_LAST_ENTRY)
)
def test_events_that_do_not_name_exactly_the_last_entry_of_the_card_list_refuse(
    grant, conn, owned, paths
):
    card = _plain_card(conn, owned)
    for path in paths:
        _event(conn, card, _payload(path))

    assert _refused_text(grant, conn, card) == UNREADABLE


def test_an_event_of_a_card_that_has_no_row_refuses(grant, conn):
    _event(conn, "ghost-card", GOOD)

    assert _refused_text(grant, conn, "ghost-card") == UNREADABLE


def test_a_path_is_read_against_the_list_of_its_own_card(grant, conn, task_id):
    other = _plain_card(conn, [FOLDER, "tests/test_other.py"])
    _event(conn, task_id, _payload("tests/test_other.py"))

    assert _refused_text(grant, conn, task_id) == UNREADABLE
    assert grant.granted_files(conn, other) == frozenset()


DAMAGED_LISTS = {
    "null": None,
    "empty-list": "[]",
    "the-whole-repository": '["."]',
    "empty-text": "",
    "not-json": "not json",
    "json-null": "null",
    "object": f'{{"{ADDED}": 1}}',
    "string": json.dumps(ADDED),
    "number": "5",
    "number-entry": json.dumps([5, ADDED]),
    "empty-entry": json.dumps(["", ADDED]),
    "nul-entry": json.dumps([f"{FOLDER}\x00", ADDED]),
    "dot-slash-entry": json.dumps([f"./{FOLDER}", ADDED]),
    "dot-among-entries": json.dumps([".", ADDED]),
    "too-many-entries": json.dumps([f"dir{n}" for n in range(64)] + [ADDED]),
    "deep-nesting": "[" * 100_000,
}


@pytest.mark.parametrize("raw", list(DAMAGED_LISTS.values()), ids=list(DAMAGED_LISTS))
def test_a_card_list_that_is_missing_or_damaged_refuses_instead_of_raising(
    grant, conn, task_id, raw
):
    _event(conn, task_id, GOOD)
    _set_owned(conn, task_id, raw)

    assert _refused_text(grant, conn, task_id) == UNREADABLE


def test_a_text_card_list_that_is_not_utf8_refuses_instead_of_raising_a_driver_error(
    grant, conn, task_id
):
    _event(conn, task_id, GOOD)
    _set_owned(conn, task_id, b'["src/owned\xff", "tests/test_added.py"]')
    stored = conn.execute("SELECT typeof(owned_paths) FROM tasks WHERE id = ?", (task_id,))

    assert stored.fetchone()[0] == "text"
    assert _refused_text(grant, conn, task_id) == UNREADABLE


# ---------------------------------------------------------------------------
# granted_files: the payload is read as strict JSON
# ---------------------------------------------------------------------------

NOT_STRICT = {
    "nan-in-an-extra-key": _object('"n": NaN'),
    "infinity-in-an-extra-key": _object('"n": Infinity'),
    "minus-infinity-in-an-extra-key": _object('"n": -Infinity'),
    "nan-before-the-path": f'{{"n": NaN, "path": "{ADDED}"}}',
    "nan-in-a-list": _object('"n": [1, NaN]'),
    "infinity-in-a-nested-object": _object('"n": {"m": {"k": -Infinity}}'),
    "nan-as-the-path": '{"path": NaN}',
    "nan-as-the-payload": "NaN",
    "repeated-path-with-the-same-value": _object(f'"path": "{ADDED}"'),
    "repeated-path-the-last-is-right": f'{{"path": "tests/test_other.py", "path": "{ADDED}"}}',
    "repeated-path-the-first-is-right": _object('"path": "tests/test_other.py"'),
    "repeated-extra-key": _object('"note": 1, "note": 2'),
    "repeated-key-in-a-nested-object": _object('"n": {"a": 1, "a": 2}'),
    "repeated-key-in-a-list": _object('"n": [{"a": 1, "a": 1}]'),
    "byte-order-mark-in-text": "\ufeff" + GOOD,
    "byte-order-mark-in-bytes": b"\xef\xbb\xbf" + GOOD.encode(),
    "utf-16-with-a-mark": GOOD.encode("utf-16"),
    "utf-16-without-a-mark": GOOD.encode("utf-16-le"),
    "utf-32": GOOD.encode("utf-32"),
}


@pytest.mark.parametrize("payload", list(NOT_STRICT.values()), ids=list(NOT_STRICT))
def test_a_payload_that_is_not_strict_json_refuses_though_it_names_the_right_path(
    grant, conn, task_id, payload
):
    _event(conn, task_id, payload)

    assert _refused_text(grant, conn, task_id) == UNREADABLE


STRICT_AND_ACCEPTED = {
    "the-path-only": GOOD,
    "extra-keys-with-valid-values": json.dumps(
        {
            "path": ADDED,
            "note": "kept apart",
            "n": 1,
            "x": 1.5,
            "ok": True,
            "none": None,
            "list": [1, {"a": 2}],
            "deep": {"a": {"b": []}},
        }
    ),
    "an-extra-key-before-the-path": json.dumps({"note": "first", "path": ADDED}),
    "keys-that-only-look-alike": _object('"Path": "x", "path ": "y", "paths": []'),
    "spaces-and-newlines-around-it": f"\n  {GOOD}  \n",
    "a-blob-holding-utf-8-json": GOOD.encode(),
}


@pytest.mark.parametrize(
    "payload", list(STRICT_AND_ACCEPTED.values()), ids=list(STRICT_AND_ACCEPTED)
)
def test_an_object_with_the_path_and_other_valid_json_is_read(grant, conn, task_id, payload):
    _event(conn, task_id, payload)

    assert grant.granted_files(conn, task_id) == frozenset({ADDED})


def test_a_text_payload_that_is_not_utf8_refuses_instead_of_raising_a_driver_error(
    grant, conn, task_id
):
    _event(conn, task_id, NOT_UTF8_TEXT, as_text=True)
    stored = conn.execute(
        "SELECT typeof(payload) FROM task_events WHERE kind = ?", (OWNED_PATH_ADDED_EVENT_KIND,)
    )

    assert stored.fetchone()[0] == "text"
    assert _refused_text(grant, conn, task_id) == UNREADABLE


# ---------------------------------------------------------------------------
# granted_files: store errors, reads and writes
# ---------------------------------------------------------------------------

READ_ONLY_ACTIONS = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION}


@pytest.mark.parametrize(
    "table, column",
    [("task_events", "payload"), ("tasks", "owned_paths")],
    ids=["event-read", "owned-list-read"],
)
def test_a_store_error_at_either_read_goes_through_and_is_never_a_refusal(
    grant, conn, task_id, table, column
):
    _event(conn, task_id, GOOD)
    _deny_read(conn, table, column)

    with pytest.raises(sqlite3.DatabaseError, match=f"{table}.{column}"):
        grant.granted_files(conn, task_id)


def test_a_store_without_the_card_table_raises_instead_of_refusing(grant, conn, task_id):
    _event(conn, task_id, GOOD)
    conn.execute("DROP TABLE tasks")

    with pytest.raises(sqlite3.OperationalError, match="no such table"):
        grant.granted_files(conn, task_id)


@pytest.mark.parametrize(
    "raw",
    [json.dumps(OWNED), *DAMAGED_LISTS.values()],
    ids=["a-valid-list", *DAMAGED_LISTS],
)
def test_a_card_without_such_an_event_gives_nothing_and_reads_only_the_event_table(
    grant, conn, task_id, raw
):
    _set_owned(conn, task_id, raw)
    _event(conn, task_id, "not json", kind="comment")
    seen = _watch(conn)

    assert grant.granted_files(conn, task_id) == frozenset()

    conn.set_authorizer(None)
    assert {table for action, table, _ in seen if action == sqlite3.SQLITE_READ} == {"task_events"}


def test_a_grant_is_read_with_no_statement_but_selects(grant, conn, task_id):
    _event(conn, task_id, GOOD)
    seen = _watch(conn)

    assert grant.granted_files(conn, task_id) == frozenset({ADDED})

    conn.set_authorizer(None)
    assert {action for action, _, _ in seen} <= READ_ONLY_ACTIONS
    assert not conn.in_transaction


REFUSED_STATES = {
    "a-damaged-payload": (["not json"], json.dumps(OWNED)),
    "an-original-entry": ([_payload(FOLDER)], json.dumps(OWNED)),
    "two-different-paths": ([GOOD, _payload(FOLDER)], json.dumps(OWNED)),
    "a-damaged-list": ([GOOD], "not json"),
    "a-missing-list": ([GOOD], None),
}


@pytest.mark.parametrize(
    "payloads, raw", list(REFUSED_STATES.values()), ids=list(REFUSED_STATES)
)
def test_a_refusal_writes_nothing_and_leaves_no_transaction_open(
    grant, conn, task_id, payloads, raw
):
    for payload in payloads:
        _event(conn, task_id, payload)
    _set_owned(conn, task_id, raw)
    before = (_rows(conn), _cards(conn), conn.total_changes)
    seen = _watch(conn)

    assert _refused_text(grant, conn, task_id) == UNREADABLE

    conn.set_authorizer(None)
    assert (_rows(conn), _cards(conn), conn.total_changes) == before
    assert not conn.in_transaction
    assert {action for action, _, _ in seen} <= READ_ONLY_ACTIONS


# ---------------------------------------------------------------------------
# outside_paths, read directly
# ---------------------------------------------------------------------------

GRANTED = "tests/test_a.py"
TABLE_PATHS = [
    "a", "a/b", "a/b/c.py", "ab", "a.py", "a/", "", "b/a", ".", "./a", "A", "a b/c",
    "tests", "tests/t.py", "tests/t.py/u.py", "tëst/ü.py", "a\x00b",
]  # fmt: skip
TABLE_OWNED = [
    [], ["a"], ["a", "tests/t.py"], ["tests"], ["."], ["a", "."], ["a/b"], ["a", "a/b"],
    ["tëst"], ["a\x00"], [""], ["a/"],
]  # fmt: skip
ODD_GRANTED = {
    "multibyte": (
        "tests/tëst_ünï_测试.py",
        ["tests/tëst_ünï_测试.pyc", "tests/tëst_ünï_测试.py/x.py", "tests/test_unï_测试.py", "tests/tëst_ünï_测试.p"],
    ),
    "nul": (
        "tests/a\x00b.py",
        ["tests/a", "tests/a/x.py", "tests/a\x00", "tests/a\x00b.py/x.py", "tests/a\x00b.pyc"],
    ),
}


def test_empty_paths_owned_and_granted_give_the_expected_lists(grant):
    assert grant.outside_paths([], [FOLDER], frozenset({GRANTED})) == []
    assert grant.outside_paths(["a.py"], [], frozenset()) == ["a.py"]
    assert grant.outside_paths(["a.py"], [], frozenset({"b.py"})) == ["a.py"]
    assert grant.outside_paths(["a.py"], ["a.py"], frozenset()) == []


def test_the_order_and_the_duplicates_of_the_paths_are_kept(grant):
    paths = ["z.py", f"{FOLDER}/a.py", "z.py", "m.py", GRANTED, "m.py"]

    outside = grant.outside_paths(paths, [FOLDER, GRANTED], frozenset({GRANTED}))

    assert outside == ["z.py", "z.py", "m.py", "m.py"]


def test_a_granted_path_admits_only_itself(grant):
    below = [f"{GRANTED}/x.py", f"{GRANTED}/deep/er.py"]
    text_prefix_only = [f"{GRANTED}c", f"{GRANTED}.bak", "tests/test_a.p", "tests"]

    outside = grant.outside_paths(
        [GRANTED, *below, *text_prefix_only], [FOLDER, GRANTED], frozenset({GRANTED})
    )

    assert outside == [*below, *text_prefix_only]


def test_the_owned_folder_next_to_a_granted_file_keeps_its_prefix_meaning(grant):
    paths = [f"{FOLDER}/a.py", f"{FOLDER}/deep/b.py", FOLDER, GRANTED, f"{GRANTED}/x.py"]
    paths += [f"{FOLDER}x/c.py", "other.py"]

    outside = grant.outside_paths(paths, [FOLDER, GRANTED], frozenset({GRANTED}))

    assert outside == [f"{GRANTED}/x.py", f"{FOLDER}x/c.py", "other.py"]


def test_a_wider_owned_folder_above_the_granted_file_still_admits_what_lies_below_it(grant):
    paths = [GRANTED, f"{GRANTED}/x.py", "tests/other.py", "src/z.py"]

    outside = grant.outside_paths(paths, ["tests", GRANTED], frozenset({GRANTED}))

    assert outside == ["src/z.py"]


def test_a_whole_repository_card_still_admits_every_path(grant):
    paths = [GRANTED, f"{GRANTED}/x.py", "src/anything.py", "x"]

    assert grant.outside_paths(paths, ["."], frozenset({GRANTED})) == []


@pytest.mark.parametrize("granted, others", list(ODD_GRANTED.values()), ids=list(ODD_GRANTED))
def test_a_multibyte_or_nul_granted_path_admits_nothing_else(grant, granted, others):
    outside = grant.outside_paths([granted, *others], [FOLDER, granted], frozenset({granted}))

    assert outside == others


@pytest.mark.parametrize("granted", [frozenset(), set()], ids=["frozenset", "set"])
@pytest.mark.parametrize("owned", TABLE_OWNED, ids=[f"owned-{n}" for n in range(len(TABLE_OWNED))])
def test_without_grants_the_result_is_the_one_of_main(grant, owned, granted):
    assert grant.outside_paths(TABLE_PATHS, owned, granted) == _main_outside(TABLE_PATHS, owned)


def test_the_inputs_are_not_changed(grant):
    paths, owned, granted = [GRANTED, "x.py"], [FOLDER, GRANTED], frozenset({GRANTED})

    grant.outside_paths(paths, owned, granted)

    assert (paths, owned, granted) == ([GRANTED, "x.py"], [FOLDER, GRANTED], frozenset({GRANTED}))


# ---------------------------------------------------------------------------
# Import order
# ---------------------------------------------------------------------------


def _run_python(code: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=Path(__file__).resolve().parents[2],
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )


def test_importing_the_module_needs_neither_the_kernel_nor_the_added_test_file_module():
    proc = _run_python(
        "import sys\n"
        "sys.modules['hermes_cli.kanban_db'] = None\n"
        "sys.modules['hermes_cli.kanban_added_test_file'] = None\n"
        "import hermes_cli.kanban_owned_file_grant as g\n"
        "assert callable(g.granted_files) and callable(g.outside_paths)\n"
    )

    assert proc.returncode == 0, proc.stderr


def test_the_module_loaded_first_finds_the_kernel_when_a_function_runs():
    proc = _run_python(
        "import hermes_cli.kanban_owned_file_grant as g\n"
        "assert g.outside_paths(['a/b', 'c'], ['a'], frozenset()) == ['c']\n"
    )

    assert proc.returncode == 0, proc.stderr
