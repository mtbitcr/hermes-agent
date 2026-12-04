"""Compose, store and read the owner's rules of a card.

Real imports against a temporary HERMES_HOME and the kernel's own write path. A caller writes inside its own
``kanban_db.write_txn``; the writer takes the connection, opens and ends nothing and leaves no lock file. A write that
is cancelled afterwards (the caller rolls back) may leave its rule file: no committed event names it, so it is never
read and the next write of that number replaces it. A fault is injected only where a fact asks for a failing write or
a failing read: ``os.write`` for the staged file, ``kanban_db._write_exclusive_stage_blob`` and
``kanban_db._append_event`` for a call that raises, a trigger for the row and the event insert,
``kanban_db.read_attachment_bytes`` for a read that raises, ``Path.unlink`` for a leftover that cannot be removed, the
attachment cap, and the time zone. A full database and an interruption are real SQLite errors (a page cap, a full page, a
trigger that fills a scratch table, ``Connection.interrupt()``): a second save on a second connection runs before the
cleanup of the failed call touches the disk, and a read of the staged file that raises is injected at the open. The
template pin (``test_rule_text_is_exact_for_each_kind``) types its expected texts literally from the facts file; every
other assertion states a relationship.
"""

from __future__ import annotations

import builtins
import contextlib
import errno
import hashlib
import inspect
import io
import json
import os
import re
import shutil
import sqlite3
import threading
import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import owner_rules
from hermes_cli.owner_questions import MAX_CHOICE_LENGTH, WORDS_LIMIT, _plain_text
from hermes_cli.owner_text import check_owner_text

ADDED_AT = 1796342399  # 2026-12-03 23:59:59 UTC, the last second of its UTC date
STOP_REF = "stop_" + "0123456789abcdef" * 2
FINDING = "The loop drops the last item of the batch."
CHOICE = "Accept the limit and ship the work as it is."
WORDS = "It is rare; I accept it."
KINDS = ("limit", "repair", "stop", "scope")
MEANING = {
    "limit": "This is an accepted limit of this work: the review does not raise it again, and the handover names it as a limit.",
    "repair": "The builder makes one more repair that does exactly the correction above, nothing wider, and the review gets one more round for it.",
    "stop": "This work stops here and nothing of it is released.",
    "scope": "This work stays stopped. The owner decides the change of scope separately; this rule adds no file, permission or cost.",
}
LAST_LINE = "This rule does not add a file, a permission or a cost to this work."
TITLE = "Owner rules of this work"
ONE_CANNOT_READ = "One owner rule of this work cannot be read. The worker must stop and ask the owner."

# The exact template of facts 4 to 6 for rule 2, finding FINDING, choice CHOICE, added at ADDED_AT, typed literally.
EXPECTED_WITHOUT_WORDS = {
    "limit": (
        "Owner rule 2 of this work, added on 2026-12-03 (UTC) by Raphael from the owner's answer.\n"
        "Finding: The loop drops the last item of the batch.\n"
        "Owner's choice: Accept the limit and ship the work as it is.\n"
        "This is an accepted limit of this work: the review does not raise it again, and the handover names it as a limit.\n"
        "This rule does not add a file, a permission or a cost to this work."
    ),
    "repair": (
        "Owner rule 2 of this work, added on 2026-12-03 (UTC) by Raphael from the owner's answer.\n"
        "Finding: The loop drops the last item of the batch.\n"
        "Owner's choice: Accept the limit and ship the work as it is.\n"
        "The builder makes one more repair that does exactly the correction above, nothing wider, and the review gets one more round for it.\n"
        "This rule does not add a file, a permission or a cost to this work."
    ),
    "stop": (
        "Owner rule 2 of this work, added on 2026-12-03 (UTC) by Raphael from the owner's answer.\n"
        "Finding: The loop drops the last item of the batch.\n"
        "Owner's choice: Accept the limit and ship the work as it is.\n"
        "This work stops here and nothing of it is released.\n"
        "This rule does not add a file, a permission or a cost to this work."
    ),
    "scope": (
        "Owner rule 2 of this work, added on 2026-12-03 (UTC) by Raphael from the owner's answer.\n"
        "Finding: The loop drops the last item of the batch.\n"
        "Owner's choice: Accept the limit and ship the work as it is.\n"
        "This work stays stopped. The owner decides the change of scope separately; this rule adds no file, permission or cost.\n"
        "This rule does not add a file, a permission or a cost to this work."
    ),
}
EXPECTED_WITH_WORDS = {
    "limit": (
        "Owner rule 2 of this work, added on 2026-12-03 (UTC) by Raphael from the owner's answer.\n"
        "Finding: The loop drops the last item of the batch.\n"
        "Owner's choice: Accept the limit and ship the work as it is.\n"
        "Owner's words: \"It is rare; I accept it.\"\n"
        "This is an accepted limit of this work: the review does not raise it again, and the handover names it as a limit.\n"
        "This rule does not add a file, a permission or a cost to this work."
    ),
    "repair": (
        "Owner rule 2 of this work, added on 2026-12-03 (UTC) by Raphael from the owner's answer.\n"
        "Finding: The loop drops the last item of the batch.\n"
        "Owner's choice: Accept the limit and ship the work as it is.\n"
        "Owner's words: \"It is rare; I accept it.\"\n"
        "The builder makes one more repair that does exactly the correction above, nothing wider, and the review gets one more round for it.\n"
        "This rule does not add a file, a permission or a cost to this work."
    ),
    "stop": (
        "Owner rule 2 of this work, added on 2026-12-03 (UTC) by Raphael from the owner's answer.\n"
        "Finding: The loop drops the last item of the batch.\n"
        "Owner's choice: Accept the limit and ship the work as it is.\n"
        "Owner's words: \"It is rare; I accept it.\"\n"
        "This work stops here and nothing of it is released.\n"
        "This rule does not add a file, a permission or a cost to this work."
    ),
    "scope": (
        "Owner rule 2 of this work, added on 2026-12-03 (UTC) by Raphael from the owner's answer.\n"
        "Finding: The loop drops the last item of the batch.\n"
        "Owner's choice: Accept the limit and ship the work as it is.\n"
        "Owner's words: \"It is rare; I accept it.\"\n"
        "This work stays stopped. The owner decides the change of scope separately; this rule adds no file, permission or cost.\n"
        "This rule does not add a file, a permission or a cost to this work."
    ),
}

# Texts the platform's plain-text check for owner text refuses.
NOT_PLAIN = (
    "Mail the answer to someone@example.com when it is done.",
    "See https://example.com/page for the details.",
    "Ask Claude Opus to repair the loop.",
    "The loop is fine \U0001f680 and ready.",
    "The loop\x00drops the last item.",
    "The loop \ud800 drops the last item.",
    "Edit /etc/passwd before the next run.",
)

# A choice the platform's served-choice check refuses although the generic prose check may take it: it wraps the one
# choice line of the template, is longer than a choice may be, or carries no letter or digit.
NOT_A_SERVED_CHOICE = (
    "Accept the limit.\nShip the work as it is.",
    "Accept the limit.\r\nShip the work as it is.",
    "Accept the limit.\u2028Ship the work as it is.",
    "Accept the limit and ship the work as it is.\n",
    "\nAccept the limit and ship the work as it is.",
    ("Accept it. " * 15)[: MAX_CHOICE_LENGTH + 1],
    "?",
    "- - -",
    "…",
)

# Choices a served choice may be: written exactly as received.
SERVED_CHOICES = (
    CHOICE,
    "Behalte die Grenze — naïve café 日本語",
    ("Accept it. " * 15)[:MAX_CHOICE_LENGTH],
    "42",
    'Accept "the limit" and it\'s done.',
)

# Words exactly as an owner may send them: the module must not escape, trim or change any character.
WORDS_CASES = (
    'He said "no" and then "never".',
    "It's the owner's call, isn't it?",
    "one line with a\ttab inside and a trailing tab\t",
    "no-break\u00a0space, em\u2003space, ideographic\u3000space and zero-width\u200bspace\u00a0",
    "naïve café — 日本語 \U0001f4ac",
    "before\x00after",
    "  padded with spaces  ",
    MEANING["stop"],
    LAST_LINE,
    'a closing quotation mark at the end"',
    '"',
    "Owner's words: \"nested\"",
    "back\\slash and \\n and \\u00e9 stay as typed",
)

# Every character at which str.splitlines() ends a line: LF, CR, CRLF, VT, FF, FS, GS, RS, NEL, LS and PS.
LINE_BOUNDARIES = ("\n", "\r", "\r\n", "\x0b", "\x0c", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029")

OLDER_PREFIX = "Older owner rules of this work stay attached only: "


class _CallerFailed(Exception):
    """The caller of the writer fails after the call returned."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _finding(number: int) -> str:
    return f"Finding number {number} is a real problem of the batch loop."


def _compose(number=2, kind="limit", finding=FINDING, choice=CHOICE, words=None, added_at=ADDED_AT) -> str:
    return owner_rules.compose_owner_rule(number, kind, finding, choice, words, added_at=added_at)


def _arguments(**overrides) -> dict:
    arguments = {
        "stop_ref": STOP_REF, "kind": "limit", "finding": FINDING, "choice": CHOICE, "words": None, "now": ADDED_AT,
    }
    arguments.update(overrides)
    return arguments


def _record(conn, card, **overrides) -> dict:
    """One rule written the way a caller writes it: its own immediate write transaction, committed."""
    with kb.write_txn(conn):
        return owner_rules.record_owner_rule(conn, card, **_arguments(**overrides))


def _card(conn, title="a card") -> str:
    return kb.create_task(conn, title=title, assignee="worker")


def _payloads(conn, card, kind) -> list[dict]:
    return [
        json.loads(row["payload"])
        for row in conn.execute("SELECT payload FROM task_events WHERE task_id = ? AND kind = ? ORDER BY id", (card, kind))
    ]


def _rule_events(conn, card) -> list[dict]:
    return _payloads(conn, card, "owner_rule_added")


def _event_kinds(conn, card) -> list[str]:
    return [row["kind"] for row in conn.execute("SELECT kind FROM task_events WHERE task_id = ? ORDER BY id", (card,))]


def _stored_names(card, board=None) -> list[str]:
    directory = kb.task_attachments_dir(card, board=board)
    return sorted(os.listdir(directory)) if directory.exists() else []


def _rule_path(card, number, board=None) -> Path:
    return kb.task_attachments_dir(card, board=board) / f"owner-rule-{number}.md"


def _tree(root: Path) -> list[str]:
    """Every directory and file under *root*, relative to it: a folder made for nothing shows here."""
    return sorted(
        str((Path(directory) / name).relative_to(root))
        for directory, directories, names in os.walk(root) for name in (*directories, *names)
    )


def _state(conn, card):
    """Everything a write could leave for a card: its attachment rows, its events and its stored files."""
    rows = [
        tuple(r) for r in conn.execute(
            "SELECT id, filename, stored_path, size FROM task_attachments WHERE task_id = ? ORDER BY id", (card,),
        )
    ]
    events = [
        tuple(r) for r in conn.execute("SELECT id, kind, payload FROM task_events WHERE task_id = ? ORDER BY id", (card,))
    ]
    return rows, events, _stored_names(card)


def _assert_nothing_committed(conn, card) -> None:
    """No attachment row and no rule event for the card. A file that no row names may stand: it is no rule."""
    rows, events, _names = _state(conn, card)
    assert rows == []
    assert [e for e in events if e[1] in ("owner_rule_added", "attached")] == []


def _assert_nothing_stored(conn, card) -> None:
    """Nothing committed for the card and no file of any call: not even a folder with a leftover in it."""
    _assert_nothing_committed(conn, card)
    assert _stored_names(card) == []


_SQLITE_SIDE_FILES = ("-wal", "-shm", "-journal")


def _home_files(home: Path) -> list[str]:
    """Every file and folder under the temporary HERMES_HOME but SQLite's own side files: a file or a folder that a
    call made for nothing, a lock file among them, shows here."""
    return [name for name in _tree(home) if not name.endswith(_SQLITE_SIDE_FILES)]


def _plant_leftover(card, number, data: bytes, board=None) -> Path:
    """A file under the card's attachments that no event names, the way a cancelled save leaves it."""
    path = _rule_path(card, number, board=board)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _refusal_call(conn, card, overrides) -> tuple:
    """The card and the arguments of one entry of ``_bad_forms()``."""
    overrides = dict(overrides)
    task_id = overrides.pop("task_id", card)
    if task_id is _NOT_WORK:
        conn.execute("UPDATE tasks SET task_kind = 'other' WHERE id = ?", (card,))
        task_id = card
    return task_id, _arguments(**overrides)


@contextlib.contextmanager
def _watch_opens(monkeypatch):
    """Every file the code opens while the block runs, as (resolved path, whether it is opened to write)."""
    opened = []
    real_os_open, real_io_open = os.open, io.open

    def os_open(path, flags, *args, **kwargs):
        opened.append((os.path.realpath(path), (flags & os.O_ACCMODE) != os.O_RDONLY))
        return real_os_open(path, flags, *args, **kwargs)

    def io_open(file, mode="r", *args, **kwargs):
        if isinstance(file, (str, bytes, os.PathLike)):
            opened.append((os.path.realpath(file), any(letter in mode for letter in "wxa+")))
        return real_io_open(file, mode, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "open", os_open)
        patch.setattr(io, "open", io_open)
        patch.setattr(builtins, "open", io_open)
        yield opened


def _section(*blocks: str) -> str:
    return "\n\n".join((TITLE, *blocks))


def _cannot_read(number: int) -> str:
    return f"Owner rule {number} of this work cannot be read. The worker must stop and ask the owner."


def _older(numbers, unreadable=()) -> str:
    """The one line of the older rules: each number once, in order, an unreadable one marked."""
    return OLDER_PREFIX + ", ".join(f"{n} (cannot be read)" if n in unreadable else str(n) for n in numbers) + "."


def _displayed_numbers(section: str) -> list[int]:
    """Every rule number the section shows, in the order it shows them: no set, no sort, no deduplication."""
    shown = []
    for line in section.split("\n"):
        if line.startswith(OLDER_PREFIX):
            shown.extend(int(n) for n in re.findall(r"\d+", line[len(OLDER_PREFIX):]))
        else:
            head = re.match(r"Owner rule (\d+) of this work", line)
            if head:
                shown.append(int(head.group(1)))
    return shown


def _rule_event_id(conn, card, number) -> int:
    for row in conn.execute(
        "SELECT id, payload FROM task_events WHERE task_id = ? AND kind = 'owner_rule_added' ORDER BY id", (card,),
    ).fetchall():
        if json.loads(row["payload"])["number"] == number:
            return row["id"]
    raise AssertionError(f"no event holds rule {number}")


def _edit_rule_event(conn, card, number, remove=(), **changes) -> int:
    """Change the payload of the event that holds rule *number* (autocommit); returns the event id."""
    event_id = _rule_event_id(conn, card, number)
    payload = json.loads(conn.execute("SELECT payload FROM task_events WHERE id = ?", (event_id,)).fetchone()["payload"])
    for key in remove:
        del payload[key]
    payload.update(changes)
    conn.execute("UPDATE task_events SET payload = ? WHERE id = ?", (json.dumps(payload), event_id))
    return event_id


def _table_counts(conn) -> dict:
    tables = [
        r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )
    ]
    return {name: conn.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0] for name in tables}


def _deny_reads_of(table):
    """A sqlite authorizer under which every read of *table* raises sqlite3.DatabaseError and nothing else changes."""

    def authorizer(action, arg1, arg2, dbname, source):
        return sqlite3.SQLITE_DENY if action == sqlite3.SQLITE_READ and arg1 == table else sqlite3.SQLITE_OK

    return authorizer


_ABORT_ROW_TRIGGER = """
CREATE TRIGGER hermes_test_abort_attachment_row
BEFORE INSERT ON task_attachments
BEGIN
    SELECT RAISE(ABORT, 'simulated storage fault on the attachment row');
END
"""

_ABORT_RULE_EVENT_TRIGGER = """
CREATE TRIGGER hermes_test_abort_rule_event
BEFORE INSERT ON task_events
WHEN NEW.kind = 'owner_rule_added'
BEGIN
    SELECT RAISE(ABORT, 'simulated storage fault on the owner rule event');
END
"""

# SQLite rolls the whole transaction back by itself, as it does for some disk faults: the caller's transaction is gone.
_ROLLBACK_RULE_EVENT_TRIGGER = """
CREATE TRIGGER hermes_test_rollback_rule_event
BEFORE INSERT ON task_events
WHEN NEW.kind = 'owner_rule_added'
BEGIN
    SELECT RAISE(ROLLBACK, 'simulated storage fault that rolls the transaction back');
END
"""

_ABORT_ROW_DELETE_TRIGGER = """
CREATE TRIGGER hermes_test_abort_attachment_row_delete
BEFORE DELETE ON task_attachments
BEGIN
    SELECT RAISE(ABORT, 'simulated storage fault on the removal of the attachment row');
END
"""


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb._INITIALIZED_PATHS.clear()
    kb.init_db()
    return home


@pytest.fixture
def conn(kanban_home):
    connection = kb.connect()
    try:
        yield connection
    finally:
        connection.close()


def test_rule_text_is_exact_for_each_kind():
    for kind in KINDS:
        assert _compose(kind=kind) == EXPECTED_WITHOUT_WORDS[kind]
        assert _compose(kind=kind, words=WORDS) == EXPECTED_WITH_WORDS[kind]


def test_rule_text_passes_the_plain_text_check():
    for kind in KINDS:
        for words in (None, WORDS):
            text = _compose(kind=kind, words=words)
            assert check_owner_text(text, "planner_prose") == text
    for bad in NOT_PLAIN:
        assert check_owner_text(bad, "planner_prose") != bad, "the premise: the platform's check refuses this text"
        with pytest.raises(ValueError):
            _compose(finding=bad)
        with pytest.raises(ValueError):
            _compose(choice=bad)


def test_owner_words_are_quoted_exactly_and_never_change_the_meaning_sentence():
    for kind in KINDS:
        without = _compose(kind=kind)
        for words in WORDS_CASES:
            text = _compose(kind=kind, words=words)
            _, opening, rest = text.partition('Owner\'s words: "')
            assert opening, words
            assert rest == words + '"\n' + MEANING[kind] + "\n" + LAST_LINE
            assert text.split("\n")[:3] == without.split("\n")[:3]
            assert text.split("\n")[-2:] == without.split("\n")[-2:] == [MEANING[kind], LAST_LINE]
            assert not text.endswith("\n")


def test_record_writes_one_attachment_and_one_event_in_the_callers_transaction(kanban_home, conn):
    card = _card(conn)
    other = kb.connect()
    try:
        counts_before = _table_counts(conn)
        kinds_before = _event_kinds(conn, card)
        with kb.write_txn(conn):
            result = owner_rules.record_owner_rule(conn, card, **_arguments(words=WORDS))
            assert conn.in_transaction, "the module opened, committed and rolled back nothing of its own"
            attachments = kb.list_attachments(conn, card)
            assert [a.filename for a in attachments] == ["owner-rule-1.md"]
            assert _event_kinds(conn, card)[len(kinds_before):] == ["owner_rule_added"], "one event and no receipt"
            counts_now = _table_counts(conn)
            assert {t: counts_now[t] - counts_before[t] for t in counts_now if counts_now[t] != counts_before[t]} == {
                "task_attachments": 1, "task_events": 1,
            }
            # the caller's connection sees its pending rows; a second connection sees none of them before the commit
            assert len(_rule_events(conn, card)) == 1
            assert kb.list_attachments(other, card) == []
            assert _rule_events(other, card) == []
            assert owner_rules.owner_rules_section(other, card) == ""
        assert not conn.in_transaction

        data = _rule_path(card, 1).read_bytes()
        assert data == _compose(number=1, words=WORDS).encode("utf-8")
        attachment = attachments[0]
        assert result == {"number": 1, "attachment_id": attachment.id, "fingerprint": _sha256(data)}
        event = _rule_events(other, card)
        assert event == [
            {
                "number": 1, "stop_ref": STOP_REF, "kind": "limit",
                "attachment_id": attachment.id, "fingerprint": _sha256(data),
            }
        ]
        assert sorted(event[0]) == ["attachment_id", "fingerprint", "kind", "number", "stop_ref"]
        assert event[0]["fingerprint"] == _sha256(data)
        assert [a.id for a in kb.list_attachments(other, card)] == [attachment.id]
        # exactly one new event: the kernel's own receipt of the attachment is not written
        assert _event_kinds(other, card)[len(kinds_before):] == ["owner_rule_added"]
        assert _payloads(other, card, "attached") == []
        assert Path(attachment.stored_path) == _rule_path(card, 1).resolve()
        assert Path(attachment.stored_path).is_absolute()
        assert attachment.size == len(data)
        assert attachment.content_type == "text/markdown"
        assert attachment.uploaded_by == "raphael"
        row = other.execute(
            "SELECT filename, created_at, source_attachment_id FROM task_attachments WHERE id = ?", (attachment.id,),
        ).fetchone()
        assert tuple(row) == ("owner-rule-1.md", ADDED_AT, None), "dated by the second that dates the rule text"
        assert _stored_names(card) == ["owner-rule-1.md"]
        assert owner_rules.owner_rules_section(other, card) == _section(data.decode("utf-8"))
    finally:
        other.close()

    # the module never opens a transaction: a call outside the caller's transaction is refused and writes nothing
    bare = _card(conn, "no transaction")
    before = _state(conn, bare)
    assert not conn.in_transaction
    with pytest.raises(RuntimeError):
        owner_rules.record_owner_rule(conn, bare, **_arguments())
    assert not conn.in_transaction
    assert not conn.in_transaction
    assert _state(conn, bare) == before
    _assert_nothing_stored(conn, bare)


def test_a_failed_transaction_leaves_no_attachment_and_no_event(kanban_home, conn, monkeypatch):
    # (1) the caller raises after the call returned: the row and the event vanish with the caller's rollback. The file
    # the call staged is named by no committed event, so it may stand: it is never served and the next write replaces it
    card = _card(conn, "the caller fails")
    with pytest.raises(_CallerFailed):
        with kb.write_txn(conn):
            owner_rules.record_owner_rule(conn, card, **_arguments(finding="The first attempt is rolled back."))
            assert _stored_names(card) == ["owner-rule-1.md"], "the premise: the call did stage its file"
            raise _CallerFailed()
    _assert_nothing_committed(conn, card)
    assert owner_rules.owner_rules_section(conn, card) == ""
    # nothing of the rolled-back write stands in the way of the next one
    second = "The second attempt is committed."
    assert _record(conn, card, finding=second)["number"] == 1
    assert _stored_names(card) == ["owner-rule-1.md"]
    assert [a.filename for a in kb.list_attachments(conn, card)] == ["owner-rule-1.md"]
    assert _rule_path(card, 1).read_bytes() == _compose(number=1, finding=second).encode("utf-8")
    assert owner_rules.owner_rules_section(conn, card) == _section(_compose(number=1, finding=second))

    # (2) the staged file cannot be written: os.write fails after a successful open. The call itself raised: no row, no
    # event, no file and no folder that the call made
    card = _card(conn, "the write fails")
    listing = _home_files(kanban_home)
    expected = _compose(number=1).encode("utf-8")
    real_write = os.write

    def failing_write(fd, data):
        if bytes(data) == expected:
            real_write(fd, data[:17])
            raise OSError(errno.ENOSPC, "simulated full disk")
        return real_write(fd, data)

    with pytest.raises(OSError) as raised:
        with kb.write_txn(conn):
            with monkeypatch.context() as patch:
                patch.setattr(kb.os, "write", failing_write)
                try:
                    owner_rules.record_owner_rule(conn, card, **_arguments())
                except OSError:
                    assert conn.in_transaction, "the failed call left the caller's transaction to the caller"
                    assert _stored_names(card) == [], "no staged file is left"
                    assert _home_files(kanban_home) == listing, "no folder is left that the call made"
                    raise
    assert raised.value.errno == errno.ENOSPC
    _assert_nothing_stored(conn, card)
    assert _home_files(kanban_home) == listing
    assert owner_rules.owner_rules_section(conn, card) == ""

    # (3) the attachment row insert fails
    card = _card(conn, "the row insert fails")
    listing = _home_files(kanban_home)
    conn.execute(_ABORT_ROW_TRIGGER)
    try:
        with pytest.raises(sqlite3.DatabaseError):
            with kb.write_txn(conn):
                try:
                    owner_rules.record_owner_rule(conn, card, **_arguments())
                except sqlite3.DatabaseError:
                    assert conn.in_transaction
                    assert _stored_names(card) == [], "no staged file is left"
                    assert _home_files(kanban_home) == listing, "no folder is left that the call made"
                    raise
    finally:
        conn.execute("DROP TRIGGER hermes_test_abort_attachment_row")
    _assert_nothing_stored(conn, card)
    assert _home_files(kanban_home) == listing
    assert owner_rules.owner_rules_section(conn, card) == ""

    # (4) the event insert fails, after the attachment row was written
    card = _card(conn, "the event insert fails")
    listing = _home_files(kanban_home)
    conn.execute(_ABORT_RULE_EVENT_TRIGGER)
    try:
        with pytest.raises(sqlite3.DatabaseError):
            with kb.write_txn(conn):
                try:
                    owner_rules.record_owner_rule(conn, card, **_arguments())
                except sqlite3.DatabaseError:
                    assert conn.in_transaction
                    assert _stored_names(card) == [], "no staged file is left"
                    assert _home_files(kanban_home) == listing, "no folder is left that the call made"
                    raise
    finally:
        conn.execute("DROP TRIGGER hermes_test_abort_rule_event")
    _assert_nothing_stored(conn, card)
    assert _home_files(kanban_home) == listing
    assert owner_rules.owner_rules_section(conn, card) == ""
    # nothing of the failed writes stands in the way of the retry
    assert _record(conn, card)["number"] == 1
    assert _stored_names(card) == ["owner-rule-1.md"]
    assert _rule_path(card, 1).read_bytes() == _compose(number=1).encode("utf-8")


def test_a_caller_rollback_leaves_no_attachment_and_no_event_and_the_next_write_gets_the_number_and_the_bytes(
    kanban_home, conn,
):
    # (a) an explicit ROLLBACK, with no exception anywhere
    card = _card(conn, "explicit rollback")
    conn.execute("BEGIN IMMEDIATE")
    owner_rules.record_owner_rule(conn, card, **_arguments(finding="The cancelled save."))
    assert _stored_names(card) == ["owner-rule-1.md"], "the premise: the call did stage its file"
    conn.execute("ROLLBACK")
    _assert_nothing_committed(conn, card)
    assert owner_rules.owner_rules_section(conn, card) == ""
    # the file of the cancelled save may stand; the next write is number 1 and its file holds the new bytes
    assert _record(conn, card, finding="The saved rule.")["number"] == 1
    assert _rule_path(card, 1).read_bytes() == _compose(number=1, finding="The saved rule.").encode("utf-8")
    assert owner_rules.owner_rules_section(conn, card) == _section(_compose(number=1, finding="The saved rule."))

    # (b) two writes in one rolled-back transaction
    card = _card(conn, "two writes")
    with pytest.raises(_CallerFailed):
        with kb.write_txn(conn):
            first = owner_rules.record_owner_rule(conn, card, **_arguments(finding=_finding(1)))
            second = owner_rules.record_owner_rule(conn, card, **_arguments(finding=_finding(2)))
            assert (first["number"], second["number"]) == (1, 2)
            assert _stored_names(card) == ["owner-rule-1.md", "owner-rule-2.md"], "the premise: both files are staged"
            raise _CallerFailed()
    _assert_nothing_committed(conn, card)
    assert owner_rules.owner_rules_section(conn, card) == ""
    assert _record(conn, card, finding=_finding(3))["number"] == 1, "the rolled-back numbers were never taken"
    assert _record(conn, card, finding=_finding(4))["number"] == 2
    assert _rule_path(card, 1).read_bytes() == _compose(number=1, finding=_finding(3)).encode("utf-8")
    assert _rule_path(card, 2).read_bytes() == _compose(number=2, finding=_finding(4)).encode("utf-8")
    assert owner_rules.owner_rules_section(conn, card) == _section(
        _compose(number=1, finding=_finding(3)), _compose(number=2, finding=_finding(4)),
    )


def test_a_rolled_back_savepoint_inside_a_committed_transaction_keeps_the_committed_rule_only(kanban_home, conn):
    card = _card(conn)
    with kb.write_txn(conn):
        kept = owner_rules.record_owner_rule(conn, card, **_arguments(finding=_finding(1)))
        conn.execute("SAVEPOINT second_rule")
        owner_rules.record_owner_rule(conn, card, **_arguments(finding=_finding(2)))
        assert _stored_names(card) == ["owner-rule-1.md", "owner-rule-2.md"], "the premise: both files are staged"
        conn.execute("ROLLBACK TO second_rule")
        conn.execute("RELEASE second_rule")
    rows, events, names = _state(conn, card)
    assert [(row[0], row[1]) for row in rows] == [(kept["attachment_id"], "owner-rule-1.md")]
    assert [json.loads(event[2])["number"] for event in events if event[1] == "owner_rule_added"] == [1]
    assert [event for event in events if event[1] == "attached"] == []
    # the file of the rolled-back savepoint may stand: no committed event names it
    assert names in (["owner-rule-1.md"], ["owner-rule-1.md", "owner-rule-2.md"])
    assert _rule_path(card, 1).read_bytes() == _compose(number=1, finding=_finding(1)).encode("utf-8")
    assert owner_rules.owner_rules_section(conn, card) == _section(_compose(number=1, finding=_finding(1)))


def test_the_next_write_after_a_rolled_back_savepoint_takes_its_number_and_replaces_its_file(kanban_home, conn):
    card = _card(conn)
    with kb.write_txn(conn):
        owner_rules.record_owner_rule(conn, card, **_arguments(finding=_finding(1)))
        conn.execute("SAVEPOINT second_rule")
        owner_rules.record_owner_rule(conn, card, **_arguments(finding=_finding(2)))
        conn.execute("ROLLBACK TO second_rule")
        conn.execute("RELEASE second_rule")
        # in the same transaction: the cancelled number is free and its file is replaced
        again = owner_rules.record_owner_rule(conn, card, **_arguments(finding=_finding(3)))
        assert again["number"] == 2
    data = _rule_path(card, 2).read_bytes()
    assert data == _compose(number=2, finding=_finding(3)).encode("utf-8")
    assert again["fingerprint"] == _sha256(data)
    assert [p["number"] for p in _rule_events(conn, card)] == [1, 2]
    assert _stored_names(card) == ["owner-rule-1.md", "owner-rule-2.md"]
    assert owner_rules.owner_rules_section(conn, card) == _section(
        _compose(number=1, finding=_finding(1)), _compose(number=2, finding=_finding(3)),
    )


def test_an_error_raised_after_a_successful_commit_keeps_the_rule(kanban_home, conn):
    card = _card(conn)
    with pytest.raises(_CallerFailed):
        with kb.write_txn(conn):
            result = owner_rules.record_owner_rule(conn, card, **_arguments(words=WORDS))
        assert not conn.in_transaction, "the premise: the transaction is committed"
        raise _CallerFailed()
    text = _compose(number=1, words=WORDS)
    rows, events, names = _state(conn, card)
    assert [row[0] for row in rows] == [result["attachment_id"]]
    assert [json.loads(event[2])["number"] for event in events if event[1] == "owner_rule_added"] == [1]
    assert names == ["owner-rule-1.md"]
    assert _rule_path(card, 1).read_bytes() == text.encode("utf-8")
    assert owner_rules.owner_rules_section(conn, card) == _section(text)


@pytest.mark.parametrize("step", ["stage", "row", "event"])
def test_a_call_that_raises_leaves_nothing_after_the_caller_rolls_back(kanban_home, conn, monkeypatch, step):
    card = _card(conn, f"the {step} step fails")
    real_append_event = kb._append_event

    def failing_stage(dest_dir, safe_name, payload):
        raise OSError(errno.ENOSPC, "simulated full disk")

    def failing_append_event(connection, task_id, kind, payload=None, **kwargs):
        if kind == "owner_rule_added":
            raise sqlite3.OperationalError("simulated storage fault on the owner rule event")
        return real_append_event(connection, task_id, kind, payload, **kwargs)

    error = {"stage": OSError, "row": sqlite3.DatabaseError, "event": sqlite3.OperationalError}[step]
    with monkeypatch.context() as patch:
        if step == "stage":
            patch.setattr(kb, "_write_exclusive_stage_blob", failing_stage)
        elif step == "event":
            patch.setattr(kb, "_append_event", failing_append_event)
        else:
            conn.execute(_ABORT_ROW_TRIGGER)
        try:
            with pytest.raises(error):
                with kb.write_txn(conn):
                    try:
                        owner_rules.record_owner_rule(conn, card, **_arguments())
                    except error:
                        assert conn.in_transaction, "the failed call left the caller's transaction to the caller"
                        assert _stored_names(card) == [], "no staged file is left"
                        raise
        finally:
            if step == "row":
                conn.execute("DROP TRIGGER hermes_test_abort_attachment_row")
    _assert_nothing_stored(conn, card)
    assert owner_rules.owner_rules_section(conn, card) == ""
    assert _record(conn, card)["number"] == 1, "nothing of the failed call stands in the way of the retry"
    assert _stored_names(card) == ["owner-rule-1.md"]


@pytest.mark.parametrize("table", ["task_events", "task_attachments"])
def test_a_read_of_the_writer_that_raises_leaves_nothing_behind(kanban_home, conn, monkeypatch, table):
    # the number is read from the events and the name is checked against the attachment rows, both before anything is
    # staged: the database error is not hidden and not even the kernel's staged write is tried
    card = _card(conn, f"the read of {table} fails")
    staged = []
    real_stage = kb._write_exclusive_stage_blob

    def spy(*args, **kwargs):
        staged.append(args)
        return real_stage(*args, **kwargs)

    monkeypatch.setattr(kb, "_write_exclusive_stage_blob", spy)
    root = kb.attachments_root()
    before = (_state(conn, card), _table_counts(conn), _tree(root))
    conn.set_authorizer(_deny_reads_of(table))
    try:
        with pytest.raises(sqlite3.DatabaseError):
            with kb.write_txn(conn):
                owner_rules.record_owner_rule(conn, card, **_arguments())
    finally:
        conn.set_authorizer(None)
    assert staged == []
    assert (_state(conn, card), _table_counts(conn), _tree(root)) == before
    _assert_nothing_stored(conn, card)
    assert _record(conn, card)["number"] == 1, "nothing of the failed call stands in the way of the retry"
    assert _stored_names(card) == ["owner-rule-1.md"]


@pytest.mark.parametrize("step", ["stage", "row", "event"])
def test_a_caller_that_swallows_a_failed_call_and_commits_keeps_nothing_the_call_had_written(
    kanban_home, conn, monkeypatch, step,
):
    # the caller handles the error of the failed call and goes on: its transaction is COMMITTED. The "event" step is the
    # one the second review found: the owner_rule_added insert fails after the call inserted its attachment row.
    card = _card(conn)
    triggers = {
        "row": (_ABORT_ROW_TRIGGER, "hermes_test_abort_attachment_row"),
        "event": (_ABORT_RULE_EVENT_TRIGGER, "hermes_test_abort_rule_event"),
    }

    def failing_stage(dest_dir, safe_name, payload):
        raise OSError(errno.ENOSPC, "simulated full disk")

    with monkeypatch.context() as patch:
        if step == "stage":
            patch.setattr(kb, "_write_exclusive_stage_blob", failing_stage)
        else:
            conn.execute(triggers[step][0])
        try:
            with kb.write_txn(conn):
                with pytest.raises(OSError if step == "stage" else sqlite3.IntegrityError):
                    owner_rules.record_owner_rule(conn, card, **_arguments())
                assert conn.in_transaction, "the failed call left the caller's transaction to the caller"
                assert kb.list_attachments(conn, card) == [], "no row of the failed call is left pending"
                assert _stored_names(card) == [], "no staged file is left"
        finally:
            if step != "stage":
                conn.execute(f"DROP TRIGGER {triggers[step][1]}")
    assert not conn.in_transaction
    rows, events, names = _state(conn, card)
    assert rows == [], "no attachment row is committed"
    assert [event for event in events if event[1] == "owner_rule_added"] == []
    assert [event for event in events if event[1] == "attached"] == []
    assert names == []
    assert owner_rules.owner_rules_section(conn, card) == ""
    # the next write is number 1 and takes the name of the first rule
    assert _record(conn, card)["number"] == 1
    assert [row[1] for row in _state(conn, card)[0]] == ["owner-rule-1.md"]
    assert _stored_names(card) == ["owner-rule-1.md"]
    assert owner_rules.owner_rules_section(conn, card) == _section(_compose(number=1))


def test_the_row_that_a_failed_call_removes_is_the_one_it_inserted_and_no_ordinary_attachment(kanban_home, conn):
    card = _card(conn)
    other = _card(conn, "another card")
    for target in (card, other):
        for name in ("notes.md", "owner-rule-9.md"):
            kb.store_attachment_bytes(
                conn, target, name, b"ordinary " + name.encode(), content_type="text/markdown", uploaded_by="worker",
            )
    last_id = conn.execute("SELECT MAX(id) FROM task_attachments").fetchone()[0]
    before = (_state(conn, card), _state(conn, other), _tree(kb.attachments_root()))
    conn.execute(_ABORT_RULE_EVENT_TRIGGER)
    statements = []
    try:
        with kb.write_txn(conn):
            conn.set_trace_callback(statements.append)
            try:
                with pytest.raises(sqlite3.IntegrityError):
                    owner_rules.record_owner_rule(conn, card, **_arguments())
            finally:
                conn.set_trace_callback(None)
    finally:
        conn.execute("DROP TRIGGER hermes_test_abort_rule_event")
    assert (_state(conn, card), _state(conn, other), _tree(kb.attachments_root())) == before
    assert owner_rules.owner_rules_section(conn, card) == ""
    # the one statement that removes a row names the id of the row this call inserted, its card and its stored path;
    # the write guard is another DELETE that changes no row, which the unchanged rows above show
    removals = [
        statement.strip() for statement in statements
        if re.match(r"\s*DELETE FROM task_attachments WHERE id\b", statement, re.IGNORECASE)
    ]
    assert len(removals) == 1, statements
    named = re.fullmatch(
        r"DELETE FROM task_attachments WHERE id = (\d+) AND task_id = '([^']+)' AND stored_path = '([^']+)'", removals[0],
    )
    assert named, removals
    assert (int(named.group(1)), named.group(2), named.group(3)) == (
        last_id + 1, card, str(_rule_path(card, 1).resolve()),
    )


def test_a_call_that_fails_after_sqlite_rolled_the_transaction_back_runs_no_statement_after_the_failure(
    kanban_home, conn, monkeypatch,
):
    # SQLite has freed the write lock: the call runs no statement and touches nothing on disk, because a writer that
    # commits at once may already own the name. Its file stays as a leftover that no event names, and the next save
    # replaces it.
    card = _card(conn)
    root = str(kb.attachments_root().resolve())
    conn.execute(_ROLLBACK_RULE_EVENT_TRIGGER)
    statements, removals, calling = [], [], []

    def recording(label, original):
        def record(*args, **kwargs):
            if calling:
                removals.append(label)
            return original(*args, **kwargs)

        return record

    try:
        with _watch_opens(monkeypatch) as opened, monkeypatch.context() as patch:
            for label, owner, attribute in _REMOVALS:
                patch.setattr(owner, attribute, recording(label, getattr(owner, attribute)))
            with pytest.raises(sqlite3.IntegrityError, match="rolls the transaction back"):
                with kb.write_txn(conn):
                    conn.set_trace_callback(statements.append)
                    calling.append(card)
                    try:
                        owner_rules.record_owner_rule(conn, card, **_arguments())
                    except sqlite3.IntegrityError:
                        conn.set_trace_callback(None)
                        assert not conn.in_transaction, "the premise: SQLite rolled the caller's transaction back"
                        raise
                    finally:
                        calling.clear()
    finally:
        conn.set_trace_callback(None)
        conn.execute("DROP TRIGGER hermes_test_rollback_rule_event")
    inserts = [i for i, s in enumerate(statements) if s.lstrip().upper().startswith("INSERT INTO TASK_EVENTS")]
    assert inserts, "the premise: the trace saw the event insert that failed"
    after = [s for s in statements[inserts[-1] + 1:] if not s.lstrip().startswith("--")]
    assert after == [], "no statement of the call runs once SQLite has rolled back: it would run outside any transaction"
    assert removals == [], f"the call removed something after SQLite had freed the write lock: {removals}"
    assert [p for p, writing in opened if not writing and p.startswith(root)] == [], "the call read a file it would not remove"
    _assert_nothing_committed(conn, card)
    path = _rule_path(card, 1)
    assert _stored_names(card) == ["owner-rule-1.md"], "the file of the call stays: no event names it"
    assert path.read_bytes() == _compose(number=1).encode("utf-8")
    assert owner_rules.owner_rules_section(conn, card) == "", "a leftover is never served"
    assert _record(conn, card, finding=_finding(2))["number"] == 1, "the next save takes the number of the failed one"
    assert path.read_bytes() == _compose(number=1, finding=_finding(2)).encode("utf-8"), "and replaces the leftover"
    assert owner_rules.owner_rules_section(conn, card) == _section(_compose(number=1, finding=_finding(2)))


# A full database and an interruption are faults of SQLite itself. When the failing insert has no statement journal,
# SQLite rolls the whole transaction back by itself and frees the write lock before the code that raised can do anything,
# so a second writer may commit at once. The faults here are real: a page cap, a full page, a trigger that fills a
# scratch table, and ``Connection.interrupt()``.
_DATABASE_FULL = "database or disk is full"
_INTERRUPTED = "interrupted"

_FILL_SCRATCH_TRIGGER = """
CREATE TRIGGER hermes_test_fill_the_scratch_table
AFTER INSERT ON task_attachments
BEGIN
    INSERT INTO hermes_test_scratch VALUES (zeroblob({size}));
END
"""

_REMOVALS = (
    ("kb._unlink_staged_blob", kb, "_unlink_staged_blob"), ("Path.unlink", Path, "unlink"), ("Path.rmdir", Path, "rmdir"),
    ("os.unlink", os, "unlink"), ("os.remove", os, "remove"), ("os.rmdir", os, "rmdir"),
)


def _overflow_bytes(connection) -> int:
    """More bytes than the free pages of the database hold: to store them it needs a page that it does not have."""
    free_pages = connection.execute("PRAGMA freelist_count").fetchone()[0]
    return (free_pages + 2) * connection.execute("PRAGMA page_size").fetchone()[0]


def _stop_growth(connection) -> None:
    """Through this connection the database cannot grow: an insert that needs a new page fails with SQLite's own error."""
    connection.execute(f"PRAGMA max_page_count = {connection.execute('PRAGMA page_count').fetchone()[0]}")


def _counts(connection) -> dict:
    """The rows of every table but the scratch table of a fault."""
    return {name: rows for name, rows in _table_counts(connection).items() if name != "hermes_test_scratch"}


@contextlib.contextmanager
def _full_at_the_event_insert(connection):
    """Only the event outgrows the database: its stop reference needs more pages than are left. Yields the arguments."""
    size = _overflow_bytes(connection)
    _stop_growth(connection)
    yield {"stop_ref": "s" * size}


@contextlib.contextmanager
def _full_at_the_attachment_row_insert(connection):
    """Rows of another card fill the page that takes the next attachment row: the row itself needs a page that is not there."""
    filler = _card(connection, "filler")
    _stop_growth(connection)
    for _ in range(10_000):
        try:
            connection.execute(
                "INSERT INTO task_attachments (task_id, filename, stored_path, content_type, size, uploaded_by, created_at)"
                " VALUES (?, 'f', 'p', 't', 0, 'u', 0)", (filler,),
            )
        except sqlite3.OperationalError:
            break
    else:
        raise AssertionError("the database did not fill up")
    yield {}


@contextlib.contextmanager
def _full_in_a_trigger_of_the_attachment_row_insert(connection):
    """A trigger of the attachment row fills a scratch table with more than the database can hold.

    Here SQLite keeps the transaction open: a statement with a trigger has a statement journal, and a full database then
    rolls back only that statement. The failing call still holds the write guard when its cleanup runs.
    """
    connection.execute("CREATE TABLE hermes_test_scratch (filler BLOB)")
    connection.execute(_FILL_SCRATCH_TRIGGER.format(size=_overflow_bytes(connection)))
    _stop_growth(connection)
    yield {}


def _interrupted_at(table):
    """SQLite's own interruption of the first INSERT INTO *table*: ``Connection.interrupt()`` as that statement starts."""

    @contextlib.contextmanager
    def arm(connection):
        pending = [f"INSERT INTO {table}".upper()]

        def trace(statement):
            if pending and statement.lstrip().upper().startswith(pending[0]):
                pending.clear()
                connection.interrupt()

        connection.set_trace_callback(trace)
        try:
            yield {}
        finally:
            connection.set_trace_callback(None)

    return arm


# name -> (how it is armed, the message of the database's error, whether SQLite has rolled the transaction back itself)
_FAULT = {
    "full-at-the-event-insert": (_full_at_the_event_insert, _DATABASE_FULL, True),
    "full-at-the-attachment-row-insert": (_full_at_the_attachment_row_insert, _DATABASE_FULL, True),
    "full-in-a-trigger-of-the-attachment-row-insert": (_full_in_a_trigger_of_the_attachment_row_insert, _DATABASE_FULL, False),
    "interrupted-at-the-attachment-row-insert": (_interrupted_at("task_attachments"), _INTERRUPTED, True),
    "interrupted-at-the-event-insert": (_interrupted_at("task_events"), _INTERRUPTED, True),
}


def _second_save_after_a_fault(conn, monkeypatch, name, *, same_inputs=False, before_a_read=False):
    """The first call fails at an insert with SQLite's own error; a second save commits on a second connection before the
    cleanup of the first call touches the disk; then every outcome is checked.

    The second save runs from a one-shot hook on each removal primitive (with *before_a_read*, also on each read-only
    open): armed only once the failing statement has raised while the first call still runs, and disarmed before the
    second save runs. When the first call touches none of them, the second save runs after the first call raised.
    """
    arm, message, rolled_back = _FAULT[name]
    card = _card(conn)
    _record(conn, card, finding=_finding(1))  # rule 1 is committed, so the failed save tries number 2
    outcome = {"second": None, "standing": None, "fired": None, "calling": False, "in_transaction": None}
    with arm(conn) as fault_arguments:
        first = _arguments(finding=_finding(2), **fault_arguments)
        second = first if same_inputs else _arguments(
            kind="repair", finding=_finding(3), choice="Make one more repair of this.", words="Do it.",
            now=ADDED_AT + 86400,
        )
        before = _counts(conn)

        def second_save():
            outcome["standing"] = _stored_names(card)
            other = kb.connect()
            try:
                with kb.write_txn(other):
                    outcome["second"] = owner_rules.record_owner_rule(other, card, **second)
            finally:
                other.close()

        def run_the_second_save_first(label):
            if outcome["calling"] and outcome["fired"] is None and not conn.in_transaction:
                outcome["fired"] = label
                second_save()

        def hooked(label, original):
            def hook(*args, **kwargs):
                run_the_second_save_first(label)
                return original(*args, **kwargs)

            return hook

        real_os_open, real_io_open = os.open, io.open

        def os_open(path, flags, *args, **kwargs):
            if (flags & os.O_ACCMODE) == os.O_RDONLY:
                run_the_second_save_first("os.open for reading")
            return real_os_open(path, flags, *args, **kwargs)

        def io_open(file, mode="r", *args, **kwargs):
            if isinstance(file, (str, bytes, os.PathLike)) and not any(letter in mode for letter in "wxa+"):
                run_the_second_save_first("open for reading")
            return real_io_open(file, mode, *args, **kwargs)

        with monkeypatch.context() as patch:
            for label, owner, attribute in _REMOVALS:
                patch.setattr(owner, attribute, hooked(label, getattr(owner, attribute)))
            if before_a_read:
                patch.setattr(os, "open", os_open)
                patch.setattr(io, "open", io_open)
                patch.setattr(builtins, "open", io_open)
            with pytest.raises(sqlite3.OperationalError) as raised:
                with kb.write_txn(conn):
                    outcome["calling"] = True
                    try:
                        owner_rules.record_owner_rule(conn, card, **first)
                    except sqlite3.OperationalError:
                        outcome["in_transaction"] = conn.in_transaction
                        raise
                    finally:
                        outcome["calling"] = False
    if outcome["second"] is None:
        second_save()

    assert outcome["in_transaction"] is not rolled_back, (
        "the premise: SQLite " + ("rolled the transaction back by itself" if rolled_back else "kept the transaction open")
    )
    assert (type(raised.value), str(raised.value)) == (sqlite3.OperationalError, message), "the error of the database"
    assert outcome["standing"] == (
        ["owner-rule-1.md", "owner-rule-2.md"] if rolled_back else ["owner-rule-1.md"]
    ), "the premise: the file of the failed save stood after SQLite's rollback, and was removed by the cleanup under the guard"
    committed = outcome["second"]
    assert committed["number"] == 2, "the number that the failed save had tried to take"
    text = _compose(
        number=2, kind=second["kind"], finding=second["finding"], choice=second["choice"], words=second["words"],
        added_at=second["now"],
    )
    path = _rule_path(card, 2)
    reader = kb.connect()
    try:
        events = _rule_events(reader, card)
        assert [event["number"] for event in events] == [1, 2], "one committed event for each rule, none for the failed save"
        assert events[1]["attachment_id"] == committed["attachment_id"]
        assert (events[1]["kind"], events[1]["stop_ref"]) == (second["kind"], second["stop_ref"])
        assert events[1]["fingerprint"] == committed["fingerprint"] == _sha256(text.encode("utf-8"))
        rows = _state(reader, card)[0]
        assert [row[1] for row in rows] == ["owner-rule-1.md", "owner-rule-2.md"]
        assert rows[1] == (committed["attachment_id"], "owner-rule-2.md", str(path.resolve()), len(text.encode("utf-8")))
        assert path.exists(), "the committed rule of the second save has lost its file"
        assert path.read_bytes() == text.encode("utf-8")
        assert _sha256(path.read_bytes()) == events[1]["fingerprint"]
        assert _stored_names(card) == ["owner-rule-1.md", "owner-rule-2.md"]
        assert owner_rules.owner_rules_section(reader, card) == _section(_compose(number=1, finding=_finding(1)), text)
        after = _counts(reader)
    finally:
        reader.close()
    assert after == {
        **before, "task_events": before["task_events"] + 1, "task_attachments": before["task_attachments"] + 1,
    }, "the failed save is in no table"
    assert outcome["fired"] is None, (
        f"the cleanup of the failed save went on to touch the disk ({outcome['fired']}) after SQLite had rolled the "
        "transaction back and freed the write lock"
    )


def test_a_full_database_at_the_event_insert_keeps_the_file_of_the_rule_that_a_second_save_commits(
    kanban_home, conn, monkeypatch,
):
    _second_save_after_a_fault(conn, monkeypatch, "full-at-the-event-insert")


def test_a_full_database_at_the_attachment_row_insert_keeps_the_file_of_the_rule_that_a_second_save_commits(
    kanban_home, conn, monkeypatch,
):
    _second_save_after_a_fault(conn, monkeypatch, "full-at-the-attachment-row-insert")


def test_a_full_database_in_a_trigger_of_the_attachment_row_insert_is_cleaned_up_under_the_guard(
    kanban_home, conn, monkeypatch,
):
    # SQLite keeps the transaction open here, so no second writer can come between the failure and the cleanup
    _second_save_after_a_fault(conn, monkeypatch, "full-in-a-trigger-of-the-attachment-row-insert")


def test_an_interruption_at_the_attachment_row_insert_keeps_the_file_of_the_rule_that_a_second_save_commits(
    kanban_home, conn, monkeypatch,
):
    _second_save_after_a_fault(conn, monkeypatch, "interrupted-at-the-attachment-row-insert")


def test_an_interruption_at_the_event_insert_keeps_the_file_of_the_rule_that_a_second_save_commits(
    kanban_home, conn, monkeypatch,
):
    _second_save_after_a_fault(conn, monkeypatch, "interrupted-at-the-event-insert")


@pytest.mark.parametrize("name", list(_FAULT))
def test_a_second_save_with_the_same_inputs_keeps_its_file_whichever_insert_failed(kanban_home, conn, monkeypatch, name):
    # the file of the failed save and the file of the second save hold the same bytes: the fingerprint cannot tell them
    # apart, even when the second save comes before the first read of the cleanup
    _second_save_after_a_fault(conn, monkeypatch, name, same_inputs=True, before_a_read=True)


def _write_lock_is_held(other) -> bool:
    """Whether *other* (busy timeout 0) is refused a write transaction right now: some connection holds the write guard."""
    try:
        other.execute("BEGIN IMMEDIATE")
    except sqlite3.OperationalError as error:
        assert "locked" in str(error), error
        return True
    other.execute("ROLLBACK")
    return False


def test_a_refusal_that_leaves_the_transaction_open_is_cleaned_up_while_the_write_guard_is_held(
    kanban_home, conn, monkeypatch,
):
    # the control of the faults above: here SQLite has not rolled back, the call still holds the write guard, and its
    # cleanup removes what the call made (its file, its row, its folders) and nothing of an earlier rule
    fresh = _card(conn, "no rule yet")
    earlier = _card(conn, "one rule stored")
    _record(conn, earlier, finding=_finding(1))
    root = kb.attachments_root()
    other = kb.connect()
    other.execute("PRAGMA busy_timeout = 0")
    probes, calling = [], []

    def probing(label, original):
        def probe(*args, **kwargs):
            if calling:
                probes.append((label, _write_lock_is_held(other)))
            return original(*args, **kwargs)

        return probe

    conn.execute(_ABORT_RULE_EVENT_TRIGGER)
    try:
        with monkeypatch.context() as patch:
            for label, owner, attribute in _REMOVALS:
                patch.setattr(owner, attribute, probing(label, getattr(owner, attribute)))
            for card in (fresh, earlier):
                before = (_state(conn, card), _tree(root))
                with kb.write_txn(conn):
                    calling.append(card)
                    try:
                        with pytest.raises(sqlite3.IntegrityError, match="owner rule event"):
                            owner_rules.record_owner_rule(conn, card, **_arguments(finding=_finding(2)))
                    finally:
                        calling.clear()
                    assert conn.in_transaction, "the refusal leaves the caller's transaction open"
                    assert (_state(conn, card), _tree(root)) == before, "nothing of the call is left, pending or on disk"
    finally:
        conn.execute("DROP TRIGGER hermes_test_abort_rule_event")
        other.close()
    assert {"kb._unlink_staged_blob", "Path.rmdir"} <= {label for label, _ in probes}, probes
    assert all(held for _, held in probes), [label for label, held in probes if not held]
    # the next save takes the number the failed one tried to take; the earlier rule was never touched
    assert _record(conn, fresh)["number"] == 1
    assert _rule_path(fresh, 1).read_bytes() == _compose(number=1).encode("utf-8")
    assert _record(conn, earlier, finding=_finding(2))["number"] == 2
    assert _rule_path(earlier, 1).read_bytes() == _compose(number=1, finding=_finding(1)).encode("utf-8")
    assert owner_rules.owner_rules_section(conn, earlier) == _section(
        _compose(number=1, finding=_finding(1)), _compose(number=2, finding=_finding(2)),
    )


def test_the_cleanup_reads_the_file_it_staged_once_and_no_other_file(kanban_home, conn, monkeypatch):
    # the one read of the cleanup is the fingerprint check of the staged file; no stored rule is read by it. After
    # SQLite's own rollback it reads nothing at all (the test of the rolled back transaction above).
    fresh = _card(conn, "no rule yet")
    earlier = _card(conn, "one rule stored")
    _record(conn, earlier, finding=_finding(1))
    root = str(kb.attachments_root().resolve())
    conn.execute(_ABORT_RULE_EVENT_TRIGGER)
    try:
        with _watch_opens(monkeypatch) as opened:
            for card, number in ((fresh, 1), (earlier, 2)):
                mark = len(opened)
                with kb.write_txn(conn):
                    with pytest.raises(sqlite3.IntegrityError, match="owner rule event"):
                        owner_rules.record_owner_rule(conn, card, **_arguments(finding=_finding(2)))
                    assert conn.in_transaction, "the refusal leaves the caller's transaction open"
                reads = [path for path, writing in opened[mark:] if not writing and path.startswith(root)]
                assert reads == [str(_rule_path(card, number).resolve())], "the staged file is read once and nothing else"
    finally:
        conn.execute("DROP TRIGGER hermes_test_abort_rule_event")


@contextlib.contextmanager
def _failing_reads_of(monkeypatch, path, error, armed):
    """Every read-only open of *path* raises *error* while *armed* is not empty."""
    target = os.path.realpath(path)
    real_os_open, real_io_open = os.open, io.open

    def os_open(file, flags, *args, **kwargs):
        if armed and (flags & os.O_ACCMODE) == os.O_RDONLY and os.path.realpath(file) == target:
            raise error
        return real_os_open(file, flags, *args, **kwargs)

    def io_open(file, mode="r", *args, **kwargs):
        reading = not any(letter in mode for letter in "wxa+")
        if armed and reading and isinstance(file, (str, bytes, os.PathLike)) and os.path.realpath(file) == target:
            raise error
        return real_io_open(file, mode, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "open", os_open)
        patch.setattr(io, "open", io_open)
        patch.setattr(builtins, "open", io_open)
        yield


@pytest.mark.parametrize(
    "change",
    [
        "other-bytes", "other-bytes-of-the-same-length", "empty", "missing", "unreadable-os-error",
        "unreadable-value-error",
    ],
)
def test_the_cleanup_removes_the_staged_file_only_when_it_still_holds_the_bytes_the_call_wrote(
    kanban_home, conn, monkeypatch, change,
):
    card = _card(conn)
    path = _rule_path(card, 1)
    written = _compose(number=1).encode("utf-8")
    other_bytes = {
        "other-bytes": b"The text that another actor put at this name.",
        "other-bytes-of-the-same-length": b"x" * len(written),
        "empty": b"",
    }
    read_errors = {
        "unreadable-os-error": OSError(errno.EIO, "simulated read error"),
        "unreadable-value-error": ValueError("storage identity invalid"),
    }
    armed = []
    real_append = kb._append_event

    def change_the_file_then_fail(*args, **kwargs):
        # the file and the row of the call exist; the insert of the event then fails by the trigger
        assert path.read_bytes() == written, "the premise: the call staged its bytes"
        if change in other_bytes:
            path.write_bytes(other_bytes[change])
        elif change == "missing":
            path.unlink()
        else:
            armed.append(True)
        return real_append(*args, **kwargs)

    reads_fail = (
        _failing_reads_of(monkeypatch, path, read_errors[change], armed) if change in read_errors
        else contextlib.nullcontext()
    )
    before = _table_counts(conn)
    conn.execute(_ABORT_RULE_EVENT_TRIGGER)
    try:
        with kb.write_txn(conn):
            with reads_fail, monkeypatch.context() as patch:
                patch.setattr(kb, "_append_event", change_the_file_then_fail)
                with pytest.raises(sqlite3.IntegrityError, match="owner rule event"):
                    owner_rules.record_owner_rule(conn, card, **_arguments())
            assert conn.in_transaction
            assert kb.list_attachments(conn, card) == [], "the row of the call is removed whatever became of its file"
        # the caller went on and committed: what the cleanup did not remove would be committed too
    finally:
        conn.execute("DROP TRIGGER hermes_test_abort_rule_event")
    assert _table_counts(conn) == before
    if change == "missing":
        assert not path.exists()
    else:
        assert path.exists(), f"the cleanup removed a staged file that it could not show to be its own ({change})"
        assert path.read_bytes() == other_bytes.get(change, written)
    assert path.parent.exists() == (change != "missing"), "the folder of the call goes only when it is empty"
    assert owner_rules.owner_rules_section(conn, card) == ""
    # a file that no committed event names never blocks the next save: it is replaced
    assert _record(conn, card)["number"] == 1
    assert path.read_bytes() == written
    assert owner_rules.owner_rules_section(conn, card) == _section(_compose(number=1))


@pytest.mark.parametrize(
    "words",
    ["naïve café — 日本語 \U0001f4ac", "before\x00after", "\x00", "\U0001f680" * WORDS_LIMIT],
    ids=["multibyte", "nul-inside", "only-nul", "longest-multibyte"],
)
def test_a_failed_save_of_multibyte_or_nul_text_removes_its_file_because_the_bytes_match(kanban_home, conn, words):
    card = _card(conn)
    listing = _home_files(kanban_home)
    conn.execute(_ABORT_RULE_EVENT_TRIGGER)
    try:
        with kb.write_txn(conn):
            with pytest.raises(sqlite3.IntegrityError, match="owner rule event"):
                owner_rules.record_owner_rule(conn, card, **_arguments(words=words))
            assert conn.in_transaction
            assert kb.list_attachments(conn, card) == []
            assert _stored_names(card) == [], "the bytes at the staged path are the bytes the call wrote"
            assert _home_files(kanban_home) == listing
    finally:
        conn.execute("DROP TRIGGER hermes_test_abort_rule_event")
    _assert_nothing_stored(conn, card)
    assert _record(conn, card, words=words)["number"] == 1
    assert _rule_path(card, 1).read_bytes() == _compose(number=1, words=words).encode("utf-8")


def test_a_write_that_fails_after_a_successful_open_is_cleaned_up_without_reading_any_file(
    kanban_home, conn, monkeypatch,
):
    # the kernel function removes its own reserved file when the write or the close fails: the call has nothing staged
    # to check, so the cleanup reads no file
    card = _card(conn)
    path = _rule_path(card, 1)
    listing = _home_files(kanban_home)
    expected = _compose(number=1).encode("utf-8")
    real_write = os.write

    def failing_write(fd, data):
        if bytes(data) == expected:
            real_write(fd, data[:17])
            raise OSError(errno.ENOSPC, "simulated full disk")
        return real_write(fd, data)

    with _watch_opens(monkeypatch) as opened:
        with pytest.raises(OSError) as raised:
            with kb.write_txn(conn):
                with monkeypatch.context() as patch:
                    patch.setattr(kb.os, "write", failing_write)
                    owner_rules.record_owner_rule(conn, card, **_arguments())
    assert raised.value.errno == errno.ENOSPC, "the error of the write is the error of the call"
    target = str(path.resolve())
    assert [writing for name, writing in opened if name == target] == [True], "opened once, to write, and never read"
    _assert_nothing_stored(conn, card)
    assert _home_files(kanban_home) == listing
    assert owner_rules.owner_rules_section(conn, card) == ""
    assert _record(conn, card)["number"] == 1


def test_a_failed_removal_of_the_row_does_not_hide_the_error_of_the_call(kanban_home, conn):
    card = _card(conn)
    conn.execute(_ABORT_RULE_EVENT_TRIGGER)
    conn.execute(_ABORT_ROW_DELETE_TRIGGER)
    try:
        with pytest.raises(sqlite3.IntegrityError) as raised:
            with kb.write_txn(conn):
                try:
                    owner_rules.record_owner_rule(conn, card, **_arguments())
                except sqlite3.IntegrityError:
                    assert conn.in_transaction
                    assert _stored_names(card) == [], "the file is removed even when the row cannot be"
                    raise
    finally:
        conn.execute("DROP TRIGGER hermes_test_abort_rule_event")
        conn.execute("DROP TRIGGER hermes_test_abort_attachment_row_delete")
    assert "owner rule event" in str(raised.value), "the error of the call propagates, not the error of the removal"
    # the caller's rollback takes the row the call could not remove
    _assert_nothing_stored(conn, card)
    assert _record(conn, card)["number"] == 1


def test_an_interrupt_in_the_call_removes_the_row_and_the_file_before_it_goes_on(kanban_home, conn, monkeypatch):
    card = _card(conn)

    def interrupted(connection, task_id, kind, payload=None, **kwargs):
        raise KeyboardInterrupt()

    conn.execute("BEGIN IMMEDIATE")
    with monkeypatch.context() as patch:
        patch.setattr(kb, "_append_event", interrupted)
        with pytest.raises(KeyboardInterrupt):
            owner_rules.record_owner_rule(conn, card, **_arguments())
    assert conn.in_transaction
    assert kb.list_attachments(conn, card) == []
    assert _stored_names(card) == []
    conn.execute("COMMIT")
    _assert_nothing_stored(conn, card)
    assert _record(conn, card)["number"] == 1


def test_a_write_outside_a_transaction_is_refused_before_anything_is_checked(kanban_home, conn, monkeypatch):
    card = _card(conn)
    staged = []
    real_stage = kb._write_exclusive_stage_blob

    def spy(*args, **kwargs):
        staged.append(args)
        return real_stage(*args, **kwargs)

    monkeypatch.setattr(kb, "_write_exclusive_stage_blob", spy)
    root = kb.attachments_root()
    other = kb.connect()

    def snapshot():
        return _state(conn, card), _table_counts(conn), _tree(root), _home_files(kanban_home)

    try:
        other.execute("PRAGMA busy_timeout = 0")
        before = snapshot()
        # a good form, bad forms and an unknown card alike: the open transaction is checked first
        attempts = (
            (card, _arguments()), (card, _arguments(kind="other")), (card, _arguments(finding=None, words=5)),
            ("t_00000000", _arguments()), (None, _arguments()),
        )
        for task_id, arguments in attempts:
            with pytest.raises(RuntimeError):
                owner_rules.record_owner_rule(conn, task_id, **arguments)
            assert not conn.in_transaction, "the module opened no transaction of its own"
        assert snapshot() == before
        assert staged == [], "not even the kernel's staged write was tried"
        # no write lock was taken either: another connection begins a write transaction at once
        other.execute("BEGIN IMMEDIATE")
        other.execute("ROLLBACK")
    finally:
        other.close()


def test_rules_are_numbered_in_order_per_card(kanban_home, conn):
    first = _card(conn, "first card")
    second = _card(conn, "second card")
    results = [_record(conn, first, finding=_finding(n)) for n in (1, 2, 3)]
    assert [r["number"] for r in results] == [1, 2, 3]
    assert _stored_names(first) == ["owner-rule-1.md", "owner-rule-2.md", "owner-rule-3.md"]
    assert [p["number"] for p in _rule_events(conn, first)] == [1, 2, 3]
    assert [a.filename for a in kb.list_attachments(conn, first)] == [f"owner-rule-{n}.md" for n in (1, 2, 3)]
    for n in (1, 2, 3):
        assert _rule_path(first, n).read_bytes() == _compose(number=n, finding=_finding(n)).encode("utf-8")

    # another card starts at 1 again and does not disturb the first
    assert _record(conn, second)["number"] == 1
    assert _stored_names(second) == ["owner-rule-1.md"]
    assert [p["number"] for p in _rule_events(conn, first)] == [1, 2, 3]
    assert _record(conn, first, finding=_finding(4))["number"] == 4
    assert [p["number"] for p in _rule_events(conn, second)] == [1]

    # the section lists the rules in number order
    assert owner_rules.owner_rules_section(conn, first) == _section(
        *(_compose(number=n, finding=_finding(n)) for n in (1, 2, 3, 4))
    )
    assert owner_rules.owner_rules_section(conn, second) == _section(_compose(number=1))

    # the number comes from the index of events only. A rule whose event was removed leaves its attachment behind: the
    # name is taken, so the next write is refused as a collision and writes nothing
    card = _card(conn, "records removed")
    _record(conn, card)
    _record(conn, card)
    conn.execute("DELETE FROM task_events WHERE id = ?", (_rule_event_id(conn, card, 2),))
    assert [p["number"] for p in _rule_events(conn, card)] == [1]
    before = _state(conn, card)
    with pytest.raises(FileExistsError):
        _record(conn, card)
    assert _state(conn, card) == before
    # once the stale attachment is gone the sequence goes on from the index, with no gap
    stale = next(a.id for a in kb.list_attachments(conn, card) if a.filename == "owner-rule-2.md")
    assert kb.delete_attachment(conn, stale) is not None
    assert _record(conn, card)["number"] == 2
    # a number held by an event whose attachment was removed is never reused either: the event keeps it
    attachment_id = _rule_events(conn, card)[-1]["attachment_id"]
    assert kb.delete_attachment(conn, attachment_id) is not None
    assert not _rule_path(card, 2).exists()
    assert _record(conn, card)["number"] == 3
    assert [p["number"] for p in _rule_events(conn, card)] == [1, 2, 3]


def test_a_rule_whose_bytes_do_not_match_its_fingerprint_is_not_served(kanban_home, conn):
    card = _card(conn)
    rule = {}
    for n in (1, 2, 3):
        _record(conn, card, finding=_finding(n))
        rule[n] = _compose(number=n, finding=_finding(n))
    assert owner_rules.owner_rules_section(conn, card) == _section(rule[1], rule[2], rule[3])
    expected = _section(rule[1], _cannot_read(2), rule[3])
    path = _rule_path(card, 2)
    original = path.read_bytes()

    # (a) one byte of the stored file changes, and the size stays
    changed = original.replace(b"real problem", b"REAL problem", 1)
    assert changed != original and len(changed) == len(original)
    path.write_bytes(changed)
    section = owner_rules.owner_rules_section(conn, card)
    assert section == expected
    assert "REAL problem" not in section and rule[2] not in section
    assert _displayed_numbers(section) == [1, 2, 3]

    # (b) the stored file grows by one byte
    path.write_bytes(original + b"!")
    assert owner_rules.owner_rules_section(conn, card) == expected

    # (c) the file is intact but the fingerprint of its event differs
    path.write_bytes(original)
    assert owner_rules.owner_rules_section(conn, card) == _section(rule[1], rule[2], rule[3])
    _edit_rule_event(conn, card, 2, fingerprint=_sha256(b"the bytes of some other rule"))
    section = owner_rules.owner_rules_section(conn, card)
    assert section == expected
    assert rule[2] not in section

    # (d) the bytes match the fingerprint but are not UTF-8 text
    broken = original[:-1] + b"\xff"
    path.write_bytes(broken)
    _edit_rule_event(conn, card, 2, fingerprint=_sha256(broken))
    assert owner_rules.owner_rules_section(conn, card) == expected

    # the rule is served again once its bytes match their fingerprint again
    path.write_bytes(original)
    _edit_rule_event(conn, card, 2, fingerprint=_sha256(original))
    assert owner_rules.owner_rules_section(conn, card) == _section(rule[1], rule[2], rule[3])


def test_the_rules_section_is_bounded_and_keeps_every_rule_number(kanban_home, conn, monkeypatch):
    card = _card(conn, "many rules")
    text = {}

    def add(number):
        assert _record(conn, card, finding=_finding(number))["number"] == number
        text[number] = _compose(number=number, finding=_finding(number))

    for number in range(1, 9):
        add(number)
    # exactly 8 rules: every one is inlined and no line names older rules
    section = owner_rules.owner_rules_section(conn, card)
    assert section == _section(*(text[n] for n in range(1, 9)))
    assert _displayed_numbers(section) == list(range(1, 9))
    add(9)
    section = owner_rules.owner_rules_section(conn, card)
    assert section == _section(_older([1]), *(text[n] for n in range(2, 10)))
    assert _displayed_numbers(section) == list(range(1, 10))
    for number in range(10, 13):
        add(number)

    reads = []
    real_read = kb.read_attachment_bytes

    def counting_read(attachment, *, board=None):
        reads.append(attachment.filename)
        return real_read(attachment, board=board)

    with monkeypatch.context() as patch:
        patch.setattr(kb, "read_attachment_bytes", counting_read)
        section = owner_rules.owner_rules_section(conn, card)
    assert section == _section(_older([1, 2, 3, 4]), *(text[n] for n in range(5, 13)))
    assert [n for n in text if text[n] in section] == list(range(5, 13)), "the 8 newest, and no more"
    assert sorted(reads) == sorted(f"owner-rule-{n}.md" for n in range(1, 13)), "every rule is read and checked, once"
    assert _displayed_numbers(section) == list(range(1, 13))

    # unreadable rules among the newest do not count as inlined: the 8 newest READABLE ones are inlined
    _rule_path(card, 12).unlink()
    _edit_rule_event(conn, card, 11, fingerprint=_sha256(b"not the bytes of the rule"))
    section = owner_rules.owner_rules_section(conn, card)
    assert section == _section(
        _older([1, 2]), *(text[n] for n in range(3, 11)), _cannot_read(11), _cannot_read(12),
    )
    assert [n for n in text if text[n] in section] == list(range(3, 11))
    assert _displayed_numbers(section) == list(range(1, 13))

    # an older rule is read and checked too: the one line of the older rules names it, in its place by number, and the
    # notice that a rule cannot be read ends the section
    _rule_path(card, 1).write_bytes(b"damaged")
    section = owner_rules.owner_rules_section(conn, card)
    assert section == _section(
        _older([1, 2], unreadable=[1]), *(text[n] for n in range(3, 11)), _cannot_read(11), _cannot_read(12),
        ONE_CANNOT_READ,
    )
    assert _displayed_numbers(section) == list(range(1, 13))


def _older_numbers(section: str) -> list[int]:
    """The numbers of the one line that names the older rules, in the order it gives them; [] when there is no line."""
    lines = [line for line in section.split("\n") if line.startswith(OLDER_PREFIX)]
    assert len(lines) <= 1
    return [int(n) for n in re.findall(r"\d+", lines[0][len(OLDER_PREFIX):])] if lines else []


def test_every_rule_is_read_and_checked_on_each_read_so_older_damage_is_named(kanban_home, conn):
    card = _card(conn, "ten rules")
    text = {}
    for number in range(1, 11):
        _record(conn, card, finding=_finding(number))
        text[number] = _compose(number=number, finding=_finding(number))
    assert owner_rules.owner_rules_section(conn, card) == _section(_older([1, 2]), *(text[n] for n in range(3, 11)))

    # an older rule whose file is missing and another whose bytes were modified, with no readable rule older than the 8
    # inlined ones: each is named by its number on a line of its own, and no line of older rules is written
    _rule_path(card, 1).unlink()
    changed = text[2].encode("utf-8").replace(b"real problem", b"REAL problem", 1)
    assert changed != text[2].encode("utf-8")
    _rule_path(card, 2).write_bytes(changed)
    section = owner_rules.owner_rules_section(conn, card)
    assert section == _section(_cannot_read(1), _cannot_read(2), *(text[n] for n in range(3, 11)))
    assert _older_numbers(section) == []
    assert "REAL problem" not in section
    assert _displayed_numbers(section) == list(range(1, 11))

    # two newer rules: two readable rules are now older than the 8 inlined ones, so the one line of the older rules
    # gives the whole older run in number order, the two damaged rules marked, and the notice ends the section
    for number in (11, 12):
        _record(conn, card, finding=_finding(number))
        text[number] = _compose(number=number, finding=_finding(number))
    section = owner_rules.owner_rules_section(conn, card)
    assert section == _section(
        _older([1, 2, 3, 4], unreadable=[1, 2]), *(text[n] for n in range(5, 13)), ONE_CANNOT_READ,
    )
    assert _older_numbers(section) == [1, 2, 3, 4]
    assert [n for n in text if text[n] in section] == list(range(5, 13))
    assert _displayed_numbers(section) == list(range(1, 13))

    # an unreadable rule at the newest end is not inlined, and the 8 newest readable rules still are
    card = _card(conn, "the newest is damaged")
    text = {}
    for number in range(1, 11):
        _record(conn, card, finding=_finding(number))
        text[number] = _compose(number=number, finding=_finding(number))
    _rule_path(card, 10).unlink()
    section = owner_rules.owner_rules_section(conn, card)
    assert section == _section(_older([1]), *(text[n] for n in range(2, 10)), _cannot_read(10))
    assert text[10] not in section
    assert _displayed_numbers(section) == list(range(1, 11))


def _twelve_rules(conn, title="twelve rules"):
    """A card with 12 rules: its id, the text of each rule and the fingerprint of each."""
    card = _card(conn, title)
    text, fingerprint = {}, {}
    for number in range(1, 13):
        fingerprint[number] = _record(conn, card, finding=_finding(number))["fingerprint"]
        text[number] = _compose(number=number, finding=_finding(number))
    return card, text, fingerprint


def test_older_rules_that_cannot_be_read_stand_in_the_one_line_of_the_older_rules_in_number_order(kanban_home, conn):
    card = _card(conn, "eleven rules")
    text = {}
    for number in range(1, 12):
        _record(conn, card, finding=_finding(number))
        text[number] = _compose(number=number, finding=_finding(number))
    # rule 1: its file is missing. Rule 3: its bytes changed and the size stayed.
    _rule_path(card, 1).unlink()
    original = text[3].encode("utf-8")
    altered = original.replace(b"real problem", b"REAL problem", 1)
    assert altered != original and len(altered) == len(original)
    _rule_path(card, 3).write_bytes(altered)
    section = owner_rules.owner_rules_section(conn, card)
    assert section == "\n\n".join((
        "Owner rules of this work",
        "Older owner rules of this work stay attached only: 1 (cannot be read), 2, 3 (cannot be read).",
        *(text[n] for n in range(4, 12)),
        "One owner rule of this work cannot be read. The worker must stop and ask the owner.",
    ))
    assert "REAL problem" not in section and text[3] not in section and text[2] not in section
    assert _displayed_numbers(section) == list(range(1, 12)), "as displayed: no sort and no set"

    # the older run is read the same way when only its newest number cannot be read
    card, text, fingerprint = _twelve_rules(conn)
    _edit_rule_event(conn, card, 4, fingerprint=_sha256(b"not the bytes of rule 4"))
    section = owner_rules.owner_rules_section(conn, card)
    assert section == _section(
        _older([1, 2, 3, 4], unreadable=[4]), *(text[n] for n in range(5, 13)), ONE_CANNOT_READ,
    )
    assert _displayed_numbers(section) == list(range(1, 13))
    assert section.endswith(ONE_CANNOT_READ) and text[4] not in section

    # an unreadable rule among the inlined ones keeps its place by number: its own line, and no notice
    card, text, fingerprint = _twelve_rules(conn)
    _rule_path(card, 7).unlink()
    section = owner_rules.owner_rules_section(conn, card)
    assert section == _section(
        _older([1, 2, 3]), *(text[n] for n in (4, 5, 6)), _cannot_read(7), *(text[n] for n in range(8, 13)),
    )
    assert ONE_CANNOT_READ not in section
    assert _displayed_numbers(section) == list(range(1, 13))

    # no readable rule is older than the 8 inlined ones: no line of older rules, one line of its own for each
    card, text, fingerprint = _twelve_rules(conn)
    for number in (1, 2, 3, 4):
        _rule_path(card, number).unlink()
    section = owner_rules.owner_rules_section(conn, card)
    assert section == _section(*(_cannot_read(n) for n in (1, 2, 3, 4)), *(text[n] for n in range(5, 13)))
    assert OLDER_PREFIX not in section and ONE_CANNOT_READ not in section
    assert _displayed_numbers(section) == list(range(1, 13))

    # every rule cannot be read: a line for each, in order, and no older line
    card, text, fingerprint = _twelve_rules(conn)
    for number in range(1, 13):
        _rule_path(card, number).unlink()
    section = owner_rules.owner_rules_section(conn, card)
    assert section == _section(*(_cannot_read(n) for n in range(1, 13)))
    assert _displayed_numbers(section) == list(range(1, 13))


def test_the_numbers_rise_and_each_stands_once_whichever_one_or_two_rules_are_damaged(kanban_home, conn):
    card, text, fingerprint = _twelve_rules(conn)
    everything = list(range(1, 13))
    sets = (
        [(a,) for a in everything] + [(a, b) for a in everything for b in everything if a < b]
        + [(1, 2, 3, 4), (1, 2, 3, 4, 5), (9, 10, 11, 12), (1, 3, 5, 7, 9, 11), (2, 4, 6, 8, 10, 12), tuple(everything)]
    )
    for damaged in sets:
        for number in damaged:
            _edit_rule_event(conn, card, number, fingerprint=_sha256(b"not the bytes of rule %d" % number))
        try:
            section = owner_rules.owner_rules_section(conn, card)
        finally:
            for number in damaged:
                _edit_rule_event(conn, card, number, fingerprint=fingerprint[number])
        readable = [n for n in everything if n not in damaged]
        inlined = readable[-8:]
        assert _displayed_numbers(section) == everything, damaged
        assert [n for n in everything if text[n] in section] == inlined, damaged
        older = _older_numbers(section)
        assert older == ([n for n in everything if n < inlined[0]] if len(readable) > 8 else []), damaged
        marked = [int(n) for n in re.findall(r"(\d+) \(cannot be read\)", section)]
        assert marked == [n for n in damaged if n in older], damaged
        alone = [int(n) for n in re.findall(r"^Owner rule (\d+) of this work cannot be read\.", section, re.MULTILINE)]
        assert alone == [n for n in damaged if n not in older], damaged
        assert section.count(ONE_CANNOT_READ) == (1 if marked else 0), damaged
        assert section.endswith(ONE_CANNOT_READ) == bool(marked), damaged


def test_two_index_events_with_one_valid_number_are_one_rule_that_cannot_be_read(kanban_home, conn):
    card = _card(conn, "duplicates")
    rule = {}
    for number in (1, 2, 3):
        _record(conn, card, finding=_finding(number))
        rule[number] = _compose(number=number, finding=_finding(number))
    events = _rule_events(conn, card)
    served = _section(rule[1], rule[2], rule[3])
    assert owner_rules.owner_rules_section(conn, card) == served
    named = _section(rule[1], _cannot_read(2), rule[3])

    # a second event with the same number and the same payload
    _plant_rule_event(conn, card, json.dumps(events[1]))
    section = owner_rules.owner_rules_section(conn, card)
    assert section == named
    assert rule[2] not in section and _displayed_numbers(section) == [1, 2, 3]
    assert section.count(_cannot_read(2)) == 1

    # a third one that holds another row and another fingerprint, a fourth that holds nothing else than the number
    _plant_rule_event(conn, card, json.dumps({**events[1], "attachment_id": events[0]["attachment_id"]}))
    _plant_rule_event(conn, card, json.dumps({"number": 2}))
    section = owner_rules.owner_rules_section(conn, card)
    assert section == named
    assert section.count(_cannot_read(2)) == 1 and _displayed_numbers(section) == [1, 2, 3]

    # the same number in the older run and in the newest place of 12 rules
    card, text, fingerprint = _twelve_rules(conn)
    payloads = _rule_events(conn, card)
    _plant_rule_event(conn, card, json.dumps(payloads[0]))
    section = owner_rules.owner_rules_section(conn, card)
    assert section == _section(_older([1, 2, 3, 4], unreadable=[1]), *(text[n] for n in range(5, 13)), ONE_CANNOT_READ)
    assert text[1] not in section and _displayed_numbers(section) == list(range(1, 13))
    _plant_rule_event(conn, card, json.dumps(payloads[11]))
    section = owner_rules.owner_rules_section(conn, card)
    assert section == _section(
        _older([1, 2, 3], unreadable=[1]), *(text[n] for n in range(4, 12)), _cannot_read(12), ONE_CANNOT_READ,
    )
    assert text[12] not in section and _displayed_numbers(section) == list(range(1, 13))
    assert section.count(ONE_CANNOT_READ) == 1


def test_the_notice_that_one_rule_cannot_be_read_stands_once_at_the_end_of_the_section(kanban_home, conn):
    card, text, fingerprint = _twelve_rules(conn)
    # (a) no older rule is damaged and no entry lacks a number: no notice
    assert ONE_CANNOT_READ not in owner_rules.owner_rules_section(conn, card)
    # (b) the line of the older rules names an unreadable rule: the notice follows the last rule, once
    _rule_path(card, 1).unlink()
    section = owner_rules.owner_rules_section(conn, card)
    assert section == _section(_older([1, 2, 3, 4], unreadable=[1]), *(text[n] for n in range(5, 13)), ONE_CANNOT_READ)
    # (c) entries with no valid number as well: still one notice, the same line
    _plant_rule_event(conn, card, "not json")
    _plant_rule_event(conn, card, '{"number": 0}')
    assert owner_rules.owner_rules_section(conn, card) == section
    assert section.count(ONE_CANNOT_READ) == 1 and section.endswith(ONE_CANNOT_READ)
    # (d) only entries with no valid number: the same single notice, and the older line holds no mark
    card, text, fingerprint = _twelve_rules(conn)
    _plant_rule_event(conn, card, None)
    section = owner_rules.owner_rules_section(conn, card)
    assert section == _section(_older([1, 2, 3, 4]), *(text[n] for n in range(5, 13)), ONE_CANNOT_READ)
    # (e) a damaged rule among the inlined ones and an entry with no number: its own line, then the notice
    card, text, fingerprint = _twelve_rules(conn)
    _rule_path(card, 9).unlink()
    _plant_rule_event(conn, card, "[9]")
    section = owner_rules.owner_rules_section(conn, card)
    assert section == _section(
        _older([1, 2, 3]), *(text[n] for n in range(4, 9)), _cannot_read(9), *(text[n] for n in range(10, 13)),
        ONE_CANNOT_READ,
    )


def test_a_card_without_rules_gives_an_empty_section(kanban_home, conn):
    card = _card(conn)
    assert owner_rules.owner_rules_section(conn, card) == ""
    # other attachments and events of the card do not make a section
    kb.store_attachment_bytes(conn, card, "notes.md", b"some notes", content_type="text/markdown", uploaded_by="worker")
    assert owner_rules.owner_rules_section(conn, card) == ""
    # the index of the rules is the event: a file named like a rule without its event is not a rule of the card
    kb.store_attachment_bytes(
        conn, card, "owner-rule-1.md", _compose(number=1).encode("utf-8"),
        content_type="text/markdown", uploaded_by="worker",
    )
    assert owner_rules.owner_rules_section(conn, card) == ""
    # a card id that does not exist
    assert owner_rules.owner_rules_section(conn, "t_00000000") == ""
    assert owner_rules.owner_rules_section(conn, "") == ""


def test_two_writers_number_rules_without_a_gap(kanban_home, conn):
    card = _card(conn)
    # one after the other, each on its own connection to the same database
    second = kb.connect()
    try:
        assert _record(conn, card, finding=_finding(1))["number"] == 1
        assert _record(second, card, finding=_finding(2))["number"] == 2
        assert _record(conn, card, finding=_finding(3))["number"] == 3
    finally:
        second.close()
    assert [p["number"] for p in _rule_events(conn, card)] == [1, 2, 3]
    assert _stored_names(card) == [f"owner-rule-{n}.md" for n in (1, 2, 3)]

    # two threads racing behind a barrier, each with its own connection: no repeat and no gap, on three cards
    races = [_card(conn, f"race {i}") for i in range(3)]
    for race in races:
        barrier = threading.Barrier(2)
        outcomes = []

        def writer(label):
            connection = kb.connect()
            try:
                barrier.wait(timeout=30)
                outcomes.append((label, _record(connection, race, finding=f"The rule of the writer {label}.")))
            except BaseException as exc:
                outcomes.append((label, exc))
            finally:
                connection.close()

        threads = [threading.Thread(target=writer, args=(label,)) for label in ("a", "b")]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=120)
        assert not any(thread.is_alive() for thread in threads)
        assert all(isinstance(result, dict) for _, result in outcomes), outcomes
        assert sorted(result["number"] for _, result in outcomes) == [1, 2]
        assert [p["number"] for p in _rule_events(conn, race)] == [1, 2], "the second writer saw the first"
        assert _stored_names(race) == ["owner-rule-1.md", "owner-rule-2.md"]
        for label, result in outcomes:
            data = _rule_path(race, result["number"]).read_bytes()
            assert data == _compose(
                number=result["number"], finding=f"The rule of the writer {label}.",
            ).encode("utf-8")
            assert result["fingerprint"] == _sha256(data)


_NOT_WORK = object()


def _bad_forms():
    forms = []

    def add(label, error=ValueError, in_transaction=True, **overrides):
        forms.append(pytest.param(overrides, error, in_transaction, id=label))

    for i, kind in enumerate(("other", "", "LIMIT", " limit", None, 3, True, ["limit"], b"limit")):
        add(f"kind-{i}", kind=kind)
    for field in ("finding", "choice"):
        for i, value in enumerate(("", "   ", "\n\t ", None, 5, b"text", ["text"], *NOT_PLAIN)):
            add(f"{field}-{i}", **{field: value})
    for i, value in enumerate(NOT_A_SERVED_CHOICE):
        add(f"choice-not-served-{i}", choice=value)
    words_forms = (
        "", "x" * (WORDS_LIMIT + 1), "\U0001f680" * (WORDS_LIMIT + 1), 5, b"words", ["words"], "lone surrogate \ud800",
    )
    for i, words in enumerate(words_forms):
        add(f"words-{i}", words=words)
    for i, boundary in enumerate(LINE_BOUNDARIES):
        add(f"finding-two-lines-{i}", finding=f"The loop drops the last item.{boundary}The batch is lost.")
        add(f"words-two-lines-{i}", words=f"It is rare.{boundary}I accept it.")
    for i, stop_ref in enumerate(("", None, 5, b"stop", "stop_\ud800")):
        add(f"stop_ref-{i}", stop_ref=stop_ref)
    # a board that is no slug, is not text, or is not the board of the connection
    for i, board in enumerate((5, True, ["default"], b"default", "bad slug!", "../zeta", "zeta")):
        add(f"board-{i}", board=board)
    for i, now in enumerate((-1, True, False, 1.5, "5", [5], 253402300800)):
        add(f"now-{i}", now=now)
    add("card-unknown", task_id="t_00000000")
    add("card-empty", task_id="")
    add("card-none", task_id=None)
    add("card-not-work", task_id=_NOT_WORK)
    add("card-int", task_id=5)
    add("card-list", task_id=["t_00000000"])
    add("no-transaction", error=RuntimeError, in_transaction=False)
    return forms


@pytest.mark.parametrize("overrides, error, in_transaction", _bad_forms())
def test_any_other_form_is_refused_before_any_write(kanban_home, conn, monkeypatch, overrides, error, in_transaction):
    card = _card(conn)
    task_id, arguments = _refusal_call(conn, card, overrides)
    root = kb.attachments_root()

    def snapshot():
        return _state(conn, card), _table_counts(conn), _tree(root), _home_files(kanban_home)

    # the kernel's staged write is never even tried: a file staged and removed again would still be a change of state
    staged = []
    real_stage = kb._write_exclusive_stage_blob

    def spy(*args, **kwargs):
        staged.append(args)
        return real_stage(*args, **kwargs)

    monkeypatch.setattr(kb, "_write_exclusive_stage_blob", spy)
    before = snapshot()

    def refused():
        with pytest.raises(error):
            owner_rules.record_owner_rule(conn, task_id, **arguments)
        # nothing was staged and no row, event, file, folder or lock file was made, as seen before the caller's
        # transaction ends
        assert snapshot() == before
        assert staged == []

    if in_transaction:
        with kb.write_txn(conn):
            refused()
            assert conn.in_transaction
    else:
        refused()
        assert not conn.in_transaction
    assert snapshot() == before
    assert _stored_names(card) == []


UTC_DATES = (
    (0, "1970-01-01"),
    (86399, "1970-01-01"),
    (86400, "1970-01-02"),
    (951782400, "2000-02-29"),
    (ADDED_AT, "2026-12-03"),
    (ADDED_AT + 1, "2026-12-04"),
    (253402300799, "9999-12-31"),
)
_HEAD_LINE = re.compile(r"Owner rule 1 of this work, added on (\d{4}-\d{2}-\d{2}) \(UTC\) by Raphael from the owner's answer\.")


def _date_of(text: str) -> str:
    match = _HEAD_LINE.fullmatch(text.split("\n")[0])
    assert match, text
    return match.group(1)


def test_the_date_is_the_utc_date_of_the_second_added_at():
    for seconds, date in UTC_DATES:
        assert _date_of(_compose(number=1, added_at=seconds)) == date, seconds


@pytest.mark.linux_only
def test_the_date_does_not_follow_the_local_time_zone(monkeypatch):
    # POSIX zone names: "XXX-14" is 14 hours ahead of UTC and "XXX+12" is 12 hours behind it. For each zone one
    # second is named whose local date is not its UTC date.
    try:
        for zone, seconds_apart in (("XXX-14", ADDED_AT), ("XXX+12", ADDED_AT + 1)):
            with monkeypatch.context() as patch:
                patch.setenv("TZ", zone)
                time.tzset()
                utc_date = dict(UTC_DATES)[seconds_apart]
                assert time.strftime("%Y-%m-%d", time.localtime(seconds_apart)) != utc_date, "the premise"
                for seconds, date in UTC_DATES:
                    assert _date_of(_compose(number=1, added_at=seconds)) == date, (zone, seconds)
    finally:
        time.tzset()


def test_without_now_the_rule_is_dated_by_the_current_utc_second(kanban_home, conn, monkeypatch):
    card = _card(conn)
    with monkeypatch.context() as patch:
        patch.setattr(time, "time", lambda: ADDED_AT + 0.9)
        with kb.write_txn(conn):
            owner_rules.record_owner_rule(conn, card, stop_ref=STOP_REF, kind="stop", finding=FINDING, choice=CHOICE)
    assert _rule_path(card, 1).read_bytes() == _compose(number=1, kind="stop", added_at=ADDED_AT).encode("utf-8")
    # the row is dated by the same second as the text of the rule
    assert conn.execute("SELECT created_at FROM task_attachments WHERE task_id = ?", (card,)).fetchone()[0] == ADDED_AT


def test_words_are_limited_in_code_points_not_bytes():
    longest = "\U0001f680" * WORDS_LIMIT
    assert len(longest.encode("utf-8")) == 4 * WORDS_LIMIT
    assert longest in _compose(words=longest)
    with pytest.raises(ValueError):
        _compose(words=longest + "x")
    assert 'Owner\'s words: "x"' in _compose(words="x")


def test_the_empty_string_as_words_is_refused_and_none_means_no_words(kanban_home, conn):
    with pytest.raises(ValueError):
        _compose(words="")
    assert "Owner's words" not in _compose(words=None)
    card = _card(conn)
    with kb.write_txn(conn):
        with pytest.raises(ValueError):
            owner_rules.record_owner_rule(conn, card, **_arguments(words=""))
    _assert_nothing_stored(conn, card)
    with kb.write_txn(conn):
        owner_rules.record_owner_rule(conn, card, stop_ref=STOP_REF, kind="stop", finding=FINDING, choice=CHOICE, now=ADDED_AT)
    assert "Owner's words" not in _rule_path(card, 1).read_text(encoding="utf-8")


def test_numbers_and_times_must_be_whole_and_not_negative():
    for number in (0, -1, -100, True, False, 1.0, 2.5, "1", None, [1]):
        with pytest.raises(ValueError):
            _compose(number=number)
    for added_at in (-1, -86400, True, False, 0.0, 1.5, "0", None, [0], 253402300800):
        with pytest.raises(ValueError):
            _compose(added_at=added_at)
    assert _date_of(_compose(number=1, added_at=0)) == "1970-01-01", "the least accepted values are accepted"


def test_the_bytes_of_a_rule_never_change(kanban_home, conn):
    card = _card(conn)
    first = _record(conn, card, words=WORDS)
    path = _rule_path(card, 1)

    def snapshot():
        stat = path.stat()
        return (
            path.read_bytes(), stat.st_ino, stat.st_mtime_ns, stat.st_size,
            kb.get_attachment(conn, first["attachment_id"]), _rule_events(conn, card)[0],
        )

    before = snapshot()
    assert _sha256(before[0]) == first["fingerprint"] == before[5]["fingerprint"]
    for n in (2, 3, 4):
        _record(conn, card, finding=_finding(n))
    for _ in range(3):
        owner_rules.owner_rules_section(conn, card)
    assert snapshot() == before

    # a read that finds a damaged rule neither repairs it nor removes it
    _rule_path(card, 2).write_bytes(b"damaged by someone else")
    state = _state(conn, card)
    owner_rules.owner_rules_section(conn, card)
    assert _state(conn, card) == state
    assert _rule_path(card, 2).read_bytes() == b"damaged by someone else"


def test_the_module_has_no_scope_and_no_public_function_that_rewrites_or_removes_a_rule():
    assert not hasattr(owner_rules, "OwnerRuleScope"), "the scope, its guard object and its lock file are gone"
    public = [
        name for name, value in vars(owner_rules).items()
        if inspect.isfunction(value) and value.__module__ == owner_rules.__name__ and not name.startswith("_")
    ]
    assert {"compose_owner_rule", "record_owner_rule", "owner_rules_section"} <= set(public)
    assert [name for name in public if re.search(r"delete|remove|rewrite|replace|update|edit|clear|drop|erase", name)] == []


def test_a_missing_file_a_missing_row_and_a_foreign_row_are_named_not_served(kanban_home, conn):
    card = _card(conn)
    other = _card(conn, "another card")
    rule = {}
    for n in (1, 2, 3, 4):
        _record(conn, card, finding=_finding(n))
        _record(conn, other, finding=_finding(n))
        rule[n] = _compose(number=n, finding=_finding(n))

    def expected(broken):
        return _section(*(_cannot_read(n) if n in broken else rule[n] for n in (1, 2, 3, 4)))

    assert owner_rules.owner_rules_section(conn, card) == expected(())
    # the file of rule 1 is gone
    _rule_path(card, 1).unlink()
    assert owner_rules.owner_rules_section(conn, card) == expected({1})
    # the attachment row of rule 2 is gone, the file stays
    row_id = _rule_events(conn, card)[1]["attachment_id"]
    conn.execute("DELETE FROM task_attachments WHERE id = ?", (row_id,))
    assert _rule_path(card, 2).exists()
    assert owner_rules.owner_rules_section(conn, card) == expected({1, 2})
    # the event of rule 3 names an attachment row that never existed
    _edit_rule_event(conn, card, 3, attachment_id=10**9)
    assert owner_rules.owner_rules_section(conn, card) == expected({1, 2, 3})
    # the event of rule 4 names an intact attachment of ANOTHER card whose bytes carry the very same fingerprint
    foreign = _rule_events(conn, other)[3]
    assert foreign["fingerprint"] == _rule_events(conn, card)[3]["fingerprint"]
    _edit_rule_event(conn, card, 4, attachment_id=foreign["attachment_id"])
    assert owner_rules.owner_rules_section(conn, card) == expected({1, 2, 3, 4})
    assert _displayed_numbers(owner_rules.owner_rules_section(conn, card)) == [1, 2, 3, 4]
    # the other card is not touched by any of this
    assert owner_rules.owner_rules_section(conn, other) == _section(*(rule[n] for n in (1, 2, 3, 4)))


@pytest.mark.parametrize(
    "error",
    [OSError(errno.EIO, "simulated read error"), ValueError("storage identity invalid")],
    ids=["os-error", "value-error"],
)
def test_a_read_that_raises_is_named_not_served(kanban_home, conn, monkeypatch, error):
    card = _card(conn)
    rule = {}
    for n in (1, 2, 3):
        _record(conn, card, finding=_finding(n))
        rule[n] = _compose(number=n, finding=_finding(n))
    real_read = kb.read_attachment_bytes

    def failing_read(attachment, *, board=None):
        if attachment.filename == "owner-rule-2.md":
            raise error
        return real_read(attachment, board=board)

    monkeypatch.setattr(kb, "read_attachment_bytes", failing_read)
    section = owner_rules.owner_rules_section(conn, card)
    assert section == _section(rule[1], _cannot_read(2), rule[3])
    assert _displayed_numbers(section) == [1, 2, 3]


def test_a_database_error_is_not_hidden_by_the_reader(kanban_home, conn):
    card = _card(conn)
    _record(conn, card)
    text = _compose(number=1)
    assert owner_rules.owner_rules_section(conn, card) == _section(text)
    # the attachment row query fails
    conn.execute("ALTER TABLE task_attachments RENAME TO task_attachments_gone")
    with pytest.raises(sqlite3.OperationalError):
        owner_rules.owner_rules_section(conn, card)
    conn.execute("ALTER TABLE task_attachments_gone RENAME TO task_attachments")
    assert owner_rules.owner_rules_section(conn, card) == _section(text)
    # the index query fails: a worker must not go on with an empty section
    conn.execute("ALTER TABLE task_events RENAME TO task_events_gone")
    with pytest.raises(sqlite3.OperationalError):
        owner_rules.owner_rules_section(conn, card)


def test_multibyte_and_nul_words_round_trip_and_the_size_is_the_byte_length(kanban_home, conn):
    cases = (
        "naïve café — 日本語 \U0001f4ac",
        "before\x00after",
        "\x00",
        "\U0001f680" * WORDS_LIMIT,
        'a "quoted" word\twith a tab, a\u00a0no-break space and a\u2003wide space',
    )
    for words in cases:
        card = _card(conn)
        result = _record(conn, card, words=words)
        text = _compose(number=1, words=words)
        data = _rule_path(card, 1).read_bytes()
        assert data == text.encode("utf-8")
        assert kb.get_attachment(conn, result["attachment_id"]).size == len(data)
        assert result["fingerprint"] == _sha256(data) == _rule_events(conn, card)[0]["fingerprint"]
        section = owner_rules.owner_rules_section(conn, card)
        assert section == _section(text)
        assert words in section
        if any(ord(char) > 127 for char in words):
            assert len(data) > len(text)
        if "\x00" in words:
            assert b"\x00" in data


def test_an_index_event_with_extra_keys_is_read_and_a_damaged_one_is_named_unreadable(kanban_home, conn):
    card = _card(conn)
    rule = {}
    for n in (1, 2, 3, 4, 5):
        _record(conn, card, finding=_finding(n))
        rule[n] = _compose(number=n, finding=_finding(n))
    served = _section(*(rule[n] for n in (1, 2, 3, 4, 5)))
    event_ids = {n: _rule_event_id(conn, card, n) for n in (1, 2, 3, 4, 5)}
    good = _rule_events(conn, card)[2]

    def put(payload, number=3):
        conn.execute("UPDATE task_events SET payload = ? WHERE id = ?", (payload, event_ids[number]))

    def damaged(**changes):
        return json.dumps({**good, **changes})

    # unknown extra keys are ignored, and the keys the reader does not need may be absent
    put(damaged(unknown=[1, {"a": None}], note="x"))
    assert owner_rules.owner_rules_section(conn, card) == served
    put(json.dumps({key: good[key] for key in ("number", "attachment_id", "fingerprint")}))
    assert owner_rules.owner_rules_section(conn, card) == served

    # a missing key or a wrong type: the rule is named unreadable by its number
    named = _section(rule[1], rule[2], _cannot_read(3), rule[4], rule[5])
    for changes in (
        {"fingerprint": None}, {"fingerprint": 5}, {"fingerprint": ["x"]},
        {"attachment_id": None}, {"attachment_id": "7"}, {"attachment_id": True}, {"attachment_id": 0},
        {"attachment_id": -1}, {"attachment_id": 1.0},
        # beyond what SQLite stores: no row, and binding it must not raise
        {"attachment_id": 2**63 - 1}, {"attachment_id": 2**63}, {"attachment_id": 10**30},
    ):
        put(damaged(**changes))
        assert owner_rules.owner_rules_section(conn, card) == named, changes
        assert _displayed_numbers(owner_rules.owner_rules_section(conn, card)) == [1, 2, 3, 4, 5], changes
    for key in ("fingerprint", "attachment_id"):
        put(json.dumps({k: v for k, v in good.items() if k != key}))
        assert owner_rules.owner_rules_section(conn, card) == named, key

    # an entry without a valid number cannot be placed: one line says so, and the other rules are still served
    unplaced = _section(rule[1], rule[2], rule[4], rule[5], ONE_CANNOT_READ)
    for changes in (
        {"number": None}, {"number": "3"}, {"number": True}, {"number": 0}, {"number": -1}, {"number": 3.0},
        {"number": [3]},
    ):
        put(damaged(**changes))
        assert owner_rules.owner_rules_section(conn, card) == unplaced, changes
    put(json.dumps({k: v for k, v in good.items() if k != "number"}))
    assert owner_rules.owner_rules_section(conn, card) == unplaced
    for raw in (None, "", "not json", "[3]", '"3"', "3", "null"):
        put(raw)
        assert owner_rules.owner_rules_section(conn, card) == unplaced, raw

    # one line however many entries are damaged this way
    put(None, number=2)
    put(None, number=5)
    section = owner_rules.owner_rules_section(conn, card)
    assert section == _section(rule[1], rule[4], ONE_CANNOT_READ)
    assert section.count(ONE_CANNOT_READ) == 1

    # a card whose ONLY index entry has no valid number still gives a section: an empty one would let a worker go on
    lone = _card(conn, "one damaged entry")
    _record(conn, lone)
    conn.execute("UPDATE task_events SET payload = 'not json' WHERE id = ?", (_rule_event_id(conn, lone, 1),))
    assert owner_rules.owner_rules_section(conn, lone) == _section(ONE_CANNOT_READ)


def test_a_rule_above_the_attachment_cap_is_refused_before_any_write(kanban_home, conn, monkeypatch):
    card = _card(conn)
    size = len(_compose(number=1).encode("utf-8"))
    with monkeypatch.context() as patch:
        patch.setattr(kb, "KANBAN_ATTACHMENT_MAX_BYTES", size - 1)
        with pytest.raises(kb.AttachmentTooLarge):
            _compose(number=1)
        root = kb.attachments_root()
        before = (_state(conn, card), _tree(root))
        with kb.write_txn(conn):
            with pytest.raises(kb.AttachmentTooLarge):
                owner_rules.record_owner_rule(conn, card, **_arguments())
            assert (_state(conn, card), _tree(root)) == before
        _assert_nothing_stored(conn, card)
        assert _tree(root) == before[1], "not even a folder was made"

        # a text of exactly the cap is accepted
        patch.setattr(kb, "KANBAN_ATTACHMENT_MAX_BYTES", size)
        assert _record(conn, card)["number"] == 1

        # the cap counts bytes, not characters
        rockets = "\U0001f680" * 10
        patch.setattr(kb, "KANBAN_ATTACHMENT_MAX_BYTES", 10**6)
        text = _compose(number=2, words=rockets)
        assert len(text) < len(text.encode("utf-8"))
        patch.setattr(kb, "KANBAN_ATTACHMENT_MAX_BYTES", len(text))
        with pytest.raises(kb.AttachmentTooLarge):
            _compose(number=2, words=rockets)
        patch.setattr(kb, "KANBAN_ATTACHMENT_MAX_BYTES", len(text.encode("utf-8")))
        assert _compose(number=2, words=rockets) == text


def _plant_rule_event(conn, card, payload) -> None:
    """An index event written behind the module's back, with *payload* as its raw payload column."""
    conn.execute(
        "INSERT INTO task_events (task_id, run_id, kind, payload, created_at) VALUES (?, NULL, ?, ?, ?)",
        (card, "owner_rule_added", payload, ADDED_AT),
    )


# Raw payloads of an index event that holds no valid rule number (a whole number of at least 1, no flag).
NO_VALID_NUMBER = (
    None, "", "not json", "[9]", "null", "{}", '{"number": null}', '{"number": 0}', '{"number": -4}',
    '{"number": true}', '{"number": false}', '{"number": "9"}', '{"number": 9.0}', '{"number": [9]}',
)


def test_the_number_comes_from_the_valid_index_events_of_the_card_only(kanban_home, conn):
    card = _card(conn)
    other = _card(conn, "another card")
    for payload in NO_VALID_NUMBER:
        _plant_rule_event(conn, card, payload)
    # an entry without a valid number holds no number: the first rule is number 1
    assert _record(conn, card)["number"] == 1
    # an event of another kind never counts, whatever its payload says
    conn.execute(
        "INSERT INTO task_events (task_id, run_id, kind, payload, created_at) VALUES (?, NULL, 'commented', ?, ?)",
        (card, json.dumps({"number": 50}), ADDED_AT),
    )
    assert _record(conn, card, finding=_finding(2))["number"] == 2
    # the highest valid number of the index decides, and it is the card's own: the next number is one more than it
    _plant_rule_event(conn, card, json.dumps({"number": 7}))
    assert _record(conn, card, finding=_finding(8))["number"] == 8
    assert _rule_path(card, 8).read_bytes() == _compose(number=8, finding=_finding(8)).encode("utf-8")
    assert _record(conn, other)["number"] == 1


def test_an_ordinary_attachment_with_the_name_of_a_rule_is_a_collision_and_never_a_number(kanban_home, conn):
    card = _card(conn)
    other = _card(conn, "another card")
    ordinary = b"an ordinary attachment of the card that only has the name of a rule"
    attachment_id = kb.store_attachment_bytes(
        conn, card, "owner-rule-1.md", ordinary, content_type="text/plain", uploaded_by="worker",
    )
    kb.store_attachment_bytes(conn, other, "owner-rule-1.md", ordinary, content_type="text/plain", uploaded_by="worker")
    path = _rule_path(card, 1)

    def attachment():
        stat = path.stat()
        return path.read_bytes(), stat.st_ino, stat.st_mtime_ns, kb.get_attachment(conn, attachment_id)

    kept = attachment()
    state = _state(conn, card)
    root = kb.attachments_root()
    tree = _tree(root)
    home = _home_files(kanban_home)
    # with no rule event there is no rule: the section is empty although a file has the name of a rule
    assert _rule_events(conn, card) == []
    assert owner_rules.owner_rules_section(conn, card) == ""

    for _ in range(2):
        with pytest.raises(FileExistsError) as refused:
            _record(conn, card)
        message = str(refused.value)
        # a plain message: one argument, no error number, no path of the machine
        assert refused.value.args == (message,)
        assert refused.value.filename is None
        assert "owner-rule-1.md" in message
        assert os.sep not in message and str(root) not in message
        assert _state(conn, card) == state
        assert _tree(root) == tree, "no second file, no folder"
        assert _home_files(kanban_home) == home, "no lock file"
        assert attachment() == kept, "the ordinary attachment is not removed, replaced or touched"
        assert _rule_events(conn, card) == []
        assert owner_rules.owner_rules_section(conn, card) == ""

    # the name was never taken for a number: with the ordinary attachment gone, the first rule is number 1
    kb.delete_attachment(conn, attachment_id)
    assert _stored_names(card) == []
    assert _record(conn, card)["number"] == 1
    assert _rule_path(card, 1).read_bytes() == _compose(number=1).encode("utf-8")
    assert owner_rules.owner_rules_section(conn, card) == _section(_compose(number=1))
    # the name is taken per card: a card with no such attachment is not blocked by the attachment of another card
    clean = _card(conn, "a clean card")
    assert _record(conn, clean)["number"] == 1


def test_a_file_with_the_name_of_a_rule_and_no_row_is_a_leftover_that_the_next_write_replaces(kanban_home, conn):
    card = _card(conn)
    stray = _plant_leftover(card, 1, b"a file of somebody else that no attachment row holds")
    # no committed event names it: it is never served
    assert owner_rules.owner_rules_section(conn, card) == ""
    result = _record(conn, card)
    data = stray.read_bytes()
    assert result["number"] == 1
    assert data == _compose(number=1).encode("utf-8"), "the new bytes, and not a byte of the leftover"
    assert result["fingerprint"] == _sha256(data)
    assert [(row[1], row[2]) for row in _state(conn, card)[0]] == [("owner-rule-1.md", str(stray.resolve()))]
    assert _stored_names(card) == ["owner-rule-1.md"]
    assert owner_rules.owner_rules_section(conn, card) == _section(_compose(number=1))


def test_a_collision_does_not_advance_the_sequence(kanban_home, conn):
    card = _card(conn)
    _record(conn, card, finding=_finding(1))
    _record(conn, card, finding=_finding(2))
    ordinary_id = kb.store_attachment_bytes(
        conn, card, "owner-rule-3.md", b"ordinary", content_type="text/plain", uploaded_by="worker",
    )
    state = _state(conn, card)
    for _ in range(2):
        with pytest.raises(FileExistsError):
            _record(conn, card, finding=_finding(3))
        assert _state(conn, card) == state
    assert [p["number"] for p in _rule_events(conn, card)] == [1, 2]
    kb.delete_attachment(conn, ordinary_id)
    assert _record(conn, card, finding=_finding(3))["number"] == 3
    assert [p["number"] for p in _rule_events(conn, card)] == [1, 2, 3]
    assert owner_rules.owner_rules_section(conn, card) == _section(
        *(_compose(number=n, finding=_finding(n)) for n in (1, 2, 3))
    )


# What a cancelled save may leave at the name of a rule: nothing that any committed event names.
LEFTOVERS = {
    "zero bytes": b"",
    "multibyte and NUL": "Règle à gauche — “d'accord” \U0001f680".encode("utf-8") + b"\x00\x00 NUL \x00",
    "not text": b"\xff\xfe\x00\x01\x80",
    "longer than any new rule": b"an old save that was cancelled. " * 400,
    "the bytes of the new rule": _compose(number=1).encode("utf-8"),
}


@pytest.mark.parametrize("how", ["explicit rollback", "an error after the call returned"])
def test_a_cancelled_save_never_blocks_and_never_changes_the_next_rule(kanban_home, conn, how):
    card = _card(conn)
    cancelled = _arguments(kind="repair", finding="The cancelled save.", words=WORDS)
    if how == "explicit rollback":
        conn.execute("BEGIN IMMEDIATE")
        owner_rules.record_owner_rule(conn, card, **cancelled)
        conn.execute("ROLLBACK")
    else:
        with pytest.raises(_CallerFailed):
            with kb.write_txn(conn):
                owner_rules.record_owner_rule(conn, card, **cancelled)
                raise _CallerFailed()
    # nothing is committed and nothing is served; a file of the cancelled save may stand
    _assert_nothing_committed(conn, card)
    assert owner_rules.owner_rules_section(conn, card) == ""
    # the next write of the card is number 1 and its file holds exactly its own text
    result = _record(conn, card, finding="The saved rule.")
    text = _compose(number=1, finding="The saved rule.")
    data = _rule_path(card, 1).read_bytes()
    assert data == text.encode("utf-8")
    assert result["number"] == 1 and result["fingerprint"] == _sha256(data)
    assert [p["fingerprint"] for p in _rule_events(conn, card)] == [_sha256(data)]
    assert [(a.filename, a.size) for a in kb.list_attachments(conn, card)] == [("owner-rule-1.md", len(data))]
    assert _stored_names(card) == ["owner-rule-1.md"]
    assert owner_rules.owner_rules_section(conn, card) == _section(text)


@pytest.mark.parametrize("leftover", list(LEFTOVERS.values()), ids=list(LEFTOVERS))
def test_a_leftover_of_any_shape_is_never_served_and_the_next_write_replaces_it(kanban_home, conn, leftover):
    card = _card(conn)
    path = _plant_leftover(card, 1, leftover)
    assert owner_rules.owner_rules_section(conn, card) == ""
    result = _record(conn, card)
    text = _compose(number=1)
    data = path.read_bytes()
    assert data == text.encode("utf-8"), "the new bytes, and not a byte of the leftover, not even a tail"
    assert result["number"] == 1 and result["fingerprint"] == _sha256(data)
    assert [(a.filename, a.size) for a in kb.list_attachments(conn, card)] == [("owner-rule-1.md", len(data))]
    assert _stored_names(card) == ["owner-rule-1.md"]
    assert owner_rules.owner_rules_section(conn, card) == _section(text)


def test_a_second_connection_writes_the_same_card_at_once_after_the_first_was_cancelled(kanban_home, conn):
    card = _card(conn)
    other = kb.connect()
    try:
        other.execute("PRAGMA busy_timeout = 0")  # nothing of the first writer may make the second one wait
        conn.execute("BEGIN IMMEDIATE")
        owner_rules.record_owner_rule(conn, card, **_arguments(finding="Writer A is cancelled."))
        assert _stored_names(card) == ["owner-rule-1.md"], "the premise: the call of A staged its file"
        conn.execute("ROLLBACK")
        written = _record(other, card, finding="Writer B is committed.")
        text = _compose(number=1, finding="Writer B is committed.")
        data = _rule_path(card, 1).read_bytes()
        assert written["number"] == 1
        assert data == text.encode("utf-8") and written["fingerprint"] == _sha256(data)
        # read through the connection of A: B's rule and no other
        assert owner_rules.owner_rules_section(conn, card) == _section(text)
        assert [p["number"] for p in _rule_events(conn, card)] == [1]
        assert [a.filename for a in kb.list_attachments(conn, card)] == ["owner-rule-1.md"]
    finally:
        other.close()


def test_a_file_that_no_committed_event_names_is_never_read_and_never_served(kanban_home, conn, monkeypatch):
    bare = _card(conn, "no rule")
    ruled = _card(conn, "two rules")
    for n in (1, 2):
        _record(conn, ruled, finding=_finding(n))
    served = owner_rules.owner_rules_section(conn, ruled)
    assert served == _section(_compose(number=1, finding=_finding(1)), _compose(number=2, finding=_finding(2)))
    # owner-rule-1.md on a card that has no rule, owner-rule-9.md on a card whose committed rules are 1 and 2
    lone = _plant_leftover(bare, 1, b"Owner rule 1 of this work. Nobody has recorded it.\n")
    nine = _plant_leftover(ruled, 9, b"Owner rule 9 of this work. Nobody has recorded it.\n")
    with _watch_opens(monkeypatch) as opened:
        assert owner_rules.owner_rules_section(conn, bare) == ""
        assert owner_rules.owner_rules_section(conn, ruled) == served
    touched = {path for path, _writing in opened}
    assert {os.path.realpath(_rule_path(ruled, n)) for n in (1, 2)} <= touched, "the premise: the reader opens what events name"
    assert os.path.realpath(lone) not in touched and os.path.realpath(nine) not in touched, "never read"
    assert "Nobody has recorded it" not in served

    # the writer does not read them either, does not wait for them, and touches only the file of its own number
    with _watch_opens(monkeypatch) as opened:
        assert _record(conn, bare)["number"] == 1
        assert _record(conn, ruled, finding=_finding(3))["number"] == 3
    reads = {path for path, writing in opened if not writing}
    assert os.path.realpath(lone) not in reads and os.path.realpath(nine) not in reads
    assert lone.read_bytes() == _compose(number=1).encode("utf-8"), "the number of the card is 1: the leftover is replaced"
    assert nine.read_bytes() == b"Owner rule 9 of this work. Nobody has recorded it.\n", "no write of the card touches it"
    assert owner_rules.owner_rules_section(conn, ruled) == _section(
        *(_compose(number=n, finding=_finding(n)) for n in (1, 2, 3))
    )


def test_the_writer_replaces_a_leftover_only_while_it_holds_the_write_guard(kanban_home, conn):
    card = _card(conn)
    leftover = _plant_leftover(card, 1, b"a cancelled save\n")
    holder = kb.connect()
    try:
        conn.execute("PRAGMA busy_timeout = 0")
        holder.execute("BEGIN IMMEDIATE")  # another writer holds the write guard of the store
        conn.execute("BEGIN")  # a deferred transaction of the caller: the call has to take the guard itself
        stat = leftover.stat()
        before = (_home_files(kanban_home), _state(conn, card), stat.st_ino, stat.st_mtime_ns)
        with pytest.raises(sqlite3.OperationalError, match="database is locked"):
            owner_rules.record_owner_rule(conn, card, **_arguments())
        assert conn.in_transaction, "the call ended nothing of the caller's transaction"
        conn.execute("ROLLBACK")
        stat = leftover.stat()
        assert leftover.read_bytes() == b"a cancelled save\n", "the leftover is untouched, byte for byte"
        assert (_home_files(kanban_home), _state(conn, card), stat.st_ino, stat.st_mtime_ns) == before, (
            "no new file and no new folder"
        )
        holder.execute("ROLLBACK")
        # the guard is free: the same call in an immediate write transaction replaces the leftover
        assert _record(conn, card)["number"] == 1
        assert leftover.read_bytes() == _compose(number=1).encode("utf-8")
    finally:
        holder.close()


def test_the_call_holds_the_write_guard_when_it_reaches_the_staged_write(kanban_home, conn, monkeypatch):
    card = _card(conn)
    other = kb.connect()

    def failing_stage(dest_dir, safe_name, payload):
        raise OSError(errno.ENOSPC, "simulated full disk")

    try:
        other.execute("PRAGMA busy_timeout = 0")
        monkeypatch.setattr(kb, "_write_exclusive_stage_blob", failing_stage)
        conn.execute("BEGIN")  # a deferred transaction of the caller: it holds no write lock yet
        with pytest.raises(OSError):
            owner_rules.record_owner_rule(conn, card, **_arguments())
        assert conn.in_transaction
        # the call got as far as the staged write, so by then it held the write guard: no other writer can have it
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            other.execute("BEGIN IMMEDIATE")
        conn.execute("ROLLBACK")
        other.execute("BEGIN IMMEDIATE")
        other.execute("ROLLBACK")
    finally:
        other.close()


def _make_folder(path: Path) -> None:
    path.mkdir()
    (path / "inside.txt").write_bytes(b"inside")


def _make_symlink_to_a_file(path: Path) -> None:
    target = path.parent / "elsewhere.txt"
    target.write_bytes(b"the target of the link")
    path.symlink_to(target)


def _make_dangling_symlink(path: Path) -> None:
    path.symlink_to(path.parent / "missing-target.txt")


def _make_named_pipe(path: Path) -> None:
    os.mkfifo(path)


OBSTACLES = {
    "folder": _make_folder,
    "symlink to a file": _make_symlink_to_a_file,
    "dangling symlink": _make_dangling_symlink,
    "named pipe": _make_named_pipe,
}


def _identity(path: Path) -> tuple:
    """What a path is, without opening it: its kind, its inode, where a link points and what a folder holds."""
    stat = os.lstat(path)
    link = os.readlink(path) if path.is_symlink() else None
    inside = sorted(os.listdir(path)) if path.is_dir() and not path.is_symlink() else None
    return stat.st_mode & 0o170000, stat.st_ino, link, inside


@pytest.mark.parametrize("make", list(OBSTACLES.values()), ids=list(OBSTACLES))
def test_what_is_not_a_plain_file_at_the_name_of_a_rule_is_a_collision_and_is_not_touched(kanban_home, conn, make):
    card = _card(conn)
    directory = kb.task_attachments_dir(card)
    directory.mkdir(parents=True)
    path = directory / "owner-rule-1.md"
    make(path)

    def snapshot():
        files = {name: (directory / name).read_bytes() for name in os.listdir(directory) if (directory / name).is_file()}
        return _identity(path), files, _state(conn, card), _home_files(kanban_home)

    before = snapshot()
    for _ in range(2):
        with pytest.raises(FileExistsError) as refused:
            _record(conn, card)
        message = str(refused.value)
        assert refused.value.args == (message,) and refused.value.filename is None, "a plain message"
        assert "owner-rule-1.md" in message and os.sep not in message and str(kanban_home) not in message
        assert snapshot() == before, "nothing touched: no numbered copy, no folder, no row, no event"
    _assert_nothing_committed(conn, card)
    assert owner_rules.owner_rules_section(conn, card) == ""
    # the sequence did not advance: with the obstacle gone, the first rule is number 1
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink()
    assert _record(conn, card)["number"] == 1
    assert path.read_bytes() == _compose(number=1).encode("utf-8")


@pytest.mark.parametrize("holder", ["another card", "the same card under another name"])
def test_a_file_that_a_row_names_is_not_a_leftover_and_is_not_replaced(kanban_home, conn, holder):
    card = _card(conn)
    other = _card(conn, "another card")
    path = _plant_leftover(card, 1, b"the stored file of an attachment")
    conn.execute(
        "INSERT INTO task_attachments (task_id, filename, stored_path, content_type, size, uploaded_by, created_at,"
        " source_attachment_id) VALUES (?, ?, ?, 'text/plain', 32, 'worker', ?, NULL)",
        (other if holder == "another card" else card, "notes.md", str(path.resolve()), ADDED_AT),
    )
    stat = path.stat()
    before = (path.read_bytes(), stat.st_ino, stat.st_mtime_ns, _state(conn, card), _home_files(kanban_home))
    with pytest.raises(FileExistsError):
        _record(conn, card)
    stat = path.stat()
    assert (path.read_bytes(), stat.st_ino, stat.st_mtime_ns, _state(conn, card), _home_files(kanban_home)) == before
    assert _rule_events(conn, card) == []
    # once no row names the file, it is a leftover again and the next write replaces it
    conn.execute("DELETE FROM task_attachments WHERE filename = 'notes.md'")
    assert _record(conn, card)["number"] == 1
    assert path.read_bytes() == _compose(number=1).encode("utf-8")


def test_a_leftover_that_cannot_be_removed_raises_its_error_and_changes_nothing(kanban_home, conn, monkeypatch):
    card = _card(conn)
    leftover = _plant_leftover(card, 1, b"a cancelled save\n")
    stat = leftover.stat()
    before = (_state(conn, card), _home_files(kanban_home), leftover.read_bytes(), stat.st_ino, stat.st_mtime_ns)
    real_unlink = Path.unlink

    def refusing_unlink(self, missing_ok=False):
        if os.path.realpath(self) == os.path.realpath(leftover):
            raise PermissionError(errno.EACCES, "simulated: the file cannot be removed")
        return real_unlink(self, missing_ok=missing_ok)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", refusing_unlink)
        with kb.write_txn(conn):
            with pytest.raises(PermissionError) as raised:
                owner_rules.record_owner_rule(conn, card, **_arguments())
            assert conn.in_transaction
    assert raised.value.errno == errno.EACCES, "the error of the removal, and no other"
    stat = leftover.stat()
    assert (_state(conn, card), _home_files(kanban_home), leftover.read_bytes(), stat.st_ino, stat.st_mtime_ns) == before
    _assert_nothing_committed(conn, card)
    assert owner_rules.owner_rules_section(conn, card) == ""
    # the fault is gone: the next write replaces the leftover
    assert _record(conn, card)["number"] == 1
    assert leftover.read_bytes() == _compose(number=1).encode("utf-8")


def test_a_leftover_that_a_failed_call_replaced_is_not_restored(kanban_home, conn):
    card = _card(conn)
    leftover = _plant_leftover(card, 1, b"a cancelled save\n")
    conn.execute(_ABORT_RULE_EVENT_TRIGGER)
    try:
        with kb.write_txn(conn):
            with pytest.raises(sqlite3.IntegrityError):
                owner_rules.record_owner_rule(conn, card, **_arguments())
    finally:
        conn.execute("DROP TRIGGER hermes_test_abort_rule_event")
    assert not leftover.exists(), "no committed event named it: it is not kept for the sake of a call that failed"
    _assert_nothing_stored(conn, card)
    assert _record(conn, card)["number"] == 1
    assert leftover.read_bytes() == _compose(number=1).encode("utf-8")


def test_a_file_that_appears_between_the_name_check_and_the_staged_write_is_a_collision(kanban_home, conn, monkeypatch):
    card = _card(conn)
    racer = _rule_path(card, 1)
    real_stage = kb._write_exclusive_stage_blob

    def racing_stage(dest_dir, safe_name, payload):
        racer.write_bytes(b"created by somebody else after the check")
        return real_stage(dest_dir, safe_name, payload)

    with monkeypatch.context() as patch:
        patch.setattr(kb, "_write_exclusive_stage_blob", racing_stage)
        with kb.write_txn(conn):
            with pytest.raises(FileExistsError):
                owner_rules.record_owner_rule(conn, card, **_arguments())
            assert conn.in_transaction
            assert kb.list_attachments(conn, card) == []
    assert racer.read_bytes() == b"created by somebody else after the check", "the file of the other writer is untouched"
    assert _stored_names(card) == ["owner-rule-1.md"], "the numbered copy the kernel made for the call is gone again"
    _assert_nothing_committed(conn, card)
    # the sequence did not advance: with the other file gone, the first rule is number 1
    racer.unlink()
    assert _record(conn, card)["number"] == 1


@pytest.mark.parametrize("before", ["no folder yet", "the folder exists", "somebody adds a file to the new folder"])
def test_a_failed_write_removes_the_folders_it_made_and_only_those(kanban_home, conn, monkeypatch, before):
    card = _card(conn)
    directory = kb.task_attachments_dir(card)
    if before == "the folder exists":
        directory.mkdir(parents=True)
    assert directory.exists() == (before == "the folder exists"), "the premise"
    listing = _home_files(kanban_home)
    expected = _compose(number=1).encode("utf-8")
    real_write = os.write

    def failing_write(fd, data):
        if bytes(data) == expected:
            real_write(fd, data[:17])
            if before == "somebody adds a file to the new folder":
                (directory / "somebody.txt").write_bytes(b"not ours")
            raise OSError(errno.ENOSPC, "simulated full disk")
        return real_write(fd, data)

    with pytest.raises(OSError) as raised:
        with kb.write_txn(conn):
            with monkeypatch.context() as patch:
                patch.setattr(kb.os, "write", failing_write)
                owner_rules.record_owner_rule(conn, card, **_arguments())
    assert raised.value.errno == errno.ENOSPC, "the error of the write, and no other"
    _assert_nothing_committed(conn, card)
    if before == "somebody adds a file to the new folder":
        assert os.listdir(directory) == ["somebody.txt"], "a folder that is not empty is kept, and so is the file in it"
        assert (directory / "somebody.txt").read_bytes() == b"not ours"
    else:
        assert _stored_names(card) == [], "no staged file is left"
        assert _home_files(kanban_home) == listing, "no folder is left that the call made, and none that it found"
    assert owner_rules.owner_rules_section(conn, card) == ""


@pytest.mark.parametrize("payload", NO_VALID_NUMBER)
def test_the_file_of_a_committed_rule_is_never_replaced_when_its_index_event_is_damaged(kanban_home, conn, payload):
    card = _card(conn)
    first = _record(conn, card, words=WORDS)
    path = _rule_path(card, 1)
    conn.execute("UPDATE task_events SET payload = ? WHERE id = ?", (payload, _rule_event_id(conn, card, 1)))
    stat = path.stat()
    before = (path.read_bytes(), stat.st_ino, stat.st_mtime_ns, _state(conn, card), _home_files(kanban_home))
    # the damaged event holds no number, so the number of the next write is 1 again: the name of a committed row
    with pytest.raises(FileExistsError):
        _record(conn, card)
    stat = path.stat()
    assert (path.read_bytes(), stat.st_ino, stat.st_mtime_ns, _state(conn, card), _home_files(kanban_home)) == before
    assert kb.get_attachment(conn, first["attachment_id"]) is not None


@pytest.mark.parametrize("overrides, error, in_transaction", _bad_forms())
def test_a_refused_attempt_creates_no_file_no_folder_and_no_lock_file_and_takes_no_write_lock(
    kanban_home, conn, overrides, error, in_transaction,
):
    card = _card(conn)
    task_id, arguments = _refusal_call(conn, card, overrides)
    other = kb.connect()
    try:
        other.execute("PRAGMA busy_timeout = 0")
        listing = _home_files(kanban_home)
        if in_transaction:
            conn.execute("BEGIN")  # a deferred transaction: a call that took the write guard would hold the lock
        with pytest.raises(error):
            owner_rules.record_owner_rule(conn, task_id, **arguments)
        assert conn.in_transaction == in_transaction
        # no write lock was taken: another connection begins its own write transaction at once
        other.execute("BEGIN IMMEDIATE")
        other.execute("ROLLBACK")
        if in_transaction:
            conn.execute("ROLLBACK")
    finally:
        other.close()
    assert _home_files(kanban_home) == listing, "no file, no folder and no lock file, anywhere under the home"


def test_a_write_creates_the_rule_file_and_the_attachments_folder_of_its_card_and_nothing_else(kanban_home, conn):
    card = _card(conn)
    before = _home_files(kanban_home)
    _record(conn, card)
    folder = kb.task_attachments_dir(card)
    expected = {str(p.relative_to(kanban_home)) for p in (folder, *folder.parents) if kanban_home in p.parents}
    expected = (expected - set(before)) | {str((folder / "owner-rule-1.md").relative_to(kanban_home))}
    assert set(_home_files(kanban_home)) - set(before) == expected, "no lock file and no other file or folder"


def test_a_choice_is_one_served_line_and_is_written_exactly_as_received(kanban_home, conn):
    for choice in NOT_A_SERVED_CHOICE:
        # the premise: the platform's served-choice check refuses it, and so does the composer
        with pytest.raises(ValueError):
            _plain_text(choice, "the choice", limit=MAX_CHOICE_LENGTH, sentence=True)
        with pytest.raises(ValueError):
            _compose(choice=choice)
    card = _card(conn)
    served = {}
    for number, choice in enumerate(SERVED_CHOICES, start=1):
        _plain_text(choice, "the choice", limit=MAX_CHOICE_LENGTH, sentence=True)
        _record(conn, card, choice=choice, finding=_finding(number))
        data = _rule_path(card, number).read_bytes()
        served[number] = _compose(number=number, finding=_finding(number), choice=choice)
        assert data == served[number].encode("utf-8")
        assert data.decode("utf-8").split("\n")[2] == "Owner's choice: " + choice
    assert owner_rules.owner_rules_section(conn, card) == _section(*(served[n] for n in sorted(served)))


def test_the_one_line_check_of_a_choice_does_not_reach_the_finding_or_the_words(kanban_home, conn):
    # the finding and the words must be one line, but the 160 characters and the letter-or-digit rule of a choice are
    # not theirs: a one-line finding of more than 160 characters and one-line words of 1000 characters are accepted,
    # and stored byte for byte
    long_finding = ("The loop drops the last item of the batch. " * 6).strip()
    assert len(long_finding) > MAX_CHOICE_LENGTH and long_finding.splitlines() == [long_finding]
    with pytest.raises(ValueError):
        _plain_text(long_finding, "the finding", limit=MAX_CHOICE_LENGTH, sentence=True)
    long_words = ("It is rare; I accept it. " * 40)[:WORDS_LIMIT]
    assert len(long_words) == WORDS_LIMIT and long_words.splitlines() == [long_words]
    with pytest.raises(ValueError):
        _plain_text(long_words, "the words", limit=MAX_CHOICE_LENGTH, sentence=True)
    assert "Finding: " + long_finding + "\n" in _compose(finding=long_finding)
    assert 'Owner\'s words: "' + long_words + '"\n' in _compose(words=long_words)
    # words that hold no letter and no digit are words all the same, though a choice of that kind is refused
    for words in ("?", "- - -", "\u2026", '"'):
        with pytest.raises(ValueError):
            _plain_text(words, "the words", limit=MAX_CHOICE_LENGTH, sentence=True)
        assert 'Owner\'s words: "' + words + '"\n' in _compose(words=words)
    card = _card(conn)
    _record(conn, card, finding=long_finding, words=long_words)
    assert _rule_path(card, 1).read_bytes() == _compose(number=1, finding=long_finding, words=long_words).encode("utf-8")
    assert owner_rules.owner_rules_section(conn, card) == _section(
        _compose(number=1, finding=long_finding, words=long_words),
    )


@pytest.mark.parametrize("boundary", LINE_BOUNDARIES, ids=[repr(boundary) for boundary in LINE_BOUNDARIES])
def test_a_finding_or_words_that_is_not_one_line_is_refused_before_anything_is_staged(
    kanban_home, conn, monkeypatch, boundary,
):
    card = _card(conn)
    root = kb.attachments_root()
    staged = []
    real_stage = kb._write_exclusive_stage_blob

    def spy(*args, **kwargs):
        staged.append(args)
        return real_stage(*args, **kwargs)

    monkeypatch.setattr(kb, "_write_exclusive_stage_blob", spy)
    placements = {
        "two lines": lambda text: text[:12] + boundary + text[12:],
        "a boundary at the start": lambda text: boundary + text,
        "a boundary at the end": lambda text: text + boundary,
        "a boundary alone": lambda text: boundary,
    }
    plain = {"finding": "The loop drops the last item.", "words": "It is rare; I accept it."}
    for field, one_line in plain.items():
        _compose(**{field: one_line})
        for where, place in placements.items():
            value = place(one_line)
            assert value.splitlines() != [value], "the premise: it is not one line"
            if field == "finding" and where != "a boundary alone":
                # the platform's plain-words check takes it: only the one-line rule refuses it
                assert check_owner_text(value, "planner_prose") == value
            with pytest.raises(ValueError):
                _compose(**{field: value})
            before = (_state(conn, card), _table_counts(conn), _tree(root))
            with kb.write_txn(conn):
                with pytest.raises(ValueError):
                    owner_rules.record_owner_rule(conn, card, **_arguments(**{field: value}))
                assert (_state(conn, card), _table_counts(conn), _tree(root)) == before, (field, where)
                assert conn.in_transaction
            assert (_state(conn, card), _table_counts(conn), _tree(root)) == before, (field, where)
            assert staged == [], (field, where)
    both = {"finding": "The loop drops" + boundary + "the last item.", "words": "It is rare;" + boundary + "I accept it."}
    with pytest.raises(ValueError):
        _compose(**both)
    # the same texts on one line are accepted: the refusal is the line, not the words
    one_line_both = {key: value.replace(boundary, " ") for key, value in both.items()}
    assert _record(conn, card, **one_line_both)["number"] == 1
    assert _rule_path(card, 1).read_bytes() == _compose(number=1, **one_line_both).encode("utf-8")


def test_a_rule_is_stored_under_an_absolute_path_when_the_attachments_root_is_relative(
    kanban_home, conn, monkeypatch, tmp_path,
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HERMES_KANBAN_ATTACHMENTS_ROOT", "pinned/attachments")
    card = _card(conn)
    # a write the caller rolls back commits nothing under the relative root either; its file is a leftover
    with pytest.raises(_CallerFailed):
        with kb.write_txn(conn):
            owner_rules.record_owner_rule(conn, card, **_arguments())
            raise _CallerFailed()
    _assert_nothing_committed(conn, card)
    assert owner_rules.owner_rules_section(conn, card) == ""
    result = _record(conn, card)
    stored = Path(kb.get_attachment(conn, result["attachment_id"]).stored_path)
    assert stored.is_absolute()
    assert stored == (tmp_path / "pinned" / "attachments" / card / "owner-rule-1.md").resolve()
    assert stored.read_bytes() == _compose(number=1).encode("utf-8")
    # the kernel reads a rule only by an absolute path: a relative one would make it unreadable
    assert owner_rules.owner_rules_section(conn, card) == _section(_compose(number=1))


def test_the_section_follows_the_rule_numbers_not_the_order_of_the_events(kanban_home, conn):
    card = _card(conn)
    text = {}
    for number in range(1, 11):
        _record(conn, card, finding=_finding(number))
        text[number] = _compose(number=number, finding=_finding(number))
    # the event of rule 1 now comes after every other event of the card
    conn.execute(
        "UPDATE task_events SET id = (SELECT MAX(id) FROM task_events) + 1 WHERE id = ?", (_rule_event_id(conn, card, 1),),
    )
    assert [p["number"] for p in _rule_events(conn, card)] == [2, 3, 4, 5, 6, 7, 8, 9, 10, 1], "the premise"
    # the newest rules are the highest numbers, whatever the order of the events
    section = owner_rules.owner_rules_section(conn, card)
    assert section == _section(_older([1, 2]), *(text[n] for n in range(3, 11)))
    assert _displayed_numbers(section) == list(range(1, 11))
    # the same with an older rule that cannot be read: the older line gives the run in number order, not event order
    _rule_path(card, 1).unlink()
    section = owner_rules.owner_rules_section(conn, card)
    assert section == _section(_older([1, 2], unreadable=[1]), *(text[n] for n in range(3, 11)), ONE_CANNOT_READ)
    assert _displayed_numbers(section) == list(range(1, 11))


def _store_of(slug):
    """A connection to the store of the board *slug*, opened by its path as the owner-answer flow opens it."""
    kb.create_board(slug, name=slug)
    return kb.connect(db_path=kb.kanban_db_path(slug))


def _board_state(connection, *slugs):
    """What a call could change: every table of the store of *connection* and the attachments tree of each board."""
    return _table_counts(connection), {slug: _tree(kb.attachments_root(slug)) for slug in slugs}


def test_a_store_opened_by_its_path_keeps_its_rules_on_its_own_board_when_the_board_is_omitted(kanban_home, conn):
    assert kb.get_current_board() == "default", "the premise: the process works on the default board"
    zeta = _store_of("zeta")
    try:
        card = _card(zeta, "a card of zeta")
        default_before = _tree(kb.attachments_root("default"))
        result = _record(zeta, card)
        folder = kb.task_attachments_dir(card, board="zeta")
        assert os.listdir(folder) == ["owner-rule-1.md"]
        stored = folder / "owner-rule-1.md"
        assert stored.read_bytes() == _compose(number=1).encode("utf-8")
        assert Path(kb.get_attachment(zeta, result["attachment_id"]).stored_path) == stored.resolve()
        assert _tree(kb.attachments_root("default")) == default_before, "nothing under the board of the process"
        assert kb.task_attachments_dir(card, board="default") != folder

        # read with the board omitted and named: the board of the connection is the board of the card
        section = _section(_compose(number=1))
        assert owner_rules.owner_rules_section(zeta, card) == section
        assert owner_rules.owner_rules_section(zeta, card, board="zeta") == section
        # an explicit board is normalised as the kernel does it; a blank one names no board
        assert owner_rules.owner_rules_section(zeta, card, board=" ZETA ") == section
        assert owner_rules.owner_rules_section(zeta, card, board="") == section
        assert _record(zeta, card, board="Zeta", finding=_finding(2))["number"] == 2
        assert _record(zeta, card, board="  ", finding=_finding(3))["number"] == 3
        assert _record(zeta, card, board="zeta", finding=_finding(4))["number"] == 4
        assert sorted(os.listdir(folder)) == [f"owner-rule-{n}.md" for n in (1, 2, 3, 4)]
        assert _tree(kb.attachments_root("default")) == default_before
        assert owner_rules.owner_rules_section(zeta, card) == _section(
            _compose(number=1), *(_compose(number=n, finding=_finding(n)) for n in (2, 3, 4)),
        )
    finally:
        zeta.close()

    # the default board's own store is unchanged: its rules stay on the default board with the board omitted
    own = _card(conn)
    _record(conn, own)
    assert _stored_names(own, board="default") == ["owner-rule-1.md"]
    assert owner_rules.owner_rules_section(conn, own) == owner_rules.owner_rules_section(conn, own, board="default")


@pytest.mark.parametrize(
    "holder, named", [("default", "zeta"), ("zeta", "default"), ("zeta", "other")],
    ids=["default-names-zeta", "zeta-names-default", "zeta-names-other"],
)
def test_an_explicit_board_that_is_not_the_board_of_the_connection_is_refused_before_any_storage_is_touched(
    kanban_home, conn, monkeypatch, holder, named,
):
    zeta = _store_of("zeta")
    try:
        connection = {"default": conn, "zeta": zeta}[holder]
        slugs = ("default", "zeta", "other")
        staged = []
        real_stage = kb._write_exclusive_stage_blob

        def spy(*args, **kwargs):
            staged.append(args)
            return real_stage(*args, **kwargs)

        monkeypatch.setattr(kb, "_write_exclusive_stage_blob", spy)
        card = _card(connection)
        without_rules = _card(connection, "no rules")
        _record(connection, card)
        before = _board_state(connection, *slugs)
        staged.clear()

        # the writer: the board is checked first, before the card, the number, the text and the file
        with kb.write_txn(connection):
            with pytest.raises(ValueError, match="board"):
                owner_rules.record_owner_rule(connection, card, **_arguments(board=named))
            assert _board_state(connection, *slugs) == before
            with pytest.raises(ValueError, match="board"):
                owner_rules.record_owner_rule(
                    connection, "t_00000000", stop_ref="", kind="nothing", finding="", choice="", words="", board=named,
                )
            assert _board_state(connection, *slugs) == before
            assert connection.in_transaction
        assert _board_state(connection, *slugs) == before
        assert staged == []

        # the reader: for a card with rules, for a card without, and for a card that does not exist
        for reading in (card, without_rules, "t_00000000"):
            with pytest.raises(ValueError, match="board"):
                owner_rules.owner_rules_section(connection, reading, board=named)
        assert _board_state(connection, *slugs) == before

        # what the connection holds is served as before, with its own board named or none
        section = _section(_compose(number=1))
        assert owner_rules.owner_rules_section(connection, card) == section
        assert owner_rules.owner_rules_section(connection, card, board=holder) == section
        assert owner_rules.owner_rules_section(connection, without_rules) == ""
    finally:
        zeta.close()


def test_a_bad_board_is_refused_by_the_writer_and_the_reader_whatever_the_connection(kanban_home, conn):
    card = _card(conn)
    _record(conn, card)
    before = _board_state(conn, "default")
    for board in (
        5, True, 0, -1, 1.5, ["default"], ("default",), b"default", "bad slug!", "../default", "a/b", "x" * 200,
        "default\x00", "d\u00e9faut", "\u65e5\u672c\u8a9e", "\U0001f680",
    ):
        with kb.write_txn(conn):
            with pytest.raises(ValueError):
                owner_rules.record_owner_rule(conn, card, **_arguments(board=board))
        with pytest.raises(ValueError):
            owner_rules.owner_rules_section(conn, card, board=board)
        assert _board_state(conn, "default") == before, board
    assert owner_rules.owner_rules_section(conn, card) == _section(_compose(number=1))


def test_a_board_that_is_not_a_slug_is_refused_also_when_the_connection_names_no_board(kanban_home, conn, tmp_path):
    # a number or a flag reads as a slug once the kernel turns it into text (5 is "5", True is "true"): where the
    # connection names its board that is a mismatch anyway, and where it does not the module must refuse it itself
    loose = tmp_path / "loose" / "kanban.db"
    loose.parent.mkdir()
    kb.init_db(db_path=loose)
    assert kb.board_slug_for_db_path(loose) is None, "the premise: no board owns this file"
    memory = sqlite3.connect(":memory:", isolation_level=None)
    memory.row_factory = sqlite3.Row
    conn.backup(memory)
    assert kb._conn_main_db_path(memory) is None, "the premise: no file backs it"
    outside = kb.connect(db_path=loose)
    slugs = ("default", "zeta", "5", "true")
    try:
        for label, connection in (("a file outside every board", outside), ("a database in memory", memory)):
            bare = _card(connection, f"{label}, no rule")
            ruled = _card(connection, f"{label}, one rule")
            _record(connection, ruled, board="zeta")
            before = _board_state(connection, *slugs)
            for board in (
                5, True, 0, -1, 1.5, ["zeta"], ("zeta",), b"zeta", "bad slug!", "../zeta", "a/b", "x" * 200,
                "zeta\x00", "zet\u00e4", "\u65e5\u672c\u8a9e", "\U0001f680",
            ):
                for card in (bare, ruled):
                    with kb.write_txn(connection):
                        with pytest.raises(ValueError):
                            owner_rules.record_owner_rule(connection, card, **_arguments(board=board))
                    with pytest.raises(ValueError):
                        owner_rules.owner_rules_section(connection, card, board=board)
                assert _board_state(connection, *slugs) == before, (label, board)
            assert owner_rules.owner_rules_section(connection, bare, board="zeta") == "", label
            assert owner_rules.owner_rules_section(connection, ruled, board="zeta") == _section(_compose(number=1)), label
    finally:
        outside.close()
        memory.close()


def test_a_connection_whose_board_cannot_be_resolved_needs_the_board_named(kanban_home, conn, tmp_path):
    loose = tmp_path / "loose" / "kanban.db"
    loose.parent.mkdir()
    kb.init_db(db_path=loose)
    assert kb.board_slug_for_db_path(loose) is None, "the premise: no board owns this file"
    memory = sqlite3.connect(":memory:", isolation_level=None)
    memory.row_factory = sqlite3.Row
    conn.backup(memory)
    assert kb._conn_main_db_path(memory) is None, "the premise: no file backs it"
    outside = kb.connect(db_path=loose)
    slugs = ("default", "zeta")
    try:
        for label, connection in (("a file outside every board", outside), ("a database in memory", memory)):
            card = _card(connection, label)
            before = _board_state(connection, *slugs)

            # the writer with no board named asks for it and touches nothing: no folder, file, row or event
            with kb.write_txn(connection):
                with pytest.raises(ValueError, match="board"):
                    owner_rules.record_owner_rule(connection, card, **_arguments())
                assert _board_state(connection, *slugs) == before, label
            assert _board_state(connection, *slugs) == before, label

            # a card without rules still gives the empty section, with a board named or not
            assert owner_rules.owner_rules_section(connection, card) == "", label
            assert owner_rules.owner_rules_section(connection, card, board="zeta") == "", label
            assert _board_state(connection, *slugs) == before, label

            # the board named: the rule is stored under that board and read back from it
            result = _record(connection, card, board="zeta")
            folder = kb.task_attachments_dir(card, board="zeta")
            assert os.listdir(folder) == ["owner-rule-1.md"], label
            stored = folder / "owner-rule-1.md"
            assert Path(kb.get_attachment(connection, result["attachment_id"]).stored_path) == stored.resolve()
            section = _section(_compose(number=1))
            assert owner_rules.owner_rules_section(connection, card, board="zeta") == section, label
            assert _tree(kb.attachments_root("default")) == before[1]["default"], label

            # a card that holds a rule: the reader asks for the board as well, and a bad slug is refused
            with pytest.raises(ValueError, match="board"):
                owner_rules.owner_rules_section(connection, card)
            with pytest.raises(ValueError):
                owner_rules.owner_rules_section(connection, card, board="bad slug!")
            # the board named is the caller's word: another board than the one that holds the file names the rule
            assert owner_rules.owner_rules_section(connection, card, board="default") == _section(_cannot_read(1)), label

            # a card whose only index entry holds no valid number is a card with a rule event: the reader asks as well
            damaged = _card(connection, "a damaged index entry")
            _plant_rule_event(connection, damaged, "not json")
            with pytest.raises(ValueError, match="board"):
                owner_rules.owner_rules_section(connection, damaged)
            assert owner_rules.owner_rules_section(connection, damaged, board="zeta") == _section(ONE_CANNOT_READ), label
    finally:
        outside.close()
        memory.close()


def test_a_database_list_that_cannot_be_read_counts_as_no_file_and_needs_the_board_named(kanban_home, conn):
    # the kernel's lookup of the database file turns a failing read into "no file": the board must then be named
    card = _card(conn)
    ruled = _card(conn, "one rule")
    bare = _card(conn, "no rule")
    _record(conn, ruled)
    before = (_board_state(conn, "default"), _state(conn, card), _home_files(kanban_home))

    def deny_the_list(action, arg1, arg2, dbname, source):
        if action == sqlite3.SQLITE_PRAGMA and arg1 == "database_list":
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    conn.set_authorizer(deny_the_list)
    try:
        assert kb._conn_main_db_path(conn) is None, "the premise: the read raises and the kernel reports no file"
        with kb.write_txn(conn):
            with pytest.raises(ValueError, match="board"):
                owner_rules.record_owner_rule(conn, card, **_arguments())
        assert (_board_state(conn, "default"), _state(conn, card), _home_files(kanban_home)) == before, (
            "nothing written: no row, no event, no file, no folder and no lock file"
        )

        # a card with a rule asks for the board, a card without one does not, and the board named is used
        with pytest.raises(ValueError, match="board"):
            owner_rules.owner_rules_section(conn, ruled)
        assert owner_rules.owner_rules_section(conn, bare) == ""
        assert owner_rules.owner_rules_section(conn, ruled, board="default") == _section(_compose(number=1))
        with kb.write_txn(conn):
            assert owner_rules.record_owner_rule(conn, card, **_arguments(board="default"))["number"] == 1
        assert owner_rules.owner_rules_section(conn, card, board="default") == _section(_compose(number=1))
    finally:
        conn.set_authorizer(None)
    assert owner_rules.owner_rules_section(conn, card) == _section(_compose(number=1))


_TRANSACTION_VERBS = {"BEGIN", "COMMIT", "END", "ROLLBACK", "SAVEPOINT", "RELEASE"}
# Statements that change a row that exists or the schema of the store: a write adds a row, and a read changes nothing.
_CHANGING_VERBS = {"UPDATE", "REPLACE", "CREATE", "DROP", "ALTER", "VACUUM", "REINDEX", "ATTACH", "DETACH"}


def _statements(conn, call):
    """Every statement *call* sends over *conn*, in order."""
    statements = []
    conn.set_trace_callback(statements.append)
    try:
        call()
    finally:
        conn.set_trace_callback(None)
    return [statement.strip() for statement in statements if statement.strip()]


def test_the_module_issues_no_transaction_statement_and_a_read_writes_nothing(kanban_home, conn):
    card = _card(conn)
    counts = _table_counts(conn)
    with kb.write_txn(conn):
        written_statements = _statements(conn, lambda: owner_rules.record_owner_rule(conn, card, **_arguments()))
        assert conn.in_transaction
        after = _table_counts(conn)
    written = [statement.split(None, 1)[0].upper() for statement in written_statements]
    assert "INSERT" in written, "the premise: the trace sees the writes of the call"
    assert not _TRANSACTION_VERBS & set(written), "no BEGIN, COMMIT, ROLLBACK, SAVEPOINT or RELEASE: the caller's alone"
    assert not _CHANGING_VERBS & set(written), "the call changes no row that exists and no schema"
    assert [s for s in written_statements if s.startswith("PRAGMA") and "=" in s] == [], "no pragma assigns a setting"
    # one attachment row and one event: a DELETE that the call sends removes no row of the store
    assert {name: after[name] - counts[name] for name in after if after[name] != counts[name]} == {
        "task_attachments": 1, "task_events": 1,
    }

    read_statements = _statements(conn, lambda: owner_rules.owner_rules_section(conn, card))
    read = [statement.split(None, 1)[0].upper() for statement in read_statements]
    assert read, "the premise: the trace sees the reads of the call"
    assert not (_CHANGING_VERBS | _TRANSACTION_VERBS | {"INSERT", "DELETE"}) & set(read), "a read writes nothing"
    assert [s for s in read_statements if s.startswith("PRAGMA") and "=" in s] == [], "no pragma assigns a setting"
    # nothing of a reader's own: a read on a connection that holds no transaction leaves it without one
    assert not conn.in_transaction


def test_a_rule_is_written_and_read_on_the_board_of_its_card_under_a_worker_environment(kanban_home, monkeypatch):
    root = kanban_home
    boards = {"worker": "worker-board", "other": "other-board", "default": "default"}
    for label, slug in boards.items():
        if label != "default":
            kb.create_board(slug, name=slug)
    db = {label: kb.kanban_db_path(None if label == "default" else slug) for label, slug in boards.items()}
    assert len({str(path) for path in db.values()}) == 3
    cards = {}
    for label, slug in boards.items():
        setup = kb.connect(db_path=db[label])
        try:
            cards[label] = [kb.create_task(setup, title=f"{label} card {i}", assignee="worker") for i in (1, 2, 3)]
        finally:
            setup.close()

    # the environment the dispatcher gives a worker: its profile home, and its own board and card pinned
    profile = root / "profiles" / "worker"
    profile.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(profile))
    monkeypatch.setenv("HERMES_PROFILE", "worker")
    monkeypatch.setenv("HERMES_KANBAN_DB", str(db["worker"]))
    monkeypatch.setenv("HERMES_KANBAN_BOARD", boards["worker"])
    monkeypatch.setenv("HERMES_KANBAN_TASK", cards["worker"][0])
    assert kb.kanban_home() == root and kb.get_current_board() == boards["worker"], "the premise: the worker's world"

    # (database file, card, the board argument): the worker's own card with and without the board named, and cards of
    # the other boards, whose databases the pinned environment does not reach by itself, with the board omitted too
    calls = [
        ("worker", cards["worker"][0], None),
        ("worker", cards["worker"][1], boards["worker"]),
        ("other", cards["other"][0], boards["other"]),
        ("other", cards["other"][2], None),
        ("default", cards["default"][0], None),
    ]
    # the proof does not use the module: one plain connection per database file, and the disk
    def count(label, sql, *args):
        plain = sqlite3.connect(str(db[label]))
        try:
            return plain.execute(sql, args).fetchone()[0]
        finally:
            plain.close()

    def events(label, kind=None):
        if kind is None:
            return count(label, "SELECT COUNT(*) FROM task_events")
        return count(label, "SELECT COUNT(*) FROM task_events WHERE kind = ?", kind)

    def rows(label):
        return count(label, "SELECT COUNT(*) FROM task_attachments")

    for label, card, board in calls:
        events_before, rows_before = events(label), rows(label)
        connection = kb.connect(db_path=db[label])
        try:
            result = _record(connection, card, board=board, words=WORDS)
            assert result["number"] == 1
            section = _section(_compose(number=1, words=WORDS))
            # written with the board named or omitted, it reads the same with the board omitted or named
            assert owner_rules.owner_rules_section(connection, card, board=board) == section
            assert owner_rules.owner_rules_section(connection, card) == section
            assert owner_rules.owner_rules_section(connection, card, board=boards[label]) == section
            # a board that is not the board of this database is refused, whatever board the environment pins
            for foreign in set(boards.values()) - {boards[label]}:
                with pytest.raises(ValueError):
                    owner_rules.owner_rules_section(connection, card, board=foreign)
        finally:
            connection.close()
        # one write: one attachment row and one event, not two
        assert (events(label) - events_before, rows(label) - rows_before) == (1, 1)

    # a write the caller rolls back leaves no row and no event (its file may stand: no event names it); the board is
    # omitted for a card of a board that the environment does not pin
    label, card, board = "other", cards["other"][1], None
    before = (events(label), rows(label))
    connection = kb.connect(db_path=db[label])
    try:
        with pytest.raises(_CallerFailed):
            with kb.write_txn(connection):
                owner_rules.record_owner_rule(connection, card, **_arguments(board=board))
                raise _CallerFailed()
        assert _stored_names(card, board=boards[label]) in ([], ["owner-rule-1.md"])
        # a write that names the board of the environment on a connection of another board is refused
        with kb.write_txn(connection):
            with pytest.raises(ValueError):
                owner_rules.record_owner_rule(connection, card, **_arguments(board=boards["worker"]))
        assert _stored_names(card, board=boards[label]) in ([], ["owner-rule-1.md"])
        assert _stored_names(card, board=boards["worker"]) == []
    finally:
        connection.close()
    assert (events(label), rows(label)) == before

    assert [events(label, "owner_rule_added") for label in ("worker", "other", "default")] == [2, 2, 1]
    assert [events(label, "attached") for label in ("worker", "other", "default")] == [0, 0, 0]
    assert [rows(label) for label in ("worker", "other", "default")] == [2, 2, 1]
    kanban = root / "kanban"
    expected = {
        kanban / "boards" / "worker-board" / "attachments" / cards["worker"][0],
        kanban / "boards" / "worker-board" / "attachments" / cards["worker"][1],
        kanban / "boards" / "other-board" / "attachments" / cards["other"][0],
        kanban / "boards" / "other-board" / "attachments" / cards["other"][2],
        kanban / "attachments" / cards["default"][0],
    }
    for folder in expected:
        assert os.listdir(folder) == ["owner-rule-1.md"]
        assert (folder / "owner-rule-1.md").read_bytes() == _compose(number=1, words=WORDS).encode("utf-8")
    on_disk = {
        Path(directory) / name
        for directory, _, names in os.walk(root) for name in names if name.startswith("owner-rule-")
    }
    leftover = kanban / "boards" / "other-board" / "attachments" / cards["other"][1] / "owner-rule-1.md"
    assert on_disk - {leftover} == {folder / "owner-rule-1.md" for folder in expected}, (
        "no copy under the profile home, and each rule on the board of its own database; the file of the cancelled "
        "save may stand beside them"
    )
