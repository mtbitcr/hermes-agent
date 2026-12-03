"""Compose, store and read the owner's rules of a card.

Real imports against a temporary HERMES_HOME and the kernel's own write path. A caller writes inside
``OwnerRuleScope``, which it opens before its own ``kanban_db.write_txn`` and ends after it. A fault is injected only
where a fact asks for a failing write or a failing read: ``os.write`` for the staged file,
``kanban_db._write_exclusive_stage_blob`` and ``kanban_db._append_event`` for a call that raises, a trigger for the row
and the event insert, ``kanban_db.read_attachment_bytes`` for a read that raises, the attachment cap, and the time zone.
The template pin (``test_rule_text_is_exact_for_each_kind``) types its expected texts literally from the facts file;
every other assertion states a relationship.
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import inspect
import json
import os
import re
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
    "line one\nline two\r\nline three\rline four",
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


@contextlib.contextmanager
def _caller(conn):
    """The caller's side of a write: the scope opens BEFORE its own immediate write transaction and ends AFTER it."""
    with owner_rules.OwnerRuleScope(conn) as scope:
        with kb.write_txn(conn):
            yield scope


def _record(conn, card, **overrides) -> dict:
    """One rule written the way a caller writes it: scope first, then its own immediate write transaction, committed."""
    with _caller(conn) as scope:
        return owner_rules.record_owner_rule(scope, card, **_arguments(**overrides))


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


def _assert_nothing_stored(conn, card) -> None:
    rows, events, names = _state(conn, card)
    assert rows == []
    assert [e for e in events if e[1] in ("owner_rule_added", "attached")] == []
    assert names == []


def _section(*blocks: str) -> str:
    return "\n\n".join((TITLE, *blocks))


def _cannot_read(number: int) -> str:
    return f"Owner rule {number} of this work cannot be read. The worker must stop and ask the owner."


def _older(numbers) -> str:
    return "Older owner rules of this work stay attached only: " + ", ".join(str(n) for n in numbers) + "."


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
        with _caller(conn) as scope:
            result = owner_rules.record_owner_rule(scope, card, **_arguments(words=WORDS))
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
    with owner_rules.OwnerRuleScope(conn) as scope:
        assert not conn.in_transaction
        with pytest.raises(RuntimeError):
            owner_rules.record_owner_rule(scope, bare, **_arguments())
        assert not conn.in_transaction
    assert not conn.in_transaction
    assert _state(conn, bare) == before
    _assert_nothing_stored(conn, bare)


def test_a_failed_transaction_leaves_no_attachment_and_no_event(kanban_home, conn, monkeypatch):
    # (1) the caller raises after the call returned: the rows vanish with the caller's rollback and the scope, which
    # ends after the transaction, removes the file: nothing is left as soon as the caller's block is left
    card = _card(conn, "the caller fails")
    with pytest.raises(_CallerFailed):
        with _caller(conn) as scope:
            owner_rules.record_owner_rule(scope, card, **_arguments(finding="The first attempt is rolled back."))
            assert _stored_names(card) == ["owner-rule-1.md"], "the premise: the call did stage its file"
            raise _CallerFailed()
    _assert_nothing_stored(conn, card)
    assert owner_rules.owner_rules_section(conn, card) == ""
    # nothing of the rolled-back write stands in the way of the next one
    second = "The second attempt is committed."
    assert _record(conn, card, finding=second)["number"] == 1
    assert _stored_names(card) == ["owner-rule-1.md"]
    assert [a.filename for a in kb.list_attachments(conn, card)] == ["owner-rule-1.md"]
    assert _rule_path(card, 1).read_bytes() == _compose(number=1, finding=second).encode("utf-8")
    assert owner_rules.owner_rules_section(conn, card) == _section(_compose(number=1, finding=second))

    # (2) the staged file cannot be written: os.write fails after a successful open
    card = _card(conn, "the write fails")
    expected = _compose(number=1).encode("utf-8")
    real_write = os.write

    def failing_write(fd, data):
        if bytes(data) == expected:
            real_write(fd, data[:17])
            raise OSError(errno.ENOSPC, "simulated full disk")
        return real_write(fd, data)

    with pytest.raises(OSError) as raised:
        with _caller(conn) as scope:
            with monkeypatch.context() as patch:
                patch.setattr(kb.os, "write", failing_write)
                try:
                    owner_rules.record_owner_rule(scope, card, **_arguments())
                except OSError:
                    assert conn.in_transaction, "the failed call left the caller's transaction to the caller"
                    assert _stored_names(card) == [], "no staged file is left"
                    raise
    assert raised.value.errno == errno.ENOSPC
    _assert_nothing_stored(conn, card)
    assert owner_rules.owner_rules_section(conn, card) == ""

    # (3) the attachment row insert fails
    card = _card(conn, "the row insert fails")
    conn.execute(_ABORT_ROW_TRIGGER)
    try:
        with pytest.raises(sqlite3.DatabaseError):
            with _caller(conn) as scope:
                try:
                    owner_rules.record_owner_rule(scope, card, **_arguments())
                except sqlite3.DatabaseError:
                    assert conn.in_transaction
                    assert _stored_names(card) == [], "no staged file is left"
                    raise
    finally:
        conn.execute("DROP TRIGGER hermes_test_abort_attachment_row")
    _assert_nothing_stored(conn, card)
    assert owner_rules.owner_rules_section(conn, card) == ""

    # (4) the event insert fails, after the attachment row was written
    card = _card(conn, "the event insert fails")
    conn.execute(_ABORT_RULE_EVENT_TRIGGER)
    try:
        with pytest.raises(sqlite3.DatabaseError):
            with _caller(conn) as scope:
                try:
                    owner_rules.record_owner_rule(scope, card, **_arguments())
                except sqlite3.DatabaseError:
                    assert conn.in_transaction
                    assert _stored_names(card) == [], "no staged file is left"
                    raise
    finally:
        conn.execute("DROP TRIGGER hermes_test_abort_rule_event")
    _assert_nothing_stored(conn, card)
    assert owner_rules.owner_rules_section(conn, card) == ""
    # nothing of the failed writes stands in the way of the retry
    assert _record(conn, card)["number"] == 1
    assert _stored_names(card) == ["owner-rule-1.md"]
    assert _rule_path(card, 1).read_bytes() == _compose(number=1).encode("utf-8")


def test_a_caller_rollback_leaves_no_attachment_no_event_and_no_file(kanban_home, conn):
    # (a) an explicit ROLLBACK, with no exception anywhere
    card = _card(conn, "explicit rollback")
    with owner_rules.OwnerRuleScope(conn) as scope:
        conn.execute("BEGIN IMMEDIATE")
        owner_rules.record_owner_rule(scope, card, **_arguments())
        assert _stored_names(card) == ["owner-rule-1.md"], "the premise: the call did stage its file"
        conn.execute("ROLLBACK")
    _assert_nothing_stored(conn, card)
    assert owner_rules.owner_rules_section(conn, card) == ""

    # (b) two writes in one rolled-back transaction
    card = _card(conn, "two writes")
    with pytest.raises(_CallerFailed):
        with _caller(conn) as scope:
            first = owner_rules.record_owner_rule(scope, card, **_arguments(finding=_finding(1)))
            second = owner_rules.record_owner_rule(scope, card, **_arguments(finding=_finding(2)))
            assert (first["number"], second["number"]) == (1, 2)
            assert _stored_names(card) == ["owner-rule-1.md", "owner-rule-2.md"], "the premise: both files are staged"
            raise _CallerFailed()
    _assert_nothing_stored(conn, card)
    assert owner_rules.owner_rules_section(conn, card) == ""
    assert _record(conn, card)["number"] == 1, "the rolled-back numbers were never taken"


def test_a_rolled_back_savepoint_inside_a_committed_transaction_keeps_the_committed_rule_only(kanban_home, conn):
    card = _card(conn)
    with _caller(conn) as scope:
        kept = owner_rules.record_owner_rule(scope, card, **_arguments(finding=_finding(1)))
        conn.execute("SAVEPOINT second_rule")
        owner_rules.record_owner_rule(scope, card, **_arguments(finding=_finding(2)))
        assert _stored_names(card) == ["owner-rule-1.md", "owner-rule-2.md"], "the premise: both files are staged"
        conn.execute("ROLLBACK TO second_rule")
        conn.execute("RELEASE second_rule")
    rows, events, names = _state(conn, card)
    assert [(row[0], row[1]) for row in rows] == [(kept["attachment_id"], "owner-rule-1.md")]
    assert [json.loads(event[2])["number"] for event in events if event[1] == "owner_rule_added"] == [1]
    assert [event for event in events if event[1] == "attached"] == []
    assert names == ["owner-rule-1.md"]
    assert _rule_path(card, 1).read_bytes() == _compose(number=1, finding=_finding(1)).encode("utf-8")
    assert owner_rules.owner_rules_section(conn, card) == _section(_compose(number=1, finding=_finding(1)))


def test_an_error_raised_after_a_successful_commit_keeps_the_rule(kanban_home, conn):
    card = _card(conn)
    with pytest.raises(_CallerFailed):
        with owner_rules.OwnerRuleScope(conn) as scope:
            with kb.write_txn(conn):
                result = owner_rules.record_owner_rule(scope, card, **_arguments(words=WORDS))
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
                with _caller(conn) as scope:
                    try:
                        owner_rules.record_owner_rule(scope, card, **_arguments())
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
            with _caller(conn) as scope:
                owner_rules.record_owner_rule(scope, card, **_arguments())
    finally:
        conn.set_authorizer(None)
    assert staged == []
    assert (_state(conn, card), _table_counts(conn), _tree(root)) == before
    _assert_nothing_stored(conn, card)
    assert _record(conn, card)["number"] == 1, "nothing of the failed call stands in the way of the retry"
    assert _stored_names(card) == ["owner-rule-1.md"]


def test_a_caller_that_swallows_a_failed_call_and_commits_keeps_what_the_call_had_already_written(
    kanban_home, conn, monkeypatch,
):
    card = _card(conn)
    real_append_event = kb._append_event

    def failing_append_event(connection, task_id, kind, payload=None, **kwargs):
        if kind == "owner_rule_added":
            raise sqlite3.OperationalError("simulated storage fault on the owner rule event")
        return real_append_event(connection, task_id, kind, payload, **kwargs)

    with owner_rules.OwnerRuleScope(conn) as scope:
        with kb.write_txn(conn):
            with monkeypatch.context() as patch:
                patch.setattr(kb, "_append_event", failing_append_event)
                with pytest.raises(sqlite3.OperationalError):
                    owner_rules.record_owner_rule(scope, card, **_arguments())
    rows, events, names = _state(conn, card)
    assert [row[1] for row in rows] == ["owner-rule-1.md"], "the row the failed call had written is committed"
    assert [event for event in events if event[1] == "owner_rule_added"] == []
    assert names == [], "the failed call removed the file it had staged"
    assert owner_rules.owner_rules_section(conn, card) == ""


def test_a_write_outside_an_active_scope_or_a_transaction_is_refused_before_anything_is_checked(
    kanban_home, conn, monkeypatch,
):
    card = _card(conn)
    staged = []
    real_stage = kb._write_exclusive_stage_blob

    def spy(*args, **kwargs):
        staged.append(args)
        return real_stage(*args, **kwargs)

    monkeypatch.setattr(kb, "_write_exclusive_stage_blob", spy)
    root = kb.attachments_root()

    def snapshot():
        return _state(conn, card), _table_counts(conn), _tree(root)

    before = snapshot()
    never_entered = owner_rules.OwnerRuleScope(conn)
    with owner_rules.OwnerRuleScope(conn) as scope:
        pass
    exited = scope
    # a good form, bad forms and an unknown card alike: the scope is checked first
    attempts = (
        (card, _arguments()), (card, _arguments(kind="other")), (card, _arguments(finding=None, words=5)),
        ("t_00000000", _arguments()), (None, _arguments()),
    )
    # no scope at all, and the connection where the first version took it: neither is an OwnerRuleScope
    for label, refused_scope in (
        ("never entered", never_entered), ("exited", exited), ("none", None), ("a connection", conn),
    ):
        with kb.write_txn(conn):
            for task_id, arguments in attempts:
                with pytest.raises(RuntimeError):
                    owner_rules.record_owner_rule(refused_scope, task_id, **arguments)
            assert conn.in_transaction
        assert snapshot() == before, label
    # an active scope but no open transaction
    with owner_rules.OwnerRuleScope(conn) as scope:
        for task_id, arguments in attempts:
            with pytest.raises(RuntimeError):
                owner_rules.record_owner_rule(scope, task_id, **arguments)
        assert not conn.in_transaction
    assert snapshot() == before
    assert staged == [], "not even the kernel's staged write was tried"


def test_a_scope_opens_outside_a_transaction_once_and_a_second_use_is_refused(kanban_home, conn):
    card = _card(conn)
    # inside a transaction: refused, and the transaction is left as it was
    with kb.write_txn(conn):
        with pytest.raises(RuntimeError):
            owner_rules.OwnerRuleScope(conn).__enter__()
        assert conn.in_transaction
    # a second use of the same scope, after its end
    used = owner_rules.OwnerRuleScope(conn)
    with used:
        pass
    with pytest.raises(RuntimeError):
        used.__enter__()
    # a second entry while the scope is active leaves the first entry as it was
    with owner_rules.OwnerRuleScope(conn) as scope:
        with pytest.raises(RuntimeError):
            scope.__enter__()
        with kb.write_txn(conn):
            result = owner_rules.record_owner_rule(scope, card, **_arguments())
    assert result["number"] == 1
    assert _stored_names(card) == ["owner-rule-1.md"]
    # a scope that wrote and ended cannot be used again, and its rule stays
    with pytest.raises(RuntimeError):
        scope.__enter__()
    with kb.write_txn(conn):
        with pytest.raises(RuntimeError):
            owner_rules.record_owner_rule(scope, card, **_arguments(finding=_finding(2)))
    assert _stored_names(card) == ["owner-rule-1.md"]
    assert owner_rules.owner_rules_section(conn, card) == _section(_compose(number=1))


def test_a_scope_that_ends_while_the_transaction_is_open_raises_and_keeps_the_file(kanban_home, conn):
    card = _card(conn)
    with pytest.raises(RuntimeError):
        with owner_rules.OwnerRuleScope(conn) as scope:
            conn.execute("BEGIN IMMEDIATE")
            owner_rules.record_owner_rule(scope, card, **_arguments())
    assert conn.in_transaction, "the scope neither commits nor rolls back the caller's transaction"
    assert _stored_names(card) == ["owner-rule-1.md"], "the outcome is not known: the file is kept"
    conn.execute("COMMIT")
    assert owner_rules.owner_rules_section(conn, card) == _section(_compose(number=1))

    # an error that was already on its way is chained to the refusal, not hidden by it
    card = _card(conn, "the error is chained")
    with pytest.raises(RuntimeError) as raised:
        with owner_rules.OwnerRuleScope(conn) as scope:
            conn.execute("BEGIN IMMEDIATE")
            owner_rules.record_owner_rule(scope, card, **_arguments())
            raise _CallerFailed()
    assert isinstance(raised.value.__context__, _CallerFailed)
    assert _stored_names(card) == ["owner-rule-1.md"]
    conn.execute("COMMIT")
    assert owner_rules.owner_rules_section(conn, card) == _section(_compose(number=1))


def test_a_scope_that_cannot_read_the_outcome_raises_and_keeps_the_file(kanban_home, conn):
    card = _card(conn)
    other = kb.connect()
    try:
        with pytest.raises(sqlite3.ProgrammingError):
            with owner_rules.OwnerRuleScope(other) as scope:
                with kb.write_txn(other):
                    owner_rules.record_owner_rule(scope, card, **_arguments())
                other.close()
    finally:
        other.close()
    # the transaction was committed and the file is kept: nothing is removed on a guess
    assert _stored_names(card) == ["owner-rule-1.md"]
    assert owner_rules.owner_rules_section(conn, card) == _section(_compose(number=1))

    # the query of the outcome itself fails: the error is not hidden and the file is kept the same way
    card = _card(conn, "the outcome query fails")
    try:
        with pytest.raises(sqlite3.DatabaseError):
            with owner_rules.OwnerRuleScope(conn) as scope:
                with kb.write_txn(conn):
                    owner_rules.record_owner_rule(scope, card, **_arguments())
                conn.set_authorizer(_deny_reads_of("task_attachments"))
    finally:
        conn.set_authorizer(None)
    assert _stored_names(card) == ["owner-rule-1.md"]
    assert owner_rules.owner_rules_section(conn, card) == _section(_compose(number=1))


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


def _visible_numbers(section: str) -> list[int]:
    """Every rule number the section shows: in a rule text, in an unreadable line or in the line of the older rules."""
    shown = {int(n) for n in re.findall(r"^Owner rule (\d+) of this work", section, re.MULTILINE)}
    for line in section.split("\n"):
        if line.startswith("Older owner rules of this work stay attached only: "):
            shown |= {int(n) for n in re.findall(r"\d+", line)}
    return sorted(shown)


def test_the_rules_section_is_bounded_and_keeps_every_rule_number(kanban_home, conn, monkeypatch):
    card = _card(conn, "many rules")
    text = {}

    def add(number):
        assert _record(conn, card, finding=_finding(number))["number"] == number
        text[number] = _compose(number=number, finding=_finding(number))

    for number in range(1, 9):
        add(number)
    # exactly 8 rules: every one is inlined and no line names older rules
    assert owner_rules.owner_rules_section(conn, card) == _section(*(text[n] for n in range(1, 9)))
    add(9)
    assert owner_rules.owner_rules_section(conn, card) == _section(_older([1]), *(text[n] for n in range(2, 10)))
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
    assert _visible_numbers(section) == list(range(1, 13))

    # unreadable rules among the newest do not count as inlined: the 8 newest READABLE ones are inlined
    _rule_path(card, 12).unlink()
    _edit_rule_event(conn, card, 11, fingerprint=_sha256(b"not the bytes of the rule"))
    section = owner_rules.owner_rules_section(conn, card)
    assert section == _section(
        _older([1, 2]), *(text[n] for n in range(3, 11)), _cannot_read(11), _cannot_read(12),
    )
    assert [n for n in text if text[n] in section] == list(range(3, 11))
    assert _visible_numbers(section) == list(range(1, 13))

    # an older rule is read and checked too: damage to it is named, and the rule leaves the line of the older rules
    _rule_path(card, 1).write_bytes(b"damaged")
    assert owner_rules.owner_rules_section(conn, card) == _section(
        _older([2]), _cannot_read(1), *(text[n] for n in range(3, 11)), _cannot_read(11), _cannot_read(12),
    )


def _older_numbers(section: str) -> list[int]:
    """The numbers of the one line that names the older rules, which stay attached only; [] when there is no line."""
    lines = [line for line in section.split("\n") if line.startswith("Older owner rules of this work stay attached only: ")]
    assert len(lines) <= 1
    return [int(n) for n in re.findall(r"\d+", lines[0])] if lines else []


def test_every_rule_is_read_and_checked_on_each_read_so_older_damage_is_named(kanban_home, conn):
    card = _card(conn, "ten rules")
    text = {}
    for number in range(1, 11):
        _record(conn, card, finding=_finding(number))
        text[number] = _compose(number=number, finding=_finding(number))
    assert owner_rules.owner_rules_section(conn, card) == _section(_older([1, 2]), *(text[n] for n in range(3, 11)))

    # an older rule whose file is missing and another whose bytes were modified: each is named by its number while the
    # 8 newer readable rules are inlined, and neither stands in the line of the older rules (no such line is written)
    _rule_path(card, 1).unlink()
    changed = text[2].encode("utf-8").replace(b"real problem", b"REAL problem", 1)
    assert changed != text[2].encode("utf-8")
    _rule_path(card, 2).write_bytes(changed)
    section = owner_rules.owner_rules_section(conn, card)
    assert section == _section(_cannot_read(1), _cannot_read(2), *(text[n] for n in range(3, 11)))
    assert _older_numbers(section) == []
    assert "REAL problem" not in section
    assert _visible_numbers(section) == list(range(1, 11))

    # two newer rules: two readable rules are now older than the 8 inlined ones, and only they are listed as attached
    for number in (11, 12):
        _record(conn, card, finding=_finding(number))
        text[number] = _compose(number=number, finding=_finding(number))
    section = owner_rules.owner_rules_section(conn, card)
    assert section == _section(_older([3, 4]), _cannot_read(1), _cannot_read(2), *(text[n] for n in range(5, 13)))
    assert _older_numbers(section) == [3, 4]
    assert [n for n in text if text[n] in section] == list(range(5, 13))
    assert _visible_numbers(section) == list(range(1, 13))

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
    assert _visible_numbers(section) == list(range(1, 11))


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
    for i, stop_ref in enumerate(("", None, 5, b"stop", "stop_\ud800")):
        add(f"stop_ref-{i}", stop_ref=stop_ref)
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
    overrides = dict(overrides)
    task_id = overrides.pop("task_id", card)
    if task_id is _NOT_WORK:
        conn.execute("UPDATE tasks SET task_kind = 'other' WHERE id = ?", (card,))
        task_id = card
    arguments = _arguments(**overrides)
    root = kb.attachments_root()

    def snapshot():
        return _state(conn, card), _table_counts(conn), _tree(root)

    # the kernel's staged write is never even tried: a file staged and removed again would still be a change of state
    staged = []
    real_stage = kb._write_exclusive_stage_blob

    def spy(*args, **kwargs):
        staged.append(args)
        return real_stage(*args, **kwargs)

    monkeypatch.setattr(kb, "_write_exclusive_stage_blob", spy)
    before = snapshot()

    # the call goes through an entered scope, opened before the caller's own transaction like a caller opens it
    with owner_rules.OwnerRuleScope(conn) as scope:

        def refused():
            with pytest.raises(error):
                owner_rules.record_owner_rule(scope, task_id, **arguments)
            # nothing was staged and no row, event, file or folder was made, as seen before the caller's transaction ends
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
        with _caller(conn) as scope:
            owner_rules.record_owner_rule(scope, card, stop_ref=STOP_REF, kind="stop", finding=FINDING, choice=CHOICE)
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
    with _caller(conn) as scope:
        with pytest.raises(ValueError):
            owner_rules.record_owner_rule(scope, card, **_arguments(words=""))
    _assert_nothing_stored(conn, card)
    with _caller(conn) as scope:
        owner_rules.record_owner_rule(scope, card, stop_ref=STOP_REF, kind="stop", finding=FINDING, choice=CHOICE, now=ADDED_AT)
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


def test_the_module_has_no_public_function_that_rewrites_or_removes_a_rule():
    public = sorted(
        name for name, value in vars(owner_rules).items()
        if inspect.isfunction(value) and value.__module__ == owner_rules.__name__ and not name.startswith("_")
    )
    assert public == ["compose_owner_rule", "owner_rules_section", "record_owner_rule"]
    # the one public class is the caller's scope, which has no public method: it is entered and left, nothing else
    classes = sorted(
        name for name, value in vars(owner_rules).items()
        if inspect.isclass(value) and value.__module__ == owner_rules.__name__ and not name.startswith("_")
    )
    assert classes == ["OwnerRuleScope"]
    assert [name for name in vars(owner_rules.OwnerRuleScope) if not name.startswith("_")] == []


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
    assert owner_rules.owner_rules_section(conn, card) == _section(rule[1], _cannot_read(2), rule[3])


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
        'a "quoted"\r\nword',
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
        with _caller(conn) as scope:
            with pytest.raises(kb.AttachmentTooLarge):
                owner_rules.record_owner_rule(scope, card, **_arguments())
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


def test_a_file_with_the_name_of_a_rule_and_no_row_is_a_collision_and_is_never_removed(kanban_home, conn):
    card = _card(conn)
    directory = kb.task_attachments_dir(card)
    directory.mkdir(parents=True)
    stray = directory / "owner-rule-1.md"
    stray.write_bytes(b"a file of somebody else that no attachment row holds")
    root = kb.attachments_root()

    def snapshot():
        stat = stray.stat()
        return _state(conn, card), _tree(root), stray.read_bytes(), stat.st_ino, stat.st_mtime_ns

    before = snapshot()
    for _ in range(2):
        with pytest.raises(FileExistsError) as refused:
            _record(conn, card)
        message = str(refused.value)
        assert refused.value.args == (message,) and refused.value.filename is None
        assert "owner-rule-1.md" in message and os.sep not in message and str(root) not in message
        # the numbered copy the kernel staged for the call is gone again, and only that one
        assert snapshot() == before
        assert _stored_names(card) == ["owner-rule-1.md"]
    assert owner_rules.owner_rules_section(conn, card) == ""
    # the foreign file is not renumbered around: once it is removed by hand, the first rule is number 1
    stray.unlink()
    assert _record(conn, card)["number"] == 1
    assert _rule_path(card, 1).read_bytes() == _compose(number=1).encode("utf-8")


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
    # the finding keeps its plain-words check, however long or wrapped it is; the owner's words stay quoted as sent
    wrapped = "The loop drops the last item.\nThe batch is lost."
    long_finding = ("The loop drops the last item of the batch. " * 6).strip()
    assert len(long_finding) > MAX_CHOICE_LENGTH
    with pytest.raises(ValueError):
        _plain_text(wrapped, "the finding", limit=MAX_CHOICE_LENGTH, sentence=True)
    for finding in (wrapped, long_finding):
        assert "Finding: " + finding + "\n" in _compose(finding=finding)
    words = "It is rare.\nI accept it. " + "x" * 200
    assert 'Owner\'s words: "' + words + '"\n' in _compose(words=words)
    card = _card(conn)
    _record(conn, card, finding=wrapped, words=words)
    assert _rule_path(card, 1).read_bytes() == _compose(number=1, finding=wrapped, words=words).encode("utf-8")


def test_a_rule_is_stored_under_an_absolute_path_when_the_attachments_root_is_relative(
    kanban_home, conn, monkeypatch, tmp_path,
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HERMES_KANBAN_ATTACHMENTS_ROOT", "pinned/attachments")
    card = _card(conn)
    # a write the caller rolls back leaves no file under the relative root either
    with pytest.raises(_CallerFailed):
        with _caller(conn) as scope:
            owner_rules.record_owner_rule(scope, card, **_arguments())
            raise _CallerFailed()
    _assert_nothing_stored(conn, card)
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
    assert owner_rules.owner_rules_section(conn, card) == _section(_older([1, 2]), *(text[n] for n in range(3, 11)))


_TRANSACTION_VERBS = {"BEGIN", "COMMIT", "END", "ROLLBACK", "SAVEPOINT", "RELEASE"}


def _traced(conn, call):
    """The verb of every statement *call* sends over *conn*, in order."""
    statements = []
    conn.set_trace_callback(statements.append)
    try:
        call()
    finally:
        conn.set_trace_callback(None)
    return [statement.lstrip().split(None, 1)[0].upper() for statement in statements if statement.strip()]


def test_the_module_issues_no_transaction_statement_and_a_read_writes_nothing(kanban_home, conn):
    card = _card(conn)
    scope = owner_rules.OwnerRuleScope(conn)
    entered = _traced(conn, scope.__enter__)
    assert not _TRANSACTION_VERBS & set(entered)
    assert set(entered) <= {"SELECT"}
    with kb.write_txn(conn):
        written = _traced(conn, lambda: owner_rules.record_owner_rule(scope, card, **_arguments()))
        assert conn.in_transaction
    assert "INSERT" in written, "the premise: the trace sees the writes of the call"
    assert not _TRANSACTION_VERBS & set(written)
    assert set(written) <= {"SELECT", "INSERT"}
    # the end of the scope, after the caller's commit, only looks at the outcome
    left = _traced(conn, lambda: scope.__exit__(None, None, None))
    assert left, "the premise: the trace sees the reads of the scope"
    assert set(left) <= {"SELECT"}
    assert not conn.in_transaction

    read = _traced(conn, lambda: owner_rules.owner_rules_section(conn, card))
    assert read, "the premise: the trace sees the reads of the call"
    assert set(read) <= {"SELECT", "WITH"}
    # nothing of a reader's own: a read on a connection that holds no transaction leaves it without one
    assert not conn.in_transaction


def test_a_rule_is_written_and_read_on_the_board_of_its_card_under_a_worker_environment(kanban_home, monkeypatch):
    root = kanban_home
    boards = {"worker": "worker-board", "other": "other-board"}
    for slug in boards.values():
        kb.create_board(slug, name=slug)
    db = {"default": kb.kanban_db_path(), **{label: kb.kanban_db_path(slug) for label, slug in boards.items()}}
    assert len({str(path) for path in db.values()}) == 3
    cards = {}
    for label, slug in boards.items():
        setup = kb.connect(board=slug)
        try:
            cards[label] = [kb.create_task(setup, title=f"{label} card {i}", assignee="worker") for i in (1, 2)]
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

    # (database file, card, the board argument): the worker's own card with and without the board named, and a card
    # of another board, whose database the pinned environment does not reach by itself
    calls = [
        ("worker", cards["worker"][0], None),
        ("worker", cards["worker"][1], boards["worker"]),
        ("other", cards["other"][0], boards["other"]),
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
            assert owner_rules.owner_rules_section(connection, card, board=board) == _section(
                _compose(number=1, words=WORDS)
            )
        finally:
            connection.close()
        # one write: one attachment row and one event, not two
        assert (events(label) - events_before, rows(label) - rows_before) == (1, 1)

    # a write the caller rolls back, with the scope outside its transaction, leaves no row, no event and no file
    label, card, board = "other", cards["other"][1], boards["other"]
    before = (events(label), rows(label))
    connection = kb.connect(db_path=db[label])
    try:
        with pytest.raises(_CallerFailed):
            with _caller(connection) as scope:
                owner_rules.record_owner_rule(scope, card, **_arguments(board=board))
                raise _CallerFailed()
        assert _stored_names(card, board=board) == []
    finally:
        connection.close()
    assert (events(label), rows(label)) == before

    assert [events(label, "owner_rule_added") for label in ("worker", "other", "default")] == [2, 1, 0]
    assert [events(label, "attached") for label in ("worker", "other", "default")] == [0, 0, 0]
    assert [rows(label) for label in ("worker", "other", "default")] == [2, 1, 0]
    expected = {
        ("worker-board", cards["worker"][0]), ("worker-board", cards["worker"][1]), ("other-board", cards["other"][0]),
    }
    for slug, card in expected:
        folder = root / "kanban" / "boards" / slug / "attachments" / card
        assert os.listdir(folder) == ["owner-rule-1.md"]
        assert (folder / "owner-rule-1.md").read_bytes() == _compose(number=1, words=WORDS).encode("utf-8")
    on_disk = {
        Path(directory).relative_to(root) / name
        for directory, _, names in os.walk(root) for name in names if name.startswith("owner-rule-")
    }
    assert on_disk == {
        Path("kanban/boards") / slug / "attachments" / card / "owner-rule-1.md" for slug, card in expected
    }, "no copy under the profile home, the default board or the other board"
