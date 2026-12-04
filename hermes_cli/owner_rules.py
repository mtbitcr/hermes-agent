"""Compose, store and read the owner's rules of a card.

An owner rule is the fixed text that records the owner's answer to one stop of a card: an accepted limit, one more
repair, a stop, or a change of scope. ``compose_owner_rule`` builds the text from the template of the owner's facts,
``record_owner_rule`` stores it as the attachment ``owner-rule-N.md`` plus one ``owner_rule_added`` event, and
``owner_rules_section`` reads the rules of a card back, each checked against the SHA-256 fingerprint of its event.
No code calls this module yet.

The writer runs inside the caller's write transaction. It never opens, commits or rolls back a transaction and never
saves a point to roll back to. One write adds exactly one attachment row and exactly one event, the
``owner_rule_added`` event that indexes the rule; the kernel's ``attached`` receipt event is not written. The file is
staged by the kernel's staged attachment write (``kanban_db._write_exclusive_stage_blob``). The module has no scope,
no guard object and no lock file. A write makes no file but the rule file and no folder but the attachments folder of
the card, with the folders above it that were missing.

What may stay on disk. The staged file is not part of the database transaction. When the caller cancels a save after
the call returned (it rolls back its transaction, rolls back to a savepoint, or raises before the commit), the
attachment row and the event are gone, and the file of the rule may stay in the attachments folder of the card. That
leftover is not a defect and does no harm. No committed ``owner_rule_added`` event names it, so the reader never reads
it and never serves it (a rule is read only through its event), and the number of the next rule does not depend on it,
because a file name never stands for a number. The next writer that gets that number replaces the leftover (step 6
below). A call that itself raises removes what it made only while it still holds the write guard; when SQLite has
already rolled the transaction back, the file it staged stays as such a leftover, with the folders it made (see the end
of the steps). A removal by another actor that takes no lock this card can hold (the command-line attachment removal,
the cleanup of a failed dashboard upload) is outside this card.

The write guard is the single writer lock of the store. A caller that uses ``kanban_db.write_txn`` holds it from the
start of its immediate transaction. A caller that began a deferred transaction gets it from the first statement of the
writer that needs it: a DELETE that matches no row and so changes nothing. When another writer holds the lock, that
statement raises the database's own error (the database is locked) and the call has changed nothing. A leftover is
replaced only after this statement, so only by the one writer that holds the lock.

The steps of one call, in this order:

1. Every form is checked: the transaction, the board, the stop reference, the card, the kind, the finding, the choice
   and the owner's words. A refusal raises here, takes no lock and touches nothing.
2. The write guard is taken.
3. The number is 1 + the highest valid ``number`` among the ``owner_rule_added`` events of the card (1 when it has
   none), and the text and its SHA-256 fingerprint are made.
4. An attachment row of the card that already has the name ``owner-rule-N.md`` is a storage collision: FileExistsError
   before anything is made, and the sequence does not advance. The row is an ordinary attachment of the card, not a
   leftover, and it is neither removed, renamed nor numbered around.
5. The attachments folder of the card is made, one missing folder at a time, and the call notes each folder it made.
6. A file at the name ``owner-rule-N.md`` that is a plain file (no link, folder or pipe) and that no attachment row of
   the store names is a leftover: it is removed, and an error of that removal is raised as it is. Anything else at that
   name is a storage collision, FileExistsError, and stays as it is. A file that a row names is never replaced.
7. The kernel stages the file. If a file of that name appeared in the meantime, the kernel stages a numbered copy; the
   call removes that copy and raises FileExistsError.
8. The attachment row and then the event are written.

A call that raises after step 5 cleans up only while the caller's transaction is still open, because only then does it
still hold the write guard. It removes, in this order, the file it staged, but only when the bytes now at that path hash
to the fingerprint of step 3 (a file with other bytes, a missing file and a file that cannot be read are left alone);
the attachment row it inserted (found by that row's id, card and stored path, so never by name and never an ordinary
attachment); and the folders it made, deepest first, when they are empty. Then it raises its own error: a read or a
removal of the cleanup that fails does not replace it. A leftover that the call had replaced in step 6 is not restored:
no committed event named it. While the transaction is open, a caller that swallows the error and still commits keeps
nothing that the call wrote, and the next call gets the same number. When SQLite has already rolled the transaction
back (it does so itself for some faults, a full database or an interruption at an insert among them), the lock is free
and a second writer may already have committed a rule at that name: the call then runs no statement, removes nothing
and raises its own error. The file it staged stays as a leftover that the next writer replaces; the folders it made
stay too.

The template has one line for each of the finding, the choice and the owner's words, so each of them must be one line
(no line boundary that ``str.splitlines`` knows), and an accepted value is stored byte for byte. Only the choice has
the limit of 160 characters and the letter-or-digit rule of a served choice; the words keep their own limit of 1 to
1,000 characters. Multi-line words are refused, and storing them would need the owner's decision on the template.

``board`` is the board that holds the attachments folder of the card, and it defaults to the board of the connection,
never to the board that the process happens to work on: ``kanban_db.board_slug_for_db_path`` names it for the database
file of the connection. An explicit board is normalised as the kernel does it; one that is no valid slug, or that
differs from the board of the connection, is refused with ValueError before any storage is touched. When the board of
the connection cannot be told (a database file outside every board, or in memory) the explicit board is used. With
none, the writer raises ValueError that asks for the board, and so does the reader for a card that has at least one
rule event: a card without rules still gives the empty section.

The reader never writes. It reads and checks every rule on each read: a rule whose file cannot be read, whose row is
missing or whose bytes do not match the fingerprint is never served. Two index events with one valid number are one
rule that cannot be read, and no file of them is served. A rule that cannot be read is named by its number, and the
worker must stop and ask. An error of the database itself is not hidden. The rules stand in number order, each number
once: the 8 newest readable rules are inlined, and the older run (every rule before the oldest inlined one) is one line
in number order when it holds a readable rule, each unreadable number followed by " (cannot be read)", with the notice
that one owner rule cannot be read at the end of the section. An older run with no readable rule has no such line.
From the oldest inlined rule on, a rule is inlined or is named on a line of its own. A read on the writer's own open
connection before the commit may see the pending rule; each reader of a rule uses its own connection.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import stat
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from hermes_cli import kanban_db as kb
from hermes_cli.owner_questions import MAX_CHOICE_LENGTH, WORDS_LIMIT, _plain_text
from hermes_cli.owner_text import check_owner_text

# The one auditable index of a rule: a card's rules are its events of this kind, in event order.
_EVENT_KIND = "owner_rule_added"
# One fixed meaning sentence for each kind of choice; the owner's words never change it.
_MEANING = {
    "limit": "This is an accepted limit of this work: the review does not raise it again, and the handover names it as a limit.",
    "repair": "The builder makes one more repair that does exactly the correction above, nothing wider, and the review gets one more round for it.",
    "stop": "This work stops here and nothing of it is released.",
    "scope": "This work stays stopped. The owner decides the change of scope separately; this rule adds no file, permission or cost.",
}
_LAST_LINE = "This rule does not add a file, a permission or a cost to this work."
_TITLE = "Owner rules of this work"
# The section inlines this many readable rules at most, the newest.
_BOUND = 8
# 9999-12-31 23:59:59 UTC: the last second whose date still has the form YYYY-MM-DD.
_LAST_SECOND = 253402300799
# The date is counted from here, not taken from the platform's gmtime, which stops at the year 3000 on Windows.
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
# The largest integer SQLite stores: an attachment id above it names no row, and binding it would raise.
_LAST_ROW_ID = 2**63 - 1
_CANNOT_READ = "Owner rule {} of this work cannot be read. The worker must stop and ask the owner."
_ONE_CANNOT_READ = "One owner rule of this work cannot be read. The worker must stop and ask the owner."


def _whole(value: object, least: int) -> bool:
    # bool is an int in Python; a flag is not a number.
    return type(value) is int and value >= least


def _payload(raw: object) -> dict:
    """The event payload as a dict; ``{}`` for a payload that is no JSON object, which holds no valid record."""
    try:
        record = json.loads(raw)
    except (TypeError, ValueError):
        return {}
    return record if isinstance(record, dict) else {}


def _plain(value: object, what: str) -> None:
    if not isinstance(value, str) or not value.strip() or check_owner_text(value, "planner_prose") != value:
        raise ValueError(f"{what} must be plain words with no path, web address, id, secret or model name")


def _utf8(text: str, what: str) -> bytes:
    try:
        return text.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError(f"{what} must be text that UTF-8 can store") from None


def compose_owner_rule(
    number: int, kind: str, finding: str, choice: str, words: str | None, *, added_at: int,
) -> str:
    """The text of owner rule *number*, added at the second *added_at* (whole seconds since the epoch).

    Pure. The lines are joined by one line feed with none at the end. The *choice* must be a served choice (one line of
    1 to 160 characters). The *finding* and the owner's *words* (None: no words line) must each be one line, with no
    line boundary that ``str.splitlines`` knows; the words stand between two quotation marks exactly as sent, and
    neither has the limit of the choice. Raises ValueError for any other form, and ``kanban_db.AttachmentTooLarge``
    when the text is above the attachment limit.
    """
    if not _whole(number, 1):
        raise ValueError("number must be a whole number of at least 1")
    if not _whole(added_at, 0) or added_at > _LAST_SECOND:
        raise ValueError("added_at must be whole seconds since the epoch, up to the end of the year 9999")
    if not isinstance(kind, str) or kind not in _MEANING:
        raise ValueError("kind must be one of limit, repair, stop or scope")
    _plain(finding, "finding")
    _plain_text(choice, "the choice", limit=MAX_CHOICE_LENGTH, sentence=True)
    if words is not None and (not isinstance(words, str) or not 1 <= len(words) <= WORDS_LIMIT):
        raise ValueError(f"words must be absent or 1 to {WORDS_LIMIT} characters")
    # The template has one line for each of them: a value that spans lines would store more lines than it has.
    for what, value in (("finding", finding), ("words", words)):
        if value is not None and value.splitlines() != [value]:
            raise ValueError(f"{what} must be one line")
    # The date is the UTC date, never the local one.
    date = (_EPOCH + timedelta(seconds=added_at)).date().isoformat()
    lines = [
        f"Owner rule {number} of this work, added on {date} (UTC) by Raphael from the owner's answer.",
        "Finding: " + finding,
        "Owner's choice: " + choice,
    ]
    if words is not None:
        lines.append("Owner's words: \"" + words + "\"")
    lines += [_MEANING[kind], _LAST_LINE]
    text = "\n".join(lines)
    size = len(_utf8(text, "the owner rule"))
    if size > kb.KANBAN_ATTACHMENT_MAX_BYTES:
        raise kb.AttachmentTooLarge(
            f"the owner rule is {size} bytes, above the attachment limit of {kb.KANBAN_ATTACHMENT_MAX_BYTES} bytes"
        )
    return text


def _board_of(conn: sqlite3.Connection, board: object) -> str | None:
    """The board of the attachments folder of the cards of *conn*; None when neither the connection nor *board* tells.

    The board of the connection is the one that names its database file. An explicit *board* must be that board.
    """
    if board is not None and not isinstance(board, str):
        raise ValueError("board must be the slug of a board")
    named = kb._normalize_board_slug(board)
    database = kb._conn_main_db_path(conn)
    own = None if database is None else kb.board_slug_for_db_path(database)
    if own is None:
        return named
    if named is not None and named != own:
        raise ValueError(f"the board {named} is not the board of the connection, which is the board {own}")
    return own


def _highest_number(conn: sqlite3.Connection, task_id: str) -> int:
    """The highest valid rule number among the events of the card, 0 when it holds none."""
    held = [0]
    for (raw,) in conn.execute("SELECT payload FROM task_events WHERE task_id = ? AND kind = ?", (task_id, _EVENT_KIND)):
        number = _payload(raw).get("number")
        if _whole(number, 1):
            held.append(number)
    return max(held)


def _collision(name: str) -> FileExistsError:
    return FileExistsError(f"the name {name} is already taken in the attachments of this work; no owner rule was written")


def _make_folders(directory: Path, made: list[Path]) -> None:
    """Make *directory* and the folders above it that are missing, one at a time, noting each folder this call made."""
    missing = []
    folder = directory
    while not folder.exists():
        missing.append(folder)
        folder = folder.parent
    for folder in reversed(missing):
        try:
            folder.mkdir()
        except FileExistsError:
            if not folder.is_dir():
                raise
        else:
            made.append(folder)


def _clear_leftover(conn: sqlite3.Connection, path: Path, name: str) -> None:
    """Remove the leftover of a cancelled save at *path*: a plain file that no attachment row of the store names.

    Anything else there (a folder, a link, a pipe, a file that a row names) is not ours: FileExistsError, untouched.
    """
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return
    if not stat.S_ISREG(mode) or conn.execute(
        "SELECT 1 FROM task_attachments WHERE stored_path IN (?, ?)", (str(path), str(path.resolve())),
    ).fetchone() is not None:
        raise _collision(name)
    path.unlink(missing_ok=True)


def _remove_own_file(path: Path, fingerprint: str) -> None:
    """Remove *path* only when it holds the bytes this call wrote; any other state of it is left alone, silently."""
    try:
        if hashlib.sha256(path.read_bytes()).hexdigest() == fingerprint:
            kb._unlink_staged_blob(path)
    except Exception:
        pass


def record_owner_rule(
    conn: sqlite3.Connection, task_id: str, *, stop_ref: str, kind: str, finding: str, choice: str,
    words: str | None = None, board: str | None = None, now: int | None = None,
) -> dict[str, int | str]:
    """Write the next owner rule of the card *task_id* inside the caller's write transaction; return its record.

    The record holds ``number``, ``attachment_id`` and ``fingerprint`` (the SHA-256 of the stored bytes). *stop_ref*
    names the stop that the rule answers. *board* (None: the board of the connection) must be the board of the
    connection, and is needed only when that board cannot be told. *now* (None: the current second) dates the rule
    text and its attachment row.

    Every form is checked before the write guard is taken and before anything is made: RuntimeError when the
    connection holds no transaction, ValueError for a bad board (checked first), a bad form or an unknown card.
    FileExistsError when the name ``owner-rule-N.md`` is taken in the attachments of the card by a row or by anything
    but a leftover. The write guard makes a second writer wait, so numbers have no gap and no repeat; when the lock
    cannot be had, the database's own error is raised and nothing was changed. A call that fails after it made its
    first folder or file removes what it made before it raises while it still holds the write guard, and removes
    nothing once SQLite has rolled the transaction back; see the module docstring.
    """
    if not conn.in_transaction:
        raise RuntimeError("an owner rule is written inside the caller's write transaction, and none is open")
    board = _board_of(conn, board)
    if board is None:
        raise ValueError(
            "the board of this connection cannot be told; name the board that holds the attachments of the card"
        )
    if not isinstance(stop_ref, str) or not stop_ref:
        raise ValueError("stop_ref must be the non-empty reference of the stop that the rule answers")
    # It goes into the event: an unencodable one would fail only after the attachment row was written.
    _utf8(stop_ref, "stop_ref")
    if not isinstance(task_id, str) or conn.execute(
        "SELECT 1 FROM tasks WHERE id = ? AND task_kind = 'work'", (task_id,),
    ).fetchone() is None:
        raise ValueError(f"unknown task {task_id}")
    added_at = int(time.time()) if now is None else now
    # Every refusal of a form is raised here, before the write guard is taken and before anything is touched.
    compose_owner_rule(1, kind, finding, choice, words, added_at=added_at)

    # The write guard: one statement that changes no row and needs the write lock of the store. In the caller's
    # immediate transaction the lock is held already; in a deferred one this statement takes it or raises.
    conn.execute("DELETE FROM task_attachments WHERE 0")
    number = _highest_number(conn, task_id) + 1
    data = compose_owner_rule(number, kind, finding, choice, words, added_at=added_at).encode("utf-8")
    fingerprint = hashlib.sha256(data).hexdigest()

    safe_name = kb._safe_attachment_name(f"owner-rule-{number}.md")
    if conn.execute(
        "SELECT 1 FROM task_attachments WHERE task_id = ? AND filename = ?", (task_id, safe_name),
    ).fetchone() is not None:
        raise _collision(safe_name)
    dest_dir = kb.task_attachments_dir(task_id, board=board)
    made: list[Path] = []
    staged = None
    stored = None
    attachment_id = None
    try:
        _make_folders(dest_dir, made)
        _clear_leftover(conn, dest_dir / safe_name, safe_name)
        staged = kb._write_exclusive_stage_blob(dest_dir, safe_name, data)
        if staged.name != safe_name:
            # A file of this name appeared after the check: the kernel numbered its own copy, which is removed below.
            raise _collision(safe_name)
        stored = str(staged.resolve())
        attachment_id = conn.execute(
            "INSERT INTO task_attachments (task_id, filename, stored_path, content_type, size, uploaded_by, created_at,"
            " source_attachment_id) VALUES (?, ?, ?, ?, ?, ?, ?, NULL)",
            (task_id, staged.name, stored, "text/markdown", len(data), "raphael", added_at),
        ).lastrowid
        kb._append_event(
            conn, task_id, _EVENT_KIND,
            {
                "number": number, "stop_ref": stop_ref, "kind": kind,
                "attachment_id": attachment_id, "fingerprint": fingerprint,
            },
        )
    except BaseException:
        # The call holds the write guard only while the caller's transaction is open. Once SQLite has rolled it back by
        # itself the lock is free and a second writer may already own this name, so nothing is run or removed then: the
        # staged file stays as a leftover that the next writer replaces. The caller's own rollback or commit is not ours
        # to issue, and the row of this call is found by its id, never by name.
        if conn.in_transaction and staged is not None:
            _remove_own_file(staged, fingerprint)
        if conn.in_transaction and attachment_id is not None:
            try:
                conn.execute(
                    "DELETE FROM task_attachments WHERE id = ? AND task_id = ? AND stored_path = ?",
                    (attachment_id, task_id, stored),
                )
            except sqlite3.Error:
                pass
        # The row removal is a statement too: when it ends the transaction, the folders stay as well.
        if conn.in_transaction:
            for folder in reversed(made):
                try:
                    folder.rmdir()
                except OSError:
                    pass
        raise
    return {"number": number, "attachment_id": attachment_id, "fingerprint": fingerprint}


def _read_rule(conn: sqlite3.Connection, task_id: str, record: dict, board: str | None) -> str | None:
    """The stored text of the rule that *record* indexes, or None when it cannot be served."""
    attachment_id = record.get("attachment_id")
    fingerprint = record.get("fingerprint")
    if not _whole(attachment_id, 1) or attachment_id > _LAST_ROW_ID or not isinstance(fingerprint, str):
        return None
    attachment = kb.get_attachment(conn, attachment_id)
    if attachment is None or attachment.task_id != task_id:
        return None
    try:
        data = kb.read_attachment_bytes(attachment, board=board)
    except (OSError, ValueError):
        return None
    if hashlib.sha256(data).hexdigest() != fingerprint:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _layout(texts: dict[int, str | None], unplaced: bool) -> str:
    """The section for the rules whose stored text is *texts* (None: cannot be read); see ``owner_rules_section``.

    *unplaced* is True when an index entry holds no valid number.
    """
    numbers = sorted(texts)
    inlined = [number for number in numbers if texts[number] is not None][-_BOUND:]
    older = [number for number in numbers if inlined and number < inlined[0]]
    lines = [_TITLE]
    one_line = any(texts[number] is not None for number in older)
    if one_line:
        marked = [str(number) if texts[number] is not None else f"{number} (cannot be read)" for number in older]
        lines += ["", "Older owner rules of this work stay attached only: " + ", ".join(marked) + "."]
        numbers = numbers[len(older):]
    for number in numbers:
        lines += ["", _CANNOT_READ.format(number) if texts[number] is None else texts[number]]
    # An entry without a valid number cannot be placed, and the older line has no room for the warning of a rule.
    if unplaced or (one_line and any(texts[number] is None for number in older)):
        lines += ["", _ONE_CANNOT_READ]
    return "\n".join(lines)


def owner_rules_section(conn: sqlite3.Connection, task_id: str, *, board: str | None = None) -> str:
    """The section ``Owner rules of this work`` of the card *task_id*; the empty string when it has no rules.

    Every rule is read and checked against the fingerprint of its event on each read, on the board of the connection
    (*board* is only needed when that board cannot be told, and must be the board of the connection otherwise). The
    rules stand in number order, each number once. The 8 newest readable rules are inlined. The older run, every rule
    before the oldest inlined one, is given in ONE line in number order when it holds a readable rule: each number once,
    an unreadable one followed by " (cannot be read)", and the section then ends with the notice that one owner rule
    cannot be read, as it does for an index entry with no valid number. An older run with no readable rule has no such
    line. From the oldest inlined rule on, a readable rule is inlined and one that cannot be read is named by its number
    on a line of its own, and is never inlined nor listed as attached. A number that two index events claim is one
    rule that cannot be read. Writes nothing.
    """
    board = _board_of(conn, board)
    numbered: dict[int, list[dict]] = {}
    unplaced = False
    for (raw,) in conn.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND kind = ? ORDER BY id", (task_id, _EVENT_KIND),
    ):
        record = _payload(raw)
        if _whole(record.get("number"), 1):
            numbered.setdefault(record["number"], []).append(record)
        else:
            unplaced = True
    if not numbered and not unplaced:
        return ""
    if board is None:
        raise ValueError(
            "the board of this connection cannot be told; name the board that holds the attachments of the card"
        )
    texts = {
        number: _read_rule(conn, task_id, records[0], board) if len(records) == 1 else None
        for number, records in numbered.items()
    }
    return _layout(texts, unplaced)
