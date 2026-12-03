"""Compose, store and read the owner's rules of a card.

An owner rule is the fixed text that records the owner's answer to one stop of a card: an accepted limit, one more
repair, a stop, or a change of scope. ``compose_owner_rule`` builds the text from the template of the owner's facts,
``record_owner_rule`` stores it as the attachment ``owner-rule-N.md`` plus one ``owner_rule_added`` event, and
``owner_rules_section`` reads the rules of a card back, each checked against the SHA-256 fingerprint of its event.
No code calls this module yet.

The writer runs inside the caller's write transaction. It never opens, commits or rolls back a transaction and never
saves a point to roll back to. One write adds exactly one attachment row and exactly one event, the
``owner_rule_added`` event that indexes the rule; the kernel's ``attached`` receipt event is not written. The file is
staged by the kernel's staged attachment write (``kanban_db._write_exclusive_stage_blob``).

The staged file is the one artifact that is not transactional, so the caller owns a scope that follows its
transaction to the end::

    with OwnerRuleScope(conn) as scope:
        with kb.write_txn(conn):
            record_owner_rule(scope, task_id, stop_ref=..., kind=..., finding=..., choice=...)

- The scope starts BEFORE the caller's write transaction and ends AFTER it. It refuses to start inside a transaction,
  and a write refuses to run outside an active scope or outside a transaction.
- When the scope ends, the database decides, never the exception: a file whose attachment row (same id, same stored
  path) was committed stays, and every other file that a call of the scope staged is removed. So a caller rollback
  leaves no row, no event and no file, whether the caller raised after a successful call or rolled back without an
  exception, and an exception raised after a successful commit keeps the rule. A savepoint that the caller rolls back
  inside a committed transaction keeps the committed rules only; its file stays until the scope ends, so a write of
  the same number inside that same scope is refused as a collision.
- A call that raises removes the file it staged and leaves the caller's transaction to roll back. A caller that
  swallows that error and still commits keeps what the call had already written: its attachment row, when the error
  came after that row.
- A scope that ends while the caller's transaction is still open raises RuntimeError and keeps every file: the
  outcome is not known yet.

A number is 1 + the highest valid ``number`` among the ``owner_rule_added`` events of the card (1 when it has none).
A file name never stands for a number. The module never deletes or overwrites a file it did not create in the call.
An ordinary attachment of the card that already has the name ``owner-rule-N.md``, and a file of that name that no row
holds, are a storage collision: FileExistsError, before the sequence advances or anything is written. Neither is
removed, renamed or numbered around.

The reader never writes. It reads and checks every rule on each read: a rule whose file cannot be read, whose row is
missing or whose bytes do not match the fingerprint is never served. It is named by its number, and the worker must
stop and ask. An error of the database itself is not hidden. ``board`` is the board that holds the attachments folder
of the card, as in ``kanban_db.store_attachment_bytes``: the reader needs the board the rule was written with.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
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
    1 to 160 characters). The owner's *words* (None: no words line) stand between two quotation marks exactly as sent.
    Raises ValueError for any other form, and ``kanban_db.AttachmentTooLarge`` when the text is above the attachment
    limit.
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


class OwnerRuleScope:
    """The caller's scope for the files that ``record_owner_rule`` stages; see the module docstring.

    Enter it before the caller's own write transaction and leave it after that transaction ended. It is used once.
    """

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        self._phase = "new"
        self._staged: list[tuple[Path, int]] = []

    def __enter__(self) -> OwnerRuleScope:
        if self._phase != "new":
            raise RuntimeError("an owner rule scope is used once")
        if self._conn.in_transaction:
            raise RuntimeError("an owner rule scope starts before the caller's write transaction, and one is open")
        self._phase = "active"
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self._phase = "done"
        staged, self._staged = self._staged, []
        if not staged:
            return
        if self._conn.in_transaction:
            raise RuntimeError(
                "an owner rule scope must end after the caller's transaction ended; every staged file was kept"
            )
        # The database decides, not the exception: a file stays only when its attachment row was committed.
        for path, attachment_id in staged:
            held = self._conn.execute(
                "SELECT 1 FROM task_attachments WHERE id = ? AND stored_path = ?", (attachment_id, str(path)),
            ).fetchone()
            if held is None:
                kb._unlink_staged_blob(path)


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


def record_owner_rule(
    scope: OwnerRuleScope, task_id: str, *, stop_ref: str, kind: str, finding: str, choice: str,
    words: str | None = None, board: str | None = None, now: int | None = None,
) -> dict[str, int | str]:
    """Write the next owner rule of the card *task_id* inside the caller's write transaction; return its record.

    The record holds ``number``, ``attachment_id`` and ``fingerprint`` (the SHA-256 of the stored bytes). *scope* is the
    ``OwnerRuleScope`` that the caller entered before its transaction. *stop_ref* names the stop that the rule
    answers. *now* (None: the current second) dates the rule text and its attachment row.

    Every form is checked before anything is staged or written: RuntimeError when *scope* is not active or the
    connection holds no transaction, ValueError for a bad form or an unknown card, FileExistsError when the name
    ``owner-rule-N.md`` is already taken in the attachments of the card. The caller's write transaction makes a second
    writer wait, so numbers have no gap and no repeat.
    """
    if not isinstance(scope, OwnerRuleScope) or scope._phase != "active":
        raise RuntimeError("an owner rule is written inside an active OwnerRuleScope, entered before the transaction")
    conn = scope._conn
    if not conn.in_transaction:
        raise RuntimeError("an owner rule is written inside the caller's write transaction, and none is open")
    if not isinstance(stop_ref, str) or not stop_ref:
        raise ValueError("stop_ref must be the non-empty reference of the stop that the rule answers")
    # It goes into the event: an unencodable one would fail only after the attachment row was written.
    _utf8(stop_ref, "stop_ref")
    if not isinstance(task_id, str) or conn.execute(
        "SELECT 1 FROM tasks WHERE id = ? AND task_kind = 'work'", (task_id,),
    ).fetchone() is None:
        raise ValueError(f"unknown task {task_id}")
    number = _highest_number(conn, task_id) + 1
    added_at = int(time.time()) if now is None else now
    text = compose_owner_rule(number, kind, finding, choice, words, added_at=added_at)
    data = text.encode("utf-8")
    fingerprint = hashlib.sha256(data).hexdigest()

    safe_name = kb._safe_attachment_name(f"owner-rule-{number}.md")
    if conn.execute(
        "SELECT 1 FROM task_attachments WHERE task_id = ? AND filename = ?", (task_id, safe_name),
    ).fetchone() is not None:
        raise _collision(safe_name)
    dest_dir = kb.task_attachments_dir(task_id, board=board)
    dest_dir.mkdir(parents=True, exist_ok=True)
    staged = kb._write_exclusive_stage_blob(dest_dir, safe_name, data)
    try:
        if staged.name != safe_name:
            # A file of this name is there and no row of the card holds it: it is not ours to remove.
            raise _collision(safe_name)
        stored = staged.resolve()
        attachment_id = conn.execute(
            "INSERT INTO task_attachments (task_id, filename, stored_path, content_type, size, uploaded_by, created_at,"
            " source_attachment_id) VALUES (?, ?, ?, ?, ?, ?, ?, NULL)",
            (task_id, staged.name, str(stored), "text/markdown", len(data), "raphael", added_at),
        ).lastrowid
        kb._append_event(
            conn, task_id, _EVENT_KIND,
            {
                "number": number, "stop_ref": stop_ref, "kind": kind,
                "attachment_id": attachment_id, "fingerprint": fingerprint,
            },
        )
    except BaseException:
        kb._unlink_staged_blob(staged)
        raise
    scope._staged.append((stored, attachment_id))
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


def owner_rules_section(conn: sqlite3.Connection, task_id: str, *, board: str | None = None) -> str:
    """The section ``Owner rules of this work`` of the card *task_id*; the empty string when it has no rules.

    Every rule is read and checked against the fingerprint of its event on each read. The rules stand in number order:
    the 8 newest readable rules are inlined, and one line names the numbers of the other readable rules, which stay
    attached only. A rule that cannot be read, old or new, is named by its number on a line of its own and is never
    inlined nor listed as attached. Writes nothing.
    """
    placed: list[tuple[int, dict]] = []
    unplaced = False
    for (raw,) in conn.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND kind = ? ORDER BY id", (task_id, _EVENT_KIND),
    ):
        record = _payload(raw)
        if _whole(record.get("number"), 1):
            placed.append((record["number"], record))
        else:
            unplaced = True
    if not placed and not unplaced:
        return ""
    placed.sort(key=lambda entry: entry[0])

    texts = [_read_rule(conn, task_id, record, board) for _, record in placed]
    inlined: set[int] = set()
    for index in range(len(placed) - 1, -1, -1):
        if len(inlined) == _BOUND:
            break
        if texts[index] is not None:
            inlined.add(index)
    older = sorted({placed[index][0] for index, text in enumerate(texts) if text is not None and index not in inlined})

    lines = [_TITLE]
    if older:
        lines += ["", "Older owner rules of this work stay attached only: " + ", ".join(map(str, older)) + "."]
    for index, (number, _) in enumerate(placed):
        if texts[index] is None:
            lines += ["", _CANNOT_READ.format(number)]
        elif index in inlined:
            lines += ["", texts[index]]
    # An entry without a valid number cannot be placed: one line, however many there are.
    if unplaced:
        lines += ["", _ONE_CANNOT_READ]
    return "\n".join(lines)
