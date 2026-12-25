"""A change the merge queue parked only because its time ran out: one return to the end of the queue by itself, then
one question to the owner for each later time.

The queue ledger (:mod:`hermes_cli.kanban_delivery_admission`) parks a holder with ``progress_deadline`` when its turn
is over. On each queue pass this module says which of those entries go back to the end of the queue. A change goes
back only while nothing but the time parked it. It never gets the place directly: it waits behind every queued change
and passes the same grant, check, review and merge rules as any other.

Each return is recorded in ``admission_deadline_returns``, in the ledger transaction that queues the entry, so a restart
or a second pass finds it. The next time the same approval runs out of time, one card on the change's board, which no
worker ever runs, carries the question. Its key names the parked turn, so one turn has one question. A worker can give a
card of its own the same key, so only a card the queue made is the question. It closes without a return when the change
is no longer valid. A new approval has no record and starts again.
"""

from __future__ import annotations

import contextlib
import json
import logging
import sqlite3
import time
from pathlib import Path
from typing import Iterator, Optional

from hermes_cli import kanban_db as kb

logger = logging.getLogger(__name__)

REASON = "progress_deadline"
RETURNED = "deadline_returned"  # the reason of an entry queued again
_KEY = "deadline:{source}:{generation}:{granted}"
_RETURN = 1  # the owner's answer that gives one more turn (hermes_cli.owner_questions.DEADLINE_CHOICES)
_CLOSED = ("done", "archived")
# An extra table of the ledger at its present version: the version before this one neither reads nor refuses it.
_TABLE = ("CREATE TABLE IF NOT EXISTS admission_deadline_returns (board TEXT NOT NULL, source_task_id TEXT NOT NULL, "
          "approval_run_id INTEGER NOT NULL, generation INTEGER NOT NULL, returned_at INTEGER NOT NULL, "
          "PRIMARY KEY (board, source_task_id, approval_run_id, generation))")


# --- the record of the returns, in the queue ledger ----------------------------------------------------------------

def record(conn: sqlite3.Connection, entry: dict, approval: int, now: int) -> None:
    """Inside the ledger transaction that queued ``entry`` again."""
    conn.execute(_TABLE)
    conn.execute("INSERT INTO admission_deadline_returns VALUES (?, ?, ?, ?, ?)",
                 (entry["board"], entry["source_task_id"], approval, entry["generation"], now))


def returned(conn: sqlite3.Connection, entry, since: Optional[int]) -> bool:
    """The change went back to the queue on the approval numbered ``since`` or a later one."""
    if conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'admission_deadline_returns'").fetchone() is None:
        return False
    return conn.execute("SELECT 1 FROM admission_deadline_returns WHERE board = ? AND source_task_id = ? "
                        "AND approval_run_id >= ?", (entry["board"], entry["source_task_id"], since)).fetchone() is not None


# --- which parked changes go back ----------------------------------------------------------------------------------

def _store(board: str) -> Path:
    """The store of a change's board. A board that is no longer registered has none, and opening none would open the
    board of this process instead."""
    from hermes_cli import kanban_delivery_admission as admission

    path = admission.board_store(board)
    if path is None:
        raise admission.Unresolved(f"board {board} is not registered")
    return path


def _late(entry: dict) -> bool:
    return (entry["state"], entry["reason"]) == ("parked", REASON)


def released(repository: str) -> list:
    """``(entry, approval)`` of each entry of ``repository`` parked for its time that goes back to the end of the queue
    now: the first time for its approval by itself, later on the owner's answer. Asks the owner about each other one
    that is still parked as it was read, and closes the question about one that is no longer valid."""
    from hermes_cli import kanban_delivery_admission as admission

    with admission._ledger() as conn:
        late = [entry for entry in admission._entries(conn, repository) if _late(entry)]
    found = []
    for entry in late:
        try:
            card, choice = _question(entry)
            if choice not in (None, _RETURN):
                continue  # the owner left it out: only a new version, whose turn has another key, brings it back
            valid, approval = _standing(entry)
            if valid is False and card is not None and card["status"] not in _CLOSED:
                with kb.connect_closing(db_path=_store(entry["board"])) as conn:
                    kb.archive_task(conn, card["id"])
            if not valid:
                continue
            with admission._ledger() as conn:
                again = returned(conn, entry, approval)
                # Read after the record, never before it: another pass may return this same turn meanwhile, which takes
                # it out of ``parked`` in the transaction that records it. In the other order, a return between the two
                # reads would pass for one of an earlier turn. In _ask, this read would wait with the board locked.
                parked = conn.execute(
                    "SELECT 1 FROM admission WHERE id = ? AND state = ? AND reason = ? AND delivery_id = ? "
                    "AND generation = ?", (entry["id"], entry["state"], entry["reason"], entry["delivery_id"],
                                           entry["generation"])).fetchone()
            if not again or choice == _RETURN:
                found.append((entry, approval))
            elif card is None and parked is not None:
                _ask(entry)
        except Exception as error:  # a read or write that failed decides nothing: the next pass reads again
            logger.warning("kanban delivery deadline: %s entry %s stays parked this pass: %s", repository, entry["id"],
                           type(error).__name__)
    return found


def _standing(entry: dict) -> tuple:
    """``(valid, approval)`` of a turn that ran out of time. True: nothing but the time parked it; with time left its row
    would keep the slot by every other rule, the kernel proves its approval for its commit, and its pull request, if it
    has one, is open there. False: its approval, its commit or its pull request is no longer valid. None: not decided
    now, because a pause or another rule holds it, or something did not answer.

    ``approval`` is the number of the approval in force, which a return counts for. The row of a published version keeps
    the number of its first approval when the same version is approved again, so the source card is asked for it."""
    from hermes_cli import kanban_delivery as kd
    from hermes_cli import kanban_delivery_admission as admission

    row = admission._row(entry["board"], entry["delivery_id"])
    if row is None:
        return None, None
    if (row["approval_run_id"] != entry["approval_run_id"] or row["source_status"] in (None, "archived")
            or row["pull_request_state"] in (admission._MERGED, *admission._LEFT)):
        return False, None
    source, head = entry["source_task_id"], row["source_head"]
    with kb.connect_closing(db_path=_store(entry["board"])) as conn:
        facts = kd.approval_facts(conn, source, head)
        update = kd._clean_record(conn, source, head) or {}
        approval = conn.execute("SELECT run_id FROM task_events WHERE task_id = ? AND kind = 'completed' "
                                "ORDER BY id DESC LIMIT 1", (source,)).fetchone()
    if update.get("clean") is True:
        head = update.get("head")  # a clean update stands on the approval of the head it updated
    if (not facts["approved_by_review_lane"] or facts["reopened_after_approval"]
            or not facts["head_commit"] == facts["review_head"] == head):
        return False, None
    now = int(time.time())
    held = dict(entry, state="active", progress_until=now + 1)
    if (admission.unsettled(held, row) or admission._disposition(held, row, now) is not None
            or not admission._approved(entry["board"], row, updated=True)):
        return None, None
    return _open(entry, row), approval["run_id"]


def _open(entry: dict, row: dict) -> Optional[bool]:
    """The entry has no pull request, or GitHub shows it open at its head. False when GitHub shows it closed, which is
    recorded as always, or open at another commit; None for any other answer."""
    from hermes_cli import kanban_delivery as kd
    from hermes_cli import kanban_delivery_admission as admission
    from hermes_cli.kanban_delivery_github import GitHubTransport

    if row["pull_request_number"] is None:
        return True
    path = _store(entry["board"])
    published = admission._published_row(path, entry["delivery_id"])
    if published is None or admission.canonical(published["repository"]) != entry["repository"]:
        return None
    repository = published["repository"]
    github = GitHubTransport("read_checks", repository)
    pull = kd._pull(github, repository, published)
    if kd._open_at_head(github, repository, published, pull):
        return True
    if pull.get("number") != published["pull_request_number"]:
        return None
    if pull.get("state") == "open":
        shown = pull["head"].get("sha") if isinstance(pull.get("head"), dict) else None
        return False if isinstance(shown, str) and admission._SHA.fullmatch(shown) else None
    return False if kd._review_pull(path, github, repository, published)[1] is not None else None


# --- the question --------------------------------------------------------------------------------------------------

def _key(entry: dict) -> str:
    return _KEY.format(source=entry["source_task_id"], generation=entry["generation"], granted=entry["granted_at"])


def _question(entry: dict) -> tuple:
    """``(card, choice)`` of the question of this parked turn: its card, open or closed, and the owner's choice; None
    for what there is not."""
    from hermes_cli import kanban_delivery as kd
    from hermes_cli.owner_questions import ANSWERED_EVENT

    with kb.connect_closing(db_path=_store(entry["board"])) as conn:
        card = conn.execute("SELECT id, status FROM tasks WHERE idempotency_key = ? AND created_by = ?",
                            (_key(entry), kd._REVIEW_CREATOR)).fetchone()
        answer = conn.execute("SELECT payload FROM task_events WHERE task_id = ? AND kind = ? ORDER BY id DESC LIMIT 1",
                              (card["id"], ANSWERED_EVENT)).fetchone() if card is not None else None
    return card, json.loads(answer["payload"])["choice"] if answer is not None else None


def _ask(entry: dict) -> None:
    """One card with the question, made and held for the owner in one transaction of the change's board."""
    from hermes_cli import kanban_delivery as kd
    from hermes_cli.owner_questions import hold_for_deadline
    from hermes_cli.owner_workspace import owner_title

    with kb.connect_closing(db_path=_store(entry["board"])) as conn, kb.write_txn(conn):
        if conn.execute("SELECT 1 FROM tasks WHERE idempotency_key = ? AND created_by = ?",
                        (_key(entry), kd._REVIEW_CREATOR)).fetchone() is not None:
            return  # another pass asked meanwhile
        source = kb.get_task(conn, entry["source_task_id"])
        card = kb.create_task(conn, title=source.title.strip() or owner_title(source.title),
                              created_by=kd._REVIEW_CREATOR, board=entry["board"],
                              tenant=source.tenant, owned_paths=[])
        # Decisions lists a card by its project, and create_task drops one that the profile of this process does not
        # know: the change's own link is copied. The key is set here too: create_task would answer it with any open
        # card that already has it, whoever made that card.
        conn.execute("UPDATE tasks SET project_id = IFNULL(?, project_id), idempotency_key = ? WHERE id = ?",
                     (source.project_id, _key(entry), card))
        hold_for_deadline(conn, card)


def close_stale(repository: str) -> None:
    """Close each open question of ``repository`` whose turn is no longer parked: the change went back, a new version
    took its place, or it is done. The parked turns are read after the questions: a turn is parked before its question
    is made, so a question that another pass asks meanwhile is never taken for an old one."""
    from hermes_cli import kanban_delivery as kd
    from hermes_cli import kanban_delivery_admission as admission

    with admission._ledger() as conn:
        changes = {(entry["board"], entry["source_task_id"]) for entry in admission._entries(conn, repository)
                   if returned(conn, entry, 0)}
    for board, source in sorted(changes):
        try:
            with kb.connect_closing(db_path=_store(board)) as conn:
                cards = conn.execute(
                    "SELECT id, idempotency_key FROM tasks WHERE idempotency_key GLOB ? AND created_by = ? "
                    "AND status NOT IN (?, ?)", (_KEY.format(source=source, generation="*", granted="*"),
                                                 kd._REVIEW_CREATOR, *_CLOSED)).fetchall()
                if not cards:
                    continue
                with admission._ledger() as ledger:
                    parked = {_key(entry) for entry in admission._entries(ledger, repository) if _late(entry)}
                for card, key in cards:
                    if key not in parked:
                        kb.archive_task(conn, card)
        except Exception as error:
            logger.warning("kanban delivery deadline: a question about %s on board %s stays open this pass: %s", source,
                           board, type(error).__name__)


# --- the reviews the queue holds for the time ----------------------------------------------------------------------

def held_for_time(created_by, payload) -> bool:
    """A ``blocked`` event is the queue's own hold of a review whose change ran out of time. The queue releases it
    itself, so it is no question to the owner."""
    from hermes_cli import kanban_delivery as kd
    from hermes_cli.kanban_delivery_admission import _HELD

    try:
        reason = json.loads(payload or "{}").get("reason")
    except (ValueError, TypeError, AttributeError):
        return False
    return created_by == kd._REVIEW_CREATOR and reason == f"{_HELD} ({REASON})"


@contextlib.contextmanager
def uncounted(conn: sqlite3.Connection, card: str, reason: str) -> Iterator[None]:
    """A hold of the review ``card`` for the time is no failure of the card. Counted as one, a second hold would send it
    to triage, where the queue never releases it. The count of its other holds stays as it is."""
    if reason != REASON:
        yield
        return
    before = conn.execute("SELECT CASE WHEN block_kind = 'transient' THEN block_recurrences ELSE 0 END "
                          "FROM tasks WHERE id = ?", (card,)).fetchone()[0]
    conn.execute("UPDATE tasks SET block_recurrences = 0 WHERE id = ?", (card,))
    yield
    conn.execute("UPDATE tasks SET block_recurrences = ? WHERE id = ?", (before, card))
