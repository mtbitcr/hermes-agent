"""A follow-on card never starts with more than its source card was allowed: without a readable file list it is read-only."""

from __future__ import annotations

import sqlite3


def is_follow_on(conn: sqlite3.Connection, task_id: str) -> bool:
    """Whether a kernel ``review_followup_recorded`` event names this card: a rework item or a delivery's follow-on card."""
    return conn.execute(
        "SELECT 1 FROM task_events WHERE kind = 'review_followup_recorded' AND CASE WHEN json_valid(payload) "
        "THEN json_extract(payload, '$.followup_task_id') END = ? LIMIT 1",
        (task_id,),
    ).fetchone() is not None


def bound_unproven_start(conn: sqlite3.Connection, task_id: str) -> None:
    """In the claim's write transaction: a ready follow-on card whose file list is missing or unreadable, which the
    kernel would otherwise take for the whole repository, is made read-only. The card is read here, after the claim has
    corrected the list of a read-only role, so that one start writes one event."""
    from hermes_cli import kanban_db as kb  # late: kanban_db imports this module at its top

    card = conn.execute(
        "SELECT assignee, owned_paths FROM tasks WHERE id = ? AND status = 'ready' AND task_kind = 'work'",
        (task_id,),
    ).fetchone()
    if card is None or kb._decode_owned_paths(card["owned_paths"]) is not None or not is_follow_on(conn, task_id):
        return
    conn.execute(
        "UPDATE tasks SET owned_paths = '[]', integrates_parent_heads = 0 "
        "WHERE id = ? AND status = 'ready' AND task_kind = 'work'",
        (task_id,),
    )
    kb._append_event(conn, task_id, "read_only_scope_enforced",
                     {"source": "claim", "assignee": card["assignee"], "reason": "follow_on_scope_unproven"})
