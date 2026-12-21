"""The owner rules of a card in its worker context, read with the card and its attachments in one snapshot.

The one live hook of ``kanban_db.build_worker_context``. The section is ``owner_rules.owner_rules_section`` as it
stands, read only for the card the worker was spawned for (the own-card guard of the findings). The card, its
attachment list and its rule index come from ONE SQLite read snapshot, so a rule that commits meanwhile is in the
context wholly (row, listing and section) or not at all: inside a transaction the caller holds already, which stays
open; otherwise inside a read transaction opened and ended here. Nothing is written. An error of the rule reader (a
board that cannot be told, a database error) is raised as it is, never turned into a context without rules.
"""

from __future__ import annotations

import sqlite3
from typing import Any


def read_card_with_owner_rules(
    conn: sqlite3.Connection, task_id: str, *, inline_allowed: bool,
) -> tuple[Any, list, str]:
    """``(task or None, attachments, section)`` of *task_id*; the section is "" without rules or off the own card."""
    from hermes_cli import kanban_db as kb
    from hermes_cli.owner_rules import owner_rules_section  # late: that module imports the kernel at module level

    own_transaction = not conn.in_transaction
    if own_transaction:
        conn.execute("BEGIN")
    try:
        task = kb.get_task(conn, task_id)
        attachments = kb.list_attachments(conn, task_id)
        section = owner_rules_section(conn, task_id) if inline_allowed and task is not None else ""
    finally:
        if own_transaction and conn.in_transaction:
            conn.execute("ROLLBACK")  # a read keeps nothing
    return task, attachments, section
