"""Add the one test file the owner allowed to the owned paths of a stopped card; runs in the caller's transaction."""

from __future__ import annotations

import json
import sqlite3

from hermes_cli import kanban_db as kb
from hermes_cli.kanban_added_test_file import OWNED_PATH_ADDED_EVENT_KIND


def add_owned_path(
    conn: sqlite3.Connection, task_id: str, path: str, *, blob: str, stop_ref: str, actor: str, added_at: str,
) -> bool:
    """Add *path* to the end of the owned paths of the blocked card *task_id* and record one event; True when it was added.

    Opens no transaction. False, and nothing written, when the card does not take the path, or when the one update, guarded by the list it read, changes no row.
    """
    row = conn.execute("SELECT owned_paths, status FROM tasks WHERE id = ?", (task_id,)).fetchone()
    if row is None or row[1] != "blocked":
        return False
    old = row[0]
    held = kb._decode_owned_paths(old)
    if not isinstance(held, list) or path in held:
        return False
    try:
        widened = kb.normalize_owned_paths(held + [path])
    except ValueError:
        return False
    if path not in widened:
        return False
    changed = conn.execute(
        "UPDATE tasks SET owned_paths = ? WHERE id = ? AND owned_paths = ? AND status = 'blocked'",
        (json.dumps(widened), task_id, old),
    )
    if changed.rowcount != 1:
        return False
    kb._append_event(
        conn, task_id, OWNED_PATH_ADDED_EVENT_KIND,
        {"path": path, "blob": blob, "stop_ref": stop_ref, "actor": actor, "added_at": added_at},
    )
    return True
