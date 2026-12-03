"""Add the one test file the owner allowed to the owned paths of a stopped card; runs in the caller's transaction."""

from __future__ import annotations

import json
import sqlite3

from hermes_cli import kanban_db as kb
from hermes_cli.kanban_added_test_file import OWNED_PATH_ADDED_EVENT_KIND

ADDED_LINE_PREFIX = "Owner added one owned path: "


def added_line(path: str, blob: str) -> str:
    """The last line of the comment the answer leaves on a card it added *path* to, at the blob *blob* of the card's base."""
    return f"{ADDED_LINE_PREFIX}{path}, at blob {blob} of the card's base. Change only that file beyond your earlier work."


def add_owned_path(
    conn: sqlite3.Connection, task_id: str, path: str, *, blob: str, stop_ref: str, actor: str, added_at: str,
) -> bool:
    """Add *path* to the end of the owned paths of the blocked card *task_id* and record one event; True when it was added.

    Opens no transaction. False, and nothing written, when the card does not take the path: it is not blocked, its
    list is no list, is empty, holds the path or cannot end with it, or it had a path added before (only its
    ``owned_path_added`` event shows that); or when the one update, guarded by the list it read, changes no row.

    Accepted limit (the owner's decision of 2026-12-03, not a finding): after the normal history cleanup
    (``kb.gc_events``) removed the ``owned_path_added`` event of a finished or archived card, a reopened card can
    receive a second test file, and no code tries to prevent it.
    """
    row = conn.execute("SELECT owned_paths, status FROM tasks WHERE id = ?", (task_id,)).fetchone()
    if row is None or row[1] != "blocked":
        return False
    old = row[0]
    held = kb._decode_owned_paths(old)
    # An empty list is a card that may change no file: it is never widened.
    if not held or path in held:
        return False
    if conn.execute(
        "SELECT 1 FROM task_events WHERE task_id = ? AND kind = ? LIMIT 1", (task_id, OWNED_PATH_ADDED_EVENT_KIND),
    ).fetchone():
        return False
    try:
        widened = kb.normalize_owned_paths(held + [path])
    except ValueError:
        return False
    # The kernel grants an added file only as the path of the event and the last entry of the list.
    if widened != held + [path]:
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
