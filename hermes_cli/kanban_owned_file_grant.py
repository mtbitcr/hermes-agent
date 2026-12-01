"""An owner-added path admits only itself at the kernel's scope checks; writes nothing."""

from __future__ import annotations

import json
import sqlite3


def granted_files(conn: sqlite3.Connection, task_id: str) -> frozenset[str]:
    """The ``path`` of each owner-added-path event of the card; a damaged payload refuses."""
    # Late imports: kanban_db imports this module at its top, so a top-level import would loop.
    from hermes_cli import kanban_db
    from hermes_cli.kanban_added_test_file import OWNED_PATH_ADDED_EVENT_KIND

    # A store error is not caught here: an empty set would read the added path as a prefix.
    rows = conn.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND kind = ?",
        (task_id, OWNED_PATH_ADDED_EVENT_KIND),
    ).fetchall()
    granted = set()
    for row in rows:
        try:
            payload = json.loads(row[0])
        except (TypeError, ValueError, RecursionError):
            payload = None
        path = payload.get("path") if isinstance(payload, dict) else None
        if not isinstance(path, str) or not path:
            raise kanban_db.WorktreeScopeError("an owner-added path of this card could not be read")
        granted.add(path)
    return frozenset(granted)


def outside_paths(paths: list[str], owned: list[str], granted: frozenset[str]) -> list[str]:
    """The ``paths`` outside the card's ownership, in order; a granted path admits only itself."""
    from hermes_cli import kanban_db

    rest = [path for path in owned if path not in granted] if granted else owned
    return [
        path for path in paths if path not in granted and not kanban_db._path_is_owned(path, rest)
    ]
