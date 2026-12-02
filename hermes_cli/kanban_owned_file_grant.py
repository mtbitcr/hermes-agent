"""An owner-added path admits only itself at the kernel's scope checks; writes nothing.

The kernel's cleanup removes a finished card's history, this record included, 30 days after its
end, so a card that is reopened later reads the added file as a prefix again (accepted by the
owner).
"""

from __future__ import annotations

import json
import sqlite3


def granted_files(conn: sqlite3.Connection, task_id: str) -> frozenset[str]:
    """The card's owner-added path, if it has one; a record that is damaged or doubtful refuses."""
    # Late imports: kanban_db imports this module at its top, so a top-level import would loop.
    from hermes_cli import kanban_db
    from hermes_cli.kanban_added_test_file import OWNED_PATH_ADDED_EVENT_KIND

    # Store errors at both queries propagate: an empty set would read the added path as a prefix.
    events = conn.execute(
        # CAST to BLOB: the driver raises on TEXT that is not UTF-8, before it could be refused.
        "SELECT CAST(payload AS BLOB) FROM task_events WHERE task_id = ? AND kind = ?",
        (task_id, OWNED_PATH_ADDED_EVENT_KIND),
    ).fetchall()
    if not events:
        return frozenset()

    # The hooks only record what they saw: the one refusal below is decided after every event.
    damaged = []
    paths = set()
    for event in events:
        try:
            payload = json.loads(
                str(event[0], "utf-8"),
                parse_constant=damaged.append,
                object_pairs_hook=lambda pairs: (
                    dict(pairs) if len(dict(pairs)) == len(pairs) else damaged.append(pairs)
                ),
            )
        except (TypeError, ValueError, RecursionError):
            payload = None
        path = payload.get("path") if isinstance(payload, dict) else None
        paths.add(path if isinstance(path, str) and path else None)

    row = conn.execute(
        "SELECT CAST(owned_paths AS BLOB) FROM tasks WHERE id = ?", (task_id,)
    ).fetchone()
    try:
        owned = kanban_db._decode_owned_paths(str(row[0], "utf-8")) if row is not None else None
    except (TypeError, ValueError, RecursionError):
        owned = None

    # The owner's path is appended to the list: any other path would admit more than was added.
    if damaged or not owned or "." in owned or paths != {owned[-1]}:
        raise kanban_db.WorktreeScopeError("an owner-added path of this card could not be read")
    return frozenset(paths)


def outside_paths(paths: list[str], owned: list[str], granted: frozenset[str]) -> list[str]:
    """The ``paths`` outside the card's ownership, in order; a granted path admits only itself."""
    from hermes_cli import kanban_db

    rest = [path for path in owned if path not in granted] if granted else owned
    return [
        path for path in paths if path not in granted and not kanban_db._path_is_owned(path, rest)
    ]
