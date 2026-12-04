"""Up to two owner-added files admit only themselves at the kernel's scope checks; writes nothing.

One addition is one or two files. Each file is the path of its own ``owned_path_added`` event, and the files
are the last entries of the card's list, in the order the events were written. The two events of a two-file
addition both carry ``addition_size`` 2 and one stop reference, and are read only together: a pair that the
kernel's cleanup cut in two is refused. A one-file addition is one event with a stop reference, and a repeat
of it is refused. Events of only a path, as an earlier version stored them, give their one path once. The
cleanup removes a finished card's history, these records included, 30 days after its end, so a card that is
reopened later reads the added files as prefixes again (accepted by the owner).
"""

from __future__ import annotations

import json
import sqlite3

ADDITION_SIZE_KEY = "addition_size"

_MISSING = object()


def _read_event(raw: bytes | None, damaged: list) -> tuple[str | None, str | None, bool, object]:
    """What one event says: its path (None when it names none), its stop reference as canonical text (None
    when the key is missing), whether that stop reference is a non-empty string, and its addition size
    (``_MISSING`` when the key is missing)."""
    # The hooks only record what they saw: the one refusal is decided after every event.
    try:
        payload = json.loads(
            str(raw, "utf-8"),
            parse_constant=damaged.append,
            object_pairs_hook=lambda pairs: (
                dict(pairs) if len(dict(pairs)) == len(pairs) else damaged.append(pairs)
            ),
        )
    except (TypeError, ValueError, RecursionError):
        return None, None, False, _MISSING
    if not isinstance(payload, dict):
        return None, None, False, _MISSING
    path = payload.get("path")
    stop = payload.get("stop_ref", _MISSING)
    # Canonical text keeps 1, 1.0 and true apart, and null apart from a missing key.
    stop_key = None if stop is _MISSING else json.dumps(stop, sort_keys=True)
    return (
        path if isinstance(path, str) and path else None,
        stop_key,
        isinstance(stop, str) and stop != "",
        payload.get(ADDITION_SIZE_KEY, _MISSING),
    )


def granted_files(conn: sqlite3.Connection, task_id: str) -> frozenset[str]:
    """The card's owner-added files, one or two; a record that is damaged or doubtful refuses."""
    # Late imports: kanban_db imports this module at its top, so a top-level import would loop.
    from hermes_cli import kanban_db
    from hermes_cli.kanban_added_test_file import OWNED_PATH_ADDED_EVENT_KIND

    # Store errors at both queries propagate: an empty set would read the added files as prefixes.
    events = conn.execute(
        # CAST to BLOB: the driver raises on TEXT that is not UTF-8, before it could be refused.
        # ORDER BY id: unordered, SQLite follows the created_at index, and the id is the order of writing.
        "SELECT CAST(payload AS BLOB) FROM task_events WHERE task_id = ? AND kind = ? ORDER BY id",
        (task_id, OWNED_PATH_ADDED_EVENT_KIND),
    ).fetchall()
    if not events:
        return frozenset()

    damaged: list = []
    paths, stops, are_text, sizes = [], [], [], []
    for event in events:
        path, stop, is_text, size = _read_event(event[0], damaged)
        paths.append(path)
        stops.append(stop)
        are_text.append(is_text)
        sizes.append(size)

    row = conn.execute(
        "SELECT CAST(owned_paths AS BLOB) FROM tasks WHERE id = ?", (task_id,)
    ).fetchone()
    try:
        owned = kanban_db._decode_owned_paths(str(row[0], "utf-8")) if row is not None else None
    except (TypeError, ValueError, RecursionError):
        owned = None

    # The owner's files are appended to the list: any other path would admit more than was added.
    if any(size is not _MISSING for size in sizes):
        # A pair: two events, each with the whole number 2, two paths and one non-empty stop reference.
        files = paths
        whole = (
            all(type(size) is int and size == 2 for size in sizes)
            and len(paths) == 2
            and paths[0] != paths[1]
            and len(set(stops)) == 1
            and all(are_text)
        )
    elif any(stop is not None for stop in stops):
        # One event with a stop reference: a repeat or a second file is damage, not another grant.
        files = paths
        whole = len(paths) == 1
    else:
        # Events of only a path: repeats of one file are one grant.
        files = list(dict.fromkeys(paths))
        whole = len(files) == 1
    if (
        damaged
        or None in paths
        or not owned
        or "." in owned
        or not whole
        or owned[-len(files):] != files
    ):
        raise kanban_db.WorktreeScopeError("an owner-added path of this card could not be read")
    return frozenset(files)


def outside_paths(paths: list[str], owned: list[str], granted: frozenset[str]) -> list[str]:
    """The ``paths`` outside the card's ownership, in order; a granted path admits only itself."""
    from hermes_cli import kanban_db

    rest = [path for path in owned if path not in granted] if granted else owned
    return [
        path for path in paths if path not in granted and not kanban_db._path_is_owned(path, rest)
    ]
