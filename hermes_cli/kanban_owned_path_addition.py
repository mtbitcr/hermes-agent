"""Add the one or two test files the owner allowed to the owned paths of a stopped card; runs in the caller's transaction."""

from __future__ import annotations

import json
import sqlite3

from hermes_cli import kanban_db as kb
from hermes_cli.kanban_added_test_file import OWNED_PATH_ADDED_EVENT_KIND
from hermes_cli.kanban_owned_file_grant import ADDITION_SIZE_KEY

ADDED_LINE_PREFIX = "Owner added one owned path: "


def added_line(path: str, blob: str) -> str:
    """The last line of the comment the answer leaves on a card it added *path* to, at the blob *blob* of the card's base."""
    return f"{ADDED_LINE_PREFIX}{path}, at blob {blob} of the card's base. Change only that file beyond your earlier work."


def _add_owned_paths(
    conn: sqlite3.Connection, task_id: str, paths: list[str] | tuple[str, ...],
    blobs: list[str] | tuple[str, ...], *, stop_ref: str, actor: str, added_at: str, largest_start: int,
) -> bool:
    """The writer of both routes: the guards, the one conditional update and the events, for a card whose owned list
    holds at most *largest_start* entries before the addition. The events of two paths carry ``addition_size``."""
    if not (
        isinstance(paths, (list, tuple))
        and len(paths) in (1, 2)
        and all(isinstance(path, str) for path in paths)
        and len(set(paths)) == len(paths)
        and isinstance(blobs, (list, tuple))
        and len(blobs) == len(paths)
    ):
        return False
    row = conn.execute("SELECT owned_paths, status FROM tasks WHERE id = ?", (task_id,)).fetchone()
    if row is None or row[1] != "blocked":
        return False
    old = row[0]
    held = kb._decode_owned_paths(old)
    # An empty list is a card that may change no file: it is never widened.
    if not held or len(held) > largest_start or any(path in held for path in paths):
        return False
    if conn.execute(
        "SELECT 1 FROM task_events WHERE task_id = ? AND kind = ? LIMIT 1", (task_id, OWNED_PATH_ADDED_EVENT_KIND),
    ).fetchone():
        return False
    wanted = held + list(paths)
    try:
        widened = kb.normalize_owned_paths(wanted)
    except ValueError:
        return False
    # The kernel grants added files only as the paths of the events and the last entries of the list.
    if widened != wanted:
        return False
    changed = conn.execute(
        "UPDATE tasks SET owned_paths = ? WHERE id = ? AND owned_paths = ? AND status = 'blocked'",
        (json.dumps(widened), task_id, old),
    )
    if changed.rowcount != 1:
        return False
    for path, blob in zip(paths, blobs):
        event = {"path": path, "blob": blob, "stop_ref": stop_ref, "actor": actor, "added_at": added_at}
        if len(paths) == 2:
            event[ADDITION_SIZE_KEY] = len(paths)
        kb._append_event(conn, task_id, OWNED_PATH_ADDED_EVENT_KIND, event)
    return True


def add_owned_paths(
    conn: sqlite3.Connection, task_id: str, paths: list[str] | tuple[str, ...], *,
    blobs: list[str] | tuple[str, ...], stop_ref: str, actor: str, added_at: str,
) -> bool:
    """Add one or two *paths* to the end of the owned paths of the blocked card *task_id*, in their order, and record
    one event per path, each with its own blob; True when they were added.

    The two events of two paths both carry ``addition_size`` 2, which lets the kernel refuse a pair of which only one
    event is left; the event of one path has no such key and is the event of ``add_owned_path``.

    Opens no transaction. False, and nothing written or read, for an input that is not a list or tuple of one or two
    distinct strings with a list or tuple of as many blobs. False, and nothing written, when the card does not take the
    paths: it is not blocked, its list is no list, is empty, holds more than 62 entries (``kb._MAX_OWNED_PATHS`` less
    two), holds one of the paths or cannot end with them (the store must keep each path as given: a directory, a
    pattern, a path leaving the repository or ``.git`` is refused), or it had paths added before (only its
    ``owned_path_added`` events show that); or when the one update, guarded by the list it read, changes no row. A
    failing read or write of the store propagates: the caller's rollback leaves no half of an addition.

    Accepted limit (the owner's decision of 2026-12-03, not a finding): after the normal history cleanup
    (``kb.gc_events``) removed the ``owned_path_added`` events of a finished or archived card, a reopened card can
    receive a second addition of test files, and no code tries to prevent it.
    """
    return _add_owned_paths(
        conn, task_id, paths, blobs, stop_ref=stop_ref, actor=actor, added_at=added_at,
        largest_start=kb._MAX_OWNED_PATHS - 2,
    )


def add_owned_path(
    conn: sqlite3.Connection, task_id: str, path: str, *, blob: str, stop_ref: str, actor: str, added_at: str,
) -> bool:
    """Add *path* to the end of the owned paths of the blocked card *task_id* and record one event; True when it was added.

    The guards are those of ``add_owned_paths`` with one path, except that the card's list may hold 63 entries
    (``kb._MAX_OWNED_PATHS`` less one): the last place of the store's limit stays usable.
    """
    return _add_owned_paths(
        conn, task_id, [path], [blob], stop_ref=stop_ref, actor=actor, added_at=added_at,
        largest_start=kb._MAX_OWNED_PATHS - 1,
    )
