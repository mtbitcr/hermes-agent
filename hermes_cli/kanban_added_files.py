"""Check the one or two files that an owner answer may add to a card a delivery or its own review sent back; reads the store and git, writes nothing."""

from __future__ import annotations

import dataclasses
import json
import sqlite3
from typing import Any, Callable, Optional

from hermes_cli import kanban_added_test_file as single
from hermes_cli import kanban_db as kb

SENTENCES = {
    "unknown_card": "This card cannot be found, so no files can be added to it.",
    "no_write_scope": "This card may not change any file, so no files can be added to it.",
    "whole_repository": "This card already covers the whole project, so no files need to be added.",
    "not_a_return_card": "This card was not made to carry on a delivery that was sent back, so no files can be added to it.",
    "not_one_or_two_files": "Only one or two different files can be added to a card, so none were added.",
    "not_canonical": "A file is not named as one plain file of this project, so none were added.",
    "denied_path": "A file is one that this kind of answer may never open for changes, so none were added.",
    "already_owned": "This card already owns one of these files, so nothing was added.",
    "earlier_addition": "This card has already had files added, so no more can be added.",
    "earlier_no": "The owner has already said no to more files for this card, so none can be added.",
    "too_many_owned_paths": "This card already owns as many files as a card may own, so none were added.",
    "held_by_open_card": "Another open card of this project already owns one of these files, so none were added.",
    "not_at_base": "A file is not a plain file of this project as the card began, so none were added.",
    "review_run": "This work is in a review, so no files can be added to it.",
    "ok": "These files are plain files of this project as the card began, so they can be added to this card.",
}

ADDED_LINE_PREFIX = "Owner added these owned paths: "

_DENIED_FOLDERS = (".github", "tests/fork_freeze")
_DENIED_FILE = "hermes_cli/kanban_delivery_policy.json"


@dataclasses.dataclass(frozen=True)
class AddedFilesCheck:
    ok: bool
    code: str
    blobs: tuple[str, ...] = ()


def added_line(paths: list[str] | tuple[str, ...], blobs: list[str] | tuple[str, ...]) -> str:
    """The last line of the comment the answer leaves on a card it added *paths* to, each at its blob of the card's base."""
    entries = "; ".join(f"{path}, at blob {blob} of the card's base" for path, blob in zip(paths, blobs))
    return f"{ADDED_LINE_PREFIX}{entries}. Change only those files beyond your earlier work."


def is_one_or_two_files(paths: Any) -> bool:
    """Whether *paths* is a list of one or two different strings: the form a JSON list gives."""
    return (
        isinstance(paths, list)
        and len(paths) in (1, 2)
        and all(isinstance(path, str) for path in paths)
        and len(set(paths)) == len(paths)
    )


def _denied(path: str) -> bool:
    return path == _DENIED_FILE or any(path == folder or path.startswith(f"{folder}/") for folder in _DENIED_FOLDERS)


def _made_as_return_card(conn: sqlite3.Connection, task_id: str) -> bool:
    """Whether the kernel's own events show that Raphael made the card as the update card of a delivery, or as the
    continuation of one of the delivered heads of a card it is a child of."""
    if conn.execute(
        "SELECT 1 FROM task_events WHERE kind = 'delivery_updated' AND CASE WHEN json_valid(payload) THEN "
        "CASE WHEN json_type(payload, '$.update_task_id') = 'text' THEN json_extract(payload, '$.update_task_id') END "
        "END = ? LIMIT 1",
        (task_id,),
    ).fetchone():
        return True
    recorded = conn.execute(
        "SELECT e.task_id, e.payload FROM task_events AS e"
        " JOIN task_links AS l ON l.parent_id = e.task_id AND l.child_id = ?"
        " WHERE e.kind = 'review_followup_recorded' AND CASE WHEN json_valid(e.payload) THEN"
        " CASE WHEN json_type(e.payload, '$.followup_task_id') = 'text' THEN json_extract(e.payload, '$.followup_task_id') END"
        " END = ?",
        (task_id, task_id),
    ).fetchall()
    for source, payload in recorded:
        identity = json.loads(payload).get("identity")
        heads = conn.execute(
            "SELECT pull_request_head FROM kanban_deliveries WHERE source_task_id = ? AND pull_request_head IS NOT NULL",
            (source,),
        ).fetchall()
        if any(
            identity == kb._review_followup_identity_key(reviewed_task_id=source, candidate=f"{head} continuation")
            for (head,) in heads
        ):
            return True
    return False


def _earlier_no(conn: sqlite3.Connection, task_id: str) -> bool:
    """Whether the card's own events hold a No (choice 2) answered to a files stop: each answered event belongs to the
    newest declared event of the card before it."""
    # Late import: owner_questions imports this module when it declares and answers a files stop.
    from hermes_cli.owner_questions import ANSWERED_EVENT, DECLARED_EVENT

    files_stop = False
    for kind, payload in conn.execute(
        "SELECT kind, payload FROM task_events WHERE task_id = ? AND kind IN (?, ?) ORDER BY id",
        (task_id, DECLARED_EVENT, ANSWERED_EVENT),
    ).fetchall():
        try:
            body = json.loads(payload)
        except (TypeError, ValueError):
            continue
        if not isinstance(body, dict):
            continue
        if kind == DECLARED_EVENT:
            files_stop = body.get("stop") == "files"
        elif files_stop and body.get("choice") == 2:
            return True
    return False


def _refused(code: str) -> AddedFilesCheck:
    return AddedFilesCheck(False, code)


def held_by_open_card(conn: sqlite3.Connection, task_id: str, project_id: Optional[str], paths: list[str] | tuple[str, ...]) -> bool:
    """Whether another open card of the project owns one of *paths* now; a card with no project has no other card."""
    return bool(project_id) and any(single._held_by_open_card(conn, task_id, project_id, path) for path in paths)


def check_added_files(
    conn: sqlite3.Connection,
    task_id: str,
    paths: list[str] | tuple[str, ...],
    read_base_entry: Optional[Callable[[str, str, str], Optional[tuple[str, str]]]] = None,
) -> AddedFilesCheck:
    """Run the checks in order; the first that fails gives its code, else ``ok`` and the blob ids in the order of *paths*.

    Git is the last read: a refusal of an earlier check never runs it.
    """
    if not is_one_or_two_files(paths):
        return _refused("not_one_or_two_files")
    row = conn.execute(
        "SELECT owned_paths, project_id, base_commit, workspace_path FROM tasks WHERE id = ?",
        (task_id,),
    ).fetchone()
    if row is None:
        return _refused("unknown_card")
    raw_owned, project_id, base_commit, worktree = row
    owned = kb._decode_owned_paths(raw_owned)
    if owned == []:
        return _refused("no_write_scope")
    if owned is None or "." in owned:
        return _refused("whole_repository")
    # A review returns the card itself, not a new card made to carry it on, so only the card's own events show it.
    if not _made_as_return_card(conn, task_id) and not conn.execute(
        "SELECT 1 FROM task_events WHERE task_id = ? AND kind = 'changes_requested' LIMIT 1",
        (task_id,),
    ).fetchone():
        return _refused("not_a_return_card")
    if not all(single._is_canonical(path) for path in paths):
        return _refused("not_canonical")
    if any(_denied(path) for path in paths):
        return _refused("denied_path")
    if any(kb._path_is_owned(path, owned) for path in paths):
        return _refused("already_owned")
    if conn.execute(
        "SELECT 1 FROM task_events WHERE task_id = ? AND kind = ? LIMIT 1",
        (task_id, single.OWNED_PATH_ADDED_EVENT_KIND),
    ).fetchone():
        return _refused("earlier_addition")
    if _earlier_no(conn, task_id):
        return _refused("earlier_no")
    if len(owned) + len(paths) > kb._MAX_OWNED_PATHS:
        return _refused("too_many_owned_paths")
    if held_by_open_card(conn, task_id, project_id, paths):
        return _refused("held_by_open_card")
    if not base_commit or not worktree:
        return _refused("not_at_base")
    if read_base_entry is None:
        read_base_entry = single._git_read_base_entry
    blobs = []
    for path in paths:
        entry = read_base_entry(worktree, base_commit, path)
        if entry is None or entry[0] != single._PLAIN_FILE_MODE:
            return _refused("not_at_base")
        blobs.append(entry[1])
    return AddedFilesCheck(True, "ok", tuple(blobs))
