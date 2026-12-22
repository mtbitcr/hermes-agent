"""The finished planning results of one Project, for a reader that asks by name.

Serves ``planning_results_v1`` on the Project snapshot: the list of finished
planning tasks and the text of the one task the request names. That text was
written by an agent and leaves the platform, so it is untrusted data: it is
cleaned before it is cut, and nothing here acts on it. This module only reads.
"""

from __future__ import annotations

import os
import re
import sqlite3
import stat
import unicodedata
from pathlib import Path
from typing import Iterable, Optional

from hermes_cli import kanban_db
from hermes_cli.owner_project_summary import PLANNING_ROLE
from hermes_cli.owner_workspace import (
    OwnerWorkspaceError,
    _listed_board_path,
    _open_read_only_sqlite,
    owner_title,
)

PLANNING_RESULTS_CAPABILITY = "planning_results_v1"

_MAX_TASKS = 200
# For all parts of one result together, counted after cleaning.
_MAX_CHARACTERS = 60_000
_REMOVED = "[removed]"

# The list and the one result share this filter, so no request can name a
# task that the list would not hold. Parameters: Project id, PLANNING_ROLE.
_FINISHED_PLANNING_TASK = (
    "project_id = ? AND task_kind = 'work' AND status = 'done' AND assignee = ?"
)

# The labels the platform writes for a worker of a planning task. On a file: the
# attach tools and the build machine's artifact tool (``agent``), a completion
# for its artifacts (``kanban_complete``) and the ``hermes`` command in the
# planner's run (its profile). On a comment: the comment tool (that profile too).
# The stored label alone decides, with two accepted limits: a text the owner
# stores under the planner's name is served, and a planner's file with another
# label is left out.
_PLANNER_FILE_LABELS = ("agent", "kanban_complete", PLANNING_ROLE)
_PLANNER_COMMENT_LABEL = PLANNING_ROLE
# A copy names its source on its row. Hermes before that column named it only
# in the ``attached`` event.
_PLANNER_FILES_SQL = (
    "SELECT a.stored_path FROM task_attachments a WHERE a.task_id = ? "
    "AND (LOWER(a.filename) LIKE '%.md' OR LOWER(a.filename) LIKE '%.txt') "
    f"AND a.uploaded_by IN ({', '.join('?' * len(_PLANNER_FILE_LABELS))}) "
    "AND a.source_attachment_id IS NULL AND NOT EXISTS ("
    "SELECT 1 FROM task_events e WHERE e.task_id = a.task_id AND e.kind = 'attached' "
    "AND json_extract(e.payload, '$.attachment_id') = a.id "
    "AND json_extract(e.payload, '$.source_attachment_id') IS NOT NULL) "
    "ORDER BY a.created_at DESC, a.id DESC"
)

# A host path starts where no path is open yet: a letter, a digit or a dot
# before its slash makes it the inside of a repository path or of a link. Only
# marks such as Markdown's ``**`` (kept, group 2), a flag such as ``-v`` or an
# escaped line break may stand there. It ends at a space, a quote or a list
# separator, without the punctuation of the sentence around it. A ``<name>``
# right after a separator stands for a part of the path.
#
# Such a letter is Latin, Greek or Cyrillic, or its accent, but not the signs
# × and ÷ among them. In many other scripts a host path may stand right behind
# a letter: they put no space between words, or they join small words to the
# next or the last one. There only a whole folder name between two slashes, the
# first one behind a name, is the inside of a path (kept, group 1). It holds no
# dot, because the text behind ``docs/a.md`` is a sentence and not a folder.
#
# Limits: a quoted path with a space inside is removed only up to the space
# (accepted by the owner). A first folder such as ``計画/etc/x.md`` is removed,
# because it cannot be told from a sentence. A sentence right behind a folder,
# as in ``src/appは/home/x``, stays whole, because it looks like a folder name.
_PLACEHOLDER = r"(?<=[\\/_\-])<[^\s<>\\/]+>"
# Many scripts write a vowel sign or an accent as a character of its own, and so
# does macOS. ``\w`` matches none of these Unicode marks. One wide range instead
# would also hold the Arabic comma and the danda, which end a name.
_NAME = r"\w\-" + "".join(
    char for char in map(chr, range(0x300, 0x10000)) if unicodedata.category(char).startswith("M")
)
_HOST_PATH = re.compile(
    rf"((?<=[{_NAME}.]/)[{_NAME}]+/)|"
    r"(?:(?<![A-Za-z0-9_.\-/\\)\]}*@%+$~#"
    r"\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u052f\u1e00-\u1fff])|(?<=\\[nrt]))"
    r"(-[A-Za-z]|[_\-)\]}*@%+$~#]*?)"
    r"(?:~(?:[A-Za-z_][A-Za-z0-9_.\-]*)?[\\/]"
    r"|[\\/]+(?:home|root|var|etc|opt|srv|mnt|Users)(?![A-Za-z0-9_\-]|\.[A-Za-z0-9_]))"
    rf"(?:(?:\\ |{_PLACEHOLDER}|[^\s\"'`<>|;,:])*"
    rf"(?:{_PLACEHOLDER}|[^\s\"'`<>|;,:.!?)\]}}*_~\\]))?"
)
# Hermes gave ids of four digits before it gave ids of eight.
_TASK_ID = re.compile(r"(?<![A-Za-z0-9])t_[0-9a-f]{4,}(?![A-Za-z0-9])")


def read_planning_results(project_id: str, board: str, requested: list[str]) -> dict:
    """Return the Project's finished planning tasks and the one result asked for.

    ``requested`` holds every ``planning_result`` value of the request. Unless
    that is exactly one id of a finished planning task of this Project,
    ``result`` is None: the answer never tells whether the task exists.
    """
    path = _listed_board_path(board)
    if not path.is_file():
        # The snapshot of a deleted Project outlives its board.
        return {"tasks": [], "omitted": 0, "result": None}
    conn = _open_read_only_sqlite(path, label="kanban.db")
    try:
        conn.execute("BEGIN")  # The list and the result show one state of the board.
        tasks, omitted = _finished_planning_tasks(conn, project_id)
        task = _requested_task(conn, project_id, requested)
        if task is not None:
            texts = _stored_texts(conn, task)
            files = [str(row["stored_path"]) for row in conn.execute(
                _PLANNER_FILES_SQL, (task["id"], *_PLANNER_FILE_LABELS),
            )]
    except sqlite3.Error as exc:
        raise OwnerWorkspaceError(
            "snapshot_unavailable", "the planning results could not be read"
        ) from exc
    finally:
        conn.close()
    result = None
    if task is not None:
        root = kanban_db.attachments_root(board=board).resolve()
        result = {"id": task["id"], "parts": _parts(texts, files, root)}
    return {"tasks": tasks, "omitted": omitted, "result": result}


def _finished_planning_tasks(
    conn: sqlite3.Connection, project_id: str,
) -> tuple[list[dict], int]:
    """The newest finished planning tasks, and how many more exist."""
    rows = conn.execute(
        "SELECT id, title, COUNT(*) OVER () AS total FROM tasks "
        f"WHERE {_FINISHED_PLANNING_TASK} "
        "ORDER BY completed_at DESC, created_at DESC, id DESC LIMIT ?",
        (project_id, PLANNING_ROLE, _MAX_TASKS),
    ).fetchall()
    tasks = [{"id": row["id"], "title": owner_title(row["title"])} for row in rows]
    return tasks, (rows[0]["total"] if rows else 0) - len(rows)


def _requested_task(
    conn: sqlite3.Connection, project_id: str, requested: list[str],
) -> Optional[sqlite3.Row]:
    # Every id is ASCII; other text may hold a lone surrogate, which SQLite refuses.
    if len(requested) != 1 or not requested[0].isascii():
        return None
    return conn.execute(
        f"SELECT id, result FROM tasks WHERE id = ? AND {_FINISHED_PLANNING_TASK}",
        (requested[0], project_id, PLANNING_ROLE),
    ).fetchone()


def _stored_texts(conn: sqlite3.Connection, task: sqlite3.Row) -> list[tuple[str, str]]:
    """The texts the board itself stores for ``task``, as (kind, text)."""
    texts = [
        ("summary", kanban_db.latest_summary(conn, task["id"])),
        ("result", task["result"]),
        *(
            ("comment", comment.body)
            for comment in kanban_db.list_comments(conn, task["id"])
            if comment.author == _PLANNER_COMMENT_LABEL
        ),
    ]
    return [(kind, text) for kind, text in texts if text]


def _parts(texts: list[tuple[str, str]], files: Iterable[str], root: Path) -> list[dict]:
    """Clean every text, then let the parts share the limit in their order."""
    parts: list[dict] = []
    room = _MAX_CHARACTERS
    for kind, stored in [*texts, *(("file", path) for path in files)]:
        if kind == "file":
            # Without room the text would be cut to nothing, so the file stays unread.
            stored = _read_file(stored, root) if room else None
        text = "" if stored is None else _clean(stored)
        parts.append({
            "kind": kind, "text": text[:room], "cut": stored is None or len(text) > room,
        })
        room -= len(parts[-1]["text"])
    return parts


def _read_file(stored_path: str, root: Path) -> Optional[str]:
    """The UTF-8 text of a regular file inside ``root``, or None when it has none to serve."""
    try:
        path = Path(stored_path).resolve(strict=True)
        path.relative_to(root)
        # The checked path holds no link. A pipe must not make the reader wait.
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
        with os.fdopen(fd, "rb") as file:
            info = os.fstat(fd)
            limit = kanban_db.KANBAN_ATTACHMENT_MAX_BYTES
            if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
                return None
            data = file.read(limit + 1)
        return data.decode("utf-8") if len(data) <= limit else None
    except (OSError, ValueError, RuntimeError):
        # Missing, unreadable, outside the folder, a link loop, or not UTF-8.
        return None


def _clean(text: str) -> str:
    """Replace every key line, host path and task id in ``text`` by its mark."""
    from agent.redact import redact_sensitive_text
    from tools.ansi_strip import sanitize_display_text, strip_default_ignorables
    from tools.threat_patterns import INVISIBLE_CHARS

    def redacted(value: str) -> str:
        return redact_sensitive_text(value, force=True, redact_url_credentials=True)

    # As in owner_workspace._owner_display_text: first the characters nobody
    # sees, because one of them inside a key or a path would hide it below.
    text = strip_default_ignorables(sanitize_display_text(text))
    text = text.translate(dict.fromkeys(map(ord, INVISIBLE_CHARS)))
    text = "\n".join(
        line if redacted(line) == line else _REMOVED for line in text.split("\n")
    )
    if redacted(text) != text:
        return _REMOVED
    text = _HOST_PATH.sub(lambda found: found[1] or found[2] + _REMOVED, text)
    return _TASK_ID.sub("[task id]", text)
