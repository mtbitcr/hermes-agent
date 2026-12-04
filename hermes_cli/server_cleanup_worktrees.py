"""Remove the worktrees of finished cards on Server 1, by the owner's rule of 2026-11-07.

Before a release a person frees room on Server 1 so that guard G8 can write the state
snapshot. The kernel removes a card's worktree when the card completes, but at that moment the
merge has not happened yet, so the worktrees of merged cards stay behind. This module removes
exactly those worktrees and nothing else.

A folder under ``<checkout>/.worktrees/`` goes only when every one of these holds:

* its name is a card id and the card is found on exactly one board;
* the card is archived, or it is done and its last delivery event is merged or replaced, or it
  is done, has no delivery event and completed more than 24 hours ago;
* the card has no open run;
* the folder is a linked worktree of the platform checkout, not the checkout and not a link;
* the tree holds nothing that exists only there: no change that is not committed, no file that is
  not tracked, and no entry that Git does not show (a nested repository, a named pipe, a socket, a
  device file, an empty directory, anything in a submodule folder).

An empty status does not prove the last point, so every read of a tree reads the folder itself too, after
the status and the index flags and with no new git call. It compares what is on disk with the list of
``git ls-files``, name against name as exact bytes (no name is decoded with loss). The folder is kept
('unsaved changes') unless each entry in it is a path that Git tracks, a folder on the way to such a
path, or the ``.git`` file of the worktree; a submodule folder counts only when it is empty. A read of
the folder that fails keeps the folder with the reason 'tree state cannot be read'.
The read of the size (a separate read) is not part of it.

The checks are read again before the removal, because a worker can open a run, a card can change
status, and another actor can change a card, a board or a worktree, after the first read. A call reads
each folder three times and removes it once, in this order:

1. The first read covers every folder and changes nothing. A call with at least one folder named like a
   card id takes ONE snapshot of the boards for it (each board with its store path, its ``archived`` flag
   and the identity of its store file) and reads the card of every folder from the stores of that
   snapshot. The folders that pass it are the candidates; the call keeps what the first read saw of each
   (the status, ``completed_at``, last delivery event and open run of its card, that the card was on
   exactly one board, and that the tree was clean and in the worktree list). A call without a candidate
   ends here and takes no guard.
2. With at least one candidate the call takes ONE write guard on every board store, on a fresh snapshot
   of the boards. The guard is a read-write connection per store that has run ``BEGIN IMMEDIATE``, the
   transaction every board writer of the kernel starts with; it never writes and always ends without a
   commit. So no kernel writer can change a card, open a run or write an event from this read until the
   end of the call. Under the guard, in this order and still before any removal: the card of every
   candidate is read again and compared with the first read; the snapshot the guard was taken on is
   compared with the snapshot of the first read; the planned set is checked against the worktree list;
   and the final validation reads the worktree list, the status and the index flags of every candidate
   once more.
3. The candidates are then taken one by one, with the guard still held: the size, the re-check (the
   worktree list, the status and the index flags of the folder, read once more), the board gate and, as
   the very next step, ``git worktree remove``.

The board gate runs before every removal, the first one too. It takes a fresh snapshot of the boards and
compares it with the snapshot of the first read; it only lists the boards and stats the store files, so
after the first removal no board store is opened and no card is queried. It sees archiving, deleting,
replacing or creating a board, a store file that is deleted or replaced, an ``archived`` flag that is set
or cleared, and a board list or store file that cannot be read. If the gate sees a change before the
first removal, the whole call is refused. If it sees one after a removal has
started, the batch stops: that folder and every folder still to come are refused with the reason and are
not examined any further, the removals already done stand, and ``refusal`` stays None.

The guard is held from the card reads to the last removal (it is held until the last removal), so a
kernel board writer that wants one of these boards, and the fenced board removal, wait until the batch
ends. Their busy timeout is 120 seconds by default; a batch that runs longer makes such a writer fail
with a locked error. The guard cannot stop a plain directory rename (``kb.remove_board`` renames the
board directory and takes no SQLite lock), and the open guard connections go on reading a renamed,
deleted or replaced store; the board gate is what sees such a change. The one window that remains is a
board changed between the gate and git's own start of the removal.

Every later read is compared with the first read, and point 13 of the owner's facts decides. A run
that opened, or a status or ``completed_at`` that changed, keeps that folder alone and the others
go on: the reason is the one of the new state ('run open', 'not finished', 'not delivered') or, when
the new status still meets the rule (done to archived), 'card status changed'. Every other change
refuses the whole call, before any removal: the card is now on no board or on more than one, its
last delivery event changed, a board was added, is missing or was replaced, or has another ``archived``
flag, the tree holds a change or a file that is not tracked, or the folder left the worktree list, is no
longer a linked worktree, is gone, or is now the checkout itself or a link. While no removal has
started, the worktree list read of a re-check covers every folder that is still to go. After the first
removal started, an earlier removal cannot be undone: a re-check that fails then keeps that folder
('unsaved changes') or refuses it, a changed board stops the batch, and in every other case the others
go on.

The removal is ``git worktree remove`` without force: git itself refuses a locked or modified tree,
so a mistake in the checks cannot destroy work. No branch is deleted and nothing else is deleted.
Every folder the rule does not allow is kept or refused and reported, never forced. A call that,
before its first removal, cannot be sure of the boards or of the worktree list (a board that cannot be
listed, opened, locked or queried, an unsupported change, a second call while the cleanup lock is held)
changes nothing: no folder is removed. A ``git worktree remove`` that fails keeps that folder and the
others go on.
"""

from __future__ import annotations

import contextlib
import fcntl
import os
import re
import sqlite3
import stat
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

from hermes_cli import kanban_db as kb

UNKNOWN = "unknown"

# The kinds written by hermes_cli/kanban_delivery.py as f"delivery_{_MERGED}" and
# f"delivery_{_REPLACED}"; test_event_names_match_delivery_code holds them equal.
_EVENT_PREFIX = "delivery_"
_EVENT_MERGED = "delivery_merged"
_EVENT_REPLACED = "delivery_replaced"

_CARD_ID = re.compile(r"t_[0-9a-f]{4,}")
_WORKTREES = ".worktrees"
_LOCK_NAME = ".cleanup.lock"
_GRACE_SECONDS = 24 * 60 * 60
_GIT_TIMEOUT = 300
_SQLITE_TIMEOUT = 5
_GUARD_TIMEOUT = 10
_STATUS_FLAGS = ["--porcelain=v1", "-z", "--untracked-files=all", "--ignored", "--ignore-submodules=none"]

_UNREADABLE = "tree state cannot be read"
_UNSAVED = "unsaved changes"
_GONE = "folder no longer exists"
_CARD_CHANGED = "card changed during the call"
_LIST_CHANGED = "worktree list changed during the call"
_TREE_CHANGED = "tree changed during the call"
_BOARDS_CHANGED = "board list changed during the call"


@dataclass(frozen=True)
class Removed:
    """A folder that was removed, with the bytes it held (an int, or ``UNKNOWN``)."""

    folder: str
    freed_bytes: int | str


@dataclass(frozen=True)
class Kept:
    """A folder the rule does not allow to remove, or whose removal git refused."""

    folder: str
    reason: str


@dataclass(frozen=True)
class Refused:
    """A folder the function cannot vouch for: not a linked worktree, or no call was allowed."""

    folder: str
    reason: str


@dataclass(frozen=True)
class CleanupResult:
    """What one call did.

    ``refusal`` is None, or the reason the whole call was refused: a board that could not be read, or
    a change that point 13 does not support. Both are found before the first removal, so a refusal
    means that this call removed nothing, and every folder is in ``refused`` with that reason.
    A board that changes after the first removal has started is not a refusal of the whole call: the
    batch stops there, the removals already done stand, ``refusal`` stays None, and the folder that was
    next and every folder after it are in ``refused`` with the reason of the change.
    """

    removed: tuple[Removed, ...]
    kept: tuple[Kept, ...]
    refused: tuple[Refused, ...]
    refusal: str | None


@dataclass(frozen=True)
class _Card:
    status: object
    completed_at: object
    last_delivery: tuple[object, str] | None  # id and kind of the newest delivery event
    open_run: bool


class _BoardUnreadable(Exception):
    """A board store, or the list of boards, cannot be read."""

    def __init__(self, slug: str, error: BaseException):
        super().__init__(f"board cannot be read: {slug}: {type(error).__name__}: {error}")


class _Changed(Exception):
    """A change that point 13 does not support, seen before the first removal: the whole call is refused."""


def _git(args: list[str], cwd: str) -> subprocess.CompletedProcess:
    """Run one git command: no shell, no input, and a time limit on every call.

    ``stdout`` is decoded without loss, because the names in it are compared as exact bytes: an invalid
    UTF-8 byte becomes a lone surrogate that ``os.fsencode`` turns back into the same byte, and no line
    end is translated. ``stderr`` only serves as a reason: it is decoded with replacement, and each line
    end becomes ``\\n``, as it was in text mode.
    """
    proc = subprocess.run(
        list(args),
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        check=False,
        timeout=_GIT_TIMEOUT,
    )
    return subprocess.CompletedProcess(
        proc.args,
        proc.returncode,
        proc.stdout.decode("utf-8", "surrogateescape"),
        proc.stderr.decode("utf-8", "replace").replace("\r\n", "\n").replace("\r", "\n"),
    )


def _raise(error: OSError) -> None:
    raise error


def _folder_bytes(path: str) -> int:
    """Bytes the folder holds: the size of every non-directory below it, links counted, not followed."""
    total = 0
    for root, dirs, files in os.walk(path, followlinks=False, onerror=_raise):
        for name in files:
            total += os.lstat(os.path.join(root, name)).st_size
        for name in dirs:
            info = os.lstat(os.path.join(root, name))
            if stat.S_ISLNK(info.st_mode):
                total += info.st_size
    return total


def _holds_unnamed_entry(folder: str, named: set[str]) -> bool:
    """True when the folder holds an entry that no list of Git names (point 7 e).

    Git shows no nested repository, named pipe, socket, device file or empty directory, and nothing in a
    submodule folder that is not initialized, and the removal without force deletes them. A regular file
    or a link is named when its path is in ``named`` (the ``ls-files`` list); any other kind of entry is
    not. A directory is entered: a directory that Git names (a submodule path) counts only when it is
    empty. The ``.git`` file of the linked worktree is the one entry at the top that Git does not name.
    A name on disk is decoded as ``_git`` decodes the list, without loss, so the two compare as exact
    bytes. Nothing is followed, and a list keeps the walk off the Python recursion limit.
    """
    pending = [("", folder, False)]
    while pending:
        prefix, path, submodule = pending.pop()
        empty = True
        with os.scandir(path) as entries:
            for entry in entries:
                if submodule:
                    return True
                empty = False
                relative = prefix + os.fsencode(entry.name).decode("utf-8", "surrogateescape")
                if entry.is_dir(follow_symlinks=False):
                    pending.append((relative + "/", entry.path, relative in named))
                elif not (entry.is_file(follow_symlinks=False) or entry.is_symlink()):
                    return True
                elif relative not in named and not (
                    prefix == "" and entry.name == ".git" and entry.is_file(follow_symlinks=False)
                ):
                    return True
        if empty and not submodule:
            return True
    return False


def _first_line(text: str | None) -> str:
    for line in (text or "").split("\n"):
        if line.strip():
            return line.strip()
    return ""


@dataclass(frozen=True)
class _Board:
    """One board as it is at one moment: its store, its ``archived`` flag and the identity of its store file."""

    slug: str
    store: Path
    archived: bool
    identity: tuple[int, int] | None  # (st_dev, st_ino) of the store file; None when the file does not exist


def _board_snapshot() -> tuple[_Board, ...]:
    """Every board listed now, archived ones too, with the default board first and each store file stat-ed.

    A failure to list the boards, or a ``stat`` that fails for another reason than a missing file, is a board
    that cannot be read.
    """
    try:
        listed = {kb.DEFAULT_BOARD: False}
        for entry in kb.list_boards():
            listed[entry["slug"]] = bool(entry.get("archived"))
    except OSError as error:
        raise _BoardUnreadable("(board list)", error) from error
    boards = []
    for slug, archived in listed.items():
        store = (kb.kanban_home() if slug == kb.DEFAULT_BOARD else kb.board_dir(slug)) / "kanban.db"
        try:
            info = os.stat(store)
        except FileNotFoundError:
            identity = None
        except OSError as error:
            raise _BoardUnreadable(slug, error) from error
        else:
            identity = (info.st_dev, info.st_ino)
        boards.append(_Board(slug, store, archived, identity))
    return tuple(boards)


def _boards_changed(first: tuple[_Board, ...], now: tuple[_Board, ...]) -> str | None:
    """The reason for the first difference between two snapshots of the boards, or None when they are the same."""
    first_slugs = {board.slug for board in first}
    now_slugs = {board.slug for board in now}
    for board in first:
        if board.slug not in now_slugs:
            return f"{_BOARDS_CHANGED}: board missing: {board.slug}"
    for board in now:
        if board.slug not in first_slugs:
            return f"{_BOARDS_CHANGED}: board added: {board.slug}"
    for before, after in zip(first, now):
        if before.slug != after.slug:
            return f"{_BOARDS_CHANGED}: board missing: {before.slug}"
    for before, after in zip(first, now):
        if before.archived != after.archived:
            return f"{_BOARDS_CHANGED}: board archived flag changed: {before.slug}"
    for before, after in zip(first, now):
        if before.identity != after.identity:
            return f"{_BOARDS_CHANGED}: board replaced: {before.slug}"
    return None


def _query_card(connection: sqlite3.Connection, card_id: str) -> _Card | None:
    """The three card queries, on a connection that is already inside its transaction.

    The three tables are always queried, so a store that lacks one of them or of the columns
    used is a board that cannot be read, whether or not the card is on it.
    """
    row = connection.execute("SELECT status, completed_at FROM tasks WHERE id = ?", (card_id,)).fetchone()
    last_delivery = None
    # The kinds are compared in Python: SQL LIKE ignores case and reads "_" as a wildcard.
    query = "SELECT id, kind FROM task_events WHERE task_id = ? ORDER BY id DESC"
    for event_id, kind in connection.execute(query, (card_id,)):
        if isinstance(kind, str) and kind.startswith(_EVENT_PREFIX):
            last_delivery = (event_id, kind)
            break
    open_run = (
        connection.execute(
            "SELECT 1 FROM task_runs WHERE task_id = ? AND ended_at IS NULL LIMIT 1", (card_id,)
        ).fetchone()
        is not None
    )
    if row is None:
        return None
    return _Card(row[0], row[1], last_delivery, open_run)


def _read_card(slug: str, store: Path, card_id: str) -> _Card | None:
    """Read one card from one store, read-only, in one transaction on a connection of its own."""
    uri = f"file:{quote(os.fspath(store))}?mode=ro"
    try:
        connection = sqlite3.connect(uri, uri=True, timeout=_SQLITE_TIMEOUT)
        try:
            connection.execute("BEGIN")
            return _query_card(connection, card_id)
        finally:
            connection.close()
    except (sqlite3.Error, OSError) as error:
        raise _BoardUnreadable(slug, error) from error


def _cards_named(card_id: str, boards: tuple[_Board, ...]) -> list[_Card]:
    """The card on every board of the snapshot that has it; every store is read, so a copy on a second board shows."""
    return [
        card
        for board in boards
        if (card := _read_card(board.slug, board.store, card_id)) is not None
    ]


@contextlib.contextmanager
def _write_guard(stores: list[tuple[str, Path]]):
    """Hold the write lock of every board store; yields the ``(slug, connection)`` pairs.

    Each store gets a read-write connection that runs ``BEGIN IMMEDIATE``: the kernel's board
    writers all start their transaction that way, so none of them can commit on any board while
    the guard is held. Nothing is written and nothing is committed; on exit every connection is
    closed, which ends its transaction by rollback, also when the body raised. A store that cannot
    be opened or locked within ``_GUARD_TIMEOUT`` seconds is a board that cannot be read.
    """
    taken: list[tuple[str, sqlite3.Connection]] = []
    try:
        try:
            for slug, store in stores:
                uri = f"file:{quote(os.fspath(store))}?mode=rw"
                connection = sqlite3.connect(uri, uri=True, isolation_level=None, timeout=_GUARD_TIMEOUT)
                taken.append((slug, connection))
                connection.execute("BEGIN IMMEDIATE")
        except (sqlite3.Error, OSError) as error:
            raise _BoardUnreadable(slug, error) from error
        yield taken
    finally:
        for _, connection in taken:
            connection.close()


def _cards_through(guard: list[tuple[str, sqlite3.Connection]], card_id: str) -> list[_Card]:
    """The card on every board that has it, read through the guard connections."""
    cards = []
    for slug, connection in guard:
        try:
            card = _query_card(connection, card_id)
        except (sqlite3.Error, OSError) as error:
            raise _BoardUnreadable(slug, error) from error
        if card is not None:
            cards.append(card)
    return cards


def _is_delivered(card: _Card, now: float) -> bool:
    if card.last_delivery is not None:
        return card.last_delivery[1] in (_EVENT_MERGED, _EVENT_REPLACED)
    completed = card.completed_at
    return isinstance(completed, (int, float)) and now - completed > _GRACE_SECONDS


def _linked_worktree_problems(checkout: str, names: list[str]) -> list[Refused]:
    """Point 7d for every named folder, from one read of the worktree list; the problems, in order.

    A list that cannot be read is one problem, reported on the first folder.
    """
    try:
        proc = _git(["git", "-C", checkout, "worktree", "list", "--porcelain"], checkout)
    except (OSError, subprocess.TimeoutExpired) as error:
        return [Refused(names[0], f"worktree list cannot be read: {error}")]
    if proc.returncode != 0:
        detail = _first_line(proc.stderr) or f"exit status {proc.returncode}"
        return [Refused(names[0], f"worktree list cannot be read: {detail}")]
    paths = [line[len("worktree ") :] for line in proc.stdout.split("\n") if line.startswith("worktree ")]
    checkouts = {os.path.realpath(checkout)}
    if paths:
        checkouts.add(os.path.realpath(paths[0]))
    linked = {os.path.realpath(path) for path in paths[1:]}
    problems = []
    for name in names:
        folder = os.path.join(checkout, _WORKTREES, name)
        real_folder = os.path.realpath(folder)
        if real_folder in checkouts:
            problems.append(Refused(name, "is the checkout itself"))
        elif os.path.islink(folder):
            problems.append(Refused(name, "is a symbolic link"))
        elif real_folder not in linked:
            problems.append(Refused(name, "not a linked worktree of the platform checkout"))
        elif not os.path.isdir(folder):
            problems.append(Refused(name, _GONE))
    return problems


def _unsaved_changes(checkout: str, name: str) -> Kept | None:
    """Kept unless the tree is proved clean three times: by status, by the index flags, and by the folder itself.

    Status lists changes, untracked files, ignored files and submodule changes whatever the status
    settings say. ``ls-files -v`` lists every tracked file: a tag other than ``H`` (assume-unchanged,
    skip-worktree, unmerged) means status may hide a change, so cleanliness cannot be proved.

    An empty status does not prove that the folder holds nothing that exists only there: Git shows no
    nested repository, named pipe, socket, device file or empty directory, and nothing in a submodule
    folder that is not initialized. So the last step reads the folder itself, against the list of
    ``ls-files``, names compared as exact bytes, and with no new git call. A folder that holds an entry
    that no list of Git names, or anything in a submodule folder, is kept ('unsaved changes'); a read of
    the folder that fails is kept with the reason 'tree state cannot be read'.
    """
    folder = os.path.join(checkout, _WORKTREES, name)
    try:
        status = _git(["git", "--no-optional-locks", "-C", folder, "status", *_STATUS_FLAGS], checkout)
        if status.returncode != 0:
            return Kept(name, _UNREADABLE)
        if status.stdout:
            return Kept(name, _UNSAVED)
        flags = _git(["git", "--no-optional-locks", "-C", folder, "ls-files", "-v", "-z"], checkout)
    except (OSError, subprocess.TimeoutExpired):
        return Kept(name, _UNREADABLE)
    if flags.returncode != 0:
        return Kept(name, _UNREADABLE)
    records = flags.stdout.split("\0")
    if records[-1] == "":
        records.pop()
    if any(not record.startswith("H ") for record in records):
        return Kept(name, _UNSAVED)
    try:
        unnamed = _holds_unnamed_entry(folder, {record[2:] for record in records})
    except OSError:
        return Kept(name, _UNREADABLE)
    return Kept(name, _UNSAVED) if unnamed else None


def _card_problem(cards: list[_Card], name: str, now: float) -> Kept | None:
    """Points 7a to 7c for one folder, from the card as found on every board."""
    if len(cards) != 1:
        return Kept(name, "unknown card")
    card = cards[0]
    if card.status != "archived":
        if card.status != "done":
            return Kept(name, "not finished")
        if not _is_delivered(card, now):
            return Kept(name, "not delivered")
    if card.open_run:
        return Kept(name, "run open")
    return None


def _compare_card(first: _Card, cards: list[_Card], name: str, now: float) -> Kept | None:
    """The card read through the guard, judged against what the first read saw (point 13).

    A card on no board or on several, and a new last delivery event, are changes that point 13 does
    not support: ``_Changed``. A new run or a changed status is supported: the folder is kept.
    """
    if len(cards) != 1:
        found = "no board" if not cards else f"{len(cards)} boards"
        raise _Changed(f"{_CARD_CHANGED}: {name}: found on {found}")
    card = cards[0]
    if card.last_delivery != first.last_delivery:
        raise _Changed(f"{_CARD_CHANGED}: {name}: last delivery event changed")
    problem = _card_problem(cards, name, now)
    if problem is not None:
        return problem
    if (card.status, card.completed_at) != (first.status, first.completed_at):
        return Kept(name, "card status changed")
    return None


def _check_tree(checkout: str, group: list[str], started: bool) -> Kept | Refused | None:
    """Points 7d and 7e for ``group[0]``; the roster read covers every folder of ``group``.

    Before the first removal, a problem with any folder of ``group`` and unsaved changes in the
    folder itself are changes that point 13 does not support: ``_Changed``. A tree that cannot be
    read keeps the folder alone, as it does after the first removal, where every verdict is for
    that folder alone.
    """
    name = group[0]
    problems = _linked_worktree_problems(checkout, group)
    verdict = problems[0] if problems else _unsaved_changes(checkout, name)
    if (
        isinstance(verdict, Kept)
        and verdict.reason == _UNREADABLE
        and not os.path.isdir(os.path.join(checkout, _WORKTREES, name))
    ):
        verdict = Refused(name, _GONE)
    if verdict is None or started:
        return verdict
    if isinstance(verdict, Refused):
        raise _Changed(f"{_LIST_CHANGED}: {verdict.folder}: {verdict.reason}")
    if verdict.reason == _UNSAVED:
        raise _Changed(f"{_TREE_CHANGED}: {verdict.folder}: {verdict.reason}")
    return verdict


def _first_read(checkout: str, name: str, now: float, boards: tuple[_Board, ...]) -> Kept | Refused | _Card:
    """Every check of the rule for one folder; a ``_Card`` means that the folder is a candidate.

    The card is read from the stores of ``boards``, the snapshot of the whole first read. The first
    check that fails decides. Raises ``_BoardUnreadable`` when a board cannot be read.
    """
    if _CARD_ID.fullmatch(name) is None:
        return Kept(name, "name is not a card id")
    cards = _cards_named(name, boards)
    problem = _card_problem(cards, name, now)
    if problem is not None:
        return problem
    problems = _linked_worktree_problems(checkout, [name])
    if problems:
        return problems[0]
    verdict = _unsaved_changes(checkout, name)
    return cards[0] if verdict is None else verdict


def _folders(worktrees: str) -> list[str]:
    """The directories directly inside ``.worktrees`` (a link to a directory counts), by name."""
    with os.scandir(worktrees) as entries:
        return sorted(entry.name for entry in entries if entry.is_dir())


def _refuse_all(names: list[str], reason: str) -> CleanupResult:
    return CleanupResult((), (), tuple(Refused(name, reason) for name in names), reason)


def _freed_bytes(checkout: str, name: str) -> int | str:
    try:
        return _folder_bytes(os.path.join(checkout, _WORKTREES, name))
    except OSError:
        return UNKNOWN


def _remove(checkout: str, name: str, freed: int | str) -> Removed | Kept:
    folder = os.path.join(checkout, _WORKTREES, name)
    try:
        proc = _git(["git", "-C", checkout, "worktree", "remove", folder], checkout)
    except (OSError, subprocess.TimeoutExpired) as error:
        return Kept(name, f"git worktree remove failed: {error}")
    if proc.returncode != 0:
        detail = _first_line(proc.stderr) or f"exit status {proc.returncode}"
        return Kept(name, f"git worktree remove failed: {detail}")
    return Removed(name, freed)


def _clean_up(checkout: str, worktrees: str, now: float) -> CleanupResult:
    names = _folders(worktrees)
    removed: list[Removed] = []
    kept: list[Kept] = []
    refused: list[Refused] = []
    candidates: dict[str, _Card] = {}

    def file_away(entry: Kept | Refused) -> None:
        (kept if isinstance(entry, Kept) else refused).append(entry)

    try:
        # The first read of every folder decides the candidates. It changes nothing. It takes one
        # snapshot of the boards (none when no folder is named like a card) and reads every card from it.
        first_boards: tuple[_Board, ...] = ()
        if any(_CARD_ID.fullmatch(name) for name in names):
            first_boards = _board_snapshot()
        for name in names:
            verdict = _first_read(checkout, name, now, first_boards)
            if isinstance(verdict, _Card):
                candidates[name] = verdict
            else:
                file_away(verdict)
        if candidates:
            guard_boards = _board_snapshot()
            with _write_guard([(board.slug, board.store) for board in guard_boards]) as guard:
                # Under the guard, before the first removal, in this order: the card of every
                # candidate again, on every board; the boards of the guard against the boards of the
                # first read; then the roster and the tree of every candidate. A board that cannot be
                # read, or a change that point 13 does not support, refuses the whole call.
                cards = {name: _cards_through(guard, name) for name in candidates}
                kept_alone: dict[str, Kept | Refused] = {}
                for name, first in candidates.items():
                    verdict = _compare_card(first, cards[name], name, now)
                    if verdict is not None:
                        kept_alone[name] = verdict
                changed = _boards_changed(first_boards, guard_boards)
                if changed is not None:
                    raise _Changed(changed)
                for name in candidates:
                    verdict = _check_tree(checkout, [name], started=False)
                    if verdict is not None:
                        kept_alone.setdefault(name, verdict)
                remaining = [name for name in candidates if name not in kept_alone]
                for entry in kept_alone.values():
                    file_away(entry)

                # Per folder: the size, the re-check, the board gate and at once the removal, with the
                # guard held. The gate lists the boards again and compares them with the first read,
                # before every removal, the first one too; a snapshot that fails is a change. Before the
                # first removal a change refuses the whole call. After it the batch stops: this folder and
                # every later one are refused with the reason, and the removals already done stand. After
                # the first removal started no store is opened and no card is read, so a failing re-check
                # keeps or refuses that folder alone.
                started = False
                for position, name in enumerate(remaining):
                    freed = _freed_bytes(checkout, name)
                    verdict = _check_tree(checkout, [name] if started else remaining[position:], started)
                    if verdict is not None:
                        file_away(verdict)
                        continue
                    try:
                        changed = _boards_changed(first_boards, _board_snapshot())
                    except _BoardUnreadable as error:
                        changed = str(error)
                    if changed is not None:
                        if not started:
                            raise _Changed(changed)
                        refused.extend(Refused(later, changed) for later in remaining[position:])
                        break
                    started = True
                    outcome = _remove(checkout, name, freed)
                    if isinstance(outcome, Removed):
                        removed.append(outcome)
                    else:
                        kept.append(outcome)
    except (_BoardUnreadable, _Changed) as error:
        return _refuse_all(names, str(error))

    return CleanupResult(
        tuple(sorted(removed, key=lambda entry: entry.folder)),
        tuple(sorted(kept, key=lambda entry: entry.folder)),
        tuple(sorted(refused, key=lambda entry: entry.folder)),
        None,
    )


def remove_finished_worktrees(checkout: str | os.PathLike | None = None, *, now: float | None = None) -> CleanupResult:
    """Remove the worktrees of finished cards under ``<checkout>/.worktrees`` and report all of them.

    ``checkout`` is the platform checkout (default ``<kanban home>/hermes-agent``) and ``now`` is
    the clock in seconds (default the time of the call). Both are resolved when the function runs.

    The call holds ``.worktrees/.cleanup.lock`` from before its first read to after its last
    removal, so a second call meanwhile is refused with nothing changed. The order is: the first
    read of every folder (one snapshot of the boards, then the card on every board, roster, tree),
    which decides the candidates; then, if there is a candidate, ONE write guard on every board
    store, held from the card reads to the last removal, and under it, in this order, the final
    validation (the card of every candidate on every board, read again and compared with the first
    read; the boards of the guard compared with the boards of the first read; the roster and the
    tree of every candidate); then, folder by folder, the size, the re-check (roster, status and
    index flags), the board gate (the boards listed again and compared with the first read) and at
    once ``git worktree remove`` without force.

    Nothing is removed before every board read and every validation is done. A board that cannot
    be listed, opened, locked or queried, or a change that point 13 does not support (the card now
    on no board or on two, a new last delivery event, a board added, missing, replaced or with
    another ``archived`` flag, a tree that is no longer clean, a folder that left the worktree
    list), refuses the whole call: nothing is removed, every folder is refused with the reason and
    ``refusal`` carries it. A run that opened or a status that changed since the first read keeps
    that folder ('run open', 'not finished', 'not delivered', or 'card status changed' where the new
    status still meets the rule) and the others go on. The board gate runs before every removal,
    the first one too: it sees archiving, deleting, replacing or creating a board, and a board list
    that cannot be read. After the first removal started a change seen by the board gate stops the
    batch: that folder and every later one are refused with the reason, the removals already done
    stand and ``refusal`` stays None. After the first removal started no store is opened and no card
    is read, and a failing re-check keeps or refuses that folder alone. A removal that git refuses
    keeps that folder and the others go on.

    Every read of a tree (the first read, the final validation and the re-check) is the status, the
    index flags and a read of the folder itself, with no new git call: an empty status does not prove
    that nothing exists only there. A folder that holds an entry that no list of Git names (a nested
    repository, a named pipe, a socket, a device file, an empty directory) is kept as 'unsaved changes',
    and a read of the folder that fails keeps it with the reason 'tree state cannot be read'.

    The guard makes the kernel's board writers and the fenced board removal wait, but it cannot stop
    a plain directory rename (``kb.remove_board`` takes no SQLite lock); the board gate is what sees
    one. The one window that remains is a board changed between the gate and git's own start of the
    removal.
    """
    if checkout is None:
        checkout = kb.kanban_home() / "hermes-agent"
    checkout = os.path.abspath(checkout)
    if now is None:
        now = time.time()
    worktrees = os.path.join(checkout, _WORKTREES)
    if not os.path.isdir(worktrees):
        return CleanupResult((), (), (), None)
    with open(os.path.join(worktrees, _LOCK_NAME), "ab") as lock:  # windows-footgun: ok - binary lock file
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return _refuse_all(_folders(worktrees), "cleanup lock held")
        return _clean_up(checkout, worktrees, now)
