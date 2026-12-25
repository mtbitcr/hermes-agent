"""Card 4471 (Step 21 M4 row 8): admit one delivery of a repository to CI at a time.

A kernel-owned SQLite ledger under the shared Kanban root, the same file for every board, profile and process, gives
each repository one first-in, first-out admission slot. A delivery row enters it before its first action that can start
CI (the publish's push or pull request creation) and holds it until the kernel records its merge (``done``) or its board
row proves it parked; a merge that may have been sent keeps the slot (``reconciling``) until its outcome is proved. The
board rows and their events stay authoritative for approvals, pull requests, checks and outcomes: the ledger only orders
and fences, and every change of it is a compare-and-swap on the entry's state, row and generation.

Admission is a setting for each repository, ``kanban.delivery.admission`` mapping ``owner/name`` to exactly ``true``,
off by default and on any doubt. It applies only with delivery and exact base on, and only to a repository the reviewed
delivery policy and the owner's delivery list already name; with it off every hook here answers as if it did not exist.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import re
import sqlite3
import stat
import time
from pathlib import Path
from typing import Iterator, Optional

from hermes_cli import kanban_db as kb

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
LEDGER_NAME = "delivery-admission.db"
# The bounded CI and review progress deadline of a holder (facts point 13): from its grant, or from its clean update,
# to its merge. Expiry parks it; it supplies no retry or waiver. Observable as the entry's progress_until.
# The owner's decision of 2026-12-18 sets its value to 10800 seconds (3 hours).
PROGRESS_SECONDS: Optional[int] = 10800
OPERATION_LOCK_SECONDS = 5  # the repository operation guard is waited for this long, then the pass tries again
# The last remote operation reference of an entry: kind, generation, candidate, checked main (or empty), and
# whether the operation's answer was seen (``answered``) or it may have been issued with no answer seen (``sent``);
# c5f91ead: or what the read-back of an intent other than a merge found: its own effect (``adopted``) or none
# (``unissued``).
_OPERATION = re.compile(r"(push|pull_request|fast_forward|review|merge):(\d+):([0-9a-f]{40}):([0-9a-f]{40})?:"
                        r"(sent|answered|adopted|unissued)")
# c5f91ead: the typed reasons of an intent whose read-back fails or contradicts it; it stays reconciling.
_READ_BACK = frozenset({"read_back_failed", "read_back_contradicts"})

_REPO = re.compile(r"[a-z0-9_.-]+/[a-z0-9_.-]+")
_SHA = re.compile(r"[0-9a-f]{40}")
_STATES = frozenset({"queued", "active", "reconciling", "parked", "done"})
_HOLDING = ("active", "reconciling")
_REASON = re.compile(r"[a-z_]{1,64}")
# Board row states (kanban_delivery.py) the slot reads: a merge recorded by the kernel, a merge that may have been sent,
# and the outcomes that leave the delivery path for its builder or outside it.
_MERGED = "merged"
_SENT = frozenset({"auto_merge_pending", "auto_merge_armed", "auto_merge_unknown"})
_LEFT = frozenset({"returned_for_changes", "closed_outside", "replaced", "auto_merge_refused", "close_refused"})
_IN_FLIGHT = frozenset({"open", "review_cards_created", "base_moved"}) | _SENT
# The typed pauses a parked entry resumes from once cleared; b6af0b88: the strict activation's too, its board active.
_PAUSES = frozenset({"delivery_disabled", "board_paused", "board_inactive", "delivery_paused"})

_SCHEMA = (
    "CREATE TABLE admission ("
    "id INTEGER PRIMARY KEY AUTOINCREMENT, repository TEXT NOT NULL, board TEXT NOT NULL, "
    "source_task_id TEXT NOT NULL, delivery_id INTEGER NOT NULL, approval_run_id INTEGER, head TEXT NOT NULL, "
    "candidate TEXT, generation INTEGER NOT NULL, seq INTEGER NOT NULL, state TEXT NOT NULL, reason TEXT, "
    "enqueued_at INTEGER NOT NULL, granted_at INTEGER, progress_until INTEGER, updated_at INTEGER NOT NULL, "
    "operation TEXT)",
    # One open entry for each logical delivery, one holder for each repository, one place in its queue for each entry.
    "CREATE UNIQUE INDEX admission_open ON admission(board, source_task_id) WHERE state != 'done'",
    "CREATE UNIQUE INDEX admission_holder ON admission(repository) WHERE state IN ('active', 'reconciling')",
    "CREATE UNIQUE INDEX admission_order ON admission(repository, seq)",
)


class Unresolved(Exception):
    """The ledger, or a repository's entries in it, cannot be read as this version wrote them: no slot is granted."""


class Waiting(Exception):
    """The delivery holds no slot now: ``code`` is the publish step's refusal code, nothing was changed on GitHub."""

    def __init__(self, code: str, detail: str):
        super().__init__(f"{code}: {detail}")
        self.code, self.detail = code, detail


def canonical(repository) -> Optional[str]:
    """The slot's identity of a trusted GitHub ``owner/name``: lowercased, so case variants take one slot."""
    if type(repository) is not str or "\0" in repository:
        return None
    name = repository.lower()
    return name if _REPO.fullmatch(name) else None


def admission_repositories() -> frozenset:
    """``kanban.delivery.admission`` of the shared root's own ``config.yaml``, the one source every profile and board
    reads, as the ledger is one (no other profile setting inherits from it): the repositories whose value is exactly
    ``true``; none on any doubt."""
    try:
        from hermes_cli.config import read_user_config_raw

        # Not load_config(), which reads the active profile's file: a worker or dispatcher under a profile home must
        # still see the shared root's value, as the ledger is one (gateway/owner_channel_pause.py reads its root too).
        path = kb.kanban_home() / "config.yaml"
        loaded = read_user_config_raw(path) if path.is_file() else None
        setting = (((loaded or {}).get("kanban") or {}).get("delivery") or {}).get("admission")
    except Exception:
        return frozenset()
    if not isinstance(setting, dict):
        return frozenset()
    return frozenset(canonical(name) for name, on in setting.items() if on is True and canonical(name))


def _setting_in(config):
    """``kanban.delivery.admission`` of a loaded configuration, or None when it holds none."""
    for key in ("kanban", "delivery", "admission"):
        config = config.get(key) if isinstance(config, dict) else None
    return config


def _dispatch_setting() -> frozenset:
    """F4 (round 3), facts point 9 a: admission_repositories() as the dispatch tick already holds it, so a tick with
    admission off opens or stats no file main does not: the configuration the tick has loaded (review_dispatch_enabled
    loads it each tick, before the fence), taken from load_config's own cache entry with no stat, while that entry is
    the shared root's own file with no managed overlay (its signature (0, 0)); else (a profile home, any overlay, no
    entry, any doubt) the root file itself, read as admission reads it (POINT_TABLE Conflicts). F2 (round 3): merged
    configuration never hides the root's own setting."""
    from hermes_cli import config

    try:
        path = config.get_config_path()
        cached = config._LOAD_CONFIG_CACHE.get(str(path))
        if path == kb.kanban_home() / "config.yaml" and type(cached) is tuple and tuple(cached[2:4]) == (0, 0):
            setting = _setting_in(cached[4])
            return frozenset(canonical(name) for name, on in setting.items() if on is True and canonical(
                name)) if isinstance(setting, dict) else frozenset()
    except Exception:  # read it from the file, as admission does
        pass
    return admission_repositories()


def _bounded() -> bool:
    """The owner's bounded progress policy is set: a whole number of seconds, at least one."""
    return type(PROGRESS_SECONDS) is int and PROGRESS_SECONDS >= 1


def applies(repository) -> bool:
    """Admission holds for ``repository``: delivery and exact base on, the reviewed policy and the owner's list name it,
    its own shared admission setting is exactly true and the owner's bounded progress policy is set. A name in the
    policy alone activates nothing."""
    from hermes_cli import kanban_delivery as kd

    name = canonical(repository)
    if name is None or not _bounded() or not kd.delivery_settings() or not kd.exact_base_settings():
        return False
    if name not in admission_repositories():
        return False
    return any(canonical(listed) == name for listed in kd._policy_repositories())


def retained(repository) -> bool:
    """The ledger still holds an owner of ``repository`` (active or reconciling) although admission no longer applies
    to it (switched off, a lost setting): that slot drains under its guard first and grants nothing new; a repository
    never enrolled, or drained, has none and takes today's path. A ledger that cannot be read retains a repository
    that took part, and only that one."""
    name = canonical(repository)
    if name is None or not ledger_path().is_file():
        return False
    try:
        with _ledger() as conn:
            return any(entry["state"] in _HOLDING for entry in _entries(conn, name))
    except (Unresolved, sqlite3.Error, OSError):
        return _took_part(name)  # 6eeb5134: only a repository that took part fails closed


def _took_part(repository: str) -> bool:
    """6eeb5134: the durable evidence, read apart from the ledger, that the ledger has governed ``repository``: the
    file of its operation guard, which its first settlement creates before any entry of it is registered and which
    nothing removes. A repository without it never took part; a read that fails counts as taking part."""
    path = _guard_path(repository)
    try:
        return path.with_name(path.name + ".init.lock").exists()
    except OSError:
        return True


def governs(repository) -> bool:
    """The ledger decides for ``repository``: admission applies, or a retained owner drains."""
    return applies(repository) or retained(repository)


# --- the ledger ---------------------------------------------------------------------------------------------------

def ledger_path() -> Path:
    """Under the shared Kanban root, which no board pin or profile changes."""
    return kb.kanban_home() / "kanban" / LEDGER_NAME


def _open() -> sqlite3.Connection:
    path = ledger_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=10, isolation_level=None)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA busy_timeout = 10000")
        if conn.execute("PRAGMA user_version").fetchone()[0] == 0:
            conn.execute("BEGIN IMMEDIATE")
            try:
                version = conn.execute("PRAGMA user_version").fetchone()[0]
                tables = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
                if version == 0 and tables:
                    raise Unresolved("the ledger holds tables of no known version")
                if version == 0:
                    for statement in _SCHEMA:
                        conn.execute(statement)
                    conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
                conn.execute("COMMIT")
            except BaseException:
                conn.execute("ROLLBACK")
                raise
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        if version != SCHEMA_VERSION:
            raise Unresolved(f"the ledger is of version {version}, not {SCHEMA_VERSION}")
    except sqlite3.DatabaseError as error:
        conn.close()
        raise Unresolved(f"the ledger cannot be read: {type(error).__name__}") from None
    except BaseException:
        conn.close()
        raise
    return conn


@contextlib.contextmanager
def _ledger() -> Iterator[sqlite3.Connection]:
    conn = _open()
    try:
        yield conn
    finally:
        conn.close()


@contextlib.contextmanager
def _txn(conn: sqlite3.Connection) -> Iterator[None]:
    """One immediate write transaction of the ledger; it never spans a Git or network call."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield
        conn.execute("COMMIT")
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise


def _valid(entry: dict) -> bool:
    """An entry as this version writes it: anything else is unresolved state, and its repository grants no slot."""
    def whole(value, least):
        return type(value) is int and value >= least

    try:
        board = kb._normalize_board_slug(entry["board"]) if type(entry["board"]) is str else None
    except ValueError:
        board = None
    source = entry["source_task_id"]
    return (canonical(entry["repository"]) == entry["repository"] and board == entry["board"]
            and type(source) is str and 0 < len(source) <= 128 and source.isprintable() and source.isascii()
            and whole(entry["delivery_id"], 1) and whole(entry["generation"], 0) and whole(entry["seq"], 1)
            and entry["state"] in _STATES and type(entry["head"]) is str and bool(_SHA.fullmatch(entry["head"]))
            and (entry["candidate"] is None or type(entry["candidate"]) is str and bool(_SHA.fullmatch(entry["candidate"])))
            and (entry["reason"] is None or type(entry["reason"]) is str and bool(_REASON.fullmatch(entry["reason"])))
            and whole(entry["enqueued_at"], 0)
            and (entry["operation"] is None or type(entry["operation"]) is str
                 and bool(_OPERATION.fullmatch(entry["operation"])))
            and (entry["state"] not in _HOLDING or whole(entry["granted_at"], 0) and whole(entry["progress_until"], 0)))


def _entries(conn: sqlite3.Connection, repository: str) -> list:
    """The repository's entries, oldest place first; :class:`Unresolved` when any one is not this version's."""
    entries = [dict(row) for row in conn.execute(
        "SELECT * FROM admission WHERE repository = ? ORDER BY seq, id", (repository,))]
    if not all(_valid(entry) for entry in entries):
        raise Unresolved(f"an entry of {repository} is not one this version wrote")
    if len([entry for entry in entries if entry["state"] in _HOLDING]) > 1:
        raise Unresolved(f"{repository} names more than one holder")
    return entries


def slots(repository: Optional[str] = None) -> list:
    """Every ledger entry, or a repository's, as stored (observation only)."""
    with _ledger() as conn:
        if repository is None:
            return [dict(row) for row in conn.execute("SELECT * FROM admission ORDER BY repository, seq, id")]
        return _entries(conn, canonical(repository) or "")


def _swap(conn: sqlite3.Connection, entry: dict, **changes) -> bool:
    """Compare and swap: change ``entry`` only while its state, row and generation are as read."""
    changes["updated_at"] = int(time.time())
    names = ", ".join(f"{name} = ?" for name in changes)
    return conn.execute(
        f"UPDATE admission SET {names} WHERE id = ? AND state = ? AND delivery_id = ? AND generation = ?",
        (*changes.values(), entry["id"], entry["state"], entry["delivery_id"], entry["generation"])).rowcount == 1


def _tail(conn: sqlite3.Connection, repository: str) -> int:
    return (conn.execute("SELECT MAX(seq) FROM admission WHERE repository = ?", (repository,)).fetchone()[0] or 0) + 1


# --- the boards ---------------------------------------------------------------------------------------------------

def board_store(board) -> Optional[Path]:
    """The store of an authorized board: one the root registry names, under the shared root, never through a worker's
    pinned ``HERMES_KANBAN_DB``. None for any other name."""
    try:
        slug = kb._normalize_board_slug(board) if type(board) is str else None
    except ValueError:
        return None
    if slug is None or slug != board:
        return None
    if slug == kb.DEFAULT_BOARD:
        path = kb.kanban_home() / "kanban.db"
    else:
        if kb.get_register_entry(slug) is None:
            return None
        path = kb.board_dir(slug) / "kanban.db"
    return path if path.is_file() else None


def _boards() -> list:
    """The participating boards, from the root registry (never from directories): the default board when its store
    exists, and every registered live board. An archived board whose finished deletion is proved takes no part
    (:func:`_deleted`). Raises :class:`Unresolved` when the registry cannot be read, or a registered board is in a
    lifecycle this version does not settle, has a name that is not its own, or has no readable store: no slot is
    granted on a view that can miss a participating delivery."""
    names = [kb.DEFAULT_BOARD] if (kb.kanban_home() / "kanban.db").is_file() else []
    try:
        with contextlib.closing(kb._register_connect()) as conn:
            kb._ensure_register_initialized(conn)
            registered = [(row["board_name"], row["lifecycle"], row["epoch"]) for row in conn.execute(
                "SELECT board_name, lifecycle, epoch FROM board_register ORDER BY board_name")]
    except (sqlite3.Error, OSError, ValueError) as error:
        raise Unresolved(f"the board registry cannot be read: {type(error).__name__}") from None
    for name, lifecycle, epoch in registered:
        if lifecycle == kb.BoardLifecycle.HARD_REMOVED.value or name == kb.DEFAULT_BOARD:
            continue  # its store is gone by the registry's own record; default is read above
        if lifecycle not in (kb.BoardLifecycle.LIVE.value, kb.BoardLifecycle.ARCHIVED.value):
            raise Unresolved(f"board {name!r} is registered {lifecycle}, which grants nothing")
        if board_store(name) is None:
            if lifecycle == kb.BoardLifecycle.ARCHIVED.value and _deleted(name, epoch):
                continue  # deleted in the app: its store is gone by its own removal record
            raise Unresolved(f"board {name!r} is registered but its store cannot be found or is not its own")
        names.append(name)
    return names


def _deleted(name: str, epoch: int) -> bool:
    """Whether the board ``name``, registered archived at ``epoch``, was deleted so that it can be undone: nothing is at
    its store's place, and its own removal record proves that this deletion finished. The phase alone is no proof: a
    restore leaves it at done and shows only in the record's journal. It writes nothing live before its first check has
    passed and is recorded there, so one that was refused at that check leaves the proof standing; any other step that
    is not the deletion's own takes it away. A journal that cannot be read reads as empty, so it must name the retained
    copy as well. An error is no proof."""
    try:
        store = kb.board_dir(name) / "kanban.db"
        if store.parent.is_symlink():
            return False  # a link that leads nowhere would read as no store
        try:
            store.lstat()
            return False
        except FileNotFoundError:
            pass  # the one answer that says nothing is there
        record = kb.get_removal_phase_record(name)
        if record is None or (record.board_name, record.epoch) != (name, epoch):
            return False
        copies = kb.journalled_apply_identities(record, action=kb.APPLY_JOURNAL_RETAINED_ARCHIVED)
        own = (*kb.APPLY_JOURNAL_SUCCESS_ACTIONS, kb.APPLY_JOURNAL_RETAINED_COPY, kb.APPLY_JOURNAL_RETAINED_ARCHIVED)
        return (record.mode is kb.RemovalMode.REVERSIBLE and record.phase is kb.RemovalPhase.DONE
                and record.outcome == "archived"
                and kb.applied_mode_content_marker(record).get("state") == kb.APPLIED_MODE_CONTENT_APPLIED
                # by its name: the process that deleted may spell the root another way than this one
                and kb.reversible_retained_path(name, record.removal_id).name in {Path(copy).name for copy in copies}
                # every step but the deletion's own is judged, so that a damaged one is not passed over
                and all(item.get("action") == kb.APPLY_JOURNAL_FAILURE and item.get("ok") is False
                        and item.get("step") == kb.RESTORE_JOURNAL_VALIDATED for item in record.journal()["items"]
                        if item.get("step") not in own or item.get("action") in kb.RESTORE_JOURNAL_ACTIONS))
    except Exception:
        return False


def _rows(path: Path) -> list:
    """A board's delivery rows that can still take part: unpublished, or published and not past the delivery path."""
    from hermes_cli import kanban_delivery as kd

    with kb.connect_closing(db_path=path) as conn:
        return [dict(row) for row in conn.execute(
            "SELECT d.id, d.source_task_id, d.source_head, d.approval_run_id, d.created_at, d.pull_request_number, "
            f"d.pull_request_state, d.publish_refusal, t.status AS source_status, t.workspace_path, "
            f"{kd._RECEIPT.format('d')} AS receipt FROM kanban_deliveries AS d "
            "LEFT JOIN tasks AS t ON t.id = d.source_task_id WHERE d.pull_request_state IS NULL "
            "OR d.pull_request_state NOT IN ('merged', 'updated', 'replaced', 'returned_for_changes', 'closed_outside') "
            "ORDER BY d.id")]


def _row(board: str, delivery_id: int, conn: Optional[sqlite3.Connection] = None) -> Optional[dict]:
    """One delivery row of a board, as the kernel holds it now; None when the board or the row cannot be read. 4877:
    read on ``conn`` when given, the grant's own connection holding the board's write lock (:func:`_boundary`)."""
    from hermes_cli import kanban_delivery as kd

    path = board_store(board) if conn is None else None
    if conn is None and path is None:
        return None
    try:
        with (kb.connect_closing(db_path=path) if conn is None else contextlib.nullcontext(conn)) as conn:
            found = conn.execute(
                "SELECT d.*, t.status AS source_status FROM kanban_deliveries AS d "
                "LEFT JOIN tasks AS t ON t.id = d.source_task_id WHERE d.id = ?", (delivery_id,)).fetchone()
            red = found is not None and found["pull_request_head"] is not None and any(  # a hard failed check on H
                record.get("head") == found["pull_request_head"]
                for record in kd._recorded(conn, found["source_task_id"], "red_check_returned"))
            # The update step's record of this row: a builder continuation names its card, a clean update does not.
            continued = found is not None and any(
                isinstance(payload, dict) and payload.get("delivery_id") == delivery_id
                and payload.get("update_task_id") is not None
                for payload in (json.loads(text) for (text,) in conn.execute(
                    "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'delivery_updated'",
                    (found["source_task_id"],))))
            reviewed = found is not None and conn.execute(
                "SELECT 1 FROM task_events WHERE task_id = ? AND kind = 'delivery_review_cards_created' "
                "AND json_extract(payload, '$.head') = ?", (found["source_task_id"], found["pull_request_head"])
            ).fetchone() is not None
            # 08550e72: the review return's receipt of exactly this row's pull request at H with H's continuation,
            # and no release of it (the return-release rule's own record of an archived continuation).
            exact = found is not None and found["pull_request_head"] is not None and (
                lambda record: (record.get("delivery_id"), record.get("head"), record.get("pull_request_number")) == (
                    delivery_id, found["pull_request_head"], found["pull_request_number"]))
            reworks = [record["rework"] for record in kd._recorded(conn, found["source_task_id"], "review_returned")
                       if exact and exact(record) and record.get("rework") is not None]
            # cae211fe: the return-release rule's release of it: base_moved at H naming that continuation as spent
            released = bool(reworks) and any(
                isinstance(payload, dict) and exact(payload) and payload.get("released_return") in reworks
                for payload in (json.loads(text) for (text,) in conn.execute(
                    "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'delivery_base_moved'",
                    (found["source_task_id"],))))
            returned = bool(reworks) and not released and not any(
                exact(record) for record in kd._recorded(conn, found["source_task_id"], "review_return_archived"))
    except (sqlite3.Error, OSError, ValueError, TypeError):
        return None
    return (dict(found, red_check_returned=red, builder_continuation=continued, review_recorded=reviewed,
                 review_returned=returned, review_released=released) if found is not None else None)


def _repository_of(row: dict) -> Optional[str]:
    """A row's repository: the publish's own receipt once published, else the source card's GitHub origin."""
    from hermes_cli import kanban_delivery as kd

    if row["pull_request_number"] is not None:
        return canonical(row["receipt"])
    return canonical(kd._origin_repository(kd._repository(row["workspace_path"])) if row["workspace_path"] else None)


def paused(board: str, row: Optional[dict]) -> Optional[str]:
    """The typed pause of a delivery now, or None: delivery switched off, its board paused by its owner, archived or of
    unread ownership, or its source card no longer done (an owner hold, a block or a reopen)."""
    from hermes_cli import kanban_delivery as kd

    if not kd.delivery_settings() or not kd.exact_base_settings():
        return "delivery_disabled"
    return _stopped(board) or ("delivery_paused" if row is None or row.get("source_status") != "done" else None)


def _stopped(board: str) -> Optional[str]:
    """8bf16964: why ``board``'s dispatcher cannot tick, whatever the delivery settings say about new writes: paused by
    its owner, archived or of unread ownership, or not activated where strict activation applies; else None."""
    metadata = kb.read_board_metadata(board)
    if (metadata.get("dispatch_paused_by_owner") is True or metadata.get("archived") is True
            or not kb.board_ownership_verified(metadata)):
        return "board_paused"
    if _activation_required() and not kb.board_dispatch_allowed(metadata):
        return "board_inactive"  # the dispatcher's strict board and Project activation, only where it is on
    return None


def _activation_required() -> bool:
    """The dispatcher's own ``kanban.dispatch_require_board_activation`` (gateway/kanban_watchers.py): exactly true
    makes board activation apply; on a read that fails it is taken to apply, so nothing is granted on doubt."""
    try:
        from hermes_cli.config import load_config

        return ((load_config() or {}).get("kanban") or {}).get("dispatch_require_board_activation") is True
    except Exception:
        return True


# --- the slot -------------------------------------------------------------------------------------------------------

def _disposition(entry: dict, row: Optional[dict], now: int) -> Optional[tuple]:
    """``(state, reason)`` the owner's board row proves for ``entry`` now, or None to keep it as it is."""
    if row is None:
        return None  # unreadable, or no such row: the last proved state is kept
    state = row.get("pull_request_state")
    if state == _MERGED:
        return ("done", "merged")
    if state in _SENT:
        return None if entry["state"] == "reconciling" else ("reconciling", "merge_possibly_sent")
    if entry["state"] == "reconciling" and entry["reason"] not in _READ_BACK:
        return ("parked", state) if state in _LEFT else None  # only a proved outcome settles a possibly sent merge
    if unsettled(entry, row) and not (entry.get("operation") or "").endswith(":adopted"):
        return None  # an operation that may have been issued and that no board record accounts for: kept as it is
    # c5f91ead: an intent read back (its own effect adopted, its receipt still to write, or none issued) parks as below;
    # a reconciling one whose read-back failed or contradicted it ends only done or parked (facts point 10).
    if state in _LEFT:
        return ("parked", state)
    if (row.get("pull_request_number") is None and "approval_run_id" in row
            and row["approval_run_id"] != entry.get("approval_run_id")):
        return ("parked", "superseded")  # b6af0b88: a fresh approval of its row is a new episode, at the tail
    if state == "updated" and row.get("builder_continuation"):
        return ("parked", "builder_continuation")  # its builder works on it: the slot yields; a clean update keeps it
    if row.get("red_check_returned"):
        return ("parked", "red_check_returned")
    if row.get("review_returned"):
        return ("parked", "review_returned")  # 08550e72: a request for changes; its builder's work re-enters approved
    if row.get("pull_request_number") is None and row.get("publish_refusal") is not None:
        return ("parked", "publish_refused")
    if entry["state"] in _HOLDING and now >= entry["progress_until"]:
        return ("parked", "progress_deadline")  # b6af0b88: before a pause, so its clearance waives no expiry
    pause = paused(entry["board"], row)
    if pause is not None:
        return ("parked", pause)
    return None


@contextlib.contextmanager
def operation_guard(repository: str) -> Iterator[None]:
    """The repository operation guard: one effect or one takeover of the repository's slot at a time, across processes.
    It is held only around one effect, never through a CI or review wait. Raises :class:`Waiting` when busy."""
    from hermes_cli.sqlite_util import InitLockUnavailable, cross_process_init_lock

    path = _guard_path(repository)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with cross_process_init_lock(path, timeout_seconds=OPERATION_LOCK_SECONDS, required=True):
            yield
    except InitLockUnavailable:
        raise Waiting("admission_wait", f"the operation guard of {repository} is held elsewhere") from None


def _guard_path(repository: str) -> Path:
    return kb.kanban_home() / "kanban" / "admission-locks" / hashlib.sha256(repository.encode()).hexdigest()


def _enrollment_marker(board: str, delivery_id, *, make: bool = False) -> Path:
    """F3 (round 2): the durable evidence, read apart from the ledger, that the ledger recorded the delivery
    ``delivery_id`` of ``board``: a file next to the participation markers, named from the board and the delivery
    alone and never removed. ``make`` creates it, inside the ledger's transaction before the write that records the
    delivery commits; a marker that cannot be made raises :class:`Unresolved`, so that write fails with it."""
    key = f"{board}\0{delivery_id}".encode()
    path = _guard_path("").parent / f"enrolled-{hashlib.sha256(key).hexdigest()}"
    if make:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch(exist_ok=True)
        except OSError as error:
            raise Unresolved(f"the enrollment marker of delivery {delivery_id} cannot be made: {error}") from None
    return path


def unsettled(entry: dict, row: dict) -> bool:
    """The entry's last remote operation may have been issued and the board row does not account for it: a pull
    request creation or fast-forward of the entry's generation with no receipt of the pull request at its candidate
    (its return, sent or answered, and any refusal are no proof that CI did not start), a push sent with no answer,
    not recorded at its candidate and not refused by the publish's own read, a review sent with no record of its cards
    at its candidate, a merge send with no arm record. Missing or contradictory evidence stays unsettled; nothing
    parks, advances or grants past it. c5f91ead: an intent read back as not issued is settled; one whose own effect
    was read back and adopted is settled for a push or review, and for a creation or fast-forward once its receipt is
    written."""
    found = _OPERATION.fullmatch(entry.get("operation") or "")
    if found is None or found.group(5) == "unissued":
        return False  # c5f91ead: read back, and not issued
    kind, candidate = found.group(1), found.group(3)
    published = row.get("pull_request_number") is not None and row.get("pull_request_head") == candidate
    if kind in ("pull_request", "fast_forward"):  # 94862fd3: only the board receipt accounts for a change of CI
        # One of an earlier generation was accounted for when the generation advanced past it.
        return int(found.group(2)) == entry.get("generation") and not published
    if found.group(5) != "sent":
        return False
    if kind == "merge":
        return row.get("pull_request_state") not in (*_SENT, _MERGED, *_LEFT)
    if kind == "review":
        return not (row.get("pull_request_head") == candidate and row.get("review_recorded"))
    return not published and row.get("publish_refusal") is None


def settle(repository: str) -> None:
    """Move each entry of ``repository`` to what its board row proves: a recorded merge ends it, a possibly sent merge
    keeps it reconciling, an outcome off the delivery path, a fresh approval of its unpublished row (b6af0b88: the
    episode is superseded), a builder continuation, the progress deadline or a pause parks it (its generation advanced,
    so an operation of the old one cannot pass its guard). The board rows are read
    under the same operation guard that every effect is issued under, so no effect runs between their read and the
    compare and swap; the read keeps no ledger transaction open."""
    with operation_guard(repository):
        now = int(time.time())
        with _ledger() as conn:
            entries = [entry for entry in _entries(conn, repository) if entry["state"] in ("queued", *_HOLDING)]
        changes = []
        for entry in entries:
            row = _row(entry["board"], entry["delivery_id"])
            if row is not None and entry["state"] in _HOLDING:  # c5f91ead: before the deadline and pause rules
                entry = _read_back(repository, entry, row)
            found = _disposition(entry, row, now)
            if found is not None and found[0] == "parked":
                try:  # 51ec9950: the parked generation's unstarted reviews are held before its slot yields
                    _hold_reviews(entry, row, found[1])
                except (sqlite3.Error, OSError, ValueError, TypeError) as error:
                    logger.warning("kanban delivery admission: %s entry %s keeps its slot: its reviews cannot be "
                                   "held: %s", repository, entry["id"], type(error).__name__)
                    continue
            if found is not None:
                changes.append((entry, found))
        if not changes:
            return
        with _ledger() as conn, _txn(conn):
            for entry, (state, reason) in changes:
                fenced = entry["generation"] + (1 if state == "parked" else 0)
                if _swap(conn, entry, state=state, reason=reason, generation=fenced):
                    logger.info("kanban delivery admission: %s entry %s %s -> %s (%s)", repository, entry["id"],
                                entry["state"], state, reason)


def _read_back(repository: str, entry: dict, row: dict) -> dict:
    """c5f91ead (facts 13 and 14): inside :func:`settle`'s operation guard, so no effect of the repository runs, an
    intent other than a merge send that the board row does not account for is read back, read-only and even on a
    pause: the delivery branch's head and its open pull requests, by the publisher's own reads, and for a review intent
    the board's review cards of its candidate. Its own matching effect is adopted (``adopted``: the publisher's adopt
    decision writes the board receipt of a creation or fast-forward), no such effect records it not issued
    (``unissued``); a read that fails, or that contradicts the intent, keeps it unresolved: the entry is reconciling
    with a typed reason. No ledger transaction is open during the reads. Returns the entry as stored now."""
    from hermes_cli import kanban_delivery as kd
    from hermes_cli.kanban_delivery_github import GitHubTransportError

    found = _OPERATION.fullmatch(entry.get("operation") or "")
    if (found is None or found.group(1) == "merge" or found.group(5) not in ("sent", "answered")
            or entry["state"] == "reconciling" and entry["reason"] not in _READ_BACK or not unsettled(entry, row)):
        return entry
    try:
        outcome = _effect(repository, entry, found.group(1), found.group(3))
    except (kd.PublishRefused, GitHubTransportError, sqlite3.Error, OSError, ValueError, TypeError) as error:
        logger.warning("kanban delivery admission: %s entry %s is not read back: %s", repository, entry["id"],
                       type(error).__name__)
        outcome = "read_back_failed"
    if outcome in ("adopted", "unissued"):
        changes = {"operation": f"{':'.join(found.group(1, 2, 3))}:{found.group(4) or ''}:{outcome}"}
    else:
        changes = {"state": "reconciling", "reason": outcome}
    if dict(entry, **changes) == entry:
        return entry
    with _ledger() as conn, _txn(conn):
        if not _swap(conn, entry, **changes):
            return entry  # moved while it was read: the next pass reads it again
    logger.info("kanban delivery admission: %s entry %s read back: %s", repository, entry["id"], outcome)
    return dict(entry, **changes)


def _effect(repository: str, entry: dict, kind: str, candidate: str) -> str:
    """What GitHub and the board show of ``entry``'s intent ``kind`` at ``candidate``: ``adopted``, ``unissued``, or
    ``read_back_contradicts`` (with the branch not at a push's or fast-forward's candidate: a pull request of the
    branch at another head or base, or more than one; a creation or review with the branch elsewhere; a branch write
    with its pull request at the candidate and the branch elsewhere). Raises when a read fails."""
    from hermes_cli import kanban_delivery as kd
    from hermes_cli.kanban_delivery_github import GitHubTransport

    github = GitHubTransport("publish", repository)
    branch = kd.delivery_branch(entry["source_task_id"])
    pulls = kd._open_pulls(github, repository, branch)
    at = kd._branch_head(github, branch)
    if kind in ("push", "fast_forward") and at == candidate:
        return "adopted"  # the branch write is its own effect; its pull request follows the branch
    own = [pull for pull in pulls if (pull["head"], pull["base"]) == (candidate, kd._PULL_REQUEST_BASE)]
    # A fast-forward not issued leaves its pull request at the branch's head
    other = [pull for pull in pulls if pull not in own and not (
        kind == "fast_forward" and (pull["head"], pull["base"]) == (at, kd._PULL_REQUEST_BASE))]
    if other or len(own) > 1:
        return "read_back_contradicts"
    if kind == "review":
        if at != candidate:
            return "read_back_contradicts"
        path = board_store(entry["board"])
        if path is None:
            raise OSError(f"board {entry['board']} is not in the root registry")
        prefix = kd.review_key(entry["source_task_id"], candidate, "")
        with kb.connect_closing(db_path=path) as conn:
            cards = conn.execute("SELECT COUNT(*) FROM tasks WHERE substr(idempotency_key, 1, ?) = ?",
                                 (len(prefix), prefix)).fetchone()[0]
        return "adopted" if cards else "unissued"
    if kind == "pull_request":
        return "read_back_contradicts" if at != candidate else ("adopted" if own else "unissued")
    return "read_back_contradicts" if own else "unissued"  # push or fast_forward, the branch elsewhere


def reconcile(repository: str, board: str) -> None:
    """75af8d50: on this board's pass, a holder of ``repository`` on another board that cannot dispatch now (its owner
    paused it, or the strict activation does not let it run), whose merge may have been sent (its row pending, armed or
    unknown), is read back as its own board's merge step reads it: an orphaned pending arm becomes unknown, and an armed
    or unknown arm records the merge GitHub shows, through the existing exact-head proof and intake. Read-only towards
    GitHub: nothing is sent again. A failure leaves the row as it is for a later pass."""
    from hermes_cli import kanban_delivery as kd

    with _ledger() as conn:
        holders = [entry for entry in _entries(conn, repository)
                   if entry["state"] in _HOLDING and entry["board"] != board]
    for entry in holders:
        path = board_store(entry["board"])
        if path is None or _stopped(entry["board"]) is None:  # 8bf16964: also after exact base is switched off
            continue  # its own board's merge step reads it, or its store is not one the registry names
        try:
            row = _published_row(path, entry["delivery_id"])
            if row is not None and row["pull_request_state"] == kd._PENDING and kd._orphaned(path, row):
                row = _published_row(path, entry["delivery_id"])
            if row is not None and row["pull_request_state"] in (kd._ARMED, kd._ARM_UNKNOWN):
                kd._record_merge(path, row)
        except Exception as error:  # the pass goes on; a later one reads the row again
            logger.warning("kanban delivery admission: %s entry %s is not read back on board %s: %s", repository,
                           entry["id"], board, type(error).__name__)


def _published_row(path: Path, delivery_id: int) -> Optional[dict]:
    """A published delivery row as the merge step selects it, with its publish receipt's repository."""
    from hermes_cli import kanban_delivery as kd

    with kb.connect_closing(db_path=path) as conn:
        found = conn.execute(f"SELECT d.*, {kd._RECEIPT.format('d')} AS repository FROM kanban_deliveries AS d "
                             "WHERE d.id = ? AND d.pull_request_number IS NOT NULL", (delivery_id,)).fetchone()
    return dict(found) if found is not None else None


_HELD = "kanban delivery admission: held while the slot of its delivery is parked"


def _review_cards(conn: sqlite3.Connection, row: dict) -> list:
    """The review cards the board recorded for the row's pull request at its head."""
    payloads = [json.loads(text) for (text,) in conn.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'delivery_review_cards_created' ORDER BY id",
        (row["source_task_id"],))]
    return [card for payload in payloads if (payload.get("delivery_id"), payload.get("head")) == (
        row["id"], row["pull_request_head"]) for card in payload.get("cards") or ()]


def _hold_reviews(entry: dict, row: dict, reason: str) -> None:
    """51ec9950: before a parked entry yields, its generation's review cards that no run has started are held in one
    transaction of its board: blocked with no run made, so the dispatcher launches none of them. A started card runs
    on; what any review proves is judged by the existing head, base and attempt rules."""
    from hermes_cli import kanban_delivery_deadline as deadline

    path = board_store(entry["board"])
    if path is None or row.get("pull_request_head") is None:
        return
    with kb.connect_closing(db_path=path) as conn, kb.write_txn(conn):
        for card in _review_cards(conn, row):
            found = conn.execute("SELECT status, current_run_id FROM tasks WHERE id = ?", (card,)).fetchone()
            if found is not None and found["status"] == "ready" and found["current_run_id"] is None:
                with deadline.uncounted(conn, card, reason):
                    kb._block_task_within_txn(conn, card, reason=f"{_HELD} ({reason})", kind="transient",
                                              expected_run_id=None, synthesize_run=False)


def _release_reviews(entry: dict) -> None:
    """51ec9950: once its entry holds the slot again, the review cards held for its row at its head go back to the
    dispatcher; a card blocked for any other reason stays as it is. d699a4ed: only once the review step's own reads
    accept the evidence again, read now: the pull request open at the same candidate (:func:`kd._review_pull`), main as
    the review reads it (:func:`kd._review_base`: a main that left the candidate's checked base records base_moved, the
    existing path to fresh evidence by a clean update, and nothing is released) and each required check of the
    candidate green in its newest suite; then under the entry's guard (generation, approval, deadline, pause). Else the
    cards stay held, and a later pass tries again while the entry holds the slot."""
    from hermes_cli import kanban_delivery as kd
    from hermes_cli.kanban_delivery_github import GitHubTransport

    path = board_store(entry["board"])
    row = _published_row(path, entry["delivery_id"]) if path is not None else None
    if row is None or row["pull_request_state"] != "review_cards_created" or canonical(
            row["repository"]) != entry["repository"]:
        return
    with kb.connect_closing(db_path=path) as conn:
        held = [card for card in _review_cards(conn, row) if _on_hold(conn, card)]
        read = kd._source_read(conn, row["source_task_id"])
    if not held:
        return
    repository, head = row["repository"], row["pull_request_head"]
    github = GitHubTransport("read_checks", repository)
    if not kd._review_pull(path, github, repository, row)[0] or not kd._review_base(
            path, github, repository, row, read)[0] or not _green(github, repository, head):
        return  # closed outside, left the candidate, base_moved recorded, or CI not green on it now: still held
    with guard(path, entry, "review", head), kb.connect_closing(db_path=path) as conn:
        for card in held:
            if _on_hold(conn, card):
                kb.unblock_task(conn, card)


def _on_hold(conn: sqlite3.Connection, card: str) -> bool:
    """The card is blocked, last by the admission's hold."""
    last = conn.execute("SELECT t.status, (SELECT payload FROM task_events WHERE task_id = t.id AND kind = "
                        "'blocked' ORDER BY id DESC LIMIT 1) AS blocked FROM tasks AS t WHERE t.id = ?",
                        (card,)).fetchone()
    return (last is not None and last["status"] == "blocked" and last["blocked"] is not None
            and str(json.loads(last["blocked"]).get("reason") or "").startswith(_HELD))


def _green(github, repository: str, head: str) -> bool:
    """d699a4ed: each required check of ``head``, by its name as the review step reads it, is one run in its newest
    suite and green now; anything else (pending, red, cancelled, missing, doubled, a partial page) is not."""
    from hermes_cli import kanban_delivery as kd
    from hermes_cli.kanban_delivery_fences import _required_check, load_policy

    policy = kd._with_owner_list(load_policy(kd._POLICY_FILE.read_text(encoding="utf-8")))
    required = policy.required_checks.get(repository) or ()
    for name in required:
        runs, count = kd._page(github, f"/repos/{repository}/commits/{head}/check-runs", "check_runs",
                               filter="latest", check_name=name)
        found = [run for run in runs if run.get("name") == name]
        suites = [run["check_suite"].get("id") if isinstance(run.get("check_suite"), dict) else None
                  for run in found]
        if len(found) > 1 and all(type(suite) is int for suite in suites):
            found = [run for run in found if run["check_suite"]["id"] == max(suites)]
        if count > 100 or len(runs) != count or len(found) != 1 or _required_check(
                name, head, {"check_runs": found, "statuses": []}) != "success":
            return False
    return bool(required)


def _register(repository: str, board: str, rows: list, flying: list = ()) -> None:
    """Register the repository's unregistered eligible rows, one group in one transaction: sorted by approval time,
    board and row, each at the tail. A parked logical delivery re-enters at the tail only with a new approved row (or a
    fresh approval of its row, b6af0b88), or, parked by a pause (also published, in ``flying``; also the strict
    activation's; c9680ee3: also with its clean update prepared and unpublished), once the pause is cleared. One parked
    only for its time re-enters behind them all (:mod:`hermes_cli.kanban_delivery_deadline`)."""
    from hermes_cli import kanban_delivery_deadline as deadline

    released = _released(repository)  # board reads, before the ledger's transaction
    late = deadline.released(repository)
    now = int(time.time())
    with _ledger() as conn, _txn(conn):
        for entry, reason in released:  # cae211fe, c9680ee3: proved by the existing rules, at the tail
            _swap(conn, entry, state="queued", seq=_tail(conn, repository), reason=reason, enqueued_at=now,
                  granted_at=None, progress_until=None)
        entries = _entries(conn, repository)
        # An eligibility episode is the row and its approval: a fresh approval of the same row (an owner reopen
        # approved again) is a new episode, which re-enters at the tail.
        known = {(entry["board"], entry["delivery_id"], entry["approval_run_id"]) for entry in entries}
        open_ = {(entry["board"], entry["source_task_id"]): entry for entry in entries if entry["state"] != "done"}
        group = [(owner, row, True) for owner, row in rows] + [(owner, row, False) for owner, row in flying]
        for owner, row, new in sorted(group, key=lambda item: (item[1]["created_at"], item[0], item[1]["id"])):
            current = open_.get((owner, row["source_task_id"]))
            if (owner, row["id"], row["approval_run_id"]) in known or not new and (owner, row["id"]) in {
                    (entry["board"], entry["delivery_id"]) for entry in entries}:
                if (current is not None and current["delivery_id"] == row["id"] and current["state"] == "parked"
                        and current["reason"] in _PAUSES and paused(owner, row) is None):
                    # The pause is cleared on durable proof: the row re-enters at the tail, revalidated at its grant.
                    _swap(conn, current, state="queued", seq=_tail(conn, repository), reason="resumed",
                          enqueued_at=now, granted_at=None, progress_until=None)
                continue
            if not new:
                continue  # a published row the ledger does not know, from before admission, is never registered
            if current is not None and current["state"] != "parked":
                continue  # the logical delivery holds or waits already; a clean update moves it on in its slot
            _enrollment_marker(owner, row["id"], make=True)  # F3 (round 2): before the write recording it commits
            if current is not None:
                _swap(conn, current, state="queued", seq=_tail(conn, repository), delivery_id=row["id"],
                      head=row["source_head"], approval_run_id=row["approval_run_id"], candidate=None,
                      reason="reentered", enqueued_at=now, granted_at=None, progress_until=None)
                continue
            conn.execute(
                "INSERT INTO admission (repository, board, source_task_id, delivery_id, approval_run_id, head, "
                "generation, seq, state, enqueued_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, 0, ?, 'queued', ?, ?)",
                (repository, owner, row["source_task_id"], row["id"], row["approval_run_id"], row["source_head"],
                 _tail(conn, repository), now, now))
        for entry, approval in late:  # queued and recorded together, so no other pass returns the same turn again
            if _swap(conn, entry, state="queued", seq=_tail(conn, repository), reason=deadline.RETURNED,
                     enqueued_at=now, granted_at=None, progress_until=None):
                deadline.record(conn, entry, approval, now)
    deadline.close_stale(repository)


def _released(repository: str) -> list:
    """The parked entries of ``repository`` whose reason durable proof cleared, each with its reason to re-enter; the
    entry's row carries the entry's approval and is not paused now. cae211fe (facts 11 and 13): parked for a review
    return that the existing return-release rule released since (:func:`parked_return`), the row recording the release
    at its head (``released``). c9680ee3 (facts 13 and 14): parked by a pause with its clean update prepared and not
    published (:func:`_prepared`), which neither the parked row nor a fresh approval brings back (``resumed``). Each
    re-enters at the tail and is revalidated at its grant, like any other; the prepare reads main again."""
    with _ledger() as conn:
        parked = [entry for entry in _entries(conn, repository) if entry["state"] == "parked"
                  and (entry["reason"] == "review_returned" or entry["reason"] in _PAUSES)]
    found = []
    for entry in parked:
        row = _row(entry["board"], entry["delivery_id"])
        if (row is None or row.get("approval_run_id") != entry["approval_run_id"]
                or paused(entry["board"], row) is not None):
            continue
        if entry["reason"] == "review_returned":
            if row["review_released"]:
                found.append((entry, "released"))
        elif _prepared(entry, row):
            found.append((entry, "resumed"))
    return found


def _prepared(entry: dict, row: dict) -> bool:
    """c9680ee3: the entry's logical delivery has a clean update prepared and not published: an unpublished row of the
    source card at the entry's approval, with no refusal, at the update head of the kernel's clean record of it
    (``delivery_updated``, :func:`hermes_cli.kanban_delivery._clean_record`), which names the entry's row as the row it
    updated, or is the entry's row itself. False when the board cannot be read."""
    from hermes_cli import kanban_delivery as kd

    path = board_store(entry["board"])
    if path is None:
        return False
    source = entry["source_task_id"]
    try:
        with kb.connect_closing(db_path=path) as conn:
            for found in conn.execute(
                    "SELECT id, source_head FROM kanban_deliveries WHERE source_task_id = ? AND approval_run_id IS ? "
                    "AND pull_request_number IS NULL AND pull_request_state IS NULL AND publish_refusal IS NULL",
                    (source, entry["approval_run_id"])).fetchall():
                record = kd._clean_record(conn, source, found["source_head"])
                named = record.get("delivery_id") if isinstance(record, dict) else None
                if record is not None and record.get("clean") is True and (
                        found["id"] == entry["delivery_id"] or type(named) is int and named == entry["delivery_id"]):
                    return True
    except (sqlite3.Error, OSError, ValueError, TypeError):
        return False
    return False


def _scan(repository: str) -> tuple:
    """Every authorized board's rows of ``repository``: the eligible unpublished ones and the published ones in
    flight. Raises :class:`Unresolved` when a board cannot be read, so no slot is granted on a partial view. c8c7c371:
    the unpublished clean update of a published delivery the ledger does not hold (in flight from before admission)
    is that delivery in flight, its pull request open until the update moves it on. A published row whose source card
    is archived is not in flight, as nothing settles it (the review pass reads a pull request only while its source
    card is done) and it would hold every later delivery back for good; one whose merge may have been sent
    (``_SENT``) still settles first."""
    eligible, flying = [], []
    with _ledger() as conn:
        held = {(entry["board"], entry["source_task_id"]) for entry in _entries(conn, repository)
                if entry["state"] != "done"}
    for board in _boards():
        path = board_store(board)
        try:
            rows = _rows(path)
        except (sqlite3.Error, OSError, TypeError) as error:
            raise Unresolved(f"board {board} cannot be read: {type(error).__name__}") from None
        for row in rows:
            if _repository_of(row) != repository:
                continue
            if row["pull_request_number"] is None:
                if (row["pull_request_state"] is None and (board, row["source_task_id"]) not in held
                        and _continued(path, row) is not None):
                    flying.append((board, row))
                elif (row["pull_request_state"] is None and row["publish_refusal"] is None
                        and row["source_status"] == "done" and _SHA.fullmatch(row["source_head"] or "")
                        and paused(board, row) is None and _approved(board, row)):
                    eligible.append((board, row))
            elif row["pull_request_state"] in _IN_FLIGHT and (
                    row["source_status"] != "archived" or row["pull_request_state"] in _SENT):
                flying.append((board, row))
    return eligible, flying


def _continued(path: Path, row: dict) -> Optional[int]:
    """c8c7c371: the pull request an unpublished row moves on: the kernel's clean update record of the row's head
    (delivery_updated, clean, naming it the updated head) names a published row of the same source card with that pull
    request. None for any other row, and for one whose source card has no unfinished delivery (the owner decision of
    2026-11-04: a row parked with head_moved is finished once its delivery moved to a replacement card, and no later
    pass moves it on). Raises :class:`Unresolved` when the board cannot be read."""
    from hermes_cli import kanban_delivery as kd

    try:
        with kb.connect_closing(db_path=path) as conn:
            if not kd.unfinished_delivery_task_ids(conn, [row["source_task_id"]]):
                return None
            record = kd._clean_record(conn, row["source_task_id"], row["source_head"])
            if not isinstance(record, dict) or record.get("clean") is not True:
                return None
            predecessor, number = record.get("delivery_id"), record.get("pull_request_number")
            if type(predecessor) is not int or type(number) is not int:
                return None
            found = conn.execute("SELECT 1 FROM kanban_deliveries WHERE id = ? AND source_task_id = ? "
                                 "AND pull_request_number = ?", (predecessor, row["source_task_id"], number)).fetchone()
    except (sqlite3.Error, OSError, TypeError) as error:
        raise Unresolved(f"the update record of delivery {row['id']} cannot be read: {type(error).__name__}") from None
    return number if found is not None else None


def _approved(board: str, row: dict, updated: bool = False) -> bool:
    """The kernel's own approval proof of the row's head, as the publish proves it before GitHub is touched
    (``approval_facts`` and the approval half of the publish fence): only a delivery the kernel can prove registers.
    c9680ee3: with ``updated``, a head the kernel's clean record names the update of the approved head H is proved on
    H's approval, as the publish proves it; the fence judges the update itself."""
    from hermes_cli import kanban_delivery as kd

    try:
        with kb.connect_closing(db_path=board_store(board)) as conn:
            approval = kd.approval_facts(conn, row["source_task_id"], row["source_head"])
            record = kd._clean_record(conn, row["source_task_id"], row["source_head"]) if updated else None
        if (record is not None and record.get("clean") is True and approval["head_commit"] is not None
                and record.get("head") == approval["head_commit"]):
            approval = {**approval, "bound_head": approval["head_commit"]}
        return kd.decide_publish(approval, dict(kd._NO_LEDGER), dict(kd._NO_REMOTE)).allowed
    except Exception:
        return False


def _grant(repository: str, flying: list) -> Optional[dict]:
    """The oldest queued entry gets the slot, when the repository has no holder, no unresolved entry and no delivery
    in flight that the ledger does not know (published before admission was on). Only an entry whose board the existing
    activation and pause rules let run now is granted: one that cannot run never occupies the slot. 4877: its pause is
    read again at the grant, under the repository's operation guard and inside the transaction that grants it, and
    inside the serialization boundary it shares with every supported pause writer of its board, whatever Kanban root or
    legacy DB pin each process has (:func:`_boundary`), held until that transaction commits; a pause since the reads
    before refuses with :class:`Waiting` naming that scope, and nothing is written. Returns the holder, if any."""
    from hermes_cli import kanban_delivery as kd

    with _ledger() as conn:
        ready = {entry["id"] for entry in _entries(conn, repository) if entry["state"] == "queued"}
    ready = {entry_id for entry_id in ready if _runs(repository, entry_id)}  # board reads, no ledger transaction
    now = int(time.time())
    granted = None
    with operation_guard(repository):
        with _ledger() as conn:  # the entry the grant takes, read with no transaction: its board's boundary is taken
            first = _first(_entries(conn, repository), flying, ready)
        if first is None or first["state"] != "queued":
            return first
        with _boundary(first["board"]) as board, _ledger() as conn, _txn(conn):
            again = _first(_entries(conn, repository), flying, ready)
            if again is None or again["state"] != "queued":
                return again
            if again != first:
                return None  # not the entry the boundary was taken for: nothing is granted this pass
            row = None if board is None else _row(first["board"], first["delivery_id"], board)  # never opens a store
            pause = paused(first["board"], row)  # as it is at the grant
            if pause is not None:  # paused before the boundary: the transaction rolls back and no slot is held
                scope = (f"board {first['board']}" if pause in ("board_paused", "board_inactive")
                         else "exact base" if pause == "delivery_disabled" and not kd.exact_base_settings()
                         else f"delivery {first['delivery_id']}")
                detail = f"delivery {first['delivery_id']} is paused at its grant: {pause} ({scope})"
                raise Waiting("admission_wait", detail)
            if _swap(conn, first, state="active", generation=first["generation"] + 1, granted_at=now,
                     progress_until=now + PROGRESS_SECONDS, reason="granted"):
                granted = dict(first, state="active", generation=first["generation"] + 1, granted_at=now,
                               progress_until=now + PROGRESS_SECONDS)
    return granted


def _first(entries: list, flying: list, ready: set) -> Optional[dict]:
    """The grant's choice on ``entries``: the holder, if any; None while a delivery in flight that the ledger does not
    know settles first (facts point 24) or no queued entry can run; else the oldest queued entry that can run."""
    holders = [entry for entry in entries if entry["state"] in _HOLDING]
    if holders:
        return holders[0]
    known = {(entry["board"], entry["delivery_id"]) for entry in entries}
    if any((board, row["id"]) not in known for board, row in flying):
        return None
    return next((entry for entry in entries if entry["state"] == "queued" and entry["id"] in ready), None)


@contextlib.contextmanager
def _boundary(board: str) -> Iterator[Optional[sqlite3.Connection]]:
    """4877: the serialization boundary a grant shares with the supported pause writers of ``board``, taken in their
    order: the board's global ownership guard at the root (its owner's pause, resume, deactivation and archive hold it
    through their write of the board, whatever legacy DB pin each process has), the process's configuration lock and
    the lock of the effective configuration file (every writer of the delivery, exact base and activation settings, of
    any profile, ordinary or governed, from any Kanban root), the board's dispatch lock and a write lock of its store
    that writes nothing (each transition of a source card), at the root registry's path, never a worker's pin. Each
    part is waited for at most ``OPERATION_LOCK_SECONDS``. fa45b373: the store is opened and prepared first, under the
    operation guard and before the configuration lock, in the order of every other open (the store-init mutex, then
    the configuration read of its journal mode); under the configuration lock no store is opened and no store-init
    mutex is taken, and once the locks are held a store that is no longer the board's canonical one refuses. Yields
    the connection holding the board's write lock; None for a board with no store, whose row then reads None (paused),
    and which takes no ownership guard. Raises :class:`Waiting` naming a part that is busy, refused or changed;
    everything taken is released on every exit."""
    from hermes_cli.config import _CONFIG_LOCK, _config_file_lock, get_config_path

    def unlocked(error):
        return Waiting("admission_wait", f"the store of board {board} cannot be locked: {type(error).__name__}")

    with contextlib.ExitStack() as held:
        path, conn = board_store(board), None
        if path is not None:
            try:
                identity = _identity(path)  # before the open: a store replaced after it no longer matches
                conn = held.enter_context(contextlib.closing(kb.connect(db_path=path)))
                conn.execute(f"PRAGMA busy_timeout = {int(OPERATION_LOCK_SECONDS * 1000)}")
            except (sqlite3.Error, OSError, ValueError, kb.BoardFenceClosedError) as error:
                raise unlocked(error) from None
            held.enter_context(_ownership_guard(board))
        if not _CONFIG_LOCK.acquire(timeout=OPERATION_LOCK_SECONDS):
            raise Waiting("admission_wait", f"the configuration lock is busy at the grant on board {board}")
        held.callback(_CONFIG_LOCK.release)
        try:
            held.enter_context(_config_file_lock(get_config_path(), wait_seconds=OPERATION_LOCK_SECONDS))
        except (TimeoutError, RuntimeError) as error:
            state = "busy" if isinstance(error, TimeoutError) else "refused"
            raise Waiting("admission_wait",
                          f"the configuration file lock is {state} at the grant on board {board}") from None
        if conn is None:
            yield None
            return
        if not held.enter_context(kb._dispatch_tick_lock(path, wait_seconds=OPERATION_LOCK_SECONDS, fail_open=False)):
            raise Waiting("admission_wait", f"the dispatch lock of board {board} is busy")
        try:
            conn.execute("BEGIN IMMEDIATE")  # raw: it writes nothing, so no removal fence or delegated-child check
        except sqlite3.Error as error:
            raise unlocked(error) from None
        held.callback(lambda: conn.in_transaction and conn.execute("ROLLBACK"))
        try:
            same = board_store(board) == path and _identity(path) == identity
        except OSError:
            same = False
        if not same:
            raise Waiting("admission_wait", f"the store of board {board} changed at the grant")
        yield conn


@contextlib.contextmanager
def _ownership_guard(board: str) -> Iterator[None]:
    """4877 (F-B): the board's global ownership guard, the file its owner's lifecycle actions lock at the root
    (``owner_workspace._global_board_guard``), taken as they take it but tried for at most ``OPERATION_LOCK_SECONDS``.
    Raises :class:`Waiting` naming it when it is busy or cannot be locked."""
    from hermes_cli.kanban_db_connect import _try_lock_nb, _unlock

    deadline, handle = time.monotonic() + OPERATION_LOCK_SECONDS, None
    try:
        slug = kb._normalize_board_slug(board) or kb.DEFAULT_BOARD
        lock = kb.kanban_home() / "kanban" / "locks" / f"board-{slug}.lock"
        lock.parent.mkdir(parents=True, exist_ok=True)
        if kb._IS_WINDOWS and (not lock.exists() or lock.stat().st_size == 0):
            lock.write_text(" ", encoding="utf-8")
        handle = open(lock, "r+" if kb._IS_WINDOWS else "a+", encoding="utf-8")
        while True:
            try:
                if _try_lock_nb(handle):
                    break
            except OSError:
                if not kb._IS_WINDOWS:  # Windows refuses a held range with an OSError
                    raise
            if time.monotonic() >= deadline:
                raise Waiting("admission_wait", f"the ownership guard of board {board} is busy at the grant")
            time.sleep(0.05)
    except (OSError, ValueError) as error:
        if handle is not None:
            handle.close()
        raise Waiting("admission_wait", f"the ownership guard of board {board} cannot be locked: "
                      f"{type(error).__name__}") from None
    except Waiting:
        handle.close()
        raise
    try:
        yield
    finally:
        with contextlib.suppress(OSError):
            _unlock(handle)
        handle.close()


def _identity(path: Path) -> tuple:
    """The file a store's path names now, as the kernel tells files apart."""
    found = path.stat()
    return found.st_dev, found.st_ino


def _release(repository: str, holder: dict) -> None:
    """51ec9950, d699a4ed: after the ledger's transaction, on each pass while it holds the slot, the holder's reviews
    held while it was parked, once its evidence is read again (:func:`_release_reviews`); a failure keeps them held."""
    try:
        _release_reviews(holder)
    except Exception as error:  # a read or the guard refused: held, and a later pass reads again
        logger.warning("kanban delivery admission: %s entry %s: its held reviews stay held this pass: %s",
                       repository, holder["id"], type(error).__name__)


def _runs(repository: str, entry_id: int) -> bool:
    """The queued entry's board and row can run now under the existing pause and activation rules, and the kernel
    still proves its approval (c9680ee3: of an unpublished clean update, on H's approval, :func:`_approved`; so too of
    a published one that went back to the queue when its time ran out)."""
    from hermes_cli import kanban_delivery_deadline as deadline

    with _ledger() as conn:
        entry = conn.execute("SELECT * FROM admission WHERE id = ? AND repository = ?", (entry_id, repository)).fetchone()
        late = entry is not None and deadline.returned(conn, entry, entry["approval_run_id"])
    if entry is None:
        return False
    row = _row(entry["board"], entry["delivery_id"])
    return (row is not None and paused(entry["board"], row) is None and row.get("approval_run_id") == entry[
        "approval_run_id"] and _approved(entry["board"], {**row, "source_head": row["source_head"]},
                                         updated=late or row.get("pull_request_number") is None))


def waiting_rows(db_path: Path) -> list:
    """The publish step's selection on the board whose file is ``db_path``: settle and register every repository the
    ledger governs, grant its slot if it is free and admission applies, and return this board's delivery rows that must
    not be leased now (queued behind another, behind a retained owner that drains, or of a repository whose ledger is
    unresolved). [] when the setting names no repository and no ledger exists: nothing is read or created."""
    from hermes_cli import kanban_delivery as kd
    from hermes_cli import kanban_delivery_deadline as deadline

    if not enrolled():
        return []  # never enrolled: today's selection
    board = kd._board_slug(db_path)
    try:
        rows = _rows(Path(db_path))
    except (sqlite3.Error, OSError):
        return []
    by_repository: dict = {}
    for row in rows:
        if row["pull_request_number"] is None and row["pull_request_state"] is None:
            repository = _repository_of(row)
            if repository is not None and governs(repository):
                by_repository.setdefault(repository, []).append((row["id"], row["source_task_id"]))
    try:  # this board's holders, paused entries and late or returned ones are settled and resumed on its own pass too
        if ledger_path().is_file():
            with _ledger() as conn:
                for entry in conn.execute("SELECT repository, board, state, reason FROM admission "
                                          "WHERE state IN ('active', 'reconciling', 'parked') "
                                          "OR state = 'queued' AND reason = ?",
                                          (deadline.RETURNED,)):
                    if (entry["board"] == board
                            and (entry["state"] != "parked" or entry["reason"] in (*_PAUSES, deadline.REASON))
                            and entry["repository"] not in by_repository and governs(entry["repository"])):
                        by_repository[entry["repository"]] = []  # nothing of this board waits: nothing to skip
    except (Unresolved, sqlite3.Error, OSError):
        pass  # the passes of a board with rows waiting refuse to grant on an unresolved ledger
    skipped = []
    for repository, ids in sorted(by_repository.items()):
        try:
            if board_store(board) is None:
                raise Unresolved(f"board {board} is not in the root registry")
            reconcile(repository, board)  # 75af8d50: a holder whose board cannot dispatch settles read-only here
            settle(repository)
            today = set()
            if applies(repository):
                eligible, flying = _scan(repository)
                _register(repository, board, eligible, flying)
                holder = _grant(repository, flying)
                if holder is not None and holder["state"] == "active":
                    _release(repository, holder)
                # c8c7c371: the clean update of a delivery in flight from before admission moves its pull request on
                # today's path (admit), as that delivery is never registered.
                today = {row["id"] for owner, row in flying if owner == board and row["pull_request_number"] is None}
            else:  # switched off or lost with an owner retained: it drains under its guard; nothing new is granted
                with _ledger() as conn:
                    holder = next((entry for entry in _entries(conn, repository) if entry["state"] in _HOLDING), None)
                if holder is None:
                    continue  # drained: today's path
        except (Unresolved, Waiting, sqlite3.Error, OSError) as error:
            logger.warning("kanban delivery admission: %s grants no slot: %s", repository, error)
            skipped += [delivery_id for delivery_id, _ in ids]
            continue
        # The holder's own logical delivery may be leased: its row, or a clean update of it in the same slot.
        held = holder["source_task_id"] if holder is not None and holder["board"] == board else None
        skipped += [delivery_id for delivery_id, source in ids if source != held and delivery_id not in today]
    return skipped


def enrolled() -> bool:
    """The setting names a repository or a ledger exists; otherwise nothing of admission is read or created."""
    return bool(admission_repositories()) or ledger_path().is_file()


@contextlib.contextmanager
def takeover(db_path: Path, delivery_id: int) -> Iterator[None]:
    """910cd15a: the publish lease of an unpublished row of a repository the ledger governs is taken under that
    repository's operation guard, so a claim that ran out is not taken over while its effect is issued under the
    guard. A row of any other repository, or whose repository cannot be read, holds nothing. Raises :class:`Waiting`
    while the guard is held elsewhere."""
    with kb.connect_closing(db_path=db_path) as conn:
        found = conn.execute(
            "SELECT d.pull_request_number, NULL AS receipt, t.workspace_path FROM kanban_deliveries AS d "
            "LEFT JOIN tasks AS t ON t.id = d.source_task_id WHERE d.id = ?", (delivery_id,)).fetchone()
    name = _repository_of(dict(found)) if found is not None else None
    if name is None or not governs(name):
        yield
        return
    with operation_guard(name):
        yield


_EXPECTED = ("state", "delivery_id", "generation", "approval_run_id", "progress_until")  # a successor's predecessor


def admit(db_path: Path, record, repository: str, continues: bool) -> Optional[dict]:
    """The publish's admission, after the approval is proven and before GitHub is touched: None when the ledger does
    not govern the repository (today's path, also for a clean update of a delivery the ledger does not hold); else the
    holder entry of this row. A clean update of the holder's logical delivery advances its generation in the same
    slot, under the repository operation guard and only within its progress deadline (5b6391f0: an expired generation
    is not renewed for its successor). Raises :class:`Waiting` otherwise, also for every row but the retained owner of
    a draining repository."""
    from hermes_cli import kanban_delivery as kd

    name = canonical(repository)
    if name is None or not governs(name):
        return None
    board = kd._board_slug(db_path)
    try:
        with contextlib.ExitStack() as guarded:
            if continues:  # 5b6391f0: the advance is serialized with every effect and settlement of the repository
                guarded.enter_context(operation_guard(name))
            now = int(time.time())
            with _ledger() as conn, _txn(conn):
                entries = _entries(conn, name)
                mine = [entry for entry in entries if entry["state"] != "done"
                        and (entry["board"], entry["source_task_id"]) == (board, record["source_task_id"])]
                entry = mine[0] if mine else None
                if (continues and entry is not None and entry["state"] == "active"
                        and entry["delivery_id"] != record["id"]):
                    # 94862fd3: judged on the holder's own board row (unreadable: no account), as settle judges it
                    held = _row(entry["board"], entry["delivery_id"])
                    if unsettled(entry, held or {}):
                        raise Waiting("admission_wait", f"an operation of {name} is not yet accounted for")
                    # 022662338f: after that read, at the compare-and-swap, on the clock read now: the generation, the
                    # approval and the original deadline as selected; an expired generation neither advances nor renews
                    now = int(time.time())
                    if held is None:
                        raise Waiting("admission_wait", f"the row of delivery {entry['delivery_id']} cannot be read")
                    again = conn.execute("SELECT * FROM admission WHERE id = ?", (entry["id"],)).fetchone()
                    if (again is None or [again[key] for key in _EXPECTED] != [entry[key] for key in _EXPECTED]
                            or {held.get("approval_run_id"), record["approval_run_id"]} != {entry["approval_run_id"]}):
                        raise Waiting("admission_lost", f"delivery {entry['delivery_id']} is no longer the "
                                      "generation and approval its successor was selected under")
                    if now >= entry["progress_until"]:
                        raise Waiting("admission_lost", f"delivery {entry['delivery_id']} is past its progress "
                                      "deadline")
                    until = now + PROGRESS_SECONDS if _bounded() else entry["progress_until"]
                    advanced = dict(entry, delivery_id=record["id"], generation=entry["generation"] + 1,
                                    progress_until=until, reason="clean_update")
                    _enrollment_marker(entry["board"], record["id"], make=True)  # F3 (round 2): before the swap commits
                    if not _swap(conn, entry, delivery_id=record["id"], generation=advanced["generation"],
                                 progress_until=until, reason="clean_update"):
                        raise Waiting("admission_wait", f"the slot of {name} moved while it was read")
                    return advanced
                if continues and entry is None and not any(e["delivery_id"] == record["id"] for e in entries):
                    return None  # a clean update of a delivery published before admission was on: today's path
    except Unresolved as error:
        raise Waiting("admission_wait", str(error)) from None
    if entry is None or entry["state"] != "active" or entry["delivery_id"] != record["id"]:
        raise Waiting("admission_wait", f"delivery {record['id']} holds no admission slot of {name}")
    return entry


@contextlib.contextmanager
def guard(db_path: Path, slot: Optional[dict], kind: Optional[str] = None, candidate: Optional[str] = None,
          base: Optional[str] = None, check=None) -> Iterator[None]:
    """Right before one effect of an admitted delivery, under the repository operation guard: the entry is still this
    row's, active, at the generation and approval that supplied the evidence, within its progress deadline (an expired
    claim may only reconcile), its board and delivery unpaused under the applicable activation, and ``check`` (the
    caller's own execution token and remote fences) passes; 5b6391f0: the entry's own checks run again after
    ``check``, so a pause or an expiry during the caller's last read spends nothing. Then the operation reference
    ``kind:generation:candidate:base:sent`` is committed before the effect runs inside the guard, and ``answered`` once
    it returns. No slot: only ``check``."""
    if slot is None:
        if check is not None:
            check()
        yield
        return
    with operation_guard(slot["repository"]):
        now = _standing(slot)
        if check is not None:
            check()
            now = _standing(slot)
        operation = f"{kind}:{now['generation']}:{candidate}:{base or ''}" if kind is not None else None
        if operation is not None:
            if not _OPERATION.fullmatch(f"{operation}:sent"):
                raise Waiting("admission_lost", f"operation {operation!r} cannot be recorded")
            with _ledger() as conn, _txn(conn):
                if not _swap(conn, now, operation=f"{operation}:sent"):
                    raise Waiting("admission_lost", f"the slot of {slot['repository']} moved while it was read")
        yield
        if operation is not None:
            with _ledger() as conn, _txn(conn):
                _swap(conn, now, operation=f"{operation}:answered")


def _standing(slot: dict) -> dict:
    """The guard's own checks of ``slot``, read now: its entry, still this row's, active at its generation and approval,
    within its progress deadline, unpaused and with the row's approval. Raises :class:`Waiting` otherwise."""
    with _ledger() as conn:
        now = conn.execute("SELECT * FROM admission WHERE id = ?", (slot["id"],)).fetchone()
    if now is None or (now["state"], now["delivery_id"], now["generation"], now["approval_run_id"]) != (
            "active", slot["delivery_id"], slot["generation"], slot["approval_run_id"]):
        raise Waiting("admission_lost", f"delivery {slot['delivery_id']} no longer holds its admission slot")
    if time.time() >= now["progress_until"]:
        raise Waiting("admission_lost", f"delivery {slot['delivery_id']} is past its progress deadline")
    row = _row(slot["board"], slot["delivery_id"])
    pause = paused(slot["board"], row)
    if pause is not None:
        raise Waiting("admission_wait", f"delivery {slot['delivery_id']} is paused: {pause}")
    if row.get("approval_run_id") != slot["approval_run_id"]:
        raise Waiting("admission_lost", f"delivery {slot['delivery_id']} has another approval now")
    return dict(now)


def holder_of(db_path: Path, row: dict, repository, *, read_only: bool = False) -> Optional[dict]:
    """Before a delivery review is created and before a merge is sent: None when the ledger does not govern the row
    (admission off with nothing retained, or a row the ledger does not know, in flight from before admission); else
    this row's own active entry, read now, whose generation the caller's later guard compares. Raises
    :class:`Waiting` when the row is governed and holds no slot, or the ledger is unresolved. ``read_only``, the
    review fence's slot decision (F2): the ledger is read only through :func:`_read_ledger`, so no file is created,
    initialized, locked or written; None, with no ledger read, for a repository no admission setting names (facts
    point 9 a); a repository given but not canonical is Waiting; a ledger that cannot be read so (missing, empty, no
    regular file, unreadable, busy) is Waiting; with no repository (its publish receipt pruned), the row's own ledger
    record or its source's open one names it (F4, round 2; more than one repository is Waiting; None when no
    admission setting names it); a row the ledger holds no record of is None only while neither its enrollment marker
    nor its repository's participation marker (any admitted repository's, when none is named) is on disk (facts
    point 7: else the ledger was made again after it enrolled)."""
    from hermes_cli import kanban_delivery as kd

    name = canonical(repository)
    if read_only:
        if repository is not None and name is None:
            raise Waiting("admission_wait", f"delivery {row['id']} has no publish receipt of a known repository")
        if name is not None and name not in admission_repositories():
            return None  # not governed: no admission setting names its repository, and no ledger is read
        board = kd._board_slug(db_path)
        try:
            entries = _read_ledger(name)
        except (Unresolved, sqlite3.Error, OSError, ValueError) as error:
            raise Waiting("admission_wait", f"the ledger cannot be read: {type(error).__name__}") from None
        if name is None:  # F4 (round 2): the row's own ledger record, or its source's open one, names its repository
            named = {entry["repository"] for entry in entries
                     if (entry["board"], entry["delivery_id"]) == (board, row["id"])
                     or ((entry["board"], entry["source_task_id"]) == (board, row["source_task_id"])
                         and entry["state"] != "done")}
            if len(named) > 1:
                raise Waiting("admission_wait", f"delivery {row['id']} is in the ledger of more than one repository")
            name = next(iter(named), None)
            entries = [entry for entry in entries if entry["repository"] == name]
            if name is not None and name not in admission_repositories():
                return None  # not governed: no admission setting names the repository its record names
        known = any((entry["board"], entry["delivery_id"]) == (board, row["id"]) for entry in entries)
        if not known and (_enrollment_marker(board, row["id"]).exists() or any(
                map(_took_part, [name] if name is not None else admission_repositories()))):
            raise Waiting("admission_wait", f"delivery {row['id']} has no ledger record; its repository took part")
        if name is not None and not known and not applies(name) and not any(
                entry["state"] in _HOLDING for entry in entries):
            return None  # not governed: admission is off, the repository drained and the row has no entry
        return _own_entry(entries, board, row)  # F3 (round 3): a known entry decides; only an active one holds
    if name is None or not governs(name):
        return None
    board = kd._board_slug(db_path)
    try:
        with _ledger() as conn:
            entries = _entries(conn, name)
    except Unresolved as error:
        raise Waiting("admission_wait", str(error)) from None
    return _own_entry(entries, board, row)


def _own_entry(entries: list, board: str, row: dict) -> Optional[dict]:
    """holder_of's reading of the entries read: None for a row they do not know, in flight from before admission;
    else this row's own active entry (the first). Raises :class:`Waiting` otherwise. Pure: the review fence reads the
    same way."""
    mine = [entry for entry in entries if (entry["board"], entry["delivery_id"]) == (board, row["id"])]
    if not mine:
        if any((entry["board"], entry["source_task_id"]) == (board, row["source_task_id"]) and entry["state"] != "done"
               for entry in entries):
            raise Waiting("admission_wait", f"delivery {row['id']} is not the entry of its logical delivery")
        return None
    if mine[0]["state"] != "active":
        raise Waiting("admission_wait", f"delivery {row['id']} is {mine[0]['state']}")
    return mine[0]


# F2 (round 3): the one statement a dispatch tick adds while the setting names a repository, its bounded classifying
# read: of the tick's own ready cards, the delivery step's, by what no edit changes (their creator and key), each with
# the repository of every published row of its key's source and head, as their publish receipts (kept by retention)
# name it. A literal: a trace shows it as written, its one parameter bound. F1 (round 5, security review): each
# published row as [id, head, pull request number, whether its receipt is present, the receipt's repository], and the
# card's own repository bindings, which name the repository of a row whose receipt went with its removed source.
_RECEIPTED = ("EXISTS (SELECT 1 FROM task_events WHERE task_id = d.source_task_id AND kind = 'delivery_published' "
              "AND json_extract(payload, '$.head') = d.pull_request_head "
              "AND json_extract(payload, '$.pull_request_number') = d.pull_request_number)")
_BINDING, _BOUND_FIELDS = "delivery_review_repository", ("delivery_id", "head", "pull_request_number", "repository")
_FENCE_LISTING = ("SELECT t.id, t.idempotency_key, (SELECT json_group_array(json_array(d.id, d.pull_request_head, "
                  "d.pull_request_number, " + _RECEIPTED + ", "
                  "(SELECT json_extract(payload, '$.repository') FROM task_events WHERE task_id = d.source_task_id "
                  "AND kind = 'delivery_published' AND json_extract(payload, '$.head') = d.pull_request_head "
                  "AND json_extract(payload, '$.pull_request_number') = d.pull_request_number "
                  "ORDER BY id DESC LIMIT 1))) FROM kanban_deliveries AS d WHERE d.pull_request_number IS NOT NULL "
                  "AND substr(t.idempotency_key, 1, length(d.source_task_id) + length(d.pull_request_head) + 9) = "
                  "'review:' || d.source_task_id || ':' || d.pull_request_head || ':') AS repositories, "
                  "(SELECT json_group_array(payload) FROM task_events WHERE task_id = t.id AND kind = '" + _BINDING
                  + "') AS bindings FROM tasks AS t "
                  "WHERE t.created_by = 'kanban-delivery' AND t.id IN (SELECT value FROM json_each(?))")


def fenced_reviews(conn: sqlite3.Connection, ready_rows=()) -> frozenset:
    """F2 (round 3), facts point 9 a: the ready cards of the board of ``conn`` (``ready_rows``, the tick's own ready
    read) the dispatch tick asks review_may_start about, inside their claims; it claims every other card as main does.
    None, reading nothing, while PROGRESS_SECONDS is None; none, with no statement and no file main does not read,
    while the setting names no repository; else, with one statement, every delivery review card of them (its creator
    and key, which no edit changes, so a card that left ready and came back is still asked) but one whose publish
    receipts prove a repository the setting does not name (F1, round 3: kernel records only, never its title or
    description). A failed read asks about every ready card (each non-review card is yes inside its claim)."""
    from hermes_cli import kanban_delivery as kd

    if not _bounded():
        return frozenset()
    setting = _dispatch_setting()
    ids = [row["id"] for row in ready_rows]
    if not setting or not ids:
        return frozenset()
    try:
        return frozenset(row["id"] for row in conn.execute(_FENCE_LISTING, (json.dumps(ids),)) if str(
            row["idempotency_key"]).startswith(kd.REVIEW_KEY_PREFIX) and not _listed_outside(row, setting))
    except sqlite3.Error as error:  # fail closed: each card is asked inside its own claim
        logger.warning("kanban delivery admission: the ready review cards cannot be told apart: %s", error)
        return frozenset(ids)


def _listed_outside(listed, setting) -> bool:
    """F1 (round 5, security review): :func:`_outside` for a row of the listing, its repositories as the kernel's
    records name them (:func:`_bound`): a row whose publish receipt went with its removed source card is named by
    the card's own repository bindings. A binding that is not proved, or a malformed listing, proves nothing (False:
    the card is asked)."""
    try:
        names = _bound(json.loads(listed["repositories"]), json.loads(listed["bindings"]))
    except (TypeError, ValueError, Unresolved):
        return False
    return _outside(json.dumps(names), setting)


def _outside(repositories, setting) -> bool:
    """F1 (round 3): True only when the publish receipts of a review's key (``repositories``, the listing's JSON
    array, one value per published row of its source and head) prove that the setting governs it not: at least one,
    each a canonical repository the setting does not name. A pruned receipt (the previous version's retention), a
    malformed or unknown value, or no published row proves nothing (False: the card is asked)."""
    try:
        names = json.loads(repositories) if type(repositories) is str else None
    except ValueError:
        return False
    if not isinstance(names, list) or not names:
        return False
    return all(type(name) is str and canonical(name) is not None and canonical(name) not in setting for name in names)


def _bound(published, payloads) -> list:
    """F1 (round 5, security review): the repository of each published row of a review card's key as the kernel's
    records name it, from ``published`` (each row's id, head, pull request number, whether its source's publish
    receipt is present, and the receipt's repository) and ``payloads`` (the stored texts of the card's own
    repository bindings, :func:`bind_review_repositories`). The receipt wins while present; without it, the row's
    bindings (the row's delivery, head and pull request) name it when they agree; else None, which proves nothing.
    Raises :class:`Unresolved` for a malformed binding, the bindings of a row that disagree, or one that disagrees
    with a present receipt."""
    bindings = []
    for text in payloads:
        try:
            payload = json.loads(text) if type(text) is str else None
        except ValueError:
            payload = None
        values = tuple(payload.get(field) for field in _BOUND_FIELDS) if isinstance(payload, dict) else ()
        if tuple(type(value) for value in values) != (int, str, int, str):
            raise Unresolved("a repository binding of the card is malformed")
        bindings.append(values)
    names = []
    for delivery, head, number, receipted, repository in published:
        named = {name for *row, name in bindings if row == [delivery, head, number]}
        if receipted and named - {repository}:
            raise Unresolved("a repository binding of the card disagrees with its publish receipt")
        if len(named) > 1:
            raise Unresolved("the repository bindings of the card disagree")
        names.append(repository if receipted else next(iter(named), None))
    return names


def review_may_start(conn: sqlite3.Connection, card: str) -> bool:
    """The review fence, the dispatcher's one question before its ready loop claims ``card``, a review card of the
    kernel's delivery step on the board of ``conn``: may this review start now? Read-only: it creates, initializes,
    locks or writes no file. Yes, reading nothing, while PROGRESS_SECONDS is None; yes, reading only the setting,
    while it names no repository; yes for a card that is no delivery review card, and yes, with no ledger or marker
    read, for a delivery whose repository it does not name (facts point 9 a). Else the card's delivery is resolved from its own
    board's records, holder_of decides its slot in its read-only mode, and the answer is as the guard would give it:
    for a governed delivery only while its own entry holds the slot (active, with the row's approval) and nothing is
    paused, and, compared last after every read, before its progress deadline; a delivery whose enrollment cannot be
    proved (facts point 7) is no. Any doubt or failed read is no for that card alone, with one warning; a refused
    card stays ready and unclaimed, and the post-tick step holds it. F1 (round 2): the dispatcher asks it inside
    claim_task (``admit``), under the claim's board write lock and right before its compare-and-swap, so a no writes
    nothing on the board; it is the only question, and a claimed review runs on (facts point 10)."""
    return _refusal_now(conn, card) is None


def _refusal_now(conn: sqlite3.Connection, card: str) -> Optional[str]:
    """The review fence's answer for ``card`` now, logged once when it is no: None for yes, else why not. Never
    raises: any error is a no for that card alone, never one for the tick."""
    try:
        refusal = _review_refusal(conn, card)
    except Exception as error:  # fail closed for this card alone, never into the tick
        refusal = f"{type(error).__name__}: {error}"
    if refusal is not None:
        logger.warning("kanban delivery admission: review card %s is not launched now: %s", card, refusal)
    return refusal


def _review_refusal(conn: sqlite3.Connection, card: str) -> Optional[str]:
    """review_may_start's answer: None for yes, else why not. Admission off (facts point 9 a) reads nothing with
    PROGRESS_SECONDS None, only the setting while it names no repository, and no ledger or marker for a card whose
    repository it does not name."""
    from hermes_cli import kanban_delivery as kd

    if not _bounded():
        return None  # admission off everywhere: nothing is read
    admitted = admission_repositories()
    if not admitted:
        return None  # no repository has the setting: nothing more is read
    task = conn.execute("SELECT created_by, idempotency_key FROM tasks WHERE id = ?", (card,)).fetchone()
    key = task["idempotency_key"] if task is not None and task["created_by"] == kd._REVIEW_CREATOR else None
    if type(key) is not str or not key.startswith(kd.REVIEW_KEY_PREFIX):
        return None  # no delivery review card: dispatched as today, with no delivery record read
    listed = conn.execute(_FENCE_LISTING, (json.dumps([card]),)).fetchone()  # F2 (round 3): re-read under the lock
    if listed is not None and _listed_outside(listed, admitted):
        return None  # F1 (round 3): its publish receipts prove a repository with no setting: no ledger or marker read
    path = kb._conn_main_db_path(conn)
    if path is None:
        return "the board file of its connection is not known"
    board, row = kd._board_slug(path), _reviewed_row(conn, card, key)
    name = canonical(row["repository"])
    if name is not None and name not in admitted:
        return None  # no setting for its repository: dispatched as on main, no ledger or marker read
    try:  # the slot decision, through the module global (the owner's decision)
        slot = holder_of(path, row, row["repository"], read_only=True)
    except Waiting as error:
        return str(error)
    read = row
    row = _reviewed_row(conn, card, key)  # F1 (round 2): every board read the answer uses comes after the ledger's
    if [row[field] for field in ("id", "source_task_id", "repository")] != [
            read[field] for field in ("id", "source_task_id", "repository")]:
        return f"admission_wait: delivery {read['id']} changed while the ledger was read"
    if slot is None:
        return None  # not governed, or a delivery from before admission
    if slot["approval_run_id"] != row["approval_run_id"]:
        return f"admission_lost: delivery {row['id']} has another approval now"
    pause = paused(board, row)
    if pause is not None:
        return f"admission_wait: delivery {row['id']} is paused: {pause}"
    if not time.time() < slot["progress_until"]:  # F1: the clock is read last, after every other read
        return f"admission_lost: delivery {row['id']} is past its progress deadline"
    return None


def _reviewed_row(conn: sqlite3.Connection, card: str, key: str) -> dict:
    """F3: the published delivery row ``card`` reviews, from the records of its own board: its key read strictly as
    prefix, source, head and responsibility; the one published row of that source at that head, or the one of several
    that a creation receipt naming the card picks; and every creation receipt naming the card, on any card's events,
    agreeing with it on source, delivery, head and pull request, and none of that row's own receipts leaving the card
    out (facts point 9 e). F4: a missing receipt is no refusal by itself, as retention prunes it. F4 (round 4): that
    row's own receipts are its source's receipts of its delivery at its head, whatever pull request they name; one at
    another head is of an earlier head of the same row (publish_delivery moves a row to its new head). F1 (round 5,
    security review): with no publish receipt (its source card removed), the row's repository is the one the card's
    own repository bindings name (:func:`_bound`). Raises :class:`Unresolved` on any conflict, ambiguity or
    malformed value."""
    from hermes_cli import kanban_delivery as kd

    parts = key[len(kd.REVIEW_KEY_PREFIX):].split(":")
    if len(parts) != 3 or not (parts[0] and parts[0].isascii() and parts[0].isprintable() and parts[2]
                               and _SHA.fullmatch(parts[1])):
        raise Unresolved("its key is no review key")
    rows = [dict(found) for found in conn.execute(
        f"SELECT d.*, {kd._RECEIPT.format('d')} AS repository, {_RECEIPTED} AS receipted, t.status AS source_status "
        "FROM kanban_deliveries AS d LEFT JOIN tasks AS t ON t.id = d.source_task_id WHERE d.source_task_id = ? "
        "AND d.pull_request_head = ? AND d.pull_request_number IS NOT NULL ORDER BY d.id", (parts[0], parts[1]))]

    def typed(values) -> tuple:
        return tuple((type(value), value) for value in values)
    named, others = [], []
    for source, text in conn.execute("SELECT task_id, payload FROM task_events WHERE kind = "
                                     "'delivery_review_cards_created' AND (task_id = ? OR instr(payload, ?) > 0) "
                                     "ORDER BY id", (parts[0], json.dumps(card))):
        payload = json.loads(text)
        if not isinstance(payload, dict) or not isinstance(payload.get("cards"), list):
            raise Unresolved("a review receipt of its source is malformed")
        receipt = typed(payload.get(field) for field in ("delivery_id", "head", "pull_request_number"))
        if card in payload["cards"]:
            named.append((source, receipt))
        elif source == parts[0]:
            others.append(receipt)
    picked = rows if len(rows) == 1 else [row for row in rows if typed(
        (row["id"], row["pull_request_head"], row["pull_request_number"])) in [receipt for _, receipt in named]]
    own = typed((picked[0]["id"], picked[0]["pull_request_head"], picked[0]["pull_request_number"])) if len(
        picked) == 1 else None
    if own is None or any((source, receipt) != (parts[0], own) for source, receipt in named) or any(
            receipt[0] == own[0] and (receipt[1] == own[1] or not _published_before(conn, parts[0], receipt, own))
            for receipt in others):
        raise Unresolved("no one published delivery agrees with its key and its receipts")
    bindings = [text for (text,) in conn.execute(
        f"SELECT payload FROM task_events WHERE task_id = ? AND kind = '{_BINDING}' ORDER BY id", (card,))]
    [picked[0]["repository"]] = _bound([[picked[0][field] for field in (
        "id", "pull_request_head", "pull_request_number", "receipted", "repository")]], bindings)
    return picked[0]


def _published_before(conn: sqlite3.Connection, source: str, receipt: tuple, own: tuple) -> bool:
    """F5 (round 3), facts point 9 e: a creation receipt of the row's own delivery at another head that leaves the
    card out is of an earlier head only when proven: its source's publish receipt of that head and pull request is
    recorded before the row's current publication (the latest at the row's head and pull request). Else (no such
    publication, a later one, a malformed value) it disagrees."""
    (_, head), (_, number) = receipt[1], receipt[2]
    if type(head) is not str or type(number) is not int:
        return False
    published = ("(SELECT {0}(id) FROM task_events WHERE task_id = ? AND kind = 'delivery_published' AND "
                 "json_extract(payload, '$.head') = ? AND json_extract(payload, '$.pull_request_number') = ?)")
    return conn.execute(f"SELECT {published.format('min')} < {published.format('max')}", (
        source, head, number, source, own[1][1], own[2][1])).fetchone()[0] == 1


def bind_review_repositories(conn: sqlite3.Connection, source_task_id: str) -> None:
    """F1 (round 5, security review): the kernel removes the source card ``source_task_id`` with its events, its
    publish receipts with them (delete_task, delete_archived_task); inside that removal's write transaction, before
    its events go, each review card of the delivery step generated from it is bound to the repository its source's
    publish receipt names: one ``delivery_review_repository`` event on the card per published row of its key (as
    the fence listing matches them), with the row's delivery, head and pull request number and the repository as the
    receipt stores it. Nothing for a row whose receipt names no repository: the card stays unproved and is asked.
    One read, and nothing more, when no such card exists. Any error propagates, so the removal rolls back and
    removes nothing. The one writer of that kind."""
    from hermes_cli import kanban_delivery as kd

    for found in conn.execute(
            f"SELECT t.id AS card, d.id, d.pull_request_head, d.pull_request_number, {kd._RECEIPT.format('d')} AS "
            "repository FROM tasks AS t JOIN kanban_deliveries AS d ON d.source_task_id = ? "
            "AND d.pull_request_number IS NOT NULL AND substr(t.idempotency_key, 1, length(d.source_task_id) "
            "+ length(d.pull_request_head) + 9) = 'review:' || d.source_task_id || ':' || d.pull_request_head || ':' "
            "WHERE t.created_by = 'kanban-delivery' ORDER BY t.id, d.id", (source_task_id,)).fetchall():
        if type(found["repository"]) is str:
            kb._append_event(conn, found["card"], _BINDING, dict(zip(_BOUND_FIELDS, (
                found["id"], found["pull_request_head"], found["pull_request_number"], found["repository"]))))


def _read_ledger(repository: Optional[str]) -> list:
    """F2: the repository's entries (every repository's for None), validated as :func:`_entries` does, through a
    read-only connection to a regular file of this version: nothing is created, initialized or written. F5 (round
    2): it never waits; a ledger locked by a writer is an error at once, so the card is refused this tick."""
    path = ledger_path()
    if not stat.S_ISREG(path.stat().st_mode):
        raise Unresolved("the ledger is no regular file")
    with contextlib.closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True, timeout=0)) as conn:
        conn.row_factory = sqlite3.Row
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        if version != SCHEMA_VERSION:
            raise Unresolved(f"the ledger is of version {version}, not {SCHEMA_VERSION}")
        names = [repository] if repository is not None else [
            name for (name,) in conn.execute("SELECT DISTINCT repository FROM admission ORDER BY repository")]
        return [entry for name in names for entry in _entries(conn, name)]


def parked_return(db_path: Path, row: dict, repository) -> bool:
    """cae211fe (facts 11 and 13): the arm pass of a row that holds no slot may run the existing return-release proof
    (:func:`hermes_cli.kanban_delivery_return_release.release_return`, read-only towards GitHub) and nothing else, never
    a merge, only for that exact parked episode: the row's own entry is parked for its review return (review_returned)
    at the row's approval, H's return is recorded, its continuation is archived and unspent, and exact base is on, so
    the proof's release branch applies. A ledger or board that cannot be read proves nothing."""
    from hermes_cli import kanban_delivery as kd

    name = canonical(repository)
    if name is None or not governs(name) or not kd.exact_base_settings():
        return False
    board = kd._board_slug(db_path)
    try:
        with _ledger() as conn:
            entries = _entries(conn, name)
        if not any((entry["board"], entry["delivery_id"], entry["state"], entry["reason"], entry["approval_run_id"])
                   == (board, row["id"], "parked", "review_returned", row["approval_run_id"]) for entry in entries):
            return False
        source, head = row["source_task_id"], row["pull_request_head"]
        with kb.connect_closing(db_path=db_path) as conn:
            status = kd._continued(conn, source, head)[2]
            returned = any(record.get("head") == head for record in kd._recorded(conn, source, "review_returned"))
    except (Unresolved, sqlite3.Error, OSError, ValueError, TypeError, AttributeError):
        return False
    return returned and status == "archived"


def pending_send(db_path: Path, row: dict, repository) -> Optional[dict]:
    """A merge of this admitted row that may have been sent and whose sender is gone: the entry's operation is a merge
    ``sent`` at the row's head and the operation guard is free (the sender holds it from the send to the answer's
    record). Returns ``{"observed_main"}`` for read-only reconciliation, else None. Never a reason to send again."""
    from hermes_cli import kanban_delivery as kd

    name = canonical(repository)
    if name is None or not ledger_path().is_file() or not _took_part(name):
        return None  # 6eeb5134: a send intent is written only under the guard, so none exists without its file
    board = kd._board_slug(db_path)
    try:
        with operation_guard(name), _ledger() as conn:
            entries = _entries(conn, name)
    except (Unresolved, Waiting, sqlite3.Error, OSError):
        return None
    for entry in entries:
        found = _OPERATION.fullmatch(entry["operation"] or "")
        if ((entry["board"], entry["delivery_id"]) == (board, row["id"]) and found is not None
                and found.group(1) == "merge" and found.group(3) == row["pull_request_head"]
                and found.group(5) == "sent" and found.group(4)):
            return {"observed_main": found.group(4), "generation": int(found.group(2))}
    return None


def exact_attempt(db_path: Path, row: dict, proved: bool = False) -> bool:
    """1aa62854: the merge of this armed or unknown row counts only at its exact head H, whatever the exact base
    setting says now: the ledger holds an admitted merge of it at H (sent or answered), so that attempt's exact-head
    proof outlives a rollback or a restart. A repository that never took part reads no ledger and keeps today's rule;
    for one that took part, a ledger that is gone or cannot be read holds the row to H too (missing proof records no
    merge of another head). 2290a6d6: with ``proved``, only the ledger read now proves it, so a ledger that is gone or
    cannot be read proves nothing (the read-only recheck of that attempt's open first-parent check after a rollback)."""
    from hermes_cli import kanban_delivery as kd

    name = canonical(row.get("repository"))
    if name is None or not _took_part(name):
        return False
    board = kd._board_slug(db_path)
    try:
        if not ledger_path().is_file():
            return not proved
        with _ledger() as conn:
            entries = _entries(conn, name)
    except (Unresolved, sqlite3.Error, OSError):
        return not proved
    for entry in entries:
        found = _OPERATION.fullmatch(entry["operation"] or "")
        if ((entry["board"], entry["delivery_id"]) == (board, row["id"]) and found is not None
                and found.group(1) == "merge" and found.group(3) == row["pull_request_head"]):
            return True
    return False
