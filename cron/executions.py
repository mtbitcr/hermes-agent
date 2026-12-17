"""Profile-local durable audit ledger for cron execution attempts.

The ledger records what is known about each attempt; it is not a retry queue. Interrupted attempts
become ``unknown`` only after their exact owner process is proved gone. Terminal states are
immutable.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
import uuid
import weakref
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from cron.ledger import ledger_transaction, open_ledger, prepare_ledger
from hermes_constants import get_hermes_home
from hermes_time import now as _hermes_now

# Optional test override. Production resolves the path at transaction time so dashboard operations
# that temporarily enter another profile cannot leak that profile's records into the import-time
# home.
EXECUTIONS_FILE: Optional[Path] = None
MAX_TERMINAL_EXECUTIONS = 1000
_MAX_OWNER_MANUAL_EXECUTIONS = 100
OWNER_MANUAL_SOURCE = "owner_manual"
HANDOFF_ADOPTION_GRACE_SECONDS = 30.0
_TERMINAL_STATES = ("completed", "failed", "unknown")
_lock = threading.RLock()
_PROCESS_ID = uuid.uuid4().hex
# Owner manual attempts whose worker in this process may still write their result.
_owner_manual_in_flight: set[str] = set()


# --- executions ledger --------------------------------------------------------------------------

def _ledger_path() -> Path:
    return EXECUTIONS_FILE or (get_hermes_home().resolve() / "cron" / "executions.db")


def _connect() -> sqlite3.Connection:
    return open_ledger(_ledger_path())


def _owner_manual_dir() -> Path:
    return _ledger_path().parent / "owner-manual"


def _owner_manual_lock_path(job_id: str) -> Path:
    return _owner_manual_dir() / f"{job_id}.lock"


@contextmanager
def _try_exclusive_file(path: Path, *, create: bool = False) -> Iterator[Optional[int]]:
    from cron.jobs import fcntl

    if fcntl is None:
        raise OSError("Owner manual runs require flock support")
    flags = os.O_RDWR | os.O_NOFOLLOW
    if create:
        flags |= os.O_CREAT
    fd = os.open(path, flags, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield None
        else:
            yield fd
    finally:
        # The script may inherit this descriptor. LOCK_UN would release its lock too.
        os.close(fd)


def _owner_manual_worker_is_live(job_id: str) -> bool:
    try:
        with _try_exclusive_file(_owner_manual_lock_path(job_id)) as fd:
            return fd is None
    except OSError:
        return True


def _initialize_schema(conn: sqlite3.Connection) -> None:
    prepare_ledger(conn, db_label="cron/executions.db")
    conn.execute(
        """CREATE TABLE IF NOT EXISTS executions (
             id TEXT PRIMARY KEY,
             job_id TEXT NOT NULL,
             source TEXT NOT NULL,
             process_id TEXT NOT NULL,
             pid INTEGER NOT NULL,
             process_started_at INTEGER,
             status TEXT NOT NULL CHECK(status IN
               ('claimed','running','completed','failed','unknown')),
             handoff_pending INTEGER NOT NULL DEFAULT 0,
             handoff_started_at REAL,
             claimed_at TEXT NOT NULL,
             started_at TEXT,
             finished_at TEXT,
             error TEXT
           )"""
    )
    from hermes_cli.sqlite_util import add_column_if_missing

    add_column_if_missing(
        conn, "executions", "handoff_pending",
        "handoff_pending INTEGER NOT NULL DEFAULT 0",
    )
    add_column_if_missing(
        conn, "executions", "handoff_started_at", "handoff_started_at REAL"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_executions_job_claimed "
        "ON executions(job_id, claimed_at DESC, id DESC)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_executions_status_claimed "
        "ON executions(status, claimed_at DESC, id DESC)"
    )
    add_column_if_missing(conn, "executions", "delivery_outcome", "delivery_outcome TEXT")
    add_column_if_missing(conn, "executions", "scheduled_instant", "scheduled_instant TEXT")
    add_column_if_missing(conn, "executions", "owner_request_digest", "owner_request_digest TEXT")
    conn.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_executions_owner_request "
        "ON executions(owner_request_digest) WHERE owner_request_digest IS NOT NULL"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_executions_occurrence "
        "ON executions(job_id, scheduled_instant) WHERE status='completed'"
    )
    # The typed outcome of a bound run's required Project snapshot: one row per
    # such run, written with its terminal row; its times are that row's.
    conn.execute(
        """CREATE TABLE IF NOT EXISTS required_snapshot_result (
             execution_id TEXT PRIMARY KEY,
             schema_version INTEGER NOT NULL,
             namespace TEXT NOT NULL,
             job_id TEXT NOT NULL,
             project_id TEXT NOT NULL,
             binding_ref TEXT NOT NULL,
             step TEXT NOT NULL CHECK(step = 'project_steward_snapshot'),
             required INTEGER NOT NULL CHECK(required = 1),
             outcome TEXT NOT NULL CHECK(outcome IN ('succeeded','failed','unconfirmed')),
             failure_code TEXT,
             witness_ref TEXT,
             CHECK((outcome = 'failed') = (failure_code IS NOT NULL)
                   AND (failure_code IS NULL
                        OR failure_code = 'required_project_snapshot_not_found'))
           )"""
    )


@contextmanager
def _transaction() -> Iterator[sqlite3.Connection]:
    with ledger_transaction(_lock, _connect, _initialize_schema) as conn:
        yield conn


def _record(row: sqlite3.Row) -> Dict[str, Any]:
    record = dict(row)
    record.pop("owner_request_digest", None)
    return record


def _fetch(conn: sqlite3.Connection, execution_id: str) -> Optional[Dict[str, Any]]:
    row = conn.execute("SELECT * FROM executions WHERE id=?", (execution_id,)).fetchone()
    return _record(row) if row is not None else None


def _find_owner_request(conn: sqlite3.Connection, digest: str) -> Optional[Dict[str, Any]]:
    row = conn.execute(
        "SELECT * FROM executions WHERE owner_request_digest=?", (digest,),
    ).fetchone()
    return _record(row) if row is not None else None


def get_owner_manual_execution(digest: str) -> Optional[Dict[str, Any]]:
    if not _owner_manual_dir().exists() or not _ledger_path().exists():
        return None
    with _transaction() as conn:
        return _find_owner_request(conn, digest)


def create_owner_manual_execution(
    job_id: str, *, digest: str,
) -> tuple[Optional[Dict[str, Any]], str]:
    """Admit one request under the jobs lock and return its native receipt."""
    with _transaction() as conn:
        conn.execute("BEGIN IMMEDIATE")
        existing = _find_owner_request(conn, digest)
        if existing is not None:
            return existing, "replay"
        if conn.execute(
            "SELECT 1 FROM executions WHERE job_id=? AND status IN ('claimed','running') LIMIT 1",
            (job_id,),
        ).fetchone():
            return None, "busy"
        count = conn.execute(
            "SELECT count(*) FROM executions WHERE job_id=? AND owner_request_digest IS NOT NULL",
            (job_id,),
        ).fetchone()[0]
        if count >= _MAX_OWNER_MANUAL_EXECUTIONS:
            return None, "receipt_limit"
        execution_id = uuid.uuid4().hex
        pid = os.getpid()
        conn.execute(
            """INSERT INTO executions
               (id, job_id, source, process_id, pid, process_started_at,
                status, claimed_at, owner_request_digest)
               VALUES (?, ?, ?, ?, ?, ?, 'claimed', ?, ?)""",
            (execution_id, job_id, OWNER_MANUAL_SOURCE, _PROCESS_ID, pid,
             _process_start_time(pid), _hermes_now().isoformat(), digest),
        )
        _owner_manual_in_flight.add(execution_id)
        record = _fetch(conn, execution_id)
    _emit_execution_state(record)
    return record, "created"


def release_owner_manual_execution(execution_id: str) -> None:
    """Let recovery settle this process's attempt once its worker stops writing."""
    with _lock:
        _owner_manual_in_flight.discard(execution_id)


def active_owner_manual_jobs() -> set[str]:
    # The locked run creates this directory before it can commit a receipt.
    if not _owner_manual_dir().exists():
        return set()
    recover_interrupted_executions(owner_manual_only=True)
    with _transaction() as conn:
        return {
            row["job_id"] for row in conn.execute(
                "SELECT job_id FROM executions WHERE owner_request_digest IS NOT NULL "
                "AND status IN ('claimed','running')"
            )
        }


def _emit_execution_state(
    record: Optional[Dict[str, Any]], *, delivery_outcome: Optional[str] = None
) -> None:
    """Project durable state to monitoring without affecting ledger behavior."""
    try:
        from agent.monitoring.cron_health import emit_execution_state

        emit_execution_state(record, delivery_outcome=delivery_outcome)
    except Exception:
        pass


def _process_start_time(pid: int) -> Optional[int]:
    try:
        from gateway.status import get_process_start_time
        return get_process_start_time(pid)
    except Exception:
        return None


def _owner_is_live(pid: int, started_at: Optional[int], *, fail_closed: bool = False) -> bool:
    try:
        from gateway.status import _pid_exists
        if not _pid_exists(pid):
            return False
    except Exception:
        return True  # fail safe: inability to prove death must not rewrite state
    if started_at is None:
        return fail_closed or pid == os.getpid()
    current = _process_start_time(pid)
    if current is None:
        return fail_closed
    return current == started_at


def _prune_unlocked(conn: sqlite3.Connection) -> None:
    conn.execute(
        """DELETE FROM executions WHERE id IN (
             SELECT id FROM executions
             WHERE status IN ('completed','failed','unknown')
               AND owner_request_digest IS NULL
             ORDER BY finished_at DESC, claimed_at DESC, id DESC LIMIT -1 OFFSET ?
           )""",
        (max(0, int(MAX_TERMINAL_EXECUTIONS)),),
    )
    conn.execute(
        "DELETE FROM required_snapshot_result "
        "WHERE execution_id NOT IN (SELECT id FROM executions)"
    )


def create_execution(
    job_id: str, *, source: str, scheduled_instant: Optional[str] = None,
) -> Dict[str, Any]:
    """Persist a claimed attempt before executor/provider dispatch."""
    from cron.occurrences import scheduled_instant as canonical_instant

    now = _hermes_now().isoformat()
    execution_id = uuid.uuid4().hex
    pid = os.getpid()
    with _transaction() as conn:
        conn.execute(
            """INSERT INTO executions
               (id, job_id, source, process_id, pid, process_started_at,
                status, claimed_at, scheduled_instant)
               VALUES (?, ?, ?, ?, ?, ?, 'claimed', ?, ?)""",
            (execution_id, str(job_id), str(source), _PROCESS_ID, pid,
             _process_start_time(pid), now, canonical_instant(scheduled_instant)),
        )
        record = _fetch(conn, execution_id)
    _emit_execution_state(record)
    return record  # type: ignore[return-value]


def set_execution_occurrence(execution_id: str, instant: Optional[str]) -> None:
    """Bind the store-claimed snapshot before a provider hands it to a worker."""
    from cron.occurrences import scheduled_instant

    with _transaction() as conn:
        cur = conn.execute(
            "UPDATE executions SET scheduled_instant=? WHERE id=? AND status='claimed' "
            "AND handoff_pending=0 AND process_id=? AND pid=?",
            (scheduled_instant(instant), execution_id, _PROCESS_ID, os.getpid()),
        )
        if cur.rowcount != 1:
            raise RuntimeError("Cron occurrence could not be bound before dispatch")


def mark_execution_handoff_pending(execution_id: str) -> Optional[Dict[str, Any]]:
    """Fence restart recovery while an external worker is adopting a claim."""
    with _transaction() as conn:
        cur = conn.execute(
            """UPDATE executions
               SET handoff_pending=1, handoff_started_at=?
               WHERE id=? AND status='claimed'
                 AND process_id=? AND pid=?""",
            (time.time(), execution_id, _PROCESS_ID, os.getpid()),
        )
        if cur.rowcount != 1:
            return None
        record = _fetch(conn, execution_id)
    _emit_execution_state(record)
    return record


def adopt_claimed_execution(execution_id: str) -> Optional[Dict[str, Any]]:
    """Atomically transfer and start an attempt in its worker process.

    The dispatching gateway creates the row before spawning a restart-safe
    worker.  Adoption is the single ``claimed`` → ``running`` gate: only the
    winner may acknowledge ownership or run side effects.
    """
    pid = os.getpid()
    process_started_at = _process_start_time(pid)
    now = _hermes_now().isoformat()
    with _transaction() as conn:
        cur = conn.execute(
            """UPDATE executions
               SET process_id=?, pid=?, process_started_at=?,
                   status='running', started_at=?, handoff_pending=0,
                   handoff_started_at=NULL
               WHERE id=? AND status='claimed' AND handoff_pending=1""",
            (_PROCESS_ID, pid, process_started_at, now, execution_id),
        )
        if cur.rowcount != 1:
            return None
        record = _fetch(conn, execution_id)
    _emit_execution_state(record)
    return record


def mark_execution_running(execution_id: str) -> Optional[Dict[str, Any]]:
    """Transition one claimed attempt to running exactly once."""
    now = _hermes_now().isoformat()
    with _transaction() as conn:
        cur = conn.execute(
            """UPDATE executions
               SET status='running', started_at=?, handoff_pending=0,
                   handoff_started_at=NULL
               WHERE id=? AND status='claimed' AND handoff_pending=0
                 AND process_id=? AND pid=?""",
            (now, execution_id, _PROCESS_ID, os.getpid()),
        )
        if cur.rowcount != 1:
            return None
        record = _fetch(conn, execution_id)
    _emit_execution_state(record)
    return record


# --- the typed outcome of a bound run's required Project snapshot ---------------------------

REQUIRED_SNAPSHOT_SCHEMA_VERSION = 1
REQUIRED_SNAPSHOT_STEP = "project_steward_snapshot"
REQUIRED_SNAPSHOT_OUTCOMES = ("succeeded", "failed", "unconfirmed")
REQUIRED_SNAPSHOT_NOT_FOUND = "required_project_snapshot_not_found"
_RECEIPT_NOT_RECORDED = "The required Project snapshot result could not be recorded."
_RECEIPT_COLUMNS = (
    "execution_id", "schema_version", "namespace", "job_id", "project_id", "binding_ref",
    "step", "required", "outcome", "failure_code", "witness_ref",
)


def _digest(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(parts, separators=(",", ":")).encode()).hexdigest()


def _profile_namespace() -> str:
    """The profile whose execution ledger this process writes and reads: a receipt's namespace,
    taken from the scheduled run's own profile context, never from the M4 owner."""
    from hermes_cli.profiles import get_active_profile_name

    return get_active_profile_name()


class RequiredSnapshotCapture:
    """What one run M4 bound to its saved Project saw of that Project's snapshot.

    Read only from the records M4's reads of the bound Project leave on the
    run's scope, whichever agent sharing that scope made them: each read notes
    its attempt as it begins, before admission, and its own settlement (a typed
    success returned while the fire was open, or the admitted read's own
    project_not_found) by that read's own token. An attempt never settled is
    unknown. Nothing presented (the result as transformed, decorated by the
    guardrail, written to the session or shown), no hook of the agent, the reply
    text and session history never settle or unsettle anything. The Project,
    owner and profile come from the M4 scope, never from tool input.
    """

    def __init__(self, scope: Any, job_id: str):
        self.scope = scope
        self.job_id = job_id
        try:  # pinned when the run starts; a profile that cannot be named stores no receipt
            self.namespace = _profile_namespace()
        except Exception:
            self.namespace = None

    def outcome(self) -> tuple:
        """(outcome, failure code, the settling read's index and call id) from M4's records.

        A valid attempt (``attempt``, its token, a str call ID, the bound ID) is one
        read, in the order the reads began. The first valid settlement (``settled``,
        a token, ``ok`` or ``not_found``) whose token is an attempt recorded before
        it, by identity, decides that attempt, in the order the reads settled; a later
        settlement of that token, one of no recorded attempt and any malformed record
        prove nothing. Each attempt left unsettled then counts as unknown. A typed
        success not followed by a not-found settles ``succeeded``; only not-found
        results settle ``failed``; anything else is ``unconfirmed``.
        """
        try:
            began, first, decided = [], {}, {}
            for record in list(self.scope._lookup_settled):
                if type(record) is not tuple or not record or type(record[0]) is not str:
                    continue
                if (record[0] == "attempt" and len(record) == 4 and type(record[1]) is object
                        and type(record[2]) is str and type(record[3]) is str
                        and record[3] == self.scope.project_id):
                    first.setdefault(id(record[1]), len(began))  # each token lives in its record
                    began.append(record[2])
                elif (record[0] == "settled" and len(record) == 3 and type(record[1]) is object
                        and type(record[2]) is str and record[2] in ("ok", "not_found")
                        and id(record[1]) in first):
                    decided.setdefault(first[id(record[1])], record[2])
            seen = [(kind, began[index]) for index, kind in decided.items()]
            seen += [("unknown", call_id) for index, call_id in enumerate(began) if index not in decided]
        except Exception:  # a marker that cannot be read proves nothing
            seen = []
        kinds = [kind for kind, _ in seen]
        if "ok" in kinds:
            last_ok = len(kinds) - 1 - kinds[::-1].index("ok")
            if "not_found" in kinds[last_ok:]:
                return "unconfirmed", None, None
            return "succeeded", None, (last_ok, seen[last_ok][1])
        if kinds and set(kinds) == {"not_found"}:
            return "failed", REQUIRED_SNAPSHOT_NOT_FOUND, (len(kinds) - 1, seen[-1][1])
        return "unconfirmed", None, None

    def row(self, execution_id: str, job_id: str) -> tuple:
        """The receipt row for this run; a run of another job is refused."""
        if job_id != self.job_id:
            raise ValueError("the snapshot capture belongs to another job")
        scope = self.scope
        outcome, code, settling = self.outcome()
        witness = None
        if settling is not None:
            witness = _digest("required-snapshot-witness-v1", execution_id, settling[0], str(settling[1]))
        binding = _digest(
            "required-snapshot-binding-v1", self.namespace, scope.profile, execution_id, job_id,
            scope.project_id, scope.slug, scope.actor, scope.saved_at, REQUIRED_SNAPSHOT_STEP,
        )
        return (
            execution_id, REQUIRED_SNAPSHOT_SCHEMA_VERSION, self.namespace, job_id,
            scope.project_id, binding, REQUIRED_SNAPSHOT_STEP, 1, outcome, code, witness,
        )



def watch_required_snapshot(
    scope: Any, agent: Any, job_id: str
) -> Optional[RequiredSnapshotCapture]:
    """Attach a capture to the agent of a run M4 bound to its saved Project.

    Any other run (no scope, or the deny-all scope) is left exactly as it was.
    No hook of the agent is wrapped or read: the capture reads only the records
    M4's reads leave on the run's scope, from every agent sharing that scope.
    """
    if scope is None or getattr(scope, "project_id", None) is None or agent is None:
        return None
    capture = RequiredSnapshotCapture(scope, job_id)
    agent._required_snapshot = capture
    return capture


def required_snapshot_finish(agents: Any) -> Dict[str, Any]:
    """finish_execution's keyword for the capture watch_required_snapshot attached
    to a run's agent; empty for any other run, whose terminal write is unchanged."""
    for agent in agents or ():
        capture = getattr(agent, "_required_snapshot", None)
        if isinstance(capture, RequiredSnapshotCapture):
            return {"required_snapshot": capture}
    return {}


class _SettleGuard:
    """One claimed fire's settle guard; a class only so the registry can hold it weakly."""

    __slots__ = ("lock", "__weakref__")

    def __init__(self) -> None:
        self.lock = threading.RLock()


# One guard per (job id, fire owner), kept only while someone holds or waits on it.
_settle_guards: weakref.WeakValueDictionary = weakref.WeakValueDictionary()
_settle_guards_lock = threading.Lock()
# What a claimed bound run still owes its job after its terminal record committed, by
# (job id, fire owner): ((success, error), mark_job_run keywords, the run's cron store).
# Settled by the gateway's shutdown and by each tick of that store (_settle_owed_booking).
_owed_bookings: Dict[tuple, tuple] = {}
# The gateway shutdown's first decision for a claimed fire whose booking was owed, by (job
# id, fire owner): ((False, reason),), kept after that booking is settled until the fire's
# run honors it at its terminal write (_finish_fenced).
_decided: Dict[tuple, tuple] = {}
# The cron store a tick's due scan reads in this context: that scan's stale-claim cleanup
# keeps a one-time job whose current fire still owes its booking (_owed_in_due_scan).
_scanned_store: ContextVar[Any] = ContextVar("cron_scanned_store", default=None)
# This process's never-started execution rows whose removal (_close_unstarted) has not
# run yet, the ledger busy or unwritten, by (ledger path, execution id). Retried before
# each due scan and recovery of that same ledger (_retry_unstarted_deletes).
_owed_unstarted: set = set()


@contextmanager
def _settling(job_id: str, owner: str) -> Iterator[None]:
    """Hold one claimed fire's settle guard: its run's terminal write and booking, and
    the gateway shutdown's check and booking of that fire, each settle whole. Taken
    before the fire's lock, never while holding it or the job store's lock."""
    with _settle_guards_lock:
        guard = _settle_guards.get((job_id, owner))
        if guard is None:
            guard = _settle_guards[(job_id, owner)] = _SettleGuard()
    with guard.lock:
        yield


def _book_after_receipt(
    record: Optional[Dict[str, Any]], mark_job_run: Any, job_id: str, **mark_kwargs: Any,
) -> Optional[tuple]:
    """Book a bound run's job from its committed terminal result: ``ok`` only when
    the run completed with its receipt stored, else the failure it holds (an
    ``error`` keyword books that failure). A booking that raises or refuses is tried
    once more with the same result, never turned into another; returns None once
    booked, else the booking still owed: ((success, error), keywords)."""
    if "error" in mark_kwargs:
        result = (False, mark_kwargs.pop("error"))
    else:
        completed = record is not None and record.get("status") == "completed"
        result = (completed, None if completed else (record or {}).get("error") or _RECEIPT_NOT_RECORDED)
    for _attempt in range(2):
        try:
            if mark_job_run(job_id, *result, **mark_kwargs):
                return None
        except Exception:  # the store's write failed; the same booking is retried, then owed
            pass
    return result, mark_kwargs


@contextmanager
def _terminal_fence(job_id: str, owner: Optional[str]) -> Iterator[bool]:
    """Hold a claimed fire's native per-job fence and the job store's cross-process
    lock through the ownership decision and the terminal write; yields whether
    ``owner`` still holds the fire. A removal or another booking of the job, in any
    process, waits for the write. A fence that cannot be taken, a store lock held
    only in-process, or a claim that cannot be read yields False; an error of the
    write itself is never taken for unproved ownership."""
    if owner is None:  # an unclaimed run has no fire to lose
        yield True
        return
    from cron.jobs import _fire_job_lock, _jobs_lock, load_jobs

    with ExitStack() as held:
        owned = False
        try:
            if held.enter_context(_fire_job_lock(job_id)):  # the fence fails closed
                held.enter_context(_jobs_lock(require_file=True))  # another process removes under this lock only
                job = next((item for item in load_jobs() if item.get("id") == job_id), None)
                claim = job.get("fire_claim") if isinstance(job, dict) else None
                owned = isinstance(claim, dict) and claim.get("by") == owner
        except Exception:  # unproved ownership; the fire's run is still closed, as failed
            owned = False
        yield owned


def _book_fenced(
    finish: Any, execution_id: str, job_id: str, owner: str, booking: Dict[str, Any], last: bool, **result: Any,
) -> Any:
    """Write a claimed bound run's terminal record and book its job once, under the
    fence and settle guard its caller holds. That fence holds the fire's lock, which
    mark_job_run takes again and, failing, refuses: this books with the store's
    locked write, from the committed record (_book_after_receipt); a booking still
    failing after its retry is owed for the fire, whose claim stays. A write that
    raises books nothing and keeps the claim for the exception exit's recovery;
    only that exit (``last``) then books its failure, as a last resort (#73973)."""
    from cron.jobs import _current_cron_store, _mark_job_run_locked
    mark = dict(booking, expected_fire_owner=owner)
    try:
        record = finish(execution_id, **result)
    except BaseException:
        if last:
            _mark_job_run_locked(job_id, False, **mark)
        raise
    owed = _book_after_receipt(record, _mark_job_run_locked, job_id, **mark)
    if owed is not None:
        _owed_bookings[(job_id, owner)] = (*owed, _current_cron_store())
    return record


def _finish_fenced(
    finish: Any, execution_id: str, job_id: str, owner: Optional[str], agents: Any,
    lost_error: Optional[str] = None, booking: Optional[Dict[str, Any]] = None, last: bool = False,
    **result: Any,
) -> tuple:
    """The terminal write of a run's exit; returns (owned, record). A bound run
    decides and writes under its fire's fence: with its receipt while ``owner``
    still holds the fire, else failed (as ``lost_error`` when given) with no
    receipt. Given ``booking``, the mark_job_run keywords, a claimed bound run
    also books its job once under that fence (_book_fenced; ``last``: the exception
    exit), all under its fire's settle guard. Any other run is written as before.
    A claimed fire's first booking decision, still owed (_book_or_owe) or the
    shutdown's settled since (_decided), stands:
    an exit with another result writes failed with that decision's error (a bound
    run with its receipt, while it holds the fire) and books nothing."""
    snapshot = required_snapshot_finish(agents)
    with ExitStack() as held:
        if owner is not None:  # settled whole before the gateway's shutdown checks this fire
            held.enter_context(_settling(job_id, owner))
            decided = _decided.pop((job_id, owner), None)  # the shutdown's, owed or settled since
            won = _owed_bookings.get((job_id, owner)) or decided
            if won is not None and won[0] != (result.get("success"), result.get("error")):
                # an earlier decision of this fire (the shutdown's, owed) stands: written, never booked again
                result, booking = dict(result, success=False, error=won[0][1]), None
        if not snapshot:
            return True, finish(execution_id, **result)
        owned = held.enter_context(_terminal_fence(job_id, owner))
        if owned and owner is not None and booking is not None:
            return True, _book_fenced(finish, execution_id, job_id, owner, booking, last, **result, **snapshot)
        if owned:
            return True, finish(execution_id, **result, **snapshot)
        return False, finish(execution_id, **(result if lost_error is None else {"success": False, "error": lost_error}))


def _book_or_owe(book: Any, job_id: str, success: bool, error: Optional[str], **mark: Any) -> Any:
    """Book a run's job, ``book(job_id, success, error, **mark)``, under the settle
    guard of the fire ``mark`` names (``expected_fire_owner``). A save deferred for
    want of the store's cross-process lock (#60703) wrote nothing: that booking is
    then owed to the fire, as a bound run's is, for a tick of its store or the
    shutdown to settle once, and counts as booked (``_OWED``, never a committed
    booking). The fire's first decision wins: while one is owed, nothing else is
    booked for that fire (``_OWED``). Without a fire owner it raises."""
    from cron.jobs import _SaveDeferred, _current_cron_store

    owner = mark.get("expected_fire_owner")
    with ExitStack() as held:
        if owner is not None:
            held.enter_context(_settling(job_id, owner))
            if (job_id, owner) in _owed_bookings:
                return _OWED
        try:
            return book(job_id, success, error, **mark)
        except _SaveDeferred:
            if owner is None:
                raise
            _owed_bookings.setdefault((job_id, owner), ((success, error), mark, _current_cron_store()))
            return _OWED


_OWED = "owed"  # _book_or_owe: this fire's booking is owed, unwritten (truthy, not a committed booking)
_INTERRUPTED = "Interrupted by shutdown before terminal completion."
_DISCARDED = "Fire claim ownership lost; stale result was discarded."


def _close_interrupted(
    execution_id: str, job_id: str, owner: Optional[str], agents: Any, probe: Any, book: Any, finish: Any,
) -> None:
    """Close a run its shutdown interrupted: failed and booked as interrupted while
    ``owner`` still holds the fire, else failed as discarded. A bound run writes
    its receipt and books once under the fire's fence, only after that write
    returned (one that raises reaches the exception exit, claim kept); any other
    run keeps its probe, booking and write."""
    if owner is not None and required_snapshot_finish(agents):
        _finish_fenced(
            finish, execution_id, job_id, owner, agents, _DISCARDED, {"error": _INTERRUPTED},
            success=False, error=_INTERRUPTED,
        )
    elif owner is not None and probe(job_id, expected_owner=owner):
        _book_or_owe(book, job_id, False, _INTERRUPTED, expected_fire_owner=owner)
        finish(execution_id, success=False, error=_INTERRUPTED)
    else:
        finish(execution_id, success=False, error=_DISCARDED)


def _close_unstarted(finish: Any, job: Dict[str, Any], outcome: Any, error: str) -> None:
    """Close a dispatch that never started, at its fire claim, initial heartbeat or
    dispatch claim. One whose save was deferred without the store's cross-process
    lock (#60703: ``outcome`` a jobs ``_Deferral`` or ``_SaveDeferred``) records no
    terminal result: this process's never-started execution row is removed and
    what the dispatch wrote is undone (_undo_unstarted_fire), so the same
    occurrence stays due. A removal the ledger refuses (busy) is kept owed to that
    ledger and row and retried (_retry_unstarted_deletes), never a terminal result.
    Any other closes failed with ``error``."""
    from cron.jobs import _Deferral, _SaveDeferred, _undo_unstarted_fire

    execution_id = job.get("execution_id")
    if isinstance(outcome, (_Deferral, _SaveDeferred)):
        _undo_unstarted_fire(job, outcome)
        if execution_id:
            _owed_unstarted.add((str(_ledger_path()), execution_id))
            _retry_unstarted_deletes()
    elif execution_id:
        finish(execution_id, success=False, error=error)


def _retry_unstarted_deletes() -> None:
    """Remove the never-started rows still owed to the current ledger (_close_unstarted),
    each only while it is still claimed, never handed off or adopted and this process's.
    One the ledger refuses stays owed; never raises."""
    try:
        ledger = str(_ledger_path())
        for owed in [item for item in list(_owed_unstarted) if item[0] == ledger]:
            with _transaction() as conn:
                conn.execute(
                    "DELETE FROM executions WHERE id=? AND status='claimed' AND handoff_pending=0 "
                    "AND process_id=? AND pid=?",
                    (owed[1], _PROCESS_ID, os.getpid()),
                )
            _owed_unstarted.discard(owed)  # removed, or no longer that never-started row
    except Exception:  # the ledger busy or unwritten: kept
        pass


def _settle_owed_booking(key: tuple) -> None:
    """Book what one claimed fire still owes, keyed (job id, fire owner), under its
    settle guard and, in the store its run used, its fire's fence and the store's
    cross-process lock. The entry is dropped once that exact result is booked, or
    when the job is gone or its claim is not this owner's; a fence not taken, a
    read or booking that raises or a refused booking keep it for a later settle.
    Nothing else is ever booked, run or delivered."""
    from cron.jobs import _cron_store_override, _fire_job_lock, _jobs_lock, _mark_job_run_locked, load_jobs

    job_id, owner = key
    with _settling(job_id, owner):
        owed = _owed_bookings.get(key)
        if owed is None:
            return
        (success, error), mark, store = owed
        pinned = _cron_store_override.set(store)
        try:
            with ExitStack() as held:
                if not held.enter_context(_fire_job_lock(job_id)):
                    return  # unproved: kept
                held.enter_context(_jobs_lock(require_file=True))
                job = next((item for item in load_jobs() if item.get("id") == job_id), None)
                claim = job.get("fire_claim") if isinstance(job, dict) else None
                if isinstance(claim, dict) and claim.get("by") == owner:
                    if not _mark_job_run_locked(job_id, success, error, **mark):
                        return
                _owed_bookings.pop(key, None)  # booked, or this fire no longer owns the job
        except Exception:  # unproved or unbooked: kept
            pass
        finally:
            _cron_store_override.reset(pinned)


def _settle_owed(store: Any = None, handled: Any = ()) -> None:
    """Settle every booking still owed, but those in ``handled``: only those owed
    to ``store`` when given (a tick of that store), else all, each in its own."""
    for key, owed in list(_owed_bookings.items()):
        if key not in handled and (store is None or owed[2] == store):
            _settle_owed_booking(key)


@contextmanager
def _due_scan(store: Any) -> Iterator[None]:
    """A tick's due scan of ``store``, marked in this context only (_owed_in_due_scan),
    after the never-started rows still owed to this ledger are removed."""
    _retry_unstarted_deletes()
    scanned = _scanned_store.set(store)
    try:
        yield
    finally:
        _scanned_store.reset(scanned)


def _owed_job_ids(store: Any) -> frozenset:
    """The ids of the jobs with a booking still owed to ``store``, whatever their row
    holds now (a superset of the exact fires: keyed by job id alone)."""
    return frozenset(job_id for (job_id, _owner), entry in list(_owed_bookings.items()) if entry[2] == store)


def _owed_in_due_scan() -> frozenset:
    """The jobs of the store this context's due scan reads whose current fire still owes
    its booking: each row stored now as one-time whose job id and fire claim owner key
    a booking owed to that store. That scan's stale-claim cleanup keeps each, with no
    diagnostic, for a tick to book. Decided at each call from the rows the scan itself
    loaded, read again by a read that never writes, and only while this thread's store
    lock section holds the cross-process lock (which a fire holds to publish what it
    owes and a settle to retire it) and jobs.json keeps the stamp that section's load
    recorded, before and after that read. Unproved (the in-process lock only, no
    section or load stamp, a changed stamp) or unread, every job owed to that store is
    kept for that scan. Empty, with nothing read, anywhere else or when nothing is owed
    to that store."""
    store = _scanned_store.get()
    owed = [key for key, entry in list(_owed_bookings.items()) if entry[2] == store] if store is not None else []
    if not owed:
        return frozenset()
    from cron.jobs import _cron_store_override, _jobs_file_stamp, _jobs_lock_state, _peek_jobs_unlocked

    rows, stamp = None, getattr(_jobs_lock_state, "load_stamp", None)
    if getattr(_jobs_lock_state, "depth", 0) and getattr(_jobs_lock_state, "file_locked", False) and stamp is not None:
        pinned = _cron_store_override.set(store)
        try:
            if _jobs_file_stamp(store.jobs_file) == stamp:
                rows = _peek_jobs_unlocked()  # no lock file, repair, load stamp or write
                rows = rows if _jobs_file_stamp(store.jobs_file) == stamp else None
        except Exception:
            rows = None
        finally:
            _cron_store_override.reset(pinned)
    if rows is None:  # unproved or unread: every job owed to this store is kept
        return frozenset(job_id for job_id, _owner in owed)
    return frozenset(
        row.get("id") for row in rows
        if isinstance(row, dict) and isinstance(row.get("schedule"), dict) and row["schedule"].get("kind") == "once"
        and isinstance(row.get("fire_claim"), dict) and (row.get("id"), row["fire_claim"].get("by")) in owed
    )


def _book_shutdown(job_id: str, owner: str, reason: str, book: Any) -> Any:
    """The gateway shutdown's booking of one claimed fire, under its settle guard:
    the booking that fire still owes for its committed record when there is one
    (_settle_owed_booking), the fire then never selected for an interruption
    notice (False); else ``book(job_id, False, reason, expected_fire_owner=owner)``,
    owed when its save is deferred (_book_or_owe): that decision stands for the
    fire, also once settled, until its run honors it (_decided), but only a
    committed booking is True (selected for a notice)."""
    with _settling(job_id, owner):
        if (job_id, owner) not in _owed_bookings:
            booked = _book_or_owe(book, job_id, False, reason, expected_fire_owner=owner)
            if booked is _OWED:
                _decided[(job_id, owner)] = ((False, reason),)
            return booked is not _OWED and bool(booked)
        _settle_owed_booking((job_id, owner))
        return False


def _is_digest(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _valid_receipt(record: Dict[str, Any]) -> bool:
    outcome = record.get("outcome")
    return (
        type(record.get("schema_version")) is int
        and record["schema_version"] == REQUIRED_SNAPSHOT_SCHEMA_VERSION
        and all(
            isinstance(record.get(key), str) and record[key]
            for key in ("execution_id", "namespace", "job_id", "project_id")
        )
        and _is_digest(record.get("binding_ref"))
        and record.get("step") == REQUIRED_SNAPSHOT_STEP
        and record.get("required") == 1
        and outcome in REQUIRED_SNAPSHOT_OUTCOMES
        and record.get("failure_code") == (REQUIRED_SNAPSHOT_NOT_FOUND if outcome == "failed" else None)
        and (
            record.get("witness_ref") is None if outcome == "unconfirmed"
            else _is_digest(record.get("witness_ref"))
        )
    )


def _record_required_snapshot(
    conn: sqlite3.Connection, execution_id: str, job_id: str, capture: RequiredSnapshotCapture
) -> None:
    """Store the receipt once; an exact repeat resolves to it, anything else raises."""
    row = capture.row(execution_id, job_id)
    if not _valid_receipt(dict(zip(_RECEIPT_COLUMNS, row))):
        raise ValueError("the required snapshot result is malformed")
    if row[2] != _profile_namespace():
        raise ValueError("the snapshot capture was pinned outside this ledger's profile")
    columns = ", ".join(_RECEIPT_COLUMNS)
    conn.execute(
        f"INSERT OR IGNORE INTO required_snapshot_result ({columns}) "
        f"VALUES ({', '.join('?' * len(row))})",
        row,
    )
    stored = conn.execute(
        f"SELECT {columns} FROM required_snapshot_result WHERE execution_id=?", (execution_id,)
    ).fetchone()
    if stored is None or tuple(stored) != row:
        raise sqlite3.IntegrityError("another required snapshot result is recorded for this run")


def _quiet_ledger(path: Path) -> Optional[tuple]:
    """The main file's identity when nothing lies beside it, else ``None``: an open or uncleanly
    closed writer's WAL or journal may hold evidence the main file lacks."""
    if any(os.path.lexists(f"{path}{suffix}") for suffix in ("-wal", "-shm", "-journal")):
        return None
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


@contextmanager
def _open_ledger_readonly(path: Path) -> Iterator[sqlite3.Connection]:
    """Read an existing ledger with no directory, file, schema, migration or WAL side file made:
    immutable, so SQLite opens no WAL or index, and so only a ledger nothing lies beside, before
    the read and after it. Otherwise the read raises: unknown, never an answer without the WAL."""
    before = _quiet_ledger(path)
    if before is None:
        raise sqlite3.OperationalError("the ledger may have evidence outside its main file")
    conn = sqlite3.connect(f"{path.as_uri()}?mode=ro&immutable=1", uri=True, timeout=5)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()
    if _quiet_ledger(path) != before:
        raise sqlite3.OperationalError("the ledger was written while it was read")


def _replayed_finish(
    conn: sqlite3.Connection, execution_id: str, status: str, detail: Optional[str],
    delivery_outcome: Optional[str], capture: RequiredSnapshotCapture,
) -> Optional[Dict[str, Any]]:
    """The stored record when a repeated finish from the run's own process is
    exact: the same terminal result and the same typed receipt. A conflict, or a
    repeat from any other process, is ``None``."""
    try:
        row = conn.execute(
            "SELECT job_id, status, error, delivery_outcome, process_id, pid FROM executions WHERE id=?",
            (execution_id,),
        ).fetchone()
        if row is None or (row["process_id"], row["pid"]) != (_PROCESS_ID, os.getpid()):
            return None
        if (row["status"], row["error"], row["delivery_outcome"]) != (status, detail, delivery_outcome):
            return None
        stored = conn.execute(
            f"SELECT {', '.join(_RECEIPT_COLUMNS)} FROM required_snapshot_result WHERE execution_id=?",
            (execution_id,),
        ).fetchone()
        if stored is None or tuple(stored) != capture.row(execution_id, row["job_id"]):
            return None
        return _fetch(conn, execution_id)
    except Exception:
        return None


def get_required_snapshot_result(execution_id: str) -> Optional[Dict[str, Any]]:
    """Return a terminal run's validated required-snapshot receipt, else ``None``.

    Missing, malformed or foreign evidence (another job's row, a run that is not
    terminal, another profile's namespace) reads as ``None``: unknown, never a
    success. The ledger is only read: an absent or older store is never made or
    migrated, and one that cannot be read is unknown too.
    """
    if not isinstance(execution_id, str) or not execution_id:
        return None
    try:
        path = _ledger_path()
        if not path.is_file():
            return None
        with _open_ledger_readonly(path) as conn:
            row = conn.execute(
                """SELECT r.*, e.job_id AS run_job_id, e.status AS run_status,
                          e.started_at AS started_at, e.finished_at AS finished_at
                   FROM required_snapshot_result r JOIN executions e ON e.id = r.execution_id
                   WHERE r.execution_id=?""",
                (execution_id,),
            ).fetchone()
        namespace = _profile_namespace()
    except Exception:  # no receipt table, an unreadable store or profile: unknown
        return None
    if row is None:
        return None
    record = dict(row)
    run_job_id, run_status = record.pop("run_job_id"), record.pop("run_status")
    if run_job_id != record["job_id"] or run_status not in _TERMINAL_STATES:
        return None
    if not _valid_receipt(record) or record["namespace"] != namespace:
        return None
    record["required"] = True
    return record


def finish_execution(
    execution_id: str, *, success: bool, error: Optional[str] = None,
    delivery_outcome: Optional[str] = None,
    required_snapshot: Optional[RequiredSnapshotCapture] = None,
) -> Optional[Dict[str, Any]]:
    """Write a terminal result once; terminal attempts cannot be rewritten.

    ``required_snapshot`` is the capture of a run bound to its saved Project:
    its typed outcome is stored with the terminal row in one transaction, and a
    run whose outcome cannot be stored ends failed, never completed.
    """
    now = _hermes_now().isoformat()

    def _write(status: str, detail: Optional[str], capture: Optional[RequiredSnapshotCapture]):
        with _transaction() as conn:
            cur = conn.execute(
                """UPDATE executions
                   SET status=?, finished_at=?, error=?, handoff_pending=0,
                       handoff_started_at=NULL, delivery_outcome=?
                   WHERE id=? AND status IN ('claimed','running')
                     AND process_id=? AND pid=?""",
                (status, now, detail, delivery_outcome, execution_id, _PROCESS_ID, os.getpid()),
            )
            if cur.rowcount != 1:  # already terminal: only an exact repeat resolves to it
                replay = None if capture is None else _replayed_finish(
                    conn, execution_id, status, detail, delivery_outcome, capture
                )
                return False, replay
            record = _fetch(conn, execution_id)
            if capture is not None:
                _record_required_snapshot(conn, execution_id, record["job_id"], capture)
            if record is not None and record["source"] != OWNER_MANUAL_SOURCE:
                _prune_unlocked(conn)
                record = _fetch(conn, execution_id)
            return True, record

    detail = None if success else (str(error) if error else "unknown failure")
    try:
        finished, record = _write("completed" if success else "failed", detail, required_snapshot)
    except Exception:
        if required_snapshot is None:
            raise
        finished, record = _write("failed", detail or _RECEIPT_NOT_RECORDED, None)
    if not finished:
        return record  # the original record of an exact repeat, written and published once
    _emit_execution_state(record, delivery_outcome=delivery_outcome)
    return record


def recover_interrupted_executions(*, owner_manual_only: bool = False) -> int:
    """Mark provably abandoned attempts unknown without scheduling retries."""
    _retry_unstarted_deletes()  # this process's never-started rows: removed, never unknown
    now = _hermes_now().isoformat()
    changed = 0
    scheduled_changed = False
    recovered: List[Dict[str, Any]] = []
    with _transaction() as conn:
        rows = conn.execute(
            """SELECT id, job_id, status, process_id, pid, process_started_at,
                      handoff_pending, handoff_started_at,
                      owner_request_digest IS NOT NULL AS owner_manual
               FROM executions
               WHERE status IN ('claimed','running')
                 AND (NOT ? OR owner_request_digest IS NOT NULL)""",
            (owner_manual_only,),
        ).fetchall()
        for row in rows:
            same_process = row["process_id"] == _PROCESS_ID
            if same_process and (not row["owner_manual"] or row["pid"] == os.getpid()):
                # This process settles only a manual attempt that its worker released.
                if not row["owner_manual"] or row["id"] in _owner_manual_in_flight:
                    continue
            elif same_process and not (isinstance(row["pid"], int) and row["pid"] > 0):
                continue  # A worker forked from this process can prove its death only by its PID.
            elif _owner_is_live(
                int(row["pid"]), row["process_started_at"], fail_closed=bool(row["owner_manual"]),
            ):
                continue
            if row["owner_manual"] and _owner_manual_worker_is_live(row["job_id"]):
                continue
            handoff_started_at = row["handoff_started_at"]
            if (
                row["handoff_pending"]
                and handoff_started_at is not None
                and time.time() - float(handoff_started_at)
                < HANDOFF_ADOPTION_GRACE_SECONDS
            ):
                continue
            cur = conn.execute(
                """UPDATE executions
                   SET status='unknown', finished_at=?, error=?,
                       handoff_pending=0, handoff_started_at=NULL
                   WHERE id=? AND status=? AND process_id=? AND pid=?
                     AND handoff_pending=?
                     AND handoff_started_at IS ?""",
                (now,
                 "Scheduler restarted after this execution's owner exited before a durable "
                 "terminal state; whether side effects ran is unknown.",
                 row["id"], row["status"], row["process_id"], row["pid"],
                 row["handoff_pending"], row["handoff_started_at"]),
            )
            changed += cur.rowcount
            if cur.rowcount:
                scheduled_changed |= not row["owner_manual"]
                record = _fetch(conn, row["id"])
                if record is not None:
                    recovered.append(record)
        if scheduled_changed:
            _prune_unlocked(conn)
    for record in recovered:
        _emit_execution_state(record)
    return changed


def list_executions(
    *, job_id: Optional[str] = None, limit: int = 50, before_claimed_at: Optional[str] = None,
    include_owner_manual: bool = False,
) -> List[Dict[str, Any]]:
    """Return indexed, newest-first execution history with cursor pagination."""
    clauses = [] if include_owner_manual else ["owner_request_digest IS NULL"]
    params: List[Any] = []
    if job_id is not None:
        clauses.append("job_id=?")
        params.append(str(job_id))
    if before_claimed_at is not None:
        clauses.append("claimed_at < ?")
        params.append(str(before_claimed_at))
    where = " WHERE " + " AND ".join(clauses) if clauses else ""
    params.append(max(1, min(int(limit), 500)))
    with _transaction() as conn:
        rows = conn.execute(
            "SELECT * FROM executions" + where
            + " ORDER BY claimed_at DESC, id DESC LIMIT ?",
            params,
        ).fetchall()
    return [_record(row) for row in rows]


def get_execution(execution_id: str) -> Optional[Dict[str, Any]]:
    """Return one exact execution attempt, or ``None`` when it is absent."""
    with _transaction() as conn:
        return _fetch(conn, str(execution_id))


def latest_execution(job_id: str) -> Optional[Dict[str, Any]]:
    rows = list_executions(job_id=job_id, limit=1)
    return rows[0] if rows else None


def latest_executions(job_ids: List[str]) -> Dict[str, Dict[str, Any]]:
    """Load latest execution for many jobs in one indexed query."""
    clean = [str(job_id) for job_id in dict.fromkeys(job_ids) if job_id]
    if not clean:
        return {}
    placeholders = ",".join("?" for _ in clean)
    with _transaction() as conn:
        rows = conn.execute(
            f"""SELECT e.* FROM executions e
                WHERE e.job_id IN ({placeholders})
                  AND e.id=(SELECT e2.id FROM executions e2
                            WHERE e2.job_id=e.job_id AND e2.owner_request_digest IS NULL
                            ORDER BY e2.claimed_at DESC, e2.id DESC LIMIT 1)""",
            clean,
        ).fetchall()
    return {row["job_id"]: _record(row) for row in rows}
