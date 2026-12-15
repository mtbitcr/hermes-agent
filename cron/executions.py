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
from contextlib import ExitStack, contextmanager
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

    Fed only by the run agent's own tool hooks, with each dispatched
    ``project_steward_snapshot`` call as it starts and its result as it is shown,
    and by that agent's own guardrail observation, which holds the raw result
    before the session write, never by reply text or session history. A
    started call settles there on a typed success. A call that started but was never
    shown settles only on the M4 witness of its own read. The Project, owner and
    profile come from the M4 scope, never from tool input.
    """

    def __init__(self, scope: Any, job_id: str):
        self.scope = scope
        self.job_id = job_id
        self._seen: List[tuple] = []  # (kind, call_id) in dispatch order
        self._witnessed: Dict[str, int] = {}  # per call ID, the M4 not-found witnesses already spent
        self._started: List[Any] = []  # IDs of the calls started for the bound Project, in start order
        self._shown: List[Any] = []  # IDs of those calls whose result the hook has shown
        self._settled: List[Any] = []  # IDs settled on their typed success before the hook shows them
        self._lock = threading.Lock()
        try:  # pinned when the run starts; a profile that cannot be named stores no receipt
            self.namespace = _profile_namespace()
        except Exception:
            self.namespace = None

    def _note_start(self, call_id: Any, name: Any, args: Any) -> None:
        """Note a call for the bound Project as it is dispatched, before its result
        can be decorated, lost to a failed session write, or outlived by the fire."""
        if name == REQUIRED_SNAPSHOT_STEP and self._names_it(args):
            with self._lock:
                self._started.append(call_id)

    def _names_it(self, args: Any) -> bool:
        """Whether a call's own arguments name the bound Project, or cannot be read."""
        try:
            requested = args.get("project_id") if isinstance(args, dict) else None
        except Exception:
            return True
        return type(requested) is str and requested == self.scope.project_id

    def _note_result(self, call_id: Any, name: Any, args: Any, result: Any) -> None:
        """Settle a started call for the bound Project on the typed success its read
        returned, as the executor holds it before the session write and the display:
        either may fail or decorate it before the hook shows it. Anything else waits
        for the hook or the M4 witness."""
        try:
            if name != REQUIRED_SNAPSHOT_STEP or type(call_id) is not str or not call_id:
                return
            if self._classify(args, result) != "ok":
                return
            with self._lock:
                if self._started.count(call_id) > self._shown.count(call_id):
                    self._seen.append(("ok", call_id))
                    self._shown.append(call_id)
                    self._settled.append(call_id)
        except Exception:  # evidence that cannot be read settles nothing here
            return

    def observe(self, call_id: Any, name: Any, args: Any, result: Any) -> None:
        if name != REQUIRED_SNAPSHOT_STEP:
            return
        with self._lock:  # only exact str IDs are ever settled
            if type(call_id) is str and call_id in self._settled:  # settled before it was shown
                self._settled.remove(call_id)
                return
        try:
            kind = self._classify(args, result)
        except Exception:  # evidence that cannot be read is unknown
            kind = "unknown"
        names_it = self._names_it(args)
        with self._lock:
            if kind == "witnessed":
                kind = self._spend_witness(call_id, self._witnessed)
            if kind is not None:
                self._seen.append((kind, call_id))
            if names_it:
                self._shown.append(call_id)

    def _classify(self, args: Any, result: Any) -> Optional[str]:
        """``ok``, ``witnessed`` or ``unknown`` for the bound Project; ``None`` for
        a call whose arguments name another Project, whatever it displays, and for
        the guard's refusal of a call that names none: neither is a lookup of it.

        The hook sees the result as displayed: the tool-loop guardrail may have
        appended to it, so a not-found rests on the M4 witness of this call. M4
        sets that witness only for a read it admitted while the fire was open, so
        it holds when the fire closes before the result is shown; a success shown
        after the fire closed is unknown."""
        requested = args.get("project_id") if isinstance(args, dict) else None
        if type(requested) is str and requested != self.scope.project_id:
            return None  # addressed to another Project by its own arguments, whatever it displays
        try:
            data = json.loads(result) if isinstance(result, str) else None
        except ValueError:
            data = None
        refused = isinstance(data, dict) and "error" in data
        if type(requested) is not str or requested != self.scope.project_id:
            return None if refused else "unknown"
        if refused:
            return "witnessed" if data.get("code") == "project_not_found" else "unknown"
        if (
            isinstance(data, dict) and type(data.get("schema_version")) is int
            and isinstance(data.get("project"), dict)
        ):
            return "ok" if self.scope.is_open() else "unknown"
        return "witnessed"  # a decorated reply is no longer one JSON value

    def _spend_witness(self, call_id: Any, spent: Dict[str, int]) -> str:
        """``not_found`` only against an M4 witness, not yet in ``spent``, that it
        admitted this exact call's read of the bound Project and that read itself
        raised project_not_found. The guard's refusal, another call's miss, or any
        other failure gives the same reply: unknown."""
        if type(call_id) is not str or not call_id:
            return "unknown"
        try:
            witnesses = list(getattr(self.scope, "_lookup_not_found", ())).count((call_id, self.scope.project_id))
        except Exception:  # witnesses that cannot be read prove nothing
            return "unknown"
        if witnesses <= spent.get(call_id, 0):
            return "unknown"
        spent[call_id] = spent.get(call_id, 0) + 1
        return "not_found"

    def outcome(self) -> tuple:
        """(outcome, failure code, the settling call's id) from what was seen.

        A call that started but was never shown counts after those shown: a
        not-found only by an unspent M4 witness of its own read, else unknown.
        A typed success not followed by a not-found settles ``succeeded``; only
        not-found results settle ``failed``; anything else is ``unconfirmed``.
        """
        with self._lock:
            seen, started, shown = list(self._seen), list(self._started), list(self._shown)
            spent = dict(self._witnessed)
        for call_id in started:
            if call_id in shown:
                shown.remove(call_id)
            else:
                seen.append((self._spend_witness(call_id, spent), call_id))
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
    An earlier start or completion hook of the agent still runs after the capture.
    This agent's own guardrail observation, which its tool executor calls with each
    raw result before the session write, also feeds the capture, then runs unchanged.
    """
    if scope is None or getattr(scope, "project_id", None) is None or agent is None:
        return None
    capture = RequiredSnapshotCapture(scope, job_id)
    began = getattr(agent, "tool_start_callback", None)
    earlier = getattr(agent, "tool_complete_callback", None)
    guardrail = getattr(agent, "_append_guardrail_observation", None)

    def _settle(tool_name, function_args, function_result, *args, **kwargs):
        capture._note_result(kwargs.get("tool_call_id"), tool_name, function_args, function_result)
        return guardrail(tool_name, function_args, function_result, *args, **kwargs)

    if callable(guardrail):
        agent._append_guardrail_observation = _settle

    def _start(call_id, name, args):
        capture._note_start(call_id, name, args)
        if began is not None:
            began(call_id, name, args)

    def _observe(call_id, name, args, result):
        capture.observe(call_id, name, args, result)
        if earlier is not None:
            earlier(call_id, name, args, result)

    agent.tool_start_callback = _start
    agent.tool_complete_callback = _observe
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


def _book_after_receipt(record: Optional[Dict[str, Any]], mark_job_run: Any, job_id: str, **mark_kwargs: Any) -> Any:
    """Book a bound run's job once, from its stored terminal result: ``ok`` only
    when the run completed with its receipt stored, else the failure it holds."""
    completed = record is not None and record.get("status") == "completed"
    error = None if completed else (record or {}).get("error") or _RECEIPT_NOT_RECORDED
    return mark_job_run(job_id, completed, error, **mark_kwargs)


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


def _finish_fenced(
    finish: Any, execution_id: str, job_id: str, owner: Optional[str], agents: Any,
    lost_error: Optional[str] = None, **result: Any,
) -> tuple:
    """The terminal write of a run's exit; returns (owned, record). A bound run
    decides and writes under its fire's fence: with its receipt while ``owner``
    still holds the fire, else failed (as ``lost_error`` when given) with no
    receipt. Any other run is written as before."""
    snapshot = required_snapshot_finish(agents)
    if not snapshot:
        return True, finish(execution_id, **result)
    with _terminal_fence(job_id, owner) as owned:
        if owned:
            return True, finish(execution_id, **result, **snapshot)
        return False, finish(execution_id, **(result if lost_error is None else {"success": False, "error": lost_error}))


_INTERRUPTED = "Interrupted by shutdown before terminal completion."
_DISCARDED = "Fire claim ownership lost; stale result was discarded."


def _close_interrupted(
    execution_id: str, job_id: str, owner: Optional[str], agents: Any, probe: Any, book: Any, finish: Any,
) -> None:
    """Close a run its shutdown interrupted: failed and booked as interrupted while
    ``owner`` still holds the fire, else failed as discarded. A bound run writes
    its receipt under the fire's fence and books once after; any other run keeps
    its probe, booking and write."""
    if owner is not None and required_snapshot_finish(agents):
        owned, _ = _finish_fenced(finish, execution_id, job_id, owner, agents, _DISCARDED, success=False, error=_INTERRUPTED)
        if owned:
            book(job_id, False, _INTERRUPTED, expected_fire_owner=owner)
    elif owner is not None and probe(job_id, expected_owner=owner):
        book(job_id, False, _INTERRUPTED, expected_fire_owner=owner)
        finish(execution_id, success=False, error=_INTERRUPTED)
    else:
        finish(execution_id, success=False, error=_DISCARDED)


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
