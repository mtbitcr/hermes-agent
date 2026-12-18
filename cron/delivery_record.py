"""Profile-local record of what each scheduled report delivery really did.

Before a run's report is handed to any platform, the exact final text, its attachments and every
chat target are written here with each target ``pending``; each target's outcome is written as soon
as it is known:

* ``delivered``: the platform accepted it.
* ``failed``: the code shows nothing was sent (``route_refused``, ``no_connection``,
  ``settings_not_loaded``, or ``platform_refused`` before any part was sent and with no message id).
* ``unknown``: everything else (``timeout``, ``error_after_handover``, ``partly_sent``); a target
  still pending when read was cut off by a restart and reads ``unknown``/``interrupted``.

When in doubt the outcome is ``unknown``. Raw error text is never stored. This is an audit record,
not a retry queue: nothing here re-sends anything, and a recording error is logged and never changes
delivery.

Each attempt to send a run's failed chats again is recorded here too: claimed ``in_progress`` in one
compare-and-set write, then finished with each chat's outcome, its times and its error, redacted. A
request id is kept only as its SHA-256 digest. A chat an attempt leaves ``failed`` may be re-sent
again; one it leaves ``delivered`` or ``unknown`` never is. An attempt still in progress at start-up
was cut off and is fenced ``unknown``. A stored value outside the shape this module writes is read as
unknown, never passed on.
"""

from __future__ import annotations

import contextvars
import functools
import hashlib
import inspect
import json
import logging
import math
import os
import re
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager, suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional

from cron.ledger import ledger_transaction, open_ledger, prepare_ledger
from hermes_constants import get_hermes_home

logger = logging.getLogger(__name__)

# A failed chat may be re-sent while its record is younger than this; no younger record is pruned.
RESEND_WINDOW_SECONDS = 7 * 86400
# Records past the resend window are kept only while they are among the newest MAX_RECORDS.
MAX_RECORDS = 1000
# A text larger than this is not kept, so its run reads output_expired and is never re-sent.
MAX_SAVED_TEXT_BYTES = 1024 * 1024
# A target's outcome only moves up this order: a fallback the platform accepts turns an earlier
# failure into delivered, and a send that may have happened keeps a later refusal unknown.
_RANK = {"failed": 0, "unknown": 1, "delivered": 2}
# Re-send attempts are bounded: a request id's length and the attempts one run may have.
MAX_REQUEST_ID_CHARS = 128
MAX_RESEND_ATTEMPTS = 5
# A record dated further ahead than this is not believed: it is never re-sent and it is pruned.
_CLOCK_SKEW_SECONDS = 86400
# The chat states a re-send attempt writes.
_CHAT_STATES = frozenset({"in_progress", "failed", "unknown", "delivered"})
# The reason codes a re-send attempt keeps for a chat; any other reason, such as error text, is dropped.
_REASONS = frozenset({
    "route_refused", "no_connection", "settings_not_loaded", "platform_refused",
    "timeout", "error_after_handover", "partly_sent", "interrupted",
})
# The reasons a chat is refused with before it is handed over: nothing of it was sent.
_BEFORE_HANDOVER = frozenset({"route_refused", "no_connection", "settings_not_loaded", "platform_refused"})
# The shapes of the ids this module writes: an attempt id and a request id's digest.
_ATTEMPT_ID = re.compile(r"[0-9a-f]{32}")
_REQUEST_KEY = re.compile(r"[0-9a-f]{64}")
# A target that cannot be read: never re-sent, labelled only as unknown.
_UNREADABLE_TARGET = {
    "platform": None, "chat_id": None, "thread_id": None, "state": "unknown", "reason": None, "text": None,
}
_lock = threading.RLock()
_active = contextvars.ContextVar("cron_delivery_recorder", default=None)
# The execution the built-in tick created, set only in the context it runs that execution in: no job
# field, reply or other caller can supply it, and the first recording in that context takes it.
_tick = contextvars.ContextVar("cron_tick_execution", default=None)
# Each execution's current recording in this process, so a settlement tells its own recording from a
# later one of the same execution, even with the same text, target and time.
_current: Dict[tuple, Any] = {}
# The routing a first native send may carry: the job and the saved topic, nothing else.
_PLAIN_ROUTE = frozenset({"job_id", "thread_id"})
_DM_ROUTE = frozenset({"job_id", "direct_messages_topic_id"})


def _route(target: Any, metadata: Any, thread_id: Optional[str]) -> Optional[bool]:
    """False for the plain route to the saved chat and forum topic, True for the scheduler's route
    to the saved channel direct-messages topic (no forum thread), None for any other route."""
    if not isinstance(metadata, dict):
        return None
    if target.thread_id == thread_id and set(metadata) <= _PLAIN_ROUTE and metadata.get("thread_id") == thread_id:
        return False
    if (
        thread_id is not None and target.thread_id is None and set(metadata) <= _DM_ROUTE
        and metadata.get("direct_messages_topic_id") == thread_id
    ):
        return True
    return None


def _clock() -> float:
    return time.time()


# --- delivery record store -----------------------------------------------------------------------

def _path() -> Path:
    return get_hermes_home().resolve() / "cron" / "delivery_records.db"


def _initialize_schema(conn: sqlite3.Connection) -> None:
    prepare_ledger(conn, db_label="cron/delivery_records.db")
    conn.execute(
        """CREATE TABLE IF NOT EXISTS records (
             execution_id TEXT PRIMARY KEY,
             job_id TEXT NOT NULL,
             created_at REAL NOT NULL,
             text TEXT,
             attachments TEXT NOT NULL DEFAULT '[]'
           )"""
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_records_created "
        "ON records(created_at DESC, execution_id DESC)"
    )
    conn.execute(
        """CREATE TABLE IF NOT EXISTS targets (
             execution_id TEXT NOT NULL,
             position INTEGER NOT NULL,
             platform TEXT NOT NULL,
             chat_id TEXT NOT NULL,
             thread_id TEXT,
             state TEXT NOT NULL CHECK(state IN ('pending','delivered','failed','unknown')),
             reason TEXT,
             sent_text TEXT,
             updated_at REAL NOT NULL,
             PRIMARY KEY (execution_id, position)
           )"""
    )
    conn.execute(
        """CREATE TABLE IF NOT EXISTS attempts (
             attempt_id TEXT PRIMARY KEY,
             execution_id TEXT NOT NULL,
             request_id TEXT NOT NULL,
             requested_at REAL NOT NULL,
             finished_at REAL,
             state TEXT NOT NULL CHECK(state IN ('in_progress','delivered','failed','unknown')),
             chats TEXT NOT NULL,
             error TEXT,
             UNIQUE (execution_id, request_id)
           )"""
    )
    # At most one attempt per run is in progress, whatever writes it.
    conn.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_attempts_in_progress "
        "ON attempts(execution_id) WHERE state='in_progress'"
    )
    # A run's delivered target that Telegram's own acknowledgement proved accepted at its saved chat
    # and topic, a distinct id per part. Only the first native send of a scheduled occurrence's one
    # original target can prove it, in the transaction that settles that target (_Recorder._accepted);
    # a new recording of a run drops that run's rows. Its own table, so a store written before it
    # keeps what it holds.
    conn.execute(
        """CREATE TABLE IF NOT EXISTS acceptance_verified (
             execution_id TEXT NOT NULL,
             position INTEGER NOT NULL,
             PRIMARY KEY (execution_id, position)
           )"""
    )


def _decoded(value: bytes) -> str:
    # Lossless: text that is not valid UTF-8 keeps its bad bytes as lone surrogates, so _clean_text
    # can refuse it instead of passing on a changed value.
    return value.decode("utf-8", errors="surrogateescape")


def _clean_text(value: Any) -> Optional[str]:
    """``value`` when it is text that was stored as valid UTF-8, else None."""
    if not isinstance(value, str):
        return None
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return None
    return value


def _open(path: Path) -> sqlite3.Connection:
    conn = open_ledger(path)
    # Text that is not valid UTF-8 reads without failing the whole read; the readers below then
    # refuse it as unreadable.
    conn.text_factory = _decoded
    # The store holds report text and chat ids: owner-only, like the delivery queue and cron output.
    # SQLite gives its -wal and -shm files the main file's mode.
    for target, mode in ((path.parent, 0o700), (path, 0o600)):
        with suppress(OSError):
            os.chmod(target, mode)
    return conn


@contextmanager
def _transaction(path: Path) -> Iterator[sqlite3.Connection]:
    with ledger_transaction(_lock, lambda: _open(path), _initialize_schema) as conn:
        yield conn


def _kept(text: Optional[str]) -> Optional[str]:
    """``text`` as stored: None when it is larger than MAX_SAVED_TEXT_BYTES."""
    if text is not None and len(text.encode("utf-8")) > MAX_SAVED_TEXT_BYTES:
        return None
    return text


def _prune_unlocked(conn: sqlite3.Connection, now: float) -> None:
    # A record whose time is not a finite number has no age to keep it by.
    conn.execute(
        "DELETE FROM records WHERE typeof(created_at) NOT IN ('integer', 'real') "
        "OR created_at IN (9e999, -9e999) OR created_at > ? OR (created_at < ? AND execution_id NOT IN ("
        "SELECT execution_id FROM records ORDER BY created_at DESC, execution_id DESC LIMIT ?))",
        (now + _CLOCK_SKEW_SECONDS, now - RESEND_WINDOW_SECONDS, max(0, int(MAX_RECORDS))),
    )
    conn.execute("DELETE FROM targets WHERE execution_id NOT IN (SELECT execution_id FROM records)")
    conn.execute("DELETE FROM attempts WHERE execution_id NOT IN (SELECT execution_id FROM records)")
    conn.execute("DELETE FROM acceptance_verified WHERE execution_id NOT IN (SELECT execution_id FROM records)")


# --- recording -----------------------------------------------------------------------------------

def _single_part(text: str, limit: Any) -> bool:
    """True when ``text`` certainly went out as one message, so a refusal of it means nothing was
    sent. UTF-8 bytes bound every length unit a platform counts in; doubling covers its escaping."""
    return (
        isinstance(limit, int) and not isinstance(limit, bool) and limit > 0
        and len((text or "").encode("utf-8")) * 2 <= limit
    )


def _live_limit(adapter: Any, chat_id: Any) -> Any:
    try:
        probe = getattr(adapter, "max_message_length_for_chat", None)
        if callable(probe):
            return probe(str(chat_id))
        return getattr(adapter, "MAX_MESSAGE_LENGTH", None)
    except Exception:
        return None


def _standalone_limit(platform: Any) -> Any:
    from gateway.config import Platform
    from tools.send_message_tool import _platform_max_length

    if platform == Platform.TELEGRAM:
        return 4096  # the standalone Telegram sender splits its formatted text at this length
    if platform == Platform.WEIXIN:
        return None  # its sender splits by rules of its own
    return _platform_max_length(platform)


def scheduled_by_tick(execution: Dict[str, Any]) -> None:
    """The built-in tick's call, inside the context it runs ``execution`` in: the one source of a
    scheduled occurrence whose report can prove Telegram's acceptance. Never raises."""
    try:
        _tick.set((
            execution["id"], execution["job_id"], execution["source"], execution["scheduled_instant"],
            str(get_hermes_home().resolve()),
        ))
    except Exception:
        _tick.set(None)


def _scheduled_basis(execution_id: Any, job_id: Any, running: Any) -> Optional[tuple]:
    """The scheduled occurrence a recording runs under, when the built-in tick created this execution
    of this job in this profile for a canonical scheduled instant and ``running`` is the caller's own
    running transition of it, under a live fire claim; None otherwise. The tick's record is taken
    once, so no later recording in its context reuses it."""
    try:
        from cron.jobs import _current_cron_store, claimed_occurrence
        from cron.occurrences import scheduled_instant

        tick, occurrence = _tick.get(), claimed_occurrence.get()
        _tick.set(None)
        claimed_occurrence.set(None)
        if tick is None or not isinstance(running, dict):
            return None
        tick_id, tick_job, source, instant, home = tick
        proven = (
            occurrence == (_current_cron_store(), job_id, instant, "scheduled")  # its fire claim's kind
            and
            isinstance(execution_id, str) and execution_id == tick_id == running.get("id")
            and isinstance(job_id, str) and job_id == tick_job == running.get("job_id")
            and source == running.get("source") == "builtin" and running.get("status") == "running"
            and isinstance(instant, str) and scheduled_instant(instant) == instant == running.get("scheduled_instant")
            and home == str(get_hermes_home().resolve())
        )
        return (execution_id, job_id, instant) if proven else None
    except Exception:
        return None


class _SendCheck:
    """A private, single-use check of one recording's first native send. The router binds it to the
    transport it resolves for that send and the native adapter to its own call; only Telegram's own
    reply for every part, read by the adapter, proves it, and only a normal return closes it proven.
    Anything else voids it, and a closed check ignores whatever comes later."""

    def __init__(self, adapter: Any, chat_id: str, thread_id: Optional[str], text: str, dm: bool = False) -> None:
        self.adapter, self.chat_id, self.thread_id, self.text, self.dm = adapter, chat_id, thread_id, text, dm
        self._state = "open"
        self._ids: List[int] = []
        self._guard = threading.Lock()

    def _move(self, expected: str, state: str) -> bool:
        """Step from ``expected`` to ``state``; a step out of turn voids the check."""
        with self._guard:
            moved = self._state == expected
            self._state = state if moved else "void"
            if not moved:
                self._ids = []
            return moved

    def bind(self, transport: Any, target: Any, text: Any, metadata: Any, retry: bool) -> None:
        """The router's call before it sends: its first send, natively, through the adapter the
        scheduler resolved, to the saved chat and topic, with the complete text."""
        matches = (
            not retry and not getattr(transport, "is_relay", True)
            and getattr(transport, "adapter", None) is self.adapter
            and str(target.chat_id) == self.chat_id
            and _route(target, metadata, self.thread_id) is self.dm and text == self.text
        )
        if not (matches and self._move("open", "bound")):
            self.void()

    def claim(self, adapter: Any, chat_id: Any, text: Any) -> bool:
        """The native adapter's call as its send starts: True only for the one call bound above."""
        if adapter is not self.adapter or str(chat_id) != self.chat_id or text != self.text:
            return False
        return self._move("bound", "claimed")

    def part(self, adapter: Any, message_id: Optional[int]) -> None:
        """The id Telegram's own reply gave one part at the saved destination; None voids the check."""
        with self._guard:
            if self._state == "claimed" and adapter is self.adapter:
                if type(message_id) is int and message_id > 0:
                    self._ids.append(message_id)
                else:
                    self._state, self._ids = "void", []

    def sent(self, adapter: Any, parts: int) -> None:
        """The claimed call returned success for ``parts`` parts: each needs its own distinct id."""
        with self._guard:
            ids, self._ids = self._ids, []
            if self._state == "claimed" and adapter is self.adapter:
                every = type(parts) is int and parts > 0 and len(ids) == parts == len(set(ids))
                self._state = "sent" if every else "void"

    def close(self, completed: bool) -> None:
        """The awaited send ended: proven only when it returned normally after every part was proven."""
        with self._guard:
            self._ids = []
            self._state = "proven" if completed and self._state == "sent" else "void"

    def void(self) -> None:
        """A failure, timeout, fallback or end of the recording: nothing can prove this send now."""
        with self._guard:
            self._ids, self._state = [], "void"

    @property
    def proven(self) -> bool:
        return self._state == "proven"


def _guarded(step):
    """Run a recording step only while the recording is live; an error ends the recording with a
    warning and never reaches the delivery."""

    @functools.wraps(step)
    def run(self, *args, **kwargs):
        if not self._live:
            return None
        try:
            return step(self, *args, **kwargs)
        except Exception:
            self._live = False
            logger.warning(
                "Job '%s': delivery record could not be written; delivery is unaffected",
                self.job_id, exc_info=True,
            )
            return None

    return run


class _Recorder:
    """Writes one execution's delivery record while ``_deliver_result`` walks its targets. A failure
    stays tentative until the target is left, since a fallback send may still follow it."""

    def __init__(self, execution_id: Optional[str], job_id: Optional[str]) -> None:
        self.execution_id = str(execution_id or "")
        self.job_id = str(job_id or "")
        self._live = bool(self.execution_id)
        self._claimed = False
        self._path: Optional[Path] = None
        self._text: Optional[str] = None
        self._index = -1
        self._outcome: Optional[tuple] = None
        self._written: Optional[tuple] = None
        self._sent_text: Optional[str] = None
        self._basis: Optional[tuple] = None  # the scheduled occurrence, from recording()
        self._proof: Optional[tuple] = None  # what settlement must find again: rows, time, chat, topic
        self._check: Optional[_SendCheck] = None
        self._handed = False

    def _write(self, sql: str, params: tuple) -> None:
        if self._path is None:
            return
        with _transaction(self._path) as conn:
            conn.execute(sql, params)

    def _settle(self) -> None:
        if self._index < 0 or self._outcome is None or self._outcome == self._written:
            return
        state, reason = self._outcome
        if self._path is not None:
            with _transaction(self._path) as conn:
                if not self._accepted(conn):
                    conn.execute(
                        "UPDATE targets SET state=?, reason=?, updated_at=? WHERE execution_id=? AND position=?",
                        (state, reason, _clock(), self.execution_id, self._index),
                    )
        self._written = self._outcome

    def _accepted(self, conn: sqlite3.Connection) -> bool:
        """In the caller's transaction, settle this recording's one original target ``delivered``
        with its marker, when its first native send was proven and the stored rows are still
        exactly this recording's; False with nothing written otherwise. The check is used once."""
        check, self._check = self._check, None
        if not (
            check is not None and check.proven and self._proof is not None and self._index == 0
            and self._outcome == ("delivered", None)
            and _current.get((str(self._path), self.execution_id)) is self
        ):
            return False
        record_row, target_row, created_at, chat_id, thread_id = self._proof
        if not conn.in_transaction:
            conn.execute("BEGIN IMMEDIATE")
        records = conn.execute(
            "SELECT rowid, job_id, created_at FROM records WHERE execution_id=?", (self.execution_id,),
        ).fetchall()
        targets = conn.execute(
            "SELECT rowid, position, platform, chat_id, thread_id, state FROM targets WHERE execution_id=?",
            (self.execution_id,),
        ).fetchall()
        markers = conn.execute(
            "SELECT COUNT(*) FROM acceptance_verified WHERE execution_id=?", (self.execution_id,),
        ).fetchone()[0]
        if (
            [tuple(row) for row in records] != [(record_row, self.job_id, created_at)]
            or [tuple(row) for row in targets] != [(target_row, 0, "telegram", chat_id, thread_id, "pending")]
            or markers != 0
        ):
            return False
        updated = conn.execute(
            "UPDATE targets SET state='delivered', reason=NULL, updated_at=? "
            "WHERE execution_id=? AND position=0 AND rowid=? AND state='pending'",
            (_clock(), self.execution_id, target_row),
        )
        if updated.rowcount != 1:
            return False
        conn.execute("INSERT INTO acceptance_verified (execution_id, position) VALUES (?, 0)", (self.execution_id,))
        return True

    def _note(self, state: str, reason: Optional[str]) -> None:
        if (state, reason) != ("delivered", None) and self._check is not None:
            self._check.void()  # a failure, timeout or fallback: a later success proves nothing
        current = self._outcome
        if current is None or _RANK[state] > _RANK[current[0]] or state == current[0] == "failed":
            self._outcome = (state, reason)

    @_guarded
    def begin(self, text: str, media_files: Iterable, targets: Iterable[dict]) -> None:
        """Save the final text, attachments and every target as pending before any hand-over."""
        self._path = _path()
        self._text = text
        now = _clock()
        attachments = [{"path": str(path), "is_voice": bool(is_voice)} for path, is_voice in media_files]
        rows = [
            (
                self.execution_id, position, str(target.get("platform") or "").lower(),
                str(target.get("chat_id") or ""),
                str(target["thread_id"]) if target.get("thread_id") else None, now,
            )
            for position, target in enumerate(targets)
        ]
        with _transaction(self._path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO records (execution_id, job_id, created_at, text, attachments) "
                "VALUES (?, ?, ?, ?, ?)",
                (self.execution_id, self.job_id, now, _kept(text), json.dumps(attachments)),
            )
            conn.execute("DELETE FROM targets WHERE execution_id=?", (self.execution_id,))
            conn.execute("DELETE FROM acceptance_verified WHERE execution_id=?", (self.execution_id,))
            conn.executemany(
                "INSERT INTO targets (execution_id, position, platform, chat_id, thread_id, state, "
                "updated_at) VALUES (?, ?, ?, ?, ?, 'pending', ?)",
                rows,
            )
            _prune_unlocked(conn, now)
            # Only a scheduled occurrence's nonempty text, without attachments, for exactly one
            # Telegram target can prove its acceptance; settlement must find these rows again.
            if self._basis is not None and not attachments and (text or "").strip() and [
                row[2] for row in rows
            ] == ["telegram"]:
                # Fresh random rowids: a row another writer deletes and inserts again never gets one back.
                record_row, target_row = ((uuid.uuid4().int >> 67) + (1 << 60) for _ in range(2))
                conn.execute("UPDATE records SET rowid=? WHERE execution_id=?", (record_row, self.execution_id))
                conn.execute("UPDATE targets SET rowid=? WHERE execution_id=? AND position=0",
                             (target_row, self.execution_id))
                self._proof = (record_row, target_row, now, rows[0][3], rows[0][4])
            _current[(str(self._path), self.execution_id)] = self

    @_guarded
    def settings_not_loaded(self) -> None:
        self._write(
            "UPDATE targets SET state='failed', reason='settings_not_loaded', updated_at=? "
            "WHERE execution_id=? AND state='pending'",
            (_clock(), self.execution_id),
        )

    @_guarded
    def next_target(self) -> None:
        self._settle()
        self._index += 1
        self._outcome = self._written = self._sent_text = None

    @_guarded
    def handing_over(self, text: str) -> None:
        """Keep the exact text about to be handed over when it is not the record's text."""
        sent_text = None if text == self._text else text
        if sent_text is not None and _kept(sent_text) is None:
            # Too large to keep: this run can no longer be re-sent as it was handed over.
            self._write("UPDATE records SET text=NULL WHERE execution_id=?", (self.execution_id,))
            sent_text = None
        if sent_text != self._sent_text:
            self._write(
                "UPDATE targets SET sent_text=? WHERE execution_id=? AND position=?",
                (sent_text, self.execution_id, self._index),
            )
            self._sent_text = sent_text

    @_guarded
    def note_failed(self, reason: str) -> None:
        self._note("failed", reason)

    @_guarded
    def note_unknown(self, reason: str) -> None:
        self._note("unknown", reason)
        self._settle()

    def first_live_send(self, deliver: Any, adapter: Any, target: Any, text: str, metadata: Any) -> Any:
        """The coroutine ``deliver(target, text, metadata)`` for a live hand-over. For this recording's
        first one, natively to its one target exactly as saved, the coroutine carries a private check
        of that send across to the gateway loop; any other send, or an error here, goes as it is."""
        first = self._live and not self._handed
        try:
            self._handed = self._handed or self._live
            if first and self._proof is not None and self._index == 0 and self._check is None:
                chat_id, thread_id = self._proof[3], self._proof[4]
                dm = _route(target, metadata, thread_id)
                if (
                    getattr(target, "platform", None) is not None and target.platform.value == "telegram"
                    and str(target.chat_id) == chat_id and dm is not None
                    and isinstance(text, str) and text.strip()
                ):
                    from gateway.delivery import _carrying_check

                    self._check = _SendCheck(adapter, chat_id, thread_id, text, dm)
                    return _carrying_check(self._check, deliver, target, text, metadata)
        except Exception:
            self._check = None
        return deliver(target, text, metadata)

    def _release(self) -> None:
        """Void this recording's check and forget it as its execution's current recording."""
        check, self._check = self._check, None
        if check is not None:
            check.void()
        with _lock:
            key = (str(self._path), self.execution_id)
            if _current.get(key) is self:
                del _current[key]

    @_guarded
    def note_sent(self, complete: bool) -> None:
        """The live adapter took the target's text, and every attachment when ``complete``. No reply
        marks acceptance: only the private check of the first native send can (``_accepted``)."""
        if complete:
            self._note("delivered", None)
        else:
            self._note("unknown", "partly_sent")
        self._settle()

    @_guarded
    def live_error(self, exc: BaseException, text: str, adapter: Any, chat_id: Any) -> None:
        """A live send raised. Only a whole-chat refusal of single-part text shows nothing was sent."""
        from gateway.dead_targets import classify_dead_error

        if classify_dead_error(str(exc)) and _single_part(text, _live_limit(adapter, chat_id)):
            self._note("failed", "platform_refused")
        else:
            self._note("unknown", "error_after_handover")
            self._settle()

    @_guarded
    def standalone_started(self, coro: Any) -> None:
        """``asyncio.run`` raised and the send is retried on a fresh thread: unless the first
        coroutine provably never started, the retry may be a second copy."""
        if not (inspect.iscoroutine(coro) and inspect.getcoroutinestate(coro) == inspect.CORO_CREATED):
            self._note("unknown", "error_after_handover")
            self._settle()

    @_guarded
    def standalone_error(self, exc: BaseException) -> None:
        self._note("unknown", "timeout" if isinstance(exc, TimeoutError) else "error_after_handover")
        self._settle()

    @_guarded
    def standalone_result(self, result: Any, text: str, platform: Any, media_files: list) -> None:
        """Classify the standalone sender's reply. Its refusal shows nothing was sent only with no
        message id, no attachment and text that went out as a single part. No reply marks acceptance."""
        from gateway.dead_targets import classify_dead_error

        if not isinstance(result, dict) or not (result.get("error") or result.get("success")):
            outcome = ("unknown", "error_after_handover")
        elif result.get("error"):
            refused = (
                classify_dead_error(str(result["error"]))
                and not (result.get("message_id") or result.get("message_ids") or media_files)
                and _single_part(text, _standalone_limit(platform))
            )
            outcome = ("failed", "platform_refused") if refused else ("unknown", "error_after_handover")
        elif result.get("warnings"):
            outcome = ("unknown", "partly_sent")
        else:
            outcome = ("delivered", None)
        self._note(*outcome)
        self._settle()

    @_guarded
    def finish(self) -> None:
        self._settle()


_INERT = _Recorder(None, None)


@contextmanager
def recording(execution_id: Optional[str], job_id: Optional[str], running: Any = None) -> Iterator[None]:
    """Record the one report delivery made inside this block under ``execution_id``. ``running``,
    the caller's own running transition of a scheduled execution under a live fire claim, lets its
    first native Telegram send prove acceptance; without it the recording is as it always was."""
    recorder = _Recorder(execution_id, job_id)
    recorder._basis = _scheduled_basis(execution_id, job_id, running)
    token = _active.set(recorder)
    try:
        yield
        recorder.finish()
    finally:
        _active.reset(token)
        recorder._release()


def active_recorder() -> _Recorder:
    """The open recording, handed to the first delivery inside it; an inert one otherwise."""
    recorder = _active.get()
    if recorder is None or recorder._claimed:
        return _INERT
    recorder._claimed = True
    return recorder


# --- reading -------------------------------------------------------------------------------------

def load_many(execution_ids: Iterable[Any], *, bodies: bool = True) -> Dict[str, Dict[str, Any]]:
    """This profile's records for ``execution_ids``, each with its re-send attempts oldest first; a
    target still pending, or whose stored state is not one this module writes, reads ``unknown``.
    With ``bodies=False`` each ``text`` is only True when a text is kept (None otherwise), so a
    listing never loads the report bodies."""
    ids = list(dict.fromkeys(str(value) for value in execution_ids if value))
    path = _path()
    if not ids or not path.exists():
        return {}
    _platform_keys()  # imported before the store is locked, never while holding it
    with _transaction(path) as conn:
        return _load_unlocked(conn, ids, bodies)


def _load_unlocked(conn: sqlite3.Connection, ids: List[str], bodies: bool) -> Dict[str, Dict[str, Any]]:
    marks = ",".join("?" * len(ids))
    # Without bodies, a text is present only when it is stored as text; a sent text that is stored
    # but is not text reads 0, and its target then has no text to re-send.
    text = "text" if bodies else "CASE WHEN typeof(text) = 'text' THEN 1 END AS text"
    sent_text = "sent_text" if bodies else (
        "CASE WHEN sent_text IS NULL THEN NULL WHEN typeof(sent_text) = 'text' THEN 1 ELSE 0 END AS sent_text"
    )
    records = conn.execute(
        f"SELECT execution_id, job_id, created_at, {text}, attachments FROM records "
        f"WHERE execution_id IN ({marks})", ids,
    ).fetchall()
    targets = conn.execute(
        f"SELECT execution_id, position, platform, chat_id, thread_id, state, reason, {sent_text} FROM targets "
        f"WHERE execution_id IN ({marks}) ORDER BY execution_id, position", ids,
    ).fetchall()
    attempts = conn.execute(
        f"SELECT * FROM attempts WHERE execution_id IN ({marks}) ORDER BY rowid", ids
    ).fetchall()
    loaded = {
        row["execution_id"]: {
            "job_id": _clean_text(row["job_id"]),
            "created_at": _stored_moment(row["created_at"]),
            "text": _stored_text(row["text"]) if bodies else (True if row["text"] is not None else None),
            "attachments": _stored_attachments(row["attachments"]),
            "targets": [],
            "attempts": [],
        }
        for row in records
    }
    for row in targets:
        record = loaded.get(row["execution_id"])
        if record is None:
            continue
        if not _readable_target(row, len(record["targets"])):
            record["targets"].append(dict(_UNREADABLE_TARGET))
            continue
        pending = row["state"] == "pending"
        known = row["state"] in _RANK
        if row["sent_text"] is None:
            text = record["text"]
        elif bodies:
            text = _stored_text(row["sent_text"])
        else:
            text = True if row["sent_text"] == 1 else None
        record["targets"].append({
            "platform": row["platform"],
            "chat_id": row["chat_id"],
            "thread_id": row["thread_id"],
            "state": row["state"] if known else "unknown",
            "reason": "interrupted" if pending else (row["reason"] if known else None),
            "text": text,
        })
    for row in attempts:
        record = loaded.get(row["execution_id"])
        if record is not None:
            record["attempts"].append(_attempt(row))
    for record in loaded.values():
        _reconcile_attempts(record)
    return loaded


def _reconcile_attempts(record: Dict[str, Any]) -> None:
    """An attempt must name each chat still failed when it was claimed exactly once, and no other
    chat; otherwise it cannot be read (chats None, state unknown) and its run is never re-sent."""
    recorded = record["targets"]
    targets = [dict(target) for target in recorded]
    for attempt in record["attempts"]:
        chats = attempt["chats"]
        if chats is None:
            continue
        positions = [chat["position"] for chat in chats]
        claimed = {
            index for index, target in enumerate(targets)
            if target["state"] == "failed" and recorded[index]["state"] == "failed"
        }
        if not positions or len(set(positions)) != len(positions) or set(positions) != claimed:
            attempt.update(chats=None, state="unknown")
            continue
        for chat in chats:
            targets[chat["position"]].update(state=chat["state"], reason=chat["reason"])


@functools.lru_cache(maxsize=1)
def _platform_keys() -> frozenset:
    from gateway.config import Platform

    return frozenset(platform.value for platform in Platform)


def _readable_target(row: Any, index: int) -> bool:
    """Whether a stored target has the shape the recorder writes, at its place in the order."""
    position, platform, reason = row["position"], row["platform"], row["reason"]
    return (
        isinstance(position, int) and position == index
        and isinstance(platform, str) and platform in _platform_keys()
        and _clean_text(row["chat_id"]) is not None
        and (row["thread_id"] is None or _clean_text(row["thread_id"]) is not None)
        and (reason is None or (isinstance(reason, str) and reason in _REASONS))
        and _agrees(row["state"], reason)
    )


def _attempt(row: Any) -> Dict[str, Any]:
    """An attempt as stored. An attempt whose ids, state, chats or times are not what this module writes
    has chats None and reads unknown."""
    chats = _chats(row["chats"])
    attempt_id, request_id, state = row["attempt_id"], row["request_id"], row["state"]
    requested_at = _stored_iso(row["requested_at"])
    finished_at = None if row["finished_at"] is None else _stored_iso(row["finished_at"])
    request_key = request_id if isinstance(request_id, str) and _REQUEST_KEY.fullmatch(request_id) else None
    if (
        _listed_attempt_id(attempt_id) is None or request_key is None or requested_at is None
        or (row["finished_at"] is not None and finished_at is None)
        or not isinstance(state, str) or state not in _CHAT_STATES
    ):
        chats = None
    if chats is not None and not _consistent_attempt(state, row["finished_at"], chats):
        chats = None
    return {
        "attempt_id": _listed_attempt_id(attempt_id),
        "request_id": request_key,
        "requested_at": requested_at,
        "finished_at": finished_at,
        "state": state if chats is not None else "unknown",
        "chats": chats,
        "error": row["error"] if row["error"] in _REASONS else None,
    }


def _consistent_attempt(state: str, finished_at: Any, chats: List[Dict[str, Any]]) -> bool:
    """Whether an attempt's state, finish time and chats agree as this module writes them: in progress
    has no finish time and every chat in progress; a finished attempt has a finish time, no chat in
    progress, and the state of its worst chat outcome."""
    states = [chat["state"] for chat in chats]
    if state == "in_progress":
        return finished_at is None and all(chat_state == "in_progress" for chat_state in states)
    return (
        finished_at is not None and bool(states) and "in_progress" not in states
        and state == min(states, key=_RANK.__getitem__)
    )


def _listed_attempt_id(value: Any) -> Optional[str]:
    """An attempt id as this module writes it (a version 4 UUID in hex), or None."""
    if not isinstance(value, str) or not _ATTEMPT_ID.fullmatch(value):
        return None
    parsed = uuid.UUID(value)
    return value if parsed.version == 4 and parsed.hex == value else None


def _stored_text(text: Any) -> Optional[str]:
    """Saved report text, or None when it is not valid text (it then reads as expired)."""
    return _clean_text(text)


def _stored_attachments(text: Any) -> Optional[List[Any]]:
    """The saved attachment list, or None when it cannot be read (the run is then never re-sent)."""
    raw = _clean_text(text)
    if not raw:
        return None
    try:
        attachments = json.loads(raw)
    except (TypeError, ValueError, RecursionError):
        return None
    if not isinstance(attachments, list) or not all(
        isinstance(entry, dict) and set(entry) == {"path", "is_voice"}
        and _clean_text(entry["path"]) is not None and isinstance(entry["is_voice"], bool)
        for entry in attachments
    ):
        return None
    return attachments


def _stored_moment(moment: Any) -> Optional[float]:
    """A stored time, or None when it is not a finite number."""
    if isinstance(moment, bool) or not isinstance(moment, (int, float)) or not math.isfinite(moment):
        return None
    return moment


def _stored_iso(moment: Any) -> Optional[str]:
    """A stored time as ISO text, or None when it is not a finite number in datetime range."""
    if isinstance(moment, bool) or not isinstance(moment, (int, float)) or not math.isfinite(moment):
        return None
    try:
        return datetime.fromtimestamp(moment, timezone.utc).isoformat()
    except (OverflowError, OSError, ValueError):
        return None


def _chats(text: Any) -> Optional[List[Dict[str, Any]]]:
    """An attempt's chats, or None when any of them is not what this module writes."""
    raw = _clean_text(text)
    if raw is None:
        return None
    try:
        chats = json.loads(raw)
    except (TypeError, ValueError, RecursionError):
        return None
    if not isinstance(chats, list):
        return None
    for chat in chats:
        if not isinstance(chat, dict) or set(chat) != {"position", "state", "reason"}:
            return None
        position, state, reason = chat["position"], chat["state"], chat["reason"]
        if (
            not isinstance(position, int) or isinstance(position, bool)
            or not isinstance(state, str) or state not in _CHAT_STATES
            or (reason is not None and (not isinstance(reason, str) or reason not in _REASONS))
            or not _agrees(state, reason)
        ):
            return None
    return chats


def _agrees(state: Any, reason: Optional[str]) -> bool:
    """Whether a state and its reason can come from this module together: a failure names a reason
    from before the hand-over, and a chat sent or in progress names no reason."""
    if state == "failed":
        return reason in _BEFORE_HANDOVER
    return reason is None or state not in ("delivered", "in_progress")


def load(execution_id: Any) -> Optional[Dict[str, Any]]:
    return load_many([execution_id]).get(str(execution_id))


def history_deliveries(
    rows: Iterable[Optional[Dict[str, Any]]], *, now: Any = None
) -> List[Dict[str, Any]]:
    """The ``delivery`` block of each execution row of the current profile, read in one store call.
    Labels carry platform and route names only: never an id, the text or error text."""
    rows = [row or {} for row in rows]
    if now is None:
        now = _clock()
    elif isinstance(now, datetime):
        now = now.timestamp()
    else:
        now = float(now)
    try:
        records = load_many((row.get("id") for row in rows), bodies=False)
    except Exception:
        logger.warning("Cron delivery records could not be read", exc_info=True)
        records = {}
    routes = None
    deliveries = []
    for row in rows:
        record = records.get(str(row.get("id") or ""))
        if not record or not record["targets"]:
            outcome = row.get("delivery_outcome")
            state = outcome if outcome in ("not_configured", "suppressed") else "not_recorded"
            deliveries.append({"state": state, "targets": [], "resend": _resend("not_recorded")})
            continue
        if routes is None:
            from cron.scheduler_preflight import _primary_profile_routes_for_current_home

            routes = _primary_profile_routes_for_current_home()
        targets = record["targets"]
        deliveries.append({
            "state": min((target["state"] for target in targets), key=_RANK.__getitem__),
            "targets": [
                {"label": label, "state": target["state"], "reason": target["reason"]}
                for label, target in zip(_labels(targets, routes), targets)
            ],
            "resend": _resend(_resend_refusal(row, record, now), record["attempts"]),
        })
    return deliveries


def _resend(reason: Optional[str], attempts: Iterable[Dict[str, Any]] = ()) -> Dict[str, Any]:
    listed = ("attempt_id", "request_id", "requested_at", "finished_at", "state")
    return {
        "eligible": reason is None,
        "reason": reason,
        "attempts": [{key: attempt[key] for key in listed} for attempt in attempts],
    }


def _resend_refusal(row: Dict[str, Any], record: Dict[str, Any], now: float) -> Optional[str]:
    """Why the failed chats of this run may not be re-sent, or None when they may be."""
    if row.get("status") in ("claimed", "running") or any(
        attempt["state"] == "in_progress" for attempt in record["attempts"]
    ):
        return "in_progress"
    if any(attempt["chats"] is None for attempt in record["attempts"]):
        # An attempt that cannot be read may have sent: never send again.
        return "outcome_unknown"
    targets = _latest_targets(record)
    failed = [target for target in targets if target["state"] == "failed"]
    if not failed:
        unknown = any(target["state"] == "unknown" for target in targets)
        return "outcome_unknown" if unknown else "already_delivered"
    if len(record["attempts"]) >= MAX_RESEND_ATTEMPTS:
        return "too_many_attempts"
    if record["attachments"] is None:
        return "attachment_missing"
    created = record["created_at"]
    if (
        not isinstance(created, (int, float)) or isinstance(created, bool) or not math.isfinite(created)
        or created > now + _CLOCK_SKEW_SECONDS
        or now - created >= RESEND_WINDOW_SECONDS or any(t["text"] is None for t in failed)
    ):
        return "output_expired"
    return None


def _latest_targets(record: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The run's targets as its re-send attempts left them, the latest one last. An attempt changes
    only a target the run itself recorded as failed and that no attempt has moved on from since: a
    delivered, unknown or in-progress outcome is final."""
    recorded = record["targets"]
    targets = [dict(target) for target in recorded]
    for attempt in record["attempts"]:
        for chat in attempt["chats"] or ():
            position = chat["position"]
            if (
                0 <= position < len(targets) and recorded[position]["state"] == "failed"
                and targets[position]["state"] == "failed"
            ):
                targets[position].update(state=chat["state"], reason=chat["reason"])
    return targets


def _names_id(name: str, value: Any) -> bool:
    """Whether a route name shows an id, also written without its sign or separators."""
    text = str(value)
    digits = re.sub(r"\D", "", text)
    return text in name or (len(digits) >= 5 and digits in re.sub(r"\D", "", name))


def _labels(targets: List[Dict[str, Any]], routes: list) -> List[str]:
    """Platform display name plus the matching enabled route's name, never an id; repeats numbered."""
    from cron.scheduler_preflight import SharedRouteAdapters
    from hermes_cli.platforms import platform_label

    labels = []
    for target in targets:
        key = target["platform"]
        if key is None:
            labels.append("Unknown")
            continue
        label = re.sub(r"^\W+", "", platform_label(key, default="")).strip() or key.replace("_", " ").title()
        chat = {"chat_id": target["chat_id"], "thread_id": target["thread_id"]}
        for route in routes:
            if SharedRouteAdapters({key: True}, [route]).get(key, chat) is None:
                continue
            name = str(getattr(route, "name", "") or "").strip()
            ids = (target["chat_id"], target["thread_id"], route.chat_id, route.thread_id, route.guild_id)
            if name and not any(_names_id(name, value) for value in ids if value):
                label = f"{label} ({name})"
            break
        labels.append(label)
    seen: Dict[str, int] = {}
    numbered = []
    for label in labels:
        seen[label] = seen.get(label, 0) + 1
        numbered.append(label if seen[label] == 1 else f"{label} {seen[label]}")
    return numbered


# --- re-send attempts ----------------------------------------------------------------------------

def claim_resend(row: Optional[Dict[str, Any]], request_id: Any) -> Dict[str, Any]:
    """Claim the re-send of an execution row's failed chats. Only when the re-send view calls the run
    eligible, one compare-and-set write adds an attempt whose ``chats`` are those positions of
    ``load(...)["targets"]``, each ``in_progress``. A request id this run already had returns its
    first attempt and claims nothing. Returns ``{"claimed", "reason", "attempt"}``, where ``reason``
    is the view's refusal when nothing was claimed."""
    request_id = str(request_id or "")
    if not request_id or len(request_id) > MAX_REQUEST_ID_CHARS:
        raise ValueError(f"a re-send claim needs a request id of 1 to {MAX_REQUEST_ID_CHARS} characters")
    # Only a digest is kept, compared and returned: a caller may put a chat id or other text in the id.
    request_key = hashlib.sha256(request_id.encode("utf-8")).hexdigest()
    row = row or {}
    execution_id = str(row.get("id") or "")
    path = _path()
    if not execution_id or not path.exists():
        return {"claimed": False, "reason": "not_recorded", "attempt": None}
    now = _clock()
    _platform_keys()  # imported before the write lock is taken, never while holding it
    with _transaction(path) as conn:
        # Hold the write lock from the check to the insert, against other processes too.
        conn.execute("BEGIN IMMEDIATE")
        # This one run's texts are read in full, so text that cannot be read refuses the claim.
        record = _load_unlocked(conn, [execution_id], True).get(execution_id)
        if not record or not record["targets"]:
            return {"claimed": False, "reason": "not_recorded", "attempt": None}
        for attempt in record["attempts"]:
            if attempt["request_id"] == request_key:
                return {"claimed": False, "reason": None, "attempt": _without_error(attempt)}
        reason = _resend_refusal(row, record, now)
        if reason is not None:
            return {"claimed": False, "reason": reason, "attempt": None}
        chats = [
            {"position": position, "state": "in_progress", "reason": None}
            for position, target in enumerate(_latest_targets(record)) if target["state"] == "failed"
        ]
        attempt_id = uuid.uuid4().hex
        conn.execute(
            "INSERT INTO attempts (attempt_id, execution_id, request_id, requested_at, state, chats) "
            "VALUES (?, ?, ?, ?, 'in_progress', ?)",
            (attempt_id, execution_id, request_key, now, json.dumps(chats)),
        )
        attempt = _attempt(
            conn.execute("SELECT * FROM attempts WHERE attempt_id=?", (attempt_id,)).fetchone()
        )
    return {"claimed": True, "reason": None, "attempt": _without_error(attempt)}


def _without_error(attempt: Dict[str, Any]) -> Dict[str, Any]:
    """A claim's answer never carries an attempt's error."""
    return {key: value for key, value in attempt.items() if key != "error"}


def finish_resend(attempt_id: Any, results: Iterable[Dict[str, Any]], *, error: Any = None) -> bool:
    """Record how an attempt still in progress ended: each chat's ``state`` and ``reason`` from
    ``results`` (``{"position", "state", "reason"}``), the finish time and ``error`` when it is a
    reason code. Free error text is never stored: delivery errors name the chat. A chat without a
    result reads ``unknown``/``interrupted``, a state that is not an outcome reads ``unknown``, and a
    reason that is not a code is dropped; a failure that names no reason from before the hand-over
    reads ``unknown``, and so does a chat given two different results. A result without a plain int
    position is ignored. An attempt whose chats cannot be read ends ``unknown``.
    False, writing nothing, when the attempt is not in progress."""
    given: Dict[int, Dict[str, Any]] = {}
    for result in results:
        position = result.get("position") if isinstance(result, dict) else None
        if isinstance(position, int) and not isinstance(position, bool):
            # Two different results for one chat say nothing certain about it.
            given[position] = result if given.get(position, result) == result else {"state": "unknown"}
    safe_error = error if isinstance(error, str) and error in _REASONS else None
    path = _path()
    if not path.exists():
        return False
    with _transaction(path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT chats FROM attempts WHERE attempt_id=? AND state='in_progress'", (str(attempt_id),)
        ).fetchone()
        if row is None:
            return False
        stored = _chats(row["chats"])
        if stored is None:
            cur = conn.execute(
                "UPDATE attempts SET state='unknown', finished_at=? WHERE attempt_id=? AND state='in_progress'",
                (_clock(), str(attempt_id)),
            )
            return cur.rowcount == 1
        chats = [dict(chat, **_chat_result(given.get(chat["position"]))) for chat in stored]
        state = min((chat["state"] for chat in chats), key=_RANK.__getitem__, default="unknown")
        cur = conn.execute(
            "UPDATE attempts SET state=?, finished_at=?, chats=?, error=? "
            "WHERE attempt_id=? AND state='in_progress'",
            (state, _clock(), json.dumps(chats), safe_error, str(attempt_id)),
        )
    return cur.rowcount == 1


def _chat_result(result: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if result is None:
        return {"state": "unknown", "reason": "interrupted"}
    state = result.get("state")
    if not isinstance(state, str) or state not in _RANK:
        return {"state": "unknown", "reason": None}
    reason = result.get("reason")
    reason = reason if state != "delivered" and isinstance(reason, str) and reason in _REASONS else None
    # A failure that names no refusal from before the hand-over may have sent: it is kept unknown.
    return {"state": state if _agrees(state, reason) else "unknown", "reason": reason}


def fence_resends() -> int:
    """Start-up fence, to run before any re-send can be claimed: an attempt still in progress was cut
    off mid-send, so it and each of its chats read ``unknown`` (``interrupted``) and its run is never
    re-sent. Returns how many attempts were fenced."""
    path = _path()
    if not path.exists():
        return 0
    now = _clock()
    fenced = 0
    with _transaction(path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        # By rowid: an id that is not valid text reads back changed and would match no row.
        rows = conn.execute("SELECT rowid, chats FROM attempts WHERE state='in_progress'").fetchall()
        for row in rows:
            stored = _chats(row["chats"])
            if stored is None:
                # Unreadable chats stay as they are; the attempt reads unknown and blocks the run.
                fenced += conn.execute(
                    "UPDATE attempts SET state='unknown', finished_at=? WHERE rowid=? AND state='in_progress'",
                    (now, row["rowid"]),
                ).rowcount
                continue
            chats = [dict(chat, state="unknown", reason="interrupted") for chat in stored]
            fenced += conn.execute(
                "UPDATE attempts SET state='unknown', finished_at=?, chats=? "
                "WHERE rowid=? AND state='in_progress'",
                (now, json.dumps(chats), row["rowid"]),
            ).rowcount
    return fenced
