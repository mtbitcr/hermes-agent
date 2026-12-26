"""Owner-workspace mutation kernel.

The single deep in-process boundary behind the API-server-only
``owner_workspace`` toolset (``owner_workspace_bootstrap``, ``owner_task_graph_commit``,
``owner_task_move``, ``owner_task_comment`` — see ``tools/owner_workspace_tools.py``). All four
tools are thin wrappers that resolve trusted identity + validate shape, then
call into this module.

Security contract enforced HERE (not at the tool layer):

* **Trusted context only.** ``OwnerContext`` (actor/profile/session) is
  derived from request-bound state (``resolve_owner_context``) — never from
  a tool-call argument. A multiplexed ``/p/<profile>/`` request binds ITS OWN
  profile because ``get_active_profile_name()`` resolves through
  ``get_hermes_home()``, which the API server's profile-prefix middleware
  scopes per request via a contextvar.
* **Idempotency + canonical digest.** Every mutation requires an
  ``idempotency_key``. A durable receipt, scoped to the trusted
  actor/profile boundary (not the transient session) in ``projects.db``,
  records a canonical digest of the request payload. Exact replay (same
  key + same digest) returns the ORIGINAL serialized result. Reusing a key
  with a different payload fails closed with zero domain changes.
* **Exactly-once concurrent claim.** Concurrent callers with the same key
  race to INSERT the receipt row inside one ``write_txn`` (SQLite's
  BEGIN IMMEDIATE serializes writers). The loser sees the winner's row and
  waits (bounded poll) for it to reach a terminal state rather than
  requesting its own confirmation or creating its own objects. A receipt
  whose claim lock has expired (crashed claimer) is adopted under a freshly
  minted ``lock_token``, rolling forward via deterministic identities
  (:func:`_derive_id`) — re-verifying/deriving each object before reuse,
  never a blind re-create.
* **Enforced lease ownership — fenced, not check-then-act.** ``lock_token``
  is not just written at claim time — every progress write
  (:func:`_update_progress`), every durable domain mutation, and
  finalization (:func:`_finalize_receipt`) are predicated on the CURRENT
  claimant's token still owning the row. Because the receipt lives in
  ``projects.db`` while the domain mutation may land in ``kanban.db`` or
  ``board.json``, a bare "validate, then separately mutate" would leave a
  window between the two where the lease could be stolen. Every domain
  mutation therefore runs inside a ``with write_txn(pconn):`` fence that
  ALSO contains the immediately-preceding :func:`_assert_owns_lease` call:
  the fence's ``BEGIN IMMEDIATE`` takes ``projects.db``'s write lock before
  the lease is even read, and holds it until the mutation (and, for
  same-database Project-table writes, the write itself) is done — so a
  competing claimant's own adoption (which also needs that write lock, via
  the same :func:`write_txn`) cannot interleave. Either the fenced mutation
  runs to completion first (the competitor blocks until it commits, then
  sees a terminal/foreign row and cannot adopt), or the competitor's
  adoption commits first (in which case this fence's own
  :func:`_assert_owns_lease` — executed after acquiring the same lock —
  observes the new token and fails closed with ``lease_lost`` before
  touching domain state). Once an expired lease is adopted with a new
  token, the old claimant's stale token can no longer match — it fails
  closed (``lease_lost``) instead of mutating domain state, overwriting
  progress, or finalizing on the new claimant's behalf.
* **Cross-profile board ownership.** Receipts and Project rows are
  profile-local (``projects.db``), but kanban boards are shared across
  profiles by design. The receipt lease therefore cannot order two
  same-name bootstraps started from different profiles, so the whole
  ownership check/create/bind decision is additionally held under
  :func:`_global_board_guard` — an OS-level (``fcntl.flock`` /
  ``msvcrt.locking``) exclusive lock whose identity is the canonical global
  board namespace, revalidated inside the critical section and failing
  closed if the guard cannot be created or acquired.
* **Exact-operation confirmation.** Every mutation calls
  ``tools.approval.request_exact_operation_approval`` — payload-, actor-,
  profile-, session-, expiry-, and operation-bound, "once"/"deny" only.
"""

from __future__ import annotations

import atexit
import threading
import contextlib
import contextvars
import hashlib
import json
import math
import os
import re
import secrets
import select
import sqlite3
import stat
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from hermes_cli import kanban_db, owner_questions, owner_retry_route, projects_db
from hermes_cli.kanban_risk_tier import (
    highest_risk_tier,
    parse_risk_tier,
    pinned_reasoning_effort,
    recovered_root_risk_tier,
)
from hermes_cli.owner_design_choices import decision_design_options, recent_design_choices
from hermes_cli.owner_named_inputs import (
    decision_missing_inputs,
    declare_named_inputs,
    parse_named_inputs,
)
from hermes_cli.owner_text import check_owner_text, claude_designs
from hermes_cli.sqlite_util import write_txn
from plugins.dashboard_auth.raphael_workspace.model_policy import (
    configured_assignment_for,
    normalize_execution_tier,
    resolve_task_assignment,
    validate_runtime_assignment as validate_raphael_model_assignment,
)

# fcntl is Unix-only; on Windows msvcrt provides the equivalent kernel file
# lock. Both are stdlib and both are enforced by the OS across processes —
# unlike the receipt lease, which only serializes claimants that share one
# projects.db. Absence of BOTH is fatal for the board guard (see
# :func:`_global_board_guard`), never a degraded no-op.
msvcrt = None
try:
    import fcntl
except ImportError:  # pragma: no cover - platform-specific fallback
    fcntl = None
    try:
        import msvcrt
    except ImportError:
        pass

_LOCK_TTL_SECONDS = 30
_POLL_INTERVAL_SECONDS = 0.02
_POLL_MAX_SECONDS = 8.0

_RECEIPTS_SCHEMA = """
CREATE TABLE IF NOT EXISTS owner_workspace_receipts (
    actor            TEXT NOT NULL,
    profile          TEXT NOT NULL,
    idempotency_key  TEXT NOT NULL,
    operation        TEXT NOT NULL,
    request_digest   TEXT NOT NULL,
    status           TEXT NOT NULL,
    lock_token       TEXT,
    lock_expires     INTEGER,
    project_id       TEXT,
    board_slug       TEXT,
    task_id          TEXT,
    result_json      TEXT,
    authority_digest TEXT,
    terminal_generation INTEGER NOT NULL DEFAULT 0,
    created_at       INTEGER NOT NULL,
    updated_at       INTEGER NOT NULL,
    PRIMARY KEY (actor, profile, idempotency_key)
)
"""


# Profiles that only read the Project: the planner shapes the plan and the
# verifier IS the independent-review lane, so neither can be work awaiting a
# review. Mirrored by the owner workspace's proposal parser and by the API
# server's proposal authority.
REVIEW_REQUIREMENT_REFUSED_ASSIGNEES = frozenset({"raphael-planner", "raphael-verifier"})


class OwnerWorkspaceError(Exception):
    """A validation/conflict/recovery failure the tool layer renders as an error."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class OwnerProposalAuthority:
    actor: str
    profile: str
    session: str
    conversation: str
    response_id: str
    operation: str
    idempotency_key: str
    payload_digest: str


_owner_proposal_authority: contextvars.ContextVar[Optional[OwnerProposalAuthority]] = (
    contextvars.ContextVar("owner_proposal_authority", default=None)
)


def set_owner_proposal_authority(
    authority: Optional[OwnerProposalAuthority],
) -> contextvars.Token:
    return _owner_proposal_authority.set(authority)


def reset_owner_proposal_authority(token: contextvars.Token) -> None:
    _owner_proposal_authority.reset(token)


@dataclass(frozen=True)
class OwnerContext:
    actor: str
    profile: str
    session: str
    authority: Optional[OwnerProposalAuthority] = None


def resolve_owner_context() -> OwnerContext:
    """Derive the trusted actor/profile/session identity for the current call.

    Never accepts these from tool-call arguments — see module docstring.
    """
    from hermes_cli.profiles import get_active_profile_name
    from tools.approval import get_current_session_key

    profile = get_active_profile_name()
    session = get_current_session_key(default="")
    authority = _owner_proposal_authority.get()
    if authority is not None and (
        authority.actor != profile
        or authority.profile != profile
        or authority.session != session
    ):
        authority = None
    return OwnerContext(
        actor=profile,
        profile=profile,
        session=session,
        authority=authority,
    )


def _ensure_schema(conn: sqlite3.Connection) -> None:
    # Schema detection and ALTER must share one write fence. Otherwise two
    # first-use callers can both observe a missing column and one loses the
    # race with "duplicate column name".
    with write_txn(conn):
        conn.execute(_RECEIPTS_SCHEMA)
        columns = {
            str(row[1]) for row in conn.execute(
                "PRAGMA table_info(owner_workspace_receipts)"
            )
        }
        if "terminal_generation" not in columns:
            conn.execute(
                "ALTER TABLE owner_workspace_receipts "
                "ADD COLUMN terminal_generation INTEGER NOT NULL DEFAULT 0"
            )
            # Existing terminal lifecycle receipts already represent completed
            # authority generations. Preserve that fact across the migration;
            # the exact ordinal is irrelevant because readers expose only the
            # monotonic count of distinct terminal receipts.
            conn.execute(
                "UPDATE owner_workspace_receipts SET terminal_generation = 1 "
                "WHERE operation = 'owner_project_lifecycle' "
                "AND status IN ('committed', 'denied')"
            )
        if "authority_digest" not in columns:
            conn.execute(
                "ALTER TABLE owner_workspace_receipts ADD COLUMN authority_digest TEXT"
            )


def _now() -> int:
    return int(time.time())


def _receipt_lease_seconds() -> int:
    """Keep a mutation claim alive for the complete configured approval wait."""
    try:
        from tools.approval import _get_approval_timeout

        approval_timeout = int(_get_approval_timeout())
    except (ImportError, TypeError, ValueError):
        approval_timeout = 300
    return max(_LOCK_TTL_SECONDS, approval_timeout + 60)


def _digest(payload: dict) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def canonical_owner_retry_payload(
    *,
    idempotency_key: Any,
    project_id: Any,
    task_id: Any,
    reason: Any,
    route_token: str | None = None,
) -> dict:
    """The ONE canonical form of a retry payload, for BOTH sides of the digest.

    The gateway validates and forwards a retry run's closed payload
    (``{"idempotency_key", "project_id", "task_id", "reason"}``, semantically
    trimmed) and hashes exactly that to mint the run's ``payload_digest``; the
    kernel has to hash the byte-identical dict or the authority binding is
    unverifiable — which is what made the retry kernel reachable with no
    authority at all. So the canonical form is stated once, here, and both the
    authority digest and the shape check read it from this function rather than
    each rebuilding a form that can drift.

    Deliberately trimming only. The kernel's own bounding/owner-visible
    derivation of ``reason`` (see :func:`retry_task`) is what the confirmation
    prompt, the stored event and the receipt bind to — a DIFFERENT question
    from which exact request the owner's run authorized, and folding it in here
    would make the authority digest unreproducible by the run that minted it.
    """
    payload = {
        "idempotency_key": _require_str(idempotency_key, "idempotency_key"),
        "project_id": str(project_id).strip() if project_id is not None else "",
        "task_id": str(task_id).strip() if task_id is not None else "",
        "reason": str(reason).strip() if reason is not None else "",
    }
    if route_token is not None:
        if not isinstance(route_token, str) or re.fullmatch(r"[0-9a-f]{64}", route_token) is None:
            raise OwnerWorkspaceError("invalid_argument", "invalid retry route token")
        payload["route_token"] = route_token
    return payload


def _require_owner_run_authority(
    ctx: OwnerContext,
    *,
    operation: str,
    idempotency_key: str,
    payload: dict,
) -> None:
    authority = ctx.authority
    if (
        authority is None
        or authority.actor != ctx.actor
        or authority.profile != ctx.profile
        or authority.session != ctx.session
        or authority.operation != operation
        or authority.idempotency_key != idempotency_key
        or authority.payload_digest != _digest(payload)
    ):
        raise OwnerWorkspaceError(
            "owner_run_authority_required",
            "this mutation is not bound to the authenticated owner run",
        )


def _require_str(value: Any, field: str) -> str:
    s = str(value).strip() if value is not None else ""
    if not s:
        raise OwnerWorkspaceError("invalid_argument", f"{field} is required")
    return s


def _get_receipt(conn: sqlite3.Connection, ctx: OwnerContext, key: str) -> Optional[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM owner_workspace_receipts "
        "WHERE actor = ? AND profile = ? AND idempotency_key = ?",
        (ctx.actor, ctx.profile, key),
    ).fetchone()


# The identifier each committed receipt's own operation MUST record. A
# committed receipt is durable authority: the operations that create a Project
# always write its id, so a committed row of one of those operations without a
# usable ``project_id`` is unreadable authority, never "this receipt owns no
# Project". Operations absent from this map are still required to record
# ``ok: True`` — that is the fact "committed" means.
_OWNER_RECEIPT_REQUIRED_IDENTIFIERS: dict[str, tuple[str, ...]] = {
    "owner_workspace_bootstrap": ("project_id",),
    "owner_task_graph_commit": ("project_id",),
}


class OwnerReceiptUnreadable(Exception):
    """One committed receipt could not be read as the authority it claims to be.

    Deliberately its own type rather than a ``None``/``False`` return: every
    caller that reads committed receipts is answering a question about
    authority, and "the authority is unreadable" is a third answer alongside
    "absent" and "present". Collapsing it into either of the other two is what
    turned an unreadable Project record into an authoritative empty Project
    list, an unreadable ownership row into a 404, and an unreadable native
    receipt into "the mutation did not commit" — which puts an external effect
    back on the retry path.
    """


def decode_committed_owner_receipt(result_json: Any, operation: str) -> dict:
    """Strictly decode ONE committed receipt's result, or fail closed.

    The single validator every committed-receipt reader uses — the Project
    projection, the Project ownership check, and native crash recovery — so
    "which receipts are believable" is one rule rather than three that drift.
    Raises :class:`OwnerReceiptUnreadable` for anything that is not a JSON
    object recording ``ok: True`` plus the non-empty identifiers this exact
    operation must carry.
    """
    if not isinstance(result_json, str) or not result_json:
        raise OwnerReceiptUnreadable("a committed receipt has no readable result")
    try:
        result = json.loads(result_json)
    except (TypeError, ValueError) as exc:
        raise OwnerReceiptUnreadable(
            "a committed receipt could not be read"
        ) from exc
    if not isinstance(result, dict) or result.get("ok") is not True:
        raise OwnerReceiptUnreadable("a committed receipt does not record success")
    for field in _OWNER_RECEIPT_REQUIRED_IDENTIFIERS.get(operation, ()):
        value = result.get(field)
        if not isinstance(value, str) or not value.strip():
            raise OwnerReceiptUnreadable(
                f"a committed {operation} receipt records no usable {field}"
            )
    return result


def _receipt_authority_digest(
    ctx: OwnerContext, key: str, operation: str,
) -> Optional[str]:
    """Return the exact run authority bound to this native mutation."""
    authority = ctx.authority
    if (
        authority is not None
        and authority.actor == ctx.actor
        and authority.profile == ctx.profile
        and authority.session == ctx.session
        and authority.idempotency_key == key
        and authority.operation == operation
        and re.fullmatch(r"[a-f0-9]{64}", authority.payload_digest) is not None
    ):
        return authority.payload_digest
    return None


def _terminal_replay(
    conn: sqlite3.Connection,
    ctx: OwnerContext,
    key: str,
    operation: str,
    digest: str,
) -> Optional[dict]:
    """Return one exact durable terminal result before touching live state."""
    row = _get_receipt(conn, ctx, key)
    if row is None:
        return None
    if row["request_digest"] != digest or row["operation"] != operation:
        raise OwnerWorkspaceError(
            "idempotency_key_conflict",
            f"idempotency_key {key!r} was already used for a different request",
        )
    if row["status"] not in {"committed", "denied"}:
        return None
    if _is_retryable_confirmation_timeout(row):
        return None
    try:
        result = json.loads(row["result_json"])
    except (TypeError, ValueError) as exc:
        raise OwnerWorkspaceError(
            "receipt_invalid", "the durable terminal receipt is unreadable",
        ) from exc
    if not isinstance(result, dict):
        raise OwnerWorkspaceError(
            "receipt_invalid", "the durable terminal receipt is unreadable",
        )
    return result


def read_committed_owner_run_receipt(
    *, profile: str, idempotency_key: str, operation: str, authority_digest: str,
) -> Optional[dict]:
    """Recover one successful native receipt after a gateway crash.

    The gateway may die after the native database commits but before its own
    run terminal is stored. Recovery is allowed only when the trusted profile,
    idempotency key, operation, and authority digest all match the receipt
    written by that exact run.

    Three distinct answers, never two. ``None`` means this exact run committed
    NOTHING — the only state in which its work may be reported failed and its
    proposal released. A dict is the exact committed receipt. Anything else —
    more than one matching committed row, or a row whose result cannot be read
    as a successful receipt — raises :class:`OwnerReceiptUnreadable`, because
    it is uncertainty about an EXTERNAL effect: answering "absent" there put a
    committed change back on the retry path and let a completed change be
    reported to the owner as failed.
    """
    if (
        not isinstance(profile, str)
        or not profile.strip()
        or not isinstance(idempotency_key, str)
        or not idempotency_key
        or not isinstance(operation, str)
        or not operation
        or re.fullmatch(r"[a-f0-9]{64}", authority_digest) is None
    ):
        return None
    conn = projects_db.connect()
    try:
        _ensure_schema(conn)
        rows = conn.execute(
            "SELECT result_json FROM owner_workspace_receipts "
            "WHERE actor = ? AND profile = ? AND idempotency_key = ? "
            "AND operation = ? AND authority_digest = ? AND status = 'committed' "
            "LIMIT 2",
            (
                profile.strip(), profile.strip(), idempotency_key,
                operation, authority_digest,
            ),
        ).fetchall()
        if not rows:
            return None
        if len(rows) != 1:
            raise OwnerReceiptUnreadable(
                "more than one committed receipt claims this exact native run"
            )
        return decode_committed_owner_receipt(rows[0]["result_json"], operation)
    finally:
        conn.close()


def committed_owner_receipt_for_proposal(
    *, operation: str, idempotency_key: str | None, authority_digest: str | None,
) -> bool:
    """Whether one proposal's change is applied in the native receipts store.

    True when a ``committed`` receipt for ``operation`` carries that
    ``idempotency_key`` or that ``authority_digest`` and its stored result
    records success. The native commit lands before the conversation store
    records the run's completion, so a restart between the two leaves a
    released claim whose change was applied; this is the read that tells the
    two apart.

    The result decides, not the status: the native plan path commits its
    refusals too, and a result recording ``ok`` exactly false (the zero-change
    ``conflict``) applied nothing. Every matching receipt is read. One whose
    result is neither a refusal nor a success as
    :func:`decode_committed_owner_receipt` reads it raises
    :class:`OwnerReceiptUnreadable`, whatever the others record; otherwise one
    success is enough, since a refusal of one attempt never undoes a change
    another attempt committed.

    Read-only: the canonical owner-executor store (see
    :func:`owner_executor_home`) is opened ``mode=ro``; no store is created and
    no schema or row is written. No store at all provably holds no receipt. A
    store that cannot be read raises :class:`OwnerReceiptUnreadable`:
    uncertainty never reads as "applied" or as "not applied".
    """
    try:
        with _owner_executor_scope():
            path = projects_db.projects_db_path()
        path.stat()
        conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    except FileNotFoundError:
        return False
    except (OSError, sqlite3.Error) as exc:
        raise OwnerReceiptUnreadable(
            "the owner receipts store could not be read"
        ) from exc
    try:
        if conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' "
            "AND name = 'owner_workspace_receipts'"
        ).fetchone() is None:
            return False
        rows = conn.execute(
            "SELECT result_json FROM owner_workspace_receipts "
            "WHERE status = 'committed' AND operation = ? "
            "AND (idempotency_key = ? OR authority_digest = ?)",
            (operation, idempotency_key, authority_digest),
        ).fetchall()
    except sqlite3.Error as exc:
        raise OwnerReceiptUnreadable(
            "the owner receipts store could not be read"
        ) from exc
    finally:
        conn.close()
    applied = False
    for (result_json,) in rows:
        try:
            result = json.loads(result_json)
        except (TypeError, ValueError):
            result = None
        if isinstance(result, dict) and result.get("ok") is False:
            continue
        decode_committed_owner_receipt(result_json, operation)
        applied = True
    return applied


def committed_owner_receipts_for_proposals(
    items: list[tuple[str, str | None, str | None]],
) -> set[int]:
    """Which of several proposals' changes are applied, in ONE read.

    Each item is ``(operation, idempotency_key, authority_digest)`` and is
    answered exactly as :func:`committed_owner_receipt_for_proposal` answers
    it: the same store opened ``mode=ro``, the same matching receipts, the
    same rule for refusals and successes. Returns the indexes of the applied
    items. One connection and one query serve every item, so a history with
    many earlier proposals costs one read, not one per proposal. A store or a
    matching receipt that cannot be read raises
    :class:`OwnerReceiptUnreadable` for the whole read, as its sibling does.
    """
    operations = sorted({item[0] for item in items if item[0] is not None})
    keys = sorted({item[1] for item in items if item[1] is not None})
    digests = sorted({item[2] for item in items if item[2] is not None})
    try:
        with _owner_executor_scope():
            path = projects_db.projects_db_path()
        path.stat()
        conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    except FileNotFoundError:
        return set()
    except (OSError, sqlite3.Error) as exc:
        raise OwnerReceiptUnreadable(
            "the owner receipts store could not be read"
        ) from exc
    try:
        if conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' "
            "AND name = 'owner_workspace_receipts'"
        ).fetchone() is None:
            return set()
        rows = conn.execute(
            "SELECT operation, idempotency_key, authority_digest, result_json "
            "FROM owner_workspace_receipts WHERE status = 'committed' "
            f"AND operation IN ({', '.join('?' * len(operations))}) "
            f"AND (idempotency_key IN ({', '.join('?' * len(keys))}) "
            f"OR authority_digest IN ({', '.join('?' * len(digests))}))",
            (*operations, *keys, *digests),
        ).fetchall()
    except sqlite3.Error as exc:
        raise OwnerReceiptUnreadable(
            "the owner receipts store could not be read"
        ) from exc
    finally:
        conn.close()
    applied: set[int] = set()
    for operation, key, digest, result_json in rows:
        # Only the receipts the single check would read for an item count.
        matched = {
            index
            for index, (item_operation, item_key, item_digest) in enumerate(items)
            if item_operation == operation
            and (
                (item_key is not None and item_key == key)
                or (item_digest is not None and item_digest == digest)
            )
        }
        if not matched:
            continue
        try:
            result = json.loads(result_json)
        except (TypeError, ValueError):
            result = None
        if isinstance(result, dict) and result.get("ok") is False:
            continue
        decode_committed_owner_receipt(result_json, operation)
        applied |= matched
    return applied


def _is_retryable_confirmation_timeout(row: sqlite3.Row) -> bool:
    """Return whether a terminal receipt records silence, not an owner denial."""
    if row["status"] != "denied" or not row["result_json"]:
        return False
    try:
        result = json.loads(row["result_json"])
    except (TypeError, ValueError):
        return False
    return (
        isinstance(result, dict)
        and result.get("ok") is False
        and result.get("error") == "confirmation_denied"
        and result.get("reason") == "timeout"
    )


def _claim_or_wait(
    conn: sqlite3.Connection, ctx: OwnerContext, key: str, operation: str, digest: str,
) -> tuple:
    """One short write_txn: claim a fresh key, adopt a dead claim, report a
    live claim to wait on, or report a terminal receipt to replay.

    Returns ``(state, row, token)`` where ``state`` is one of ``"own"``
    (caller now holds the lock, identified by ``token``; ``row`` is ``None``
    for a fresh claim or the prior in-progress row's recorded progress for an
    adopted one), ``"wait"`` (a live claim exists elsewhere; ``row`` is that
    row, ``token`` is ``None``), or ``"terminal"`` (``row`` already carries a
    committed/denied ``result_json``, ``token`` is ``None``).

    ``token`` is the freshly minted lock the caller now owns — every
    subsequent progress write, domain mutation, and finalization for this
    call MUST be predicated on it (see :func:`_assert_owns_lease`,
    :func:`_update_progress`, :func:`_finalize_receipt`). Adopting a dead
    claim always mints a NEW token here, so the crashed/stalled prior
    claimant's own (now stale) token can never again match this row.
    """
    token = secrets.token_hex(16)
    now = _now()
    authority_digest = _receipt_authority_digest(ctx, key, operation)
    with write_txn(conn):
        row = _get_receipt(conn, ctx, key)
        if row is None:
            conn.execute(
                "INSERT INTO owner_workspace_receipts "
                "(actor, profile, idempotency_key, operation, request_digest, status, "
                " lock_token, lock_expires, authority_digest, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, 'in_progress', ?, ?, ?, ?, ?)",
                (
                    ctx.actor, ctx.profile, key, operation, digest, token,
                    now + _receipt_lease_seconds(), authority_digest, now, now,
                ),
            )
            return ("own", None, token)
        if row["request_digest"] != digest:
            raise OwnerWorkspaceError(
                "idempotency_key_conflict",
                f"idempotency_key {key!r} was already used with a different request payload",
            )
        if row["operation"] != operation:
            raise OwnerWorkspaceError(
                "idempotency_key_conflict",
                f"idempotency_key {key!r} is already in use for a different operation",
            )
        if _is_retryable_confirmation_timeout(row):
            conn.execute(
                "UPDATE owner_workspace_receipts SET status = 'in_progress', "
                "lock_token = ?, lock_expires = ?, project_id = NULL, "
                "board_slug = NULL, task_id = NULL, result_json = NULL, "
                "terminal_generation = 0, authority_digest = ?, updated_at = ? "
                "WHERE actor = ? AND profile = ? AND idempotency_key = ? AND status = 'denied'",
                (
                    token, now + _receipt_lease_seconds(), authority_digest, now,
                    ctx.actor, ctx.profile, key,
                ),
            )
            return ("own", None, token)
        if row["status"] in ("committed", "denied"):
            return ("terminal", row, None)
        # status == "in_progress": a live claim blocks us; a dead one (lock
        # expired — the prior claimer crashed) is ours to adopt and roll
        # forward from its recorded progress.
        if row["lock_expires"] is not None and now < row["lock_expires"]:
            return ("wait", row, None)
        conn.execute(
            "UPDATE owner_workspace_receipts SET lock_token = ?, lock_expires = ?, "
            "authority_digest = COALESCE(authority_digest, ?), updated_at = ? "
            "WHERE actor = ? AND profile = ? AND idempotency_key = ?",
            (
                token, now + _receipt_lease_seconds(), authority_digest, now,
                ctx.actor, ctx.profile, key,
            ),
        )
        return ("own", row, token)


def _acquire_or_replay(
    conn: sqlite3.Connection, ctx: OwnerContext, key: str, operation: str, digest: str,
) -> tuple:
    """Bounded poll around :func:`_claim_or_wait` for the concurrent-caller case."""
    deadline = time.monotonic() + _POLL_MAX_SECONDS
    while True:
        state, row, token = _claim_or_wait(conn, ctx, key, operation, digest)
        if state != "wait":
            return (state, row, token)
        if time.monotonic() >= deadline:
            raise OwnerWorkspaceError(
                "in_progress_timeout",
                f"idempotency_key {key!r} is still being processed by another call",
            )
        time.sleep(_POLL_INTERVAL_SECONDS)


def _assert_owns_lease(conn: sqlite3.Connection, ctx: OwnerContext, key: str, token: str) -> None:
    """Re-read the receipt row and fail closed unless *token* still owns it.

    MUST be called from inside the SAME ``with write_txn(conn):`` fence that
    performs the domain mutation it guards (Project/board/Task creation, the
    CAS status move, readiness recompute, the comment insert) — never as a
    standalone check followed by a separately-committed mutation. Called on
    its own, this is just a point-in-time SELECT: a concurrent adopter could
    commit a new token in the gap between the read and the mutation it was
    meant to guard. Called inside the fence, the ``BEGIN IMMEDIATE`` already
    holds ``projects.db``'s write lock before this SELECT runs, so no
    adoption (which needs that same lock) can land until the fence's
    ``with`` block exits — closing exactly that gap. The receipts row is the
    ONLY place lease ownership is recorded, so this is what actually stops a
    claimant whose lease already expired and was adopted by someone else (a
    new token minted in :func:`_claim_or_wait`) from mutating domain state
    after the fact, even though the domain tables themselves (projects.db
    Project rows, kanban.db tasks) carry no lock_token of their own.
    """
    row = _get_receipt(conn, ctx, key)
    if row is None or row["status"] != "in_progress" or row["lock_token"] != token:
        raise OwnerWorkspaceError(
            "lease_lost",
            f"idempotency_key {key!r}'s claim lease was lost (expired and adopted by "
            "another caller); refusing to mutate domain state",
        )


def _update_progress(
    conn: sqlite3.Connection, ctx: OwnerContext, key: str, token: str, **fields: Any,
) -> None:
    if not fields:
        return
    sets = ", ".join(f"{k} = ?" for k in fields) + ", updated_at = ?"
    params = list(fields.values()) + [_now(), ctx.actor, ctx.profile, key, token]
    with write_txn(conn):
        cur = conn.execute(
            f"UPDATE owner_workspace_receipts SET {sets} "
            "WHERE actor = ? AND profile = ? AND idempotency_key = ? AND lock_token = ?",
            params,
        )
        if cur.rowcount != 1:
            raise OwnerWorkspaceError(
                "lease_lost",
                f"idempotency_key {key!r}'s claim lease was lost while writing progress; "
                "refusing to overwrite another claimant's state",
            )


def _finalize_receipt(
    conn: sqlite3.Connection, ctx: OwnerContext, key: str, token: str, *, status: str, result: dict,
) -> None:
    with write_txn(conn):
        terminal_generation = 1 if status in {"committed", "denied"} else 0
        cur = conn.execute(
            "UPDATE owner_workspace_receipts SET status = ?, result_json = ?, "
            "terminal_generation = CASE WHEN terminal_generation > 0 "
            "THEN terminal_generation ELSE ? END, "
            "lock_token = NULL, lock_expires = NULL, updated_at = ? "
            "WHERE actor = ? AND profile = ? AND idempotency_key = ? AND lock_token = ?",
            (
                status,
                json.dumps(result, ensure_ascii=False),
                terminal_generation,
                _now(),
                ctx.actor,
                ctx.profile,
                key,
                token,
            ),
        )
        if cur.rowcount != 1:
            raise OwnerWorkspaceError(
                "lease_lost",
                f"idempotency_key {key!r}'s claim lease was lost before finalization; "
                "refusing to finalize on another claimant's behalf",
            )


def _confirm(ctx: OwnerContext, *, operation: str, digest: str, description: str) -> dict:
    """Ask the owner for one fresh decision on one exact operation.

    ``description`` is an owner egress: it reaches the gateway notify callback
    and the ``pre_approval_request``/``post_approval_response`` plugin hooks
    verbatim, and is what the owner actually reads before deciding. So any
    stored name interpolated into it is projected through
    :func:`owner_project_name` (or :func:`owner_title`) FIRST — a raw name
    would otherwise carry escape sequences, invisible reordering characters or
    a URL-borne credential onto the approval surface itself.
    """
    from tools.approval import request_exact_operation_approval

    if not ctx.session:
        return {"approved": False, "reason": "no_session"}
    safe_description = _owner_display_text(
        description,
        limit=500,
        strip_internal_prefix=False,
    ) or "Apply the confirmed Project change"
    return request_exact_operation_approval(
        ctx.session,
        operation=operation,
        payload_digest=digest,
        actor=ctx.actor,
        profile=ctx.profile,
        description=safe_description,
    )


def _derive_id(ctx: OwnerContext, idempotency_key: str, salt: str) -> str:
    """Deterministic sub-identity, a pure function of (actor, profile,
    idempotency_key, salt).

    Recomputing this identically on every call — including a crash-and-retry
    — means the identity needed to find (or create) a durable object exists
    BEFORE the object does, with no separate progress record that a crash
    could leave unwritten. That closes the exact gap described in the module
    docstring's crash-safe bootstrap contract: there is no window between
    "the domain mutation committed" and "the pointer to it was persisted",
    because there never was a separate pointer to persist.
    """
    raw = f"{ctx.actor}:{ctx.profile}:{idempotency_key}:{salt}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


@contextmanager
def _global_board_guard(board_slug: str):
    """Hold an exclusive OS file lock on one GLOBAL board namespace.

    Kanban boards are shared across profiles by design
    (:func:`kanban_db.kanban_home` resolves the profile-INDEPENDENT root),
    while receipts and Project rows live in the caller's profile-local
    ``projects.db``. So the receipt lease — which only serializes claimants
    writing the same ``projects.db`` — cannot order two bootstraps run from
    DIFFERENT profiles: both derive the same board slug from the same name,
    both see "board does not exist", and both publish ``board.json``, so the
    second silently overwrites the first's ownership metadata. That race is
    invisible to every check in this module, because each check is itself
    correct in its own profile.

    The lock identity is therefore anchored to the contended resource, not to
    the caller: ``<kanban_home>/kanban/locks/board-<slug>.lock``, resolved
    through ``kanban_db`` so every competing profile computes the same path
    for the same canonical board namespace. ``fcntl.flock`` (``msvcrt.locking``
    on Windows) is a kernel-held lock: it serializes unrelated PROCESSES, and
    the kernel drops it when the holder exits, so a crash inside the critical
    section cannot wedge the namespace — no TTL, no daemon, no polling.

    Fails CLOSED: if the lock directory/file cannot be created, the lock
    cannot be acquired, or the platform offers neither primitive, the caller
    gets :class:`OwnerWorkspaceError` and performs no board mutation at all.
    """
    slug = kanban_db._normalize_board_slug(board_slug) or kanban_db.DEFAULT_BOARD
    with _global_guard(f"board-{slug}", label="global board ownership"):
        yield


@contextmanager
def _global_guard(lock_name: str, *, label: str):
    """Hold one exclusive, kernel-held file lock under the shared lock root.

    The shared primitive behind :func:`_global_board_guard` and
    :func:`profile_route_lock`: both need to order unrelated PROCESSES
    (dashboard, CLI, workers, other profiles) around a resource that is not
    itself a single database row, and both must fail closed when they cannot.
    """
    fd = None
    try:
        if fcntl is None and msvcrt is None:  # pragma: no cover - exotic platform
            raise RuntimeError("no OS file-locking primitive is available")
        lock_dir = kanban_db.kanban_home() / "kanban" / "locks"
        lock_dir.mkdir(parents=True, exist_ok=True)
        lock_path = lock_dir / f"{lock_name}.lock"
        if msvcrt and (not lock_path.exists() or lock_path.stat().st_size == 0):
            lock_path.write_text(" ", encoding="utf-8")
        fd = open(lock_path, "r+" if msvcrt else "a+", encoding="utf-8")
        if fcntl:
            fcntl.flock(fd, fcntl.LOCK_EX)
        else:  # pragma: no cover - Windows-only path
            fd.seek(0)
            msvcrt.locking(fd.fileno(), msvcrt.LK_LOCK, 1)
    except OwnerWorkspaceError:
        if fd is not None:
            fd.close()
        raise
    except Exception as exc:
        if fd is not None:
            fd.close()
        raise OwnerWorkspaceError(
            "ownership_guard_unavailable",
            f"could not acquire the {label} guard for {lock_name!r}: {exc}",
        ) from exc

    try:
        yield
    finally:
        try:
            if fcntl:
                fcntl.flock(fd, fcntl.LOCK_UN)
            elif msvcrt:  # pragma: no cover - Windows-only path
                fd.seek(0)
                msvcrt.locking(fd.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
        fd.close()


def _assert_board_ownership(board_slug: str, project_id: str) -> None:
    """Fail closed unless ``board_slug`` is absent or owned by ``project_id``.

    Strict equality, not truthiness: an existing board this flow did not
    create always carries its owning ``project_id``, so missing/empty/
    malformed metadata is exactly as unsafe to adopt as a foreign one.
    """
    if not kanban_db.board_exists(board_slug):
        return
    owner = kanban_db.read_board_metadata(board_slug).get("project_id")
    if owner != project_id:
        raise OwnerWorkspaceError(
            "crash_recovery_failed",
            f"board {board_slug!r} has missing or foreign ownership metadata "
            f"(project_id={owner!r}, expected {project_id!r}); refusing to "
            "adopt ambiguous board ownership",
        )


# ---------------------------------------------------------------------------
# owner_workspace_bootstrap
# ---------------------------------------------------------------------------


def bootstrap(
    ctx: OwnerContext, *, idempotency_key: str, name: str, description: Optional[str] = None,
) -> dict:
    """Create exactly one owner-owned Project + Kanban board + initial Task.

    Uses only ``projects.db`` (the Project row + this module's receipt
    table), ``board.json`` (board metadata, published via
    ``kanban_db.create_board`` — atomic fsync + ``os.replace`` write), and
    ``kanban.db`` (the board's task store). No caller-selected filesystem
    path: the Project is created with no folders.

    Crash-safe roll-forward: the Project id and the initial Task's
    idempotency key are both deterministic (:func:`_derive_id`), so a retry
    after a crash at ANY point recomputes the exact same identities and
    finds — never blindly recreates — whatever already committed. The board
    slug is never independently derived; it is read off the (uniquely
    resolved, by id) Project row, so replay can never adopt a board by
    matching on the human-provided ``name``. A board or task that already
    exists under a foreign OR missing/empty/malformed owner (anything other
    than an exact ``project_id`` match) fails closed instead of being
    silently adopted — objects this flow creates always carry exact
    ownership metadata, so an existing object without it can never be safely
    attributed to this receipt. Because boards are GLOBAL while receipts are
    profile-local, that ownership check/create/bind decision additionally runs
    inside :func:`_global_board_guard` — a kernel-held file lock on the board
    namespace, shared by every profile — and is revalidated inside it, so two
    same-name bootstraps from different profiles resolve to exactly one owner
    and one ownership conflict. Every domain mutation (Project row, board,
    Task) is fenced: the immediately-preceding lease check and the mutation
    itself share one held ``projects.db`` write lock (see
    :func:`_assert_owns_lease`), so a lease takeover can never land in the
    gap between "we validated ownership" and "we mutated".
    """
    from agent.redact import redact_sensitive_text

    idempotency_key = _require_str(idempotency_key, "idempotency_key")
    name = _native_owner_project_name(name, "name")
    description = _bounded_text(
        description, "description", limit=2_000, required=False,
    )
    if description:
        description = redact_sensitive_text(description, force=True)

    payload = {"name": name, "description": description}
    digest = _digest(payload)
    operation = "owner_workspace_bootstrap"

    pconn = projects_db.connect()
    try:
        _ensure_schema(pconn)
        state, row, token = _acquire_or_replay(pconn, ctx, idempotency_key, operation, digest)
        if state == "terminal":
            return json.loads(row["result_json"])

        approval = _confirm(
            ctx, operation=operation, digest=digest,
            description=f"Bootstrap owner workspace project {owner_project_name(name)!r}",
        )
        if not approval.get("approved"):
            result = {"ok": False, "error": "confirmation_denied", "reason": approval.get("reason")}
            _finalize_receipt(pconn, ctx, idempotency_key, token, status="denied", result=result)
            return result

        project_id = "p_" + _derive_id(ctx, idempotency_key, "project")

        # Fence 1: lease validation + Project-row creation are BOTH statements
        # against pconn (projects.db), so this is a single real SQLite
        # transaction — genuinely atomic, not just sequential. `write_txn` is
        # reentrant, so `create_project`'s own internal `write_txn(pconn)`
        # joins this one instead of racing it.
        with write_txn(pconn):
            _assert_owns_lease(pconn, ctx, idempotency_key, token)
            project = projects_db.get_project(pconn, project_id)
            if project is None:
                created_id = projects_db.create_project(
                    pconn, id=project_id, name=name, description=description,
                )
                if created_id != project_id:
                    raise OwnerWorkspaceError(
                        "internal_error", "create_project did not honor the requested id",
                    )
                project = projects_db.get_project(pconn, project_id)
            elif (
                project.name != name
                or (project.description or None) != (description or None)
            ):
                raise OwnerWorkspaceError(
                    "crash_recovery_failed",
                    "the recovered Project does not match the approved canonical fields",
                )

        # Never adopt by display name: board_slug comes from THIS project's
        # own persisted slug (looked up by the deterministic id above), never
        # re-derived from `name` or searched for.
        board_slug = project.slug

        # Cheap fail-fast check outside the guard — an already-foreign board
        # never becomes adoptable by waiting for a lock. It is NOT the
        # decision: the authoritative check is re-run inside the guard below.
        _assert_board_ownership(board_slug, project_id)

        # Guard 1 (cross-profile, kernel-held): the ownership CHECK, the board
        # CREATE and the project→board BIND are one indivisible decision over
        # the global board namespace, so a same-name bootstrap from another
        # profile's projects.db cannot slip between them and overwrite this
        # board's ownership metadata (see :func:`_global_board_guard`).
        # Acquired OUTSIDE the projects.db write lock, and only ever in that
        # order, so the two locks cannot deadlock against each other.
        with _global_board_guard(board_slug):
            # Revalidate under the guard: whatever we observed above may have
            # been published by a competitor between the check and the lock.
            # This is the ownership decision that counts.
            _assert_board_ownership(board_slug, project_id)
            # Fence 2: the lease check and the create_board/update_project pair
            # share one held write lock on pconn — create_board publishes
            # board.json (a resource outside projects.db, so this cannot be one
            # cross-database transaction), but no competing claimant can adopt
            # this row (which requires the same pconn write lock) while it is
            # open, so a takeover can never land strictly between "we own the
            # lease" and "the board/project-row mutation actually happened".
            with write_txn(pconn):
                _assert_owns_lease(pconn, ctx, idempotency_key, token)
                # create_board is naturally idempotent ("mkdir -p" semantics — see
                # its docstring), so no separate "already created?" progress
                # check is needed: replaying this exact call is always safe.
                published = kanban_db.create_board(
                    board_slug, name=name, description=description, project_id=project_id,
                )
                # create_board STAMPS ownership (write_board_metadata
                # overwrites project_id) — which is exactly why the guarded
                # revalidation above must have already established that this
                # slug is ours or free. Verify what actually landed on disk
                # before binding the project row to it, so any normalization
                # or partial write fails closed instead of leaving a project
                # bound to a board it does not own.
                if published.get("project_id") != project_id:
                    raise OwnerWorkspaceError(
                        "crash_recovery_failed",
                        f"board {board_slug!r} published ownership "
                        f"{published.get('project_id')!r}, not {project_id!r}; "
                        "refusing to bind a board this project does not own",
                    )
                if project.board_slug != board_slug:
                    projects_db.update_project(pconn, project_id, board_slug=board_slug)

        task_idempotency_key = "owtask_" + _derive_id(ctx, idempotency_key, "task")
        kconn = kanban_db.connect(board=board_slug)
        try:
            # Fence 3: same pattern — the lease check and the Task creation
            # (kanban.db) are covered by one held pconn write lock.
            with write_txn(pconn):
                _assert_owns_lease(pconn, ctx, idempotency_key, token)
                # create_task's own idempotency_key dedupe (kanban_db.py)
                # returns the existing task on replay instead of creating a
                # second one.
                # Non-executable by construction, and non-promotable too: this
                # anchor carries no assignee, no execution tier and therefore no
                # approved route, so it must never be dispatchable AND must
                # never become dispatchable. ``task_kind='control'`` is what
                # makes that structural rather than a matter of which column it
                # sits in: generic specify/decompose, the dispatcher's ready
                # queue, the claim paths and the default-assignee adoption all
                # positively require ``task_kind = 'work'``, so none of them can
                # see this row. Only owner-approved graph creation makes
                # executable tasks, and those carry exact route authority.
                task_id = kanban_db.create_task(
                    kconn,
                    title=name,
                    body=description,
                    created_by=ctx.actor,
                    triage=True,
                    control=True,
                    board=board_slug,
                    project_id=project_id,
                    idempotency_key=task_idempotency_key,
                )
                task = kanban_db.get_control_task(kconn, task_id)
                if task is None:
                    raise OwnerWorkspaceError(
                        "crash_recovery_failed", f"created/adopted task_id {task_id!r} does not resolve",
                    )
                # Strict equality — see the board-ownership check above: a
                # pre-existing/replayed task with missing/empty ownership is
                # just as unsafe to adopt as one owned by a foreign project.
                if task.project_id != project_id:
                    raise OwnerWorkspaceError(
                        "crash_recovery_failed",
                        f"task {task_id!r} has missing or foreign ownership "
                        f"(project_id={task.project_id!r}, expected {project_id!r}); "
                        "refusing to adopt ambiguous task ownership",
                    )
                if (
                    task.title != name
                    or (task.body or None) != (description or None)
                    or task.idempotency_key != task_idempotency_key
                    or task.assignee is not None
                    or task.status != "triage"
                ):
                    raise OwnerWorkspaceError(
                        "crash_recovery_failed",
                        "the recovered initial task does not match the approved canonical fields",
                    )
                task_revision = kanban_db.task_event_revision(kconn, task_id)
        finally:
            kconn.close()

        result = {
            "ok": True, "project_id": project_id, "board": board_slug, "task_id": task_id,
            "status": task.status, "revision": task_revision,
        }
        _finalize_receipt(pconn, ctx, idempotency_key, token, status="committed", result=result)
        return result
    finally:
        pconn.close()



# ---------------------------------------------------------------------------
# owner_task_graph_commit
# ---------------------------------------------------------------------------

_MAX_GRAPH_TASKS = 12
_MAX_LATER_MILESTONES = 12


def _bounded_text(value: Any, field: str, *, limit: int, required: bool = True) -> Optional[str]:
    text = str(value).strip() if value is not None else ""
    if required and not text:
        raise OwnerWorkspaceError("invalid_argument", f"{field} is required")
    if not text:
        return None
    if len(text) > limit:
        raise OwnerWorkspaceError(
            "invalid_argument", f"{field} must be at most {limit} characters",
        )
    return text


def _pinned_route_fields(assignee: str, execution_tier: str, route: Any) -> dict:
    """Return the durable, owner-approved route pin for one new task.

    The planner only ever supplies the semantic tier; every model, provider
    and effort here comes from the Raphael model policy resolved against the
    role's current native setting. ``model_policy_lock`` is a versioned,
    digest-bound authority over the whole (assignee, provider, model, effort,
    tier) tuple, so none of them can move under the task afterwards.
    """
    try:
        lock = kanban_db.mint_policy_lock(
            assignee,
            route.provider,
            route.model,
            route.reasoning_effort,
            execution_tier,
        )
    except ValueError as exc:
        raise OwnerWorkspaceError("invalid_model_route", str(exc)) from exc
    return {
        "execution_tier": execution_tier,
        "model_override": route.model,
        "provider_override": route.provider,
        "reasoning_effort": route.reasoning_effort,
        "model_policy_lock": lock,
    }


def _resolved_route_pin(assignee: str, execution_tier: Any, field: str) -> dict:
    """Resolve and pin one role's approved route for a semantic task class."""
    try:
        tier = normalize_execution_tier(execution_tier)
        route = resolve_task_assignment(assignee, tier)
    except (ValueError, OSError) as exc:
        raise OwnerWorkspaceError("invalid_model_route", f"{field}: {exc}") from exc
    return _pinned_route_fields(assignee, tier, route)


def _graph_root_route(tasks: list[dict], root_assignee: str) -> dict:
    """Resolve the pin for the executable root that reviews this milestone.

    The root is not a planner-classified task — it wakes up to judge the whole
    milestone once its children are done — so its tier is derived, not
    supplied: reviewing a milestone that contains deep work is itself deep.
    """
    tier = "deep" if any(task["execution_tier"] == "deep" for task in tasks) else "routine"
    return _resolved_route_pin(root_assignee, tier, "root_assignee")


def _graph_root_pin(root_route: dict, root_assignee: str, risk_tier: Optional[int]) -> dict:
    """The root's route pinned at *risk_tier*: its effort, sealed again (P5)."""
    pin = dict(root_route)
    pin["reasoning_effort"] = pinned_reasoning_effort(risk_tier, None)
    pin["model_policy_lock"] = kanban_db.mint_policy_lock(
        root_assignee, pin["provider_override"], pin["model_override"],
        pin["reasoning_effort"], pin["execution_tier"],
    )
    return pin


def _normalize_ownership_scope(value: Any, field: str) -> Optional[list[str]]:
    """Canonicalise one task's explicit repository write boundary.

    Absent (``None``) keeps the historical, fail-closed whole-repository
    ownership every owner-created task had before this field existed, so no
    committed proposal changes shape. A present value is the owner-approved
    boundary and goes through the native
    :func:`kanban_db.normalize_owned_paths` contract — literal canonical
    relative POSIX paths, no globs, no ``..``, no ``.git`` — so a malformed
    scope is refused here rather than reaching a worktree. The scope is never
    inferred from an assignee, responsibility or tier.
    """
    if value is None:
        return None
    try:
        return kanban_db.normalize_owned_paths(value)
    except ValueError as exc:
        raise OwnerWorkspaceError(
            "invalid_ownership_scope", f"{field}.owned_paths: {exc}",
        ) from exc


def _assert_ownership_scope_repository(
    specs: list[Optional[list[str]]], *, project_repo: Optional[str], field: str,
) -> None:
    """A mutating scope is only meaningful inside a Project repository.

    ``create_task`` anchors a scoped task's isolated worktree under the
    Project's primary repo; without one it would have to fall back to a
    scratch workspace, which the native contract refuses. Checking here means
    the owner is never asked to approve a plan that cannot be applied.
    """
    if not any(scope for scope in specs):
        return
    if not project_repo:
        raise OwnerWorkspaceError(
            "ownership_scope_unavailable",
            f"{field} declares repository ownership, but this Project has no "
            "primary repository folder to scope a worktree in",
        )


def _normalize_graph_tasks(tasks: Any) -> list[dict]:
    """Validate one executable milestone, never a fake whole-project backlog."""
    if not isinstance(tasks, list) or not tasks:
        raise OwnerWorkspaceError("invalid_argument", "tasks must be a non-empty list")
    if len(tasks) > _MAX_GRAPH_TASKS:
        raise OwnerWorkspaceError(
            "milestone_too_large",
            f"tasks may contain at most {_MAX_GRAPH_TASKS} items; split large projects "
            "into Now / Next / Later and commit only the executable milestone",
        )

    from agent.redact import redact_sensitive_text
    from hermes_cli.profiles import normalize_profile_name, profile_exists

    normalized: list[dict] = []
    for index, raw in enumerate(tasks):
        if not isinstance(raw, dict):
            raise OwnerWorkspaceError("invalid_argument", f"tasks[{index}] must be an object")
        title = _native_owner_title(raw.get("title"), f"tasks[{index}].title")
        body = _bounded_text(raw.get("body"), f"tasks[{index}].body", limit=12_000)
        assignee_raw = _bounded_text(
            raw.get("assignee"), f"tasks[{index}].assignee", limit=64,
        )
        try:
            responsibility = kanban_db.normalize_responsibility(
                raw.get("responsibility")
            )
        except ValueError as exc:
            raise OwnerWorkspaceError("invalid_argument", str(exc)) from exc
        try:
            assignee = normalize_profile_name(assignee_raw)
        except ValueError as exc:
            raise OwnerWorkspaceError("invalid_assignee", str(exc)) from exc
        if not profile_exists(assignee):
            raise OwnerWorkspaceError(
                "invalid_assignee",
                f"tasks[{index}].assignee names an unavailable profile: {assignee!r}",
            )

        route_pin = _resolved_route_pin(
            assignee, raw.get("execution_tier"), f"tasks[{index}].execution_tier",
        )

        parents = raw.get("parents", [])
        if not isinstance(parents, list):
            raise OwnerWorkspaceError(
                "invalid_argument", f"tasks[{index}].parents must be a list",
            )
        clean_parents: list[int] = []
        for parent in parents:
            if isinstance(parent, bool) or not isinstance(parent, int):
                raise OwnerWorkspaceError(
                    "invalid_argument",
                    f"tasks[{index}].parents must contain only task indices",
                )
            if parent < 0 or parent >= len(tasks) or parent == index:
                raise OwnerWorkspaceError(
                    "invalid_argument",
                    f"tasks[{index}].parents contains invalid index {parent}",
                )
            if parent not in clean_parents:
                clean_parents.append(parent)

        requires_review = raw.get("requires_review", False)
        if not isinstance(requires_review, bool):
            raise OwnerWorkspaceError(
                "invalid_argument",
                f"tasks[{index}].requires_review must be a boolean",
            )

        entry = {
            "title": title,
            "body": redact_sensitive_text(body, force=True),
            "assignee": assignee,
            "responsibility": responsibility,
            "parents": clean_parents,
            **route_pin,
        }
        if requires_review:
            # The committed review requirement: THAT this work is independently
            # reviewed before it is done. Deliberately not WHO reviews it — the
            # reviewer is resolved from the team's policy at handover time
            # (kanban_db.policy_resolved_reviewer), so a name captured here
            # could never go stale. Carried only when the approved proposal
            # states it (same rule as ``owned_paths``), so the request digest
            # of every proposal that does not ask for review is unchanged.
            entry["requires_review"] = True
        if requires_review and assignee in REVIEW_REQUIREMENT_REFUSED_ASSIGNEES:
            # A read-only role is never parked for review: the verifier IS the
            # independent-review lane and the planner only reads the Project.
            # Refused here, before any verifier-specific handling, so the
            # requirement cannot leak into a task type whose semantics must
            # not change.
            raise OwnerWorkspaceError(
                "invalid_argument",
                f"tasks[{index}].requires_review is not accepted for "
                f"{assignee}: a read-only role is the review or the plan, "
                "not work awaiting a review",
            )
        # The risk tier the approved proposal gave this card. Every created
        # task states one, so it is always carried (into the request digest
        # too) and the owner approves the exact tier. Checked after the review
        # requirement, whose refusals keep their precedence.
        try:
            entry["risk_tier"] = parse_risk_tier(raw.get("risk_tier"))
        except ValueError:
            raise OwnerWorkspaceError(
                "invalid_argument",
                f"tasks[{index}].risk_tier must be the integer 0, 1 or 2",
            ) from None
        if assignee == "raphael-verifier":
            scope = (
                _normalize_ownership_scope(
                    raw.get("owned_paths"), f"tasks[{index}]",
                )
                if "owned_paths" in raw
                else []
            )
            if scope != []:
                raise OwnerWorkspaceError(
                    "invalid_ownership_scope",
                    f"tasks[{index}].owned_paths must be [] for raphael-verifier",
                )
            entry["owned_paths"] = []
        elif "owned_paths" in raw:
            # Only carried when the approved proposal states it, so a task
            # committed without the field keeps its historical NULL scope.
            entry["owned_paths"] = _normalize_ownership_scope(
                raw.get("owned_paths"), f"tasks[{index}]",
            )
        entry.update(_named_inputs_spec(raw, f"tasks[{index}]"))
        normalized.append(entry)

    # Reject the whole request before approval or persistence when sibling
    # dependencies cycle. decompose_triage_task repeats this at the DB boundary.
    indegree = [0] * len(normalized)
    edges: list[list[int]] = [[] for _ in normalized]
    for child_index, task in enumerate(normalized):
        for parent_index in task["parents"]:
            edges[parent_index].append(child_index)
            indegree[child_index] += 1
    queue = [index for index, degree in enumerate(indegree) if degree == 0]
    seen = 0
    while queue:
        node = queue.pop()
        seen += 1
        for child in edges[node]:
            indegree[child] -= 1
            if indegree[child] == 0:
                queue.append(child)
    if seen != len(normalized):
        raise OwnerWorkspaceError("invalid_graph", "tasks contain a cyclic dependency")

    return normalized


def _normalize_later_milestones(value: Any) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise OwnerWorkspaceError(
            "invalid_argument", "later_milestones must be a list",
        )
    if len(value) > _MAX_LATER_MILESTONES:
        raise OwnerWorkspaceError(
            "invalid_argument",
            f"later_milestones may contain at most {_MAX_LATER_MILESTONES} items",
        )
    from agent.redact import redact_sensitive_text

    return [
        redact_sensitive_text(
            _bounded_text(item, f"later_milestones[{index}]", limit=500),
            force=True,
        )
        for index, item in enumerate(value)
    ]


def _normalize_graph_assignee(value: Any, field: str) -> str:
    from hermes_cli.profiles import normalize_profile_name, profile_exists

    raw = _bounded_text(value, field, limit=64)
    try:
        name = normalize_profile_name(raw)
    except ValueError as exc:
        raise OwnerWorkspaceError("invalid_assignee", str(exc)) from exc
    if not profile_exists(name):
        raise OwnerWorkspaceError(
            "invalid_assignee", f"{field} names an unavailable profile: {name!r}",
        )
    return name


def _render_graph_root_body(
    *, specification: str, current_milestone: str,
    owner_visible_result: str, later_milestones: list[str],
) -> str:
    parts = [
        "Specification",
        specification,
        "",
        "Current milestone",
        current_milestone,
        "",
        "Owner-visible result",
        owner_visible_result,
    ]
    if later_milestones:
        parts.extend(["", "Later roadmap"])
        parts.extend(f"- {item}" for item in later_milestones)
    return "\n".join(parts)


def _ensure_graph_project_board(
    pconn: sqlite3.Connection,
    ctx: OwnerContext,
    idempotency_key: str,
    token: str,
    *,
    project_id: str,
    create: bool,
    name: Optional[str] = None,
    description: Optional[str] = None,
):
    """Resolve/create one Project and bind its exact owner-stamped native board."""
    with write_txn(pconn):
        _assert_owns_lease(pconn, ctx, idempotency_key, token)
        project = projects_db.get_project(pconn, project_id)
        if not create and not _receipt_owns_project(pconn, ctx, project_id):
            raise OwnerWorkspaceError(
                "project_not_owned",
                "the Project is not owned by this trusted owner receipt",
            )
        if project is None:
            if not create:
                raise OwnerWorkspaceError(
                    "project_not_found", f"no such project {project_id!r}",
                )
            created_id = projects_db.create_project(
                pconn, id=project_id, name=name, description=description,
            )
            if created_id != project_id:
                raise OwnerWorkspaceError(
                    "internal_error", "create_project did not honor the requested id",
                )
            project = projects_db.get_project(pconn, project_id)
        elif create and (
            project.name != name or (project.description or None) != (description or None)
        ):
            raise OwnerWorkspaceError(
                "crash_recovery_failed",
                f"project {project_id!r} exists with different canonical fields",
            )
        if project is None or project.archived:
            raise OwnerWorkspaceError(
                "project_not_found", f"project {project_id!r} is unavailable",
            )

    board_slug = project.board_slug or project.slug
    _assert_board_ownership(board_slug, project_id)
    with _global_board_guard(board_slug):
        _assert_board_ownership(board_slug, project_id)
        with write_txn(pconn):
            _assert_owns_lease(pconn, ctx, idempotency_key, token)
            published = kanban_db.create_board(
                board_slug,
                name=project.name,
                description=project.description,
                project_id=project_id,
            )
            if published.get("project_id") != project_id:
                raise OwnerWorkspaceError(
                    "crash_recovery_failed",
                    f"board {board_slug!r} did not retain exact project ownership",
                )
            if project.board_slug != board_slug:
                projects_db.update_project(pconn, project_id, board_slug=board_slug)

    project = projects_db.get_project(pconn, project_id)
    return project, board_slug


def _ensure_project_control_anchor(
    pconn: sqlite3.Connection,
    kconn: sqlite3.Connection,
    ctx: OwnerContext,
    idempotency_key: str,
    token: str,
    *,
    project_id: str,
    board_slug: str,
    name: Optional[str],
    description: Optional[str],
) -> str:
    """Create/adopt the ONE hidden control anchor this Project is steered by.

    Every later approved change to a Project is hung off its canonical control
    anchor (:func:`_receipt_bound_control_anchor`), so a Project created
    without one is permanently unable to accept another approved plan. The
    anchor is therefore created in the SAME recoverable operation that creates
    the Project, under the same lease fence, with a deterministic identity — a
    crash-and-retry recomputes the same key and adopts the same row instead of
    minting a second anchor.

    It is a ``task_kind='control'`` row, never an executable bootstrap task:
    it carries no assignee, no execution tier and therefore no approved route,
    and every dispatch/claim/promote/assign query in ``kanban_db`` positively
    requires ``task_kind = 'work'``. Owner-visible projections list work rows
    only, so it never reaches the owner either.
    """
    anchor_key = "owanchor_" + _derive_id(ctx, idempotency_key, "project-anchor")
    with write_txn(pconn):
        _assert_owns_lease(pconn, ctx, idempotency_key, token)
        existing = kconn.execute(
            "SELECT id FROM tasks WHERE project_id = ? AND task_kind = 'control'",
            (project_id,),
        ).fetchall()
        if len(existing) > 1:
            raise OwnerWorkspaceError(
                "crash_recovery_failed",
                "this Project already holds more than one control anchor",
            )
        anchor_id = kanban_db.create_task(
            kconn,
            title=name,
            body=description,
            created_by=ctx.actor,
            triage=True,
            control=True,
            board=board_slug,
            project_id=project_id,
            idempotency_key=anchor_key,
        )
        if existing and str(existing[0]["id"]) != anchor_id:
            raise OwnerWorkspaceError(
                "crash_recovery_failed",
                "this Project's control anchor is not the one this receipt owns",
            )
        anchor = kanban_db.get_control_task(kconn, anchor_id)
        if (
            anchor is None
            or anchor.project_id != project_id
            or anchor.idempotency_key != anchor_key
            or anchor.assignee is not None
        ):
            raise OwnerWorkspaceError(
                "crash_recovery_failed",
                "the Project control anchor does not match this receipt",
            )
    return anchor_id


def _committed_graph_children(
    kconn: sqlite3.Connection,
    *,
    root_task_id: str,
    digest: str,
    idempotency_key: str,
    ctx: OwnerContext,
) -> Optional[list[str]]:
    """Recognize only this receipt's already-committed atomic decomposition."""
    for event in kanban_db.list_events(kconn, root_task_id):
        payload = event.payload or {}
        if (
            event.kind == "decomposed"
            and payload.get("owner_task_graph_digest") == digest
            and payload.get("idempotency_key") == idempotency_key
            and payload.get("actor") == ctx.actor
            and payload.get("profile") == ctx.profile
        ):
            child_ids = payload.get("child_ids")
            if not isinstance(child_ids, list) or not all(
                isinstance(child_id, str) and child_id for child_id in child_ids
            ):
                raise OwnerWorkspaceError(
                    "crash_recovery_failed",
                    "the committed task-graph event contains invalid child identities",
                )
            return child_ids
    return None


def commit_task_graph(
    ctx: OwnerContext,
    *,
    idempotency_key: str,
    mode: str,
    request_title: str,
    specification: str,
    current_milestone: str,
    owner_visible_result: str,
    root_assignee: str,
    tasks: Any,
    later_milestones: Any = None,
    project_name: Optional[str] = None,
    project_description: Optional[str] = None,
    project_id: Optional[str] = None,
) -> dict:
    """Commit one approved Conversation proposal to native Project + Task state.

    Large goals are intentionally tranche-based: at most twelve executable
    child Tasks are persisted now; future milestones remain visible in the root
    specification and are reconsidered from facts inside the Project chat.
    """
    from agent.redact import redact_sensitive_text

    idempotency_key = _bounded_text(
        idempotency_key, "idempotency_key", limit=200,
    )
    mode = str(mode or "").strip().lower()
    if mode not in {"new", "existing"}:
        raise OwnerWorkspaceError("invalid_argument", "mode must be 'new' or 'existing'")

    operation = "owner_task_graph_commit"
    _require_owner_run_authority(
        ctx,
        operation=operation,
        idempotency_key=idempotency_key,
        payload={
            "idempotency_key": idempotency_key,
            "mode": mode,
            "project_name": project_name,
            "project_description": project_description,
            "project_id": project_id,
            "request_title": request_title,
            "specification": specification,
            "current_milestone": current_milestone,
            "owner_visible_result": owner_visible_result,
            "root_assignee": root_assignee,
            "tasks": tasks,
            "later_milestones": later_milestones,
        },
    )

    # The root task's native title, not prose: canonical before the digest.
    request_title = _native_owner_title(request_title, "request_title")
    specification = redact_sensitive_text(
        _bounded_text(specification, "specification", limit=20_000), force=True,
    )
    current_milestone = redact_sensitive_text(
        _bounded_text(current_milestone, "current_milestone", limit=1_000), force=True,
    )
    owner_visible_result = redact_sensitive_text(
        _bounded_text(owner_visible_result, "owner_visible_result", limit=1_000),
        force=True,
    )
    root_assignee = _normalize_graph_assignee(root_assignee, "root_assignee")
    normalized_tasks = _normalize_graph_tasks(tasks)
    root_route = _graph_root_route(normalized_tasks, root_assignee)
    normalized_later = _normalize_later_milestones(later_milestones)

    if mode == "new":
        if project_id is not None and str(project_id).strip():
            raise OwnerWorkspaceError(
                "invalid_argument", "project_id is not accepted when mode is 'new'",
            )
        project_name = _native_owner_project_name(project_name, "project_name")
        project_description = _bounded_text(
            project_description, "project_description", limit=2_000, required=False,
        )
        if project_description:
            project_description = redact_sensitive_text(project_description, force=True)
        canonical_project_id = "p_" + _derive_id(ctx, idempotency_key, "graph-project")
    else:
        if project_name is not None and str(project_name).strip():
            raise OwnerWorkspaceError(
                "invalid_argument",
                "project_name is not accepted when mode is 'existing'",
            )
        canonical_project_id = _bounded_text(project_id, "project_id", limit=100)
        project_name = None
        project_description = None

    payload = {
        "mode": mode,
        "project_id": canonical_project_id if mode == "existing" else None,
        "project_name": project_name,
        "project_description": project_description,
        "request_title": request_title,
        "specification": specification,
        "current_milestone": current_milestone,
        "owner_visible_result": owner_visible_result,
        "root_assignee": root_assignee,
        "root_route": root_route,
        "tasks": normalized_tasks,
        "later_milestones": normalized_later,
    }
    digest = _digest(payload)
    # P5: a new Project's root card takes the highest tier of its tasks, and is
    # created and pinned at it. Derived after the digest, like the creation
    # pin; any other root counts as tier 2, as before.
    root_tier = None
    root_pin = dict(root_route)
    if mode == "new":
        root_tier = highest_risk_tier(task["risk_tier"] for task in normalized_tasks)
        root_pin = _graph_root_pin(root_route, root_assignee, root_tier)

    pconn = projects_db.connect()
    try:
        _ensure_schema(pconn)
        if mode == "existing" and not _receipt_owns_project(
            pconn, ctx, canonical_project_id,
        ):
            raise OwnerWorkspaceError(
                "project_not_owned",
                "the Project is not owned by this trusted owner receipt",
            )
        # mode='new' creates a Project with no folders at all (see
        # :func:`bootstrap`), so a mutating scope can only be honored against a
        # Project whose repository the operator already attached.
        existing_project = (
            projects_db.get_project(pconn, canonical_project_id)
            if mode == "existing"
            else None
        )
        _assert_ownership_scope_repository(
            [task["owned_paths"] for task in normalized_tasks if "owned_paths" in task],
            project_repo=(
                existing_project.primary_path if existing_project is not None else None
            ),
            field="tasks",
        )
        state, row, token = _acquire_or_replay(
            pconn, ctx, idempotency_key, operation, digest,
        )
        if state == "terminal":
            # A crash between the terminal receipt and activation leaves work
            # approved but parked. Replay finishes the same activation from the
            # committed receipt — no owner confirmation, no duplicate tasks.
            committed = json.loads(row["result_json"])
            _activate_committed_owner_work(committed)
            return committed

        approval = _confirm(
            ctx,
            operation=operation,
            digest=digest,
            description=(
                f"Create project {owner_project_name(project_name)!r} "
                f"with {len(normalized_tasks)} tasks"
                if mode == "new"
                else f"Add {len(normalized_tasks)} tasks to the current Project"
            ),
        )
        if not approval.get("approved"):
            result = {
                "ok": False,
                "error": "confirmation_denied",
                "reason": approval.get("reason"),
            }
            _finalize_receipt(
                pconn, ctx, idempotency_key, token, status="denied", result=result,
            )
            return result

        project, board_slug = _ensure_graph_project_board(
            pconn,
            ctx,
            idempotency_key,
            token,
            project_id=canonical_project_id,
            create=(mode == "new"),
            name=project_name,
            description=project_description,
        )
        _update_progress(
            pconn,
            ctx,
            idempotency_key,
            token,
            project_id=canonical_project_id,
            board_slug=board_slug,
        )

        root_body = _render_graph_root_body(
            specification=specification,
            current_milestone=current_milestone,
            owner_visible_result=owner_visible_result,
            later_milestones=normalized_later,
        )
        root_key = "owgraph_" + _derive_id(ctx, idempotency_key, "graph-root")
        kconn = kanban_db.connect(board=board_slug)
        try:
            # A graph-created Project gets its canonical control anchor in the
            # same recoverable operation that creates it; without one, no later
            # approved plan could ever be applied to it.
            anchor_task_id = (
                _ensure_project_control_anchor(
                    pconn,
                    kconn,
                    ctx,
                    idempotency_key,
                    token,
                    project_id=canonical_project_id,
                    board_slug=board_slug,
                    name=project_name,
                    description=project_description,
                )
                if mode == "new"
                else _receipt_bound_control_anchor(
                    pconn, kconn, ctx, canonical_project_id,
                )
            )
            with write_txn(pconn):
                _assert_owns_lease(pconn, ctx, idempotency_key, token)
                # The root's assignee is written HERE, not left to the later
                # decompose flip: its lock binds the role, so the row must
                # never exist carrying a route without the role it belongs to.
                root_task_id = kanban_db.create_task(
                    kconn,
                    title=request_title,
                    body=root_body,
                    assignee=root_assignee,
                    created_by=ctx.actor,
                    triage=True,
                    board=board_slug,
                    project_id=canonical_project_id,
                    idempotency_key=root_key,
                    model_override=root_pin["model_override"],
                    provider_override=root_pin["provider_override"],
                    reasoning_effort=root_pin["reasoning_effort"],
                    execution_tier=root_pin["execution_tier"],
                    model_policy_lock=root_pin["model_policy_lock"],
                    receipt_owned=True,
                    risk_tier=root_tier,
                )
                root = kanban_db.get_task(kconn, root_task_id)
                if root is not None and root_tier is not None:
                    # A root a crashed commit wrote before P5, at tier 2, is
                    # verified as written and never rewritten.
                    root_tier = recovered_root_risk_tier(root.risk_tier, root_tier)
                    root_pin = _graph_root_pin(root_route, root_assignee, root_tier)
                if (
                    root is None
                    or root.project_id != canonical_project_id
                    or root.idempotency_key != root_key
                    or root.title != request_title
                    or root.body != root_body
                    or root.assignee != root_assignee
                    or root.model_policy_lock != root_pin["model_policy_lock"]
                    or root.model_override != root_pin["model_override"]
                    or root.provider_override != root_pin["provider_override"]
                    or root.reasoning_effort != root_pin["reasoning_effort"]
                    or root.execution_tier != root_pin["execution_tier"]
                    or (root_tier is not None and root.risk_tier != root_tier)
                ):
                    raise OwnerWorkspaceError(
                        "crash_recovery_failed",
                        "the task-graph root does not match the approved proposal",
                    )

            # Deterministic from this receipt's own identity, so a replay that
            # recovers already-committed children activates exactly the rows
            # this receipt parked — never a task the owner postponed since.
            graph_park_generation = kanban_db.park_generation(
                actor=ctx.actor,
                profile=ctx.profile,
                idempotency_key=idempotency_key,
            )
            with write_txn(pconn):
                _assert_owns_lease(pconn, ctx, idempotency_key, token)
                child_ids = _committed_graph_children(
                    kconn,
                    root_task_id=root_task_id,
                    digest=digest,
                    idempotency_key=idempotency_key,
                    ctx=ctx,
                )
                if child_ids is None:
                    child_ids = kanban_db.decompose_triage_task(
                        kconn,
                        root_task_id,
                        root_assignee=root_assignee,
                        children=normalized_tasks,
                        author=ctx.actor,
                        # Parked in the same insert and never auto-promoted:
                        # the approved graph stays non-claimable until this
                        # receipt's terminal result is durable.
                        auto_promote=False,
                        receipt_owned=True,
                        parked=True,
                        park_generation=graph_park_generation,
                        event_metadata={
                            "owner_task_graph_digest": digest,
                            "idempotency_key": idempotency_key,
                            "actor": ctx.actor,
                            "profile": ctx.profile,
                        },
                        on_created=lambda conn, ids: _commit_named_inputs(
                            conn, normalized_tasks, ids,
                        ),
                    )
                if child_ids is None or len(child_ids) != len(normalized_tasks):
                    raise OwnerWorkspaceError(
                        "crash_recovery_failed",
                        "the approved task graph could not be committed or recovered",
                    )
                for child_id in child_ids:
                    child = kanban_db.get_task(kconn, child_id)
                    if child is None or child.project_id != canonical_project_id:
                        raise OwnerWorkspaceError(
                            "crash_recovery_failed",
                            f"child task {child_id!r} lost exact project ownership",
                        )

            root = kanban_db.get_task(kconn, root_task_id)
            task_rows = [kanban_db.get_task(kconn, child_id) for child_id in child_ids]
            result = {
                "ok": True,
                "mode": mode,
                "project_id": canonical_project_id,
                "project_slug": project.slug,
                "board": board_slug,
                "anchor_task_id": anchor_task_id,
                "root_task_id": root_task_id,
                "root_status": root.status,
                "task_ids": child_ids,
                "task_statuses": [task.status for task in task_rows],
                "task_count": len(child_ids),
                "parked_task_ids": list(child_ids),
                "park_generation": graph_park_generation,
            }
        finally:
            kconn.close()

        _update_progress(
            pconn, ctx, idempotency_key, token, task_id=root_task_id,
        )
        _finalize_receipt(
            pconn, ctx, idempotency_key, token, status="committed", result=result,
        )
        # Everything above is parked and non-claimable. Only now — with the
        # terminal receipt durable — does the approved work become runnable, in
        # one idempotent recoverable transition a replay can finish on its own.
        _activate_committed_owner_work(result)
        return result
    finally:
        pconn.close()


def _activate_committed_owner_work(result: Any) -> None:
    """Make one committed owner approval's parked work runnable.

    The single activation transition, driven entirely by the committed receipt
    so a replay after a crash performs exactly the same one. Idempotent on both
    halves: :func:`kanban_db.activate_owner_work` only moves rows still sitting
    in the parked column, and the dispatch-state write preserves an explicit
    owner pause. Never called before the terminal receipt is durable.

    ``parked_dependents`` carries the work a plan's archives newly unblocked,
    each with the exact column it must go back to, so releasing it is the same
    receipt-driven transition rather than a readiness recompute that could have
    run before this receipt existed.

    ``park_generation`` is the receipt's own parking identity, and it is what
    makes replay exact: the parked column is shared with work the owner
    deliberately postponed, so a receipt with no recorded generation releases
    NOTHING rather than matching on the column and un-postponing it.
    """
    if not isinstance(result, dict) or result.get("ok") is not True:
        return
    board_slug = str(result.get("board") or "").strip()
    generation = str(result.get("park_generation") or "").strip()
    if not board_slug:
        return
    parked = result.get("parked_task_ids")
    task_ids = [
        task_id for task_id in (parked if isinstance(parked, list) else [])
        if isinstance(task_id, str)
    ]
    restore_statuses: dict[str, str] = {}
    dependents = result.get("parked_dependents")
    for entry in dependents if isinstance(dependents, list) else []:
        if (
            isinstance(entry, (list, tuple))
            and len(entry) == 2
            and isinstance(entry[0], str)
            and isinstance(entry[1], str)
        ):
            task_ids.append(entry[0])
            restore_statuses[entry[0]] = entry[1]
    if task_ids and generation:
        with contextlib.closing(kanban_db.connect(board=board_slug)) as kconn:
            kanban_db.activate_owner_work(
                kconn,
                task_ids,
                generation=generation,
                restore_statuses=restore_statuses,
            )
    # One milestone approval is the execution authority. Activation is
    # idempotent and preserves an explicit owner pause, so a crash/retry
    # cannot silently resume a Project the owner stopped.
    _set_project_dispatch_state(board_slug, enabled=True)


def _receipt_owns_project(
    conn: sqlite3.Connection, ctx: OwnerContext, project_id: str,
) -> bool:
    """Return whether this trusted owner has a committed Project receipt.

    Fails closed on unreadable authority. Swallowing a malformed committed
    receipt and answering ``False`` turned "this Project's ownership cannot be
    read" into "you do not own this Project" — a 404 on a Project that exists,
    immediately before a mutation. Every candidate row therefore goes through
    the one strict validator, and a row that cannot be read raises
    ``snapshot_unavailable`` instead of being skipped.
    """
    rows = conn.execute(
        "SELECT operation, result_json FROM owner_workspace_receipts "
        "WHERE actor = ? AND profile = ? AND status = 'committed' "
        "AND operation IN ('owner_workspace_bootstrap', 'owner_task_graph_commit')",
        (ctx.actor, ctx.profile),
    ).fetchall()
    for row in rows:
        try:
            committed = decode_committed_owner_receipt(
                row["result_json"], str(row["operation"]),
            )
        except OwnerReceiptUnreadable as exc:
            raise OwnerWorkspaceError(
                "snapshot_unavailable",
                "the Project ownership record could not be read",
            ) from exc
        if committed["project_id"].strip() == project_id:
            return True
    return False


def _set_project_dispatch_state(
    board_slug: str,
    *,
    enabled: Optional[bool] = None,
    paused_by_owner: Optional[bool] = None,
) -> dict:
    """Serialize owner execution state with the board's dispatch claim."""
    try:
        return kanban_db.write_board_dispatch_state(
            board_slug,
            dispatch_enabled=enabled,
            dispatch_paused_by_owner=paused_by_owner,
        )
    except (OSError, TimeoutError) as exc:
        raise OwnerWorkspaceError(
            "execution_state_busy",
            "the Project execution state could not be changed just now",
        ) from exc


OWNER_PROJECT_LIFECYCLE_REVISION_CAPABILITY = "lifecycle_revision"
OWNER_PROJECT_REMOVAL_STATE_CAPABILITY = "removal_state"
OWNER_PROJECT_BOARD_COUNTS_CAPABILITY = "board_counts_v1"
OWNER_PROJECT_LAST_CHANGE_CAPABILITY = "project_last_change_v1"
_OWNER_PROJECT_LIFECYCLE_ACTIONS = ("archive", "restore", "pause", "resume")
_OWNER_PROJECT_REMOVAL_ACTIONS = ("start", "confirm_permanent", "cancel", "restore")

# Driver phase -> owner-facing phase mapping (one explicit table).
_REMOVAL_PHASE_OWNER_MAP: dict[str, str] = {
    "intent": "accepted",
    "fenced": "fenced",
    "quiesced": "quiesced",
    "carried": "carried",
    "released": "released",
    "applied": "applied",
    "swept": "swept",
    "done": "done",
}

# Kernel removal mode -> the fixed owner contract vocabulary. The kernel's
# own word stays 'reversible'; this presentation mapping is applied once,
# at the owner boundary, by _project_removal_state.
_REMOVAL_MODE_OWNER_MAP = {"reversible": "recoverable", "permanent": "permanent"}


def _owner_removal_mode(mode: Any) -> str:
    """Map a kernel removal mode onto the owner contract's two words.

    An unreadable mode presents as 'permanent': never promise recoverable.
    """
    return _REMOVAL_MODE_OWNER_MAP.get(str(mode or "").strip().lower(), "permanent")

# Owner-safe last_error sentences (fixed set, no internals leak).
_REMOVAL_SAFE_ERRORS: dict[str, str] = {
    "driver_failed": "The removal could not advance to the next phase.",
    "cancel_refused": "The removal has already acted on content and can only be completed, not undone.",
    "restore_no_copy": "No complete retained copy is available for restoration.",
    "digest_mismatch": "The consequences digest does not match the current state.",
    "internal": "An unexpected condition prevented the operation from completing.",
    "start_refused": "The removal could not be started.",
    "restore_failed": "The retained copy could not be restored.",
    "permanent_not_confirmed": "The permanent deletion was not confirmed; nothing was made permanent.",
}


def _project_lifecycle_revision(
    conn: sqlite3.Connection, ctx: OwnerContext, project_id: str,
) -> int:
    """Return the monotonic effective lifecycle generation for one Project.

    A confirmation timeout is silence rather than an owner decision.  It is
    intentionally retryable under the same idempotency key, so it must not
    advance the optimistic revision that guards that exact retry.  Reading
    and classifying the small receipt set also handles rows migrated from an
    earlier schema where every terminal denial was initially marked as a
    generation.
    """
    columns = {
        str(row[1])
        for row in conn.execute("PRAGMA table_info(owner_workspace_receipts)")
    }
    if "terminal_generation" in columns:
        generation_filter = "AND terminal_generation > 0"
    else:
        # A read-only Workspace request can be the first request after an
        # upgrade, before any mutation has opened projects.db for migration.
        # Mirror _ensure_schema() by treating legacy terminal lifecycle rows as
        # generations while keeping this projection read-only. The first later
        # mutation will add the durable marker normally.
        generation_filter = "AND status IN ('committed', 'denied')"
    legacy_digests = tuple(
        _digest({"project_id": project_id, "action": action})
        for action in _OWNER_PROJECT_LIFECYCLE_ACTIONS
    )
    legacy_digest_placeholders = ", ".join("?" for _ in legacy_digests)
    rows = conn.execute(
        "SELECT * FROM owner_workspace_receipts "
        "WHERE actor = ? AND profile = ? "
        "AND (project_id = ? OR (project_id IS NULL AND request_digest IN ("
        f"{legacy_digest_placeholders}))) "
        "AND operation IN ('owner_project_lifecycle', 'owner_project_removal') "
        f"{generation_filter}",
        (ctx.actor, ctx.profile, project_id, *legacy_digests),
    ).fetchall()
    return sum(1 for row in rows if not _is_retryable_confirmation_timeout(row))


def list_committed_projects(
    ctx: OwnerContext, *, lifecycle_revision: bool = False,
    removal_state: bool = False, board_counts: bool = False,
    project_last_change: bool = False,
) -> list[dict]:
    """Read-only projection of projects proven by committed owner receipts.

    ``board_counts`` adds each item's snapshot ``board.counts`` and
    ``board.total``, or None for a Project whose board cannot be counted.
    ``project_last_change`` adds each item's ``last_changed_at``, see
    ``_listed_last_change``.

    Empty means EMPTY. An absent ``projects.db`` is the only state that
    projects as "there are no Projects yet"; a database that exists but cannot
    be opened, is missing this projection's tables, holds a committed receipt
    whose result cannot be read, names a Project that is not there, or names a
    board whose ownership cannot be verified all raise ``snapshot_unavailable``.
    Answering any of those with an empty list told the owner their Projects
    were gone during an authority outage, and invited a caller to plan new work
    as though nothing existed.
    """
    path = projects_db.projects_db_path()
    if not path.is_file():
        return []

    conn = _open_read_only_sqlite(path, label="projects.db")

    try:
        try:
            tables = {
                row["name"]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table' "
                    "AND name IN ('projects', 'owner_workspace_receipts')"
                )
            }
            if "owner_workspace_receipts" not in tables:
                # The receipt table is created by the first owner operation
                # (see ``_ensure_schema``), so its absence really is "no owner
                # authority has ever been written here" — genuinely empty.
                return []
            if "projects" not in tables:
                raise OwnerWorkspaceError(
                    "snapshot_unavailable", "projects.db schema is unavailable"
                )
            receipts = conn.execute(
                "SELECT operation, result_json FROM owner_workspace_receipts "
                "WHERE actor = ? AND profile = ? AND status = 'committed' "
                "AND operation IN ('owner_workspace_bootstrap', 'owner_task_graph_commit') "
                "ORDER BY updated_at ASC",
                (ctx.actor, ctx.profile),
            ).fetchall()
        except sqlite3.Error as exc:
            raise OwnerWorkspaceError(
                "snapshot_unavailable", "the Project list could not be read"
            ) from exc

        project_ids: list[str] = []
        for receipt in receipts:
            # One strict validator, shared with the ownership check and native
            # crash recovery. A committed receipt nobody can read — including
            # one whose ``project_id`` is missing or empty — is not evidence of
            # "no Project"; it is unreadable authority, and skipping it is what
            # let corrupt authority become an authoritative empty Project list.
            try:
                committed = decode_committed_owner_receipt(
                    receipt["result_json"], str(receipt["operation"]),
                )
            except OwnerReceiptUnreadable as exc:
                raise OwnerWorkspaceError(
                    "snapshot_unavailable",
                    "a committed Project record could not be read",
                ) from exc
            project_id = committed["project_id"].strip()
            if project_id not in project_ids:
                project_ids.append(project_id)

        projects: list[dict] = []
        for project_id in project_ids:
            try:
                row = conn.execute(
                    "SELECT id, slug, name, description, board_slug, archived, "
                    "primary_path FROM projects WHERE id = ?",
                    (project_id,),
                ).fetchone()
            except sqlite3.Error as exc:
                raise OwnerWorkspaceError(
                    "snapshot_unavailable", "the Project could not be read"
                ) from exc
            if row is None or not row["board_slug"]:
                raise OwnerWorkspaceError(
                    "snapshot_unavailable",
                    "a committed Project is not in projects.db",
                )
            try:
                _assert_board_ownership(row["board_slug"], project_id)
            except OwnerWorkspaceError as exc:
                raise OwnerWorkspaceError(
                    "snapshot_unavailable",
                    "the Project board ownership could not be verified",
                ) from exc
            projection = {
                "project_id": row["id"],
                "slug": row["slug"],
                "name": owner_project_name(row["name"]),
                "description": row["description"],
                "board": row["board_slug"],
                "archived": bool(row["archived"]),
                # A Project without a repository folder cannot scope file
                # ownership; the planner must know that before it proposes.
                "has_repository": bool(row["primary_path"]),
            }
            if lifecycle_revision:
                projection["lifecycle_revision"] = _project_lifecycle_revision(
                    conn, ctx, project_id,
                )
            if removal_state:
                projection["removal_state"] = _project_removal_state(
                    conn, project_id, row["board_slug"],
                )
            if board_counts:
                projection["board_counts"] = _listed_board_counts(
                    row["board_slug"], project_id,
                )
            if project_last_change:
                projection["last_changed_at"] = _listed_last_change(
                    row["board_slug"], project_id,
                )
            projects.append(projection)
        return projects
    finally:
        conn.close()


def _listed_board_path(board_slug: str) -> Path:
    return (
        kanban_db.kanban_home() / "kanban.db"
        if board_slug == kanban_db.DEFAULT_BOARD
        else kanban_db.board_dir(board_slug) / "kanban.db"
    )


def _listed_board_counts(board_slug: str, project_id: str) -> Optional[dict]:
    """The snapshot's ``board.counts`` and ``board.total``, or None when uncountable."""
    board_path = _listed_board_path(board_slug)
    try:
        conn = _open_read_only_sqlite(board_path, label="kanban.db")
        try:
            counts, total = _owner_board_counts(conn, project_id)
        finally:
            conn.close()
    except (OSError, sqlite3.Error, OwnerWorkspaceError):
        return None
    return {"counts": counts, "total": total}


def _listed_last_change(board_slug: str, project_id: str) -> Optional[int]:
    """When this Project's own board last changed, in whole epoch seconds, or None.

    The newest of the Project's work tasks' ``created_at``, ``started_at`` and
    ``completed_at`` and of those tasks' ``task_events`` times, taken from the
    board's own file read-only. The scope is the one ``board_counts`` counts:
    ``project_id`` and ``task_kind = 'work'``, archived tasks included. A
    ``heartbeat`` event is worker liveness, not a change of the task, as in
    ``owner_plan_task_revision``, so it is left out. None when the board cannot
    be read, and also when it holds no work task of the Project.
    """
    try:
        conn = _open_read_only_sqlite(_listed_board_path(board_slug), label="kanban.db")
        try:
            newest = conn.execute(
                "SELECT MAX(at) FROM ("
                "SELECT MAX(created_at, COALESCE(started_at, created_at), "
                "COALESCE(completed_at, created_at)) AS at FROM tasks "
                "WHERE project_id = ? AND task_kind = 'work' "
                "UNION ALL SELECT e.created_at FROM task_events e "
                "JOIN tasks t ON t.id = e.task_id "
                "WHERE t.project_id = ? AND t.task_kind = 'work' AND e.kind != 'heartbeat')",
                (project_id, project_id),
            ).fetchone()[0]
        finally:
            conn.close()
    except (OSError, sqlite3.Error, OwnerWorkspaceError):
        return None
    return None if newest is None else int(newest)


_OWNER_TASK_RECEIPT_OPERATIONS = (
    "owner_workspace_bootstrap",
    "owner_task_graph_commit",
    "owner_project_plan_commit",
)
# The exact result keys under which each committed receipt records the tasks IT
# owns. Nothing else is owner-kernel work: a card a human added to the same
# board appears in no receipt and is deliberately left alone.
_OWNER_TASK_RECEIPT_KEYS = (
    "task_id",
    "root_task_id",
    "task_ids",
    "created_task_ids",
    "affected_task_ids",
)
# Which of those keys a SUCCESSFUL receipt of each operation must carry, per
# operation. A committed successful receipt that cannot prove the work it owns
# is not evidence of "no owner work" — it is an unreadable authority, so the
# caller fails closed. An empty list is fine (a plan that only edited existing
# tasks created none); a MISSING or malformed key is not.
_OWNER_TASK_RECEIPT_REQUIRED_KEYS = {
    "owner_workspace_bootstrap": ("task_id",),
    "owner_task_graph_commit": ("root_task_id", "task_ids"),
    "owner_project_plan_commit": ("created_task_ids", "affected_task_ids"),
}
# Explicit terminal non-success errors that legitimately own no tasks. Only
# these may contribute nothing.
_OWNER_RECEIPT_EMPTY_ERRORS = frozenset({"conflict", "noop", "no_op", "denied"})


def owner_executor_home():
    """The canonical owner-executor HERMES_HOME, ignoring any profile override.

    Owner receipts are committed by the sole owner-facing coordinator under its
    own ``projects.db``. A route change for a NAMED role scopes HERMES_HOME to
    that role's profile home, so resolving the receipt store from the ambient
    home would scan a different (usually empty) database and silently fence
    nothing. ``get_profile_dir('default')`` resolves against the hermes root
    rather than the context-local override, which is exactly the invariance
    needed here.
    """
    from hermes_cli.profiles import get_profile_dir

    return get_profile_dir("default")


@contextlib.contextmanager
def _owner_executor_scope():
    """Scope reads to the canonical owner-executor store for this block."""
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    token = set_hermes_home_override(str(owner_executor_home()))
    try:
        yield
    finally:
        reset_hermes_home_override(token)


@contextlib.contextmanager
def owner_project_store():
    """Scope this block to the store of the owner's committed Projects, the one the native route reads.

    A ``/p/<profile>/`` request runs under that profile's home, whose own
    ``projects.db`` holds none of the owner's committed Projects. The native
    route runs under the process home, so inside this block the owner and the
    Project store resolve as they do there.
    """
    from hermes_constants import get_process_hermes_home, reset_hermes_home_override, set_hermes_home_override

    token = set_hermes_home_override(str(get_process_hermes_home()))
    try:
        yield
    finally:
        reset_hermes_home_override(token)


def _receipt_unreadable(detail: str) -> OwnerWorkspaceError:
    return OwnerWorkspaceError("execution_state_busy", detail)


def _owner_receipt_owned_ids(operation: str, result: Any) -> Optional[set[str]]:
    """Return the task ids one committed receipt proves it owns.

    ``None`` means "this receipt is an explicit terminal no-op/conflict and
    owns nothing", which is the only legitimate way for a committed receipt to
    contribute no tasks. Every other shape must prove, per operation, exactly
    which work it created; anything that cannot raises, because treating it as
    empty would let a settings change run over work it cannot see.
    """
    if not isinstance(result, dict) or "ok" not in result:
        raise _receipt_unreadable(
            "an owner work receipt does not record a readable result"
        )
    if result["ok"] is not True:
        error = str(result.get("error") or "").strip().lower()
        if result["ok"] is False and error in _OWNER_RECEIPT_EMPTY_ERRORS:
            return None
        raise _receipt_unreadable(
            "an owner work receipt does not record a readable outcome"
        )
    required = _OWNER_TASK_RECEIPT_REQUIRED_KEYS.get(operation)
    if required is None:
        raise _receipt_unreadable(
            "an owner work receipt names an operation with no known shape"
        )
    owned: set[str] = set()
    for key in _OWNER_TASK_RECEIPT_KEYS:
        if key not in result:
            if key in required:
                raise _receipt_unreadable(
                    "an owner work receipt does not record the work it created"
                )
            continue
        value = result[key]
        if isinstance(value, str) and value.strip():
            owned.add(value.strip())
        elif isinstance(value, list) and all(
            isinstance(item, str) and item.strip() for item in value
        ):
            owned.update(item.strip() for item in value)
        else:
            raise _receipt_unreadable(
                "an owner work receipt records unreadable work identity"
            )
    return owned


def _owner_receipt_task_ids() -> dict[str, set[str]]:
    """Map board slug -> exact task ids proven created by committed receipts.

    Derived from the durable receipts themselves rather than from any public
    id or key prefix: a task belongs to the owner kernel only because a
    committed receipt records having created it. Read from the canonical
    owner-executor store (see :func:`owner_executor_home`), never from whatever
    profile the caller happens to be scoped to.

    Fails closed on every ambiguity — an unreadable store, a malformed
    successful receipt, a receipt whose project cannot be resolved, and a
    project whose board ownership cannot be proven all raise rather than
    reporting "no owner work", because that answer would let a settings change
    proceed over work it cannot see.
    """
    with _owner_executor_scope():
        path = projects_db.projects_db_path()
        if not path.is_file():
            # No projects.db at all: there are provably no owner Projects yet.
            return {}
        try:
            conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
            conn.row_factory = sqlite3.Row
        except sqlite3.Error as exc:
            raise _receipt_unreadable(
                "existing owner work could not be read before the change"
            ) from exc
        try:
            tables = {
                row["name"]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table' "
                    "AND name IN ('projects', 'owner_workspace_receipts')"
                )
            }
            if not tables & {"owner_workspace_receipts"}:
                # No receipt table means no committed owner receipt can exist.
                return {}
            if tables != {"projects", "owner_workspace_receipts"}:
                # Receipts exist but their Projects cannot be resolved.
                raise _receipt_unreadable(
                    "existing owner work could not be read before the change"
                )
            placeholders = ",".join("?" for _ in _OWNER_TASK_RECEIPT_OPERATIONS)
            by_project: dict[str, set[str]] = {}
            for receipt in conn.execute(
                "SELECT operation, project_id, result_json FROM owner_workspace_receipts "
                f"WHERE status = 'committed' AND operation IN ({placeholders})",
                _OWNER_TASK_RECEIPT_OPERATIONS,
            ):
                try:
                    result = json.loads(receipt["result_json"] or "null")
                except (TypeError, ValueError) as exc:
                    raise _receipt_unreadable(
                        "an owner work receipt could not be read before the change"
                    ) from exc
                owned = _owner_receipt_owned_ids(
                    str(receipt["operation"]), result
                )
                if owned is None:
                    continue
                project_id = str(result.get("project_id") or receipt["project_id"] or "")
                if not project_id:
                    raise _receipt_unreadable(
                        "an owner work receipt does not record which Project it belongs to"
                    )
                by_project.setdefault(project_id, set()).update(owned)

            boards: dict[str, set[str]] = {}
            for project_id, task_ids in by_project.items():
                row = conn.execute(
                    "SELECT board_slug FROM projects WHERE id = ?", (project_id,)
                ).fetchone()
                if row is None or not row["board_slug"]:
                    raise _receipt_unreadable(
                        "an owner work receipt does not resolve to a board"
                    )
                board_slug = str(row["board_slug"])
                if (
                    not kanban_db.board_exists(board_slug)
                    and _completed_removal_state(project_id) is not None
                ):
                    # The board is gone because the owner removed the
                    # Project for good. Its receipts still name tasks, but a
                    # removed board holds no owner work to pin, and opening
                    # the missing store would refuse the whole change.
                    continue
                # Ownership must be provable. An unprovable binding is not
                # "someone else's problem": it means this fence cannot tell
                # whose work these tasks are, so it must not proceed.
                _assert_board_ownership(board_slug, project_id)
                boards.setdefault(board_slug, set()).update(task_ids)
            return boards
        except sqlite3.Error as exc:
            raise _receipt_unreadable(
                "existing owner work could not be read before the change"
            ) from exc
        finally:
            conn.close()


# How long the fence waits for a board's dispatch lock before failing closed.
# Matches the owner pause/resume wait: long enough to ride out one in-flight
# tick's critical section, short enough that a settings change never hangs.
_FENCE_LOCK_WAIT_SECONDS = 5.0


@contextlib.contextmanager
def _fence_board_connection(board_slug: str):
    """Open one board for fencing while holding its native dispatch lock.

    The lock is the board's own dispatcher guard, so for as long as this is
    held no dispatcher tick on this board can be inside its critical section:
    no new claim starts and no worker spawns. Discovery and the pin therefore
    see the same rows, instead of a claim landing between "these are unlocked"
    and "these are now pinned".

    Acquired UNDER the caller's profile route lock, in sorted board order, and
    never the other way around, so the guards cannot deadlock. Fails closed on
    a busy lock — the caller must not write a route change it could not fence.
    """
    with contextlib.ExitStack() as stack:
        try:
            stack.enter_context(
                kanban_db.board_dispatch_lock(
                    board_slug, wait_seconds=_FENCE_LOCK_WAIT_SECONDS
                )
            )
            conn = stack.enter_context(
                contextlib.closing(kanban_db.connect(board=board_slug))
            )
        except (OSError, TimeoutError, sqlite3.Error) as exc:
            raise OwnerWorkspaceError(
                "execution_state_busy",
                "existing owner work could not be pinned before the change",
            ) from exc
        yield conn


def _owner_tasks_for_role(
    conn: sqlite3.Connection, task_ids: set[str], assignee: str
) -> list[str]:
    """Narrow receipt-created ids to the ones this role currently holds."""
    if not task_ids:
        return []
    ordered = sorted(task_ids)
    placeholders = ",".join("?" for _ in ordered)
    rows = conn.execute(
        f"SELECT id FROM tasks WHERE id IN ({placeholders}) "
        "AND assignee = ? AND task_kind = 'work'",
        (*ordered, assignee),
    ).fetchall()
    return [str(row["id"]) for row in rows]


def fence_effective_task_routes(profile: str) -> list[str]:
    """Freeze owner work on an exact approved route, before a route change.

    Provider selection rewrites a role's native route, which is part of the
    *effective* route of every owner task that does not already carry an exact
    owner-approved lock. Called immediately ahead of that write — under the same
    serialization as the write (see :func:`profile_route_lock`) — this pins each
    exposed task's route so a settings change can only ever affect newly
    approved work.

    EVERY receipt-owned executable task this role holds is covered, including
    one that already names a model, provider and effort but carries no lock:
    "fully specified" is not the same as "owner-approved", and an unlocked
    executable owner task must never be dispatchable as ordinary work. A task
    whose completed route is not an admitted authority cannot be pinned at all,
    so it is parked in the native blocked column with a re-approval
    requirement rather than left runnable.

    Only tasks a committed owner receipt records having created, and that this
    role currently holds, are touched; manual and non-Raphael Kanban cards are
    never mutated, so a role with no such work is a no-op and needs no route
    read at all. When there IS such work it fails closed: if the role's current
    route cannot be read and validated the caller must not write, because those
    tasks would otherwise silently inherit the new route. Returns the pinned
    ids.

    Work that is ALREADY claimed or running cannot be fenced at all: a worker
    is executing under the authority the row carries right now, and rewriting
    its route columns underneath it would neither stop that process nor
    re-authorize it. The whole change is refused (``execution_state_busy``) so
    a stale claim can never launch or continue under changed authority.

    Every board's native dispatch lock is held — in sorted slug order, under
    the caller's profile route lock — across discovery, the active-work check,
    the route read and the pin, so no dispatcher tick can claim or spawn in
    between. Any failure propagates before the caller's config write, so the
    profile is left untouched and the caller's own rollback still applies.
    """
    boards = _owner_receipt_task_ids()
    if not boards:
        return []

    pinned: list[str] = []
    with contextlib.ExitStack() as stack:
        exposed: list[tuple[sqlite3.Connection, list[str]]] = []
        for board_slug in sorted(boards):
            conn = stack.enter_context(_fence_board_connection(board_slug))
            try:
                candidates = _owner_tasks_for_role(conn, boards[board_slug], profile)
                if not kanban_db.count_unpinned_owner_tasks(conn, task_ids=candidates):
                    continue
                active = kanban_db.list_active_unpinned_owner_tasks(
                    conn, task_ids=candidates,
                )
            except sqlite3.Error as exc:
                raise OwnerWorkspaceError(
                    "execution_state_busy",
                    "existing owner work could not be read before the change",
                ) from exc
            if active:
                raise OwnerWorkspaceError(
                    "execution_state_busy",
                    "some of this role's existing work is running right now; "
                    "try this change again once it has finished",
                )
            exposed.append((conn, candidates))
        if not exposed:
            return []

        try:
            route = configured_assignment_for(profile)
        except (ValueError, OSError) as exc:
            raise OwnerWorkspaceError(
                "invalid_model_route",
                "the role's current route could not be confirmed before the change",
            ) from exc

        for conn, candidates in exposed:
            try:
                pinned.extend(
                    kanban_db.pin_effective_task_routes(
                        conn,
                        task_ids=candidates,
                        model=route.model,
                        provider=route.provider,
                        reasoning_effort=route.reasoning_effort,
                    )
                )
            except (ValueError, sqlite3.Error) as exc:
                raise OwnerWorkspaceError(
                    "invalid_model_route",
                    "existing owner work could not be pinned before the change",
                ) from exc
    return pinned


@contextlib.contextmanager
def profile_route_lock(profile: str):
    """Hold the cross-process lock that orders one profile's route changes.

    Every surface that can move a role's model, provider, effort or fallback
    policy — the Models endpoint, ``/api/model/set``, the config editors, the
    CLI, ``/model``, ``/reasoning``, the TUI and setup — takes this lock, so
    the pre-read, the compare-and-swap, the policy validation, the legacy fence
    and the write itself cannot interleave with another writer's. It is a
    kernel-held file lock keyed on the profile, not an in-process mutex, so
    concurrent dashboard, CLI and worker processes are ordered too. Fails
    closed: with no lock there is no write.

    The caller owns the ordering INSIDE the lock (see
    ``hermes_cli.config.profile_route_write``), because a compare-and-swap has
    to see the same state the validation and the fence do.
    """
    canonical = str(profile or "").strip().lower() or "default"
    with _global_guard(f"profile-route-{canonical}", label="profile route"):
        yield


_OWNER_PROJECT_COLUMNS = (
    "triage", "todo", "scheduled", "ready", "running", "blocked", "review", "done",
)
_OWNER_PROJECT_MAX_TASKS = 200
_OWNER_PROJECT_MAX_ATTACHMENTS = 200
_OWNER_PROJECT_MAX_RUNS = 50
_OWNER_PROJECT_MAX_WORKERS = 100

# The named response capability a snapshot reader opts into to receive a run's
# own sanitized task title and its per-exact-task-id retry fact.
#
# The default projection stays the three-key run shape the first owner
# Workspace release validates as a closed schema, so deploying this Hermes
# ahead of the Workspace that understands the added keys cannot make a
# snapshot unreadable. Only a client that asks for this capability by name
# receives the wider run shape.
OWNER_PROJECT_RUN_CONTEXT_CAPABILITY = "run_task_context"
# A second, separately negotiated response contour for existing-Project
# planning. The ordinary snapshot keeps its historical closed schema; only a
# reader naming this capability receives the bounded planning DTO below.
OWNER_PROJECT_PLANNING_CONTEXT_CAPABILITY = "planning_context_v1"
# The same planning DTO at schema version 2, each task also carrying the owned
# paths its row stores. Version 1 stays exactly what the released Workspace
# reads; a reader naming both receives version 2. A card parked for review
# carries the scope its handover recorded, not its read-only row's.
OWNER_PROJECT_PLANNING_CONTEXT_V2_CAPABILITY = "planning_context_v2"
# A separately negotiated contour for what waits on the owner and why work
# stopped. Without it the snapshot and Decisions keep today's shape and
# selection exactly; only a reader naming it receives the waiting answers.
OWNER_WAITING_CAPABILITY = "owner_waiting_v1"
# A separately negotiated contour for work that waits for the AI provider.
# Without it every payload and sentence keeps today's shape exactly.
PROVIDER_WAIT_CAPABILITY = "provider_wait_v1"
# A separately negotiated contour for finished work still being delivered
# (card C5). Without it every card keeps today's shape exactly; only a reader
# naming it gets each card's ``delivery``: "delivering" or None.
DELIVERY_STATE_CAPABILITY = "delivery_state_v1"
# A separately negotiated contour for where a finished change was delivered.
# Without it every card keeps today's shape exactly; only a reader naming it
# gets each card's ``delivery_outcome``: what happened to its latest delivered
# change, with the repository, pull request and link, or None.
DELIVERY_OUTCOME_CAPABILITY = "delivery_outcome_v1"
# A separately negotiated contour for repeated attempts at the same work.
# Without it every card and run keeps today's shape exactly; only a reader
# naming it gets each card's and each run's ``work_item``: the key of the work
# it is an attempt at, and whether it is that work's current attempt.
WORK_ITEM_CAPABILITY = "work_item_v1"
# A separately negotiated contour for Raphael's own summary of a Project. The
# oldest owner reader validates a closed snapshot schema, so a new key may not
# appear unasked: without it the snapshot keeps today's shape exactly, and only
# a reader naming it gets ``raphael_summary``, or None while none is stored.
OWNER_PROJECT_SUMMARY_CAPABILITY = "project_summary"
# The separate brief is absent unless the reader asks for it.
OWNER_PROJECT_REVIEW_BRIEF_CAPABILITY = "project_review_brief"
# Closed suggestions have their own optional Decisions list.
OWNER_CLOSED_SUGGESTIONS_CAPABILITY = "closed_suggestions_v1"
# Planning clients request accepted advice separately from the visible brief.
OWNER_PROJECT_REVIEW_ADVICE_CAPABILITY = "project_review_advice_v1"
# A separately negotiated contour for the files a held card still needs from
# the owner (card C2 of the named inputs plan). Without it every Decision keeps
# today's keys exactly; only a reader naming it gets ``missing_inputs``.
OWNER_INPUT_UPLOAD_CAPABILITY = "owner_input_upload_v1"
# The same for a designer card's pictured options (card 2 of the design options plan): ``design_options`` and ``recent_design_choices``.
DESIGN_OPTIONS_CAPABILITY = "design_options_v1"
# The reader token that gates ``question`` on the Decisions list (owner answer plan, S10).
OWNER_ANSWER_CAPABILITY = "owner_answer_v1"
_OWNER_STOPPED_WORK_PROVIDER_WAIT = "provider_wait"
_OWNER_PROVIDER_WAITING_SUMMARY = (
    "Waiting for the AI provider. Work resumes by itself after {time} UTC."
)
_OWNER_PROVIDER_REFUSED_SUMMARY = (
    "The AI provider declined this work as worded. It waits for you."
)
_OWNER_PROJECT_PLANNING_STATUSES = (
    "triage", "todo", "scheduled", "ready", "running", "blocked", "review",
)
_OWNER_PROJECT_TERMINAL_STATUSES = ("done", "archived")
_OWNER_PROJECT_MAX_VISIBLE_LINKS = _OWNER_PROJECT_MAX_TASKS * 64
_OWNER_PROJECT_MEDIA_TYPE_RE = re.compile(
    r"^[A-Za-z0-9!#$&^_.+-]+/[A-Za-z0-9!#$&^_.+-]+$"
)
_OWNER_RUNTIME_VALUE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")
_OWNER_UNKNOWN_RUNTIME = {
    "state": "unknown",
    "summary": "This record does not contain an authoritative model route.",
}
_OWNER_UNKNOWN_COST = {
    "state": "unknown",
    "summary": "This record does not contain an authoritative cost.",
}


def shown_file_name(raw: str) -> str:
    """The name of a stored file as the owner reads it: every printable character stays, so two names that differ in an
    ordinary sign stay different. A quote, a slash and each invisible or control character becomes ``_``, because they
    end a header value or a path. An HTTP header takes ASCII only: use :func:`header_file_name` there."""
    name = raw or ""
    # Old rows can contain a path. Never expose its parent directories.
    if name.startswith(("/", "./", "../")):
        name = Path(name).name
    shown = "".join(
        char if char.isprintable() and char not in "\"/\\\u034f\u115f\u1160\u2800\u3164\uffa0" else "_"
        for char in name
    )
    return shown if shown.strip(" .") else "attachment"


def header_file_name(shown: str) -> str:
    """*shown* for ``filename="..."`` of a Content-Disposition header: every character outside a small ASCII set is ``_``."""
    return re.sub(r"[^A-Za-z0-9._ -]", "_", shown)


def _owner_project_attachment_projection(row: sqlite3.Row) -> dict:
    filename = shown_file_name(str(row["filename"] or ""))
    media_type = str(row["content_type"] or "").strip()
    if not _OWNER_PROJECT_MEDIA_TYPE_RE.fullmatch(media_type):
        media_type = "application/octet-stream"
    return {
        "id": str(row["id"]),
        "filename": filename,
        "media_type": media_type,
        "size": int(row["size"] or 0),
        "created_at": _owner_timestamp(row["created_at"]),
        # The native original this row was copied from, so the owner surface
        # can show one document instead of one per sandbox that pulled it.
        "source_attachment_id": (
            str(row["source_attachment_id"]) if row["source_attachment_id"] else None
        ),
    }


def _owner_runtime_value(value: object) -> Optional[str]:
    if not isinstance(value, str):
        return None
    clean = value.strip()
    return clean if _OWNER_RUNTIME_VALUE_RE.fullmatch(clean) else None


_OWNER_TASK_PIN_COLUMNS = (
    "assignee",
    "provider_override",
    "model_override",
    "reasoning_effort",
    "execution_tier",
    "model_policy_lock",
)


def owner_task_pin_select(conn: sqlite3.Connection, alias: str) -> str:
    """Return the pin columns this database actually has, as a SELECT tail.

    Read-only owner projections must never assume a board has been migrated:
    an older ``kanban.db`` genuinely cannot carry a lock, so omitting the
    missing columns projects those tasks as unlocked — without a schema write
    hidden inside a GET.

    Two things are NOT tolerated. A schema read that fails is not evidence that
    a board is old: it means this projection cannot know whether a lock exists,
    so it raises ``snapshot_unavailable``. And a board that HAS
    ``model_policy_lock`` but is missing any column the lock's digest binds
    cannot prove a pin either, so the lock column is still projected and the
    pin reads back as invalid/unknown rather than as unlocked.

    The card's switch record (:func:`owner_retry_route.keep_switch`) is
    projected too, as ``owner_switch_`` columns, when the board has the store;
    the check never creates it.
    """
    store = owner_retry_route._RUN_PINS
    try:
        present = {
            str(row[1])
            for row in conn.execute("PRAGMA table_info(tasks)")
        }
        switches = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (store,),
        ).fetchone() is not None
    except sqlite3.Error as exc:
        raise OwnerWorkspaceError(
            "snapshot_unavailable",
            "this Project's work could not be read right now",
        ) from exc
    if "model_policy_lock" not in present:
        # Without the lock column there is no pin to project at all.
        return ""
    selected = [
        column for column in _OWNER_TASK_PIN_COLUMNS if column in present
    ]
    tail = "".join(f", {alias}.{column}" for column in selected)
    if not switches:
        return tail
    return tail + "".join(
        f", (SELECT {store}.{column} FROM {store} WHERE {store}.task_id = {alias}.id)"
        f" AS owner_switch_{column}"
        for column in ("held_run_id", *_OWNER_TASK_PIN_COLUMNS)
    )


@dataclass(frozen=True)
class OwnerTaskRoutePin:
    """One task's persisted route authority, or the fact that it is broken.

    ``valid`` False is deliberately NOT the same as "no pin": a task carrying a
    lock this build cannot validate has unknown routing, so every projection
    must report unknown rather than fall back to the looser role-level check
    that an unlocked task legitimately uses.
    """

    valid: bool
    profile: str = ""
    provider: str = ""
    model: str = ""
    reasoning_effort: str = ""


@dataclass(frozen=True)
class OwnerRouteSwitch:
    """A switched card's one switch record beside its present pin.

    :func:`_owner_project_run_receipt` checks a run of the card before
    ``held_run_id`` against no pin, the held run against ``previous`` (the pin
    before the switch) and a later run against ``present``.
    """

    held_run_id: int
    previous: Optional[OwnerTaskRoutePin]
    present: Optional[OwnerTaskRoutePin]


def owner_task_route_pin(row: Any) -> OwnerTaskRoutePin | OwnerRouteSwitch | None:
    """Return the task's pin, or its :class:`OwnerRouteSwitch` when ``row`` carries a switch record.

    Both pins are read by :func:`_owner_route_pin`, the same check.
    """
    present = _owner_route_pin(row)
    try:
        held_run_id = row["owner_switch_held_run_id"]
    except (IndexError, KeyError, TypeError):
        return present
    if held_run_id is None:
        return present
    previous = _owner_route_pin({
        column: row[f"owner_switch_{column}"] for column in _OWNER_TASK_PIN_COLUMNS
    })
    return OwnerRouteSwitch(int(held_run_id), previous, present)


def _owner_route_pin(row: Any) -> Optional[OwnerTaskRoutePin]:
    """Return one task's persisted route authority, or None when unlocked.

    ``None`` only for a row that cannot carry a lock at all (a pre-lock schema,
    projected without the lock column) or that carries none — an ordinary,
    manual, or pre-lock task, which keeps the older role-level check. A lock
    that does not validate against this build's policy for this exact
    assignee/provider/model/effort/tier returns an INVALID pin, and so does a
    lock whose bound columns are not all present: a partially migrated row
    proves nothing, and must never read as unlocked.
    """
    try:
        lock = row["model_policy_lock"]
    except (IndexError, KeyError, TypeError):
        # The row was projected without the lock column at all: this schema
        # cannot carry a lock, so the task is genuinely unlocked.
        return None
    if not lock:
        return None
    try:
        profile = str(row["assignee"] or "").strip()
        provider = str(row["provider_override"] or "").strip()
        model = str(row["model_override"] or "").strip()
        effort = str(row["reasoning_effort"] or "").strip().lower()
    except (IndexError, KeyError, TypeError):
        # Locked, but the digest's bound columns are not all here: unprovable.
        return OwnerTaskRoutePin(valid=False)
    if kanban_db.task_policy_lock_error(row):
        return OwnerTaskRoutePin(valid=False)
    return OwnerTaskRoutePin(
        valid=True,
        profile=profile,
        provider=provider,
        model=model,
        reasoning_effort=effort,
    )


_OWNER_RUNTIME_RECEIPT_VERSIONS = (2, 3)
# The capability object arrived with receipt version 3. The reader re-bounds
# every list it projects: a receipt is data, and a list that grew past this
# bound is reported as truncated rather than passed through whole.
_OWNER_CAPABILITY_VERSION = 3
_OWNER_CAPABILITY_MAX_NAMES = 40
_OWNER_CAPABILITY_SOURCES = ("session-tool-calls", "unavailable")
# Capability names carry underscores (``kanban_complete``, ``skill_view``),
# unlike the route identity values ``_OWNER_RUNTIME_VALUE_RE`` matches.
_OWNER_CAPABILITY_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/_-]{0,79}$")


def _owner_capability_value(value: object) -> Optional[str]:
    if not isinstance(value, str):
        return None
    clean = value.strip()
    return clean if _OWNER_CAPABILITY_NAME_RE.fullmatch(clean) else None


def _owner_capability_names(value: object) -> tuple[list, bool]:
    """Project one capability list, re-bounded, with its truncation flag."""
    if not isinstance(value, list):
        return [], False
    names = sorted({
        name for name in (_owner_capability_value(item) for item in value) if name
    })
    return names[:_OWNER_CAPABILITY_MAX_NAMES], len(names) > _OWNER_CAPABILITY_MAX_NAMES


def _owner_project_capability(raw: dict) -> Optional[dict]:
    """Project the receipt\u2019s capability object, or None when it proves nothing."""
    if raw.get("schema_version") != _OWNER_CAPABILITY_VERSION:
        return None
    capability = raw.get("capability")
    if not isinstance(capability, dict):
        return None
    source = _owner_runtime_value(capability.get("source"))
    if source not in _OWNER_CAPABILITY_SOURCES:
        return None
    skills, skills_cut = _owner_capability_names(capability.get("skills"))
    tools, tools_cut = _owner_capability_names(capability.get("tools"))
    connections, connections_cut = _owner_capability_names(capability.get("connections"))
    return {
        "state": "known" if source == "session-tool-calls" else "unknown",
        "skills": skills,
        "skills_truncated": skills_cut or capability.get("skills_truncated") is True,
        "tools": tools,
        "tools_truncated": tools_cut or capability.get("tools_truncated") is True,
        "connections": connections,
        "connections_truncated": (
            connections_cut or capability.get("connections_truncated") is True
        ),
        "truncated": (
            skills_cut or tools_cut or connections_cut
            or capability.get("truncated") is True
        ),
    }


def _owner_project_runtime_and_cost(
    run: kanban_db.Run, task_pin: Optional[OwnerTaskRoutePin],
) -> tuple[dict, dict]:
    metadata = run.metadata if isinstance(run.metadata, dict) else {}
    raw = metadata.get("runtime_receipt")
    # Versions 2 and 3 carry the same route-and-cost keys; 3 adds the bounded
    # capability object, read below. Accepting both keeps historical receipts
    # readable and keeps this reader in step with the writer’s bump.
    if not isinstance(raw, dict) or raw.get("schema_version") not in _OWNER_RUNTIME_RECEIPT_VERSIONS:
        return dict(_OWNER_UNKNOWN_RUNTIME), dict(_OWNER_UNKNOWN_COST)

    engine = _owner_runtime_value(raw.get("engine"))
    profile = _owner_runtime_value(raw.get("profile"))
    provider = _owner_runtime_value(raw.get("provider"))
    model = _owner_runtime_value(raw.get("model"))
    effort = _owner_runtime_value(raw.get("reasoning_effort"))
    evidence = _owner_runtime_value(raw.get("route_evidence"))
    if (
        engine != "hermes"
        or profile != run.profile
        or not provider
        or not model
        or not effort
        or evidence not in {"dominant-session-usage", "session-row"}
    ):
        return dict(_OWNER_UNKNOWN_RUNTIME), dict(_OWNER_UNKNOWN_COST)
    if task_pin is not None:
        # A policy-locked task is answerable to its OWN pinned authority, not
        # to any route the role happens to admit: a run that used an admitted
        # but different model is exactly the silent switch this receipt must
        # catch. An invalid lock proves nothing at all, so it reads as unknown.
        if not task_pin.valid or (profile, provider, model, effort.lower()) != (
            task_pin.profile,
            task_pin.provider,
            task_pin.model,
            task_pin.reasoning_effort,
        ):
            return dict(_OWNER_UNKNOWN_RUNTIME), dict(_OWNER_UNKNOWN_COST)
    else:
        try:
            validate_raphael_model_assignment(
                profile,
                provider,
                model,
                effort,
                disable_fallbacks=True,
            )
        except ValueError:
            return dict(_OWNER_UNKNOWN_RUNTIME), dict(_OWNER_UNKNOWN_COST)

    runtime = {
        "state": "known",
        "engine": engine,
        "profile": profile,
        "provider": provider,
        "model": model,
        "reasoning_effort": effort,
    }
    capability = _owner_project_capability(raw)
    if capability is not None:
        runtime["capability"] = capability
    cost = raw.get("cost")
    if not isinstance(cost, dict):
        return runtime, dict(_OWNER_UNKNOWN_COST)
    state = _owner_runtime_value(cost.get("state"))
    currency = _owner_runtime_value(cost.get("currency"))
    scope = _owner_runtime_value(cost.get("scope"))
    amount = cost.get("amount")
    if (
        state not in {"estimated", "exact", "reported", "included"}
        or currency != "USD"
        or scope != "dominant-main-route"
        or isinstance(amount, bool)
        or not isinstance(amount, (int, float))
        or not math.isfinite(float(amount))
        or float(amount) < 0
        or float(amount) > 1_000_000
    ):
        return runtime, dict(_OWNER_UNKNOWN_COST)
    summary = {
        "estimated": "Estimated model usage for this recorded route.",
        "exact": "Recorded model usage cost for this route.",
        "reported": "Provider-reported model usage cost for this route.",
        "included": "Included in the connected provider plan.",
    }[state]
    return runtime, {
        "state": state,
        "currency": "USD",
        "amount": round(float(amount), 8),
        "summary": summary,
    }


def _owner_rate_limited_summary(run: kanban_db.Run) -> str:
    """Say that the provider's usage limit stopped the run and that it restarts by itself.

    Names the reset in UTC only when the run carries a believable one.
    """
    reset = kanban_db.recorded_rate_limit_reset(
        run.metadata,
        anchor=run.ended_at if run.ended_at is not None else run.started_at,
    )
    if reset is None:
        return "Work stopped at the AI provider's usage limit and will start again by itself."
    when = datetime.fromtimestamp(reset, timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return (
        "Work stopped at the AI provider's usage limit and will start again "
        f"by itself after {when}."
    )


def _owner_project_run_receipt(
    run: kanban_db.Run,
    task_pin: OwnerTaskRoutePin | OwnerRouteSwitch | None,
    *,
    owner_retry_reason: Any = None,
    stop_reason: str | None = None,
    owner_waiting: bool = False,
    provider_wait: bool = False,
    provider_resume_at: Optional[int] = None,
) -> dict:
    """Project one run for the owner.

    ``provider_wait`` is set only for a reader that named
    ``PROVIDER_WAIT_CAPABILITY``: a provider-refused run then says so, and the
    run a card waits on after a provider limit reads ``waiting`` until
    ``provider_resume_at``, the moment its hold ends. The caller passes that
    moment only for such a run while the dispatcher still holds it; any other
    run reads as it does today.

    ``owner_retry_reason`` is the reason the owner gave for retrying THIS
    exact run — resolved by the caller from an ``owner_retry`` event bound to
    this run's own id, never from a run that merely belongs to the same task
    or happened nearby. The key is present only when such a reason genuinely
    exists for this run: a run nobody retried carries no ``owner_retry`` block
    at all, so absent reads as absent and no reader inherits another run's
    reason.

    ``owner_waiting`` is set only for a reader that named
    ``OWNER_WAITING_CAPABILITY``: a review that asked for changes then reads
    as rework rather than stopped work, and a blocked run carries the
    owner-safe ``stop_reason`` from its own stop event.

    A ``task_pin`` that is an :class:`OwnerRouteSwitch` gives this run its pin
    by the owner's table of 2026-11-27, for every reader: a run before the held
    run has no provable route, the held run is checked against the switch
    record's pin and a later run against the card's present pin.
    """
    if isinstance(task_pin, OwnerRouteSwitch):
        if run.id < task_pin.held_run_id:
            task_pin = OwnerTaskRoutePin(valid=False)
        elif run.id == task_pin.held_run_id:
            task_pin = task_pin.previous
        else:
            task_pin = task_pin.present
    outcome = (run.outcome or run.status or "").strip().lower()
    if run.status == "running":
        owner_outcome, summary = "running", "Work is still in progress."
    elif outcome in {"completed", "done"}:
        owner_outcome, summary = "completed", "Work finished."
    elif outcome == "review_requested":
        owner_outcome, summary = "completed", "Work finished and is awaiting review."
    elif outcome == "scheduled":
        owner_outcome, summary = "unknown", "Work is scheduled for later."
    elif outcome == "rate_limited" and provider_resume_at is not None:
        owner_outcome, summary = "waiting", _OWNER_PROVIDER_WAITING_SUMMARY.format(
            time=datetime.fromtimestamp(provider_resume_at, timezone.utc).strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
        )
    elif outcome == "rate_limited":
        owner_outcome, summary = "attention", _owner_rate_limited_summary(run)
    elif provider_wait and outcome == "provider_refused":
        owner_outcome, summary = "unknown", _OWNER_PROVIDER_REFUSED_SUMMARY
    elif outcome in {
        "blocked", "changes_requested", "crashed", "gave_up",
        "reclaimed", "spawn_failed", "stale", "timed_out",
    }:
        owner_outcome, summary = "attention", "Work stopped and needs attention."
    else:
        owner_outcome, summary = "unknown", "The final outcome could not be confirmed."
    runtime, cost = _owner_project_runtime_and_cost(run, task_pin)
    receipt = {
        "outcome": owner_outcome,
        "summary": summary,
        "external_effect": {
            "state": "unknown",
            "summary": "This record does not confirm whether an external service changed.",
        },
        "runtime": runtime,
        "cost": cost,
        "evidence": {"state": "available", "kind": "project_activity"},
    }
    retry_reason = _owner_display_text(
        owner_retry_reason, limit=_OWNER_RETRY_REASON_LIMIT,
    ) if owner_retry_reason is not None else ""
    if retry_reason:
        receipt["owner_retry"] = {"state": "requested", "reason": retry_reason}
    if owner_waiting:
        if outcome == "changes_requested":
            receipt["summary"] = (
                "The review asked for changes; the work went back for rework."
            )
        elif outcome == "blocked":
            receipt["stop_reason"] = _wait_line(stop_reason) if stop_reason else "Work stopped and needs attention."
    return receipt


def _owner_project_run_projection(
    run: kanban_db.Run,
    task_title: Any,
    *,
    task_pin: OwnerTaskRoutePin | OwnerRouteSwitch | None,
    has_newer_run: bool,
    retry_origin: str = kanban_db.RETRY_ORIGIN_UNATTRIBUTED,
    run_context: bool,
    owner_retry_reason: Any = None,
    stop_reason: str | None = None,
    owner_waiting: bool = False,
    provider_wait: bool = False,
    provider_resume_at: Optional[int] = None,
) -> dict:
    """Project one run for the owner, carrying its retry fact but never its id.

    ``task_pin`` is the run's own task's persisted owner-approved route, so a
    recorded run that drifted off it reads as unknown rather than confirmed.

    ``owner_retry_reason`` is the reason the owner gave for retrying THIS run,
    bound by the run's own id; see :func:`_owner_project_run_receipt`.

    ``has_newer_run`` is decided by the caller from the exact native task id
    while it walks the newest-first run list — never from ``task_title``,
    which two genuinely distinct tasks may legitimately sanitize to. The id
    itself never crosses this boundary, so this boolean is the only way a
    consumer can know a later attempt at the same work exists.

    ``retry_origin`` is the honest ATTRIBUTION of that retry fact — one of
    ``kanban_db.RETRY_ORIGIN_NONE`` / ``_AUTOMATIC`` / ``_OWNER`` /
    ``_UNATTRIBUTED``, decided by :func:`kanban_db.run_retry_origins` from the
    kernel's own run outcomes and event history, never guessed here. It must
    agree with ``has_newer_run`` (``_NONE`` iff ``has_newer_run`` is False),
    which is why the caller passes both from the same walk.

    All three of those keys are withheld unless ``run_context`` is set: they
    are served only to a reader that named
    ``OWNER_PROJECT_RUN_CONTEXT_CAPABILITY``, so an older reader keeps the
    exact run shape it validates as a closed schema.
    """
    projection = {
        "started_at": _owner_timestamp(run.started_at),
        "finished_at": _owner_timestamp(run.ended_at),
        "receipt": _owner_project_run_receipt(
            run, task_pin, owner_retry_reason=owner_retry_reason, stop_reason=stop_reason,
            owner_waiting=owner_waiting, provider_wait=provider_wait,
            provider_resume_at=provider_resume_at,
        ),
    }
    if not run_context:
        return projection
    return {
        "task_title": owner_title(task_title),
        "has_newer_run": bool(has_newer_run),
        "retry_origin": retry_origin,
        **projection,
    }


def _run_stop_reasons(conn: sqlite3.Connection, rows: list, wait_texts: dict) -> dict[int, str]:
    """A later stop on the same card can have a different kind and question."""
    blocked = {row["id"]: row["task_id"] for row in rows if (row["outcome"] or row["status"]) == "blocked"}
    if not blocked:
        return {}
    reasons = {}
    # A later breaker stop also ends the question of an earlier blocked run.
    slots = ", ".join("?" for _ in blocked)
    latest = dict(conn.execute(
        "SELECT task_id, MAX(id) FROM task_events WHERE kind IN ('blocked', 'gave_up') "
        f"AND task_id IN ({slots}) GROUP BY task_id", list(blocked.values()),
    ))
    for task, event_id, run_id, raw, summary in conn.execute(
        "SELECT e.task_id, e.id, e.run_id, e.payload, r.summary FROM task_events e "
        "JOIN task_runs r ON r.id = e.run_id AND r.task_id = e.task_id "
        "WHERE e.kind IN ('blocked', 'block_loop_detected', 'dependency_wait') "
        f"AND e.run_id IN ({slots}) ORDER BY e.id",
        list(blocked),
    ):
        try:
            payload = json.loads(raw)
        except (ValueError, TypeError):
            continue
        if not isinstance(payload, dict):
            continue
        kind = payload.get("kind")
        if kind in ("needs_input", "capability"):
            if latest.get(task) == event_id and task in wait_texts:
                reasons[run_id] = wait_texts[task]
            else:
                reasons[run_id] = owner_questions.plain_wait_text(kind, payload.get("reason"))
        elif kind == "dependency":
            reasons[run_id] = "This work is waiting for other work to finish."
        elif kind == "transient":
            reasons[run_id] = owner_stop_reason(summary, fallback="Work stopped and needs attention.")
    return reasons


def _owner_run_retry_reasons(
    conn: sqlite3.Connection, run_ids: list,
) -> dict[int, str]:
    """Map each of ``run_ids`` that an owner retried to the reason they gave.

    The binding is the ``owner_retry`` event's own ``run_id``, which
    :func:`kanban_db.unblock_task` copies from the very event that recorded
    the stop — so a reason can only ever reach the attempt it was written
    about. Runs with no such event are simply absent from the map. A run
    retried more than once keeps the latest reason (ascending id, last write
    wins): that is the reason the owner most recently stated for it.

    The join re-proves in SQL that the named run is the event's own task's
    run. Nothing on the board can currently record an event against another
    task's run, and this read must not be the place that starts trusting it.
    """
    reasons: dict[int, str] = {}
    if not run_ids:
        return reasons
    slots = ",".join("?" for _ in run_ids)
    for row in conn.execute(
        "SELECT e.run_id AS run_id, e.payload AS payload FROM task_events e "
        "JOIN task_runs r ON r.id = e.run_id AND r.task_id = e.task_id "
        f"WHERE e.kind = ? AND e.run_id IN ({slots}) ORDER BY e.id ASC",
        (kanban_db.OWNER_RETRY_EVENT_KIND, *run_ids),
    ):
        try:
            payload = json.loads(row["payload"]) if row["payload"] else None
        except (json.JSONDecodeError, TypeError):
            payload = None
        reason = payload.get("reason") if isinstance(payload, dict) else None
        if isinstance(reason, str) and reason.strip():
            reasons[int(row["run_id"])] = reason
    return reasons


def _select_owner_project_task_rows(
    conn: sqlite3.Connection,
    project_id: str,
    *,
    include_archived: bool,
) -> tuple[list[sqlite3.Row], bool, bool]:
    """Select at most the task limit: live work, its linked work, newest finished.

    Returns ``(selected_rows, actionable_truncated, relations_truncated)``.
    ``include_archived=False`` keeps archived tasks out of every step.
    """
    archived_filter = "" if include_archived else " AND t.status != 'archived'"
    terminal_statuses = (
        _OWNER_PROJECT_TERMINAL_STATUSES
        if include_archived
        else tuple(s for s in _OWNER_PROJECT_TERMINAL_STATUSES if s != "archived")
    )
    status_slots = ",".join("?" for _ in _OWNER_PROJECT_PLANNING_STATUSES)
    actionable_rows = conn.execute(
        "SELECT * FROM tasks WHERE project_id = ? AND task_kind = 'work' "
        f"AND status IN ({status_slots}) "
        "ORDER BY priority DESC, created_at ASC, id ASC LIMIT ?",
        (
            project_id,
            *_OWNER_PROJECT_PLANNING_STATUSES,
            _OWNER_PROJECT_MAX_TASKS + 1,
        ),
    ).fetchall()
    actionable_truncated = len(actionable_rows) > _OWNER_PROJECT_MAX_TASKS
    selected_rows = list(actionable_rows[:_OWNER_PROJECT_MAX_TASKS])
    selected_ids = [str(row["id"]) for row in selected_rows]
    remaining = _OWNER_PROJECT_MAX_TASKS - len(selected_rows)
    relations_truncated = False

    if selected_ids:
        selected_slots = ",".join("?" for _ in selected_ids)
        related_rows = conn.execute(
            "SELECT t.* FROM tasks t WHERE t.project_id = ? "
            "AND t.task_kind = 'work' "
            "AND t.id IN ("
            f"SELECT parent_id FROM task_links WHERE child_id IN ({selected_slots}) "
            "UNION "
            f"SELECT child_id FROM task_links WHERE parent_id IN ({selected_slots})"
            ") "
            f"AND t.id NOT IN ({selected_slots})"
            + archived_filter
            + " ORDER BY COALESCE((SELECT MAX(e.created_at) FROM task_events e "
            "WHERE e.task_id = t.id), t.created_at) DESC, t.id DESC LIMIT ?",
            (
                project_id,
                *selected_ids,
                *selected_ids,
                *selected_ids,
                remaining + 1,
            ),
        ).fetchall()
        if len(related_rows) > remaining:
            relations_truncated = True
        selected_rows.extend(related_rows[:remaining])
        selected_ids = [str(row["id"]) for row in selected_rows]
        remaining = _OWNER_PROJECT_MAX_TASKS - len(selected_rows)

    if remaining > 0:
        terminal_slots = ",".join("?" for _ in terminal_statuses)
        exclusion = ""
        exclusion_params: tuple[object, ...] = ()
        if selected_ids:
            selected_slots = ",".join("?" for _ in selected_ids)
            exclusion = f" AND t.id NOT IN ({selected_slots})"
            exclusion_params = tuple(selected_ids)
        terminal_rows = conn.execute(
            "SELECT t.* FROM tasks t WHERE t.project_id = ? "
            "AND t.task_kind = 'work' "
            f"AND t.status IN ({terminal_slots})"
            + exclusion
            + " ORDER BY COALESCE((SELECT MAX(e.created_at) FROM task_events e "
            "WHERE e.task_id = t.id), t.created_at) DESC, t.id DESC LIMIT ?",
            (
                project_id,
                *terminal_statuses,
                *exclusion_params,
                remaining,
            ),
        ).fetchall()
        selected_rows.extend(terminal_rows)

    return selected_rows, actionable_truncated, relations_truncated


def owner_project_planning_context(
    conn: sqlite3.Connection,
    project_id: str,
    counts: dict[str, int],
    *,
    owned_paths: bool = False,
) -> dict:
    """Return one bounded, relation-aware DTO for owner planning.

    All live work is selected first. Every same-Project work row directly
    related to that live set is then retained before recent terminal history
    fills the remaining capacity. SQL limits apply before materialization; a
    live or relation overflow is reported and the Workspace refuses to plan.

    ``owned_paths`` serves schema version 2: the same DTO, each task also
    carrying the owned paths its row stores (``[]`` when it stores none).
    A card parked for review stores ``[]`` so its review run is read-only;
    it carries the scope its handover recorded instead (``[]`` if none).
    """
    selected_rows, actionable_truncated, relations_truncated = (
        _select_owner_project_task_rows(conn, project_id, include_archived=True)
    )
    selected_ids = [str(row["id"]) for row in selected_rows]
    event_state: dict[str, dict[str, int]] = {}
    parent_map = {task_id: [] for task_id in selected_ids}
    child_map = {task_id: [] for task_id in selected_ids}
    parent_total = {task_id: 0 for task_id in selected_ids}
    child_total = {task_id: 0 for task_id in selected_ids}
    if selected_ids:
        selected_slots = ",".join("?" for _ in selected_ids)
        for row in conn.execute(
            f"SELECT task_id, MAX(created_at) AS latest "
            f"FROM task_events WHERE task_id IN ({selected_slots}) GROUP BY task_id",
            selected_ids,
        ):
            event_state[str(row["task_id"])] = {
                "latest": int(row["latest"]),
            }
        for row in conn.execute(
            "SELECT l.child_id AS task_id, COUNT(*) AS n FROM task_links l "
            "JOIN tasks p ON p.id = l.parent_id "
            f"WHERE l.child_id IN ({selected_slots}) "
            "AND p.task_kind = 'work' GROUP BY l.child_id",
            selected_ids,
        ):
            parent_total[str(row["task_id"])] = int(row["n"])
        for row in conn.execute(
            "SELECT l.parent_id AS task_id, COUNT(*) AS n FROM task_links l "
            "JOIN tasks c ON c.id = l.child_id "
            f"WHERE l.parent_id IN ({selected_slots}) "
            "AND c.task_kind = 'work' GROUP BY l.parent_id",
            selected_ids,
        ):
            child_total[str(row["task_id"])] = int(row["n"])
        visible_links = conn.execute(
            "SELECT parent_id, child_id FROM task_links "
            f"WHERE parent_id IN ({selected_slots}) "
            f"AND child_id IN ({selected_slots}) "
            "ORDER BY parent_id, child_id LIMIT ?",
            (*selected_ids, *selected_ids, _OWNER_PROJECT_MAX_VISIBLE_LINKS + 1),
        ).fetchall()
        if len(visible_links) > _OWNER_PROJECT_MAX_VISIBLE_LINKS:
            relations_truncated = True
        for row in visible_links[:_OWNER_PROJECT_MAX_VISIBLE_LINKS]:
            parent_id, child_id = str(row["parent_id"]), str(row["child_id"])
            child_map[parent_id].append(child_id)
            parent_map[child_id].append(parent_id)

    tasks: list[dict] = []
    for row in selected_rows:
        task = kanban_db.Task.from_row(row)
        state = event_state.get(task.id)
        omitted_parents = max(0, parent_total[task.id] - len(parent_map[task.id]))
        omitted_children = max(0, child_total[task.id] - len(child_map[task.id]))
        if (
            task.status in _OWNER_PROJECT_PLANNING_STATUSES
            and (omitted_parents or omitted_children)
        ):
            relations_truncated = True
        tasks.append({
            "id": task.id,
            "title": owner_title(task.title),
            "status": task.status,
            "assignee_name": task.assignee,
            "responsibility": task.responsibility,
            "updated_at": _owner_timestamp(
                state["latest"] if state else task.created_at
            ),
            "event_revision": kanban_db.owner_plan_task_revision(conn, task.id),
            "parent_ids": parent_map[task.id],
            "child_ids": child_map[task.id],
            "omitted_parent_count": omitted_parents,
            "omitted_child_count": omitted_children,
        })
        if owned_paths:
            tasks[-1]["owned_paths"] = task.owned_paths or []
            if task.status == "review" and task.owned_paths == []:
                # The park stores [] so the review run is read-only; the
                # planner sees the implementation scope its handover recorded.
                scope = kanban_db._latest_review_scope_provenance(conn, task.id)
                if scope is not None and scope["owned_paths"]:
                    tasks[-1]["owned_paths"] = scope["owned_paths"]

    retained_terminal = sum(
        1 for row in selected_rows
        if str(row["status"]) in _OWNER_PROJECT_TERMINAL_STATUSES
    )
    return {
        "schema_version": 2 if owned_paths else 1,
        "actionable_count": sum(
            counts[status] for status in _OWNER_PROJECT_PLANNING_STATUSES
        ),
        "omitted_terminal_count": max(
            0,
            counts["done"] + counts["archived"] - retained_terminal,
        ),
        "actionable_truncated": actionable_truncated,
        "relations_truncated": relations_truncated,
        "tasks": tasks,
    }


def _deleted_project_snapshot(
    project: dict, project_id: str, project_slug: str,
    board_slug: str, removal_state: dict,
) -> dict:
    """The Deleted presentation of a Project whose board has been removed."""
    name = owner_project_name(project["name"])
    return {
        "project": {"id": project_id, "slug": project_slug, "name": name,
                    "description": project["description"], "board": board_slug,
                    "archived": False},
        "board": {"slug": board_slug, "name": name, "project_id": project_id,
                  "counts": dict.fromkeys((*_OWNER_PROJECT_COLUMNS, "archived"), 0),
                  "total": 0},
        "columns": [{"name": s, "tasks": []} for s in _OWNER_PROJECT_COLUMNS],
        "workers": [], "attachments": [], "runs": [],
        "steward": _deleted_project_steward(project["name"], 7, removal_state),
        "removal_state": removal_state,
        "truncated": dict.fromkeys(
            ("tasks", "workers", "attachments", "runs"), False),
    }


def _owner_board_counts(
    conn: sqlite3.Connection, project_id: str,
) -> tuple[dict[str, int], int]:
    """One Project's work-task counts per status, and their total."""
    counts = {status: 0 for status in (*_OWNER_PROJECT_COLUMNS, "archived")}
    for row in conn.execute(
        "SELECT status, COUNT(*) AS n FROM tasks "
        "WHERE project_id = ? AND task_kind = 'work' GROUP BY status",
        (project_id,),
    ):
        status = str(row["status"])
        if status not in counts:
            raise OwnerWorkspaceError("snapshot_unavailable", "kanban.db contains an unknown status")
        counts[status] = int(row["n"])
    return counts, sum(counts[status] for status in _OWNER_PROJECT_COLUMNS)


def read_project_snapshot(
    ctx: OwnerContext,
    project_slug: str,
    *,
    run_context: bool = False,
    planning_context: bool = False,
    planning_context_v2: bool = False,
    owner_waiting: bool = False,
    provider_wait: bool = False,
    delivery_state: bool = False,
    delivery_outcome: bool = False,
    project_summary: bool = False,
    work_item: bool = False,
    project_review_brief: bool = False,
    project_review_advice: bool = False,
) -> dict:
    """Return one bounded read-only surface for an exact receipt-owned Project.

    The caller cannot select a board independently.  The Project slug must be
    present in this owner/profile's committed receipts, and its persisted board
    binding must still pass the shared-board ownership check.  Only fields
    already used by the owner Workspace cross this boundary: task bodies,
    results, paths, branches, logs, comments, raw events and model metadata do
    not.

    ``run_context`` adds each run's own sanitized task title and retry fact.
    It defaults off so the shape stays exactly what the oldest owner
    Workspace release accepts; see
    ``OWNER_PROJECT_RUN_CONTEXT_CAPABILITY``.

    ``planning_context_v2`` adds the planning context at schema version 2,
    each task also carrying the owned paths its row stores; it takes the
    place of version 1 when both are asked for and defaults off, so a
    version-1 reader keeps exactly today's context; see
    ``OWNER_PROJECT_PLANNING_CONTEXT_V2_CAPABILITY``. A card parked for
    review carries the scope its handover recorded, not its read-only row's.

    ``owner_waiting`` adds what waits on the owner and why work stopped; it
    defaults off so the shape and selection stay exactly today's; see
    ``OWNER_WAITING_CAPABILITY``.

    ``provider_wait`` shows work that waits for the AI provider: a card the
    dispatcher still holds after a provider limit reads ``provider_wait`` and
    the run it waits on reads ``waiting``; once that hold ends (an owner retry,
    the hold running out, or no cooldown) both read as today; it defaults off
    so every payload stays exactly today's; see ``PROVIDER_WAIT_CAPABILITY``.

    ``delivery_state`` gives each card ``delivery``: ``"delivering"`` for a
    done card whose delivery is unfinished, else None; it defaults off so the
    card shape stays exactly today's; see ``DELIVERY_STATE_CAPABILITY``.

    ``delivery_outcome`` gives each card ``delivery_outcome``: what happened
    to the change its latest delivery row carries (merged, returned, open or
    closed), its repository, pull request and link, else None; it defaults
    off so the card shape stays exactly today's; see
    ``DELIVERY_OUTCOME_CAPABILITY``. Each run then carries the same value for
    its own task, found by the run's native task id and never by title.

    ``work_item`` gives each card ``work_item``: its work item's key and
    whether it is the item's current attempt, as
    ``kanban_work_items.work_item_keys`` gives them; it defaults off so the
    card shape stays exactly today's; see ``WORK_ITEM_CAPABILITY``. Each run
    then carries its own task's key, found by the run's native task id and
    never by title, and is current only as the newest run of the current card.

    ``project_summary`` adds ``raphael_summary``: Raphael's summary of the
    Project (the outcome now, the next action and, only when one waits, the
    owner's decision), each text passed through the planner-prose check, or
    None while none is stored; it defaults off so the snapshot stays exactly
    today's; see ``OWNER_PROJECT_SUMMARY_CAPABILITY``.

    ``project_review_brief`` adds ``raphael_review``: the latest daily brief
    and the last fourteen review days, or None while none is stored; see
    ``OWNER_PROJECT_REVIEW_BRIEF_CAPABILITY``.

    ``project_review_advice`` adds the checked plan advice from an accepted review.
    It grants no approval and leaves the stored data unchanged.
    """
    try:
        project_slug = projects_db.normalize_slug(project_slug) or ""
    except ValueError as exc:
        raise OwnerWorkspaceError("project_not_found", "the Project is unavailable") from exc

    project = next(
        (item for item in list_committed_projects(ctx) if item["slug"] == project_slug),
        None,
    )
    if project is None or project["archived"]:
        raise OwnerWorkspaceError("project_not_found", "the Project is unavailable")

    project_id = str(project["project_id"])
    board_slug = str(project["board"])
    removal_state = _completed_removal_state(project_id)
    if removal_state is not None and not kanban_db.board_exists(board_slug):
        # The board is gone because the owner removed it: Deleted, and its
        # Restore control, are built from the record and retained-copy facts.
        return _deleted_project_snapshot(
            project, project_id, project_slug, board_slug, removal_state,
        )
    try:
        _assert_board_ownership(board_slug, project_id)
        metadata = kanban_db.read_board_metadata(board_slug)
    except (OSError, TypeError, ValueError, OwnerWorkspaceError) as exc:
        raise OwnerWorkspaceError(
            "snapshot_unavailable", "the Project board ownership could not be verified"
        ) from exc
    if bool(metadata.get("archived")):
        raise OwnerWorkspaceError("project_not_found", "the Project is unavailable")

    board_path = (
        kanban_db.kanban_home() / "kanban.db"
        if board_slug == kanban_db.DEFAULT_BOARD
        else kanban_db.board_dir(board_slug) / "kanban.db"
    )
    conn = _open_read_only_sqlite(board_path, label="kanban.db")
    try:
        # Read each card, its event revision, its provider hold and its held run
        # from one SQLite snapshot, as the retry offer binds all four. End it
        # there: an open read blocks each commit on a rollback-journal board.
        conn.execute("BEGIN")
        task_rows = conn.execute(
            "SELECT * FROM tasks WHERE project_id = ? AND task_kind = 'work' "
            "AND status != 'archived' ORDER BY priority DESC, created_at ASC, id ASC LIMIT ?",
            (project_id, _OWNER_PROJECT_MAX_TASKS + 1),
        ).fetchall()
        tasks_truncated = len(task_rows) > _OWNER_PROJECT_MAX_TASKS
        if tasks_truncated:
            task_rows, _, _ = _select_owner_project_task_rows(
                conn, project_id, include_archived=False,
            )
            task_rows.sort(key=lambda row: (
                -int(row["priority"]), int(row["created_at"]), str(row["id"]),
            ))
        tasks = [kanban_db.Task.from_row(row) for row in task_rows[:_OWNER_PROJECT_MAX_TASKS]]
        task_ids = [task.id for task in tasks]
        visible = set(task_ids)

        event_state: dict[str, dict[str, int]] = {}
        if task_ids:
            placeholders = ",".join("?" for _ in task_ids)
            for row in conn.execute(
                f"SELECT task_id, MAX(created_at) AS latest, MAX(id) AS revision, "
                f"MAX(kind = 'risk_tier_raised') AS raised "
                f"FROM task_events WHERE task_id IN ({placeholders}) GROUP BY task_id",
                task_ids,
            ):
                event_state[str(row["task_id"])] = {
                    "latest": int(row["latest"]), "revision": int(row["revision"]),
                    "raised": int(row["raised"]),
                }
        provider_waits = (
            _owner_provider_waits(conn, task_ids) if provider_wait else {}
        )
        pilot_card = owner_retry_route.pilot_card_id()
        retry_candidates = _owner_provider_held_runs(conn, [
            task.id for task in tasks if task.id in provider_waits and task.id == pilot_card
        ])
        conn.execute("COMMIT")

        counts, total = _owner_board_counts(conn, project_id)

        parent_map = {task_id: [] for task_id in task_ids}
        child_map = {task_id: [] for task_id in task_ids}
        if task_ids:
            placeholders = ",".join("?" for _ in task_ids)
            for row in conn.execute(
                f"SELECT parent_id, child_id FROM task_links "
                f"WHERE parent_id IN ({placeholders}) OR child_id IN ({placeholders}) "
                "ORDER BY parent_id, child_id",
                (*task_ids, *task_ids),
            ):
                parent_id, child_id = str(row["parent_id"]), str(row["child_id"])
                if parent_id in visible and child_id in visible:
                    child_map[parent_id].append(child_id)
                    parent_map[child_id].append(parent_id)

        # Batched once for every visible task, never per task: see
        # ``kanban_db.task_review_states`` for the closed vocabulary and its
        # first-match-wins resolution order.
        review_states = kanban_db.task_review_states(conn, tasks)
        # Same batched-once, read-only shape, and deliberately the SAME kernel
        # evidence ``owner_task_retry`` gates on (``_stopped_work_kind``,
        # superseded-provenance rule included) — so a card this snapshot shows
        # as stopped is exactly a card the retry would accept, and one it shows
        # as "none" is exactly one the retry would refuse.
        stopped_work = kanban_db.task_stopped_work_states(conn, tasks)
        owner_waits = (
            kanban_db.task_owner_waits(conn, task_ids) if owner_waiting else {}
        )
        wait_texts = owner_wait_texts(conn, owner_waits)
        # Only ready and review cards are held, and the kernel's states name
        # only blocked ones, so this never hides one of those states. Only a
        # hold the dispatcher still keeps reads as waiting: a card whose hold
        # has ended keeps today's state here, though the retry still takes it.
        for task_id in provider_waits:
            stopped_work[task_id] = _OWNER_STOPPED_WORK_PROVIDER_WAIT
        delivering = set()
        if delivery_state:
            from hermes_cli.kanban_delivery import unfinished_delivery_task_ids

            delivering = unfinished_delivery_task_ids(
                conn, [task.id for task in tasks if task.status == "done"],
            )
        outcomes = {}
        if delivery_outcome:
            from hermes_cli.kanban_delivery_outcome import delivery_outcomes

            outcomes = delivery_outcomes(conn, task_ids)

        columns = {status: [] for status in _OWNER_PROJECT_COLUMNS}
        for task in tasks:
            if task.status not in columns:
                raise OwnerWorkspaceError("snapshot_unavailable", "kanban.db contains an unknown status")
            state = event_state.get(task.id)
            columns[task.status].append({
                "id": task.id,
                "title": owner_title(task.title),
                "assignee_name": task.assignee,
                "responsibility": task.responsibility,
                "updated_at": _owner_timestamp(state["latest"] if state else task.created_at),
                "event_revision": state["revision"] if state else 0,
                "review_state": review_states.get(
                    task.id, kanban_db.REVIEW_STATE_NONE
                ),
                "stopped_work": stopped_work.get(
                    task.id, kanban_db.STOPPED_WORK_NONE
                ),
                "risk_tier": task.risk_tier,
                "risk_tier_raised": bool(state and state["raised"]),
                "parent_ids": parent_map[task.id],
                "child_ids": child_map[task.id],
            })
            held = retry_candidates.get(task.id)
            if held is not None and held["id"] == provider_waits[task.id][0]:
                offer = owner_retry_route.offer(
                    conn, task, held, revision=state["revision"] if state else 0,
                )
                if offer is not None:
                    columns[task.status][-1]["retry_route"] = offer.view()
            if owner_waiting and task.id in owner_waits:
                wait = owner_waits[task.id]
                columns[task.status][-1]["owner_wait"] = {
                    "since": _owner_timestamp(wait["since"]),
                    "reason": _wait_line(wait_texts[task.id]),
                }
            if delivery_state:
                columns[task.status][-1]["delivery"] = (
                    "delivering" if task.id in delivering else None
                )
            if delivery_outcome:
                columns[task.status][-1]["delivery_outcome"] = outcomes.get(task.id)

        worker_rows = kanban_db.verified_active_worker_rows(
            conn, project_id=project_id,
        )[:_OWNER_PROJECT_MAX_WORKERS + 1]

        attachment_rows = conn.execute(
            "SELECT a.id, a.filename, a.content_type, a.size, a.created_at, a.source_attachment_id "
            "FROM task_attachments a JOIN tasks t ON t.id = a.task_id "
            "WHERE t.project_id = ? AND t.task_kind = 'work' "
            "ORDER BY a.created_at DESC, a.id DESC LIMIT ?",
            (project_id, _OWNER_PROJECT_MAX_ATTACHMENTS + 1),
        ).fetchall()
        attachments = [
            _owner_project_attachment_projection(row)
            for row in attachment_rows[:_OWNER_PROJECT_MAX_ATTACHMENTS]
        ]

        # The task's own pinned route travels with its runs: a receipt is
        # checked against the route approved for THAT task, not against
        # whatever the role currently admits. Selected schema-aware because
        # this is a read-only connection — a board whose kanban.db predates the
        # pin columns must project as "unlocked", never fail and never migrate.
        # The switch store check and the runs read from one short snapshot, so
        # a new pin never reads without its switch record.
        conn.execute("BEGIN")
        run_rows = conn.execute(
            "SELECT r.*, t.title AS task_title"
            + owner_task_pin_select(conn, "t")
            + " FROM task_runs r JOIN tasks t ON t.id = r.task_id "
            "WHERE t.project_id = ? AND t.task_kind = 'work' "
            "ORDER BY r.started_at DESC, r.id DESC LIMIT ?",
            (project_id, _OWNER_PROJECT_MAX_RUNS + 1),
        ).fetchall()
        stop_reasons = (
            _run_stop_reasons(conn, run_rows[:_OWNER_PROJECT_MAX_RUNS], wait_texts) if owner_waiting else {}
        )
        conn.execute("COMMIT")
        # An owner retry names the run its stop was recorded against, so the
        # reason is looked up by that exact run id — never by task-and-time
        # proximity, which would hand one attempt's reason to another. A run
        # nobody retried resolves to nothing and says nothing.
        retry_reasons = _owner_run_retry_reasons(
            conn, [row["id"] for row in run_rows[:_OWNER_PROJECT_MAX_RUNS]],
        )
        # The list is globally newest-first, so the first row carrying a given
        # exact task id is that task's newest run and every later row for the
        # SAME id is an older attempt at the same work. Decided here, from the
        # native id, because a title cannot tell two distinct tasks apart —
        # and because a task absent from the visible columns (archived, or
        # past the task bound) leaves a reader nothing to disambiguate with.
        bounded_run_objects = [
            kanban_db.Run.from_row(row) for row in run_rows[:_OWNER_PROJECT_MAX_RUNS]
        ]
        # Honest retry attribution is only ever served under the same
        # capability gate as ``has_newer_run`` itself, so it is only worth
        # computing (one batched call, never per-run) when a reader asked
        # for it.
        retry_origins = (
            kanban_db.run_retry_origins(conn, bounded_run_objects)
            if run_context
            else {}
        )
        # Keyed by the held run's id: only that run of a card still held waits.
        provider_resume_times = dict(
            _owner_provider_waits(
                conn, {str(run.task_id) for run in bounded_run_objects},
            ).values()
            if provider_wait
            else ()
        )
        # A run reuses the outcome its card already carries (None included), so
        # a commit between the two reads cannot split them; only tasks the card
        # read never covered (archived, past the task bound) are queried.
        run_outcomes = dict(outcomes)
        if delivery_outcome:
            run_outcomes.update(delivery_outcomes(conn, {
                str(run.task_id) for run in bounded_run_objects
            } - outcomes.keys()))
        # One batched read for the visible cards and the listed runs' tasks
        # together, so a card and its runs never come from two reads.
        items = {}
        if work_item:
            from hermes_cli.kanban_work_items import work_item_keys

            items = work_item_keys(conn, [
                *task_ids, *(str(run.task_id) for run in bounded_run_objects),
            ])
            for column in columns.values():
                for card in column:
                    card["work_item"] = items[card["id"]]
        runs: list[dict] = []
        task_ids_with_newer_run: set[str] = set()
        for row, run in zip(run_rows[:_OWNER_PROJECT_MAX_RUNS], bounded_run_objects):
            run_task_id = str(run.task_id)
            runs.append(
                _owner_project_run_projection(
                    run,
                    row["task_title"],
                    task_pin=owner_task_route_pin(row),
                    has_newer_run=run_task_id in task_ids_with_newer_run,
                    retry_origin=retry_origins.get(
                        run.id, kanban_db.RETRY_ORIGIN_UNATTRIBUTED
                    ),
                    run_context=run_context,
                    owner_retry_reason=retry_reasons.get(int(row["id"])),
                    stop_reason=stop_reasons.get(run.id),
                    owner_waiting=owner_waiting,
                    provider_wait=provider_wait,
                    provider_resume_at=provider_resume_times.get(int(row["id"])),
                )
            )
            if delivery_outcome:
                runs[-1]["delivery_outcome"] = run_outcomes.get(run_task_id)
            if work_item:
                # Current only as the newest run of the item's current card,
                # decided in the same walk as has_newer_run.
                runs[-1]["work_item"] = {
                    "key": items[run_task_id]["key"],
                    "current": items[run_task_id]["current"]
                    and run_task_id not in task_ids_with_newer_run,
                }
            task_ids_with_newer_run.add(run_task_id)
    except OwnerWorkspaceError:
        raise
    except (KeyError, TypeError, ValueError, sqlite3.Error) as exc:
        raise OwnerWorkspaceError(
            "snapshot_unavailable", "the Project snapshot could not be read"
        ) from exc
    finally:
        conn.close()

    steward = project_steward_snapshot(
        project_id=project_id, lookback_days=7, owner_waiting=owner_waiting,
    )

    result = {
        "project": {
            "id": project_id,
            "slug": project_slug,
            "name": owner_project_name(project["name"]),
            "description": project["description"],
            "board": board_slug,
            "archived": False,
        },
        "board": {
            "slug": board_slug,
            # Falls back to the Project name, so it is the same owner-facing
            # display slot and gets the same projection.
            "name": owner_project_name(metadata.get("name") or project["name"]),
            "project_id": project_id,
            "counts": counts,
            "total": total,
        },
        "columns": [{"name": status, "tasks": columns[status]} for status in _OWNER_PROJECT_COLUMNS],
        "workers": [{
            "profile": str(row["profile"]),
            "task_title": owner_title(row["task_title"]),
            "started_at": int(row["started_at"]),
        } for row in worker_rows[:_OWNER_PROJECT_MAX_WORKERS]],
        "attachments": attachments,
        "runs": runs,
        "steward": steward,
        "truncated": {
            "tasks": tasks_truncated,
            "workers": len(worker_rows) > _OWNER_PROJECT_MAX_WORKERS,
            "attachments": len(attachment_rows) > _OWNER_PROJECT_MAX_ATTACHMENTS,
            "runs": len(run_rows) > _OWNER_PROJECT_MAX_RUNS,
        },
    }
    if planning_context or planning_context_v2:
        # The main snapshot connection above was deliberately closed before
        # this separately negotiated projection. Reopen the same verified
        # board read-only; no GET may migrate or mutate it.
        planning_conn = _open_read_only_sqlite(board_path, label="kanban.db")
        try:
            result["planning_context"] = owner_project_planning_context(
                planning_conn, project_id, counts,
                owned_paths=planning_context_v2,
            )
        except OwnerWorkspaceError:
            raise
        except (KeyError, TypeError, ValueError, sqlite3.Error) as exc:
            raise OwnerWorkspaceError(
                "snapshot_unavailable",
                "the Project planning context could not be read",
            ) from exc
        finally:
            planning_conn.close()
    if project_summary:
        result["raphael_summary"] = _owner_project_summary(project_id)
    if project_review_brief:
        from hermes_cli.owner_project_review_view import project_review_view

        result["raphael_review"] = project_review_view(project_id)
    if project_review_advice:
        from hermes_cli.owner_project_review_view import project_review_advice_view
        result["raphael_review_advice"] = project_review_advice_view(project_id)
    return result


def read_project_attachment(
    ctx: OwnerContext, project_slug: str, attachment_id: str,
) -> dict:
    """Read one regular attachment from one exact receipt-owned Project."""
    try:
        project_slug = projects_db.normalize_slug(project_slug) or ""
        if not re.fullmatch(r"[0-9]{1,20}", str(attachment_id)):
            raise ValueError("invalid attachment id")
        native_id = int(attachment_id)
    except (TypeError, ValueError) as exc:
        raise OwnerWorkspaceError("attachment_not_found", "the attachment is unavailable") from exc

    project = next(
        (item for item in list_committed_projects(ctx) if item["slug"] == project_slug),
        None,
    )
    if project is None or project["archived"]:
        raise OwnerWorkspaceError("attachment_not_found", "the attachment is unavailable")
    project_id = str(project["project_id"])
    board_slug = str(project["board"])
    try:
        _assert_board_ownership(board_slug, project_id)
    except OwnerWorkspaceError as exc:
        raise OwnerWorkspaceError(
            "snapshot_unavailable", "the Project board ownership could not be verified"
        ) from exc

    board_path = (
        kanban_db.kanban_home() / "kanban.db"
        if board_slug == kanban_db.DEFAULT_BOARD
        else kanban_db.board_dir(board_slug) / "kanban.db"
    )
    conn = _open_read_only_sqlite(board_path, label="kanban.db")
    try:
        row = conn.execute(
            "SELECT a.* FROM task_attachments a JOIN tasks t ON t.id = a.task_id "
            "WHERE a.id = ? AND t.project_id = ? AND t.task_kind = 'work'",
            (native_id, project_id),
        ).fetchone()
    except sqlite3.Error as exc:
        raise OwnerWorkspaceError(
            "snapshot_unavailable", "the Project attachment could not be read"
        ) from exc
    finally:
        conn.close()
    if row is None:
        raise OwnerWorkspaceError("attachment_not_found", "the attachment is unavailable")

    # The authority row exists from here on, so 404 is off the table: a
    # storage or integrity failure is not proof that the attachment is not
    # there, and telling the owner "not found" for one hides a real fault and
    # invites them to re-upload a file that already exists.
    root = (
        kanban_db.kanban_home() / "kanban" / "attachments"
        if board_slug == kanban_db.DEFAULT_BOARD
        else kanban_db.board_dir(board_slug) / "attachments"
    ).resolve()
    try:
        stored = Path(str(row["stored_path"])).resolve()
        stored.relative_to(root)
    except (OSError, ValueError) as exc:
        # The row points outside this board's attachment store: that is broken
        # authority, not an absent file.
        raise OwnerWorkspaceError(
            "snapshot_unavailable", "the attachment record could not be verified"
        ) from exc

    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        fd = os.open(stored, flags)
    except OSError as exc:
        raise OwnerWorkspaceError(
            "snapshot_unavailable", "the attachment could not be read"
        ) from exc
    try:
        info = os.fstat(fd)
        size = int(info.st_size)
        expected_size = int(row["size"] or 0)
        if (
            not stat.S_ISREG(info.st_mode)
            or size < 0
            or size > kanban_db.KANBAN_ATTACHMENT_MAX_BYTES
            or size != expected_size
        ):
            raise OwnerWorkspaceError(
                "snapshot_unavailable",
                "the stored attachment does not match its record",
            )
        chunks: list[bytes] = []
        remaining = size
        while remaining:
            chunk = os.read(fd, min(remaining, 1024 * 1024))
            if not chunk:
                raise OwnerWorkspaceError(
                    "snapshot_unavailable",
                    "the stored attachment does not match its record",
                )
            chunks.append(chunk)
            remaining -= len(chunk)
        if os.read(fd, 1):
            raise OwnerWorkspaceError(
                "snapshot_unavailable",
                "the stored attachment does not match its record",
            )
    except OSError as exc:
        raise OwnerWorkspaceError(
            "snapshot_unavailable", "the attachment could not be read"
        ) from exc
    finally:
        os.close(fd)

    return {
        **_owner_project_attachment_projection(row),
        "body": b"".join(chunks),
    }


_OWNER_DECISIONS_LIMIT = 100


def _owner_decision_ref(
    ctx: OwnerContext, *, authority: str, native_id: str
) -> str:
    """Return an opaque presentation key, never a native authority id."""
    canonical = "\x00".join((ctx.actor, ctx.profile, authority, native_id))
    return "decision_" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]


# A sentence ends at a mark and its closing quotes or brackets, before a space. The group is the next letter or digit.
# A wrong end cuts a text in the middle, a missed one only shows less. So a full stop does not count after a word with
# another one (``e.g.``), after one letter (``z. B.``) or after the number of a list item, which has no word before it.
_SENTENCE_END = re.compile(
    r"""(?:[!?…]|(?<=\w )[^\w\s]*\d+\.|(?<!\S)(?![^\w\s]*(?:\d+|[^\W\d_])\.)[^\s.]+\.)"""
    r"""[)\]}"'”’“‘»«›‹]*(?=\s+[\W_]*(\w?))"""
)


def _owner_decision_reason(value: Any, *, fallback: str) -> str:
    """Redact text already intended for owner review. A text over the limit ends after its last sentence that fits."""
    from agent.redact import redact_sensitive_text

    text = redact_sensitive_text(str(value or ""), force=True)
    ends = [end.end() for end in _SENTENCE_END.finditer(text) if not (end[1].islower() or end[1].isdigit())]
    for end in (len(text), *reversed(ends)):
        line = " ".join(text[:end].split())
        # The released app counts UTF-16 units in the reason.
        if len(line.encode("utf-16-le")) <= 2 * owner_questions.MAX_QUESTION_LENGTH:
            return line or fallback
    return fallback


# The title a capability suggestion gets when its own label cannot be shown,
# by recommendation kind (``kanban_db.VALID_RECOMMENDATION_KINDS``), so the
# owner never reads a placeholder there. Each passes the owner-text title check.
_SUGGESTION_KIND_TITLES = {
    "skill": "A suggested new skill",
    "permission": "A suggested permission change",
    "connection": "A suggested new connection",
    "pipeline": "A suggested pipeline change",
    "provider_model_policy": "A suggested model setting change",
    "profile_setting": "A suggested team setting change",
}
_SUGGESTION_FALLBACK_TITLE = "A suggested capability change"


def list_owner_decisions(
    ctx: OwnerContext, *, owner_waiting: bool = False, owner_input_upload: bool = False, design_options: bool = False,
    closed_suggestions: bool = False, model_update: bool = False, owner_answer: bool = False,
) -> dict:
    """Project pending native gates into one owner-safe read-only inbox.

    Returns ``{"data": [...], "truncated": bool}``. The window is bounded both
    per Project and globally, and ``truncated`` says whether anything was left
    out — an owner who cannot tell a full inbox from a clipped one can believe
    they have answered everything Raphael is waiting on.

    This is deliberately a projection, not a decision store or mutation
    router. Work reviews and owner-input blocks stay native Tasks;
    capability suggestions stay native recommendation rows. The caller gets
    Internal work in the native review column is Raphael's responsibility,
    not an owner decision. The caller gets only an opaque presentation key plus enough Project scope to route the
    owner back to the authority-specific surface. Native ids, assignees,
    bodies, results, runs, provenance and private evidence never leave this
    boundary.

    ``owner_waiting`` is set only for a reader that named
    ``OWNER_WAITING_CAPABILITY``. A work card whose current stop is a
    capability stop (see :func:`kanban_db.task_owner_waits`) then joins the
    inbox as owner input, merged in each Project's own order before that
    Project's window. Each current wait carries its question or its own
    route's reason and the time its wait began.

    ``owner_input_upload`` is set only for a reader that named
    ``OWNER_INPUT_UPLOAD_CAPABILITY``. Each owner-input item of a card that
    declares named inputs then carries ``missing_inputs``, the inputs the owner
    has not given yet (see :func:`decision_missing_inputs`), except the item
    of a brief stop (below): the upload route takes only a card held
    ``needs_input``.

    ``closed_suggestions`` is set only for a reader that named
    ``OWNER_CLOSED_SUGGESTIONS_CAPABILITY``. A suggestion with a live checked
    closure then leaves the pending window and the list carries ``closed``,
    the newest 20 closures the owner can undo.

    ``owner_answer`` is set only for a reader that named
    ``OWNER_ANSWER_CAPABILITY``. Each owner-input item of a work card that
    waits on the owner now, with no missing named input and no design
    options, then carries ``question`` (see
    :func:`hermes_cli.owner_questions.decision_questions`), and a current
    capability stop joins as owner input as it does for ``owner_waiting``. So
    does a current brief stop (card P5), a work card the kernel blocked as
    ``transient`` (see :func:`hermes_cli.owner_questions.brief_stops`): read
    with no limit and merged in each Project's own order before its window,
    with the fixed reason, and with a ``question`` that asks whether Raphael
    should continue the work. The item's ``created_at`` is when that stop
    began. A brief stop whose named input is missing is listed with no
    question and no ``missing_inputs``, still dated by its stop, and takes no
    answer while the input is missing. All reads of the request share one
    snapshot. Every other item, and every item for another reader, is
    unchanged.
    No reader gets the item of a card that the owner's stop or scope answer to a review finding keeps blocked (card 3b).
    """
    from hermes_cli.owner_questions import kept_finding_filter
    from hermes_cli.owner_recommendation_closures import live_closure_filter, recent_closed_suggestions

    decisions: list[dict] = []
    recent: list[dict] = []
    closed: list[dict] = []
    truncated = False
    projects = list_committed_projects(ctx)
    for project in projects:
        if project["archived"]:
            continue

        project_id = str(project["project_id"])
        board_slug = str(project["board"])
        if (
            not kanban_db.board_exists(board_slug)
            and _completed_removal_state(project_id) is not None
        ):
            # The board is gone because the owner removed the Project. The
            # Projects list folds it into Deleted; it holds no decisions, and
            # opening its missing board would fail the whole inbox.
            continue
        if board_slug == kanban_db.DEFAULT_BOARD:
            board_path = kanban_db.kanban_home() / "kanban.db"
        else:
            board_path = kanban_db.board_dir(board_slug) / "kanban.db"

        waits: dict[str, dict] = {}
        brief: dict[str, dict[str, int]] = {}
        missing: dict[str, list[dict]] = {}
        options: dict[str, dict] = {}
        questions: dict[str, dict] = {}
        conn = _open_read_only_sqlite(board_path, label="kanban.db")
        try:
            if owner_answer or owner_waiting:
                # One snapshot for every read below, so an item never mixes two stops.
                conn.execute("BEGIN")
            columns = {
                row["name"] for row in conn.execute("PRAGMA table_info(tasks)")
            }
            required = {
                "id", "title", "status", "created_at", "project_id",
                "task_kind", "block_kind", "review_policy",
                "recommendation_label", "recommendation_rationale",
                "recommendation_decision", "recommendation_kind",
            }
            if not required <= columns:
                raise OwnerWorkspaceError(
                    "snapshot_unavailable", "kanban.db schema is unavailable"
                )
            rows = conn.execute(
                "SELECT id, title, status, created_at, task_kind, block_kind, "
                "review_policy, recommendation_label, recommendation_rationale, "
                "recommendation_decision, recommendation_kind, recommendation_subject_id "
                "FROM tasks WHERE project_id = ? AND ("
                "(task_kind = 'work' AND status = 'blocked' "
                f"AND block_kind = 'needs_input'{kept_finding_filter()}) OR "
                "(task_kind = 'recommendation' AND status = 'review' "
                "AND review_policy = 'owner' "
                "AND COALESCE(recommendation_decision, 'pending') = 'pending'"
                f"{live_closure_filter(conn, closed_suggestions)})) "
                "ORDER BY created_at DESC, id ASC LIMIT ?",
                (project_id, _OWNER_DECISIONS_LIMIT + 1),
            ).fetchall()
            if owner_waiting or owner_answer:
                # Unbounded on purpose: only the CURRENT capability stops and
                # the work the breaker gave up on join, so the window below can
                # be exact only if every candidate is read before the filter.
                capability_rows = conn.execute(
                    "SELECT id, title, status, created_at, task_kind, block_kind, "
                    "review_policy, recommendation_label, recommendation_rationale, "
                    "recommendation_decision, recommendation_kind "
                    "FROM tasks WHERE project_id = ? "
                    "AND task_kind = 'work' AND status = 'blocked' "
                    "AND COALESCE(block_kind, '') != 'needs_input' ORDER BY created_at DESC, id ASC",
                    (project_id,),
                ).fetchall()
                waits = kanban_db.task_owner_waits(conn, [
                    str(row["id"]) for row in (*rows, *capability_rows)
                    if str(row["task_kind"]) == "work"
                ])
                rows = sorted(
                    [
                        *rows,
                        *(row for row in capability_rows if str(row["id"]) in waits),
                    ],
                    key=lambda row: (-int(row["created_at"]), str(row["id"])),
                )
            if owner_answer:
                from hermes_cli.owner_questions import brief_stops

                # Unbounded for the same reason as the capability stops: only the
                # CURRENT brief stops (card P5) join, and none is in ``waits``.
                brief_rows = conn.execute(
                    "SELECT id, title, status, created_at, task_kind, block_kind, "
                    "review_policy, recommendation_label, recommendation_rationale, "
                    "recommendation_decision, recommendation_kind "
                    "FROM tasks WHERE project_id = ? "
                    "AND task_kind = 'work' AND status = 'blocked' "
                    "AND block_kind = 'transient' ORDER BY created_at DESC, id ASC",
                    (project_id,),
                ).fetchall()
                brief = brief_stops(conn, [str(row["id"]) for row in brief_rows], str(ctx.profile))
                rows = sorted(
                    [
                        *rows,
                        *(row for row in brief_rows if str(row["id"]) in brief),
                    ],
                    key=lambda row: (-int(row["created_at"]), str(row["id"])),
                )
            if owner_input_upload:
                # No upload for a brief stop: the upload route takes only a card held needs_input.
                missing = decision_missing_inputs(conn, [
                    str(row["id"]) for row in rows[:_OWNER_DECISIONS_LIMIT]
                    if str(row["id"]) not in brief
                ])
            if design_options:
                options = decision_design_options(conn, [
                    str(row["id"]) for row in rows[:_OWNER_DECISIONS_LIMIT]
                ])
                recent = recent_design_choices(conn, project, recent)
            if closed_suggestions:
                closed = recent_closed_suggestions(conn, ctx, project, closed)
            if owner_answer:
                from hermes_cli.owner_questions import decision_questions

                window = [
                    str(row["id"]) for row in rows[:_OWNER_DECISIONS_LIMIT]
                    if str(row["task_kind"]) == "work"
                ]
                # Upload and design choice stops keep their own routes (S4).
                pending_upload = {task_id for task_id, left in decision_missing_inputs(conn, window).items() if left}
                own_route = {*pending_upload, *decision_design_options(conn, window)}
                questions = decision_questions(
                    conn, [task_id for task_id in window if task_id not in own_route], ctx,
                )
            if owner_waiting:
                window_waits = {
                    row["id"]: waits[row["id"]] for row in rows[:_OWNER_DECISIONS_LIMIT] if row["id"] in waits
                }
                # Reuse known answers and routes. A missing question does not prove a separate route.
                wait_texts = {}
                if owner_answer:
                    for task in window_waits.keys() & (own_route | questions.keys()):
                        wait = window_waits.pop(task)
                        question = questions.get(task)
                        wait_texts[task] = (
                            question["text"] if question and question["stop"] == "plain"
                            else owner_stop_reason(wait["reason"])
                        )
                wait_texts.update(owner_wait_texts(conn, window_waits))
        except sqlite3.Error as exc:
            raise OwnerWorkspaceError(
                "snapshot_unavailable", "the Project decisions could not be read"
            ) from exc
        finally:
            conn.close()

        # ``LIMIT`` is one more than the window, so a full page proves there
        # is at least one more decision this Project could not carry.
        if len(rows) > _OWNER_DECISIONS_LIMIT:
            truncated = True
            rows = rows[:_OWNER_DECISIONS_LIMIT]
        for row in rows:
            task_kind = str(row["task_kind"])
            if model_update and task_kind == "recommendation":
                from hermes_cli.owner_model_updates import feed_item

                item = feed_item(
                    _owner_decision_ref(ctx, authority="recommendation", native_id=str(row["id"])),
                    row["recommendation_kind"], row["recommendation_subject_id"],
                )
                if item is not None:
                    decisions.append(item)
                    continue
            if task_kind == "recommendation":
                authority = "recommendation"
                kind = "capability"
                raw_label = str(row["recommendation_label"] or "")
                title = owner_title(raw_label)
                # A label is shown only when the checker accepts it as given, or
                # around a completely masked secret, its canonical text comes
                # back unchanged and it is not one of the reserved
                # placeholders; otherwise the kind names it.
                label = _owner_display_text(
                    raw_label,
                    limit=_OWNER_TITLE_LIMIT,
                    strip_internal_prefix=True,
                    name_kind="title",
                )
                reserved = {
                    _owner_display_text(
                        placeholder, limit=_OWNER_TITLE_LIMIT
                    ).casefold()
                    for placeholder in (
                        _UNTITLED_WORK_ITEM, check_owner_text(None, "title"),
                    )
                }
                if (
                    not label
                    or _name_is_refused(raw_label, "title")
                    or title != label
                    or label.casefold() in reserved
                ):
                    title = _SUGGESTION_KIND_TITLES.get(
                        str(row["recommendation_kind"]), _SUGGESTION_FALLBACK_TITLE
                    )
                reason = _owner_decision_reason(
                    row["recommendation_rationale"],
                    fallback="Raphael has suggested a capability change for your review.",
                )
            elif row["block_kind"] == "needs_input":
                authority = "task"
                kind = "owner_input"
                title = owner_title(row["title"])
                reason = "Raphael needs your answer before this work can continue."
            elif str(row["id"]) in waits:
                authority = "task"
                kind = "owner_input"
                title = owner_title(row["title"])
                reason = "Raphael needs your answer before this work can continue."
            elif owner_answer and row["block_kind"] == "transient":
                authority = "task"
                kind = "owner_input"
                title = owner_title(row["title"])
                reason = "Raphael needs your answer before this work can continue."
            decisions.append({
                "decision_ref": _owner_decision_ref(
                    ctx, authority=authority, native_id=str(row["id"])
                ),
                "authority": authority,
                "kind": kind,
                "project_slug": str(project["slug"]),
                "project_name": owner_project_name(project["name"]),
                "title": title,
                "reason": reason,
                "created_at": _owner_timestamp(row["created_at"]),
            })
            if owner_waiting and authority == "task" and str(row["id"]) in waits:
                # The wait's own reason and start; a card with no current
                # wait keeps the fixed sentence and its creation time.
                wait = waits[str(row["id"])]
                decisions[-1]["reason"] = _wait_line(wait_texts[str(row["id"])])
                decisions[-1]["created_at"] = _owner_timestamp(wait["since"])
            if str(row["id"]) in brief:
                decisions[-1]["created_at"] = _owner_timestamp(brief[str(row["id"])]["since"])
            if kind == "owner_input" and str(row["id"]) in missing:
                decisions[-1]["missing_inputs"] = missing[str(row["id"])]
            if kind == "owner_input" and str(row["id"]) in options:
                decisions[-1]["design_options"] = options[str(row["id"])]
            if kind == "owner_input" and str(row["id"]) in questions:
                decisions[-1]["question"] = questions[str(row["id"])]
                if str(row["id"]) not in brief:
                    decisions[-1]["created_at"] = _owner_timestamp(waits[str(row["id"])]["since"])

    if model_update:
        from hermes_cli.owner_model_updates import number_equal_titles

        number_equal_titles(decisions)
    authority_order = {"owner_input": 0, "capability": 1}
    decisions.sort(
        key=lambda item: (
            authority_order.get(item["kind"], 9),
            str(item.get("project_name", "")).casefold(),
            str(item["title"]).casefold(),
            str(item["decision_ref"]),
        )
    )
    return {
        "data": decisions[:_OWNER_DECISIONS_LIMIT],
        "truncated": truncated or len(decisions) > _OWNER_DECISIONS_LIMIT,
        **({"recent_design_choices": recent} if design_options else {}),
        **({"closed": closed} if closed_suggestions else {}),
    }


_OWNER_SUGGESTION_DECISIONS = {
    "accept": "accepted",
    "reject": "rejected",
    "defer": "deferred",
}


def _owner_pending_suggestion(
    ctx: OwnerContext, decision_ref: Any,
) -> Optional[tuple[str, sqlite3.Row]]:
    """Resolve a Decisions-feed key to this owner's own pending suggestion.

    Reads exactly the suggestions :func:`list_owner_decisions` can list — the
    same Project scope and the same pending-suggestion filter — and recomputes
    their keys, so a key is never reversed and a native id, an owner-input
    gate or a key minted for another owner never matches. Returns
    ``(board, row)`` or ``None``, and never writes.
    """
    for project in list_committed_projects(ctx):
        if project["archived"]:
            continue

        project_id = str(project["project_id"])
        board_slug = str(project["board"])
        if (
            not kanban_db.board_exists(board_slug)
            and _completed_removal_state(project_id) is not None
        ):
            continue
        if board_slug == kanban_db.DEFAULT_BOARD:
            board_path = kanban_db.kanban_home() / "kanban.db"
        else:
            board_path = kanban_db.board_dir(board_slug) / "kanban.db"

        conn = _open_read_only_sqlite(board_path, label="kanban.db")
        try:
            rows = conn.execute(
                "SELECT id, recommendation_lifecycle_version, "
                "recommendation_evidence IS NULL AS legacy FROM tasks "
                "WHERE project_id = ? AND task_kind = 'recommendation' "
                "AND status = 'review' AND review_policy = 'owner' "
                "AND COALESCE(recommendation_decision, 'pending') = 'pending'",
                (project_id,),
            ).fetchall()
        except sqlite3.Error as exc:
            raise OwnerWorkspaceError(
                "snapshot_unavailable", "the Project decisions could not be read"
            ) from exc
        finally:
            conn.close()
        for row in rows:
            if _owner_decision_ref(
                ctx, authority="recommendation", native_id=str(row["id"])
            ) == decision_ref:
                return board_slug, row
    return None


def decide_owner_suggestion(
    ctx: OwnerContext, *, decision_ref: Any, action: Any, reason: Any,
) -> dict:
    """Record the owner's decision on one pending suggestion the feed lists.

    The owner decided that an on-screen decision is its own record: it goes
    through the native recommendation lifecycle with ``owner_approved``
    authority, this owner as actor and their reason, and no governance
    Task/run. Only the opaque key the Decisions feed showed this owner reaches
    the suggestion; an unknown, foreign, stale or non-suggestion key is
    ``decision_not_found`` and writes nothing. Nothing is ever applied.
    """
    decision = (
        _OWNER_SUGGESTION_DECISIONS.get(action) if isinstance(action, str) else None
    )
    if decision is None:
        raise OwnerWorkspaceError(
            "invalid_argument", "action must be accept, reject or defer"
        )
    if not isinstance(reason, str) or not reason.strip():
        raise OwnerWorkspaceError(
            "invalid_argument", "a decision needs the owner's reason"
        )
    reason = reason.strip()
    if len(reason) > kanban_db._RECOMMENDATION_LIFECYCLE_TEXT_MAX_LEN:
        raise OwnerWorkspaceError(
            "invalid_argument", "the owner's reason is too long"
        )

    found = _owner_pending_suggestion(ctx, decision_ref)
    if found is None:
        raise OwnerWorkspaceError(
            "decision_not_found", "no pending suggestion has this decision key"
        )
    board_slug, row = found
    if decision == "accepted" and row["legacy"]:
        raise OwnerWorkspaceError(
            "invalid_argument",
            "this suggestion has no recorded evidence, so it cannot be accepted",
        )
    with contextlib.closing(kanban_db.connect(board=board_slug)) as kconn:
        try:
            kanban_db.decide_recommendation_on_owner_screen(
                kconn,
                str(row["id"]),
                decision=decision,
                reason=reason,
                actor=ctx.actor,
                owner_screen_ref=f"owner-workspace:decisions:{decision_ref}",
                expected_lifecycle_version=int(
                    row["recommendation_lifecycle_version"] or 0
                ),
            )
        except ValueError as exc:
            # Decided or changed since the lookup: the lifecycle's own version
            # and pending guards refused it inside the write, so nothing was
            # written.
            raise OwnerWorkspaceError(
                "decision_not_found", "no pending suggestion has this decision key"
            ) from exc
    return {"decision_ref": decision_ref, "decision": decision}


def undo_owner_suggestion_closure(ctx: OwnerContext, *, decision_ref: Any, reason: Any, expected_closed_at: Any) -> dict:
    from hermes_cli.owner_recommendation_closures import undo_closed_suggestion

    return undo_closed_suggestion(ctx, decision_ref=decision_ref, reason=reason, expected_closed_at=expected_closed_at)


def set_project_archived(
    ctx: OwnerContext,
    *,
    idempotency_key: str,
    project_id: str,
    expected_revision: Any,
    action: str,
) -> dict:
    """Apply one receipt-backed Project lifecycle or execution change.

    Hard delete and worker termination are intentionally absent. Pause blocks
    future claims after the current dispatch critical section; work already
    running may finish. Restore is deliberately paused until the owner resumes.
    """
    idempotency_key = _bounded_text(
        idempotency_key, "idempotency_key", limit=200,
    )
    project_id = _bounded_text(project_id, "project_id", limit=100)
    if type(expected_revision) is not int or expected_revision < 0:
        raise OwnerWorkspaceError(
            "invalid_argument", "expected_revision must be a non-negative integer",
        )
    action = str(action or "").strip().lower()
    if action not in _OWNER_PROJECT_LIFECYCLE_ACTIONS:
        raise OwnerWorkspaceError(
            "invalid_argument",
            "action must be 'archive', 'restore', 'pause', or 'resume'",
        )
    operation = "owner_project_lifecycle"
    _require_owner_run_authority(
        ctx,
        operation=operation,
        idempotency_key=idempotency_key,
        payload={
            "idempotency_key": idempotency_key,
            "project_id": project_id,
            "expected_revision": expected_revision,
            "action": action,
        },
    )
    payload = {
        "project_id": project_id,
        "expected_revision": expected_revision,
        "action": action,
    }
    digest = _digest(payload)
    target_archived = action == "archive"

    pconn = projects_db.connect()
    try:
        _ensure_schema(pconn)
        replay = _terminal_replay(
            pconn, ctx, idempotency_key, operation, digest,
        )
        if replay is not None:
            return replay
        if not _receipt_owns_project(pconn, ctx, project_id):
            raise OwnerWorkspaceError(
                "project_not_owned",
                "the Project is not owned by this owner-workspace profile",
            )
        project = projects_db.get_project(pconn, project_id)
        if project is None or not project.board_slug:
            raise OwnerWorkspaceError(
                "project_not_found", "the Project is unavailable",
            )
        _assert_board_ownership(project.board_slug, project_id)
        if _project_lifecycle_revision(pconn, ctx, project_id) != expected_revision:
            raise OwnerWorkspaceError(
                "stale_revision",
                "the Project changed after it was shown; refresh before trying again",
            )

        state, row, token = _acquire_or_replay(
            pconn, ctx, idempotency_key, operation, digest,
        )
        if state == "terminal":
            return json.loads(row["result_json"])

        # Bind this receipt to the Project before either denial or mutation.
        # The read-only Project projection can then expose a monotonic terminal
        # lifecycle generation without parsing result JSON or counting an
        # in-flight receipt that must retain its idempotent identity.
        _update_progress(
            pconn, ctx, idempotency_key, token,
            project_id=project_id, board_slug=project.board_slug,
        )

        approval = _confirm(
            ctx,
            operation=operation,
            digest=digest,
            description=f"{action.title()} Project {owner_project_name(project.name)!r}",
        )
        if not approval.get("approved"):
            result = {
                "ok": False,
                "error": "confirmation_denied",
                "reason": approval.get("reason"),
            }
            _finalize_receipt(
                pconn, ctx, idempotency_key, token,
                status="denied", result=result,
            )
            return result

        # Serialize every lifecycle writer on the Project's actual board from
        # the final compare-and-swap through durable receipt finalization. A
        # second approved action may already be waiting here, but it cannot
        # observe the old revision after the first mutation has landed.
        with _global_board_guard(project.board_slug):
            with write_txn(pconn):
                _assert_owns_lease(pconn, ctx, idempotency_key, token)
                current = projects_db.get_project(pconn, project_id)
                if current is None or not current.board_slug:
                    raise OwnerWorkspaceError(
                        "project_not_found", "the Project is unavailable",
                    )
                metadata = kanban_db.read_board_metadata(current.board_slug)
                current_revision = _project_lifecycle_revision(
                    pconn, ctx, project_id,
                )
                if current_revision != expected_revision:
                    result = {
                        "ok": False,
                        "error": "conflict",
                        "archived": bool(current.archived),
                        "execution_paused": bool(
                            metadata.get("dispatch_paused_by_owner")
                        ),
                    }
                elif action in {"pause", "resume"} and current.archived:
                    result = {
                        "ok": False,
                        "error": "conflict",
                        "archived": True,
                        "execution_paused": True,
                    }
                elif action in {"archive", "restore"} and (
                    bool(current.archived) == target_archived and row is None
                ):
                    result = {
                        "ok": False,
                        "error": "conflict",
                        "archived": bool(current.archived),
                        "execution_paused": bool(
                            metadata.get("dispatch_paused_by_owner")
                        ),
                    }
                elif action == "pause" and (
                    metadata.get("dispatch_paused_by_owner") is True and row is None
                ):
                    result = {
                        "ok": False,
                        "error": "conflict",
                        "archived": False,
                        "execution_paused": True,
                    }
                elif action == "resume" and (
                    kanban_db.board_dispatch_allowed(metadata) and row is None
                ):
                    result = {
                        "ok": False,
                        "error": "conflict",
                        "archived": False,
                        "execution_paused": False,
                    }
                else:
                    if action in {"archive", "restore"}:
                        _set_project_dispatch_state(
                            current.board_slug,
                            enabled=False,
                            paused_by_owner=True,
                        )
                        pconn.execute(
                            "UPDATE projects SET archived = ? WHERE id = ?",
                            (int(target_archived), project_id),
                        )
                        resulting_archived = target_archived
                        execution_paused = True
                    elif action == "pause":
                        _set_project_dispatch_state(
                            current.board_slug,
                            paused_by_owner=True,
                        )
                        resulting_archived = False
                        execution_paused = True
                    else:
                        # Resume is also the kernel's resume of a board
                        # restored from a retained copy: open its frozen
                        # gate first, or every write is refused.
                        _resume_restored_gate(current.board_slug)
                        _set_project_dispatch_state(
                            current.board_slug,
                            enabled=True,
                            paused_by_owner=False,
                        )
                        resulting_archived = False
                        execution_paused = False
                    result = {
                        "ok": True,
                        "action": action,
                        "project_slug": current.slug,
                        "archived": resulting_archived,
                        "execution_paused": execution_paused,
                    }

            _finalize_receipt(
                pconn, ctx, idempotency_key, token,
                status="committed", result=result,
            )
        return result
    finally:
        pconn.close()


# ---------------------------------------------------------------------------
# project_steward_snapshot (read-only)
# ---------------------------------------------------------------------------

_PROJECT_STEWARD_LIMIT = 12
_INTERNAL_TITLE_PREFIX = re.compile(
    r"^(?:(?:R(?:0[1-9]|1\d|2[0-5])|B(?:0[1-9]|1[0-2]))\s*(?:[—–:-])\s*)+",
    re.IGNORECASE,
)
_OWNER_TITLE_LIMIT = 240
_OWNER_PROJECT_NAME_LIMIT = 160
# Owner-authored prose, bounded on the way in (``retry_task``) and projected
# through the same egress on the way back out (the run receipt), so a reason
# that was storable is never cut on the way back to the owner who wrote it.
_OWNER_RETRY_REASON_LIMIT = 2_000
# What a projection returns when the input canonicalizes to nothing. Read-side
# placeholders for absent text, never a value to test against: an owner may
# legitimately write either of these exact strings, so the native write boundary
# reads emptiness from the canonical text itself instead of comparing to these.
_UNTITLED_WORK_ITEM = "Untitled work item"
_UNTITLED_PROJECT = "Untitled Project"

# LONE SURROGATES (U+D800-U+DFFF) are not Unicode scalar values at all. They
# survive inside a ``str`` — ``json.loads('"\\ud800"')`` produces one from a
# request body, and ``os.fsdecode`` produces U+DC80-U+DCFF for every byte of a
# path that is not valid UTF-8 — but encoding one raises
# ``UnicodeEncodeError``, so a name carrying one turns an owner read into a 500
# from FastAPI's JSON encoder instead of a projected name.
#
# Default-ignorable code points are removed by the shared Unicode 17.0 helper
# in tools.ansi_strip. This boundary adds only invalid lone surrogates.
_OWNER_DISPLAY_STRIP_RE = re.compile("[\ud800-\udfff]")
_OWNER_PRIVATE_WORK_ITEM_PATTERNS = (
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bgh[opsu]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._-]{16,}", re.IGNORECASE),
    re.compile(
        r"\b(?:api[_-]?key|secret|password|passwd|access[_-]?token)"
        r"\s*[:=]\s*\S+",
        re.IGNORECASE,
    ),
    re.compile(r"\b[0-9a-f]{64}\b", re.IGNORECASE),
    re.compile(
        r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-"
        r"[0-9a-f]{12}\b",
        re.IGNORECASE,
    ),
    # An internal id suffix always carries a digit (`run_1c1d27…`, `resp_9ff9…`);
    # the digit requirement keeps ordinary hyphenated words such as
    # "run-through" or "task-force" owner-visible.
    re.compile(
        r"\b(?:task|run|resp|claim)[_-](?=[0-9a-z]*\d)[0-9a-z]{6,}\b",
        re.IGNORECASE,
    ),
    re.compile(r"\braphael-[a-z0-9][a-z0-9_-]{2,}\b", re.IGNORECASE),
    re.compile(r"(?:^|\s)(?:/[A-Za-z0-9._-]+){2,}(?:\s|$)"),
    re.compile(r"\b[A-Za-z]:\\(?:[^\\\s]+\\)+[^\\\s]+"),
    re.compile(
        r"\bclaude\s+(?:opus|sonnet|haiku)(?:\s*\d+(?:\.\d+)*)?\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bgpt(?:[-\s]?\d[A-Za-z0-9._-]*)\b", re.IGNORECASE),
    re.compile(
        r"\b(?:gpt|claude|gemini|llama|mistral|deepseek|qwen|grok)-"
        r"[A-Za-z0-9._-]*\d[A-Za-z0-9._-]*\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:openai|anthropic|google|aws|azure|bedrock)\s*[:/]\s*"
        r"[A-Za-z0-9._-]+\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:openai|anthropic|claude|gpt|gemini|llama|mistral|deepseek|"
        r"qwen|grok|bedrock|opus|sonnet|haiku)\b",
        re.IGNORECASE,
    ),
)
_OWNER_STATE_LABELS = {
    "triage": "Needs attention",
    "todo": "Planned",
    "scheduled": "Scheduled",
    "ready": "Ready",
    "running": "In progress",
    "blocked": "Blocked",
    "review": "Being checked",
    "done": "Completed",
}
_OWNER_BLOCK_REASONS = {
    "needs_input": "Waiting for owner input",
    "dependency": "Waiting for another piece of work",
    "capability": "A required capability is not available",
    "transient": "A temporary problem needs another attempt",
}


def _owner_timestamp(value: Any) -> Optional[str]:
    if value is None:
        return None
    try:
        return datetime.fromtimestamp(int(value), timezone.utc).isoformat().replace(
            "+00:00", "Z"
        )
    except (OSError, OverflowError, TypeError, ValueError):
        return None


# What directly surrounds a mask, so that the shared list can read the mask on its own.
_AROUND_MASK = re.compile(
    r"(?i)(?:(?<=authorization: )(?:basic|bearer) )?[\"']?\*\*\*[\"']?\s*"
)
# More of a secret in the same word behind its mask. "&user=" starts the next value of a web
# address, "'s" belongs to the sentence, and a comma, bracket or dash ends the word.
_REST_BEHIND_MASK = re.compile(r"\*\*\*(?!&[\w.-]+=|'s\b)[^\s\w,;()\[\]{}<>…–—-]*\w")


def _without_unsafe_characters(value: Any) -> str:
    """Remove the characters that :func:`_owner_display_text` takes out before it masks."""
    from tools.ansi_strip import sanitize_display_text, strip_default_ignorables
    from tools.threat_patterns import INVISIBLE_CHARS

    text = strip_default_ignorables(sanitize_display_text(str(value or "")))
    text = _OWNER_DISPLAY_STRIP_RE.sub("", text)
    return "".join(char for char in text if char not in INVISIBLE_CHARS)


def _shows_part_of_secret(cleaned: str, masked: str) -> bool:
    """Whether the masking left any character of a secret in ``masked``."""
    from agent.redact import redact_sensitive_text

    whole = redact_sensitive_text(
        cleaned, force=True, redact_url_credentials=True, redact_phones=False, keep_ends=False,
    )
    return (
        whole != masked
        or _REST_BEHIND_MASK.search(masked) is not None
        # The mask took the opening quote, so the closing one ends the rest of the secret.
        or any(
            cleaned.count(quote) > masked.count(quote)
            and re.search(rf"\*\*\*[^{quote}]*[^\s*{quote}]{quote}(?!\w)", masked)
            for quote in "\"'"
        )
    )


def _name_is_refused(text: str, kind: str) -> bool:
    """Whether the shared list hides a name.

    The list also refuses a secret that the platform's masking replaces completely. Such a
    name reads around the stars, when the list finds nothing else in it.
    """
    from agent.redact import redact_sensitive_text

    if check_owner_text(text, kind) == text:
        return False
    if check_owner_text(text, kind, rules_of="planner_prose") != text:
        return True
    masked = redact_sensitive_text(
        _without_unsafe_characters(text), force=True, redact_url_credentials=True,
        redact_phones=False,
    )
    # The line breaks stay, because the list also finds a secret that one of them splits.
    alone = _AROUND_MASK.sub("*** ", masked)
    return "***" not in alone or check_owner_text(alone, kind) != alone


def _owner_display_text(
    value: Any, *, limit: int, strip_internal_prefix: bool = False,
    name_kind: str | None = None,
) -> str:
    """Sanitize, redact, normalize and bound one owner-visible string.

    This is an owner-facing NON-navigation egress boundary: nothing
    projected here is ever followed as a link, so redaction runs in the
    strict URL-credential mode. Credential-named query parameters,
    pre-signed signatures and ``user:password@`` userinfo are masked instead
    of being left actionable the way an ordinary tool flow needs them.

    Unsafe control/display characters are removed FIRST, reusing the
    repository's own sanitizers rather than a private character list:
    ``tools.ansi_strip`` for NUL/C0/C1/DEL, ESC sequences and the invisible
    plane-14 tag characters, and ``tools.threat_patterns.INVISIBLE_CHARS``
    for zero-width characters, bidi overrides/isolates and the interlinear
    annotation frame. :data:`_OWNER_DISPLAY_STRIP_RE` adds the removals that
    belong to THIS boundary and not to a global threat scan — the
    default-ignorable controls, the plain bidi marks and the lone surrogates.
    Doing all of it before redaction means a credential cannot survive by
    splitting its own token, or a query key its own name, across a character
    the owner cannot see; doing it at all means the text cannot reorder or
    hide what the owner is shown, cannot spend the display bound on nothing,
    and cannot break the JSON encoding of the response carrying it. Safe human
    Unicode is left exactly as written. Whitespace collapse (which also folds
    U+2028/U+2029), the optional internal-prefix strip, and the ``limit``
    Unicode code point bound then apply to already-sanitized,
    already-redacted text.

    ``strip_unicode_tags`` runs once more AFTER that bound, and the order
    matters: the first pass preserves the three pinned RGI subdivision flags
    whole, so the code point slice can land inside one and leave dangling
    invisible tag characters behind a visible U+1F3F4 base — exactly the
    smuggling frame the boundary exists to remove, and what the Workspace
    correctly rejects. Re-running the same pinned sanitizer on the bounded
    text keeps an intact flag intact and reduces a cut one to its visible
    black-flag base, with no grapheme parsing of our own.

    The final ``strip`` closes that tail: the bound is a raw code point slice,
    so it can cut mid-word and leave the whitespace before it stranded at the
    end. Without the strip a projected string would not survive being
    projected again — the second pass's whitespace collapse would shorten it —
    and every surface comparing a response against the canonical projection
    treats that disagreement as a rejection.
    """
    from agent.redact import redact_sensitive_text
    from tools.ansi_strip import strip_unicode_tags

    cleaned = _without_unsafe_characters(value)
    text = redact_sensitive_text(
        cleaned, force=True, redact_url_credentials=True, redact_phones=name_kind is None,
    )
    # A name reads around a secret that is masked completely. It is hidden whole when any
    # character of the secret is left, also of one that removing a control has rejoined.
    if name_kind and text != cleaned and _shows_part_of_secret(cleaned, text):
        return check_owner_text(None, name_kind)
    text = " ".join(text.split())
    if strip_internal_prefix:
        text = _INTERNAL_TITLE_PREFIX.sub("", text).strip()
    # The mask of a short secret is longer than the secret. A name that it makes too long is replaced whole, not cut.
    if name_kind and len(text) > limit:
        return check_owner_text(None, name_kind)
    return strip_unicode_tags(text[:limit]).strip()


def _holds_private_work_item_detail(
    given: str, title: str, name_kind: str | None = None
) -> bool:
    """Whether ``title`` matches a private pattern outside ``given``'s Claude Designs.

    ``name_kind`` is the one :func:`_owner_display_text` displayed ``title`` with.
    """
    passed: dict[int, int] = {}
    names = claude_designs(given)
    if names:
        flipped = list(given)
        for start, end in names:
            flipped[start:end] = given[start:end].swapcase()
        # Display can make a name or break one; the flipped case marks those it kept.
        shown = _owner_display_text(
            "".join(flipped), limit=_OWNER_TITLE_LIMIT, strip_internal_prefix=True, name_kind=name_kind
        )
        if len(shown) == len(title):
            passed = {
                start: end
                for start, end in claude_designs(title)
                if shown[start:end] == title[start:end].swapcase()
            }
    for pattern in _OWNER_PRIVATE_WORK_ITEM_PATTERNS:
        match = pattern.search(title)
        while match and match.end() <= passed.get(match.start(), -1):
            match = pattern.search(title, match.start() + 1)
        if match:
            return True
    return False


def owner_title(value: Any) -> str:
    """Return the canonical owner-safe, single-line work-item title.

    See :func:`_owner_display_text` for the egress contract. A work-item
    title additionally loses the internal ``B03 — ``-style dispatcher prefix,
    which is Raphael's own bookkeeping and means nothing to the owner.

    An empty title becomes :data:`_UNTITLED_WORK_ITEM`. A title failing the
    owner-text policy's title check
    (:func:`hermes_cli.owner_text.check_owner_text`) on the whole raw input —
    before any line break is collapsed, its length included, so an overlong
    title is refused rather than cut — or holding a private pattern, other
    than within a Claude Design that check finds in the raw input and display
    leaves whole, or failing the check once displayed, becomes the policy's
    fixed title sentence. A secret that the masking replaces completely does
    not fail the check, see :func:`_name_is_refused`.
    """
    raw = str(value or "")
    if raw.strip() and _name_is_refused(raw, "title"):
        return check_owner_text(None, "title")
    title = _owner_display_text(
        value, limit=_OWNER_TITLE_LIMIT, strip_internal_prefix=True, name_kind="title"
    )
    if not title:
        return _UNTITLED_WORK_ITEM
    if _holds_private_work_item_detail(raw, title, "title"):
        return check_owner_text(None, "title")
    return check_owner_text(None, "title") if _name_is_refused(title, "title") else title


def _wait_line(text: str) -> str:
    """The app needs one line here. Keep the original question for Telegram and the answer."""
    return " ".join(text.split())


def owner_wait_texts(conn: sqlite3.Connection, waits: dict) -> dict[str, str]:
    """Keep the original display of cards that have their own route."""
    if not waits:
        return {}
    special = {task for task, wait in waits.items() if wait["kind"] == owner_questions.GAVE_UP_STOP}
    tasks = list(waits.keys() - special)
    special.update(task for task, left in decision_missing_inputs(conn, tasks).items() if left)
    # A previous declaration does not own a later stop on the same card.
    declared = [
        task for (task,) in conn.execute(
            "SELECT DISTINCT task_id FROM task_events WHERE kind IN (?, 'design_options_declared') "
            "AND task_id IN (" + ",".join("?" for _ in tasks) + ")",
            (owner_questions.DECLARED_EVENT, *tasks),
        ).fetchall()
    ] if tasks else []
    if declared:
        special.update(owner_questions.current_questions(conn, declared))
        special.update(decision_design_options(conn, declared))
    return {
        task: owner_stop_reason(wait["reason"]) if task in special
        else owner_questions.plain_wait_text(wait["kind"], wait["reason"])
        for task, wait in waits.items()
    }


def owner_stop_reason(
    value: Any,
    *,
    fallback: str = "Raphael needs your answer before this work can continue.",
) -> str:
    """Return the owner-safe reason a piece of work stopped, or ``fallback``.

    Same egress contract as :func:`owner_title` — see
    :func:`_owner_display_text` — bounded at 500 code points. A reason that is
    empty after cleaning, or whose cleaned or raw text fails the owner-text
    policy's stop-reason check (:func:`hermes_cli.owner_text.check_owner_text`),
    is replaced whole by the fixed ``fallback`` sentence rather than shown in
    part. An overlong reason also gets the whole fallback. Both stop-reason
    kinds hold the same rules, so ``fallback``
    alone decides which sentence the owner reads.
    """
    if isinstance(value, str) and len(value) > owner_questions.MAX_QUESTION_LENGTH:
        return fallback
    reason = _owner_display_text(value, limit=owner_questions.MAX_QUESTION_LENGTH)
    if any(
        check_owner_text(text, "stop_reason_decision") != text
        for text in (reason, str(value or ""))
    ):
        return fallback
    return reason


def owner_project_name(value: Any) -> str:
    """Return the canonical owner-safe, single-line Project display name.

    Same egress contract as :func:`owner_title` — see
    :func:`_owner_display_text` — with two deliberate differences. The bound
    is 160 code points, matching the bound ``commit_task_graph`` accepts when
    a Project name is first written, so a name that was storable is never cut
    on the way back out. And no internal-prefix strip runs: a Project name is
    owner-authored text, not an internally-labelled work item, so a name that
    happens to start like a dispatcher prefix must survive intact.

    Every owner-facing surface that shows a Project name projects it through
    here, so the name an owner reads in a Project list, a snapshot, a steward
    report or a decision cannot disagree between surfaces.

    An empty name becomes :data:`_UNTITLED_PROJECT`. A name failing the
    owner-text policy's project-name check
    (:func:`hermes_cli.owner_text.check_owner_text`) on the whole raw input —
    before any line break is collapsed, its length included, so an overlong
    name is refused rather than cut — or on the displayed name becomes the
    policy's fixed project-name sentence. A secret that the masking replaces
    completely does not fail the check, see :func:`_name_is_refused`.
    """
    raw = str(value or "")
    if raw.strip() and _name_is_refused(raw, "project_name"):
        return check_owner_text(None, "project_name")
    name = _owner_display_text(value, limit=_OWNER_PROJECT_NAME_LIMIT, name_kind="project_name")
    if not name:
        return _UNTITLED_PROJECT
    if _name_is_refused(name, "project_name"):
        return check_owner_text(None, "project_name")
    return name


def owner_run_status(status: Any) -> Any:
    """A run status, or one of its events, as the owner reads it.

    The failure reason (``error``, and the bare ``error_reason`` a refused
    owner mutation adds) passes the owner-text policy's stored-failure check
    (:func:`hermes_cli.owner_text.check_owner_text`): a reason it refuses is
    replaced whole by the policy's fixed sentence. A new mapping is returned;
    the transport status, the queued event and the durable row keep exactly
    what they recorded.
    """
    if not isinstance(status, dict):
        return status
    return {
        key: (
            check_owner_text(value, "stored_failure")
            if key in ("error", "error_reason") and isinstance(value, str)
            else value
        )
        for key, value in status.items()
    }


# The fields of a structured planner reply that hold the planner's own prose.
# Titles and Project names keep their own checks; routes, sizes, paths and
# references are not prose.
_OWNER_REPLY_PROSE_KEYS = frozenset({
    "message", "summary", "specification", "current_milestone",
    "owner_visible_result", "project_description", "impact",
    "later_milestones", "body", "reason",
})


def owner_reply_prose(reply: Any) -> Any:
    """A structured planner reply with its prose checked, field by field.

    Every piece of planner prose, at any depth (a created task's ``body``, a
    change's ``reason``), passes the owner-text policy's planner-prose check:
    a field it refuses is replaced whole by the policy's fixed sentence, and
    every other field is returned as it is. A new value is returned; ``reply``
    itself, and so the stored transcript, is never changed.
    """
    def _checked(value: Any, prose: bool) -> Any:
        if isinstance(value, dict):
            return {
                key: _checked(item, key in _OWNER_REPLY_PROSE_KEYS)
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [_checked(item, prose) for item in value]
        if prose and isinstance(value, str) and value.strip():
            return check_owner_text(value, "planner_prose")
        return value

    return _checked(reply, False)


def _native_owner_title(value: Any, field: str) -> str:
    """Canonicalize one work-item title Hermes itself is about to write.

    The stored title is :func:`owner_title`'s own answer for the whole raw
    input, taken before the request digest, the owner's approval, persistence
    and the replay comparison bind to it, so the stored and the shown title
    cannot differ. A title that is missing, longer than
    :data:`_OWNER_TITLE_LIMIT` once trimmed, without owner-visible text or
    holding private operational detail is refused instead of stored.
    """
    stored = owner_title(value)
    raw = _bounded_text(value, field, limit=_OWNER_TITLE_LIMIT)
    title = _owner_display_text(
        raw,
        limit=_OWNER_TITLE_LIMIT,
        strip_internal_prefix=True,
    )
    if not title:
        raise OwnerWorkspaceError(
            "invalid_argument", f"{field} has no owner-visible text",
        )
    if _holds_private_work_item_detail(raw, title):
        raise OwnerWorkspaceError(
            "invalid_argument", f"{field} contains private operational detail",
        )
    return stored


def _native_owner_project_name(value: Any, field: str) -> str:
    """Canonicalize one Project name Hermes itself is about to write.

    Same contract as :func:`_native_owner_title`: the stored name is
    :func:`owner_project_name`'s own answer for the whole raw input, and a
    name that is missing, longer than :data:`_OWNER_PROJECT_NAME_LIMIT` once
    trimmed or without owner-visible text is refused instead of stored.
    """
    stored = owner_project_name(value)
    raw = _bounded_text(value, field, limit=_OWNER_PROJECT_NAME_LIMIT)
    name = _owner_display_text(raw, limit=_OWNER_PROJECT_NAME_LIMIT, name_kind="project_name")
    if not name:
        raise OwnerWorkspaceError(
            "invalid_argument", f"{field} has no owner-visible text",
        )
    return stored


def _open_read_only_sqlite(path, *, label: str) -> sqlite3.Connection:
    if not path.is_file():
        raise OwnerWorkspaceError(
            "snapshot_unavailable", f"{label} is unavailable"
        )
    try:
        conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only = ON")
        return conn
    except (OSError, sqlite3.Error) as exc:
        raise OwnerWorkspaceError(
            "snapshot_unavailable", f"{label} could not be opened read-only"
        ) from exc


def _completed_removal_state(project_id: str) -> Optional[dict]:
    """The removal_state of a COMPLETED removal of this Project, or None."""
    try:
        with projects_db.connect_closing() as conn:
            state = _project_removal_state(conn, project_id, None)
    except (OSError, sqlite3.Error):
        return None
    if state is not None and state["phase"] == "done":
        return state
    return None


def _owner_project_summary(project_id: str) -> Optional[dict]:
    """Raphael's summary of this Project as the owner may read it, or None.

    Read from the registry file ``list_committed_projects`` reads, opened
    read-only because no GET may migrate or mutate it. Each text passes the
    owner-text policy's planner-prose check, and a refused one comes back as
    that kind's fixed sentence. No decision waiting is absence rather than
    text, so it stays None and never reaches the policy.
    """
    conn = _open_read_only_sqlite(projects_db.projects_db_path(), label="projects.db")
    try:
        stored = projects_db.get_project_summary(conn, project_id)
    except sqlite3.Error as exc:
        raise OwnerWorkspaceError(
            "snapshot_unavailable", "the Project summary could not be read"
        ) from exc
    finally:
        conn.close()
    if stored is None:
        return None
    decision = stored["owner_decision"]
    return {
        "outcome": check_owner_text(stored["outcome"], "planner_prose"),
        "next_action": check_owner_text(stored["next_action"], "planner_prose"),
        "owner_decision": (
            None if decision is None else check_owner_text(decision, "planner_prose")
        ),
        "written_at": stored["written_at"],
        "revision": stored["revision"],
    }


def _deleted_project_steward(
    project_name: Any, lookback_days: int, removal_state: dict,
) -> dict:
    """The steward projection of a Project whose board has been removed."""
    return {
        "schema_version": 2,
        "project": {"name": owner_project_name(project_name)},
        "generated_at": _owner_timestamp(_now()),
        "lookback_days": lookback_days,
        "execution": {
            "state": "deleted",
            "summary": (
                "This Project was deleted. Its retained copy can be restored."
                if removal_state["restorable"] else "This Project was deleted."),
            "paused": False},
        "counts": dict.fromkeys(
            ("open", "completed_in_window", "needs_attention", "awaiting_review"), 0),
        "progress": [], "needs_attention": [], "decisions_needed": [],
        "active_work": [], "stale_candidates": [],
        "truncated": dict.fromkeys(
            ("progress", "needs_attention", "decisions_needed", "active_work",
             "stale_candidates"), False),
        "removal_state": removal_state,
    }


def _owner_rework_task_ids(conn: sqlite3.Connection, project_id: str) -> set[str]:
    """Return the ids of the rework cards this Project's returned reviews opened.

    A review that asks for changes records each follow-up card it opened as a
    kernel-written ``review_followup_recorded`` event on the reviewed card;
    those payloads are the only evidence read here, never a card's title.
    One read-only query.
    """
    rework_ids: set[str] = set()
    for row in conn.execute(
        "SELECT e.payload FROM task_events e JOIN tasks t ON t.id = e.task_id "
        "WHERE t.project_id = ? AND e.kind = 'review_followup_recorded'",
        (project_id,),
    ).fetchall():
        try:
            payload = json.loads(row["payload"]) if row["payload"] else {}
        except (TypeError, ValueError):
            continue
        followup_id = payload.get("followup_task_id") if isinstance(payload, dict) else None
        if isinstance(followup_id, str) and followup_id:
            rework_ids.add(followup_id)
    return rework_ids


@dataclass(frozen=True)
class DatedProjectScope:
    """The one Project a dated report run may read, proven when the run starts.

    ``project_id`` None is the deny-all state: the run reads no Project.
    ``actor``/``profile`` are the trusted owner whose receipt proved it, and
    ``saved_at`` is the job's creation instant in epoch seconds.
    ``project_created_at`` is set only for a job whose owner approval receipt
    (facts m2-r20) still names this slug: the Project row must have exactly
    that creation time. ``ended`` is
    set when the fire ends, and ``cancel`` is the scheduler's own signal that
    the fire was cancelled or lost its claim: once either is set, every
    context copied from the run refuses, and none becomes unscoped.
    """

    project_id: Optional[str] = None
    slug: str = ""
    actor: str = ""
    profile: str = ""
    saved_at: Optional[float] = None
    project_created_at: Optional[int] = None
    ended: threading.Event = field(
        default_factory=threading.Event, compare=False, repr=False
    )
    cancel: Any = field(default=None, compare=False, repr=False)
    # Private, for this one run: each snapshot read of exactly the bound ID, by any agent sharing
    # the run's scope, appends ("attempt", token, tool call ID or "", bound ID) as it begins, before
    # its admission; the admitted read appends ("settled", token, "not_found" or "ok") as part of its
    # own completion, before it raises project_not_found or returns its snapshot ("ok" only while the
    # fire is open), so under the board's register lock, in the order the reads held it. The token is
    # that read's own object(), never a model-supplied ID; the scheduler counts an attempt left
    # unsettled (refused, failed otherwise, unfinished when it captures) unknown.
    _lookup_settled: list = field(default_factory=list, init=False, compare=False, repr=False)

    def is_open(self) -> bool:
        """Whether the fire is still open: not ended, not cancelled, its claim
        still held. A signal that cannot be read counts as closed."""
        try:
            return not self.ended.is_set() and not (
                self.cancel is not None and self.cancel.is_set()
            )
        except Exception:
            return False


# Set only inside a cron agent worker (run_in_dated_project_scope); tool
# dispatch carries it to its worker threads with the rest of the context.
_dated_project_scope: contextvars.ContextVar[Optional[DatedProjectScope]] = (
    contextvars.ContextVar("dated_project_scope", default=None)
)
# The shape of a registered Project ID: only such an ID enters a run's hint.
_DATED_PROJECT_ID = re.compile(r"[A-Za-z0-9_-]{1,100}")
_SQLITE_SIDE_FILES = ("-wal", "-shm", "-journal")


def _sqlite_side_files(path: Path) -> dict:
    """The SQLite side files beside ``path``, by suffix, with inode and size."""
    found = {}
    for suffix in _SQLITE_SIDE_FILES:
        with contextlib.suppress(FileNotFoundError):
            stat = os.stat(f"{path}{suffix}")
            found[suffix] = (stat.st_ino, stat.st_size)
    return found


def _dated_store_state(path: Path) -> tuple:
    main = os.stat(path)
    return (main.st_dev, main.st_ino, main.st_size, main.st_mtime_ns), _sqlite_side_files(path)


# A dated read holds the store's SQLite SHARED lock in this helper child, not
# in Hermes: POSIX record locks belong to the process, so opening, locking or
# closing a store file raw here would drop the locks Hermes's own SQLite
# connections hold. It locks as SQLite does (the pending byte, then the shared
# range, then frees the pending byte), within its bound, prints the device
# and inode it locked, and holds the lock until its stdin closes. It starts
# isolated with no site (-I -S), so it runs no code Hermes did not approve.
_DATED_LOCK_HELPER = """
import fcntl, os, sys, time
fd = os.open(sys.argv[1], os.O_RDONLY)
deadline = time.monotonic() + float(sys.argv[2])
while True:
    try:
        fcntl.lockf(fd, fcntl.LOCK_SH | fcntl.LOCK_NB, 1, 0x40000000)
        try:
            fcntl.lockf(fd, fcntl.LOCK_SH | fcntl.LOCK_NB, 510, 0x40000002)
        finally:
            fcntl.lockf(fd, fcntl.LOCK_UN, 1, 0x40000000)
        break
    except OSError:
        if time.monotonic() >= deadline:
            sys.exit(1)
        time.sleep(0.01)
st = os.fstat(fd)
sys.stdout.write("%d %d\\n" % (st.st_dev, st.st_ino))
sys.stdout.flush()
sys.stdin.read()
"""
_DATED_STORE_LOCK_SECONDS = 5.0
_DATED_HELPER_START_SECONDS = 10.0


def _dated_store_unlock(helper: subprocess.Popen) -> None:
    """End a lock helper, and with it its lock: close its pipes, kill and reap it."""
    try:
        with contextlib.suppress(OSError):
            helper.stdin.close()
        helper.kill()
        helper.wait()
    finally:
        helper.stdout.close()


def _dated_store_lock(path: Path, scope: Optional[DatedProjectScope]) -> tuple:
    """Start the helper that holds ``path``'s SHARED lock and return it, with
    the device and inode it locked, once it holds the lock. ``OSError``, the
    helper gone, without fcntl, when the helper cannot start or exits, the
    lock is not given in time, or ``scope``, open when the wait starts,
    closes while the helper waits (a read admitted before its fire ended
    keeps its order)."""
    if fcntl is None:
        raise OSError(f"{path.name}: its SQLite lock cannot be held here")
    watch = scope if scope is not None and scope.is_open() else None
    helper = subprocess.Popen(
        [sys.executable, "-I", "-S", "-c", _DATED_LOCK_HELPER, os.fspath(path), str(_DATED_STORE_LOCK_SECONDS)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + _DATED_STORE_LOCK_SECONDS + _DATED_HELPER_START_SECONDS
        while not select.select([helper.stdout], [], [], _POLL_INTERVAL_SECONDS)[0]:
            if time.monotonic() >= deadline or (watch is not None and not watch.is_open()):
                raise OSError(f"{path.name}: its SQLite lock was not given in time")
        locked = helper.stdout.readline().split()
        if len(locked) != 2 or (watch is not None and not watch.is_open()):
            raise OSError(f"{path.name}: its SQLite lock is not held")
        return helper, (int(locked[0]), int(locked[1]))
    except BaseException:
        _dated_store_unlock(helper)
        raise


class _DatedStoreConnection(sqlite3.Connection):
    """A dated reader's connection: its close raises ``OSError`` when the
    read may not be whole (the lock helper died, the main file was replaced
    or, for an immutable read, changed or gained a -wal or -shm), so the read
    is not used, and always ends the lock helper after the connection."""

    store = None

    def close(self) -> None:
        store, self.store = self.store, None
        try:
            super().close()
            if store is None:
                return
            path, state, helper, wal = store
            after = _dated_store_state(path)
            if helper.poll() is not None or (
                after[0][:2] != state[0][:2] if wal
                else after[0] != state[0] or {"-wal", "-shm"} & (after[1].keys() - state[1].keys())
            ):
                raise OSError(f"{path.name} changed while a dated report read it")
        finally:
            if store is not None:
                _dated_store_unlock(store[2])


def _dated_connection(path: Path) -> sqlite3.Connection:
    """A consistent read-only connection for a dated report that cannot
    create a file; else ``OSError`` before any open, as for a missing store.

    A -journal, or a -wal with content, refuses at once. Otherwise a helper
    holds the store's SHARED lock until the connection closes (see
    ``_DATED_LOCK_HELPER``), and the run's scope closing while it waits
    refuses. Under that lock no rollback writer writes the main file, no
    last WAL connection removes the -wal and -shm, and no journal mode
    changes. With both the -wal and the -shm there, the store is read in one
    read transaction (WAL commits made meanwhile stay out of it); with
    neither a -wal nor a -journal, through an immutable read of the main
    file alone, which raises on close if a WAL writer came meanwhile; any
    other file set refuses before the open.
    """
    state = _dated_store_state(path)
    side = state[1]
    if "-journal" in side or side.get("-wal", (0, 0))[1]:
        raise OSError(f"{path.name}: its commits may not all be in its main file")
    helper, locked = _dated_store_lock(path, _dated_project_scope.get())
    conn = None
    try:
        state = _dated_store_state(path)
        side = state[1]
        wal = "-wal" in side and "-shm" in side and "-journal" not in side
        if state[0][:2] != locked or not (wal or ("-wal" not in side and "-journal" not in side)):
            raise OSError(f"{path.name}: its files do not allow a consistent read")
        conn = sqlite3.connect(
            path.resolve().as_uri() + ("?mode=ro" if wal else "?mode=ro&immutable=1"),
            uri=True, factory=_DatedStoreConnection,
        )
        conn.store = (path, state, helper, wal)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only = ON")
        if wal:
            conn.execute("BEGIN")
        return conn
    except BaseException:
        if conn is None or conn.store is None:
            _dated_store_unlock(helper)
        if conn is not None:
            conn.close()
        raise


@contextmanager
def _dated_store(path: Path):
    """``_dated_connection`` for a dated report's binding proof."""
    conn = _dated_connection(path)
    try:
        yield conn
    finally:
        conn.close()


@contextmanager
def _dated_register_lock(slug: str):
    """The board's register lock, which every lifecycle transition of the
    board takes, held without creating anything: a missing lock file or lock
    directory raises, as does a lock not held within the register's timeout."""
    path = kanban_db.register_lock_path(slug)
    deadline = time.monotonic() + max(0.0, float(kanban_db.REGISTER_LOCK_TIMEOUT_SECONDS))
    lock_file = path.with_name(path.name + ".init.lock")
    with open(lock_file, "rb") as handle:
        while True:
            try:
                if fcntl:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                else:  # pragma: no cover - Windows-only path
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(_POLL_INTERVAL_SECONDS)
        try:
            yield
        finally:
            if fcntl:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            else:  # pragma: no cover - Windows-only path
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def _dated_binding_project_id(scope: DatedProjectScope) -> Optional[str]:
    """The ID of the one live, receipt-owned Project on ``scope.slug``, or None.

    Metadata only, over read-only connections that create nothing: from the
    snapshot's own root registry, the Project row and the owner's committed
    receipts for that one Project (by their stored association, each through
    the one receipt validator); from the board register, the board's live
    entry; then the board's ownership record, which must be positively
    verified. No board is opened. A removal frees a slug for a new Project,
    and a re-created Project can carry the same derived ID, so the row must
    also predate the job (``scope.saved_at``) by a whole second, and, for the
    selection an owner approval receipt names, have exactly the creation time
    the receipt saved (``scope.project_created_at``).
    """
    if scope.saved_at is None:
        return None
    registry = kanban_db.kanban_home() / "projects.db"
    with _dated_store(registry) as conn:
        rows = conn.execute(
            "SELECT id, slug, board_slug, archived, created_at FROM projects "
            "WHERE slug = ? OR board_slug = ?",
            (scope.slug, scope.slug),
        ).fetchall()
        if len(rows) != 1:
            return None
        row = rows[0]
        project_id, created_at = row["id"], row["created_at"]
        # The predate check below trusts scope.saved_at, the stored job's
        # created_at. No public update can change created_at (cron.jobs
        # reserves it, facts m2-r20), and a job with an owner approval receipt
        # must keep exactly the receipt's saved_at and, for the selection the
        # receipt names, the Project's saved creation time. The trust boundary
        # still excludes replacing the store file on the host.
        if (
            type(project_id) is not str
            or not _DATED_PROJECT_ID.fullmatch(project_id)
            or row["slug"] != scope.slug
            or row["board_slug"] != scope.slug
            or bool(row["archived"])
            or type(created_at) is not int
            or not 0 < created_at <= scope.saved_at - 1
            or (
                scope.project_created_at is not None
                and created_at != scope.project_created_at
            )
        ):
            return None
        receipts = conn.execute(
            "SELECT operation, result_json FROM owner_workspace_receipts "
            "WHERE actor = ? AND profile = ? AND status = 'committed' "
            "AND operation IN ('owner_workspace_bootstrap', 'owner_task_graph_commit') "
            "AND (project_id = ? OR CASE WHEN json_valid(result_json) "
            "THEN json_extract(result_json, '$.project_id') END = ?)",
            (scope.actor, scope.profile, project_id, project_id),
        ).fetchall()
        # An unreadable receipt raises: the proof cannot be made.
        if not any(
            decode_committed_owner_receipt(
                row["result_json"], str(row["operation"])
            )["project_id"].strip() == project_id
            for row in receipts
        ):
            return None
    with _dated_store(kanban_db.register_db_path()) as conn:
        entries = conn.execute(
            "SELECT lifecycle FROM board_register WHERE board_name = ?", (scope.slug,),
        ).fetchall()
    if [row["lifecycle"] for row in entries] != [kanban_db.BoardLifecycle.LIVE.value]:
        return None
    if not kanban_db.board_exists(scope.slug):
        return None
    metadata = kanban_db.read_board_metadata(scope.slug)
    if (
        metadata.get("ownership_verified") is not True
        or metadata.get("project_id") != project_id
    ):
        return None
    return project_id


def resolve_dated_project_scope(
    job: dict, agent: Any, cancel: Any = None
) -> Optional[DatedProjectScope]:
    """The run-local allowance for one cron job admitted to a run.

    Only a dated (``once``) job is scoped, and always: to the Project saved
    with it when the stored record proves that binding, else to deny-all. A
    run whose effective tools (``agent``) do not admit project_steward_snapshot
    is deny-all before any lookup. ``cancel`` is the scheduler's cancel and
    claim-loss signal for the fire, which the bound scope's every read checks.
    A job saved with an owner approval receipt (facts m2-r20) must keep the
    receipt's saved_at; while it still names the receipt's Project slug, the
    Project must be the receipt's, with its saved creation time. An edited
    Project selection runs under the ordinary checks alone.
    Never raises; the stored job is not changed.
    """
    schedule = job.get("schedule")
    if not isinstance(schedule, dict) or schedule.get("kind") != "once":
        return None
    slug = job.get("project")
    try:
        if (
            isinstance(slug, str) and projects_db.normalize_slug(slug) == slug
            and _admits_project_snapshot(agent)
        ):
            saved_at = job.get("created_at")
            saved = datetime.fromisoformat(saved_at)
            # Exactly as create_job stores it: aware, and no trailing text.
            if saved.tzinfo is not None and saved.isoformat() == saved_at:
                from cron.jobs import stored_report_receipt

                receipt = stored_report_receipt(job.get("id"))  # unreadable: raises, deny-all
                if receipt is not None and receipt["saved_at"] != saved_at:
                    return DatedProjectScope()
                approved = receipt is not None and receipt["slug"] == slug
                with _owner_executor_scope():
                    owner = resolve_owner_context()
                claim = DatedProjectScope(
                    None, slug, owner.actor, owner.profile, saved.timestamp(),
                    project_created_at=receipt["project_created_at"] if approved else None,
                )
                project_id = _dated_binding_project_id(claim)
                if project_id is not None and (
                    not approved or project_id == receipt["project_id"]
                ):
                    return DatedProjectScope(
                        project_id, slug, owner.actor, owner.profile, claim.saved_at,
                        project_created_at=claim.project_created_at, cancel=cancel,
                    )
    except Exception:  # an unprovable binding reads no Project
        pass
    return DatedProjectScope()


def report_approval_account(session: Any) -> Optional[str]:
    """The user ID of ``session`` when it is a verified, unexpired session of
    the one configured basic dashboard account (facts m2-r20, point 9); None
    for any other caller, including a kanban worker."""
    from hermes_cli.dashboard_auth import registry
    from hermes_cli.dashboard_auth.base import Session

    if os.environ.get("HERMES_KANBAN_TASK") or not isinstance(session, Session):
        return None
    provider = registry.get_provider("basic")
    account = getattr(provider, "_username", None)
    token = session.access_token
    if (
        getattr(provider, "name", None) != "basic"
        or not isinstance(account, str) or not account
        or session.provider != "basic"
        or not isinstance(token, str) or not token
    ):
        return None
    verified = provider.verify_session(access_token=token)
    if (
        not isinstance(verified, Session)
        or verified.provider != "basic"
        or not isinstance(verified.user_id, str)
        or verified.user_id != session.user_id
        or not secrets.compare_digest(verified.user_id.encode("utf-8"), account.encode("utf-8"))
        or type(verified.expires_at) is not int
        or verified.expires_at <= time.time()
    ):
        return None
    return verified.user_id


def _committed_report_project(
    ctx: OwnerContext, project_id: str, slug: str, lifecycle_revision: Optional[int] = None,
) -> bool:
    """Whether the owner's committed Projects hold exactly one live Project
    with this ID and slug (and, when given, this lifecycle revision)."""
    matches = [
        item for item in list_committed_projects(ctx, lifecycle_revision=True)
        if item.get("project_id") == project_id
        and item.get("slug") == slug
        and not item.get("archived")
        and (
            lifecycle_revision is None
            or (type(item.get("lifecycle_revision")) is int
                and item["lifecycle_revision"] == lifecycle_revision)
        )
    ]
    return len(matches) == 1


def _report_project_created_at(project_id: str, slug: str) -> int:
    """The creation time of the Project row ``project_id`` on ``slug`` in the
    shared root registry, read only; anything ambiguous raises."""
    with _dated_store(kanban_db.kanban_home() / "projects.db") as conn:
        rows = conn.execute(
            "SELECT id, slug, board_slug, archived, created_at FROM projects "
            "WHERE slug = ? OR board_slug = ? OR id = ?",
            (slug, slug, project_id),
        ).fetchall()
    if len(rows) != 1:
        raise ValueError("ambiguous Project")
    row = rows[0]
    created_at = row["created_at"]
    if (
        row["id"] != project_id or row["slug"] != slug or row["board_slug"] != slug
        or bool(row["archived"]) or type(created_at) is not int or created_at <= 0
    ):
        raise ValueError("ambiguous Project")
    return created_at


def grant_project_report_approval(
    *, session: Any, namespace: str, project_id: str, lifecycle_revision: int, slug: Any,
):
    """The owner's approval of one new dated report on one Project (facts
    m2-r20), minted for ``create_job``; None when ``session`` is not the
    signed-in owner. Actor and profile come from the owner executor's
    identity, never from the request. The Project must be the owner's one
    live committed Project with this ID, slug and lifecycle revision; its
    creation time is read from the root registry. The grant's recheck, run
    by ``create_job`` at the protected save, proves the same selection and
    revision again under the board's register lock, and that the Project
    predates the job by a whole second. A Project that does not match
    raises ValueError; nothing is written here.
    """
    from cron import report_approval

    user_id = report_approval_account(session)
    if user_id is None:
        return None
    if type(slug) is not str or projects_db.normalize_slug(slug) != slug:
        raise ValueError(report_approval.REFUSAL)
    with _owner_executor_scope():
        ctx = resolve_owner_context()
        if not _committed_report_project(ctx, project_id, slug, lifecycle_revision):
            raise ValueError(report_approval.REFUSAL)
        created_at = _report_project_created_at(project_id, slug)
    actor, profile = ctx.actor, ctx.profile

    def recheck(saved: datetime) -> None:
        with _owner_executor_scope():
            owner = resolve_owner_context()
            if (owner.actor, owner.profile) != (actor, profile) or not _committed_report_project(
                owner, project_id, slug, lifecycle_revision
            ):
                raise ValueError(report_approval.REFUSAL)
            claim = DatedProjectScope(
                None, slug, actor, profile, saved.timestamp(), project_created_at=created_at,
            )
            with _dated_register_lock(slug):
                if _dated_binding_project_id(claim) != project_id:
                    raise ValueError(report_approval.REFUSAL)

    return report_approval.grant_owner_approval(
        actor=actor, profile=profile, provider="basic", user_id=user_id,
        namespace=namespace, project_id=project_id, slug=slug,
        project_created_at=created_at, lifecycle_revision=lifecycle_revision,
        recheck=recheck,
    )


def verify_report_approval_owner(
    *, actor: str, profile: str, project_id: str, slug: str,
    project_created_at: int, saved_at: float,
) -> bool:
    """Card 2's check of a stored approval receipt against M4, read only:
    the owner executor is still ``actor``/``profile``, whose committed
    Projects hold exactly one live Project ``project_id`` on ``slug``, and
    the binding proof (with the receipt's creation time and saved_at) still
    names it under the board's register lock. False on any doubt."""
    try:
        with _owner_executor_scope():
            owner = resolve_owner_context()
            if (owner.actor, owner.profile) != (actor, profile):
                return False
            if not _committed_report_project(owner, project_id, slug):
                return False
            claim = DatedProjectScope(
                None, slug, actor, profile, saved_at, project_created_at=project_created_at,
            )
            with _dated_register_lock(slug):
                return _dated_binding_project_id(claim) == project_id
    except Exception:
        return False


def _admits_project_snapshot(agent: Any) -> bool:
    """Whether the agent's own dispatch reaches project_steward_snapshot: as a
    model-visible tool, or deferred behind the Tool Search bridge's session catalog."""
    names = getattr(agent, "valid_tool_names", None)
    if not isinstance(names, (set, frozenset, list, tuple)):
        return False
    if "project_steward_snapshot" in names:
        return True
    if "tool_call" not in names:
        return False
    try:
        import model_tools
        from tools import tool_search

        defs = model_tools.get_tool_definitions(
            enabled_toolsets=getattr(agent, "enabled_toolsets", None),
            disabled_toolsets=getattr(agent, "disabled_toolsets", None),
            quiet_mode=True, skip_tool_search_assembly=True,
        ) or []
        return "project_steward_snapshot" in tool_search.scoped_deferrable_names(defs)
    except Exception:
        return False


def add_dated_project_guidance(scope: Optional[DatedProjectScope], agent: Any) -> None:
    """Give an admitted dated run its transient hint, as the agent's ephemeral prompt.

    Only a dated run whose effective tools (after the job's toolsets,
    configuration and denylist) admit project_steward_snapshot gets it; any
    other agent is left unchanged. The ephemeral prompt is added
    at each API call only: it is not saved with the run or its session.
    """
    if scope is None or not _admits_project_snapshot(agent):
        return
    if scope.project_id is None:
        hint = (
            "The Project saved with this dated report is unavailable. Say so "
            "plainly, and do not substitute or look up any other Project."
        )
    else:
        hint = (
            "This dated report covers only the Project with project_id "
            f"{scope.project_id}: call project_steward_snapshot with exactly "
            "that project_id. If it is unavailable, say so plainly, and do not "
            "substitute any other Project."
        )
    base = getattr(agent, "ephemeral_system_prompt", None)
    agent.ephemeral_system_prompt = f"{base}\n\n{hint}" if base else hint


def run_in_dated_project_scope(scope: Optional[DatedProjectScope], fn, /, *args, **kwargs):
    """Call ``fn`` as one run under ``scope``, ended on return, error or cancel.

    ``None`` clears an allowance inherited from a calling run.
    """
    token = _dated_project_scope.set(scope)
    try:
        return fn(*args, **kwargs)
    finally:
        _dated_project_scope.reset(token)
        end_dated_project_scope(scope)


def end_dated_project_scope(scope: Optional[DatedProjectScope]) -> None:
    """End a fire's allowance in every context copied from it: they refuse."""
    if scope is not None:
        scope.ended.set()


@contextmanager
def _dated_project_admission(scope: DatedProjectScope, project_id: Any):
    """Admit only the exact proven ID of a live dated run, holding its board.

    Before any registry or board read, a mismatch, an omitted ID, the
    deny-all state and a closed fire get the refusal an unknown ID gets. A
    match is rechecked, metadata only, with the proof of the run's start
    (which reads the register's live entry read-only), under the board's
    register lock, which every lifecycle transition of the board (its
    publication and its removal) takes: the read inside sees the incarnation
    proved here. Neither the proof nor the lock creates a file. The fire must
    still be open once that proof is done: a fire that ended, was cancelled
    or lost its claim while the read waited refuses. A missing lock or one
    that cannot be held, an unreadable register, an entry that is not live,
    or any other failure refuses the same way.
    """
    refusal = OwnerWorkspaceError("project_not_found", "the Project is unavailable")
    if (
        scope.project_id is None
        or not scope.is_open()
        or type(project_id) is not str
        or project_id != scope.project_id
    ):
        raise refusal
    try:
        with _dated_register_lock(scope.slug):
            try:
                proven = _dated_binding_project_id(scope)
            except Exception as exc:
                raise refusal from exc
            if proven != scope.project_id or not scope.is_open():
                raise refusal
            yield
    except OwnerWorkspaceError:
        raise
    except Exception as exc:  # an unprovable binding reads no Project
        raise refusal from exc


def project_steward_snapshot(
    *, project_id: str, lookback_days: int = 7, owner_waiting: bool = False
) -> dict:
    """Return one bounded, owner-safe Project health snapshot without writes.

    The Project binding is resolved from the shared root's projects.db and
    checked against the shared board's ownership metadata. Only task titles,
    owner-friendly states, and timestamps are projected: bodies, results,
    errors, assignees, paths, branches, task/run IDs, and raw events never
    cross this boundary.

    ``owner_waiting`` is set only for a reader that named
    ``OWNER_WAITING_CAPABILITY``. Then ``active_work`` lists only running,
    review and ready work, in that order; rework a returned review opened is
    neither progress nor attention; a current capability stop waits on the
    owner; and each decision carries its stop reason and waiting start.

    The execution state reads ``working`` only while live work remains.
    Parked work, and todo work whose every unfinished parent is itself
    dormant, cannot move on its own: when only such work remains, the state
    is ``waiting_for_approval``. With ``owner_waiting``, a Project that holds
    only ideas, with nothing done, reads the same.

    Done work whose delivery is unfinished (card C5) is live active work,
    listed as "Being delivered", so the state never reads ``complete`` while
    any remains. A board with no delivery ledger has none.

    A dated report run reads only the Project saved with its job: any other
    request in that run is refused before any read.
    """
    dated_scope = _dated_project_scope.get()
    if dated_scope is None:
        return _project_steward_snapshot(project_id, lookback_days, owner_waiting)
    attempt = None
    try:  # a read of exactly the bound ID is noted as it begins, before its admission
        if type(project_id) is str and dated_scope.project_id is not None and project_id == dated_scope.project_id:
            attempt, call_id = object(), ""  # this read's own token, never a model-supplied ID
            with contextlib.suppress(Exception):
                from tools.approval_context import _approval_tool_call_id

                call_id = _approval_tool_call_id.get() or ""
            dated_scope._lookup_settled.append(
                ("attempt", attempt, call_id if type(call_id) is str else "", project_id)
            )
    except Exception:  # noting never changes the read, its result or who is admitted
        pass

    def settle(kind: str) -> None:  # noted by the admitted read as part of its own completion
        if attempt is not None and (kind == "not_found" or dated_scope.is_open()):  # a success needs an open fire
            with contextlib.suppress(Exception):  # noting never changes the read's own result
                dated_scope._lookup_settled.append(("settled", attempt, kind))

    with _dated_project_admission(dated_scope, project_id):
        return _project_steward_snapshot(
            project_id, lookback_days, owner_waiting, bound_slug=dated_scope.slug, settle=settle,
        )


def _project_steward_snapshot(
    project_id: str, lookback_days: int, owner_waiting: bool,
    bound_slug: Optional[str] = None, settle: Any = None,
) -> dict:
    """The snapshot read; ``bound_slug`` is a dated run's admitted board, and its read
    notes through ``settle`` its own not-found or success before it hands that back."""
    settle = settle or (lambda _kind: None)
    project_id = _bounded_text(project_id, "project_id", limit=100)
    if (
        isinstance(lookback_days, bool)
        or not isinstance(lookback_days, int)
        or not 1 <= lookback_days <= 30
    ):
        raise OwnerWorkspaceError(
            "invalid_argument", "lookback_days must be an integer from 1 to 30"
        )

    # Not projects_db.projects_db_path(): a job running as another profile
    # (a scheduled planning job) holds an empty registry of its own.
    registry = kanban_db.kanban_home() / "projects.db"
    # A dated run's reads create no file (_dated_connection).
    pconn = (
        _open_read_only_sqlite(registry, label="projects.db")
        if bound_slug is None else _dated_connection(registry)
    )
    try:
        project_columns = {
            row["name"] for row in pconn.execute("PRAGMA table_info(projects)")
        }
        required_project_columns = {
            "id", "name", "board_slug", "archived",
        }
        if not required_project_columns <= project_columns:
            raise OwnerWorkspaceError(
                "snapshot_unavailable", "projects.db schema is unavailable"
            )
        project = pconn.execute(
            "SELECT id, name, board_slug, archived FROM projects WHERE id = ?",
            (project_id,),
        ).fetchone()
    except sqlite3.Error as exc:
        raise OwnerWorkspaceError(
            "snapshot_unavailable", "the Project could not be read"
        ) from exc
    finally:
        pconn.close()

    if (
        project is None
        or bool(project["archived"])
        or not project["board_slug"]
    ):
        settle("not_found")
        raise OwnerWorkspaceError(
            "project_not_found", "the Project is unavailable"
        )

    board_slug = str(project["board_slug"])
    if bound_slug is not None and (
        board_slug != bound_slug or not kanban_db.board_exists(board_slug)
    ):
        # A dated run never takes the completed-removal projection below.
        settle("not_found")
        raise OwnerWorkspaceError("project_not_found", "the Project is unavailable")
    if not kanban_db.board_exists(board_slug):
        # The same root registry, read-only: _completed_removal_state opens
        # the active profile's own through a connector that creates it.
        try:
            with contextlib.closing(
                _open_read_only_sqlite(registry, label="projects.db")
            ) as pconn:
                removal_state = _project_removal_state(pconn, project_id, None)
        except (OSError, sqlite3.Error, OwnerWorkspaceError):
            removal_state = None
        if removal_state is not None and removal_state["phase"] == "done":
            snapshot = _deleted_project_steward(project["name"], lookback_days, removal_state)
            settle("ok")
            return snapshot
        raise OwnerWorkspaceError(
            "snapshot_unavailable", "the Project board is unavailable"
        )
    try:
        _assert_board_ownership(board_slug, project_id)
    except OwnerWorkspaceError as exc:
        raise OwnerWorkspaceError(
            "snapshot_unavailable",
            "the Project board ownership could not be verified",
        ) from exc
    metadata = kanban_db.read_board_metadata(board_slug)
    if bound_slug is not None and (
        metadata.get("ownership_verified") is not True
        or metadata.get("project_id") != project_id
    ):
        settle("not_found")
        raise OwnerWorkspaceError("project_not_found", "the Project is unavailable")
    if board_slug == kanban_db.DEFAULT_BOARD:
        board_path = kanban_db.kanban_home() / "kanban.db"
    else:
        board_path = kanban_db.board_dir(board_slug) / "kanban.db"

    kconn = (
        _open_read_only_sqlite(board_path, label="kanban.db")
        if bound_slug is None else _dated_connection(board_path)
    )
    try:
        task_columns = {
            row["name"] for row in kconn.execute("PRAGMA table_info(tasks)")
        }
        required_task_columns = {
            "title", "status", "created_at", "started_at", "completed_at",
            "project_id", "task_kind", "block_kind",
        }
        if not required_task_columns <= task_columns:
            raise OwnerWorkspaceError(
                "snapshot_unavailable", "kanban.db schema is unavailable"
            )
        if owner_waiting:
            # Read the cards, their waits and the texts from one SQLite snapshot and
            # end it there: an open read blocks each commit on a rollback-journal
            # board. A dated report reads inside a transaction of its own.
            own_read = not kconn.in_transaction
            if own_read:
                kconn.execute("BEGIN")
            rows = kconn.execute(
                "SELECT id, title, status, created_at, started_at, completed_at, "
                "block_kind FROM tasks WHERE project_id = ? AND task_kind = 'work' "
                "AND status != 'archived' ORDER BY created_at ASC",
                (project_id,),
            ).fetchall()
            rework_ids = _owner_rework_task_ids(kconn, project_id)
            waits = kanban_db.task_owner_waits(
                kconn, [str(row["id"]) for row in rows],
            )
            # The lead lists at most this many waits, in the order of the cards.
            waiting_ids = [row["id"] for row in rows if row["id"] in waits]
            wait_texts = owner_wait_texts(kconn, {
                task: waits[task] for task in waiting_ids[:_PROJECT_STEWARD_LIMIT]
            })
            if own_read:
                kconn.execute("COMMIT")
        else:
            rows = kconn.execute(
                "SELECT id, title, status, created_at, started_at, completed_at, "
                "block_kind FROM tasks WHERE project_id = ? AND task_kind = 'work' "
                "AND status != 'archived' ORDER BY created_at ASC",
                (project_id,),
            ).fetchall()
        # Each todo task's unfinished parents, to tell work that can still
        # move from work that waits only on parked work.
        waiting_links = kconn.execute(
            "SELECT l.child_id, l.parent_id, p.status AS parent_status "
            "FROM task_links l JOIN tasks c ON c.id = l.child_id "
            "JOIN tasks p ON p.id = l.parent_id "
            "WHERE c.project_id = ? AND c.status = 'todo' "
            "AND p.status NOT IN ('done', 'archived')",
            (project_id,),
        ).fetchall()
        from hermes_cli.kanban_delivery import unfinished_delivery_task_ids

        delivering_ids = unfinished_delivery_task_ids(
            kconn, [str(row["id"]) for row in rows if row["status"] == "done"],
        )
    except sqlite3.Error as exc:
        raise OwnerWorkspaceError(
            "snapshot_unavailable", "the Project board could not be read"
        ) from exc
    finally:
        kconn.close()

    now = _now()
    cutoff = now - lookback_days * 86_400
    items = [
        {
            "title": row["title"],
            "status": str(row["status"]),
            "created_at": int(row["created_at"]),
            "started_at": row["started_at"],
            "completed_at": row["completed_at"],
            "block_kind": row["block_kind"],
        }
        for row in rows
    ]
    if owner_waiting:
        for item, row in zip(items, rows):
            item["id"] = str(row["id"])

    progress_rows = sorted(
        (
            item for item in items
            if item["status"] == "done"
            and item["completed_at"] is not None
            and int(item["completed_at"]) >= cutoff
        ),
        key=lambda item: int(item["completed_at"]),
        reverse=True,
    )
    attention_rows = [
        item for item in items
        if item["status"] == "triage"
        or (
            item["status"] == "blocked"
            and item["block_kind"] != "needs_input"
        )
    ]
    decision_rows = [
        item for item in items
        if item["status"] == "blocked" and item["block_kind"] == "needs_input"
    ]
    active_rows = [
        item for item, row in zip(items, rows)
        if item["status"] in {"todo", "scheduled", "ready", "running", "review"}
        or str(row["id"]) in delivering_ids
    ]
    # Dormant work cannot move on its own: parked work, then todo work whose
    # every unfinished parent is dormant, grown until nothing more joins.
    # Todo work with no unfinished parent stays live.
    dormant_ids = {
        str(row["id"]) for row in rows if row["status"] == kanban_db.PARKED_STATUS
    } | {
        str(link["parent_id"]) for link in waiting_links
        if link["parent_status"] == kanban_db.PARKED_STATUS
    }
    waits_on: dict[str, set[str]] = {}
    for link in waiting_links:
        waits_on.setdefault(str(link["child_id"]), set()).add(str(link["parent_id"]))
    grew = True
    while grew:
        joined = {
            child for child, parents in waits_on.items()
            if child not in dormant_ids and parents <= dormant_ids
        }
        dormant_ids |= joined
        grew = bool(joined)
    live_work = bool(delivering_ids) or any(
        row["status"] in {"todo", "ready", "running", "review"}
        and str(row["id"]) not in dormant_ids
        for row in rows
    )
    shown_active_rows = active_rows
    if owner_waiting:
        # Rework a returned review opened is neither progress nor attention,
        # and a current capability stop, or work the breaker gave up on, waits
        # on the owner, not on Raphael. An idea in triage that nobody planned
        # yet is no problem either: only work that began and came back is one.
        def _capability_wait(item):
            return waits.get(item["id"], {}).get("kind") in {"capability", "gave_up"}

        progress_rows = [
            item for item in progress_rows if item["id"] not in rework_ids
        ]
        attention_rows = [
            item for item in attention_rows
            if item["id"] not in rework_ids and not _capability_wait(item)
            and (item["status"] != "triage" or item["started_at"] is not None)
        ]
        decision_rows = [
            item for item in items
            if item["status"] == "blocked"
            and (item["block_kind"] == "needs_input" or _capability_wait(item))
        ]
        # Only work that is moving is shown as active: running, then being
        # checked, then ready, then being delivered (done, its delivery
        # unfinished); started work first, newest first.
        shown_order = {"running": 0, "review": 1, "ready": 2, "done": 3}
        shown_active_rows = sorted(
            (item for item in active_rows if item["status"] in shown_order),
            key=lambda item: (
                shown_order[item["status"]],
                item["started_at"] is None,
                -int(item["started_at"]) if item["started_at"] is not None else 0,
                -int(item["created_at"]),
                item["id"],
            ),
        )
    stale_rows = sorted(
        (
            item for item in items
            if item["status"] not in {"done"}
            and int(item["started_at"] or item["created_at"]) < cutoff
        ),
        key=lambda item: int(item["started_at"] or item["created_at"]),
    )

    def _bounded(values):
        return values[:_PROJECT_STEWARD_LIMIT]

    progress = [
        {
            "title": owner_title(item["title"]),
            "completed_at": _owner_timestamp(item["completed_at"]),
        }
        for item in _bounded(progress_rows)
    ]
    needs_attention = [
        {
            "title": owner_title(item["title"]),
            "state": _OWNER_STATE_LABELS[item["status"]],
            "reason": _OWNER_BLOCK_REASONS.get(
                str(item["block_kind"] or ""), "Reason not recorded"
            ),
        }
        for item in _bounded(attention_rows)
    ]
    decisions_needed = [
        {
            "title": owner_title(item["title"]),
            "state": "Waiting for your answer",
        }
        for item in _bounded(decision_rows)
    ]
    if owner_waiting:
        # A card with no current wait keeps the fixed sentence and its
        # creation time.
        for entry, item in zip(decisions_needed, _bounded(decision_rows)):
            wait = waits.get(item["id"])
            entry["reason"] = _wait_line(wait_texts[item["id"]]) if wait else owner_stop_reason(None)
            entry["waiting_since"] = _owner_timestamp(
                wait["since"] if wait else item["created_at"]
            )
    # Done work is active only while its delivery is unfinished.
    active_work = [
        {
            "title": owner_title(item["title"]),
            "state": "Being delivered" if item["status"] == "done"
            else _OWNER_STATE_LABELS[item["status"]],
        }
        for item in _bounded(shown_active_rows)
    ]
    stale_candidates = [
        {
            "title": owner_title(item["title"]),
            "state": _OWNER_STATE_LABELS.get(item["status"], "Needs attention"),
            "age_days": max(
                0, (now - int(item["started_at"] or item["created_at"])) // 86_400
            ),
        }
        for item in _bounded(stale_rows)
    ]

    open_count = sum(item["status"] != "done" for item in items)
    dispatch_allowed = kanban_db.board_dispatch_allowed(metadata)
    paused_by_owner = metadata.get("dispatch_paused_by_owner") is True
    running_now = any(item["status"] == "running" for item in items)
    if not items:
        # Only the Project's non-executable control anchor exists: nothing has
        # been approved yet, so there is no work to be complete.
        execution_state = "waiting_for_approval"
        execution_summary = (
            "Raphael is waiting for an approved milestone before starting work."
        )
    elif not active_rows and not decision_rows and not attention_rows:
        if paused_by_owner:
            execution_state = "paused"
            execution_summary = "Raphael is paused and will not start new work."
        elif open_count < len(items):
            execution_state = "complete"
            execution_summary = "The approved work is complete."
        else:
            # Only ideas that were never planned: nothing was approved or done.
            execution_state = "waiting_for_approval"
            execution_summary = (
                "Raphael is waiting for an approved milestone before starting work."
            )
    elif not dispatch_allowed:
        if paused_by_owner and running_now:
            execution_state = "paused"
            execution_summary = (
                "Raphael is finishing work already underway, then will stay paused."
            )
        elif paused_by_owner:
            execution_state = "paused"
            execution_summary = "Raphael is paused and will not start new work."
        else:
            execution_state = "waiting_for_approval"
            execution_summary = (
                "Raphael is waiting for an approved milestone before starting work."
            )
    elif decision_rows:
        execution_state = "waiting_for_you"
        execution_summary = "Raphael needs your answer before the plan can continue."
    elif attention_rows:
        execution_state = "needs_attention"
        execution_summary = "Raphael found a problem and is preparing the safest next step."
    elif live_work:
        execution_state = "working"
        execution_summary = "Raphael is coordinating the approved milestone."
        try:
            from hermes_cli import journeys_hold

            if journeys_hold.state(now)["active"]:
                execution_summary = (
                    "Raphael is waiting for the checks after a release to end "
                    "before it starts new work."
                )
        except Exception:
            pass
    else:
        # Only dormant work remains: it waits for the owner's next approval.
        execution_state = "waiting_for_approval"
        execution_summary = (
            "Raphael is waiting for an approved milestone before starting work."
        )
    snapshot = {
        "schema_version": 2,
        "project": {"name": owner_project_name(project["name"])},
        "generated_at": _owner_timestamp(now),
        "lookback_days": lookback_days,
        "execution": {
            "state": execution_state,
            "summary": execution_summary,
            "paused": execution_state == "paused",
        },
        "counts": {
            "open": open_count,
            "completed_in_window": len(progress_rows),
            "needs_attention": len(attention_rows),
            "awaiting_review": sum(
                item["status"] == "review" for item in items
            ),
        },
        "progress": progress,
        "needs_attention": needs_attention,
        "decisions_needed": decisions_needed,
        "active_work": active_work,
        "stale_candidates": stale_candidates,
        "truncated": {
            "progress": len(progress_rows) > _PROJECT_STEWARD_LIMIT,
            "needs_attention": len(attention_rows) > _PROJECT_STEWARD_LIMIT,
            "decisions_needed": len(decision_rows) > _PROJECT_STEWARD_LIMIT,
            "active_work": len(shown_active_rows) > _PROJECT_STEWARD_LIMIT,
            "stale_candidates": len(stale_rows) > _PROJECT_STEWARD_LIMIT,
        },
    }
    settle("ok")
    return snapshot


# ---------------------------------------------------------------------------
# owner_project_plan_commit
# ---------------------------------------------------------------------------

_MAX_PROJECT_PLAN_CHANGES = 12
_MAX_PROJECT_PLAN_REPLACEMENTS = 6
_PROJECT_PLAN_TRIGGERS = {
    "owner_request", "milestone_boundary", "persistent_blocker", "scheduled_review",
}
_PROJECT_PLAN_MUTABLE_STATUSES = {
    "triage", "todo", "scheduled", "ready", "blocked", "review",
}


def _require_exact_keys(value: Any, field: str, keys: set[str]) -> dict:
    if not isinstance(value, dict) or set(value) != keys:
        raise OwnerWorkspaceError(
            "invalid_argument", f"{field} must contain exactly {sorted(keys)}",
        )
    return value


def _normalize_project_task_ref(value: Any, field: str, *, mutating: bool) -> dict:
    raw = _require_exact_keys(
        value, field, {"task_id", "expected_status", "expected_revision"},
    )
    task_id = _bounded_text(raw["task_id"], f"{field}.task_id", limit=100)
    status = _bounded_text(
        raw["expected_status"], f"{field}.expected_status", limit=20,
    )
    if status not in kanban_db.VALID_STATUSES:
        raise OwnerWorkspaceError("invalid_status", f"{field} has an invalid status")
    if mutating and status not in _PROJECT_PLAN_MUTABLE_STATUSES:
        raise OwnerWorkspaceError(
            "unsafe_transition",
            f"{field} cannot change a running, completed, or archived task",
        )
    revision = raw["expected_revision"]
    if isinstance(revision, bool) or not isinstance(revision, int) or revision < 1:
        raise OwnerWorkspaceError(
            "invalid_argument", f"{field}.expected_revision must be a positive integer",
        )
    return {
        "task_id": task_id,
        "expected_status": status,
        "expected_revision": revision,
    }


def _normalize_project_task_spec(
    value: Any, field: str, *, parent_limit: Optional[int] = None,
    allow_body_mode: bool = False,
) -> dict:
    body_mode = value.get("body_mode") if allow_body_mode and isinstance(value, dict) else None
    if body_mode == "preserve":
        required = {"title", "body_mode", "assignee", "execution_tier", "owned_paths"}
        allowed = required | {"responsibility", "requires_review", "risk_tier", "inputs"}
    elif body_mode == "rewrite":
        required = {
            "title", "body_mode", "body", "assignee", "execution_tier",
            "owned_paths",
        }
        allowed = required | {"responsibility", "requires_review", "risk_tier", "inputs"}
    else:
        required = {
            "title", "body", "assignee", "execution_tier",
        } | ({"parents"} if parent_limit is not None else set())
        allowed = required | {
            "responsibility", "owned_paths", "requires_review", "risk_tier",
            "inputs",
        }
    if not isinstance(value, dict) or not required.issubset(value) or not set(value).issubset(allowed):
        raise OwnerWorkspaceError(
            "invalid_argument",
            f"{field} must contain {sorted(required)} and only optional "
            f"{sorted(allowed - required)}",
        )
    raw = value
    from agent.redact import redact_sensitive_text

    result = {
        "title": _native_owner_title(raw["title"], f"{field}.title"),
        "assignee": _normalize_graph_assignee(raw["assignee"], f"{field}.assignee"),
    }
    if body_mode == "preserve":
        result["body_mode"] = "preserve"
    else:
        result["body"] = redact_sensitive_text(
            _bounded_text(raw["body"], f"{field}.body", limit=12_000), force=True,
        )
        if body_mode == "rewrite":
            result["body_mode"] = "rewrite"
    try:
        result["responsibility"] = kanban_db.normalize_responsibility(
            raw.get("responsibility")
        )
    except ValueError as exc:
        raise OwnerWorkspaceError("invalid_argument", str(exc)) from exc
    requires_review = raw.get("requires_review", False)
    if not isinstance(requires_review, bool):
        raise OwnerWorkspaceError(
            "invalid_argument", f"{field}.requires_review must be a boolean",
        )
    if requires_review:
        # The committed review requirement: THAT this work is independently
        # reviewed before it is done, never WHO reviews it — the reviewer is
        # resolved from the team's policy at handover time
        # (kanban_db.policy_resolved_reviewer). Carried only when the approved
        # change states it (same rule as ``owned_paths``), so the request
        # digest of every plan that does not ask for review is unchanged.
        result["requires_review"] = True
    if requires_review and result["assignee"] in REVIEW_REQUIREMENT_REFUSED_ASSIGNEES:
        # A read-only role is never parked awaiting a review: the verifier IS
        # the independent-review lane and the planner only reads the Project.
        # Refused before any other role-specific handling, so a change that is
        # wrong in two ways still reports this refusal.
        raise OwnerWorkspaceError(
            "invalid_argument",
            f"{field}.requires_review is not accepted for {result['assignee']}: "
            "a read-only role is the review or the plan, not work awaiting a review",
        )
    # The risk tier the approved change gave this card. Every created task
    # states one, so it is always carried (into the request digest too) and
    # the owner approves the exact tier. Checked after the review requirement,
    # whose refusals keep their precedence.
    try:
        result["risk_tier"] = parse_risk_tier(raw.get("risk_tier"))
    except ValueError:
        raise OwnerWorkspaceError(
            "invalid_argument", f"{field}.risk_tier must be the integer 0, 1 or 2",
        ) from None
    if result["assignee"] == "raphael-verifier":
        scope = (
            _normalize_ownership_scope(raw["owned_paths"], field)
            if "owned_paths" in raw
            else []
        )
        if scope != []:
            raise OwnerWorkspaceError(
                "invalid_ownership_scope",
                f"{field}.owned_paths must be [] for raphael-verifier",
            )
        result["owned_paths"] = []
    elif "owned_paths" in raw:
        result["owned_paths"] = _normalize_ownership_scope(raw["owned_paths"], field)
    result.update(
        _resolved_route_pin(
            result["assignee"], raw["execution_tier"], f"{field}.execution_tier",
        )
    )
    if parent_limit is not None:
        parents = raw["parents"]
        if not isinstance(parents, list):
            raise OwnerWorkspaceError("invalid_argument", f"{field}.parents must be a list")
        normalized_parents: list[int] = []
        for parent in parents:
            if isinstance(parent, bool) or not isinstance(parent, int):
                raise OwnerWorkspaceError(
                    "invalid_argument", f"{field}.parents must contain only indices",
                )
            if parent < 0 or parent >= parent_limit or parent in normalized_parents:
                raise OwnerWorkspaceError(
                    "invalid_argument", f"{field}.parents may reference only earlier replacements",
                )
            normalized_parents.append(parent)
        result["parents"] = normalized_parents
    result.update(_named_inputs_spec(raw, field))
    return result


def _named_inputs_spec(raw: dict, field: str) -> dict:
    """The named inputs a created task carries: only when the proposal states
    them, like ``owned_paths``, so a plan without them keeps its request digest.

    Checked last, so every older refusal keeps its precedence; the one copy of
    the rules is :mod:`hermes_cli.owner_named_inputs`.
    """
    if "inputs" not in raw:
        return {}
    try:
        return {"inputs": parse_named_inputs(raw["inputs"])}
    except ValueError as exc:
        raise OwnerWorkspaceError("invalid_argument", f"{field}.inputs: {exc}") from None


def _normalize_project_changes(value: Any) -> tuple[list[dict], str]:
    if not isinstance(value, list) or not value or len(value) > _MAX_PROJECT_PLAN_CHANGES:
        raise OwnerWorkspaceError(
            "invalid_argument",
            f"changes must contain 1-{_MAX_PROJECT_PLAN_CHANGES} items",
        )
    from agent.redact import redact_sensitive_text

    normalized: list[dict] = []
    created_count = 0
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            raise OwnerWorkspaceError("invalid_argument", f"changes[{index}] must be an object")
        action = str(item.get("action") or "").strip().lower()
        field = f"changes[{index}]"
        reason = redact_sensitive_text(
            _bounded_text(item.get("reason"), f"{field}.reason", limit=1_000),
            force=True,
        )

        if action == "add":
            required = {
                "action", "reason", "title", "body", "assignee", "execution_tier",
                "existing_parents", "new_parents",
            }
            allowed = required | {
                "responsibility", "owned_paths", "requires_review", "risk_tier",
                "inputs",
            }
            if not required.issubset(item) or not set(item).issubset(allowed):
                raise OwnerWorkspaceError(
                    "invalid_argument",
                    f"{field} must contain {sorted(required)} and only optional "
                    f"{sorted(allowed - required)}",
                )
            raw = item
            existing = raw["existing_parents"]
            new_parents = raw["new_parents"]
            if not isinstance(existing, list) or not isinstance(new_parents, list):
                raise OwnerWorkspaceError(
                    "invalid_argument", f"{field} parent fields must be lists",
                )
            parent_indexes: list[int] = []
            for parent in new_parents:
                if (
                    isinstance(parent, bool)
                    or not isinstance(parent, int)
                    or parent < 0
                    or parent >= index
                    or parent in parent_indexes
                ):
                    raise OwnerWorkspaceError(
                        "invalid_argument", f"{field}.new_parents must name unique earlier add changes",
                    )
                parent_indexes.append(parent)
            spec = _normalize_project_task_spec(
                {
                    **{
                        key: raw[key]
                        for key in ("title", "body", "assignee", "execution_tier")
                    },
                    "responsibility": raw.get("responsibility"),
                    **(
                        {"owned_paths": raw["owned_paths"]}
                        if "owned_paths" in raw
                        else {}
                    ),
                    **(
                        {"requires_review": raw["requires_review"]}
                        if "requires_review" in raw
                        else {}
                    ),
                    **(
                        {"risk_tier": raw["risk_tier"]}
                        if "risk_tier" in raw
                        else {}
                    ),
                    **({"inputs": raw["inputs"]} if "inputs" in raw else {}),
                },
                field,
                parent_limit=None,
            )
            normalized.append({
                "action": action,
                "reason": reason,
                **spec,
                "existing_parents": [
                    _normalize_project_task_ref(ref, f"{field}.existing_parents[{ref_index}]", mutating=False)
                    for ref_index, ref in enumerate(existing)
                ],
                "new_parents": parent_indexes,
            })
            created_count += 1
            continue

        if action == "split":
            raw = _require_exact_keys(item, field, {"action", "reason", "target", "replacements"})
            replacements = raw["replacements"]
            if (
                not isinstance(replacements, list)
                or len(replacements) < 2
                or len(replacements) > _MAX_PROJECT_PLAN_REPLACEMENTS
            ):
                raise OwnerWorkspaceError(
                    "invalid_argument",
                    f"{field}.replacements must contain 2-{_MAX_PROJECT_PLAN_REPLACEMENTS} tasks",
                )
            normalized.append({
                "action": action,
                "reason": reason,
                "target": _normalize_project_task_ref(raw["target"], f"{field}.target", mutating=True),
                "replacements": [
                    _normalize_project_task_spec(
                        replacement,
                        f"{field}.replacements[{replacement_index}]",
                        parent_limit=replacement_index,
                    )
                    for replacement_index, replacement in enumerate(replacements)
                ],
            })
            created_count += len(replacements)
            continue

        if action == "replace":
            raw = _require_exact_keys(
                item, field, {"action", "reason", "target", "replacement"},
            )
            normalized.append({
                "action": action,
                "reason": reason,
                "target": _normalize_project_task_ref(
                    raw["target"], f"{field}.target", mutating=True,
                ),
                "replacement": _normalize_project_task_spec(
                    raw["replacement"], f"{field}.replacement",
                    parent_limit=None, allow_body_mode=True,
                ),
            })
            created_count += 1
            continue

        if action == "merge":
            raw = _require_exact_keys(item, field, {"action", "reason", "targets", "replacement"})
            targets = raw["targets"]
            if (
                not isinstance(targets, list)
                or len(targets) < 2
                or len(targets) > _MAX_PROJECT_PLAN_REPLACEMENTS
            ):
                raise OwnerWorkspaceError(
                    "invalid_argument", f"{field}.targets must contain 2-{_MAX_PROJECT_PLAN_REPLACEMENTS} tasks",
                )
            refs = [
                _normalize_project_task_ref(ref, f"{field}.targets[{ref_index}]", mutating=True)
                for ref_index, ref in enumerate(targets)
            ]
            if len({ref["task_id"] for ref in refs}) != len(refs):
                raise OwnerWorkspaceError("invalid_argument", f"{field}.targets must be unique")
            normalized.append({
                "action": action,
                "reason": reason,
                "targets": refs,
                "replacement": _normalize_project_task_spec(
                    raw["replacement"], f"{field}.replacement", parent_limit=None,
                ),
            })
            created_count += 1
            continue

        if action == "move":
            raw = _require_exact_keys(item, field, {"action", "reason", "target", "to_status"})
            target = _normalize_project_task_ref(raw["target"], f"{field}.target", mutating=True)
            to_status = str(raw["to_status"] or "").strip()
            if to_status != "ready" or to_status == target["expected_status"]:
                raise OwnerWorkspaceError(
                    "unsafe_transition", f"{field}.to_status must reactivate work into ready",
                )
            normalized.append({"action": action, "reason": reason, "target": target, "to_status": to_status})
            continue

        if action in {"postpone", "cancel"}:
            raw = _require_exact_keys(item, field, {"action", "reason", "target"})
            normalized.append({
                "action": action,
                "reason": reason,
                "target": _normalize_project_task_ref(raw["target"], f"{field}.target", mutating=True),
            })
            continue

        raise OwnerWorkspaceError(
            "invalid_argument",
            f"{field}.action must be add, replace, split, merge, move, postpone, or cancel",
        )

    for index, change in enumerate(normalized):
        if change["action"] == "add":
            for parent_index in change["new_parents"]:
                if normalized[parent_index]["action"] != "add":
                    raise OwnerWorkspaceError(
                        "invalid_argument", f"changes[{index}].new_parents may reference only add changes",
                    )
    if created_count > _MAX_GRAPH_TASKS:
        raise OwnerWorkspaceError(
            "milestone_too_large", f"one plan may create at most {_MAX_GRAPH_TASKS} tasks",
        )
    if any(change["action"] in {"merge", "cancel"} for change in normalized) and len(normalized) != 1:
        raise OwnerWorkspaceError(
            "separate_owner_decision", "merge and cancel must be the only change in their owner approval",
        )
    return normalized, (
        "significant_removal"
        if normalized[0]["action"] in {"merge", "cancel"}
        else "standard"
    )


def _plan_ownership_scopes(changes: list[dict]) -> list[Optional[list[str]]]:
    """Every explicit ownership scope one normalized plan would persist."""
    scopes: list[Optional[list[str]]] = []
    for change in changes:
        for spec in (
            *([change] if change["action"] == "add" else []),
            *([change["replacement"]] if "replacement" in change else []),
            *change.get("replacements", []),
        ):
            if "owned_paths" in spec:
                scopes.append(spec["owned_paths"])
    return scopes


def _plan_created_task_specs(changes: list[dict]) -> list[dict]:
    """Every task specification one normalized plan creates, in apply order.

    Exactly the order ``kanban_db.apply_owner_project_plan`` creates rows in:
    per change, ``add`` creates one task from the change itself, ``split``
    creates one per entry of ``replacements`` in order, and ``replace`` and
    ``merge`` each create their single ``replacement``. ``move``, ``postpone``
    and ``cancel`` create nothing. That correspondence is what lets
    :func:`_commit_plan_review_requirements` pair a created task id with the
    approved specification it came from instead of guessing.
    """
    specs: list[dict] = []
    for change in changes:
        action = change["action"]
        if action == "add":
            specs.append(change)
        elif action == "split":
            specs.extend(change["replacements"])
        elif action in {"replace", "merge"}:
            specs.append(change["replacement"])
    return specs


def _commit_named_inputs(
    kconn: sqlite3.Connection, specs: list[dict], task_ids: list[str],
) -> None:
    """Declare the approved named inputs on the cards this commit creates.

    The kernel's ``on_created`` hook: the one ``named_inputs_declared`` event
    per card is written on ``kconn`` inside the transaction that creates the
    parked card, so no reader ever sees one without the other and a failed
    write leaves neither. A replay recovers the committed cards without
    creating them, so it declares nothing twice.
    """
    try:
        declare_named_inputs(kconn, specs, task_ids)
    except ValueError as exc:
        raise OwnerWorkspaceError("crash_recovery_failed", str(exc)) from None


def _commit_plan_creations(
    kconn: sqlite3.Connection, changes: list[dict], task_ids: list[str], links: list[tuple[int, str]],
) -> None:
    """The plan commit's ``on_created`` hook: the named inputs, then the made-from links of a reviewed plan.

    ``links`` pair an add change's index with the accepted suggestion the
    daily review planned it for. Each link is written on
    ``kconn`` in the transaction that creates the parked cards: a refused link
    fails the whole plan, like a refused named input, and leaves no card.
    """
    from hermes_cli.kanban_recommendation_closure import record_made_from

    _commit_named_inputs(kconn, _plan_created_task_specs(changes), task_ids)
    # Each created card's change index, in the apply order; an add change creates exactly one card.
    made = [index for index, change in enumerate(changes) for _spec in _plan_created_task_specs([change])]
    cards = {index: task_id for index, task_id in zip(made, task_ids) if changes[index]["action"] == "add"}
    try:
        for index, suggestion in links:
            record_made_from(kconn, cards.get(index), suggestion)
    except ValueError as exc:
        raise OwnerWorkspaceError("crash_recovery_failed", str(exc)) from None


def _commit_plan_review_requirements(
    kconn: sqlite3.Connection,
    changes: list[dict],
    created_task_ids: Any,
    *,
    project_id: str,
) -> None:
    """Write this plan's committed review requirement onto the rows it created.

    ``kanban_db.create_task`` accepts ``requires_review``, but the kernel's own
    plan-application helper (``create_planned_task``) does not forward it, and
    that helper is outside this change's ownership scope. So the owner kernel
    commits the requirement itself, here, from the same normalized changes the
    owner approved and the request digest binds.

    The approved ``risk_tier`` travels the same way, under the same guards: it
    is written to each created row that does not hold it yet, a row that
    already holds it is left alone (an exact replay), and a row that holds a
    different tier, or no longer parked, is ``crash_recovery_failed``.

    Ordering: this runs while every created row is still parked in
    :data:`kanban_db.PARKED_STATUS` — un-promotable and un-claimable — inside
    the plan's board guard, BEFORE the terminal receipt is finalized and before
    :func:`_activate_committed_owner_work` releases anything. A failure here
    therefore fails the whole commit with the new work still parked, rather
    than activating a task without the requirement its specification carries.

    Every row is verified against its approved specification before it is
    written: an id that is not a receipt-bound ``work`` row of this Project
    carrying that specification's exact title and assignee is a mis-alignment,
    not a task to write to, and is reported as ``crash_recovery_failed``. So is
    a row that must carry the requirement but is neither parked nor already
    carrying it — the requirement is never silently dropped. A row that already
    carries it is left alone, so a recovered result replays as a no-op.
    """
    specs = _plan_created_task_specs(changes)
    task_ids = [
        task_id
        for task_id in (created_task_ids if isinstance(created_task_ids, list) else [])
        if isinstance(task_id, str)
    ]
    if len(task_ids) != len(specs):
        raise OwnerWorkspaceError(
            "crash_recovery_failed",
            f"the applied plan reports {len(task_ids)} created task(s) where the "
            f"approved changes create {len(specs)}; the committed review "
            "requirement cannot be aligned",
        )

    pending: list[str] = []
    pending_tiers: list[tuple[str, int]] = []
    for spec, task_id in zip(specs, task_ids):
        row = kconn.execute(
            "SELECT title, assignee, status, task_kind, project_id, "
            "owner_receipt_bound, requires_review, risk_tier FROM tasks WHERE id = ?",
            (task_id,),
        ).fetchone()
        if (
            row is None
            or row["task_kind"] != "work"
            or row["project_id"] != project_id
            or not row["owner_receipt_bound"]
            or row["title"] != spec["title"]
            or row["assignee"] != spec["assignee"]
        ):
            raise OwnerWorkspaceError(
                "crash_recovery_failed",
                f"created task {task_id!r} is not the receipt-owned work this "
                "approved change specifies",
            )
        risk_tier = spec.get("risk_tier")
        if risk_tier is not None and row["risk_tier"] != risk_tier:
            if row["risk_tier"] is not None or row["status"] != kanban_db.PARKED_STATUS:
                raise OwnerWorkspaceError(
                    "crash_recovery_failed",
                    f"created task {task_id!r} cannot carry its approved risk tier",
                )
            pending_tiers.append((task_id, risk_tier))
        if not spec.get("requires_review"):
            continue
        if row["requires_review"]:
            # Already committed by this same receipt: an exact replay.
            continue
        if row["status"] != kanban_db.PARKED_STATUS:
            raise OwnerWorkspaceError(
                "crash_recovery_failed",
                f"created task {task_id!r} left the parked column before its "
                "committed review requirement was written",
            )
        pending.append(task_id)

    if not pending and not pending_tiers:
        return
    with kanban_db.write_txn(kconn):
        for task_id, risk_tier in pending_tiers:
            cursor = kconn.execute(
                "UPDATE tasks SET risk_tier = ? "
                "WHERE id = ? AND task_kind = 'work' AND project_id = ? "
                "AND owner_receipt_bound = 1 AND status = ? AND risk_tier IS NULL",
                (risk_tier, task_id, project_id, kanban_db.PARKED_STATUS),
            )
            if cursor.rowcount != 1:
                raise OwnerWorkspaceError(
                    "crash_recovery_failed",
                    f"the approved risk tier could not be written to created "
                    f"task {task_id!r}",
                )
        for task_id in pending:
            # One guarded UPDATE per task, touching no other column: the row
            # must still be exactly the parked, receipt-owned work of this
            # Project that was just verified.
            cursor = kconn.execute(
                "UPDATE tasks SET requires_review = 1 "
                "WHERE id = ? AND task_kind = 'work' AND project_id = ? "
                "AND owner_receipt_bound = 1 AND status = ?",
                (task_id, project_id, kanban_db.PARKED_STATUS),
            )
            if cursor.rowcount != 1:
                raise OwnerWorkspaceError(
                    "crash_recovery_failed",
                    f"the committed review requirement could not be written to "
                    f"created task {task_id!r}",
                )


def _inherit_replaced_ownership_scopes(
    kconn: sqlite3.Connection, changes: list[dict], *, project_id: str,
) -> None:
    """Carry a superseded task's own boundary onto its one-to-one successor.

    A ``replace`` is the only one-to-one change: exactly one existing task is
    archived and exactly one successor continues its work, its parents and its
    children. When the approved replacement states no scope, the successor
    therefore keeps the boundary the source already had, resolved from
    committed board state — never guessed from the assignee, responsibility or
    tier, and never applied to ``add``/``split``/``merge``, whose successors
    are not one-to-one continuations of a single source.

    A source carrying ``owned_paths IS NULL`` on a repository worktree is the
    legacy spelling of exclusive whole-repository ownership. Only a literal
    boundary can be provisioned — the trusted sandbox provisioner fails closed
    rather than infer one — so that same meaning is written out as ``["."]``.
    That is a representation repair, not additional authority: the claim-time
    scope arithmetic already treats both spellings as whole-repository and
    exclusive. An unscoped scratch (non-repository) source has no repository
    authority to carry, so its successor stays unscoped.
    """
    for change in changes:
        if change["action"] != "replace":
            continue
        replacement = change["replacement"]
        if replacement.get("assignee") == "raphael-verifier":
            # Replacement continuity never widens the verifier's read-only
            # authority, including legacy sources that still spell exclusive
            # ownership as NULL/["."].
            replacement["owned_paths"] = []
            continue
        if "owned_paths" in replacement:
            # An explicitly approved boundary is the owner's decision and is
            # never overridden by what the superseded task happened to hold.
            continue
        source = kanban_db.get_task(kconn, change["target"]["task_id"])
        if source is None or source.project_id != project_id:
            # Not a resolvable work task of this Project: the plan's atomic
            # snapshot check refuses it, so infer nothing here.
            continue
        scope = _normalize_ownership_scope(source.owned_paths, "changes")
        if scope is None and source.workspace_kind == "worktree":
            scope = kanban_db.normalize_owned_paths(["."])
        if scope is not None:
            replacement["owned_paths"] = scope


def _floor_replaced_risk_tiers(
    kconn: sqlite3.Connection, changes: list[dict], *, project_id: str,
) -> None:
    """Lift every card a ``replace``, ``split`` or ``merge`` creates to the
    highest tier of the cards it replaces (tier plan P5); a higher approved
    tier is kept. Resolved from committed board state, like the inherited
    scope above, before the owner is asked. A target that is not a work task
    of this Project is left to the plan's atomic snapshot check.
    """
    for change in changes:
        action = change["action"]
        if action not in {"replace", "split", "merge"}:
            continue
        targets = change["targets"] if action == "merge" else [change["target"]]
        replaced = [kanban_db.get_task(kconn, target["task_id"]) for target in targets]
        tiers = [
            task.risk_tier
            for task in replaced
            if task is not None and task.project_id == project_id
        ]
        if not tiers:
            continue
        successors = change["replacements"] if action == "split" else [change["replacement"]]
        for spec in successors:
            spec["risk_tier"] = highest_risk_tier([spec["risk_tier"], *tiers])


def _resolve_existing_project_board(
    pconn: sqlite3.Connection, project_id: str, *, allow_archived: bool = False,
):
    project = projects_db.get_project(pconn, project_id)
    if (
        project is None
        or (project.archived and not allow_archived)
        or not project.board_slug
    ):
        raise OwnerWorkspaceError("project_not_found", f"project {project_id!r} is unavailable")
    if not kanban_db.board_exists(project.board_slug):
        raise OwnerWorkspaceError("project_not_found", "the Project board is unavailable")
    _assert_board_ownership(project.board_slug, project_id)
    return project, project.board_slug


_OWNER_ANCHOR_RECEIPT_FIELDS = {
    "owner_workspace_bootstrap": "task_id",
    "owner_task_graph_commit": "anchor_task_id",
    "owner_project_plan_commit": "anchor_task_id",
}
_LEGACY_GRAPH_RESULT_FIELDS = frozenset({
    "ok", "mode", "project_id", "project_slug", "board",
    "root_task_id", "root_status", "task_ids", "task_statuses", "task_count",
})
_LEGACY_PLAN_RESULT_FIELDS = frozenset({
    "ok", "project_id", "project_slug", "board", "risk_level", "applied",
    "change_count", "created_task_ids", "affected_task_ids",
    "executable_task_count",
})
_LEGACY_PLAN_RISK_LEVELS = frozenset({"standard", "significant_removal"})
_LEGACY_ANCHOR_MIGRATION_SALT = "legacy-project-anchor-v1"


@dataclass(frozen=True)
class _ProjectAnchorResolution:
    task_id: Optional[str]
    migration_key: Optional[str] = None


def _receipt_named_anchors(
    pconn: sqlite3.Connection, ctx: OwnerContext, project_id: str,
) -> set[str]:
    anchors: set[str] = set()
    placeholders = ", ".join("?" for _ in _OWNER_ANCHOR_RECEIPT_FIELDS)
    rows = pconn.execute(
        "SELECT operation, result_json FROM owner_workspace_receipts "
        "WHERE actor = ? AND profile = ? AND status = 'committed' "
        f"AND operation IN ({placeholders})",
        (ctx.actor, ctx.profile, *_OWNER_ANCHOR_RECEIPT_FIELDS),
    ).fetchall()
    for row in rows:
        try:
            result = json.loads(row["result_json"] or "null")
        except (TypeError, ValueError) as exc:
            raise OwnerWorkspaceError(
                "crash_recovery_failed",
                "an owner Project receipt could not be read",
            ) from exc
        if not isinstance(result, dict) or result.get("project_id") != project_id:
            continue
        operation = str(row["operation"])
        task_id = result.get(_OWNER_ANCHOR_RECEIPT_FIELDS[operation])
        if not isinstance(task_id, str) or not task_id.strip():
            if operation == "owner_workspace_bootstrap":
                raise OwnerWorkspaceError(
                    "crash_recovery_failed",
                    "an owner Project receipt does not record its Project anchor",
                )
            continue
        anchors.add(task_id.strip())
    return anchors


def _board_control_rows(kconn: sqlite3.Connection, project_id: str) -> list[str]:
    return [
        str(row["id"])
        for row in kconn.execute(
            "SELECT id FROM tasks WHERE project_id = ? AND task_kind = 'control' "
            "ORDER BY id",
            (project_id,),
        ).fetchall()
    ]


def _receipt_bound_control_anchor(
    pconn: sqlite3.Connection,
    kconn: sqlite3.Connection,
    ctx: OwnerContext,
    project_id: str,
) -> str:
    """Resolve the Project's one canonical, receipt-bound control anchor."""
    anchors = _receipt_named_anchors(pconn, ctx, project_id)
    if len(anchors) != 1:
        raise OwnerWorkspaceError(
            "project_not_owned",
            "this Project has no single receipt-bound anchor to apply a plan to",
        )
    anchor_task_id = next(iter(anchors))
    if _board_control_rows(kconn, project_id) != [anchor_task_id]:
        raise OwnerWorkspaceError(
            "project_not_owned",
            "this Project's anchor could not be confirmed on its board",
        )
    return anchor_task_id


def _legacy_anchor_migration_key(
    pconn: sqlite3.Connection,
    kconn: sqlite3.Connection,
    ctx: OwnerContext,
    project_id: str,
    *,
    project_slug: str,
    board_slug: str,
) -> Optional[str]:
    """Return a stable migration key only for the known pre-anchor receipt shape."""
    graphs: list[tuple[str, dict]] = []
    for row in pconn.execute(
        "SELECT idempotency_key, operation, project_id, board_slug, task_id, "
        "result_json FROM owner_workspace_receipts "
        "WHERE actor = ? AND profile = ? AND status = 'committed' "
        "AND operation IN ('owner_task_graph_commit', 'owner_project_plan_commit')",
        (ctx.actor, ctx.profile),
    ).fetchall():
        try:
            result = json.loads(row["result_json"] or "null")
        except (TypeError, ValueError) as exc:
            raise OwnerWorkspaceError(
                "crash_recovery_failed",
                "an owner Project receipt could not be read",
            ) from exc
        if not isinstance(result, dict):
            raise OwnerWorkspaceError(
                "crash_recovery_failed",
                "an owner Project receipt could not be read",
            )
        result_project_id = result.get("project_id")
        row_project_id = row["project_id"]
        result_project_id = (
            result_project_id.strip()
            if isinstance(result_project_id, str)
            else ""
        )
        row_project_id = row_project_id.strip() if isinstance(row_project_id, str) else ""
        if result_project_id != project_id and row_project_id != project_id:
            continue
        if (
            result_project_id != project_id
            or row_project_id != project_id
            or row["board_slug"] != board_slug
            or result.get("ok") is not True
        ):
            return None

        operation = str(row["operation"])
        if operation == "owner_task_graph_commit":
            task_ids = result.get("task_ids")
            task_statuses = result.get("task_statuses")
            task_count = result.get("task_count")
            if (
                set(result) != _LEGACY_GRAPH_RESULT_FIELDS
                or result.get("mode") not in {"new", "existing"}
                or result.get("project_slug") != project_slug
                or result.get("board") != board_slug
                or not isinstance(result.get("root_task_id"), str)
                or not result["root_task_id"].strip()
                or row["task_id"] != result["root_task_id"]
                or not isinstance(result.get("root_status"), str)
                or not result["root_status"].strip()
                or not isinstance(task_ids, list)
                or not all(isinstance(task_id, str) and task_id for task_id in task_ids)
                or not isinstance(task_statuses, list)
                or not all(
                    isinstance(status, str) and status for status in task_statuses
                )
                or len(task_statuses) != len(task_ids)
                or isinstance(task_count, bool)
                or not isinstance(task_count, int)
                or task_count != len(task_ids)
            ):
                return None
            graphs.append((str(row["idempotency_key"]), result))
            continue

        created_task_ids = result.get("created_task_ids")
        affected_task_ids = result.get("affected_task_ids")
        change_count = result.get("change_count")
        executable_count = result.get("executable_task_count")
        if (
            set(result) != _LEGACY_PLAN_RESULT_FIELDS
            or result.get("project_slug") != project_slug
            or result.get("board") != board_slug
            or result.get("applied") is not True
            or result.get("risk_level") not in _LEGACY_PLAN_RISK_LEVELS
            or not isinstance(row["task_id"], str)
            or not row["task_id"].strip()
            or isinstance(change_count, bool)
            or not isinstance(change_count, int)
            or change_count < 0
            or isinstance(executable_count, bool)
            or not isinstance(executable_count, int)
            or executable_count < 0
            or not isinstance(created_task_ids, list)
            or not all(
                isinstance(task_id, str) and task_id for task_id in created_task_ids
            )
            or not isinstance(affected_task_ids, list)
            or not all(
                isinstance(task_id, str) and task_id for task_id in affected_task_ids
            )
        ):
            return None
    if len(graphs) != 1:
        return None
    graph_key, graph = graphs[0]
    if graph["mode"] == "new":
        if project_id != "p_" + _derive_id(ctx, graph_key, "graph-project"):
            return None
    else:
        root = kconn.execute(
            "SELECT project_id, task_kind, created_by, idempotency_key, "
            "owner_receipt_bound FROM tasks WHERE id = ?",
            (graph["root_task_id"],),
        ).fetchone()
        expected_root_key = "owgraph_" + _derive_id(ctx, graph_key, "graph-root")
        if (
            root is None
            or root["project_id"] != project_id
            or root["task_kind"] != "work"
            or root["created_by"] != ctx.actor
            or root["idempotency_key"] != expected_root_key
            or root["owner_receipt_bound"] != 1
        ):
            return None
    return "owanchor_" + _derive_id(
        ctx, project_id, _LEGACY_ANCHOR_MIGRATION_SALT,
    )


def _is_legacy_migration_anchor(
    kconn: sqlite3.Connection,
    ctx: OwnerContext,
    task_id: str,
    *,
    project_id: str,
    migration_key: str,
) -> bool:
    anchor = kanban_db.get_control_task(kconn, task_id)
    return (
        anchor is not None
        and anchor.project_id == project_id
        and anchor.idempotency_key == migration_key
        and anchor.created_by == ctx.actor
        and anchor.assignee is None
        and anchor.execution_tier is None
        and anchor.model_policy_lock is None
        and anchor.status == "triage"
    )


def _classify_project_anchor(
    pconn: sqlite3.Connection,
    kconn: sqlite3.Connection,
    ctx: OwnerContext,
    project_id: str,
    *,
    project_slug: str,
    board_slug: str,
) -> _ProjectAnchorResolution:
    """Classify the strict modern or known legacy shape without mutating it."""
    if not _receipt_named_anchors(pconn, ctx, project_id):
        migration_key = _legacy_anchor_migration_key(
            pconn,
            kconn,
            ctx,
            project_id,
            project_slug=project_slug,
            board_slug=board_slug,
        )
        controls = _board_control_rows(kconn, project_id)
        if migration_key is not None and not controls:
            return _ProjectAnchorResolution(None, migration_key)
        if (
            migration_key is not None
            and len(controls) == 1
            and _is_legacy_migration_anchor(
                kconn,
                ctx,
                controls[0],
                project_id=project_id,
                migration_key=migration_key,
            )
        ):
            return _ProjectAnchorResolution(controls[0], migration_key)
    return _ProjectAnchorResolution(
        _receipt_bound_control_anchor(pconn, kconn, ctx, project_id)
    )


def _migrate_legacy_project_anchor(
    kconn: sqlite3.Connection,
    ctx: OwnerContext,
    *,
    project_id: str,
    board_slug: str,
    migration_key: str,
    name: str,
    description: Optional[str],
) -> str:
    anchor_id = kanban_db.create_task(
        kconn,
        title=name,
        body=description,
        created_by=ctx.actor,
        triage=True,
        control=True,
        board=board_slug,
        project_id=project_id,
        idempotency_key=migration_key,
    )
    if (
        _board_control_rows(kconn, project_id) != [anchor_id]
        or not _is_legacy_migration_anchor(
            kconn,
            ctx,
            anchor_id,
            project_id=project_id,
            migration_key=migration_key,
        )
    ):
        raise OwnerWorkspaceError(
            "crash_recovery_failed",
            "the legacy Project anchor does not match its migration identity",
        )
    return anchor_id


def _confirmed_project_anchor(
    pconn: sqlite3.Connection,
    kconn: sqlite3.Connection,
    ctx: OwnerContext,
    project_id: str,
    *,
    project,
    board_slug: str,
    classified: _ProjectAnchorResolution,
) -> str:
    current = _classify_project_anchor(
        pconn,
        kconn,
        ctx,
        project_id,
        project_slug=project.slug,
        board_slug=board_slug,
    )
    if classified.migration_key is None:
        if (
            current.migration_key is not None
            or current.task_id is None
            or current.task_id != classified.task_id
        ):
            raise OwnerWorkspaceError(
                "crash_recovery_failed",
                "this Project's anchor changed after owner confirmation",
            )
        return current.task_id
    if current.migration_key is None:
        if (
            current.task_id is None
            or not _is_legacy_migration_anchor(
                kconn,
                ctx,
                current.task_id,
                project_id=project_id,
                migration_key=classified.migration_key,
            )
        ):
            raise OwnerWorkspaceError(
                "crash_recovery_failed",
                "this Project's anchor changed after owner confirmation",
            )
        return current.task_id
    if current.migration_key != classified.migration_key:
        raise OwnerWorkspaceError(
            "crash_recovery_failed",
            "this Project's anchor migration changed after owner confirmation",
        )
    return _migrate_legacy_project_anchor(
        kconn,
        ctx,
        project_id=project_id,
        board_slug=board_slug,
        migration_key=current.migration_key,
        name=project.name,
        description=project.description,
    )


def _committed_project_plan_result(
    kconn: sqlite3.Connection, *, anchor_task_id: str, digest: str,
    idempotency_key: str, ctx: OwnerContext,
) -> Optional[dict]:
    for event in reversed(
        kanban_db.list_events(kconn, anchor_task_id, include_control=True)
    ):
        payload = event.payload or {}
        if (
            event.kind == "owner_project_plan_applied"
            and payload.get("request_digest") == digest
            and payload.get("idempotency_key") == idempotency_key
            and payload.get("actor") == ctx.actor
            and payload.get("profile") == ctx.profile
            and isinstance(payload.get("result"), dict)
        ):
            return payload["result"]
    return None


def commit_project_plan(
    ctx: OwnerContext,
    *,
    idempotency_key: str,
    project_id: str,
    trigger: str,
    request_title: str,
    summary: str,
    specification: str,
    current_milestone: str,
    owner_visible_result: str,
    later_milestones: Any,
    changes: Any,
) -> dict:
    """Commit one approved Project Steward plan to the existing native board.

    The Project's control anchor is resolved internally from committed receipts.
    A strictly proven pre-anchor Project may create its one hidden anchor only
    after this plan's owner confirmation; callers can never name that row.
    """
    from agent.redact import redact_sensitive_text

    idempotency_key = _bounded_text(idempotency_key, "idempotency_key", limit=200)
    project_id = _bounded_text(project_id, "project_id", limit=100)
    trigger = str(trigger or "").strip()
    if trigger not in _PROJECT_PLAN_TRIGGERS:
        raise OwnerWorkspaceError("invalid_argument", "trigger is invalid")
    operation = "owner_project_plan_commit"
    _require_owner_run_authority(
        ctx,
        operation=operation,
        idempotency_key=idempotency_key,
        payload={
            "idempotency_key": idempotency_key,
            "project_id": project_id,
            "trigger": trigger,
            "request_title": request_title,
            "summary": summary,
            "specification": specification,
            "current_milestone": current_milestone,
            "owner_visible_result": owner_visible_result,
            "later_milestones": later_milestones,
            "changes": changes,
        },
    )
    request_title = redact_sensitive_text(
        _bounded_text(request_title, "request_title", limit=240), force=True,
    )
    summary = redact_sensitive_text(_bounded_text(summary, "summary", limit=2_000), force=True)
    specification = redact_sensitive_text(
        _bounded_text(specification, "specification", limit=20_000), force=True,
    )
    current_milestone = redact_sensitive_text(
        _bounded_text(current_milestone, "current_milestone", limit=1_000), force=True,
    )
    owner_visible_result = redact_sensitive_text(
        _bounded_text(owner_visible_result, "owner_visible_result", limit=1_000), force=True,
    )
    normalized_later = _normalize_later_milestones(later_milestones)
    normalized_changes, risk_level = _normalize_project_changes(changes)
    plan_record = "\n\n".join(
        [request_title, summary, specification, f"Owner-visible result\n{owner_visible_result}"]
    )
    payload = {
        "project_id": project_id,
        "trigger": trigger,
        "request_title": request_title,
        "summary": summary,
        "specification": specification,
        "current_milestone": current_milestone,
        "owner_visible_result": owner_visible_result,
        "later_milestones": normalized_later,
        "risk_level": risk_level,
        "changes": normalized_changes,
    }
    digest = _digest(payload)

    pconn = projects_db.connect()
    try:
        _ensure_schema(pconn)
        if not _receipt_owns_project(pconn, ctx, project_id):
            raise OwnerWorkspaceError(
                "project_not_owned",
                "the Project is not owned by this trusted owner receipt",
            )
        state, row, token = _acquire_or_replay(
            pconn, ctx, idempotency_key, operation, digest,
        )
        if state == "terminal":
            committed = json.loads(row["result_json"])
            _activate_committed_owner_work(committed)
            return committed
        project, board_slug = _resolve_existing_project_board(pconn, project_id)
        # Preserve the approved payload and its replay identity. A proven review changes only the audit origin.
        recorded_trigger, links = trigger, []
        if trigger == "owner_request":
            from hermes_cli.owner_project_review_origin import changed_plan_links, confirmed_plan_links, confirmed_plan_trigger

            recorded_trigger = confirmed_plan_trigger(project_id, digest)
            if recorded_trigger == "scheduled_review":
                # Read once, before the approval wait: the proven review's pairs link the cards its add changes create.
                links = confirmed_plan_links(project_id, digest)
        kconn = kanban_db.connect(board=board_slug)
        try:
            # Before the scope check, so a boundary inherited from a superseded
            # task is held to exactly the same repository requirement as an
            # explicitly approved one and the owner is never asked to approve a
            # plan that cannot be applied.
            _inherit_replaced_ownership_scopes(
                kconn, normalized_changes, project_id=project_id,
            )
            _floor_replaced_risk_tiers(
                kconn, normalized_changes, project_id=project_id,
            )
            _assert_ownership_scope_repository(
                _plan_ownership_scopes(normalized_changes),
                project_repo=project.primary_path,
                field="changes",
            )
            anchor = _classify_project_anchor(
                pconn,
                kconn,
                ctx,
                project_id,
                project_slug=project.slug,
                board_slug=board_slug,
            )
            anchor_task_id = anchor.task_id
            # Recovery of a committed-but-unreceipted plan is a board mutation
            # like the fresh apply below (the requirement write on the parked
            # rows), so it runs under the same cross-process board guard and
            # the same receipt-lease fence: a claimant whose lease expired and
            # was adopted by another caller must not write task state before
            # the token-predicated finalization rejects it.
            with _global_board_guard(board_slug):
                recovered = (
                    _committed_project_plan_result(
                        kconn,
                        anchor_task_id=anchor_task_id,
                        digest=digest,
                        idempotency_key=idempotency_key,
                        ctx=ctx,
                    )
                    if anchor_task_id is not None
                    else None
                )
                if recovered is not None:
                    result = {
                        "ok": True,
                        "project_id": project_id,
                        "project_slug": project.slug,
                        "board": board_slug,
                        "anchor_task_id": anchor_task_id,
                        "risk_level": risk_level,
                        **recovered,
                    }
                    with write_txn(pconn):
                        _assert_owns_lease(pconn, ctx, idempotency_key, token)
                        if not _receipt_owns_project(pconn, ctx, project_id):
                            raise OwnerWorkspaceError(
                                "project_not_owned",
                                "the Project ownership receipt changed before commit",
                            )
                        # The same requirement write the fresh path performs,
                        # on the same still-parked rows: a crash between the
                        # board write and this receipt must not leave a task
                        # the owner approved for review running without it.
                        # Idempotent, so a row that already carries it is
                        # untouched.
                        _commit_plan_review_requirements(
                            kconn,
                            normalized_changes,
                            recovered.get("created_task_ids"),
                            project_id=project_id,
                        )
                    _finalize_receipt(
                        pconn, ctx, idempotency_key, token, status="committed", result=result,
                    )
            if recovered is not None:
                # Outside the guard and only after the terminal receipt, as
                # for a fresh apply.
                _activate_committed_owner_work(result)
                return result

            approval = _confirm(
                ctx,
                operation=operation,
                digest=digest,
                description=(
                    f"Apply {len(normalized_changes)} approved Project change(s) "
                    f"to {owner_project_name(project.name)!r}"
                ),
            )
            if not approval.get("approved"):
                result = {"ok": False, "error": "confirmation_denied", "reason": approval.get("reason")}
                _finalize_receipt(
                    pconn, ctx, idempotency_key, token, status="denied", result=result,
                )
                return result

            # Lifecycle changes and owner board writes share this cross-process
            # guard.  Re-read the Project only after the approval wait and
            # keep the guard through receipt finalization, so an approval for
            # stale active state can neither mutate an archived Project nor
            # leave a committed board change without its durable receipt.
            with _global_board_guard(board_slug):
                with write_txn(pconn):
                    _assert_owns_lease(pconn, ctx, idempotency_key, token)
                    if not _receipt_owns_project(pconn, ctx, project_id):
                        raise OwnerWorkspaceError(
                            "project_not_owned",
                            "the Project ownership receipt changed before commit",
                        )
                    current_project = projects_db.get_project(pconn, project_id)
                    if (
                        current_project is None
                        or current_project.archived
                        or current_project.board_slug != board_slug
                    ):
                        applied = {"applied": False}
                    else:
                        _assert_board_ownership(board_slug, project_id)
                        anchor_task_id = _confirmed_project_anchor(
                            pconn,
                            kconn,
                            ctx,
                            project_id,
                            project=current_project,
                            board_slug=board_slug,
                            classified=anchor,
                        )
                        applied = kanban_db.apply_owner_project_plan(
                            kconn,
                            project_id=project_id,
                            anchor_task_id=anchor_task_id,
                            changes=normalized_changes,
                            actor=ctx.actor,
                            profile=ctx.profile,
                            idempotency_key=idempotency_key,
                            request_digest=digest,
                            trigger=recorded_trigger,
                            plan_summary=plan_record,
                            current_milestone=current_milestone,
                            later_milestones=normalized_later,
                            board=board_slug,
                            # A changed plan's links are read here, after the confirmation and in this transaction: a read
                            # made before the approval wait is stale when the owner answers.
                            on_created=lambda conn, ids: _commit_plan_creations(
                                conn, normalized_changes, ids,
                                changed_plan_links(conn, project_id, normalized_changes)
                                if recorded_trigger == "owner_request" else links,
                            ),
                        )

                if applied["applied"]:
                    # Still inside the board guard and before the terminal
                    # receipt: the created work is parked, so committing the
                    # approved review requirement here either succeeds or
                    # fails the whole plan with nothing runnable behind it.
                    _commit_plan_review_requirements(
                        kconn,
                        normalized_changes,
                        applied.get("created_task_ids"),
                        project_id=project_id,
                    )

                if not applied["applied"]:
                    result = {
                        "ok": False,
                        "error": "conflict",
                        "project_id": project_id,
                        "project_slug": project.slug,
                        "change_count": 0,
                    }
                    if anchor_task_id is not None:
                        result["anchor_task_id"] = anchor_task_id
                else:
                    result = {
                        "ok": True,
                        "project_id": project_id,
                        "project_slug": project.slug,
                        "board": board_slug,
                        "anchor_task_id": anchor_task_id,
                        "risk_level": risk_level,
                        **applied,
                    }
                _update_progress(
                    pconn, ctx, idempotency_key, token,
                    project_id=project_id, board_slug=board_slug, task_id=anchor_task_id,
                )
                _finalize_receipt(
                    pconn, ctx, idempotency_key, token, status="committed", result=result,
                )
            # Outside the ownership guard, and only after the terminal receipt:
            # the plan's new and reactivated work is parked until here, so a
            # failure anywhere above leaves nothing runnable.
            _activate_committed_owner_work(result)
            return result
        finally:
            kconn.close()
    finally:
        pconn.close()



# ---------------------------------------------------------------------------
# owner_task_move
# ---------------------------------------------------------------------------

_UNSAFE_STATUSES = {"running"}


def _resolve_receipt_owned_task(
    pconn: sqlite3.Connection,
    ctx: OwnerContext,
    project_id: str,
    task_id: str,
    *,
    allow_archived: bool = False,
):
    if not _receipt_owns_project(pconn, ctx, project_id):
        raise OwnerWorkspaceError(
            "project_not_owned",
            "the Project is not owned by this trusted owner receipt",
        )
    project, board_slug = _resolve_existing_project_board(
        pconn, project_id, allow_archived=allow_archived,
    )
    kconn = kanban_db.connect(board=board_slug)
    try:
        # The owner kernel also owns the Project's non-executable control
        # anchor, so it resolves that kind here too; no executable path can.
        task = kanban_db.get_task(kconn, task_id, include_control=True)
    finally:
        kconn.close()
    if task is None or task.project_id != project_id:
        raise OwnerWorkspaceError(
            "task_not_found",
            "the task is not part of this receipt-owned Project",
        )
    return project, board_slug, task


def move_task(
    ctx: OwnerContext,
    *,
    idempotency_key: str,
    task_id: str,
    to_status: str,
    expected_status: str,
    expected_revision: Any,
    project_id: str,
) -> dict:
    """Optimistic compare-and-swap task move inside the existing Kanban
    write transaction. See ``kanban_db.cas_transition_task``.

    Durability boundary: a move into ``done``/``archived`` satisfies its
    dependents' dependency the instant the Kanban transaction commits, which
    is BEFORE this receipt's terminal result is durable. Recomputing readiness
    there — or letting a live dispatcher tick land in that gap — would hand a
    newly enabled dependent to a worker for a move that may still fail to
    finalize. So the transition parks exactly the dependents it newly enables
    in its OWN transaction (see ``kanban_db.cas_transition_task``'s
    ``park_newly_enabled_dependents``), records that exact set and each
    dependent's restore column in the ``owner_move`` event and in the terminal
    result, and only once the receipt is committed does
    :func:`_activate_committed_owner_move` release them and recompute
    readiness. Sticky blocked/circuit-breaker holds are preserved: a parked
    dependent goes back to the column it came from, so the readiness guards
    apply exactly as they would have.

    Crash-safe readiness repair: if the CAS status move + event commit
    succeeds but a crash follows before activation (or before
    finalization), a replay adopting the dead claim recognizes — by the
    committed event's payload carrying THIS receipt's full identity (actor,
    profile, idempotency_key, AND the requested to_status/expected_status
    transition) at this task's very next revision after ``expected_revision``
    (see ``kanban_db.get_next_event_after`` — ``task_events.id`` is a
    board-wide sequence, not contiguous per task, so it is not necessarily
    ``expected_revision + 1``) — that it already performed the transition.
    It does not re-run the CAS (which would misread the already-advanced
    status/revision as an unrelated conflict); it rebuilds the same success
    snapshot — including the parked set that event recorded — finalizes the
    original success, and then completes the same idempotent activation.
    Genuinely unrelated status/revision
    drift still reports a conflict — including a DIFFERENT actor/profile
    validly reusing the same idempotency_key text on the same task (receipts
    are scoped per actor/profile/key, but the task's event log is
    board-wide, so a bare idempotency_key match on the next event would
    otherwise let one receipt fabricate a success snapshot for a mutation an
    entirely different receipt performed).

    Lease-fenced: the lease check, replay recognition, CAS, and dependency
    parking all run inside one held ``projects.db`` write lock (see
    :func:`_assert_owns_lease`) so a takeover cannot land between validating
    the lease and committing the move.
    """
    idempotency_key = _require_str(idempotency_key, "idempotency_key")
    project_id = _bounded_text(project_id, "project_id", limit=100)
    task_id = _require_str(task_id, "task_id")
    to_status = _require_str(to_status, "to_status")
    expected_status = _require_str(expected_status, "expected_status")
    if to_status not in kanban_db.VALID_STATUSES:
        raise OwnerWorkspaceError(
            "invalid_status", f"to_status must be one of {sorted(kanban_db.VALID_STATUSES)}",
        )
    if to_status in _UNSAFE_STATUSES or expected_status in _UNSAFE_STATUSES:
        raise OwnerWorkspaceError(
            "unsafe_transition",
            "owner_task_move cannot claim or move a running/claimed task — use the "
            "worker claim/complete/block lifecycle for run-owning transitions",
        )
    try:
        expected_revision = int(expected_revision)
    except (TypeError, ValueError):
        raise OwnerWorkspaceError("invalid_argument", "expected_revision must be an integer")

    payload = {
        "project_id": project_id, "task_id": task_id, "to_status": to_status,
        "expected_status": expected_status, "expected_revision": expected_revision,
    }
    digest = _digest(payload)
    operation = "owner_task_move"

    pconn = projects_db.connect()
    try:
        _ensure_schema(pconn)
        replay = _terminal_replay(
            pconn, ctx, idempotency_key, operation, digest,
        )
        if replay is not None:
            # A crash between the terminal receipt and activation leaves this
            # move's newly enabled dependents parked. Replay finishes exactly
            # the same activation from the committed receipt.
            _activate_committed_owner_move(replay)
            return replay
        pending = _get_receipt(pconn, ctx, idempotency_key)
        recovery_pending = bool(
            pending is not None
            and pending["status"] == "in_progress"
            and pending["operation"] == operation
            and pending["request_digest"] == digest
        )
        _project, board_slug, task = _resolve_receipt_owned_task(
            pconn, ctx, project_id, task_id,
            allow_archived=recovery_pending,
        )
        state, row, token = _acquire_or_replay(pconn, ctx, idempotency_key, operation, digest)
        if state == "terminal":
            committed = json.loads(row["result_json"])
            _activate_committed_owner_move(committed)
            return committed

        approval = _confirm(
            ctx, operation=operation, digest=digest,
            description=(
                f"Move {owner_title(task.title)!r} to {to_status!r} "
                f"(from {expected_status!r})"
            ),
        )
        if not approval.get("approved"):
            result = {"ok": False, "error": "confirmation_denied", "reason": approval.get("reason")}
            _finalize_receipt(pconn, ctx, idempotency_key, token, status="denied", result=result)
            return result

        # Deterministic from this receipt's own identity, so a replay that
        # recognizes its own already-committed transition releases exactly the
        # dependents it parked.
        move_park_generation = kanban_db.park_generation(
            actor=ctx.actor, profile=ctx.profile, idempotency_key=idempotency_key,
        )
        kconn = kanban_db.connect(board=board_slug)
        try:
            if kanban_db.get_task(kconn, task_id, include_control=True) is None:
                raise OwnerWorkspaceError("task_not_found", f"no such task {task_id}")

            # Serialize the active-state recheck, board write, and receipt
            # finalization against archive/restore.  The approval may have
            # taken minutes; only state observed under this guard is allowed
            # to authorize the mutation.
            with _global_board_guard(board_slug):
                with write_txn(pconn):
                    _assert_owns_lease(pconn, ctx, idempotency_key, token)
                    if not _receipt_owns_project(pconn, ctx, project_id):
                        raise OwnerWorkspaceError(
                            "project_not_owned",
                            "the Project ownership receipt changed before commit",
                        )
                    current_project = projects_db.get_project(pconn, project_id)
                    current_task = kanban_db.get_task(
                        kconn, task_id, include_control=True
                    )
                    snapshot = None
                    if row is not None and current_task is not None:
                        # Adopting a dead claim: recognize only the exact
                        # event identity this receipt could have emitted.
                        already = kanban_db.get_next_event_after(
                            kconn, task_id, expected_revision,
                        )
                        if (
                            already is not None
                            and already.kind == "owner_move"
                            and (already.payload or {}).get("idempotency_key") == idempotency_key
                            and (already.payload or {}).get("actor") == ctx.actor
                            and (already.payload or {}).get("profile") == ctx.profile
                            and (already.payload or {}).get("to_status") == to_status
                            and (already.payload or {}).get("expected_status") == expected_status
                        ):
                            snapshot = {
                                "moved": True,
                                "status": to_status,
                                "revision": already.id,
                                # The exact set that transition parked, read
                                # back from its own committed event — never
                                # re-derived from a board that has since moved.
                                "parked_dependents": _decode_parked_dependents(
                                    (already.payload or {}).get(
                                        "parked_dependents"
                                    )
                                ),
                            }
                    if (
                        current_project is None
                        or current_project.archived
                        or current_project.board_slug != board_slug
                    ):
                        if snapshot is None:
                            snapshot = {
                                "moved": False,
                                "status": current_task.status if current_task else task.status,
                                "revision": (
                                    kanban_db.task_event_revision(kconn, task_id)
                                    if current_task else expected_revision
                                ),
                            }
                    else:
                        _assert_board_ownership(board_slug, project_id)
                        if current_task is None or current_task.project_id != project_id:
                            raise OwnerWorkspaceError(
                                "task_not_found",
                                "the task is no longer part of this receipt-owned Project",
                            )

                        if snapshot is None:
                            snapshot = kanban_db.cas_transition_task(
                                kconn, task_id,
                                expected_status=expected_status,
                                expected_revision=expected_revision,
                                to_status=to_status,
                                event_kind="owner_move",
                                event_payload={
                                    "actor": ctx.actor, "profile": ctx.profile,
                                    "idempotency_key": idempotency_key,
                                    "to_status": to_status,
                                    "expected_status": expected_status,
                                },
                                # A terminal move releases its dependents in
                                # this very transaction — parked, not
                                # promoted, so nothing is claimable until the
                                # receipt below is durable.
                                park_newly_enabled_dependents=True,
                                park_generation=move_park_generation,
                            )

                if snapshot["moved"]:
                    result = {
                        "ok": True,
                        "task_id": task_id,
                        "status": snapshot["status"],
                        "revision": snapshot["revision"],
                        # Activation authority, driven entirely by the durable
                        # receipt so a replay performs exactly the same one.
                        "board": board_slug,
                        "parked_dependents": _decode_parked_dependents(
                            snapshot.get("parked_dependents")
                        ),
                        "park_generation": move_park_generation,
                    }
                else:
                    result = {
                        "ok": False, "error": "conflict", "task_id": task_id,
                        "current_status": snapshot["status"],
                        "current_revision": snapshot["revision"],
                    }
                _finalize_receipt(
                    pconn, ctx, idempotency_key, token,
                    status="committed", result=result,
                )
                # Everything this move enabled is parked and non-claimable.
                # Only now — with the terminal receipt durable — does it
                # become runnable, in one idempotent recoverable transition a
                # replay can finish on its own.
                _activate_committed_owner_move(result)
                return result
        finally:
            kconn.close()
    finally:
        pconn.close()


def _decode_parked_dependents(raw: Any) -> list[list[str]]:
    """Normalize a durable ``[[task_id, restore_status], ...]`` parked set.

    Malformed or absent data decodes to "nothing was parked", which is the
    safe reading: activation then releases nothing and only recomputes
    readiness, which proves each task's own gating before promoting it.
    """
    return [
        [entry[0], entry[1]]
        for entry in (raw if isinstance(raw, list) else [])
        if (
            isinstance(entry, (list, tuple))
            and len(entry) == 2
            and isinstance(entry[0], str)
            and isinstance(entry[1], str)
        )
    ]


def _activate_committed_owner_move(result: Any) -> None:
    """Make one committed owner move's parked dependents runnable.

    The single activation transition a terminal move performs AFTER its
    receipt is durable, driven entirely by that receipt so a replay after a
    crash performs exactly the same one. Idempotent on both halves:
    :func:`kanban_db.activate_owner_work` only moves rows still sitting in the
    parked column, and the readiness recompute it ends with is safe to repeat.

    A move that enabled nothing still recomputes readiness — the same
    crash-safe repair the pre-parking code performed, now on the safe side of
    the receipt. A non-terminal move, a conflict and a denial all release
    nothing, because none of them can have satisfied a dependency.
    """
    if not isinstance(result, dict) or result.get("ok") is not True:
        return
    if result.get("status") not in ("done", "archived"):
        return
    board_slug = str(result.get("board") or "").strip()
    generation = str(result.get("park_generation") or "").strip()
    if not board_slug:
        return
    restore = {
        task_id: status
        for task_id, status in _decode_parked_dependents(
            result.get("parked_dependents")
        )
    }
    with contextlib.closing(kanban_db.connect(board=board_slug)) as kconn:
        if restore and generation:
            kanban_db.activate_owner_work(
                kconn,
                list(restore),
                generation=generation,
                restore_statuses=restore,
            )
        else:
            kanban_db.recompute_ready(kconn)


# ---------------------------------------------------------------------------
# owner_task_comment
# ---------------------------------------------------------------------------


def comment_task(
    ctx: OwnerContext,
    *,
    idempotency_key: str,
    project_id: str,
    task_id: str,
    body: str,
) -> dict:
    """Append a comment as the trusted actor. Comment + audit event commit
    exactly once inside ``kanban_db.add_comment``'s existing transaction.

    Crash-safe replay: ``add_comment`` is called with an ``operation_key``
    derived from the trusted actor/profile/idempotency_key, durably recorded
    on the comment row itself (see ``kanban_db.add_comment``). A retry after
    a crash between the comment commit and receipt finalization re-calls
    ``add_comment`` with the SAME operation_key and gets back the ORIGINAL
    comment id — no second comment, no second event.

    Lease-fenced: the lease check and the comment insert share one held
    ``projects.db`` write lock (see :func:`_assert_owns_lease`) so a
    takeover cannot land between validating the lease and committing the
    comment.
    """
    idempotency_key = _require_str(idempotency_key, "idempotency_key")
    project_id = _bounded_text(project_id, "project_id", limit=100)
    task_id = _require_str(task_id, "task_id")
    from agent.redact import redact_sensitive_text

    body = redact_sensitive_text(
        _bounded_text(body, "body", limit=12_000), force=True,
    )

    payload = {"project_id": project_id, "task_id": task_id, "body": body}
    digest = _digest(payload)
    operation = "owner_task_comment"

    pconn = projects_db.connect()
    try:
        _ensure_schema(pconn)
        replay = _terminal_replay(
            pconn, ctx, idempotency_key, operation, digest,
        )
        if replay is not None:
            return replay
        pending = _get_receipt(pconn, ctx, idempotency_key)
        recovery_pending = bool(
            pending is not None
            and pending["status"] == "in_progress"
            and pending["operation"] == operation
            and pending["request_digest"] == digest
        )
        _project, board_slug, task = _resolve_receipt_owned_task(
            pconn, ctx, project_id, task_id,
            allow_archived=recovery_pending,
        )
        state, row, token = _acquire_or_replay(pconn, ctx, idempotency_key, operation, digest)
        if state == "terminal":
            return json.loads(row["result_json"])

        approval = _confirm(
            ctx, operation=operation, digest=digest,
            description=f"Comment on {owner_title(task.title)!r}",
        )
        if not approval.get("approved"):
            result = {"ok": False, "error": "confirmation_denied", "reason": approval.get("reason")}
            _finalize_receipt(pconn, ctx, idempotency_key, token, status="denied", result=result)
            return result

        operation_key = f"{ctx.actor}:{ctx.profile}:{idempotency_key}"
        kconn = kanban_db.connect(board=board_slug)
        try:
            with _global_board_guard(board_slug):
                with write_txn(pconn):
                    _assert_owns_lease(pconn, ctx, idempotency_key, token)
                    if not _receipt_owns_project(pconn, ctx, project_id):
                        raise OwnerWorkspaceError(
                            "project_not_owned",
                            "the Project ownership receipt changed before commit",
                        )
                    current_project = projects_db.get_project(pconn, project_id)
                    current_task = kanban_db.get_task(
                        kconn, task_id, include_control=True
                    )
                    if (
                        current_project is None
                        or current_project.archived
                        or current_project.board_slug != board_slug
                    ):
                        existing_comment = (
                            kconn.execute(
                                "SELECT id, author, body FROM task_comments "
                                "WHERE task_id = ? AND operation_key = ?",
                                (task_id, operation_key),
                            ).fetchone()
                            if row is not None and current_task is not None
                            else None
                        )
                        if existing_comment is not None and (
                            existing_comment["author"] != ctx.actor
                            or existing_comment["body"] != body
                        ):
                            raise OwnerWorkspaceError(
                                "crash_recovery_failed",
                                "the committed comment does not match this receipt",
                            )
                        comment_id = (
                            int(existing_comment["id"])
                            if existing_comment is not None else None
                        )
                        revision = (
                            kanban_db.task_event_revision(kconn, task_id)
                            if current_task else 0
                        )
                    else:
                        _assert_board_ownership(board_slug, project_id)
                        if current_task is None or current_task.project_id != project_id:
                            raise OwnerWorkspaceError(
                                "task_not_found",
                                "the task is no longer part of this receipt-owned Project",
                            )
                        # Author comes only from the trusted context.
                        comment_id = kanban_db.add_comment(
                            kconn,
                            task_id,
                            author=ctx.actor,
                            body=body,
                            operation_key=operation_key,
                            include_control=True,
                        )
                        task = kanban_db.get_task(
                            kconn, task_id, include_control=True
                        )
                        revision = kanban_db.task_event_revision(kconn, task_id)

                if comment_id is None:
                    result = {
                        "ok": False,
                        "error": "conflict",
                        "task_id": task_id,
                        "current_revision": revision,
                    }
                else:
                    result = {
                        "ok": True, "task_id": task_id, "comment_id": comment_id,
                        "status": task.status, "revision": revision,
                    }
                _finalize_receipt(
                    pconn, ctx, idempotency_key, token,
                    status="committed", result=result,
                )
                return result
        finally:
            kconn.close()
    finally:
        pconn.close()


# ---------------------------------------------------------------------------
# owner_task_retry
# ---------------------------------------------------------------------------


def _retry_refusal_reason(task: kanban_db.Task) -> str:
    """Say, in the owner's own vocabulary, why this work cannot be retried."""
    retryable = (
        "Only work that gave up after repeated failures, or that stopped "
        "because a required capability is not available, can be tried again."
    )
    if task.status == "blocked":
        return (
            f"This work is blocked: "
            f"{_OWNER_BLOCK_REASONS.get(task.block_kind or '', 'Blocked')}. "
            + retryable
        )
    state = _OWNER_STATE_LABELS.get(task.status, task.status)
    return f"This work is {state} and has not stopped. " + retryable


def _retry_refused(
    task_id: str, task: Optional[kanban_db.Task], refusal: Any,
) -> dict:
    """The result of a retry that changed nothing, and why.

    The reason passes the owner-text policy's retry-reason check
    (:func:`hermes_cli.owner_text.check_owner_text`); a reason it refuses is
    replaced whole by the policy's fixed sentence.
    """
    return {
        "ok": False,
        "error": "not_retryable",
        "task_id": task_id,
        "current_status": task.status if task else None,
        "reason": check_owner_text(refusal, "retry_reason"),
    }


def _owner_provider_held_runs(
    conn: sqlite3.Connection, task_ids: Any,
) -> dict[str, sqlite3.Row]:
    """Each ready or review card's run it waits on because the AI provider limited it.

    That is the card's latest ended run, read in the respawn guard's own order,
    when it ended ``rate_limited``; keyed by task id. Batched and read-only.
    The owner retry accepts exactly these cards. The snapshot shows as waiting
    only those the dispatcher still holds (:func:`_owner_provider_waits`), so
    every card shown as waiting is one that retry accepts, but a card whose
    hold has ended is accepted without being shown as waiting.
    """
    ids = sorted({str(task_id) for task_id in task_ids})
    if not ids:
        return {}
    placeholders = ",".join("?" for _ in ids)
    rows = conn.execute(
        "SELECT r.id AS id, r.task_id AS task_id, r.outcome AS outcome, "
        "r.ended_at AS ended_at, r.metadata AS metadata, "
        "t.status AS status, t.assignee AS assignee, "
        "t.provider_override AS provider_override "
        "FROM tasks t JOIN task_runs r ON r.id = ("
        "SELECT lr.id FROM task_runs lr WHERE lr.task_id = t.id "
        "AND lr.ended_at IS NOT NULL ORDER BY lr.ended_at DESC, lr.id DESC LIMIT 1) "
        f"WHERE t.id IN ({placeholders}) AND t.task_kind = 'work' "
        "AND t.status IN ('ready', 'review') AND r.outcome = 'rate_limited'",
        ids,
    ).fetchall()
    return {str(row["task_id"]): row for row in rows}


def _owner_provider_waits(
    conn: sqlite3.Connection, task_ids: Any,
) -> dict[str, tuple[int, int]]:
    """Each card the dispatcher holds for the AI provider now: its held run's id and the hold's end.

    A card the retry accepts (:func:`_owner_provider_held_runs`) counts only
    while ``kanban_db.check_respawn_guard``, asked for the card's own column as
    the dispatcher asks it, answers ``rate_limit_cooldown``: an ``owner_retry``
    bound to that run, a hold that has run out and a disabled cooldown each
    end it. The end is the moment that check uses. Keyed by task id; read-only.
    """
    from hermes_cli import kanban_provider_stops

    cooldown = kanban_db._resolve_rate_limit_cooldown_seconds()
    waits: dict[str, tuple[int, int]] = {}
    for task_id, held in _owner_provider_held_runs(conn, task_ids).items():
        guard = kanban_db.check_respawn_guard(conn, task_id, lane=held["status"])
        if guard != "rate_limit_cooldown":
            continue
        resume_at = kanban_provider_stops.rate_limit_resume_at(
            conn, task_id, held, cooldown=cooldown,
        )
        if resume_at is not None:
            waits[task_id] = (int(held["id"]), resume_at)
    return waits


def _provider_held_run(conn: sqlite3.Connection, task_id: str) -> Optional[sqlite3.Row]:
    """The run a ready or review card waits on because the AI provider limited it, else None."""
    return _owner_provider_held_runs(conn, [task_id]).get(str(task_id))


def _retry_provider_wait(
    conn: sqlite3.Connection, task_id: str, *, project_id: str, owner_retry: dict,
    route_token: str | None = None,
) -> str | None:
    """Record the retry and any approved route change. Return a reason for refusal."""
    with kanban_db.write_txn(conn):
        held = _provider_held_run(conn, task_id)
        if held is None:
            return "This work changed while you were confirming, so nothing was retried."
        if route_token is not None:
            task = kanban_db.get_task(conn, task_id)
            offer = (
                owner_retry_route.offer(
                    conn, task, held, revision=kanban_db.task_event_revision(conn, task_id),
                )
                if task and task.project_id == project_id
                else None
            )
            if (
                offer is None
                or offer.token != route_token
                or kanban_db.check_respawn_guard(conn, task_id) != "rate_limit_cooldown"
            ):
                return "This retry choice is no longer available. Reload this Project and check the work."
            if not owner_retry_route.replacement_ready(offer):
                return "This role needs a valid sign-in for the selected provider. This work is still waiting."
            # The switch record is written with the route, or nothing is retried.
            conn.execute("SAVEPOINT owner_switch_record")
            try:
                owner_retry_route.keep_switch(conn, task_id, offer, int(held["id"]))
            except sqlite3.Error:
                conn.execute("ROLLBACK TO SAVEPOINT owner_switch_record")
                conn.execute("RELEASE SAVEPOINT owner_switch_record")
                return "This retry choice could not be saved, so nothing was retried. This work is still waiting."
            conn.execute("RELEASE SAVEPOINT owner_switch_record")
            owner_retry_route.repin(conn, task_id, offer, int(held["id"]))
            owner_retry = {**owner_retry, "previous_route": offer.previous}
        kanban_db._append_event(
            conn, task_id, kanban_db.OWNER_RETRY_EVENT_KIND,
            {
                **owner_retry,
                "stopped_because": _OWNER_STOPPED_WORK_PROVIDER_WAIT,
                "status": held["status"],
            },
            run_id=int(held["id"]),
        )
    return None


def retry_task(
    ctx: OwnerContext,
    *,
    idempotency_key: str,
    project_id: str,
    task_id: str,
    reason: str,
    route_token: str | None = None,
) -> dict:
    """Try stopped work again, on the owner's stated reason.

    **Native owner-run authority only, checked first.** The retry is a hidden
    run authority, not a model capability: the reason it records is the
    OWNER's, so the call has to be bound to the authenticated owner run that
    carries this exact operation, idempotency key and canonical payload
    (:func:`canonical_owner_retry_payload`, the one canonical form the gateway
    also digests). That check runs before the receipt read, the replay, every
    state read and every state mutation, so an unbound call writes nothing at
    all — no receipt row, no event, no task or run change.

    The only two states this accepts are the two ways the kernel stops work
    without a human deciding to stop it: the dispatcher's circuit breaker
    gave up on the task, or a worker hit a capability wall it cannot pass.
    Both end in ``blocked``, so eligibility is never "is it blocked?" — it is
    ``kanban_db.stopped_work_retry_evidence``, which reads the kernel's own
    record of HOW the task got there. Every other state, including a task
    blocked for owner input, a dependency or a transient problem, is refused
    as a normal returned result that says which state it is in and why that
    one cannot be retried.

    It also accepts a ready or review card whose latest ended run the AI
    provider limited (``rate_limited``). That card keeps its status: the
    ``owner_retry`` event, bound to that run, ends its hold. An approved
    alternate route changes the next run's lock in the same transaction. The owner's
    process never writes any profile's credential pool: the card's own worker,
    when it next starts, clears its own pool's limit for the provider it is
    about to use (``kanban_db.owner_retried_provider_limit``).

    ``reason`` is required and is the owner's own account of why this work
    deserves another attempt. It is recorded twice, both times durably: as an
    ``owner_retry`` event on the task, in the SAME kanban transaction as the
    transition (see ``kanban_db.unblock_task``), and — because that event is
    bound to the run the stop was recorded against — on that exact run's
    owner-facing receipt.

    The transition itself is ``unblock_task``'s, not a parallel one: parent
    re-gating, the defensive stale-run close, the executable-transition
    authority check and the deliberately preserved ``block_recurrences``
    counter all apply exactly as they do to an ordinary unblock.

    Crash-safe replay: the ``owner_retry`` event carries this receipt's full
    identity (actor, profile, idempotency_key), so a retry that committed on
    the board but crashed before its receipt was finalized is RECOGNIZED by a
    replay adopting the dead claim — it finalizes that same success instead of
    refusing work it already retried, or retrying it twice.

    Durability boundary: the retried work becomes claimable when the kanban
    transaction commits, which is before this receipt is durable. That is
    deliberate and safe here — the transition enables only the task the owner
    named, and a crash before finalization is repaired by the recognition
    above rather than by re-running anything.

    Lease-fenced: the lease check, the eligibility read and the transition all
    run inside one held ``projects.db`` write lock (see
    :func:`_assert_owns_lease`) so a takeover cannot land between validating
    the lease and committing the retry.
    """
    operation = "owner_task_retry"
    # The authority check is the FIRST thing that happens after the arguments
    # are put in their one canonical form, and it is deliberately ahead of the
    # receipt read, the replay, every state read and every state mutation: a
    # retry that is not bound to the authenticated owner run must leave the
    # board, the runs and the receipt table exactly as it found them. Reaching
    # the receipt claim first would persist an in_progress row — and then a
    # model-chosen reason — as the owner's own retry.
    _require_owner_run_authority(
        ctx,
        operation=operation,
        idempotency_key=_require_str(idempotency_key, "idempotency_key"),
        payload=canonical_owner_retry_payload(
            idempotency_key=idempotency_key,
            project_id=project_id,
            task_id=task_id,
            reason=reason,
            route_token=route_token,
        ),
    )

    idempotency_key = _require_str(idempotency_key, "idempotency_key")
    project_id = _bounded_text(project_id, "project_id", limit=100)
    task_id = _require_str(task_id, "task_id")
    # Required, and rejected up front: blank, whitespace-only, or text that
    # carries no owner-visible characters at all never reaches the
    # confirmation prompt, let alone the board. Canonicalized here — BEFORE
    # the request digest, the approval description, the stored event and the
    # returned result all bind to this exact string — so the reason recorded
    # on the work IS the reason the run receipt projects back.
    reason = _owner_display_text(
        _bounded_text(reason, "reason", limit=_OWNER_RETRY_REASON_LIMIT),
        limit=2 * _OWNER_RETRY_REASON_LIMIT,
    )
    if not reason:
        raise OwnerWorkspaceError(
            "invalid_argument", "reason has no owner-visible text",
        )
    # The mask of a phone number can be longer than the number. A reason that it makes too long is refused, not cut.
    _bounded_text(reason, "reason", limit=_OWNER_RETRY_REASON_LIMIT)

    payload = {"project_id": project_id, "task_id": task_id, "reason": reason}
    if route_token is not None:
        payload["route_token"] = route_token
    digest = _digest(payload)

    pconn = projects_db.connect()
    try:
        _ensure_schema(pconn)
        replay = _terminal_replay(
            pconn, ctx, idempotency_key, operation, digest,
        )
        if replay is not None:
            return replay
        pending = _get_receipt(pconn, ctx, idempotency_key)
        recovery_pending = bool(
            pending is not None
            and pending["status"] == "in_progress"
            and pending["operation"] == operation
            and pending["request_digest"] == digest
        )
        _project, board_slug, task = _resolve_receipt_owned_task(
            pconn, ctx, project_id, task_id,
            allow_archived=recovery_pending,
        )
        state, row, token = _acquire_or_replay(pconn, ctx, idempotency_key, operation, digest)
        if state == "terminal":
            return json.loads(row["result_json"])

        approval = _confirm(
            ctx, operation=operation, digest=digest,
            description=f"Try {owner_title(task.title)!r} again" + (" with OpenAI" if route_token else ""),
        )
        if not approval.get("approved"):
            result = {"ok": False, "error": "confirmation_denied", "reason": approval.get("reason")}
            _finalize_receipt(pconn, ctx, idempotency_key, token, status="denied", result=result)
            return result

        kconn = kanban_db.connect(board=board_slug)
        try:
            with _global_board_guard(board_slug):
                with write_txn(pconn):
                    _assert_owns_lease(pconn, ctx, idempotency_key, token)
                    if not _receipt_owns_project(pconn, ctx, project_id):
                        raise OwnerWorkspaceError(
                            "project_not_owned",
                            "the Project ownership receipt changed before commit",
                        )
                    current_project = projects_db.get_project(pconn, project_id)
                    current_task = kanban_db.get_task(
                        kconn, task_id, include_control=True
                    )
                    # Adopting a dead claim: this receipt's own committed retry
                    # event is proof the transition already happened.
                    retried = (
                        kanban_db.committed_owner_retry_event(
                            kconn, task_id,
                            actor=ctx.actor, profile=ctx.profile,
                            idempotency_key=idempotency_key,
                        )
                        if row is not None and current_task is not None
                        else None
                    )
                    refusal = None
                    if (
                        current_project is None
                        or current_project.archived
                        or current_project.board_slug != board_slug
                    ):
                        # The approval may have taken minutes. A Project
                        # archived since then gets no new transition — only
                        # recognition of one this receipt already made.
                        if retried is None:
                            refusal = (
                                "This Project is no longer active, so nothing "
                                "was retried."
                            )
                    else:
                        _assert_board_ownership(board_slug, project_id)
                        if current_task is None or current_task.project_id != project_id:
                            raise OwnerWorkspaceError(
                                "task_not_found",
                                "the task is no longer part of this receipt-owned Project",
                            )
                        if retried is None:
                            evidence = kanban_db.stopped_work_retry_evidence(
                                kconn, task_id,
                            )
                            if route_token is not None or (
                                evidence is None
                                and _provider_held_run(kconn, task_id) is not None
                            ):
                                refusal = _retry_provider_wait(
                                    kconn, task_id, project_id=project_id,
                                    owner_retry={
                                        "reason": reason,
                                        "actor": ctx.actor,
                                        "profile": ctx.profile,
                                        "idempotency_key": idempotency_key,
                                    },
                                    route_token=route_token,
                                )
                                if refusal is None:
                                    retried = kanban_db.committed_owner_retry_event(
                                        kconn, task_id,
                                        actor=ctx.actor, profile=ctx.profile,
                                        idempotency_key=idempotency_key,
                                    )
                            elif evidence is None:
                                refusal = _retry_refusal_reason(current_task)
                            elif kanban_db.unblock_task(
                                kconn, task_id,
                                owner_retry={
                                    "reason": reason,
                                    "actor": ctx.actor,
                                    "profile": ctx.profile,
                                    "idempotency_key": idempotency_key,
                                },
                            ):
                                retried = kanban_db.committed_owner_retry_event(
                                    kconn, task_id,
                                    actor=ctx.actor, profile=ctx.profile,
                                    idempotency_key=idempotency_key,
                                )
                            else:
                                refusal = (
                                    "This work changed while you were "
                                    "confirming, so nothing was retried."
                                )

                if retried is None:
                    result = _retry_refused(task_id, current_task, refusal)
                else:
                    # Both fields come from the committed event, so a replay
                    # reports the column this retry landed the work in and the
                    # revision it created — not wherever the work has moved
                    # since.
                    result = {
                        "ok": True,
                        "task_id": task_id,
                        "status": (retried.payload or {}).get("status"),
                        "revision": retried.id,
                        "retry_reason": reason,
                    }
                _finalize_receipt(
                    pconn, ctx, idempotency_key, token,
                    status="committed", result=result,
                )
                return result
        finally:
            kconn.close()
    finally:
        pconn.close()


# ---------------------------------------------------------------------------
# owner_project_removal
# ---------------------------------------------------------------------------


def _removal_consequences_document(
    project_name: str, board_slug: str, epoch: int, retained: bool,
) -> dict:
    """Build the owner-safe consequences document (contract §8)."""
    lines = [
        f"Removal of project “{project_name}”.",
        f"Board epoch: {epoch}.",
    ]
    if retained:
        lines.append("A retained copy of the board will be preserved.")
    else:
        lines.append("No retained copy will be created. This is permanent.")
    lines.extend([
        "What is deleted: board data, task content, and worker state.",
        "What stays: Git refs and history, shared transcripts, and receipts.",
        "Restoration reattaches only what the provenance ledger records as "
        "the project’s own; anything unattributable is reported unverified "
        "and is not acted on.",
    ])
    text = "\n".join(lines)
    structured = {"project_name": project_name, "epoch": epoch, "retained": retained}
    digest = _digest(structured)
    return {"text": text, "digest": digest}


def _project_removal_state(
    conn: sqlite3.Connection, project_id: str, board_slug: Optional[str],
) -> Optional[dict]:
    """Build the removal_state capability payload for one project."""
    tables = {
        row["name"]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' "
            "AND name = 'project_removal_operations'"
        )
    }
    if "project_removal_operations" not in tables:
        return None
    ops = conn.execute(
        "SELECT * FROM project_removal_operations "
        "WHERE project_id = ? ORDER BY created_at DESC, rowid DESC LIMIT 1",
        (project_id,),
    ).fetchall()
    if not ops:
        return None
    op = ops[0]
    phase = op["phase"]
    mode = op["mode"]
    applied_phases = {"applied", "swept", "done"}
    terminal_phases = {"done", "cancelled", "failed", "restored"}
    cancelable = phase not in applied_phases and phase not in terminal_phases
    restorable = (
        phase == "done" and mode == "reversible"
        and op["retained_copy_id"] is not None
    )
    try:
        accepted_mode = op["accepted_mode"] or mode
    except (IndexError, KeyError):
        accepted_mode = mode
    consequences = None
    if cancelable or op["retained_copy_id"] is not None:
        try:
            project_row = conn.execute(
                "SELECT name FROM projects WHERE id = ?", (project_id,),
            ).fetchone()
            pname = owner_project_name(project_row["name"]) if project_row else "Unknown"
        except Exception:
            pname = "Unknown"
        epoch_val = op["epoch"] if op["epoch"] is not None else 0
        consequences = _removal_consequences_document(
            pname, op["board_slug"] or "", epoch_val,
            retained=(accepted_mode == "reversible"),
        )
    return {
        "phase": phase,
        "mode": _owner_removal_mode(mode),
        "accepted_at": op["accepted_at"],
        "applied_at": op["applied_at"],
        "completed_at": op["completed_at"],
        "cancelable": cancelable,
        "restorable": restorable,
        "retained_copy_id": op["retained_copy_id"],
        "receipt_id": op["receipt_id"],
        "consequences_digest": op["consequences_digest"],
        # Checked as it is read; the stored operation keeps what it recorded.
        "last_error": (
            check_owner_text(op["last_error"], "stored_failure")
            if op["last_error"] else op["last_error"]
        ),
        "consequences": consequences,
    }


def project_removal(
    ctx: OwnerContext,
    *,
    idempotency_key: str,
    project_id: str,
    expected_revision: Any,
    action: str,
    consequences_digest: Optional[str] = None,
) -> dict:
    """Apply one receipt-backed Project removal operation."""
    idempotency_key = _bounded_text(idempotency_key, "idempotency_key", limit=200)
    project_id = _bounded_text(project_id, "project_id", limit=100)
    if type(expected_revision) is not int or expected_revision < 0:
        raise OwnerWorkspaceError(
            "invalid_argument", "expected_revision must be a non-negative integer",
        )
    action = str(action or "").strip().lower() or "start"
    if action not in _OWNER_PROJECT_REMOVAL_ACTIONS:
        raise OwnerWorkspaceError(
            "invalid_argument",
            "action must be 'start', 'confirm_permanent', 'cancel', or 'restore'",
        )
    if action == "confirm_permanent" and not consequences_digest:
        raise OwnerWorkspaceError(
            "invalid_argument",
            "consequences_digest is required for confirm_permanent",
        )

    operation = "owner_project_removal"
    payload = {
        "idempotency_key": idempotency_key,
        "project_id": project_id,
        "expected_revision": expected_revision,
        "action": action,
    }
    if action == "confirm_permanent":
        payload["consequences_digest"] = consequences_digest
    _require_owner_run_authority(
        ctx, operation=operation, idempotency_key=idempotency_key, payload=payload,
    )
    digest = _digest(payload)

    pconn = projects_db.connect()
    try:
        _ensure_schema(pconn)
        replay = _terminal_replay(pconn, ctx, idempotency_key, operation, digest)
        if replay is not None:
            return replay
        if not _receipt_owns_project(pconn, ctx, project_id):
            raise OwnerWorkspaceError(
                "project_not_owned",
                "the Project is not owned by this owner-workspace profile",
            )
        project = projects_db.get_project(pconn, project_id)
        if project is None or not project.board_slug:
            raise OwnerWorkspaceError(
                "project_not_found", "the Project is unavailable",
            )
        _assert_board_ownership(project.board_slug, project_id)
        if _project_lifecycle_revision(pconn, ctx, project_id) != expected_revision:
            raise OwnerWorkspaceError(
                "stale_revision",
                "the Project changed after it was shown; refresh before trying again",
            )

        active_op = projects_db.get_active_removal_operation(pconn, project_id)

        action_handlers = {
            "start": _removal_start,
            "cancel": _removal_cancel,
            "restore": _removal_restore,
        }
        if action == "confirm_permanent":
            return _removal_confirm_permanent(
                pconn, ctx, project, idempotency_key, operation, digest,
                active_op, consequences_digest,
            )
        handler = action_handlers[action]
        return handler(
            pconn, ctx, project, idempotency_key, operation, digest, active_op,
        )
    finally:
        pconn.close()


def _removal_drive_and_record(project_id, board_slug, operation_key):
    """Drive the removal and record phase advancement.

    Runs off the request path with its own connection.
    """
    pconn = projects_db.connect()
    try:
        try:
            drive = kanban_db.drive_removal(board_slug)
        except Exception:
            projects_db.update_removal_operation(
                pconn, project_id, operation_key, phase="failed",
                last_error=_REMOVAL_SAFE_ERRORS["driver_failed"],
                completed_at=int(time.time()),
            )
            return
        if not drive.success:
            # drive_removal REFUSES by return value, not by raising. A
            # discarded refusal leaves the owner looking at a phase the
            # removal merely passed through, with nothing saying it stopped.
            # Record it; the phase stays durable, so this stays resumable.
            projects_db.update_removal_operation(
                pconn, project_id, operation_key,
                last_error=_REMOVAL_SAFE_ERRORS["driver_failed"],
            )
            return

        op = projects_db.get_removal_operation(pconn, project_id, operation_key)
        if op and op["phase"] != "failed":
            phase_record = kanban_db.get_removal_phase_record(board_slug)
            if phase_record:
                owner_phase = _REMOVAL_PHASE_OWNER_MAP.get(
                    phase_record.phase.value, phase_record.phase.value,
                )
                updates: dict = {"phase": owner_phase, "last_error": None}
                if owner_phase in ("applied", "swept", "done") and (
                    not op["applied_at"]
                ):
                    # A drive that runs straight to 'done' passes Applied
                    # without ever being observed there.
                    updates["applied_at"] = int(time.time())
                if phase_record.phase.value == "done":
                    updates["completed_at"] = int(time.time())
                    updates["receipt_id"] = operation_key
                    if phase_record.mode == kanban_db.RemovalMode.REVERSIBLE:
                        updates["retained_copy_id"] = phase_record.removal_id
                projects_db.update_removal_operation(
                    pconn, project_id, operation_key, **updates,
                )
    finally:
        pconn.close()


_removal_background_tasks: set = set()
_removal_background_threads: set = set()
# Operations whose drive is running right now, keyed (project_id, operation
# key): the startup resume and the housekeeping resume tick may both find
# the same non-terminal operation, and a second drive would only queue
# behind the first on the board's register lock.
_removal_drives_in_flight: set = set()
_removal_drives_lock = threading.Lock()


def _removal_thread_cleanup():
    for t in list(_removal_background_threads):
        t.join(timeout=30)


atexit.register(_removal_thread_cleanup)


def _dispatch_removal_drive(board_slug, project_id, operation_key):
    """Hand the drive to its own tracked thread and return immediately.

    The same thread under a running event loop or not. The drive used to go
    to ``loop.run_in_executor(None, ...)`` when one was running — the loop's
    DEFAULT executor, the bounded pool the API server hands every blocking
    agent run to for that run's whole length — so an accepted removal
    could wait behind those runs instead of driving. That coupling was a
    real defect in its own right and is fixed here; it was NOT the cause of
    the previously reported stall, which was a §6.7 sweep refusal (see
    test_removal_resume_stalls_on_indeterminate_sweep_then_recovers in
    tests/gateway/test_api_server_removal_resume_on_start.py) unrelated to
    this thread pool.
    """
    key = (project_id, operation_key)
    with _removal_drives_lock:
        if key in _removal_drives_in_flight:
            return
        _removal_drives_in_flight.add(key)

    def _wrapped():
        try:
            _removal_drive_and_record(project_id, board_slug, operation_key)
        finally:
            _removal_background_threads.discard(t)
            with _removal_drives_lock:
                _removal_drives_in_flight.discard(key)

    # daemon=True prevents blocking interpreter shutdown indefinitely (CPython
    # joins non-daemon threads in threading._shutdown BEFORE atexit handlers
    # run); the already-registered atexit join gives in-flight drives a bounded
    # 30s grace period without wedging process exit.
    t = threading.Thread(target=_wrapped, daemon=True)
    _removal_background_threads.add(t)
    t.start()


def resume_removal_operations():
    """Re-dispatch drives for non-terminal removal operations.

    Called at process startup to resume operations that were interrupted,
    and by the gateway housekeeping tick: a drive refused while the board
    is still quiescing (a reservation held by in-flight work) records the
    refusal and returns, so the operation must be driven again once the
    reservation ends or its recorded deadline passes. A drive already
    running for an operation is never doubled (see _dispatch_removal_drive).
    Must NOT be called from a status read path.
    """
    try:
        pconn = projects_db.connect()
    except Exception:
        return
    try:
        rows = projects_db.list_resumable_removal_operations(pconn)
    except Exception:
        pconn.close()
        return
    pconn.close()
    for row in rows:
        board_slug = row["board_slug"]
        project_id = row["project_id"]
        operation_key = row["idempotency_key"]
        if board_slug:
            _dispatch_removal_drive(board_slug, project_id, operation_key)


def _resume_restored_gate(board_slug):
    """Open the in-board gate of a board restored from a retained copy.

    restore_retained_board leaves the restored store FROZEN at its new epoch,
    usable only after resume_restored_board (the kernel's own permanent
    continuation does restore then resume). The owner's Resume is that resume,
    and a removal started on a restored board must open the gate first or the
    fence can never close ("gate is frozen, cannot close"). A gate that is not
    frozen is left alone; a frozen gate that cannot be opened refuses the
    owner action with the generic safe sentence and leaves the project as it
    was.
    """
    if not board_slug:
        return
    try:
        reading = kanban_db._read_gate_instant(board_slug)
    except Exception:
        return
    if (
        reading.status is not kanban_db.DurableReadStatus.OK
        or reading.gate is not kanban_db.InBoardGate.FROZEN
    ):
        return
    resumed = kanban_db.resume_restored_board(board_slug)
    if not resumed.success:
        raise OwnerWorkspaceError("internal", _REMOVAL_SAFE_ERRORS["internal"])


def _removal_start(pconn, ctx, project, idempotency_key, operation, digest, existing_op):
    if existing_op is not None:
        state = _project_removal_state(pconn, project.id, project.board_slug)
        return {
            "ok": True, "action": "start", "project_slug": project.slug,
            "removal_state": state, "joined": True,
        }

    state, row, token = _acquire_or_replay(
        pconn, ctx, idempotency_key, operation, digest,
    )
    if state == "terminal":
        return json.loads(row["result_json"])

    _update_progress(
        pconn, ctx, idempotency_key, token,
        project_id=project.id, board_slug=project.board_slug,
    )

    approval = _confirm(
        ctx, operation=operation, digest=digest,
        description=f"Remove Project {owner_project_name(project.name)!r}",
    )
    if not approval.get("approved"):
        result = {
            "ok": False, "error": "confirmation_denied",
            "reason": approval.get("reason"),
        }
        _finalize_receipt(
            pconn, ctx, idempotency_key, token, status="denied", result=result,
        )
        return result

    # A board restored from a retained copy is still frozen until resumed;
    # a removal of it must open the gate before the intent, or its fence
    # can never close.
    _resume_restored_gate(project.board_slug)
    mode = kanban_db.RemovalMode.REVERSIBLE
    intent = kanban_db.record_removal_intent(project.board_slug, mode=mode)
    if not intent.success:
        result = {
            "ok": False, "error": "removal_refused",
            "reason": _REMOVAL_SAFE_ERRORS["start_refused"],
        }
        _finalize_receipt(
            pconn, ctx, idempotency_key, token, status="committed", result=result,
        )
        return result

    intent_epoch = intent.record.epoch if intent.record else 0
    consequences = _removal_consequences_document(
        owner_project_name(project.name), project.board_slug,
        intent_epoch, retained=(mode == kanban_db.RemovalMode.REVERSIBLE),
    )
    projects_db.record_removal_operation(
        pconn, project_id=project.id, idempotency_key=idempotency_key,
        action="start", phase="accepted", mode=mode.value,
        accepted_mode=mode.value,
        board_slug=project.board_slug, removal_id=intent.removal_id,
        consequences_digest=consequences["digest"],
        epoch=intent_epoch,
    )

    _dispatch_removal_drive(project.board_slug, project.id, idempotency_key)

    removal_st = _project_removal_state(pconn, project.id, project.board_slug)
    result = {
        "ok": True, "action": "start", "project_slug": project.slug,
        "removal_state": removal_st,
    }
    _finalize_receipt(
        pconn, ctx, idempotency_key, token, status="committed", result=result,
    )
    return result


def _withdraw_retained_copy_if_discarded(board_slug, removal_id):
    """Withdraw the retained-copy handle when the copy is gone from disk.

    Returns a dict of updates to apply: clears retained_copy_id only when
    the copy has been discarded. If the copy is still present (e.g., a
    pre-discard refusal), keeps the handle so the Restore offer remains valid.
    Probe errors default to keeping the handle (fail safe toward not
    destroying a real Restore offer).
    """
    retained_path = kanban_db.reversible_retained_path(board_slug, removal_id)
    try:
        copy_exists = retained_path.exists()
    except OSError:
        # Cannot prove the copy is gone; keep the handle (fail safe).
        return {}
    if copy_exists:
        # Copy still present: keep the handle, the Restore is honourable.
        return {}
    # Copy is gone: withdraw the handle.
    return {"retained_copy_id": None}


def _removal_confirm_permanent(
    pconn, ctx, project, idempotency_key, operation, digest,
    existing_op, consequences_digest,
):
    if existing_op is None:
        raise OwnerWorkspaceError(
            "invalid_argument", "no removal in progress to confirm",
        )
    expected = existing_op["consequences_digest"]
    if not expected or consequences_digest != expected:
        raise OwnerWorkspaceError(
            "digest_mismatch", _REMOVAL_SAFE_ERRORS["digest_mismatch"],
        )
    state, row, token = _acquire_or_replay(
        pconn, ctx, idempotency_key, operation, digest,
    )
    if state == "terminal":
        return json.loads(row["result_json"])

    _update_progress(
        pconn, ctx, idempotency_key, token,
        project_id=project.id, board_slug=project.board_slug,
    )

    approval = _confirm(
        ctx, operation=operation, digest=digest,
        description=(
            f"Permanently delete Project {owner_project_name(project.name)!r}: "
            "this makes the removal irreversible and the retained copy will "
            "not be kept"
        ),
    )
    if not approval.get("approved"):
        result = {
            "ok": False, "error": "confirmation_denied",
            "reason": approval.get("reason"),
        }
        _finalize_receipt(
            pconn, ctx, idempotency_key, token, status="denied", result=result,
        )
        return result

    op_key = existing_op["idempotency_key"]
    try:
        # The contract offers confirm_permanent on a COMPLETED recoverable
        # operation too, and the kernel can only run a permanent removal
        # over a live board. Continue from the archived state FIRST, so the
        # permanence statement below is the one the removal will run under.
        # A refusal here is turned into the standard owner-safe refusal by
        # this block's own except handler.
        continued = kanban_db.continue_archived_removal_as_permanent(
            project.board_slug,
        )
        if not continued.success:
            raise OwnerWorkspaceError(
                "removal_refused", _REMOVAL_SAFE_ERRORS["driver_failed"],
            )
        disclosure = kanban_db.permanent_removal_disclosure(project.board_slug)
        confirmation_result = kanban_db.confirm_permanent_removal(
            project.board_slug,
            response=disclosure.required_response,
            confirmed_by="owner_project_removal",
            shown_digest=disclosure.statement_digest,
            disclosure=disclosure,
        )
        if not confirmation_result.confirmed:
            retained_updates = _withdraw_retained_copy_if_discarded(
                project.board_slug, existing_op["removal_id"],
            )
            projects_db.update_removal_operation(
                pconn, project.id, op_key,
                last_error=_REMOVAL_SAFE_ERRORS["permanent_not_confirmed"],
                **retained_updates,
            )
            result = {
                "ok": False, "action": "confirm_permanent",
                "project_slug": project.slug,
                "reason": _REMOVAL_SAFE_ERRORS["permanent_not_confirmed"],
            }
            _finalize_receipt(
                pconn, ctx, idempotency_key, token, status="committed",
                result=result,
            )
            return result
        fenced = kanban_db.remove_board_fenced(
            project.board_slug,
            mode=kanban_db.RemovalMode.PERMANENT,
            permanent_confirmation=confirmation_result.confirmation,
        )
        if not fenced.success:
            retained_updates = _withdraw_retained_copy_if_discarded(
                project.board_slug, existing_op["removal_id"],
            )
            projects_db.update_removal_operation(
                pconn, project.id, op_key,
                last_error=_REMOVAL_SAFE_ERRORS["driver_failed"],
                **retained_updates,
            )
            result = {
                "ok": False, "action": "confirm_permanent",
                "project_slug": project.slug,
                "reason": _REMOVAL_SAFE_ERRORS["driver_failed"],
            }
            _finalize_receipt(
                pconn, ctx, idempotency_key, token, status="committed",
                result=result,
            )
            return result
        projects_db.update_removal_operation(
            pconn, project.id, op_key, mode="permanent",
            retained_copy_id=None,
        )
    except Exception:
        retained_updates = _withdraw_retained_copy_if_discarded(
            project.board_slug, existing_op["removal_id"],
        )
        projects_db.update_removal_operation(
            pconn, project.id, op_key,
            last_error=_REMOVAL_SAFE_ERRORS["driver_failed"],
            **retained_updates,
        )
        result = {
            "ok": False, "action": "confirm_permanent",
            "project_slug": project.slug,
            "reason": _REMOVAL_SAFE_ERRORS["driver_failed"],
        }
        _finalize_receipt(
            pconn, ctx, idempotency_key, token, status="committed",
            result=result,
        )
        return result

    removal_st = _project_removal_state(pconn, project.id, project.board_slug)
    result = {
        "ok": True, "action": "confirm_permanent", "project_slug": project.slug,
        "removal_state": removal_st,
    }
    _finalize_receipt(
        pconn, ctx, idempotency_key, token, status="committed", result=result,
    )
    return result


def _removal_cancel(pconn, ctx, project, idempotency_key, operation, digest, existing_op):
    if existing_op is None:
        raise OwnerWorkspaceError("invalid_argument", "no removal in progress to cancel")
    applied_or_later = {"applied", "swept", "done"}
    if existing_op["phase"] in applied_or_later:
        raise OwnerWorkspaceError(
            "cancel_refused", _REMOVAL_SAFE_ERRORS["cancel_refused"],
        )
    state, row, token = _acquire_or_replay(
        pconn, ctx, idempotency_key, operation, digest,
    )
    if state == "terminal":
        return json.loads(row["result_json"])

    _update_progress(
        pconn, ctx, idempotency_key, token,
        project_id=project.id, board_slug=project.board_slug,
    )

    if existing_op["removal_id"]:
        kanban_db.abandon_or_cancel_removal(
            project.board_slug, removal_id=existing_op["removal_id"], reason="cancel",
        )
    projects_db.update_removal_operation(
        pconn, project.id, existing_op["idempotency_key"],
        phase="cancelled", completed_at=int(time.time()),
    )
    removal_st = _project_removal_state(pconn, project.id, project.board_slug)
    result = {
        "ok": True, "action": "cancel", "project_slug": project.slug,
        "removal_state": removal_st,
    }
    _finalize_receipt(
        pconn, ctx, idempotency_key, token, status="committed", result=result,
    )
    return result


def _removal_restore(pconn, ctx, project, idempotency_key, operation, digest, existing_op):
    if existing_op is None:
        raise OwnerWorkspaceError("invalid_argument", "no removal to restore")
    if existing_op["mode"] != "reversible":
        raise OwnerWorkspaceError(
            "restore_no_copy", _REMOVAL_SAFE_ERRORS["restore_no_copy"],
        )
    if existing_op["phase"] != "done":
        raise OwnerWorkspaceError(
            "restore_no_copy", _REMOVAL_SAFE_ERRORS["restore_no_copy"],
        )
    if not existing_op["retained_copy_id"]:
        raise OwnerWorkspaceError(
            "restore_no_copy", _REMOVAL_SAFE_ERRORS["restore_no_copy"],
        )
    retained = kanban_db.reversible_retained_path(
        project.board_slug, existing_op["removal_id"],
    )
    manifest, _manifest_reason = kanban_db.retained_set_manifest(retained)
    valid, _valid_reason, _valid_detail = kanban_db.validate_retained_set(
        retained, manifest,
    )
    if not valid:
        raise OwnerWorkspaceError(
            "restore_no_copy", _REMOVAL_SAFE_ERRORS["restore_no_copy"],
        )
    state, row, token = _acquire_or_replay(
        pconn, ctx, idempotency_key, operation, digest,
    )
    if state == "terminal":
        return json.loads(row["result_json"])

    _update_progress(
        pconn, ctx, idempotency_key, token,
        project_id=project.id, board_slug=project.board_slug,
    )

    restore_result = kanban_db.restore_retained_board(
        project.board_slug, removal_id=existing_op["removal_id"],
    )
    if not restore_result.success:
        raise OwnerWorkspaceError(
            "restore_failed", _REMOVAL_SAFE_ERRORS["restore_failed"],
        )
    projects_db.update_removal_operation(
        pconn, project.id, existing_op["idempotency_key"],
        phase="restored", completed_at=int(time.time()),
    )
    removal_st = _project_removal_state(pconn, project.id, project.board_slug)
    result = {
        "ok": True, "action": "restore", "project_slug": project.slug,
        "removal_state": removal_st,
    }
    _finalize_receipt(
        pconn, ctx, idempotency_key, token, status="committed", result=result,
    )
    return result
