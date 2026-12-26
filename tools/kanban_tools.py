"""Kanban tools — structured tool-call surface for worker + orchestrator agents.

These tools are registered into the model's schema when the agent is
running under the dispatcher (env var ``HERMES_KANBAN_TASK`` set) or when
the active profile explicitly enables the ``kanban`` toolset for
orchestrator work. A normal ``hermes chat`` session still sees **zero**
kanban tools in its schema unless configured.

Why tools instead of just shelling out to ``hermes kanban``?

1. **Backend portability.** A worker whose terminal tool points at Docker
   / Modal / Singularity / SSH would run ``hermes kanban complete …``
   inside the container, where ``hermes`` isn't installed and the DB
   isn't mounted. Tools run in the agent's Python process, so they
   always reach ``~/.hermes/kanban.db`` regardless of terminal backend.

2. **No shell-quoting footguns.** Passing ``--metadata '{"x": [...]}'``
   through shlex+argparse is fragile. Structured tool args skip it.

3. **Better errors.** Tool-call failures return structured JSON the
   model can reason about, not stderr strings it has to parse.

Humans continue to use the CLI (``hermes kanban …``), the dashboard
(``hermes dashboard``), and the slash command (``/kanban …``) — all
three bypass the agent entirely. The tools are for dispatcher-spawned
worker handoffs and for configured orchestrator profiles that route work
through the board.
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
import sqlite3
import time
from collections import Counter
from contextlib import closing
from typing import Any, Optional

from agent.redact import redact_sensitive_text
from agent.tool_dispatch_helpers import _maybe_wrap_untrusted, _neutralize_delimiters
from hermes_cli.goals import judge_goal
from tools.kanban_record_window import build_record_text
from tools.kanban_run_ending import ends_run
from tools.registry import registry, tool_error
from hermes_cli.config import cfg_get, load_config

logger = logging.getLogger(__name__)

_OWNER_TEXT_ATTACHMENT_SUFFIXES = {
    ".csv",
    ".htm",
    ".html",
    ".json",
    ".markdown",
    ".md",
    ".rst",
    ".toml",
    ".tsv",
    ".txt",
    ".xml",
    ".yaml",
    ".yml",
}
_OWNER_TEXT_ATTACHMENT_TYPES = {
    "application/json",
    "application/toml",
    "application/x-yaml",
    "application/xml",
    "application/yaml",
}
_OWNER_INTERNAL_REFERENCE_PATTERNS = (
    re.compile(r"\b(?:t_[0-9a-f]{8}|run_[0-9a-f]{8,})\b", re.IGNORECASE),
    re.compile(r"(?:/home/deploy(?:/|\b)|/workspace(?:/|\b)|HERMES_KANBAN_TASK)", re.IGNORECASE),
    re.compile(r"\b[0-9a-f]{40}\b", re.IGNORECASE),
    re.compile(
        r"\braphael-(?:designer|executor|planner|steward|verifier|worker)\b",
        re.IGNORECASE,
    ),
)


# ---------------------------------------------------------------------------
# Gating
# ---------------------------------------------------------------------------

KANBAN_LIST_DEFAULT_LIMIT = 50
KANBAN_LIST_MAX_LIMIT = 200


def _profile_has_kanban_toolset() -> bool:
    # Uses load_config() which has mtime-based caching, so this adds
    # negligible overhead. The check_fn results are further TTL-cached
    # (~30s) by the tool registry.
    try:
        from hermes_cli.config import load_config
        cfg = load_config()
        toolsets = cfg.get("toolsets", [])
        return "kanban" in toolsets
    except Exception:
        return False


def _is_delegated_child_context() -> bool:
    try:
        from agent.delegation_context import is_delegated_child_context

        return is_delegated_child_context()
    except Exception:
        return False


def _is_dispatcher_owned_worker() -> bool:
    """False for delegate_task children AND for cron jobs fired in-process from
    a worker — i.e. whenever HERMES_KANBAN_* is present but not ours."""
    try:
        from agent.delegation_context import is_dispatcher_owned_worker_context

        return is_dispatcher_owned_worker_context()
    except Exception:
        return True


def _is_delegated_child_process_context() -> bool:
    """True for a delegate_task child's own in-process context AND for its
    spawned subprocess.

    ``_is_delegated_child_context`` only sees the in-process ContextVar,
    which a delegate_task child's own subprocess does not inherit -- that
    subprocess instead carries the ``HERMES_DELEGATED_CHILD_CONTEXT=1`` env
    marker that :func:`agent.delegation_context.scrub_kanban_env` sets so the
    denial survives an exec. Gates that must refuse a delegated child
    regardless of process shape use this instead. Fails closed (True) on any
    import/lookup error, since callers treat True as "refuse".
    """
    try:
        from agent.delegation_context import is_delegated_child_process_context

        return is_delegated_child_process_context()
    except Exception:
        return True


def _review_task_refusal(tool_name: str) -> Optional[str]:
    """Operator rule S1 refusal. Reads the worker's own task read-only: a refusal never writes."""
    from hermes_cli import kanban_db as kb
    tid = os.environ.get("HERMES_KANBAN_TASK")
    if tid and tool_name not in kb.REVIEW_TASK_TOOLS and (path := kb.kanban_db_path()).exists():
        with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as conn:
            row = conn.execute("SELECT created_by FROM tasks WHERE id = ?", (tid,)).fetchone()
        if row and row[0] == kb.REVIEW_TASK_CREATOR:
            return tool_error(f"{tool_name} refused: a review or portfolio task may call only "
                              f"{' and '.join(kb.REVIEW_TASK_TOOLS)} (operator rule S1)")
    return None


def _reject_delegated_child_mutation(tool_name: str) -> Optional[str]:
    """Deny Kanban mutations from delegate_task children.

    A delegate_task child runs in the same process as its parent, so stale or
    inherited HERMES_KANBAN_* env vars are not proof of dispatcher ownership.
    The child may summarize findings to its parent, but it must not complete,
    block, heartbeat, comment, create, link, or unblock board tasks directly.
    """
    if not _is_delegated_child_context():
        return _review_task_refusal(tool_name)
    return tool_error(
        f"{tool_name} refused: delegate_task child agents are not Kanban "
        "run owners. Return findings to the parent agent; the dispatcher "
        "worker or an explicitly configured Kanban orchestrator must perform "
        "board mutations."
    )


def _check_kanban_mode() -> bool:
    """Task-lifecycle tools are available when:

    1. ``HERMES_KANBAN_TASK`` is set (dispatcher-spawned worker), OR
    2. The current profile has ``kanban`` in its toolsets config
       (orchestrator profiles like techlead that route work via Kanban).

    Humans running ``hermes chat`` without the kanban toolset see zero
    kanban tools. Workers spawned by the kanban dispatcher (gateway-
    embedded by default) and orchestrator profiles with the kanban
    toolset enabled see the Kanban lifecycle tool surface.
    """
    if _is_delegated_child_context():
        return False
    if os.environ.get("HERMES_KANBAN_TASK") and _is_dispatcher_owned_worker():
        return True
    return _profile_has_kanban_toolset()


def _check_kanban_orchestrator_mode() -> bool:
    """Board-routing tools (kanban_list, kanban_unblock) are intentionally
    hidden from task workers.

    Dispatcher-spawned workers should close their own task via the
    lifecycle tools (complete/block/heartbeat), not enumerate or unblock
    board state. Profiles that explicitly opt into the kanban toolset
    and are NOT scoped to a single task are the orchestrator surface.
    """
    if _is_delegated_child_context():
        return False
    if os.environ.get("HERMES_KANBAN_TASK") and _is_dispatcher_owned_worker():
        return False
    return _profile_has_kanban_toolset()


def _check_kanban_recommend_mode() -> bool:
    """``kanban_recommend`` is dispatcher-owned-*worker*-only (ITEM31BH).

    Narrower than ``_check_kanban_mode``: a configured orchestrator profile is
    not enough. The tool derives its entire scope (project, target profile,
    provenance) from the dispatcher's trusted ``HERMES_KANBAN_TASK``, so a
    context without one has nothing trustworthy to derive from. Ordinary chat,
    orchestrator profiles, delegate_task children, cron jobs fired in-process
    from a worker, and non-Kanban sessions all see zero ``kanban_recommend``
    in their schema. ``_require_recommendation_worker`` repeats every one of
    these checks at call time in case a registration is stale.
    """
    if _is_delegated_child_context():
        return False
    if not _is_dispatcher_owned_worker():
        return False
    return bool(os.environ.get("HERMES_KANBAN_TASK"))


def _check_kanban_review_findings_mode() -> bool:
    """``kanban_review_findings`` is listed only for the run the kernel claimed
    from the review lane.

    Narrower than ``_check_kanban_mode``: an ordinary worker run, a profile
    with the ``kanban`` toolset, a delegate_task child and a cron job fired
    in-process from a worker never see the tool, because no call from them
    could succeed. This only shapes the schema; ``_handle_review_findings``
    repeats every admission check at call time. Any error hides the tool.
    """
    task_id = os.environ.get("HERMES_KANBAN_TASK") or ""
    run_id, refusal = _active_reviewer_run_id(task_id)
    if refusal is not None:
        return False
    try:
        from hermes_cli import kanban_db as kb

        with kb.connect_closing(board=os.environ.get("HERMES_KANBAN_BOARD")) as conn:
            return kb.run_claimed_from_review(conn, task_id, run_id)
    except Exception:
        return False


# ---------------------------------------------------------------------------
# kanban_status_report gating
# ---------------------------------------------------------------------------

#: Count bound for the cross-project status report. Reuses the shape
#: ``kanban_list`` already contracts (default 50, hard cap 200) so a report
#: spanning every board can never become a way to dump a whole fleet in one
#: call.
KANBAN_STATUS_REPORT_DEFAULT_LIMIT = KANBAN_LIST_DEFAULT_LIMIT
KANBAN_STATUS_REPORT_MAX_LIMIT = KANBAN_LIST_MAX_LIMIT

#: Board bound: how many boards one call may open. A larger fleet degrades to
#: "truncated, ask again" instead of an unbounded walk. The maximum reuses the
#: one hard cap already set for this tool rather than inventing a second
#: number.
KANBAN_STATUS_REPORT_DEFAULT_BOARD_LIMIT = 20
KANBAN_STATUS_REPORT_MAX_BOARD_LIMIT = KANBAN_LIST_MAX_LIMIT

#: Config path of the allow-list naming the profiles that may use
#: ``kanban_status_report``. It DEFAULTS TO EMPTY: at release no profile is
#: enabled, the tool is in nobody's schema, and there is no bypass. The owner
#: fills this in afterwards; nothing here seeds it.
KANBAN_STATUS_REPORT_ALLOWLIST_KEYS = ("kanban", "status_report_profiles")

#: Owner-facing headings for the two facts a card can fail to carry. Disclosed
#: under these, never omitted and never guessed at.
KANBAN_STATUS_REPORT_NO_PROJECT = "Not attributable"
KANBAN_STATUS_REPORT_NO_REASON = "Reason not recorded"


def _status_report_allowlist() -> tuple:
    """Profiles the owner has explicitly enabled, normalized.

    Read live through the ordinary config loader under one new key. An
    absent key, a non-list value, and an unreadable config all mean the same
    thing: the empty tuple, i.e. nobody is enabled. Failing closed here is
    what makes "defaults to empty" true in every degraded case, not only in
    the happy one.
    """
    try:
        raw = cfg_get(load_config(), *KANBAN_STATUS_REPORT_ALLOWLIST_KEYS, default=[])
    except Exception:
        return ()
    if not isinstance(raw, (list, tuple)):
        return ()
    from hermes_cli.profiles import normalize_profile_name

    names = []
    for entry in raw:
        if not isinstance(entry, str) or not entry.strip():
            continue
        try:
            names.append(normalize_profile_name(entry))
        except ValueError:
            continue
    return tuple(names)


def _profile_in_status_report_allowlist() -> bool:
    """True only when the ACTIVE profile is named in that allow-list.

    An empty allow-list can never match, so the release default (empty) hides
    the tool from every profile including the ones that carry the rest of the
    kanban surface.
    """
    allowed = _status_report_allowlist()
    if not allowed:
        return False
    try:
        from hermes_cli.profiles import (
            get_active_profile_name,
            normalize_profile_name,
        )

        return normalize_profile_name(get_active_profile_name()) in allowed
    except Exception:
        return False


def _check_kanban_status_report_mode() -> bool:
    """``kanban_status_report`` is allow-list-only, narrower than every other
    gate in this module.

    The allow-list is the SOLE authority now, not a layer on top of
    :func:`_check_kanban_orchestrator_mode`: a delegated child is excluded,
    and every other execution context -- including a dispatcher-spawned
    single-task worker, which the orchestrator gate unconditionally
    excludes -- is admitted purely by allow-list membership. There is no
    remaining kanban-toolset or dispatcher-worker requirement. That list is
    empty at release, so this returns False for everybody until the owner
    fills it in. Reporting/planning boundaries are the intended members; no
    name is hardcoded here.
    """
    if _is_delegated_child_process_context():
        return False
    return _profile_in_status_report_allowlist()


def _require_status_report_profile(tool_name: str) -> Optional[str]:
    """Runtime half of the allow-list gate.

    ``_check_kanban_status_report_mode`` keeps the tool out of every
    unauthorized schema, but a stale registration or a cached check_fn result
    could still route a call here. Repeat the allow-list and delegated-child
    checks -- this no longer repeats an orchestrator-tool check, since the
    allow-list is now the sole authority -- so an unauthorized context fails
    closed with a structured refusal and zero reads of another project's
    board.
    """
    if _is_delegated_child_process_context():
        return tool_error(
            f"{tool_name} refused: delegate_task child agents are not Kanban "
            "run owners. Return findings to the parent agent."
        )
    if not _profile_in_status_report_allowlist():
        return tool_error(
            f"{tool_name} refused: this profile is not in the "
            f"{'.'.join(KANBAN_STATUS_REPORT_ALLOWLIST_KEYS)} allow-list. The "
            "allow-list is empty by default; the owner names the reporting "
            "and planning boundaries in configuration before this tool can "
            "be used."
        )
    return None

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _default_task_id(arg: Optional[str]) -> Optional[str]:
    """Resolve ``task_id`` arg or fall back to the env var the dispatcher set."""
    if arg:
        return arg
    if _is_delegated_child_context():
        return None
    if not _is_dispatcher_owned_worker():
        # A cron job fired in-process from a worker must never inherit the
        # worker's task id as an implicit default.
        return None
    env_tid = os.environ.get("HERMES_KANBAN_TASK")
    return env_tid or None


def _worker_session_id(task_id: str) -> Optional[str]:
    """Return this process's own session id when it IS task_id's worker.

    The worker mints its session id after it starts, so the dispatcher
    cannot supply the link at spawn time; the heartbeat is the earliest
    kernel-owned moment at which it is knowable. Scoped by env task id so
    no process can offer a session for a task it is not running.
    """
    if os.environ.get("HERMES_KANBAN_TASK") != task_id:
        return None
    session_id = (os.environ.get("HERMES_SESSION_ID") or "").strip()
    return session_id or None


def _worker_run_id(task_id: str) -> Optional[int]:
    """Return this worker's dispatcher run id when it is scoped to task_id."""
    if os.environ.get("HERMES_KANBAN_TASK") != task_id:
        return None
    raw = os.environ.get("HERMES_KANBAN_RUN_ID")
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


_RUNTIME_RECEIPT_VALUE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")


def _runtime_receipt_value(value: Any) -> Optional[str]:
    """Return one bounded, non-secret runtime identity value."""
    if not isinstance(value, str):
        return None
    clean = value.strip()
    if not _RUNTIME_RECEIPT_VALUE.fullmatch(clean):
        return None
    return clean


def _runtime_receipt_cost(route: dict) -> dict:
    """Project one bounded cost fact from trusted per-route accounting."""
    native_status = _runtime_receipt_value(route.get("cost_status")) or "unknown"
    native_status = native_status.lower()
    if native_status not in {"actual", "estimated", "included"}:
        return {"state": "unknown", "scope": "dominant-main-route"}

    raw_amount = (
        route.get("actual_cost_usd")
        if native_status == "actual"
        else route.get("estimated_cost_usd")
    )
    try:
        amount = float(raw_amount)
    except (TypeError, ValueError):
        return {"state": "unknown", "scope": "dominant-main-route"}
    if not math.isfinite(amount) or amount < 0 or amount > 1_000_000:
        return {"state": "unknown", "scope": "dominant-main-route"}

    source = _runtime_receipt_value(route.get("cost_source")) or "none"
    if native_status == "actual":
        owner_state = (
            "reported"
            if source in {"provider_cost_api", "provider_generation_api"}
            else "exact"
        )
    else:
        owner_state = native_status
    return {
        "state": owner_state,
        "currency": "USD",
        "amount": round(amount, 8),
        "source": source,
        "scope": "dominant-main-route",
    }


# Bounds for the capability object carried by every run receipt. Every list is
# capped on its own and carries its own truncation flag, so a capped list can
# never be read as a complete one.
_CAPABILITY_SCHEMA_VERSION = 1
_CAPABILITY_MAX_NAMES = 40
_CAPABILITY_MAX_ROWS = 4000
_CAPABILITY_MCP_PREFIX = "mcp__"
_CAPABILITY_SKILL_TOOLS = ("skill_view", "skill_manage")
# Underscore is deliberate and load-bearing: tool names (``kanban_complete``,
# ``skill_view``) and MCP server names carry it, unlike the route identity
# values matched by ``_RUNTIME_RECEIPT_VALUE``.
_CAPABILITY_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/_-]{0,79}$")


def _capability_name(value: Any) -> Optional[str]:
    """Return one bounded, non-secret capability name, or None."""
    if not isinstance(value, str):
        return None
    clean = value.strip()
    return clean if _CAPABILITY_NAME.fullmatch(clean) else None


def _capability_bounded(names) -> tuple[list, bool]:
    """Sort, de-duplicate and cap one capability list.

    Returns the bounded list and whether it was cut short, so the caller can
    record a per-list truncation flag beside it.
    """
    ordered = sorted(names)
    return ordered[:_CAPABILITY_MAX_NAMES], len(ordered) > _CAPABILITY_MAX_NAMES


def _capability_receipt(skills, tools, connections, *, source: str, complete: bool = True) -> dict:
    """Build the bounded capability object for one run.

    Each list carries its own truncation flag; the object-level flag is true
    when any list was capped or when the evidence itself was cut short.
    """
    skill_names, skills_truncated = _capability_bounded(skills)
    tool_names, tools_truncated = _capability_bounded(tools)
    server_names, connections_truncated = _capability_bounded(connections)
    return {
        "schema_version": _CAPABILITY_SCHEMA_VERSION,
        "skills": skill_names,
        "skills_truncated": skills_truncated,
        "tools": tool_names,
        "tools_truncated": tools_truncated,
        "connections": server_names,
        "connections_truncated": connections_truncated,
        "source": source,
        "truncated": (
            skills_truncated or tools_truncated or connections_truncated or not complete
        ),
    }


def _capability_skill_name(message: dict) -> Optional[str]:
    """The skill name this tool result's own handler reported serving, or None.

    Evidence, never assertion, and the same kind of evidence as the tools and
    connections lists beside it: the name is read from the result the handler
    wrote, never from the arguments the model typed into its own request. A
    request argument proves only what the model asked for, so any string it
    invents -- including a secret-shaped one -- would otherwise reach the
    owner-facing receipt labelled as this run's own accounting. Only a
    handler-reported success carries a name, so a failed, refused or merely
    staged call contributes nothing, and a handler that reports no name (a
    successful ``skill_manage`` write names none) is simply not listed: under
    an evidence-never-assertion contract silence beats a name nothing ran.
    """
    content = message.get("content")
    if not isinstance(content, str):
        return None
    try:
        reported = json.loads(content)
    except (TypeError, ValueError):
        return None
    if not isinstance(reported, dict) or not reported.get("success"):
        return None
    return _capability_name(reported.get("name"))


def _capability_from_session(db: Any, session_id: str) -> dict:
    """Derive the capability object from the run\u2019s own session log.

    Evidence, never assertion: tool names come from the transcript\u2019s own
    ``tool_name`` column, connections are the server halves of the
    ``mcp__<server>__<tool>`` convention, and skills are the ones the skill
    tools' own results reported serving. A read that fails records
    ``unavailable`` with empty lists rather than inventing one.

    The card\u2019s force-load list is deliberately not unioned in: the
    receipt is built for a run identified by its session, while the kernel
    books most endings from a process that is not that run\u2019s worker, so
    this process\u2019s environment names no card, or another card. A skill
    force-loaded but never called is therefore simply not reported: under
    an evidence-never-assertion contract, silence beats a list that is
    borrowed or short while flagged complete.
    """
    try:
        messages = db.get_messages(session_id, limit=_CAPABILITY_MAX_ROWS)
    except Exception:
        logger.debug("could not read session tool calls for run receipt", exc_info=True)
        return _capability_receipt((), (), (), source="unavailable", complete=False)
    tools, connections, skills = set(), set(), set()
    for message in messages:
        if not isinstance(message, dict):
            continue
        name = _capability_name(message.get("tool_name"))
        if not name:
            continue
        if name.startswith(_CAPABILITY_MCP_PREFIX):
            server = name[len(_CAPABILITY_MCP_PREFIX):].split("__", 1)[0]
            # Server names only (owner decision): the tool half can carry
            # call-specific detail the owner did not ask to record.
            if server:
                connections.add(server)
            continue
        if name in _CAPABILITY_SKILL_TOOLS and (skill := _capability_skill_name(message)):
            skills.add(skill)
        tools.add(name)
    return _capability_receipt(
        skills,
        tools,
        connections,
        source="session-tool-calls",
        complete=len(messages) < _CAPABILITY_MAX_ROWS,
    )


def _worker_runtime_receipt(
    session_id: str, *, profile: Optional[str] = None
) -> Optional[dict]:
    """Read the worker's actual persisted model route from its profile DB.

    ``profile`` names the profile whose session store holds ``session_id``.
    It defaults to this process's own profile, which is right for a worker
    stamping itself; the kernel passes the run row's recorded profile so an
    ending booked by another process still reads the right store.

    The receipt is derived from Hermes-owned session accounting rather than
    model-supplied handoff metadata.  It is observation-only and best-effort:
    a session-store outage must not turn a successful task handoff into a
    failed task transition.
    """
    profile = _runtime_receipt_value(
        profile or os.environ.get("HERMES_PROFILE") or "default"
    )
    if not profile:
        return None
    try:
        from hermes_cli.profiles import get_profile_dir
        from hermes_state import SessionDB

        db_path = get_profile_dir(profile) / "state.db"
        if not db_path.is_file():
            return None
        with SessionDB(db_path=db_path, read_only=True) as db:
            session = db.get_session(session_id)
            if not session:
                return None
            dominant = db.get_dominant_session_model_route(session_id) or {}
            capability = _capability_from_session(db, session_id)
    except Exception:
        logger.warning(
            "could not read trusted runtime receipt for worker session",
            exc_info=True,
        )
        return None

    model = _runtime_receipt_value(dominant.get("model") or session.get("model"))
    provider = _runtime_receipt_value(
        dominant.get("billing_provider") or session.get("billing_provider")
    )
    model_config = session.get("model_config")
    if isinstance(model_config, str):
        try:
            model_config = json.loads(model_config)
        except (TypeError, ValueError):
            model_config = {}
    reasoning = None
    if isinstance(model_config, dict):
        reasoning_config = model_config.get("reasoning_config")
        if isinstance(reasoning_config, dict):
            reasoning = _runtime_receipt_value(reasoning_config.get("effort"))

    if not model or not provider:
        return None
    return {
        # 3: adds the bounded ``capability`` object below. The owner-facing
        # reader accepts 2 and 3 so historical receipts stay readable.
        "schema_version": 3,
        "engine": "hermes",
        "profile": profile,
        "provider": provider,
        "model": model,
        "reasoning_effort": reasoning or "provider-default",
        "route_evidence": (
            "dominant-session-usage" if dominant else "session-row"
        ),
        "cost": _runtime_receipt_cost(dominant),
        "capability": capability,
    }


def _stamp_worker_session_metadata(
    task_id: str, metadata: Optional[dict]
) -> Optional[dict]:
    """Add trusted session and actual runtime metadata for this worker."""
    if os.environ.get("HERMES_KANBAN_TASK") != task_id:
        return metadata
    session_id = os.environ.get("HERMES_SESSION_ID")
    if not session_id:
        return metadata
    stamped = dict(metadata or {})
    stamped["worker_session_id"] = session_id
    # Never preserve a model-supplied claim under the trusted receipt key.
    stamped.pop("runtime_receipt", None)
    receipt = _worker_runtime_receipt(session_id)
    if receipt is not None:
        stamped["runtime_receipt"] = receipt
    return stamped


def _enforce_worker_task_ownership(tid: str) -> Optional[str]:
    """Reject worker-driven destructive calls on foreign task IDs.

    A process spawned by the dispatcher has ``HERMES_KANBAN_TASK`` set
    to its own task id. Tools like ``kanban_complete`` / ``kanban_block``
    / ``kanban_heartbeat`` mutate run-lifecycle state, so a buggy or
    prompt-injected worker that passed an explicit ``task_id`` for some
    other task could corrupt sibling or cross-tenant runs (see #19534).

    Orchestrator profiles (kanban toolset enabled but **no**
    ``HERMES_KANBAN_TASK`` in env) aren't subject to this check — their
    job is routing, and they sometimes legitimately close out child
    tasks or reopen blocked ones. Workers are narrowly scoped to their
    one task.

    Returns ``None`` when the call is allowed, or a tool-error string
    when it must be rejected. Callers should ``return`` the error
    verbatim.
    """
    env_tid = os.environ.get("HERMES_KANBAN_TASK")
    if not env_tid:
        # Orchestrator or CLI context — no task-scope restriction.
        return None
    if tid != env_tid:
        return tool_error(
            f"worker is scoped to task {env_tid}; refusing to mutate "
            f"{tid}. Use kanban_comment to hand off information to other "
            f"tasks, or kanban_create to spawn follow-up work."
        )
    return None


def _connect(board: Optional[str] = None, *, create: bool = False):
    """Import + connect lazily so the module imports cleanly in non-kanban
    contexts (e.g. test rigs that import every tool module).

    When ``board`` is provided it's forwarded to :func:`kb.connect`, which
    routes the connection to that board's sqlite file. ``None`` (the
    default) preserves the legacy resolution chain
    (``HERMES_KANBAN_DB`` → ``HERMES_KANBAN_BOARD`` env → current symlink
    → ``default``). Per-tool ``board`` lets a Telegram-side agent override
    the env-pinned active board without restarting Hermes.

    ``create`` is the first-run bootstrap, and it is opt-in per call site
    rather than the default. ``kb.connect`` opens an EXISTING store and
    never makes one, so a tool that merely LOOKS at a board — show, list,
    the auto-heartbeat and comment-poll bridges, every status transition —
    cannot bring back a board a removal took away, and keeps failing the
    way it does today when there is nothing to read. Only
    :func:`_handle_create`, whose whole contract is to bring new work into
    existence, passes ``create=True``: it is what a genuinely fresh
    ``HERMES_HOME`` hits first, and it is still refused (GA-2) for a board
    the register says is being or has been removed.
    """
    from hermes_cli import kanban_db as kb
    return kb, kb.connect(board=board, create=create)


def _board_of_connection(kb, conn) -> Optional[str]:
    """Slug of the board whose database ``conn`` opened, or ``None`` for a
    file outside the boards tree (a legacy ``HERMES_KANBAN_DB`` path).

    ``HERMES_KANBAN_DB`` wins over a ``board`` argument in ``kb.connect``, so
    the connection, not the argument, is the one authority on which board a
    task lands on. Owner-governed boards are always created inside the boards
    tree, so a foreign file is never governed.
    """
    db_file = os.path.realpath(conn.execute("PRAGMA database_list").fetchone()[2])
    if db_file == os.path.realpath(kb.kanban_home() / "kanban.db"):
        return kb.DEFAULT_BOARD
    parent = os.path.dirname(db_file)
    if os.path.basename(db_file) == "kanban.db" and os.path.dirname(parent) == os.path.realpath(kb.boards_root()):
        return os.path.basename(parent)
    return None


_GOAL_MODE_BLOCK_ALLOWED_KINDS = frozenset({"dependency", "needs_input"})


def _goal_judge_available() -> bool:
    """True when an auxiliary client is configured for the goal judge.

    ``judge_goal`` is fail-open at the source: when no auxiliary model can
    be reached it returns a ``"continue"`` verdict that is indistinguishable
    from a real "not done yet" judgment. The completion gate must not treat
    that as a rejection, or an unconfigured/degraded auxiliary model would
    wedge every ``goal_mode`` worker (it could never close its own task).

    So we probe availability first and only enforce the gate when a judge is
    actually reachable. This mirrors the same client lookup ``judge_goal``
    performs internally.
    """
    try:
        from agent.auxiliary_client import get_text_auxiliary_client
        client, model = get_text_auxiliary_client("goal_judge")
    except Exception:
        return False
    return client is not None and bool(model)


def _goal_mode_handoff_rejection(task, evidence: str) -> Optional[str]:
    """Return a rejection reason when a goal-mode terminal handoff is premature."""
    if not task or not task.goal_mode or not _goal_judge_available():
        return None
    verdict = "done"
    reason = ""
    try:
        verdict, reason, _, _, _ = judge_goal(
            goal=f"{task.title}\n\n{task.body or ''}".strip(),
            last_response=evidence.strip(),
        )
    except Exception as judge_exc:
        # Keep the existing fail-open semantics: an unavailable/broken
        # auxiliary judge must not permanently wedge goal-mode work.
        logger.warning(
            "goal judge check failed, allowing lifecycle handoff: %s",
            judge_exc,
            exc_info=True,
        )
    return reason if verdict != "done" else None


# ---------------------------------------------------------------------------
# Runtime-activity → board-heartbeat bridge (#31752)
# ---------------------------------------------------------------------------
# When the agent ticks ``_touch_activity`` during normal work (between
# tool calls, mid-stream chunks, etc.), we want the kanban board's
# ``last_heartbeat_at`` columns to reflect that liveness so the dispatcher
# watchdog (which reads ``tasks.last_heartbeat_at``, not the agent's
# in-process timestamp) doesn't reclaim an actively-running worker as
# stale. The model is not required to call the explicit ``kanban_heartbeat``
# tool for this to work — that tool stays available for workers that want
# to attach a note or pre-emptively extend a claim across a known-long op.
#
# Constraints:
#   - Best-effort: never raise. The agent loop must not care if the bridge
#     fails (board missing, DB locked, etc.).
#   - Rate-limited to one DB write per 60s per-process; runtime activity
#     can tick on every chunk/tool result and we don't need that resolution.
#   - No-op outside dispatcher-spawned worker context (no ``HERMES_KANBAN_TASK``).
#   - No durable note on these auto-heartbeats; that's reserved for the
#     explicit tool which carries a model-supplied note.

_AUTO_HEARTBEAT_MIN_INTERVAL_SECONDS = 60.0
_auto_heartbeat_last_attempt: float = 0.0


def heartbeat_current_worker_from_env() -> bool:
    """Best-effort: extend the kanban claim + bump board heartbeat for the
    current dispatcher-spawned worker, using identity from env vars.

    Returns True if a write was attempted (whether or not it succeeded);
    False if the call was skipped (not a kanban worker, rate-limited, or
    swallowed exception). The boolean is informational — callers should
    not branch on it.

    Identity comes from:
      * ``HERMES_KANBAN_TASK`` — task id (required; absence means no-op)
      * ``HERMES_KANBAN_RUN_ID`` — pins the run row so we don't heartbeat
        a stale run that may have already been reclaimed
      * ``HERMES_KANBAN_CLAIM_LOCK`` — claim lock for ``heartbeat_claim``;
        falls back to the default ``_claimer_id()`` for locally-driven
        workers that never went through the dispatcher path

    Rate-limited via the module-level ``_auto_heartbeat_last_attempt``
    timestamp (monotonic clock); not thread-safe in the strict sense, but
    the worst case is one extra DB write per race, which is harmless.
    """
    global _auto_heartbeat_last_attempt
    tid = os.environ.get("HERMES_KANBAN_TASK")
    if not tid:
        return False
    import time as _time
    now = _time.monotonic()
    if (now - _auto_heartbeat_last_attempt) < _AUTO_HEARTBEAT_MIN_INTERVAL_SECONDS:
        return False
    _auto_heartbeat_last_attempt = now
    try:
        kb, conn = _connect()
        try:
            claim_lock = os.environ.get("HERMES_KANBAN_CLAIM_LOCK")
            try:
                kb.heartbeat_claim(conn, tid, claimer=claim_lock)
            except Exception:
                logger.debug("auto-heartbeat: heartbeat_claim failed", exc_info=True)
            run_id_raw = os.environ.get("HERMES_KANBAN_RUN_ID")
            run_id: Optional[int]
            try:
                run_id = int(run_id_raw) if run_id_raw else None
            except (TypeError, ValueError):
                run_id = None
            try:
                kb.heartbeat_worker(
                    conn, tid, note=None, expected_run_id=run_id,
                    session_id=_worker_session_id(tid),
                )
            except Exception:
                logger.debug("auto-heartbeat: heartbeat_worker failed", exc_info=True)
        finally:
            try:
                conn.close()
            except Exception:
                pass
        return True
    except Exception:
        logger.debug("auto-heartbeat: bridge failed", exc_info=True)
        return False


# Live operator-note injection: poll the worker's task for new comments and
# fold them into the running agent via the OUT-OF-BAND steer channel, so a user
# can "talk to" a running kanban task without the block → comment → unblock
# dance (or a restart). Rate-limited on its own (tighter than the 60s heartbeat
# so notes land within a few seconds), watermarked per task id.
_COMMENT_POLL_MIN_INTERVAL_SECONDS = 6.0
_comment_poll_last_attempt: float = 0.0
# task_id -> highest comment id already seen (seeded on first poll so history
# already present in build_worker_context isn't re-injected).
_comment_watermark: dict[str, int] = {}


def inject_new_comments_from_env(agent: Any) -> bool:
    """Fold new operator comments on the current worker's task into ``agent``.

    Best-effort and self-gating: no-op unless this process is a kanban worker
    (``HERMES_KANBAN_TASK`` set) and ``agent`` exposes ``steer``. Returns True
    if a steer was injected, else False. Never raises into the agent loop.

    The first poll only *seeds* the watermark to the newest existing comment —
    those are already in the worker's context — so only comments added after
    the run started are injected. The worker's own authored comments (matched
    by ``HERMES_PROFILE``) are skipped to avoid echoing itself.
    """
    tid = os.environ.get("HERMES_KANBAN_TASK")
    if not tid or agent is None or not hasattr(agent, "steer"):
        return False
    global _comment_poll_last_attempt
    import time as _time
    now = _time.monotonic()
    if (now - _comment_poll_last_attempt) < _COMMENT_POLL_MIN_INTERVAL_SECONDS:
        return False
    _comment_poll_last_attempt = now

    seen = _comment_watermark.get(tid)
    try:
        kb, conn = _connect()
        try:
            rows = kb.list_comments_after(conn, tid, after_id=seen or 0)
        finally:
            try:
                conn.close()
            except Exception:
                pass
    except Exception:
        logger.debug("comment-inject: bridge failed", exc_info=True)
        return False

    if seen is None:
        # First poll for this task: seed past the existing thread, inject nothing.
        _comment_watermark[tid] = max((c.id for c in rows), default=0)
        return False
    if not rows:
        return False

    # Advance the watermark past everything we just read (including our own
    # notes) so nothing is re-injected next poll.
    _comment_watermark[tid] = max(c.id for c in rows)

    own = (os.environ.get("HERMES_PROFILE") or "").strip()
    fresh = [c for c in rows if (c.author or "").strip() != own and (c.body or "").strip()]
    if not fresh:
        return False

    lines = [f"- {c.author or 'operator'}: {c.body.strip()}" for c in fresh]
    note = (
        "New note"
        + ("s" if len(fresh) > 1 else "")
        + " on your kanban task from the operator (delivered mid-run). "
        + "Take it into account for the work you're doing right now:\n"
        + "\n".join(lines)
    )
    try:
        return bool(agent.steer(note))
    except Exception:
        logger.debug("comment-inject: steer failed", exc_info=True)
        return False


def _ok(**fields: Any) -> str:
    return json.dumps({"ok": True, **fields})


def _normalize_profile(value: Any) -> Optional[str]:
    """Normalize CLI-compatible assignee sentinels for the tool surface."""
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"none", "-", "null"}:
        return None
    return text


def _parse_bool_arg(args: dict, name: str, *, default: bool = False):
    value = args.get(name)
    if value is None:
        return default, None
    if isinstance(value, bool):
        return value, None
    text = str(value).strip().lower()
    if text in {"true", "1", "yes"}:
        return True, None
    if text in {"false", "0", "no"}:
        return False, None
    return default, f"{name} must be a boolean or 'true'/'false'"


def _require_orchestrator_tool(tool_name: str) -> Optional[str]:
    """Belt-and-suspenders runtime guard for orchestrator-only handlers.

    The check_fn (`_check_kanban_orchestrator_mode`) keeps these tools
    out of the worker schema entirely, but in case a stale registration
    or test harness routes a worker to one of them anyway, return a
    structured tool_error so the model gets a clear refusal instead of
    silently mutating board state from a worker context.
    """
    if os.environ.get("HERMES_KANBAN_TASK"):
        return tool_error(
            f"{tool_name} is orchestrator-only; dispatcher-spawned workers "
            "must use kanban_complete, kanban_block, kanban_heartbeat, or "
            "kanban_comment for their assigned task."
        )
    return None


def _require_recommendation_worker(tool_name: str) -> Optional[str]:
    """Runtime half of the ``kanban_recommend`` gate (ITEM31BH).

    ``_check_kanban_recommend_mode`` keeps the tool out of every non-worker
    schema, but a stale registration, a cached check_fn result, or a test rig
    could still route a call here. Repeat all three checks so an untrusted
    context fails closed with zero writes instead of publishing owner-facing
    advice under someone else's identity.
    """
    if _is_delegated_child_context():
        return tool_error(
            f"{tool_name} refused: delegate_task child agents are not Kanban "
            "run owners. Report the capability gap to the parent agent; only "
            "the dispatcher-spawned worker may publish a recommendation."
        )
    if not _is_dispatcher_owned_worker():
        return tool_error(
            f"{tool_name} refused: HERMES_KANBAN_* is present but not owned by "
            "this execution (e.g. a cron job fired in-process from a worker). "
            "Inherited task scope is not proof of ownership."
        )
    if not os.environ.get("HERMES_KANBAN_TASK"):
        return tool_error(
            f"{tool_name} refused: no dispatcher-assigned task in scope. This "
            "tool derives its project, target profile, and provenance from the "
            "current Kanban task and takes no scope arguments."
        )
    return None


def _task_summary_dict(kb, conn, task) -> dict[str, Any]:
    """Compact task shape for board-listing tools."""
    parents = kb.parent_ids(conn, task.id)
    children = kb.child_ids(conn, task.id)
    return {
        "id": task.id,
        "title": task.title,
        "assignee": task.assignee,
        "status": task.status,
        "priority": task.priority,
        "tenant": task.tenant,
        "workspace_kind": task.workspace_kind,
        "workspace_path": task.workspace_path,
        "branch_name": task.branch_name,
        "project_id": task.project_id,
        "owned_paths": task.owned_paths,
        "integrates_parent_heads": task.integrates_parent_heads,
        "base_commit": task.base_commit,
        "head_commit": task.head_commit,
        "created_by": task.created_by,
        "created_at": task.created_at,
        "started_at": task.started_at,
        "completed_at": task.completed_at,
        "current_run_id": task.current_run_id,
        "model_override": task.model_override,
        "provider_override": task.provider_override,
        "parents": parents,
        "children": children,
        "parent_count": len(parents),
        "child_count": len(children),
    }


# ---------------------------------------------------------------------------
# Handlers
# ---------------------------------------------------------------------------

def _handle_show(args: dict, **kw) -> str:
    """Read a task's full state: task row, parents, children, comments,
    runs (attempt history), and the last N events."""
    tid = _default_task_id(args.get("task_id"))
    if not tid:
        return tool_error(
            "task_id is required (or set HERMES_KANBAN_TASK in the env)"
        )
    board = args.get("board")
    if ("board" in args or tid != os.environ.get("HERMES_KANBAN_TASK")) and (
        refusal := _review_task_refusal("kanban_show of another task or board")
    ):
        return refusal
    try:
        kb, conn = _connect(board=board)
        try:
            task = kb.get_task(conn, tid)
            if task is None:
                return tool_error(f"task {tid} not found")
            return build_record_text(kb, conn, task, tid)
        finally:
            conn.close()
    except ValueError as e:
        # Invalid board slug surfaces as ValueError from _normalize_board_slug.
        return tool_error(f"kanban_show: {e}")
    except Exception as e:
        logger.exception("kanban_show failed")
        return tool_error(f"kanban_show: {e}")


def _handle_list(args: dict, **kw) -> str:
    """List task summaries with the same core filters as the CLI."""
    guard = _review_task_refusal("kanban_list") or _require_orchestrator_tool("kanban_list")
    if guard:
        return guard
    assignee = args.get("assignee")
    status = args.get("status")
    tenant = args.get("tenant")
    include_archived, bool_error = _parse_bool_arg(args, "include_archived")
    if bool_error:
        return tool_error(bool_error)
    limit = args.get("limit")
    if limit is None:
        limit = KANBAN_LIST_DEFAULT_LIMIT
    try:
        limit = int(limit)
    except (TypeError, ValueError):
        return tool_error("limit must be an integer")
    if limit < 1:
        return tool_error("limit must be >= 1")
    if limit > KANBAN_LIST_MAX_LIMIT:
        return tool_error(f"limit must be <= {KANBAN_LIST_MAX_LIMIT}")
    board = args.get("board")
    try:
        kb, conn = _connect(board=board)
        try:
            # Match CLI list: dependencies that cleared since the last
            # dispatcher tick should be visible to orchestrators immediately.
            promoted = kb.recompute_ready(conn)
            # Fetch one extra row so model-facing output can report that
            # a bounded listing was truncated without dumping the board.
            rows = kb.list_tasks(
                conn,
                assignee=assignee,
                status=status,
                tenant=tenant,
                include_archived=include_archived,
                limit=limit + 1,
            )
            truncated = len(rows) > limit
            tasks = rows[:limit]
            return json.dumps({
                "tasks": [_task_summary_dict(kb, conn, t) for t in tasks],
                "count": len(tasks),
                "limit": limit,
                "truncated": truncated,
                "next_limit": (
                    min(limit * 2, KANBAN_LIST_MAX_LIMIT)
                    if truncated and limit < KANBAN_LIST_MAX_LIMIT else None
                ),
                "promoted": promoted,
            })
        finally:
            conn.close()
    except ValueError as e:
        return tool_error(f"kanban_list: {e}")
    except Exception as e:
        logger.exception("kanban_list failed")
        return tool_error(f"kanban_list: {e}")



def _status_report_readonly_conn(kb, board: str):
    """Open one board's store through sqlite's read-only URI mode.

    This is the same ``mode=ro`` URI path the kernel's own read-only reader
    already uses for a caller that must never write. Taking it here means a
    bug in this tool cannot mutate a board by construction rather than by
    convention — sqlite itself refuses the write. It also means this tool
    never runs the ready-promotion side write that single-board listing
    performs: a cross-project report must not change the boards it reads.

    Returns ``None`` when the board has no store on disk or sqlite refuses
    to open it; the caller discloses that board instead of failing the whole
    report.

    The store is resolved from the slug alone, never through
    :func:`kanban_db_path`: that resolver honours the ``HERMES_KANBAN_DB`` pin
    before its ``board`` argument, and the dispatcher injects the pin into
    every worker, so a dispatched reporter would open its own board once per
    slug and report every other board empty (seen in production on
    2026-09-22).
    """
    slug = kb._normalize_board_slug(board) or kb.DEFAULT_BOARD
    if slug == kb.DEFAULT_BOARD:
        path = kb.kanban_home() / "kanban.db"
    else:
        path = kb.board_dir(slug) / "kanban.db"
    try:
        if not path.exists():
            return None
        conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    except (sqlite3.Error, OSError, ValueError):
        return None
    conn.row_factory = sqlite3.Row
    return conn


def _status_report_block_event(kb, conn, task_id: str):
    """The most recent ``blocked`` event for a task, or ``None``.

    Same "walk the events, take the latest block" pattern the task-diagnostics
    module already implements read-only; reused rather than re-derived so the
    reason category and the age agree with what every other reader reports.
    """
    try:
        events = kb.list_events(conn, task_id)
    except Exception:
        return None
    for event in reversed(list(events)):
        if event.kind == "blocked":
            return event
    return None


def _status_report_project_names(project_ids) -> dict:
    """Resolve project ids to their stored names, read-only.

    The project registry is opened through the same ``mode=ro`` URI path the
    boards use, so a report can neither create the registry nor migrate it as
    a side effect of being read. An absent or unreadable registry resolves
    every id to ``None``, which the caller discloses as not attributable
    instead of inventing a name.
    """
    wanted = {pid for pid in project_ids if pid}
    if not wanted:
        return {}
    try:
        from hermes_cli import kanban_db as kb
        from hermes_cli import projects_db

        # The owner's registry sits beside the shared board at the root
        # (``kanban_home()``), never in the reporting profile's own home: a
        # worker runs as a profile whose ``projects_db_path()`` holds no
        # registry, so every card would come back not attributable
        # (production, 2026-09-22).
        path = kb.kanban_home() / "projects.db"
        if not path.exists():
            return {}
        conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    except Exception:
        return {}
    names: dict = {}
    try:
        conn.row_factory = sqlite3.Row
        for pid in sorted(wanted):
            try:
                project = projects_db.get_project(conn, pid)
            except Exception:
                project = None
            if project is not None:
                names[pid] = getattr(project, "name", None)
    finally:
        conn.close()
    return names


def _status_report_owner_text(value, projector, fallback: str) -> str:
    """Project one owner-visible string, then prove no internal residue.

    Two existing scrubs, composed, neither reimplemented: the owner-workspace
    display projection (``owner_title`` / ``owner_project_name``) does the
    sanitizing, redaction, bounding and private-pattern check, and
    :data:`_OWNER_INTERNAL_REFERENCE_PATTERNS` — the same pattern set the
    owner-visible attachment guard enforces — is then re-run on the RESULT.
    Anything one catches and the other does not (a raw task/run id, a
    workspace path, a profile name) collapses to ``fallback`` rather than
    reaching the owner.
    """
    try:
        text = projector(value)
    except Exception:
        return fallback
    if not text:
        return fallback
    if any(pattern.search(text) for pattern in _OWNER_INTERNAL_REFERENCE_PATTERNS):
        return fallback
    return text


def _status_report_row(kb, conn, task, project_name: Optional[str], now: int) -> dict:
    """One owner-facing report row: the five required fields plus the anchor.

    Every field is projected, never raw. The state and the waiting-reason
    category come from the owner-workspace label maps, so this report cannot
    disagree with any other owner-facing surface about what a state is
    called. The waiting reason is a CATEGORY drawn from that fixed map — no
    free text from the card ever reaches it.
    """
    from hermes_cli.owner_workspace import (
        _OWNER_BLOCK_REASONS,
        _OWNER_STATE_LABELS,
        _UNTITLED_WORK_ITEM,
        _owner_timestamp,
        owner_project_name,
        owner_title,
    )

    block_event = None
    if task.status == "blocked":
        block_event = _status_report_block_event(kb, conn, task.id)
    anchor = None
    if block_event is not None:
        anchor = block_event.created_at
    if anchor is None:
        anchor = task.started_at or task.created_at
    try:
        anchor = int(anchor)
    except (TypeError, ValueError):
        anchor = int(now)
    age_seconds = max(0, int(now) - anchor)

    kind = str(getattr(task, "block_kind", None) or "")
    reason = _OWNER_BLOCK_REASONS.get(kind, KANBAN_STATUS_REPORT_NO_REASON)
    return {
        "title": _status_report_owner_text(
            task.title, owner_title, _UNTITLED_WORK_ITEM
        ),
        "project": (
            _status_report_owner_text(
                project_name,
                owner_project_name,
                KANBAN_STATUS_REPORT_NO_PROJECT,
            )
            if project_name
            else KANBAN_STATUS_REPORT_NO_PROJECT
        ),
        "state": _OWNER_STATE_LABELS.get(task.status, "Needs attention"),
        "waiting_reason": reason,
        "age_days": age_seconds // 86_400,
        "age_seconds": age_seconds,
        "since": _owner_timestamp(anchor),
    }


def _status_report_bounded_int(args: dict, name: str, default: int, maximum: int):
    """Parse one bound. Returns ``(value, error)``."""
    raw = args.get(name)
    if raw is None:
        return default, None
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return default, f"{name} must be an integer"
    if value < 1:
        return default, f"{name} must be >= 1"
    if value > maximum:
        return default, f"{name} must be <= {maximum}"
    return value, None


def _handle_status_report(args: dict, **kw) -> str:
    """Bounded, read-only listing of cards in one status across every board.

    Scans up to ``board_limit`` boards, collects up to ``limit`` matching
    cards, and returns owner-safe rows. Every board is opened read-only and
    the ready-promotion side write single-board listing performs is
    deliberately NOT done here. Whatever the bounds exclude is disclosed in
    the response; nothing is dropped silently.
    """
    guard = _review_task_refusal("kanban_status_report") or _require_status_report_profile("kanban_status_report")
    if guard:
        return guard

    status = args.get("status")
    if not status or not str(status).strip():
        return tool_error("kanban_status_report: status is required")
    status = str(status).strip()

    limit, err = _status_report_bounded_int(
        args,
        "limit",
        KANBAN_STATUS_REPORT_DEFAULT_LIMIT,
        KANBAN_STATUS_REPORT_MAX_LIMIT,
    )
    if err:
        return tool_error(f"kanban_status_report: {err}")
    board_limit, err = _status_report_bounded_int(
        args,
        "board_limit",
        KANBAN_STATUS_REPORT_DEFAULT_BOARD_LIMIT,
        KANBAN_STATUS_REPORT_MAX_BOARD_LIMIT,
    )
    if err:
        return tool_error(f"kanban_status_report: {err}")

    try:
        from hermes_cli import kanban_db as kb

        if status not in kb.VALID_STATUSES:
            return tool_error(
                "kanban_status_report: status must be one of "
                f"{sorted(kb.VALID_STATUSES)}"
            )
        return _status_report_collect(kb, status, limit, board_limit)
    except ValueError as e:
        return tool_error(f"kanban_status_report: {e}")
    except Exception as e:
        logger.exception("kanban_status_report failed")
        return tool_error(f"kanban_status_report: {e}")


def _status_report_collect(kb, status: str, limit: int, board_limit: int) -> str:
    """Walk the bounded board set and build the owner-facing response."""
    boards = [
        str(meta.get("slug"))
        for meta in kb.list_boards(include_archived=False)
        if meta.get("slug")
    ]
    scanned = boards[:board_limit]
    boards_excluded = boards[board_limit:]

    now = int(time.time())
    collected: list = []
    cards_excluded_by_limit = 0
    boards_unreadable: list = []

    for slug in scanned:
        conn = _status_report_readonly_conn(kb, slug)
        if conn is None:
            boards_unreadable.append(slug)
            continue
        try:
            # No recompute_ready() here: the ready-promotion side write that
            # single-board listing performs is out of scope for a report and
            # would mutate a board this caller only reads.
            rows = kb.list_tasks(conn, status=status)
            project_ids = {row.project_id for row in rows if row.project_id}
            names = _status_report_project_names(project_ids)
            for row in rows:
                if len(collected) >= limit:
                    cards_excluded_by_limit += 1
                    continue
                collected.append(
                    _status_report_row(
                        kb, conn, row, names.get(row.project_id), now
                    )
                )
        except Exception:
            logger.exception("kanban_status_report: board read failed")
            boards_unreadable.append(slug)
        finally:
            conn.close()

    truncated = bool(cards_excluded_by_limit or boards_excluded)
    not_attributable = sum(
        1 for row in collected if row["project"] == KANBAN_STATUS_REPORT_NO_PROJECT
    )
    reason_not_recorded = sum(
        1
        for row in collected
        if row["waiting_reason"] == KANBAN_STATUS_REPORT_NO_REASON
    )
    return json.dumps(
        {
            "status": status,
            "cards": collected,
            "count": len(collected),
            "limit": limit,
            "board_limit": board_limit,
            "boards_scanned": len(scanned),
            "truncated": truncated,
            "next_limit": (
                min(limit * 2, KANBAN_STATUS_REPORT_MAX_LIMIT)
                if cards_excluded_by_limit and limit < KANBAN_STATUS_REPORT_MAX_LIMIT
                else None
            ),
            "excluded": {
                "cards_over_limit": cards_excluded_by_limit,
                "boards_over_board_limit": len(boards_excluded),
                "boards_unreadable": len(boards_unreadable),
            },
            KANBAN_STATUS_REPORT_NO_PROJECT: not_attributable,
            KANBAN_STATUS_REPORT_NO_REASON: reason_not_recorded,
        }
    )


# ---------------------------------------------------------------------------
# kanban_receipts_summary
# ---------------------------------------------------------------------------

#: Day bound for ``kanban_receipts_summary``: how far back one call looks for
#: ended runs. Its board bound is the status report's.
KANBAN_RECEIPTS_SUMMARY_DEFAULT_DAYS = 30
KANBAN_RECEIPTS_SUMMARY_MAX_DAYS = 90

#: Owner-facing labels for the facts a run or its card can fail to carry.
#: Disclosed under these, never guessed at.
KANBAN_RECEIPTS_SUMMARY_NO_PROFILE = "Profile not recorded"
#: Stands in for a run's profile that is not a bounded identifier.
KANBAN_RECEIPTS_SUMMARY_PROFILE_UNREADABLE = "Profile not readable"
KANBAN_RECEIPTS_SUMMARY_NO_OUTCOME = "Outcome not recorded"
#: Stands in for a run's stored outcome that is not a bounded identifier.
KANBAN_RECEIPTS_SUMMARY_OUTCOME_UNREADABLE = "Outcome not readable"
KANBAN_RECEIPTS_SUMMARY_NO_CARD = "Card not found"
KANBAN_RECEIPTS_SUMMARY_NO_MODEL_PIN = "No model pinned on the card"
KANBAN_RECEIPTS_SUMMARY_NO_EFFORT_PIN = "Effort not pinned on the card"
#: Stands in for a pinned model or effort that is not a bounded identifier.
KANBAN_RECEIPTS_SUMMARY_PIN_UNREADABLE = "Pin not readable"
#: Carried by every coding tool route line. No receipt records that route, so
#: the line states what the card asks for now, never what ran.
KANBAN_RECEIPTS_SUMMARY_REQUESTED = (
    "requested: the card's current pin, which can differ from the pin a past "
    "run was dispatched with"
)

# The one receipt shape trusted here is the one _worker_runtime_receipt
# writes, and only on a run the kernel opened by a claim; any other counts
# as a missing receipt rather than a guess.
_RECEIPTS_SUMMARY_SCHEMA_VERSION = 3
_RECEIPTS_SUMMARY_COST_SCOPE = "dominant-main-route"
_RECEIPTS_SUMMARY_ROUTE_EVIDENCE = ("dominant-session-usage", "session-row")
_RECEIPTS_SUMMARY_COST_CURRENCY = "USD"
# The cap _runtime_receipt_cost applies before it writes an amount.
_RECEIPTS_SUMMARY_MAX_COST = 1_000_000
# Also the order of the per-state cost breakdown.
_RECEIPTS_SUMMARY_KNOWN_COST_STATES = ("reported", "exact", "estimated", "included")


def _receipts_summary_receipt(metadata: Any, profile: Any) -> Optional[tuple]:
    """Validate one run's receipt; ``None`` when missing or of another shape.

    ``profile`` is the run row's own: a receipt written for another profile,
    or on a run with none recorded, is of another shape. Returns
    ``(route, cost)``: ``route`` is the recorded (provider, model,
    reasoning effort); ``cost`` is ``None`` when the receipt states that the
    cost is unknown, else ``(currency, state, amount)``. A receipt failing
    any check is not used at all, not even the parts that would pass.
    """
    if not isinstance(metadata, str):
        return None
    try:
        parsed = json.loads(metadata)
    except (ValueError, RecursionError):
        return None
    receipt = parsed.get("runtime_receipt") if isinstance(parsed, dict) else None
    if not isinstance(receipt, dict):
        return None
    version = receipt.get("schema_version")
    # bool is an int subclass: ``true`` is not a schema version.
    if not isinstance(version, int) or isinstance(version, bool):
        return None
    if version != _RECEIPTS_SUMMARY_SCHEMA_VERSION or receipt.get("engine") != "hermes":
        return None
    receipt_profile = _runtime_receipt_value(receipt.get("profile"))
    if (
        receipt_profile is None
        or receipt_profile != profile
        or receipt.get("route_evidence") not in _RECEIPTS_SUMMARY_ROUTE_EVIDENCE
        or not isinstance(receipt.get("capability"), dict)
    ):
        return None
    route = tuple(
        _runtime_receipt_value(receipt.get(key))
        for key in ("provider", "model", "reasoning_effort")
    )
    cost = receipt.get("cost")
    if None in route or not isinstance(cost, dict):
        return None
    if cost.get("scope") != _RECEIPTS_SUMMARY_COST_SCOPE:
        return None
    state = cost.get("state")
    if state == "unknown":
        return route, None
    currency = cost.get("currency")
    amount = cost.get("amount")
    if (
        state not in _RECEIPTS_SUMMARY_KNOWN_COST_STATES
        or currency != _RECEIPTS_SUMMARY_COST_CURRENCY
        or _runtime_receipt_value(cost.get("source")) is None
        or not isinstance(amount, (int, float))
        or isinstance(amount, bool)
    ):
        return None
    try:
        value = float(amount)
    except OverflowError:
        # A JSON integer too large for a float records no usable amount.
        return None
    if not math.isfinite(value) or value < 0 or value > _RECEIPTS_SUMMARY_MAX_COST:
        return None
    return route, (currency, state, value)


def _receipts_summary_duration(started: Any, ended: Any) -> Optional[int]:
    """Seconds between the run row's own start and end stamps, or ``None``.

    The stamps are the kernel's, never the model's. A pair that is not two
    integers, or that ends before it starts, has no valid duration.
    """
    if not isinstance(started, int) or not isinstance(ended, int):
        return None
    return ended - started if ended >= started else None


def _receipts_summary_requested_route(row) -> tuple:
    """The coding tool route the run's card requests, as ``(model, effort)``.

    Read from the card as it is pinned now, so a pin changed after the run
    shows the new one. Deliberately not resolved through the model policy
    and not filtered by what the coding tool accepts: this is the request as
    written, and the caller labels it as requested. Each pin is free text
    from whoever wrote the card, so each is checked on its own like a
    receipt value, and one that fails is reported as not readable, never
    echoed.
    """
    if not row["card_found"]:
        return KANBAN_RECEIPTS_SUMMARY_NO_CARD, KANBAN_RECEIPTS_SUMMARY_NO_CARD
    model = str(row["model_override"] or "").strip()
    if not model:
        return (
            KANBAN_RECEIPTS_SUMMARY_NO_MODEL_PIN,
            KANBAN_RECEIPTS_SUMMARY_NO_MODEL_PIN,
        )
    model = _runtime_receipt_value(model) or KANBAN_RECEIPTS_SUMMARY_PIN_UNREADABLE
    effort = str(row["reasoning_effort"] or "").strip()
    if not effort:
        return model, KANBAN_RECEIPTS_SUMMARY_NO_EFFORT_PIN
    effort = _runtime_receipt_value(effort) or KANBAN_RECEIPTS_SUMMARY_PIN_UNREADABLE
    return model, effort


def _receipts_summary_read_board(conn, window_start: int):
    """One board's ended runs inside the window, plus the runs left out.

    Returns ``(rows, runs_still_open, runs_ended_before_window)``. Reads only
    ``task_runs``, per run its own card's pinned model and effort, and whether
    ``task_events`` holds the ``claimed`` event the kernel writes with a run
    it opens by a claim. Run summaries and errors and the card's result are
    written by the model, so they are never read.
    """
    rows = conn.execute(
        "SELECT r.profile, r.outcome, r.started_at, r.ended_at, r.metadata, "
        "t.id IS NOT NULL AS card_found, t.model_override, t.reasoning_effort, "
        "EXISTS(SELECT 1 FROM task_events e WHERE e.task_id = r.task_id "
        "AND e.run_id = r.id AND e.kind = 'claimed') AS kernel_claimed "
        "FROM task_runs r LEFT JOIN tasks t ON t.id = r.task_id "
        "WHERE r.ended_at IS NOT NULL AND r.ended_at >= ?",
        (window_start,),
    ).fetchall()
    left_out = conn.execute(
        "SELECT COALESCE(SUM(ended_at IS NULL), 0), "
        "COALESCE(SUM(ended_at < ?), 0) FROM task_runs",
        (window_start,),
    ).fetchone()
    return rows, left_out[0], left_out[1]


def _receipts_summary_add_run(boundaries: dict, row) -> None:
    """Fold one ended run into its boundary's totals.

    Outcome, run time and the requested route come from the run row and its
    card whatever the receipt says; the recorded route and the cost come
    only from a valid receipt on a run the kernel opened by a claim. A run
    it synthesized for a card nobody claimed stores its caller's metadata
    verbatim, so any receipt there counts as missing; so does one on a run
    whose claim record event cleanup removed, which fails closed. Each run
    lands in exactly one cost bucket: known, unknown, or receipt missing.
    The boundary name and the run's outcome are checked like a receipt
    value, and one that fails is counted under its unreadable label, never
    echoed.
    """
    name = str(row["profile"] or "").strip()
    if not name:
        name = KANBAN_RECEIPTS_SUMMARY_NO_PROFILE
    else:
        name = (
            _runtime_receipt_value(name) or KANBAN_RECEIPTS_SUMMARY_PROFILE_UNREADABLE
        )
    totals = boundaries.setdefault(
        name,
        {
            "runs": 0,
            "outcomes": Counter(),
            "session_routes": Counter(),
            "requested_routes": Counter(),
            "seconds": 0,
            "timed": 0,
            # (currency, state) -> amounts, one per run.
            "amounts": {},
            "unknown_cost": 0,
            "missing": 0,
        },
    )
    totals["runs"] += 1
    outcome = str(row["outcome"] or "").strip()
    if not outcome:
        outcome = KANBAN_RECEIPTS_SUMMARY_NO_OUTCOME
    else:
        # Checked like the boundary name: a store can carry free text here
        # (an imported board archive keeps its runs as they are).
        outcome = (
            _runtime_receipt_value(outcome) or KANBAN_RECEIPTS_SUMMARY_OUTCOME_UNREADABLE
        )
    totals["outcomes"][outcome] += 1
    totals["requested_routes"][_receipts_summary_requested_route(row)] += 1
    elapsed = _receipts_summary_duration(row["started_at"], row["ended_at"])
    if elapsed is not None:
        totals["seconds"] += elapsed
        totals["timed"] += 1
    receipt = (
        _receipts_summary_receipt(row["metadata"], row["profile"])
        if row["kernel_claimed"]
        else None
    )
    if receipt is None:
        totals["missing"] += 1
        return
    route, cost = receipt
    totals["session_routes"][route] += 1
    if cost is None:
        totals["unknown_cost"] += 1
    else:
        currency, state, amount = cost
        totals["amounts"].setdefault((currency, state), []).append(amount)


def _receipts_summary_cost_view(amounts: dict) -> list:
    """Known cost per currency: the sum, the runs it covers, and by state.

    Only stated amounts are here. Unknown cost is never summed as zero, so a
    boundary whose every cost is unknown has no currency line at all.
    """
    known = []
    for currency in sorted({currency for currency, _ in amounts}):
        by_state = [
            {
                "state": state,
                "amount": round(math.fsum(amounts[(currency, state)]), 8),
                "runs_covered": len(amounts[(currency, state)]),
            }
            for state in _RECEIPTS_SUMMARY_KNOWN_COST_STATES
            if (currency, state) in amounts
        ]
        values = [
            value
            for state in _RECEIPTS_SUMMARY_KNOWN_COST_STATES
            for value in amounts.get((currency, state), ())
        ]
        known.append(
            {
                "currency": currency,
                "amount": round(math.fsum(values), 8),
                "runs_covered": len(values),
                "by_state": by_state,
            }
        )
    return known


def _receipts_summary_boundary_view(name: str, totals: dict) -> dict:
    """Owner-facing figures for one boundary."""
    return {
        "boundary": name,
        "runs": totals["runs"],
        "runs_by_outcome": dict(sorted(totals["outcomes"].items())),
        "session_routes_recorded": [
            {
                "provider": provider,
                "model": model,
                "reasoning_effort": effort,
                "runs": runs,
            }
            for (provider, model, effort), runs in sorted(
                totals["session_routes"].items()
            )
        ],
        # Kept apart from the recorded routes above, never merged into them.
        "coding_tool_routes_requested": [
            {
                "label": KANBAN_RECEIPTS_SUMMARY_REQUESTED,
                "model": model,
                "reasoning_effort": effort,
                "runs": runs,
            }
            for (model, effort), runs in sorted(totals["requested_routes"].items())
        ],
        "run_time": {
            "total_seconds": totals["seconds"],
            "runs_covered": totals["timed"],
            "runs_without_valid_duration": totals["runs"] - totals["timed"],
        },
        "cost": {
            "scope": _RECEIPTS_SUMMARY_COST_SCOPE,
            "known": _receipts_summary_cost_view(totals["amounts"]),
            "unknown_runs": totals["unknown_cost"],
        },
        "receipts_missing": totals["missing"],
    }


def _receipts_summary_collect(kb, days: int, board_limit: int) -> str:
    """Walk the bounded board set and build the per-boundary summary."""
    boards = [
        str(meta.get("slug"))
        for meta in kb.list_boards(include_archived=False)
        if meta.get("slug")
    ]
    scanned = boards[:board_limit]
    boards_excluded = boards[board_limit:]

    window_start = int(time.time()) - days * 86_400
    boundaries: dict = {}
    boards_unreadable = 0
    runs_still_open = 0
    runs_before_window = 0

    for slug in scanned:
        # By the board's own store path and read-only: never through the
        # resolver that honours the dispatcher's board pin, and no
        # ready-promotion side write.
        conn = _status_report_readonly_conn(kb, slug)
        if conn is None:
            boards_unreadable += 1
            continue
        try:
            rows, open_runs, before_window = _receipts_summary_read_board(
                conn, window_start
            )
        except sqlite3.Error:
            logger.exception("kanban_receipts_summary: board read failed")
            boards_unreadable += 1
            continue
        finally:
            conn.close()
        # Counted only once the whole board has been read, so a board that
        # fails partway adds nothing but its unreadable count.
        runs_still_open += open_runs
        runs_before_window += before_window
        for row in rows:
            _receipts_summary_add_run(boundaries, row)

    return json.dumps(
        {
            "window_days": days,
            "window_start": time.strftime(
                "%Y-%m-%dT%H:%M:%SZ", time.gmtime(window_start)
            ),
            "board_limit": board_limit,
            "boards_scanned": len(scanned),
            "boundaries": [
                _receipts_summary_boundary_view(name, boundaries[name])
                for name in sorted(boundaries)
            ],
            "excluded": {
                "boards_over_board_limit": len(boards_excluded),
                "boards_unreadable": boards_unreadable,
                "runs_ended_before_window": runs_before_window,
                "runs_still_open": runs_still_open,
            },
            "truncated": bool(boards_excluded),
        }
    )


def _handle_receipts_summary(args: dict, **kw) -> str:
    """Per-boundary summary of past runs from their trusted receipts.

    Gated exactly like ``kanban_status_report``, with the check repeated
    here at call time. Scans up to ``board_limit`` boards and the runs that
    ended in the last ``days`` days; what either bound leaves out is
    disclosed as counts.
    """
    guard = _review_task_refusal("kanban_receipts_summary") or _require_status_report_profile("kanban_receipts_summary")
    if guard:
        return guard

    days, err = _status_report_bounded_int(
        args,
        "days",
        KANBAN_RECEIPTS_SUMMARY_DEFAULT_DAYS,
        KANBAN_RECEIPTS_SUMMARY_MAX_DAYS,
    )
    if err:
        return tool_error(f"kanban_receipts_summary: {err}")
    board_limit, err = _status_report_bounded_int(
        args,
        "board_limit",
        KANBAN_STATUS_REPORT_DEFAULT_BOARD_LIMIT,
        KANBAN_STATUS_REPORT_MAX_BOARD_LIMIT,
    )
    if err:
        return tool_error(f"kanban_receipts_summary: {err}")

    try:
        from hermes_cli import kanban_db as kb

        return _receipts_summary_collect(kb, days, board_limit)
    except Exception:
        # Not the exception text: it can carry a store path, and the owner
        # sees this result.
        logger.exception("kanban_receipts_summary failed")
        return tool_error("kanban_receipts_summary: the boards could not be read")


@ends_run("kanban_complete")
def _handle_complete(args: dict, **kw) -> str:
    """Mark the current task done with a structured handoff."""
    delegated_err = _reject_delegated_child_mutation("kanban_complete")
    if delegated_err:
        return delegated_err
    tid = _default_task_id(args.get("task_id"))
    if not tid:
        return tool_error(
            "task_id is required (or set HERMES_KANBAN_TASK in the env)"
        )
    ownership_err = _enforce_worker_task_ownership(tid)
    if ownership_err:
        return ownership_err
    summary = args.get("summary")
    metadata = args.get("metadata")
    result = args.get("result")
    if summary:
        summary = redact_sensitive_text(str(summary), force=True)
    if result:
        result = redact_sensitive_text(str(result), force=True)
    if metadata is not None and isinstance(metadata, dict):
        meta_json = json.dumps(metadata)
        meta_json = redact_sensitive_text(meta_json, force=True)
        try:
            metadata = json.loads(meta_json)
        except json.JSONDecodeError:
            pass
    created_cards = args.get("created_cards")
    artifacts = args.get("artifacts")
    patch_attachment_id = args.get("patch_attachment_id")
    if patch_attachment_id is not None:
        if isinstance(patch_attachment_id, bool):
            return tool_error("patch_attachment_id must be a positive integer")
        try:
            patch_attachment_id = int(patch_attachment_id)
        except (TypeError, ValueError):
            return tool_error("patch_attachment_id must be a positive integer")
        if patch_attachment_id <= 0:
            return tool_error("patch_attachment_id must be a positive integer")
    merge_parent_heads, merge_bool_error = _parse_bool_arg(
        args, "merge_parent_heads"
    )
    if merge_bool_error:
        return tool_error(merge_bool_error)
    if created_cards is not None:
        if isinstance(created_cards, str):
            # Accept a single id as a string for convenience.
            created_cards = [created_cards]
        if not isinstance(created_cards, (list, tuple)):
            return tool_error(
                f"created_cards must be a list of task ids, got "
                f"{type(created_cards).__name__}"
            )
        # Normalise: strings only, stripped, non-empty.
        created_cards = [
            str(c).strip() for c in created_cards if str(c).strip()
        ]
    if artifacts is not None:
        if isinstance(artifacts, str):
            # Accept a single path as a string for convenience.
            artifacts = [artifacts]
        if not isinstance(artifacts, (list, tuple)):
            return tool_error(
                f"artifacts must be a list of file paths, got "
                f"{type(artifacts).__name__}"
            )
        artifacts = [
            str(p).strip() for p in artifacts if str(p).strip()
        ]
        # Carry the artifact list inside metadata so it rides the
        # existing completed-event payload without a schema change at
        # the DB layer.  The gateway notifier reads payload['artifacts']
        # off the completion event and uploads each path as a native
        # attachment.
        if artifacts:
            if metadata is None:
                metadata = {}
            elif not isinstance(metadata, dict):
                return tool_error(
                    f"metadata must be an object/dict, got "
                    f"{type(metadata).__name__}"
                )
            # Don't overwrite an existing metadata.artifacts the worker
            # passed manually — merge instead.
            existing = metadata.get("artifacts")
            if isinstance(existing, (list, tuple)):
                merged: list[str] = []
                seen: set[str] = set()
                for item in list(existing) + artifacts:
                    s = str(item).strip()
                    if s and s not in seen:
                        seen.add(s)
                        merged.append(s)
                metadata["artifacts"] = merged
            else:
                metadata["artifacts"] = artifacts
    if not (summary or result):
        return tool_error(
            "provide at least one of: summary (preferred), result"
        )
    if metadata is not None and not isinstance(metadata, dict):
        return tool_error(
            f"metadata must be an object/dict, got {type(metadata).__name__}"
        )
    metadata = _stamp_worker_session_metadata(tid, metadata)
    board = args.get("board")
    try:
        kb, conn = _connect(board=board)
        try:
            # Goal-mode pre-completion judge gate (Issue #38367).
            # Prevent workers from bypassing the auxiliary judge by
            # calling kanban_complete before acceptance criteria are met.
            # Only enforce when a judge is actually reachable — see
            # _goal_judge_available for why an unavailable judge fails open.
            task = kb.get_task(conn, tid)
            rejection = _goal_mode_handoff_rejection(
                task,
                (summary or result or "").strip(),
            )
            if rejection is not None:
                return tool_error(
                    f"Goal completion rejected by judge: {rejection}. "
                    f"To proceed, either: (1) provide explicit acceptance "
                    f"evidence in your summary matching the task's criteria, "
                    f"or (2) create continuation tasks with parents=[{tid}] "
                    f"and keep this task alive."
                )
            from hermes_cli.owner_review_handover import handover_refusal
            if (refusal := handover_refusal(task, metadata)) is not None:
                return tool_error(refusal["message"], refusal={"code": refusal["code"], "detail": refusal["detail"]},
                                  still_running=True)
            saved_patches = []
            if patch_attachment_id is None:
                # No patch named: the run's newest saved patch goes to review
                # exactly as kanban_request_review hands it over.
                run_id = _worker_run_id(tid)
                saved_patches = kb.saved_patch_ids_for_review(conn, tid, run_id)

            try:
                if saved_patches:
                    # Inside this try, so a phantom created_cards id gets the
                    # HallucinatedCardsError answer below.
                    return _hand_saved_patch_to_review(
                        kb, conn, tid, saved_patches[-1], summary or result,
                        metadata, run_id, created_cards=created_cards,
                        merge_parent_heads=merge_parent_heads,
                    )
                ok = kb.complete_task(
                    conn, tid,
                    result=result, summary=summary, metadata=metadata,
                    created_cards=created_cards,
                    patch_attachment_id=patch_attachment_id,
                    merge_parent_heads=merge_parent_heads,
                    expected_run_id=_worker_run_id(tid),
                )
            except kb.ArtifactPreservationError as artifact_err:
                return tool_error(
                    f"kanban_complete could not preserve the declared artifacts: "
                    f"{artifact_err}. Your task is still in-flight and its "
                    f"scratch workspace was kept. Fix the artifact path or "
                    f"storage error, then retry kanban_complete with the same handoff."
                )
            except kb.HallucinatedCardsError as hall_err:
                # Structured rejection — surface the phantom ids so the
                # worker can retry with a corrected list or drop the
                # field. Audit event already landed in the DB.
                #
                # The task itself was NOT mutated (the gate runs before
                # the write txn), so the worker can simply call
                # kanban_complete again. Spell that out — without it the
                # model often interprets a tool_error as a terminal
                # failure and either blocks or crashes the run instead
                # of retrying. See #22923.
                return tool_error(
                    f"kanban_complete blocked: the following created_cards "
                    f"do not exist or were not created by this worker: "
                    f"{', '.join(hall_err.phantom)}. "
                    f"Your task is still in-flight (no state change). "
                    f"Retry kanban_complete with the same summary/metadata "
                    f"and either drop these ids from created_cards, or pass "
                    f"created_cards=[] to skip the card-claim check entirely."
                )
            except kb.WorktreeScopeError as scope_err:
                return tool_error(
                    f"kanban_complete could not safely materialize or verify "
                    f"the scoped worktree: {scope_err}. Your task is still "
                    f"in-flight. Correct the patch, scope, or parent receipt "
                    f"and retry; do not work around the kernel check."
                )
            if not ok:
                return tool_error(
                    f"could not complete {tid} (unknown id or already terminal)"
                )
            run = kb.latest_run(conn, tid)
            return _ok(task_id=tid, run_id=run.id if run else None)
        finally:
            conn.close()
    except ValueError as e:
        return tool_error(f"kanban_complete: {e}")
    except Exception as e:
        logger.exception("kanban_complete failed")
        return tool_error(f"kanban_complete: {e}")


def _handle_block(args: dict, **kw) -> str:
    """Transition the task to blocked with a reason a human will read."""
    delegated_err = _reject_delegated_child_mutation("kanban_block")
    if delegated_err:
        return delegated_err
    tid = _default_task_id(args.get("task_id"))
    if not tid:
        return tool_error(
            "task_id is required (or set HERMES_KANBAN_TASK in the env)"
        )
    ownership_err = _enforce_worker_task_ownership(tid)
    if ownership_err:
        return ownership_err
    if args.get("kind") == "needs_input" and tid == os.environ.get("HERMES_KANBAN_TASK"):
        from tools.kanban_ask_owner import _check_ask_owner_mode

        # A declaration requires a dispatcher run. Keep the old path if the caller cannot make one.
        if _check_ask_owner_mode() and (_worker_run_id(tid) or 0) > 0:
            # The goal-mode gate below refuses capability, so name the way that this gate leaves open.
            technical = (
                "call kanban_complete and say what is missing; the completion judge decides."
                if os.environ.get("HERMES_KANBAN_GOAL_MODE") == "1"
                else "use the kind capability; the owner is then asked how to go on."
            )
            return tool_error(
                "The owner reads this and is not a programmer. Ask one question with kanban_ask_owner: "
                "plain words, and two to four choices when you can. If you lack a tool, a folder, an "
                f"account or a machine, {technical}"
            )
    reason = args.get("reason")
    if not reason or not str(reason).strip():
        return tool_error("reason is required — explain what input you need")
    reason = redact_sensitive_text(str(reason), force=True)
    kind = args.get("kind")
    board = args.get("board")
    try:
        kb, conn = _connect(board=board)
        if kind is not None and kind not in kb.VALID_BLOCK_KINDS:
            conn.close()
            return tool_error(
                f"kind must be one of {sorted(kb.VALID_BLOCK_KINDS)} (or omit it)"
            )
        # Goal-mode block gate (Issue #38696, sibling of the kanban_complete
        # judge gate in #38367). kanban_block is a second exit path out of
        # the goal loop — run_kanban_goal_loop() treats ANY `blocked` status
        # as terminal, identically to `done`, regardless of kind. Without
        # this, a worker that learns kanban_complete is gated can just call
        # kanban_block(reason="anything") to escape the loop instead.
        # Restrict goal_mode tasks to the kinds that represent a genuine
        # external blocker the worker cannot resolve itself; `capability`
        # and `transient` (or an unset kind) route back through
        # kanban_complete, which the judge now gates.
        task = kb.get_task(conn, tid)
        if (
            task
            and task.goal_mode
            and kind not in _GOAL_MODE_BLOCK_ALLOWED_KINDS
        ):
            conn.close()
            return tool_error(
                f"goal_mode tasks can only block with kind in "
                f"{sorted(_GOAL_MODE_BLOCK_ALLOWED_KINDS)} (got {kind!r}). "
                f"If the task is actually finished or cannot proceed for "
                f"another reason, call kanban_complete instead — the "
                f"completion judge will evaluate it."
            )
        try:
            ok = kb.block_task(
                conn, tid,
                reason=reason,
                kind=kind,
                expected_run_id=_worker_run_id(tid),
            )
            if not ok:
                return tool_error(
                    f"could not block {tid} (unknown id or not in "
                    f"running/ready)"
                )
            run = kb.latest_run(conn, tid)
            # Tell the worker where the task actually landed so it doesn't
            # assume it's sitting in 'blocked' when routing sent it elsewhere.
            landed = kb.get_task(conn, tid)
            return _ok(
                task_id=tid,
                run_id=run.id if run else None,
                status=landed.status if landed else "blocked",
                block_kind=kind,
            )
        finally:
            conn.close()
    except ValueError as e:
        return tool_error(f"kanban_block: {e}")
    except Exception as e:
        logger.exception("kanban_block failed")
        return tool_error(f"kanban_block: {e}")


def _hand_saved_patch_to_review(
    kb, conn, tid, patch_attachment_id, summary, metadata, run_id,
    *, created_cards=None, merge_parent_heads=False,
) -> str:
    """Hand the run's newest saved patch to review through ``complete_task``.

    ``complete_task`` takes no ``reviewer``: it parks the card for the
    reviewer the policy resolves, so the tool's ``reviewer`` argument does
    not apply here. ``kanban_complete`` passes its own ``created_cards`` and
    ``merge_parent_heads``; it answers the ``HallucinatedCardsError`` itself.
    """
    try:
        ok = kb.complete_task(
            conn, tid,
            result=None, summary=summary, metadata=metadata,
            created_cards=created_cards,
            patch_attachment_id=patch_attachment_id,
            merge_parent_heads=merge_parent_heads,
            expected_run_id=run_id,
        )
    except kb.ArtifactPreservationError as artifact_err:
        return tool_error(
            "kanban_request_review could not preserve the declared artifacts: "
            f"{artifact_err}. The saved patch (attachment id "
            f"{patch_attachment_id}) was not handed over and your task is "
            "still in-flight. Fix the artifact path or storage error, then "
            "ask for review again."
        )
    except kb.WorktreeScopeError as scope_err:
        return tool_error(
            "kanban_request_review could not safely materialize or verify "
            f"the scoped worktree: {scope_err}. The saved patch (attachment "
            f"id {patch_attachment_id}) was not handed over and your task is "
            "still in-flight. Correct the patch or scope and ask for review "
            "again; do not work around the kernel check."
        )
    if not ok:
        return tool_error(
            f"could not request review for {tid}: the saved patch (attachment "
            f"id {patch_attachment_id}) was not handed over"
        )
    run = kb.latest_run(conn, tid)
    landed = kb.get_task(conn, tid)
    return _ok(
        task_id=tid,
        run_id=run.id if run else None,
        status=landed.status if landed else "review",
        handed_over_patch_attachment_id=patch_attachment_id,
    )


@ends_run("kanban_request_review")
def _handle_request_review(args: dict, **kw) -> str:
    """Move implementation into the first-class review phase."""
    delegated_err = _reject_delegated_child_mutation("kanban_request_review")
    if delegated_err:
        return delegated_err
    tid = _default_task_id(args.get("task_id"))
    if not tid:
        return tool_error(
            "task_id is required (or set HERMES_KANBAN_TASK in the env)"
        )
    ownership_err = _enforce_worker_task_ownership(tid)
    if ownership_err:
        return ownership_err
    summary = args.get("summary")
    if not summary or not str(summary).strip():
        return tool_error(
            "summary is required — describe what was implemented and how it "
            "was verified so the reviewer has context"
        )
    summary = redact_sensitive_text(str(summary), force=True)
    metadata = args.get("metadata")
    if metadata is not None and not isinstance(metadata, dict):
        return tool_error(
            f"metadata must be an object/dict, got {type(metadata).__name__}"
        )
    if metadata is not None:
        metadata_json = redact_sensitive_text(json.dumps(metadata), force=True)
        try:
            metadata = json.loads(metadata_json)
        except json.JSONDecodeError:
            return tool_error("metadata could not be safely serialized")
    metadata = _stamp_worker_session_metadata(tid, metadata)
    reviewer = args.get("reviewer") or None
    if reviewer:
        # Model-supplied free text stored durably on the event payload —
        # redact like summary / kanban_block's reason.
        reviewer = redact_sensitive_text(str(reviewer), force=True)
    board = args.get("board")
    try:
        kb, conn = _connect(board=board)
        try:
            task = kb.get_task(conn, tid)
            rejection = _goal_mode_handoff_rejection(task, summary)
            if rejection is not None:
                return tool_error(
                    f"Goal review handoff rejected by judge: {rejection}. "
                    "Provide acceptance evidence matching the card before "
                    "requesting review."
                )
            run_id = _worker_run_id(tid)
            saved_patches = kb.saved_patch_ids_for_review(conn, tid, run_id)
            if saved_patches:
                return _hand_saved_patch_to_review(
                    kb, conn, tid, saved_patches[-1], summary, metadata, run_id,
                )
            ok, fail_reason = kb.request_review(
                conn, tid,
                summary=summary,
                metadata=metadata,
                reviewer=reviewer,
                expected_run_id=run_id,
                with_reason=True,
            )
            if not ok:
                detail = fail_reason or "unknown id or not in running/ready"
                return tool_error(
                    f"could not request review for {tid}: {detail}"
                )
            run = kb.latest_run(conn, tid)
            landed = kb.get_task(conn, tid)
            return _ok(
                task_id=tid,
                run_id=run.id if run else None,
                status=landed.status if landed else "review",
            )
        finally:
            conn.close()
    except ValueError as e:
        return tool_error(f"kanban_request_review: {e}")
    except Exception as e:
        logger.exception("kanban_request_review failed")
        return tool_error(f"kanban_request_review: {e}")


def _handle_request_changes(args: dict, **kw) -> str:
    """Return a reviewer-owned running task to its implementer."""
    delegated_err = _reject_delegated_child_mutation("kanban_request_changes")
    if delegated_err:
        return delegated_err
    tid = _default_task_id(args.get("task_id"))
    if not tid:
        return tool_error(
            "task_id is required (or set HERMES_KANBAN_TASK in the env)"
        )
    ownership_err = _enforce_worker_task_ownership(tid)
    if ownership_err:
        return ownership_err
    reason = args.get("reason")
    if not reason or not str(reason).strip():
        return tool_error("reason is required — describe the changes needed")
    reason = redact_sensitive_text(str(reason), force=True)
    board = args.get("board")
    try:
        kb, conn = _connect(board=board)
        try:
            ok, detail = kb.request_changes(
                conn,
                tid,
                reason=reason,
                expected_run_id=_worker_run_id(tid),
            )
            if not ok:
                return tool_error(
                    f"could not request changes for {tid}: {detail or 'invalid review state'}"
                )
            landed = kb.get_task(conn, tid)
            run = kb.latest_run(conn, tid)
            return _ok(
                task_id=tid,
                run_id=run.id if run else None,
                status=landed.status if landed else "ready",
                implementer=detail,
            )
        finally:
            conn.close()
    except ValueError as e:
        return tool_error(f"kanban_request_changes: {e}")
    except Exception as e:
        logger.exception("kanban_request_changes failed")
        return tool_error(f"kanban_request_changes: {e}")


def _active_reviewer_run_id(task_id: str) -> tuple[Optional[int], Optional[str]]:
    """Resolve the caller's own active-reviewer run id for ``task_id``.

    Returns ``(run_id, refusal)`` where exactly one of the two is set.
    Used ONLY by ``_handle_review_findings``: a review verdict is a final,
    irreversible board action, so it may be submitted only by the active
    reviewer run of that exact task. Unlike ``_enforce_worker_task_ownership``
    (which deliberately allows unscoped orchestrator callers for routing
    tools), this refuses an absent ``HERMES_KANBAN_TASK``/``HERMES_KANBAN_
    RUN_ID`` pin outright rather than treating it as an orchestrator pass —
    an orchestrator profile with the ``kanban`` toolset enabled, a
    delegate_task child, or a cron job fired in-process from a worker must
    never be able to approve or hand back someone else's review.
    """
    refusal = tool_error(
        "kanban_review_findings refused: only the active reviewer run of "
        f"task {task_id} may submit findings"
    )
    if _is_delegated_child_context():
        return None, refusal
    if not _is_dispatcher_owned_worker():
        return None, refusal
    env_tid = os.environ.get("HERMES_KANBAN_TASK")
    if not env_tid or env_tid != task_id:
        return None, refusal
    raw = os.environ.get("HERMES_KANBAN_RUN_ID")
    if not raw:
        return None, refusal
    try:
        run_id = int(raw)
    except ValueError:
        return None, refusal
    return run_id, None


@ends_run("kanban_review_findings")
def _handle_review_findings(args: dict, **kw) -> str:
    """Reviewer verdict: submit a typed findings document (the sole handback)."""
    delegated_err = _reject_delegated_child_mutation("kanban_review_findings")
    if delegated_err:
        return delegated_err
    tid = _default_task_id(args.get("task_id"))
    if not tid:
        return tool_error(
            "task_id is required (or set HERMES_KANBAN_TASK in the env)"
        )
    ownership_err = _enforce_worker_task_ownership(tid)
    if ownership_err:
        return ownership_err
    findings = args.get("findings")
    if not isinstance(findings, list):
        got = type(findings).__name__ if "findings" in args else "no key"
        return tool_error(
            "findings must be a list of finding objects; an explicitly "
            "empty list is the only clean verdict — a missing key, null, "
            f"or any other non-list value is refused, never coerced to an "
            f"empty list (got {got})"
        )
    run_id, run_err = _active_reviewer_run_id(tid)
    if run_err:
        return run_err
    board = args.get("board")
    try:
        from hermes_cli import kanban_db as kb
        # This mutator is dispatcher-only, so the dispatcher's own board pin is
        # the one trusted statement of which board this reviewer may touch. It
        # is required, and it is validated BEFORE anything is opened: every
        # connection _connect makes is write-capable (it enables WAL and, on
        # first open, runs schema creation and the additive migrations), so a
        # call that cannot prove its target must not open a board at all. A
        # missing, empty or malformed pin is not "nothing to compare against",
        # it is an unproven target.
        try:
            pinned_board = kb._normalize_board_slug(
                os.environ.get("HERMES_KANBAN_BOARD")
            )
        except ValueError:
            pinned_board = None
        if not pinned_board:
            return tool_error(
                "kanban_review_findings: this worker has no valid board pin "
                "(HERMES_KANBAN_BOARD is missing, empty or malformed), so the "
                "board holding the review cannot be established; refusing "
                "before any board database was opened"
            )
        requested_board = kb._normalize_board_slug(board)
        if requested_board and requested_board != pinned_board:
            return tool_error(
                f"kanban_review_findings: board '{requested_board}' "
                f"does not match the board this worker is pinned to "
                f"('{pinned_board}'); refusing before any board "
                "database was opened"
            )
        # HERMES_KANBAN_DB outranks the board argument inside the shared
        # resolver, so a valid pin and an agreeable selector still do not
        # establish WHICH store is about to be opened. Resolve the path the
        # call would actually open, without opening it, and require it to be
        # the path the trusted pin names. Comparing resolved paths - rather
        # than mapping the path back to a slug - deliberately avoids the
        # legacy "assume the current board" fallback that a reverse lookup
        # applies to an arbitrary path, which would let an unrelated file
        # inherit the pinned board's identity.
        try:
            target_db = kb.kanban_db_path(board=board).expanduser().resolve()
        except ValueError:
            raise
        except Exception:
            return tool_error(
                "kanban_review_findings: the board database this call would "
                "open could not be resolved; refusing before any board "
                "database was opened"
            )
        # We cannot call kb.kanban_db_path(board=pinned_board) here because
        # HERMES_KANBAN_DB outranks the board argument inside the shared
        # resolver — it would echo the pin back for both sides and the
        # comparison would always agree. We therefore derive the pinned board's
        # path directly from the same native path helpers, WITHOUT mutating the
        # environment, because the authority check must not make the
        # process-global pin momentarily observable as absent to concurrent
        # readers.
        try:
            if pinned_board == kb.DEFAULT_BOARD:
                pinned_db = kb.kanban_home() / "kanban.db"
            else:
                pinned_db = kb.board_dir(pinned_board) / "kanban.db"
        except Exception:
            return tool_error(
                "kanban_review_findings: the board this worker is pinned "
                f"to ('{pinned_board}') could not be resolved to a board "
                "database; refusing before any board database was opened"
            )
        pinned_db = pinned_db.expanduser().resolve()
        if target_db != pinned_db:
            return tool_error(
                "kanban_review_findings: the board database this call would "
                f"open is not the one board '{pinned_board}' names; the "
                "database location pin and the board pin disagree, so the "
                "review target is unproven; refusing before any board "
                "database was opened"
            )
        kb, conn = _connect(board=board)
        try:
            effective_board = _board_of_connection(kb, conn)
            requested_board = kb._normalize_board_slug(board)
            if requested_board and requested_board != effective_board:
                return tool_error(
                    f"kanban_review_findings: board '{requested_board}' does not match the board "
                    f"database this worker is pinned to ('{effective_board or 'a file outside the boards tree'}')"
                )
            # HERMES_KANBAN_DB outranks the board argument in the shared
            # resolver, so the connection that was actually opened - not the
            # caller's selector - is the last word on which board is about to
            # be mutated. Checking it against the validated pin closes the
            # omitted-selector path, where there is no requested_board for the
            # check above to compare.
            if effective_board != pinned_board:
                return tool_error(
                    f"kanban_review_findings: the board database this call "
                    f"opened "
                    f"('{effective_board or 'a file outside the boards tree'}') "
                    f"is not the board this worker is pinned to "
                    f"('{pinned_board}')"
                )
            kernel_head = kb._latest_review_head_provenance(conn, tid)
            bound_digest, bound_what = kernel_head, "kernel-parked review head"
            if kernel_head is None:
                from hermes_cli.kanban_review_record import record_candidate

                record = record_candidate(conn, tid)
                if record is None:
                    return tool_error(
                        f"kanban_review_findings: no repository head was parked "
                        f"by the kernel for {tid} at review handover; the only "
                        "supported candidate is a repository head the kernel "
                        "parks at review handover, so no candidate can be bound "
                        "for this run"
                    )
                bound_digest, bound_what = record.digest, "review handover record"
            caller_digest = args.get("candidate_digest")
            if (
                caller_digest is not None
                and str(caller_digest).strip()
                and str(caller_digest) != bound_digest
            ):
                return tool_error(
                    f"kanban_review_findings: candidate_digest does not "
                    f"match the {bound_what} for {tid}; the "
                    "reviewed candidate is fixed at handover, not "
                    "re-declared by the caller"
                )
            try:
                result = kb.submit_review_findings(
                    conn, tid,
                    findings=findings,
                    candidate_digest=bound_digest,
                    expected_run_id=run_id,
                    risk_tier=args.get("risk_tier"),
                )
            except kb.ReviewFindingsError as e:
                return tool_error(
                    f"kanban_review_findings: malformed findings document: {e}"
                )
            outcome = result.get("outcome")
            if outcome == "error":
                return tool_error(
                    f"could not submit review findings for {tid}: "
                    f"{result.get('reason') or 'invalid review state'}"
                )
            return _ok(task_id=tid, **result)
        finally:
            conn.close()
    except ValueError as e:
        return tool_error(f"kanban_review_findings: {e}")
    except Exception as e:
        logger.exception("kanban_review_findings failed")
        return tool_error(f"kanban_review_findings: {e}")


def _handle_heartbeat(args: dict, **kw) -> str:
    """Signal that the worker is still alive during a long operation.

    Extends the claim TTL via ``heartbeat_claim`` AND records a heartbeat
    event via ``heartbeat_worker``. Without the ``heartbeat_claim`` half,
    a diligent worker that loops this tool while a single tool call
    blocks the agent for >DEFAULT_CLAIM_TTL_SECONDS still gets reclaimed
    by ``release_stale_claims`` — which is exactly the trap that
    ``heartbeat_claim``'s docstring warns against.
    """
    delegated_err = _reject_delegated_child_mutation("kanban_heartbeat")
    if delegated_err:
        return delegated_err
    tid = _default_task_id(args.get("task_id"))
    if not tid:
        return tool_error(
            "task_id is required (or set HERMES_KANBAN_TASK in the env)"
        )
    ownership_err = _enforce_worker_task_ownership(tid)
    if ownership_err:
        return ownership_err
    note = args.get("note")
    board = args.get("board")
    try:
        kb, conn = _connect(board=board)
        try:
            # Extend the claim TTL first. The dispatcher pins
            # HERMES_KANBAN_CLAIM_LOCK in the worker env at spawn time
            # (see _default_spawn in kanban_db.py); falling back to the
            # default _claimer_id() covers locally-driven workers that
            # never went through the dispatcher path.
            claim_lock = os.environ.get("HERMES_KANBAN_CLAIM_LOCK")
            kb.heartbeat_claim(conn, tid, claimer=claim_lock)

            ok = kb.heartbeat_worker(
                conn,
                tid,
                note=note,
                expected_run_id=_worker_run_id(tid),
                session_id=_worker_session_id(tid),
            )
            if not ok:
                return tool_error(
                    f"could not heartbeat {tid} (unknown id or not running)"
                )
            return _ok(task_id=tid)
        finally:
            conn.close()
    except ValueError as e:
        return tool_error(f"kanban_heartbeat: {e}")
    except Exception as e:
        logger.exception("kanban_heartbeat failed")
        return tool_error(f"kanban_heartbeat: {e}")


def _handle_comment(args: dict, **kw) -> str:
    """Append a comment to a task's thread."""
    delegated_err = _reject_delegated_child_mutation("kanban_comment")
    if delegated_err:
        return delegated_err
    tid = args.get("task_id")
    if not tid:
        return tool_error(
            "task_id is required (use the current task id if that's what "
            "you mean — pulls from env but kept explicit here)"
        )
    body = args.get("body")
    if not body or not str(body).strip():
        return tool_error("body is required")
    body = redact_sensitive_text(str(body), force=True)
    # Author is intentionally derived from the worker's own runtime
    # identity, NOT from caller-supplied args. Comments are injected
    # into the next worker's system prompt by ``build_worker_context``
    # as ``**{author}** (timestamp): {body}`` — accepting an
    # ``args["author"]`` override let a worker forge a comment from
    # an authoritative-looking name like ``hermes-system`` and poison
    # the future-worker context with what reads as a system directive.
    # Cross-task commenting itself remains unrestricted (see #19713) —
    # comments are the deliberate handoff channel between tasks.
    author = os.environ.get("HERMES_PROFILE") or "worker"
    board = args.get("board")
    try:
        kb, conn = _connect(board=board)
        try:
            cid = kb.add_comment(conn, tid, author=author, body=str(body))
            return _ok(task_id=tid, comment_id=cid)
        finally:
            conn.close()
    except ValueError as e:
        return tool_error(f"kanban_comment: {e}")
    except Exception as e:
        logger.exception("kanban_comment failed")
        return tool_error(f"kanban_comment: {e}")


def _owner_text_attachment_guard(
    filename: object,
    data: bytes,
    content_type: object,
    *,
    technical_artifact: bool,
) -> Optional[str]:
    """Reject internal references in ordinary owner-visible text artifacts."""
    if technical_artifact:
        return None
    suffix = os.path.splitext(str(filename))[1].lower()
    media_type = str(content_type or "").split(";", 1)[0].strip().lower()
    is_text = (
        media_type.startswith("text/")
        or media_type in _OWNER_TEXT_ATTACHMENT_TYPES
        or suffix in _OWNER_TEXT_ATTACHMENT_SUFFIXES
    )
    if not is_text:
        return None
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return None
    if not any(pattern.search(text) for pattern in _OWNER_INTERNAL_REFERENCE_PATTERNS):
        return None
    return tool_error(
        "owner-visible text attachments cannot contain internal task/run "
        "identifiers, agent/profile names, workspace/storage paths, or commit "
        "SHAs; replace them with descriptive plain-language labels. Set "
        "technical_artifact=true only when this task explicitly requires a "
        "technical/operator artifact that must retain those references"
    )


def _handle_attach(args: dict, **kw) -> str:
    """Attach inline base64 bytes or UTF-8 text to a task.

    Mirrors the dashboard's upload endpoint for the agent surface: decode
    the payload, enforce the shared size cap, write it under the per-task
    attachments dir, and record the metadata row — all via
    ``kanban_db.store_attachment_bytes`` so the three surfaces stay in lockstep.
    """
    from hermes_cli import kanban_db as kb

    delegated_err = _reject_delegated_child_mutation("kanban_attach")
    if delegated_err:
        return delegated_err
    tid = _default_task_id(args.get("task_id"))
    if not tid:
        return tool_error(
            "task_id is required (or set HERMES_KANBAN_TASK in the env)"
        )
    ownership_err = _enforce_worker_task_ownership(tid)
    if ownership_err:
        return ownership_err
    filename = args.get("filename")
    if not filename or not str(filename).strip():
        return tool_error("filename is required")
    content_b64 = args.get("content_base64")
    content_text = args.get("content_text")
    has_base64 = bool(content_b64 and str(content_b64).strip())
    text_value = content_text if isinstance(content_text, str) and content_text else None
    has_text = text_value is not None
    if has_base64 == has_text:
        return tool_error(
            "provide exactly one of content_base64 or content_text"
        )
    if text_value is not None:
        data = text_value.encode("utf-8")
    else:
        import base64
        import binascii

        try:
            data = base64.b64decode(str(content_b64), validate=True)
        except (binascii.Error, ValueError) as e:
            return tool_error(f"content_base64 is not valid base64: {e}")
    content_type = args.get("content_type")
    guard_error = _owner_text_attachment_guard(
        filename,
        data,
        content_type,
        technical_artifact=args.get("technical_artifact") is True,
    )
    if guard_error:
        return guard_error
    board = args.get("board")
    try:
        _, conn = _connect(board=board)
        try:
            att_id = kb.store_attachment_bytes(
                conn,
                tid,
                str(filename),
                data,
                content_type=content_type,
                uploaded_by="agent",
                board=board,
                expected_run_id=_worker_run_id(tid),
            )
            return _ok(task_id=tid, attachment_id=att_id, size=len(data))
        finally:
            conn.close()
    except kb.AttachmentTooLarge as e:
        return tool_error(f"kanban_attach: {e}")
    except ValueError as e:
        return tool_error(f"kanban_attach: {e}")
    except Exception as e:
        logger.exception("kanban_attach failed")
        return tool_error(f"kanban_attach: {e}")


_MAX_ATTACH_URL_REDIRECTS = 5


def _download_url_with_cap(url: str, max_bytes: int) -> tuple[bytes, Optional[str]]:
    """Fetch ``url`` over http(s) with SSRF guarding, capped at ``max_bytes``.

    Every hop — the initial URL and each redirect target — is validated with
    ``tools.url_safety.is_safe_url`` before it is fetched, so a
    model-controlled URL (or a public host 302ing to one) cannot reach
    loopback, private/CGNAT ranges, or cloud metadata endpoints. Redirects
    are followed manually (``follow_redirects=False``) so each Location is
    re-checked, mirroring ``tools.skills_hub._guarded_http_get``.

    Returns ``(data, content_type)``. Raises ``ValueError`` for a non-http(s)
    scheme, an SSRF-blocked target, too many redirects, or a body that
    overruns the cap (the caller maps it to a clean tool error). Reads in
    chunks so an oversize response is rejected without buffering the whole
    thing.
    """
    from urllib.parse import urljoin, urlparse

    import httpx

    from tools.url_safety import is_safe_url

    current_url = url
    for _ in range(_MAX_ATTACH_URL_REDIRECTS + 1):
        scheme = (urlparse(current_url).scheme or "").lower()
        if scheme not in ("http", "https"):
            raise ValueError(
                f"unsupported URL scheme {scheme!r}; only http/https are allowed"
            )
        if not is_safe_url(current_url):
            raise ValueError(
                f"URL blocked by SSRF protection (private/internal address): {current_url}"
            )
        chunks: list[bytes] = []
        total = 0
        with httpx.stream(
            "GET",
            current_url,
            headers={"User-Agent": "hermes-kanban/attach"},
            timeout=30,
            follow_redirects=False,
        ) as resp:
            if resp.is_redirect:
                location = resp.headers.get("location")
                if not location:
                    raise ValueError(f"redirect without Location header from {current_url}")
                current_url = urljoin(current_url, location)
                continue
            resp.raise_for_status()
            content_type = (resp.headers.get("content-type") or "").split(";")[0].strip() or None
            for chunk in resp.iter_bytes(1024 * 1024):
                total += len(chunk)
                if total > max_bytes:
                    raise ValueError(
                        f"attachment exceeds {max_bytes // (1024 * 1024)} MB limit"
                    )
                chunks.append(chunk)
        return b"".join(chunks), content_type
    raise ValueError(f"too many redirects fetching {url}")


def _handle_attach_url(args: dict, **kw) -> str:
    """Attach a file fetched server-side from a URL.

    The agent passes a URL; Hermes downloads it (with the shared size cap)
    and stores it as a real attachment. Useful when the agent has a link
    rather than the bytes. Only http/https URLs are accepted.
    """
    from hermes_cli import kanban_db as kb

    delegated_err = _reject_delegated_child_mutation("kanban_attach_url")
    if delegated_err:
        return delegated_err
    tid = _default_task_id(args.get("task_id"))
    if not tid:
        return tool_error(
            "task_id is required (or set HERMES_KANBAN_TASK in the env)"
        )
    ownership_err = _enforce_worker_task_ownership(tid)
    if ownership_err:
        return ownership_err
    url = args.get("url")
    if not url or not str(url).strip():
        return tool_error("url is required")
    url = str(url).strip()
    filename = args.get("filename") or args.get("title")
    if not filename or not str(filename).strip():
        # Derive a name from the URL path's leaf component.
        from urllib.parse import unquote, urlparse
        leaf = unquote(urlparse(url).path.rsplit("/", 1)[-1]).strip()
        filename = leaf or "download"
    content_type = args.get("content_type")
    board = args.get("board")
    try:
        data, fetched_ct = _download_url_with_cap(url, kb.KANBAN_ATTACHMENT_MAX_BYTES)
    except ValueError as e:
        return tool_error(f"kanban_attach_url: {e}")
    except Exception as e:
        logger.exception("kanban_attach_url download failed")
        return tool_error(f"kanban_attach_url: failed to fetch {url}: {e}")
    effective_content_type = content_type or fetched_ct
    guard_error = _owner_text_attachment_guard(
        filename,
        data,
        effective_content_type,
        technical_artifact=args.get("technical_artifact") is True,
    )
    if guard_error:
        return guard_error
    try:
        _, conn = _connect(board=board)
        try:
            att_id = kb.store_attachment_bytes(
                conn,
                tid,
                str(filename),
                data,
                content_type=effective_content_type,
                uploaded_by="agent",
                board=board,
                expected_run_id=_worker_run_id(tid),
            )
            return _ok(task_id=tid, attachment_id=att_id, size=len(data))
        finally:
            conn.close()
    except kb.AttachmentTooLarge as e:
        return tool_error(f"kanban_attach_url: {e}")
    except ValueError as e:
        return tool_error(f"kanban_attach_url: {e}")
    except Exception as e:
        logger.exception("kanban_attach_url failed")
        return tool_error(f"kanban_attach_url: {e}")


def _handle_attachments(args: dict, **kw) -> str:
    """List a task's attachments (read-only; no ownership restriction)."""
    if refusal := _review_task_refusal("kanban_attachments"):
        return refusal
    tid = _default_task_id(args.get("task_id"))
    if not tid:
        return tool_error(
            "task_id is required (or set HERMES_KANBAN_TASK in the env)"
        )
    board = args.get("board")
    try:
        kb, conn = _connect(board=board)
        try:
            if kb.get_task(conn, tid) is None:
                return tool_error(f"task {tid} not found")
            atts = kb.list_attachments(conn, tid)
            return json.dumps({
                "ok": True,
                "task_id": tid,
                "attachments": [
                    {
                        "id": a.id,
                        "filename": a.filename,
                        "content_type": a.content_type,
                        "size": a.size,
                        "uploaded_by": a.uploaded_by,
                        "stored_path": a.stored_path,
                        "created_at": a.created_at,
                    }
                    for a in atts
                ],
            })
        finally:
            conn.close()
    except ValueError as e:
        return tool_error(f"kanban_attachments: {e}")
    except Exception as e:
        logger.exception("kanban_attachments failed")
        return tool_error(f"kanban_attachments: {e}")


# Bounded-window read caps. The window is capped in characters so this tool's
# own response can never become the oversized record it exists to page through.
_KANBAN_READ_DEFAULT_LIMIT = 4000
_KANBAN_READ_MAX_LIMIT = 10000


def _read_window_int(args: dict, name: str, default: int) -> int:
    """Coerce an offset/limit arg, rejecting anything non-integral."""
    value = args.get(name)
    if value is None or value == "":
        return default
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError(f"{name} must be an integer")
    try:
        return int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be an integer")


_PAGE_FILE_SUFFIXES = (".html", ".htm")
_PAGE_FILE_WRAP_SOURCE = "browser_page_file"
# The shared wrapper leaves a string under 32 chars bare, so take its frame around a 32-char slot.
_PAGE_FILE_SLOT = "\x00" * 32


def _wrap_page_file(text: str) -> str:
    """Put ``text`` inside the untrusted-data block the design browser uses."""
    frame = _maybe_wrap_untrusted(_PAGE_FILE_WRAP_SOURCE, _PAGE_FILE_SLOT)
    head, tail = frame.split(_PAGE_FILE_SLOT)
    return head + _neutralize_delimiters(text) + tail


def _handle_read(args: dict, **kw) -> str:
    """Return a bounded character window of this task's attachment, body or record.

    Read-only counterpart to the attachment listing: that names a file and
    its path, this hands back the text itself in slices the caller controls,
    so a worker with no general file-reading tool can still follow the
    pointer. ``attachment_id`` selects an attachment of this task, of a task
    its current run depends on, or of a direct child, on the same board;
    ``record`` selects the text ``kanban_show`` returns; omitting both reads
    the task body. Storage identity and path containment
    are enforced by the same ``read_attachment_bytes`` the download path
    already uses, so this can never read outside the attachments directory.
    """
    if refusal := _review_task_refusal("kanban_read"):
        return refusal
    from hermes_cli import kanban_db as kb
    tid = _default_task_id(args.get("task_id"))
    if not tid:
        return tool_error(
            "task_id is required (or set HERMES_KANBAN_TASK in the env)"
        )
    ownership_err = _enforce_worker_task_ownership(tid)
    if ownership_err:
        return ownership_err
    board = args.get("board")
    try:
        offset = _read_window_int(args, "offset", 0)
        limit = _read_window_int(args, "limit", _KANBAN_READ_DEFAULT_LIMIT)
    except ValueError as e:
        return tool_error(f"kanban_read: {e}")
    if offset < 0:
        return tool_error(f"kanban_read: offset must be >= 0 (got {offset})")
    if limit < 1 or limit > _KANBAN_READ_MAX_LIMIT:
        return tool_error(
            f"kanban_read: limit must be between 1 and "
            f"{_KANBAN_READ_MAX_LIMIT} (got {limit})"
        )
    att_id = args.get("attachment_id")
    record, record_err = _parse_bool_arg(args, "record")
    if record_err:
        return tool_error(f"kanban_read: {record_err}")
    if record and att_id is not None:
        return tool_error(
            "kanban_read: record and attachment_id cannot be combined; "
            "name one or the other"
        )
    try:
        _, conn = _connect(board=board)
        try:
            task = kb.get_task(conn, tid)
            if task is None:
                return tool_error(f"task {tid} not found")
            if record:
                source = "record"
                att_id_out = None
                filename = None
                text = build_record_text(kb, conn, task, tid)
            elif att_id is None:
                source = "body"
                att_id_out = None
                filename = None
                text = task.body or ""
            else:
                try:
                    att_key = int(att_id)
                except (TypeError, ValueError):
                    return tool_error(
                        f"kanban_read: attachment_id must be an integer "
                        f"(got {att_id!r})"
                    )
                att = kb.get_attachment(conn, att_key)
                if att is None or att.task_id not in (
                    tid,
                    *kb.claimed_artifact_input_ids(conn, tid, task.current_run_id),
                    *kb.child_ids(conn, tid),
                ):
                    return tool_error(
                        f"attachment {att_key} not found on task {tid}"
                    )
                source = "attachment"
                att_id_out = att.id
                filename = att.filename
                text = kb.read_attachment_bytes(att, board=board).decode(
                    "utf-8", errors="replace"
                )
        finally:
            conn.close()
    except ValueError as e:
        # Invalid board slug, or the download path's own storage-identity /
        # path-containment refusal.
        return tool_error(f"kanban_read: {e}")
    except Exception as e:
        logger.exception("kanban_read failed")
        return tool_error(f"kanban_read: {e}")

    total = len(text)
    if offset > total:
        return tool_error(
            f"kanban_read: offset {offset} is past the end of the content "
            f"(total {total})"
        )
    window = text[offset:offset + limit]
    page_file = source == "attachment" and filename.lower().endswith(_PAGE_FILE_SUFFIXES)
    return _ok(
        task_id=tid,
        source=source,
        attachment_id=att_id_out,
        filename=filename,
        offset=offset,
        limit=limit,
        returned=len(window),
        total=total,
        has_more=(offset + len(window)) < total,
        content=_wrap_page_file(window) if page_file else window,
    )


def _handle_create(args: dict, **kw) -> str:
    """Create a child task. Orchestrator workers use this to fan out.

    ``parents`` can be a list of task ids; dependency-gated promotion
    works as usual.
    """
    delegated_err = _reject_delegated_child_mutation("kanban_create")
    if delegated_err:
        return delegated_err
    title = args.get("title")
    if not title or not str(title).strip():
        return tool_error("title is required")
    assignee = args.get("assignee")
    if not assignee:
        return tool_error(
            "assignee is required — name the profile that should execute this "
            "task (the dispatcher will only spawn tasks with an assignee)"
        )
    body = args.get("body")
    parents = args.get("parents") or []
    tenant = args.get("tenant") or os.environ.get("HERMES_TENANT")
    # Stamp the originating session id when the agent loop runs under
    # ACP (which sets HERMES_SESSION_ID before invoking tools). NULL on
    # CLI / dashboard paths and on legacy hosts that don't set the env.
    # Prefer the request-scoped api_server origin binding: HERMES_SESSION_ID
    # is clobbered with a subagent's internal id whenever a child agent is
    # constructed in-process (agent_init calls set_current_session_id), which
    # would stamp — and later wake — the wrong session.
    from tools.async_delegation import _current_origin_session_id

    session_id = (
        args.get("session_id")
        or _current_origin_session_id()
        or os.environ.get("HERMES_SESSION_ID")
    )
    priority = args.get("priority")
    # Resolve workspace. Workspace sharing is always explicit: omitted fields
    # mean a fresh scratch workspace, even when a dispatcher-spawned worker
    # creates the task. Reusing a parent's literal path would let a child
    # mutate review evidence or race the parent's checkout (#67567).
    #
    # Project identity is the one safe context to inherit implicitly. The DB
    # resolves a project-linked scratch request into a fresh per-task worktree,
    # preserving the repository/branch convention without sharing a checkout.
    workspace_kind = args.get("workspace_kind")
    workspace_path = args.get("workspace_path")
    project_id = args.get("project") or args.get("project_id")
    project_source_task_id = None
    # An explicit worktree is still safe to inherit from the current Project:
    # project inheritance creates a fresh task-id-keyed checkout, never shares
    # the parent's literal path. Explicit dir/scratch requests remain isolated.
    _inherit_project = workspace_path is None and workspace_kind in {None, "worktree"}
    if workspace_kind is None:
        workspace_kind = "scratch"
    triage, bool_error = _parse_bool_arg(args, "triage")
    if bool_error:
        return tool_error(bool_error)
    idempotency_key = args.get("idempotency_key")
    max_runtime_seconds = args.get("max_runtime_seconds")
    # Validated by the one card writer (create_task), so a bad tier is refused
    # before anything is written.
    risk_tier = args.get("risk_tier")
    initial_status = args.get("initial_status") or "running"
    skills = args.get("skills")
    if isinstance(skills, str):
        # Accept a single skill name as a string for convenience.
        skills = [skills]
    if skills is not None and not isinstance(skills, (list, tuple)):
        return tool_error(
            f"skills must be a list of skill names, got {type(skills).__name__}"
        )
    goal_mode, goal_bool_error = _parse_bool_arg(args, "goal_mode")
    if goal_bool_error:
        return tool_error(goal_bool_error)
    goal_max_turns = args.get("goal_max_turns")
    owned_paths = args.get("owned_paths")
    if owned_paths is not None and not isinstance(owned_paths, (list, tuple)):
        return tool_error(
            f"owned_paths must be a list of repository-relative paths, got {type(owned_paths).__name__}"
        )
    integrates_parent_heads, integration_bool_error = _parse_bool_arg(
        args, "integrates_parent_heads"
    )
    if integration_bool_error:
        return tool_error(integration_bool_error)
    model_override = args.get("model")
    provider_override = args.get("provider")
    if isinstance(parents, str):
        parents = [parents]
    if not isinstance(parents, (list, tuple)):
        return tool_error(
            f"parents must be a list of task ids, got {type(parents).__name__}"
        )
    board = args.get("board")
    try:
        # The one bootstrap entry point in this module: on a fresh install
        # nothing else has initialized the board, and `kanban_create` is the
        # first thing an agent reaches for. Everything else here opens only.
        kb, conn = _connect(board=board, create=True)
        try:
            _self_tid = os.environ.get("HERMES_KANBAN_TASK")
            _self_task = kb.get_task(conn, _self_tid) if _self_tid else None
            # A project link is safe to inherit because ``create_task`` turns
            # it into a fresh per-task worktree. Never inherit the parent's
            # literal workspace kind/path; directory sharing must be explicit.
            if _inherit_project and project_id is None:
                if _self_task is not None and _self_task.project_id:
                    project_id = _self_task.project_id
                    project_source_task_id = _self_task.id
            # On an owner-governed board the route is never hand-set: the
            # Raphael model policy pins provider, model and effort from the
            # task class, exactly as the owner-approved creation path does.
            route_fields: dict = {
                "model_override": model_override,
                "provider_override": provider_override,
            }
            effective_board = _board_of_connection(kb, conn)
            requested_board = kb._normalize_board_slug(board)
            if requested_board and requested_board != effective_board:
                return tool_error(
                    f"kanban_create: board '{requested_board}' does not match the board "
                    f"database this worker is pinned to ('{effective_board or 'a file outside the boards tree'}')"
                )
            governed_board = kb._board_owner_project_id(effective_board)
            if risk_tier is not None and governed_board is None:
                return tool_error(
                    "kanban_create: risk_tier is accepted only on an "
                    "owner-governed board"
                )
            if governed_board is not None:
                if model_override or provider_override:
                    return tool_error(
                        "kanban_create: 'model' and 'provider' are not accepted on an "
                        "owner-governed board; the route is pinned by the Raphael model "
                        "policy from execution_tier"
                    )
                tier = (
                    args.get("execution_tier")
                    or (_self_task.execution_tier if _self_task is not None else None)
                    or "routine"
                )
                from hermes_cli.owner_workspace import (
                    OwnerWorkspaceError,
                    _resolved_route_pin,
                )
                try:
                    route_fields = _resolved_route_pin(str(assignee), tier, "execution_tier")
                except OwnerWorkspaceError as exc:
                    return tool_error(f"kanban_create: {exc.message}")
            elif provider_override and not model_override:
                return tool_error("'provider' requires 'model' to be set as well")
            new_tid = kb.create_task(
                conn,
                title=str(title).strip(),
                body=body,
                assignee=str(assignee),
                parents=tuple(parents),
                tenant=tenant,
                priority=int(priority) if priority is not None else 0,
                workspace_kind=str(workspace_kind),
                workspace_path=workspace_path,
                project_id=project_id,
                project_source_task_id=project_source_task_id,
                owned_paths=owned_paths,
                integrates_parent_heads=integrates_parent_heads,
                triage=triage,
                idempotency_key=idempotency_key,
                max_runtime_seconds=(
                    int(max_runtime_seconds)
                    if max_runtime_seconds is not None else None
                ),
                skills=skills,
                goal_mode=goal_mode,
                goal_max_turns=(
                    int(goal_max_turns) if goal_max_turns is not None else None
                ),
                initial_status=str(initial_status),
                created_by=os.environ.get("HERMES_PROFILE") or "worker",
                session_id=session_id,
                risk_tier=risk_tier,
                **route_fields,
            )
            new_task = kb.get_task(conn, new_tid)
            subscribed = _maybe_auto_subscribe(conn, new_tid)
            return _ok(
                task_id=new_tid,
                status=new_task.status if new_task else None,
                execution_tier=new_task.execution_tier if new_task else None,
                route_pinned=bool(new_task.model_policy_lock) if new_task else False,
                risk_tier=new_task.risk_tier if new_task else None,
                reasoning_effort=new_task.reasoning_effort if new_task else None,
                max_runtime_seconds=(
                    new_task.max_runtime_seconds if new_task else None
                ),
                workspace_kind=new_task.workspace_kind if new_task else None,
                workspace_path=new_task.workspace_path if new_task else None,
                project_id=new_task.project_id if new_task else None,
                owned_paths=new_task.owned_paths if new_task else None,
                integrates_parent_heads=(
                    new_task.integrates_parent_heads if new_task else False
                ),
                subscribed=subscribed,
            )
        finally:
            conn.close()
    except ValueError as e:
        return tool_error(f"kanban_create: {e}")
    except Exception as e:
        logger.exception("kanban_create failed")
        return tool_error(f"kanban_create: {e}")


def _maybe_auto_subscribe(conn: Any, task_id: str) -> bool:
    """Auto-subscribe the calling session to task completion / block events.

    Returns True if a subscription row was written, False otherwise (no
    session context, config gate disabled, or best-effort failure). The
    caller surfaces this in the ``subscribed`` field of the kanban_create
    response so an orchestrator can decide whether to fall back to an
    explicit ``kanban_notify-subscribe`` or to polling.

    Gated by ``kanban.auto_subscribe_on_create`` in config.yaml (default
    True). Disable to mirror pre-feature behaviour, e.g. when the
    originating user/chat opted out via the per-platform notification
    toggle (see ``hermes dashboard``).

    Subscription paths:

    - **Gateway** (telegram/discord/slack/etc): ``HERMES_SESSION_PLATFORM``,
      ``HERMES_SESSION_CHAT_ID``, and ``HERMES_SESSION_CHAT_TYPE`` are set in
      ContextVars by the messaging gateway before agent dispatch. The
      notification poller already keys off these, so we just register a row.

    - **TUI** (herm desktop / herm TUI): the platform/chat_id ContextVars
      are intentionally cleared (TUI is a single-channel local UI, not
      a multi-tenant chat surface), but the agent subprocess inherits
      ``HERMES_SESSION_KEY`` from the parent session. We subscribe with
      ``platform="tui"`` and ``chat_id=<key>``; the TUI notification
      poller (``tui_gateway/server.py``) reads ``kanban_notify_subs``
      for these rows and posts the completion message into the running
      session.

    - **CLI / cron / test / unattached**: no persistent delivery channel,
      no-op.

    Failure mode: any exception inside the function is logged at WARNING
    with the offending exception + diagnostic env vars and swallowed.
    We never want a notification bookkeeping failure to fail the
    kanban_create that the agent is mid-conversation about.
    """
    try:
        cfg = load_config()
        if not cfg_get(cfg, "kanban", "auto_subscribe_on_create", default=True):
            return False
    except Exception:
        # If config can't load we still default to True — this is the
        # user-friendly behaviour that mirrors the pre-gate implementation.
        pass

    platform = ""
    chat_id = ""
    try:
        from gateway.session_context import get_session_env
        platform = get_session_env("HERMES_SESSION_PLATFORM", "")
        chat_id = get_session_env("HERMES_SESSION_CHAT_ID", "")
        if not platform or not chat_id:
            # TUI / desktop fallback: platform/chat_id ContextVars are
            # cleared for TUI sessions, but the parent process exports
            # HERMES_SESSION_KEY into the subprocess env. Treat that
            # as a "tui" subscription so the TUI notification poller
            # (tui_gateway/server.py) can pick it up.
            #
            # HERMES_SESSION_ID is intentionally NOT a fallback here:
            # it is set by ACP / the agent subprocess for telemetry
            # regardless of whether the parent is a TUI or a CLI, so
            # treating it as a notification target would auto-subscribe
            # every CLI invocation, which is exactly the over-eager
            # behaviour that got #19718 reverted upstream. The TUI
            # poller keys on HERMES_SESSION_KEY.
            session_key = (
                get_session_env("HERMES_SESSION_KEY", "")
                or os.environ.get("HERMES_SESSION_KEY", "")
            )
            if not session_key:
                return False  # CLI / cron / test — no persistent channel
            platform = "tui"
            chat_id = session_key
        is_gateway_session = platform != "tui"
        chat_type = get_session_env("HERMES_SESSION_CHAT_TYPE", "") or None
        delivery_mode = "notify+wake" if is_gateway_session else None
        thread_id = get_session_env("HERMES_SESSION_THREAD_ID", "") or None
        user_id = get_session_env("HERMES_SESSION_USER_ID", "") or None
        user_id_alt = get_session_env("HERMES_SESSION_USER_ID_ALT", "") or None
        message_id = get_session_env("HERMES_SESSION_MESSAGE_ID", "") or ""
        notifier_profile = (
            get_session_env("HERMES_SESSION_PROFILE", "")
            or os.environ.get("HERMES_PROFILE")
        )
        if not notifier_profile:
            try:
                from hermes_cli.profiles import get_active_profile_name
                notifier_profile = get_active_profile_name() or "default"
            except Exception:
                notifier_profile = "default"
        delivery_metadata: dict[str, Any] = {}
        if thread_id:
            delivery_metadata["thread_id"] = thread_id
        if chat_type:
            delivery_metadata["chat_type"] = chat_type
        if (
            platform.lower() == "telegram"
            and thread_id
            and (chat_type or "").lower() in {"dm", "direct", "private"}
        ):
            delivery_metadata["telegram_dm_topic_reply_fallback"] = True
            if str(thread_id) not in {"", "1"}:
                delivery_metadata["direct_messages_topic_id"] = str(thread_id)
            if message_id:
                delivery_metadata["telegram_reply_to_message_id"] = str(message_id)

        # Lazy-import to keep the module-level dependency light
        from hermes_cli import kanban_db as _kb
        _kb.add_notify_sub(
            conn, task_id=task_id,
            platform=platform, chat_id=chat_id,
            thread_id=thread_id, user_id=user_id, user_id_alt=user_id_alt,
            chat_type=chat_type,
            notifier_profile=notifier_profile,
            delivery_mode=delivery_mode,
            delivery_metadata=delivery_metadata or None,
        )
        return True
    except Exception as _exc:
        logger.warning(
            "_maybe_auto_subscribe failed: %r (platform=%r key_set=%r)",
            _exc, platform, bool(chat_id),
        )
        return False


def _handle_unblock(args: dict, **kw) -> str:
    """Transition a blocked task to ready, or todo while parents remain open."""
    delegated_err = _reject_delegated_child_mutation("kanban_unblock")
    if delegated_err:
        return delegated_err
    guard = _require_orchestrator_tool("kanban_unblock")
    if guard:
        return guard
    tid = args.get("task_id")
    if not tid:
        return tool_error("task_id is required")
    ownership_err = _enforce_worker_task_ownership(str(tid))
    if ownership_err:
        return ownership_err
    board = args.get("board")
    try:
        kb, conn = _connect(board=board)
        try:
            ok = kb.unblock_task(conn, str(tid))
            if not ok:
                return tool_error(f"could not unblock {tid} (not blocked or unknown)")
            task = kb.get_task(conn, str(tid))
            return _ok(task_id=str(tid), status=task.status if task else None)
        finally:
            conn.close()
    except ValueError as e:
        return tool_error(f"kanban_unblock: {e}")
    except Exception as e:
        logger.exception("kanban_unblock failed")
        return tool_error(f"kanban_unblock: {e}")


def _handle_link(args: dict, **kw) -> str:
    """Add a parent→child dependency edge after the fact."""
    delegated_err = _reject_delegated_child_mutation("kanban_link")
    if delegated_err:
        return delegated_err
    parent_id = args.get("parent_id")
    child_id = args.get("child_id")
    if not parent_id or not child_id:
        return tool_error("both parent_id and child_id are required")
    board = args.get("board")
    try:
        kb, conn = _connect(board=board)
        try:
            kb.link_tasks(conn, parent_id=parent_id, child_id=child_id)
            return _ok(parent_id=parent_id, child_id=child_id)
        finally:
            conn.close()
    except ValueError as e:
        # Covers cycle + self-parent rejections
        return tool_error(f"kanban_link: {e}")
    except Exception as e:
        logger.exception("kanban_link failed")
        return tool_error(f"kanban_link: {e}")


def _handle_recommend(args: dict, **kw) -> str:
    """Publish one non-actionable capability recommendation for owner review.

    Everything that decides *who and what this is about* comes from trusted
    server state, never from the model: the task from ``HERMES_KANBAN_TASK``,
    the board from the pinned ``_connect()`` resolution, the project from that
    task's row, and the target profile from the task's assignee — which must
    equal the active profile, so a worker can only ever recommend for itself.
    The model supplies only the opaque advice payload (kind/subject/label/
    rationale), and the response echoes back scope, never the display text.
    """
    guard_err = _review_task_refusal("kanban_recommend") or _require_recommendation_worker("kanban_recommend")
    if guard_err:
        return guard_err
    tid = os.environ.get("HERMES_KANBAN_TASK")
    kind = str(args.get("kind") or "").strip()
    try:
        kb, conn = _connect()
        try:
            if kind not in kb.VALID_RECOMMENDATION_KINDS:
                return tool_error(
                    "kanban_recommend: kind must be one of "
                    f"{sorted(kb.VALID_RECOMMENDATION_KINDS)}"
                )
            # get_task only ever resolves ordinary work tasks; a recommendation
            # card can never be the seat a recommendation is published from.
            task = kb.get_task(conn, tid)
            if task is None:
                return tool_error(
                    f"kanban_recommend refused: task {tid} not found on this "
                    "board; nothing trustworthy to derive scope from."
                )
            project_id = (task.project_id or "").strip()
            if not project_id:
                return tool_error(
                    f"kanban_recommend refused: task {tid} has no project_id. "
                    "Owner review is scoped per project; an unscoped "
                    "recommendation has no reviewer."
                )
            assignee = _normalize_profile(task.assignee)
            if not assignee:
                return tool_error(
                    f"kanban_recommend refused: task {tid} has no assignee, so "
                    "there is no target profile to recommend for."
                )
            from hermes_cli.profiles import (
                get_active_profile_name,
                normalize_profile_name,
            )

            target_profile = normalize_profile_name(assignee)
            active_profile = normalize_profile_name(get_active_profile_name())
            if active_profile != target_profile:
                return tool_error(
                    f"kanban_recommend refused: active profile "
                    f"{active_profile!r} does not own task {tid} (assigned to "
                    f"{target_profile!r}). A worker may only recommend "
                    "capabilities for itself."
                )
            rec_id = kb.create_recommendation(
                conn,
                project_id=project_id,
                target_profile=target_profile,
                recommendation_kind=kind,
                recommendation_subject_id=args.get("subject_id"),
                recommendation_label=args.get("label"),
                recommendation_rationale=args.get("rationale"),
                recommendation_evidence=args.get("evidence"),
                # Fixed, server-derived provenance: the identity that observed
                # the gap and the task it was observed under. The model cannot
                # forge either, and the ref is excluded from dedup identity so a
                # later task cannot re-raise the same advice.
                provenance_authority=f"hermes-profile:{active_profile}",
                provenance_ref=f"kanban-task:{tid}",
                provenance_observed_at=int(time.time()),
            )
            return _ok(
                recommendation_id=rec_id,
                kind=kind,
                project_id=project_id,
                target_profile=target_profile,
                status="review",
                review_policy="owner",
            )
        finally:
            conn.close()
    except ValueError as e:
        # Bounds / blank-field rejections from create_recommendation. These name
        # the offending field, never its (possibly secret-bearing) value.
        return tool_error(f"kanban_recommend: {e}")
    except Exception as e:
        logger.exception("kanban_recommend failed")
        return tool_error(f"kanban_recommend: {e}")


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

_DESC_TASK_ID_DEFAULT = (
    "Task id. If omitted, defaults to HERMES_KANBAN_TASK from the env "
    "(the task the dispatcher spawned you to work on)."
)

_DESC_BOARD = (
    "Kanban board slug to target. When omitted, the call resolves the "
    "active board the usual way: HERMES_KANBAN_DB env → "
    "HERMES_KANBAN_BOARD env → the 'current' symlink under the kanban "
    "home → 'default'. Pass an explicit slug only when the caller (e.g. "
    "a Telegram routing layer) needs to override the env-pinned active "
    "board for this one call."
)


def _board_schema_prop() -> dict[str, str]:
    """Schema fragment for the optional ``board`` parameter.

    Centralised so a future tweak to the description / validation hint
    only has to land in one place.
    """
    return {"type": "string", "description": _DESC_BOARD}

KANBAN_SHOW_SCHEMA = {
    "name": "kanban_show",
    "description": (
        "Read a task's full state — title, body, assignee, parent task "
        "handoffs, your prior attempts on this task if any, comments, "
        "and recent events. Use this to (re)orient yourself before "
        "starting work, especially on retries. The response includes a "
        "pre-formatted ``worker_context`` string suitable for inclusion "
        "verbatim in your reasoning. A result too large to show inline "
        "can be read in windows with ``kanban_read`` and ``record`` set."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "task_id": {
                "type": "string",
                "description": _DESC_TASK_ID_DEFAULT,
            },
            "board": _board_schema_prop(),
        },
        "required": [],
    },
}

KANBAN_LIST_SCHEMA = {
    "name": "kanban_list",
    "description": (
        "List Kanban task summaries so an orchestrator profile can discover "
        "work to route. Supports the same core filters as the CLI: assignee, "
        "status, tenant, include_archived, and limit. Returns compact rows "
        "with ids, title, status, assignee, priority, parent/child ids, and "
        "counts. Bounded to 50 rows by default, 200 max, with truncation "
        "metadata. Also recomputes ready tasks before listing, matching the "
        "CLI. Orchestrator-only — dispatcher-spawned task workers never see "
        "this tool."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "assignee": {
                "type": "string",
                "description": "Optional assignee/profile filter.",
            },
            "status": {
                "type": "string",
                "enum": [
                    "triage", "todo", "ready", "running",
                    "blocked", "done", "archived",
                ],
                "description": "Optional task status filter.",
            },
            "tenant": {
                "type": "string",
                "description": "Optional tenant/project namespace filter.",
            },
            "include_archived": {
                "type": "boolean",
                "description": "Include archived tasks. Defaults to false.",
            },
            "limit": {
                "type": "integer",
                "description": "Optional maximum rows to return (default 50, max 200).",
            },
            "board": _board_schema_prop(),
        },
        "required": [],
    },
}

KANBAN_COMPLETE_SCHEMA = {
    "name": "kanban_complete",
    "description": (
        "Mark your current task done with a structured handoff for "
        "downstream workers and humans. Prefer ``summary`` for a "
        "human-readable 1-3 sentence description of what you did; put "
        "machine-readable facts in ``metadata`` (changed_files, "
        "tests_run, decisions, findings, etc). At least one of "
        "``summary`` or ``result`` is required. If you created new "
        "tasks via ``kanban_create`` during this run, list their ids "
        "in ``created_cards`` — the kernel verifies them so phantom "
        "references are caught before they leak into downstream "
        "automation. If you produced deliverable files (charts, PDFs, "
        "spreadsheets, generated images), list their absolute paths "
        "in ``artifacts`` — the gateway notifier will upload them as "
        "native attachments to the human who subscribed to the task, "
        "so the deliverable lands in their chat alongside the summary "
        "instead of being a path they have to fetch by hand. A remote "
        "sandbox that cannot access its host worktree may attach one "
        "technical .patch and pass its id as patch_attachment_id; the "
        "trusted kernel applies, scope-checks, and commits it."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "task_id": {
                "type": "string",
                "description": _DESC_TASK_ID_DEFAULT,
            },
            "summary": {
                "type": "string",
                "description": (
                    "Human-readable handoff, 1-3 sentences. Appears in "
                    "Run History on the dashboard and in downstream "
                    "workers' context."
                ),
            },
            "metadata": {
                "type": "object",
                "description": (
                    "Free-form dict of structured facts about this "
                    "attempt — {\"changed_files\": [...], \"tests_run\": 12, "
                    "\"findings\": [...]}. Surfaced to downstream "
                    "workers alongside ``summary``."
                ),
            },
            "result": {
                "type": "string",
                "description": (
                    "Short result log line (legacy field, maps to "
                    "task.result). Use ``summary`` instead when "
                    "possible; this exists for compatibility with "
                    "callers that still set --result on the CLI."
                ),
            },
            "created_cards": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Optional structured manifest of task ids you "
                    "created via ``kanban_create`` during this run. "
                    "The kernel verifies each id exists and was "
                    "created by this worker's profile; any phantom "
                    "id blocks the completion with an error listing "
                    "what went wrong (auditable in the task's events). "
                    "Only list ids you got back from a successful "
                    "``kanban_create`` call — do not invent or "
                    "remember ids from prose. Omit the field if you "
                    "did not create any cards."
                ),
            },
            "artifacts": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Optional list of absolute paths to deliverable "
                    "files you produced during this run — generated "
                    "charts, PDFs, spreadsheets, images, archives. "
                    "Examples: [\"/tmp/q3-revenue.png\", "
                    "\"/tmp/report.pdf\"]. The gateway notifier "
                    "uploads each path as a native attachment to the "
                    "subscribed chat (images embed inline, everything "
                    "else uploads as a file) so the deliverable "
                    "lands with the completion notification. Skip "
                    "intermediate scratch files and references that "
                    "are not the deliverable. The path must exist "
                    "on disk at completion. Files inside a managed scratch "
                    "workspace are copied to durable task attachments before "
                    "cleanup; a missing declared scratch artifact keeps the "
                    "task in-flight so you can fix the path and retry."
                ),
            },
            "patch_attachment_id": {
                "type": "integer",
                "description": (
                    "Optional id returned by kanban_attach for one technical "
                    ".patch produced during this active run. Use only when "
                    "your remote sandbox cannot access the isolated host "
                    "worktree. The kernel validates ownership, run freshness, "
                    "hash, declared owned_paths, and git state before it "
                    "commits anything; failure leaves the task in-flight."
                ),
            },
            "merge_parent_heads": {
                "type": "boolean",
                "description": (
                    "For an integration task declared with "
                    "integrates_parent_heads=true, ask the trusted kernel to "
                    "merge every exact current mutating parent head before "
                    "applying the optional patch. Parent ids or commits are "
                    "never accepted from worker prose."
                ),
            },
            "board": _board_schema_prop(),
        },
        "required": [],
    },
}

KANBAN_BLOCK_SCHEMA = {
    "name": "kanban_block",
    "description": (
        "On your assigned card, ask the owner one plain question with kanban_ask_owner and two to four "
        "choices when possible, or use capability for a missing tool, folder, account or machine. "
        "Set ``kind`` to say which: 'dependency' (waiting on another task — "
        "goes to todo and auto-resumes when that task finishes, no human "
        "needed), 'needs_input' (you need a human decision/answer), "
        "'capability' (a hard wall: no access, missing credentials, an action "
        "no agent can do), or 'transient' (a flaky failure that may clear). "
        "``reason`` is shown to the human on the board. If a task keeps "
        "getting unblocked and re-blocked for the same reason, it is "
        "auto-escalated to triage. Use for genuine blockers only — don't "
        "block on things you can resolve yourself."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "task_id": {
                "type": "string",
                "description": _DESC_TASK_ID_DEFAULT,
            },
            "reason": {
                "type": "string",
                "description": (
                    "What you need answered or what stopped you, in one or "
                    "two sentences. Don't paste the whole conversation; the "
                    "human has the board and can ask follow-ups via comments."
                ),
            },
            "kind": {
                "type": "string",
                "enum": ["dependency", "needs_input", "capability", "transient"],
                "description": (
                    "Why you're blocked. 'dependency' waits in todo and "
                    "resumes automatically; the others surface to a human. "
                    "Omit only if none apply."
                ),
            },
            "board": _board_schema_prop(),
        },
        "required": ["reason"],
    },
}

KANBAN_REQUEST_REVIEW_SCHEMA = {
    "name": "kanban_request_review",
    "description": (
        "Hand the task off for review: implementation, self-review, and "
        "verification are complete and you want a human (or reviewer) to "
        "look before it is marked done. Moves the task to the 'review' "
        "column and notifies the subscriber. Unlike ``kanban_block`` this is "
        "NOT a blocker — it never counts toward unblock-loop detection, so a "
        "task can cycle through review across follow-ups without ever being "
        "falsely escalated to triage. Use this instead of blocking with a "
        "free-form 'review-required:' reason."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "task_id": {
                "type": "string",
                "description": _DESC_TASK_ID_DEFAULT,
            },
            "summary": {
                "type": "string",
                "description": (
                    "What was implemented and how it was verified, in one or "
                    "two sentences — shown to the reviewer. Don't paste "
                    "the whole diff; the reviewer has the board and the PR."
                ),
            },
            "reviewer": {
                "type": "string",
                "description": (
                    "Optional reviewer profile. When provided, the task is "
                    "reassigned to that profile before review dispatch."
                ),
            },
            "metadata": {
                "type": "object",
                "description": (
                    "Optional structured handoff facts for the reviewer, such "
                    "as changed_files, tests_run, commit, or decisions."
                ),
                "additionalProperties": True,
            },
            "board": _board_schema_prop(),
        },
        "required": ["summary"],
    },
}

KANBAN_REQUEST_CHANGES_SCHEMA = {
    "name": "kanban_request_changes",
    "description": (
        "Reviewer verdict: return the current review run to the original "
        "implementer with concrete required changes. This closes the review "
        "run, reapplies parent dependency gating, and requeues the task without "
        "using block-loop accounting. Only use from a task claimed from the "
        "review column; use kanban_block only for a genuine external blocker."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "task_id": {
                "type": "string",
                "description": _DESC_TASK_ID_DEFAULT,
            },
            "reason": {
                "type": "string",
                "description": (
                    "Specific, actionable changes the implementer must make "
                    "before requesting another review."
                ),
            },
            "board": _board_schema_prop(),
        },
        "required": ["reason"],
    },
}

KANBAN_REVIEW_FINDINGS_SCHEMA = {
    "name": "kanban_review_findings",
    "description": (
        "Reviewer verdict: submit a typed findings document — the sole "
        "handback path for a run claimed from the review lane. An "
        "explicitly EMPTY findings array is the only thing that approves "
        "the task; any non-empty list hands the run back to the original "
        "implementer with concrete required changes. Each finding needs "
        "severity (one of blocking, major, minor), file, lines, problem, "
        "impact, smallest_fix, and candidate_digest. The candidate is "
        "always fixed by the kernel at review handover: the repository "
        "head it parked or, for a task that owns no paths and parked no "
        "head, the handover record itself — omit candidate_digest to use "
        "it, or pass it back verbatim; a digest that disagrees with it is "
        "refused (a finding's wrong digest is refused naming the right "
        "one), and a task that owns paths but has no kernel-parked head "
        "cannot be reviewed through this tool at all. Reporting the SAME "
        "findings against an "
        "unchanged candidate twice in a row blocks the task for an owner "
        "decision instead of re-running the implementer. Only valid from a "
        "task claimed from the review column, and only for your own task. "
        "risk_tier may raise the card's tier, never lower it."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "task_id": {
                "type": "string",
                "description": _DESC_TASK_ID_DEFAULT,
            },
            "findings": {
                "type": "array",
                "description": (
                    "List of finding objects. An explicitly empty list "
                    "approves the task; a missing key, null, or any other "
                    "non-list value is refused rather than treated as "
                    "empty. Each entry needs severity "
                    "(blocking|major|minor), file, lines, problem, impact, "
                    "smallest_fix, and candidate_digest matching this "
                    "call's resolved candidate."
                ),
                "items": {
                    "type": "object",
                    "properties": {
                        "severity": {
                            "type": "string",
                            "enum": ["blocking", "major", "minor"],
                        },
                        "file": {"type": "string"},
                        "lines": {"type": "string"},
                        "problem": {"type": "string"},
                        "impact": {"type": "string"},
                        "smallest_fix": {"type": "string"},
                        "candidate_digest": {"type": "string"},
                    },
                    "required": [
                        "severity", "file", "lines", "problem", "impact",
                        "smallest_fix", "candidate_digest",
                    ],
                },
            },
            "candidate_digest": {
                "type": "string",
                "description": (
                    "Optional. Must equal the candidate the kernel fixed at "
                    "review handover — the repository head it parked, or "
                    "the handover record for a task that owns no paths — "
                    "omit it to use that candidate automatically. A value "
                    "that disagrees with it is refused; this tool never "
                    "binds a candidate the kernel did not itself fix."
                ),
            },
            "risk_tier": {
                "type": "integer",
                "enum": [0, 1, 2],
                "description": (
                    "Optional. Raise the card's risk tier when the work is "
                    "riskier than its tier says. A tier may only be raised: "
                    "a lower one is refused and nothing is recorded."
                ),
            },
            "board": _board_schema_prop(),
        },
        "required": ["findings"],
    },
}

KANBAN_HEARTBEAT_SCHEMA = {
    "name": "kanban_heartbeat",
    "description": (
        "Signal that you're still alive during a long operation "
        "(training, encoding, large crawls). Call every few minutes so "
        "humans see liveness separately from PID checks. Pure side "
        "effect — no work changes."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "task_id": {
                "type": "string",
                "description": _DESC_TASK_ID_DEFAULT,
            },
            "note": {
                "type": "string",
                "description": (
                    "Optional short note describing current progress. "
                    "Shown in the event log."
                ),
            },
            "board": _board_schema_prop(),
        },
        "required": [],
    },
}

KANBAN_COMMENT_SCHEMA = {
    "name": "kanban_comment",
    "description": (
        "Append a comment to a task's thread. Use for durable notes "
        "that should outlive this run (questions for the next worker, "
        "partial findings, rationale). Ephemeral reasoning doesn't "
        "belong here — use your normal response instead."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "task_id": {
                "type": "string",
                "description": (
                    "Task id. Required (may be your own task or "
                    "another's — comment threads are per-task)."
                ),
            },
            "body": {
                "type": "string",
                "description": "Markdown-supported comment body.",
            },
            "board": _board_schema_prop(),
        },
        "required": ["task_id", "body"],
    },
}

KANBAN_ATTACH_SCHEMA = {
    "name": "kanban_attach",
    "description": (
        "Attach a file to a task by passing either UTF-8 text or bytes "
        "inline as base64. Use content_text for text and Markdown; use "
        "content_base64 for binary files. Provide exactly one. "
        "Use for genuine file artifacts the next worker or a human should "
        "be able to download — generated reports, images, exports. The "
        "file is stored as a real attachment (not a comment link) under "
        "the task's attachments dir, capped at 25 MB. Prefer "
        "kanban_attach_url when you only have a URL."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "task_id": {
                "type": "string",
                "description": _DESC_TASK_ID_DEFAULT,
            },
            "filename": {
                "type": "string",
                "description": (
                    "File name to store it under (e.g. 'report.pdf'). "
                    "Directory components are stripped; only the leaf is kept."
                ),
            },
            "content_base64": {
                "type": "string",
                "description": "The file contents, base64-encoded. Max 25 MB decoded.",
            },
            "content_text": {
                "type": "string",
                "description": (
                    "The complete UTF-8 text contents. Use this instead of "
                    "base64 for text or Markdown attachments. Max 25 MB encoded."
                ),
            },
            "content_type": {
                "type": "string",
                "description": "Optional MIME type (e.g. 'application/pdf').",
            },
            "technical_artifact": {
                "type": "boolean",
                "description": (
                    "Set true only when the task explicitly requires a "
                    "technical or operator artifact that must retain internal "
                    "references. Never use it merely to bypass the owner-safe "
                    "text check."
                ),
            },
            "board": _board_schema_prop(),
        },
        "required": ["filename"],
    },
}

KANBAN_ATTACH_URL_SCHEMA = {
    "name": "kanban_attach_url",
    "description": (
        "Attach a file to a task by URL — Hermes downloads it server-side "
        "and stores it as a real attachment (capped at 25 MB). Use when "
        "you have a link rather than the bytes. Only http/https URLs are "
        "accepted."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "task_id": {
                "type": "string",
                "description": _DESC_TASK_ID_DEFAULT,
            },
            "url": {
                "type": "string",
                "description": "http(s) URL to fetch and store.",
            },
            "filename": {
                "type": "string",
                "description": (
                    "Optional name to store it under. Defaults to the URL "
                    "path's leaf component."
                ),
            },
            "content_type": {
                "type": "string",
                "description": (
                    "Optional MIME type override. Defaults to the "
                    "Content-Type the server returns."
                ),
            },
            "technical_artifact": {
                "type": "boolean",
                "description": (
                    "Set true only when the task explicitly requires a "
                    "technical or operator artifact that must retain internal "
                    "references. Never use it merely to bypass the owner-safe "
                    "text check."
                ),
            },
            "board": _board_schema_prop(),
        },
        "required": ["url"],
    },
}

KANBAN_ATTACHMENTS_SCHEMA = {
    "name": "kanban_attachments",
    "description": (
        "List the files attached to a task: id, filename, content_type, "
        "size, who uploaded it, and the absolute on-disk path you can read."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "task_id": {
                "type": "string",
                "description": _DESC_TASK_ID_DEFAULT,
            },
            "board": _board_schema_prop(),
        },
        "required": [],
    },
}

KANBAN_READ_SCHEMA = {
    "name": "kanban_read",
    "description": (
        "Read a bounded window of task text: an attachment's "
        "content when you name an attachment id, the record kanban_show "
        "returns when you set `record`, or the task body when you do "
        "neither. Returns at most `limit` characters starting at `offset`, "
        "plus the total size and whether more remains, so you can page "
        "through a large file the attachment listing only gives you a path "
        "to. The attachment may belong to your task, to a task it depends "
        "on, or to a direct child. Read-only."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "task_id": {
                "type": "string",
                "description": _DESC_TASK_ID_DEFAULT,
            },
            "attachment_id": {
                "type": "integer",
                "description": (
                    "Id of an attachment on this task, on a task it depends "
                    "on, or on a direct child (from the attachment listing). "
                    "Omit to read the task's body instead."
                ),
            },
            "record": {
                "type": "boolean",
                "description": (
                    "Read the text kanban_show returns for this task "
                    "instead of the body. Cannot be combined with "
                    "attachment_id."
                ),
            },
            "offset": {
                "type": "integer",
                "description": (
                    "Character offset to start at. Defaults to 0. Must not "
                    "be past the end of the content."
                ),
            },
            "limit": {
                "type": "integer",
                "description": (
                    "Maximum characters to return, 1.."
                    f"{_KANBAN_READ_MAX_LIMIT}. Defaults to "
                    f"{_KANBAN_READ_DEFAULT_LIMIT}."
                ),
            },
            "board": _board_schema_prop(),
        },
        "required": [],
    },
}

KANBAN_STATUS_REPORT_SCHEMA = {
    "name": "kanban_status_report",
    "description": (
        "List the cards in one status across every project, bounded and "
        "read-only. Each row carries the work item's title, its project, a "
        "plain-language state, the category of what it is waiting on, and "
        "how long it has been there. Scans at most `board_limit` boards and "
        "returns at most `limit` rows; whatever the bounds exclude is "
        "reported as a count, never dropped silently. Opens every board "
        "read-only and changes nothing."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "status": {
                "type": "string",
                "description": (
                    "The one status to report on, e.g. 'blocked' for work "
                    "that is waiting. Required."
                ),
            },
            "limit": {
                "type": "integer",
                "description": (
                    "Maximum rows to return, 1.."
                    f"{KANBAN_STATUS_REPORT_MAX_LIMIT}. Defaults to "
                    f"{KANBAN_STATUS_REPORT_DEFAULT_LIMIT}."
                ),
            },
            "board_limit": {
                "type": "integer",
                "description": (
                    "Maximum boards to scan in one call, 1.."
                    f"{KANBAN_STATUS_REPORT_MAX_BOARD_LIMIT}. Defaults to "
                    f"{KANBAN_STATUS_REPORT_DEFAULT_BOARD_LIMIT}."
                ),
            },
        },
        "required": ["status"],
    },
}

KANBAN_RECEIPTS_SUMMARY_SCHEMA = {
    "name": "kanban_receipts_summary",
    "description": (
        "Summarize past Kanban runs per boundary (the profile that ran "
        "them) across every board, over the last `days` days, from the "
        "runs' trusted receipts. For each boundary: runs by outcome; runs "
        "per provider, model and reasoning effort as the receipts record "
        "them; the coding tool route each card requests, on its own line "
        "and labelled as requested, since receipts do not record it: the "
        "card's current pin, which can differ from the pin a past run was "
        "dispatched with, shown as "
        f"'{KANBAN_RECEIPTS_SUMMARY_PIN_UNREADABLE}' when it is not a plain "
        "identifier; total run time; and cost as the receipts record it, "
        "with known amounts summed per currency beside the runs they cover "
        "and runs of unknown cost counted on their own line, never as zero. "
        "A receipt counts only on a run the kernel opened by a claim; a run "
        "without such a receipt of the expected shape is counted as "
        "missing, including a run whose claim record was removed by event "
        "cleanup. Opens every board read-only and changes nothing; scans at "
        "most `board_limit` boards, and whatever the bounds leave out is "
        "reported as a count."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "days": {
                "type": "integer",
                "description": (
                    "How many days back to count runs that ended, 1.."
                    f"{KANBAN_RECEIPTS_SUMMARY_MAX_DAYS}. Defaults to "
                    f"{KANBAN_RECEIPTS_SUMMARY_DEFAULT_DAYS}."
                ),
            },
            "board_limit": {
                "type": "integer",
                "description": (
                    "Maximum boards to scan in one call, 1.."
                    f"{KANBAN_STATUS_REPORT_MAX_BOARD_LIMIT}. Defaults to "
                    f"{KANBAN_STATUS_REPORT_DEFAULT_BOARD_LIMIT}."
                ),
            },
        },
        "required": [],
    },
}

KANBAN_CREATE_SCHEMA = {
    "name": "kanban_create",
    "description": (
        "Create a new kanban task, optionally as a child of the current "
        "one (pass the current task id in ``parents``). Used by "
        "orchestrator workers to fan out — decompose work into child "
        "tasks with specific assignees, link them into a pipeline, "
        "then complete your own task. The dispatcher picks up the new "
        "tasks on its next tick and spawns the assigned profiles."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "title": {
                "type": "string",
                "description": "Short task title (required).",
            },
            "assignee": {
                "type": "string",
                "description": (
                    "Profile name that should execute this task "
                    "(e.g. 'researcher-a', 'reviewer', 'writer'). "
                    "Required — tasks without an assignee are never "
                    "dispatched."
                ),
            },
            "body": {
                "type": "string",
                "description": (
                    "Opening post: full spec, acceptance criteria, "
                    "links. The assigned worker reads this as part of "
                    "its context."
                ),
            },
            "parents": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Parent task ids. The new task stays in 'todo' "
                    "until every parent reaches 'done'; then it "
                    "auto-promotes to 'ready'. Typical fan-in: list "
                    "all the researcher task ids when creating a "
                    "synthesizer task."
                ),
            },
            "tenant": {
                "type": "string",
                "description": (
                    "Optional namespace for multi-project isolation. "
                    "Defaults to HERMES_TENANT env if set."
                ),
            },
            "priority": {
                "type": "integer",
                "description": (
                    "Dispatcher tiebreaker. Higher = picked sooner "
                    "when multiple ready tasks share an assignee."
                ),
            },
            "workspace_kind": {
                "type": "string",
                "enum": ["scratch", "dir", "worktree"],
                "description": (
                    "Workspace flavor: 'scratch' (fresh tmp dir, "
                    "default), 'dir' (shared directory, requires "
                    "absolute workspace_path), 'worktree' (git worktree)."
                ),
            },
            "workspace_path": {
                "type": "string",
                "description": (
                    "Absolute path for 'dir' or 'worktree' workspace. "
                    "Relative paths are rejected at dispatch."
                ),
            },
            "project": {
                "type": "string",
                "description": (
                    "Optional project id or slug to link the task to. When "
                    "set, the task becomes a git worktree under the project's "
                    "primary repo with a deterministic branch (project slug + "
                    "task id), instead of a random branch."
                ),
            },
            "owned_paths": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Repository write ownership for safe parallel work. Use [] "
                    "for a read-only task, ['.'] for exclusive whole-repository "
                    "work, or canonical relative files/directories such as "
                    "['src/billing', 'tests/billing'] for a disjoint code slice. "
                    "No globs, absolute paths, '..', or .git paths. Omit only "
                    "for legacy conservative whole-repository serialization."
                ),
            },
            "integrates_parent_heads": {
                "type": "boolean",
                "description": (
                    "Set true only for the integration task that must contain "
                    "the exact kernel-recorded git head of every same-Project "
                    "parent before it can complete. Requires mutating owned_paths."
                ),
            },
            "triage": {
                "type": "boolean",
                "description": (
                    "If true, task lands in 'triage' instead of 'todo' "
                    "— a specifier profile is expected to flesh out "
                    "the body before work starts."
                ),
            },
            "idempotency_key": {
                "type": "string",
                "description": (
                    "If a non-archived task with this key already "
                    "exists, return that task's id instead of creating "
                    "a duplicate. Useful for retry-safe automation."
                ),
            },
            "max_runtime_seconds": {
                "type": "integer",
                "description": (
                    "Per-task runtime cap. When exceeded, the "
                    "dispatcher SIGTERMs the worker and re-queues the "
                    "task with outcome='timed_out'."
                ),
            },
            "initial_status": {
                "type": "string",
                "enum": ["running", "blocked"],
                "description": (
                    "Initial card status. Use 'blocked' for tasks that "
                    "require immediate human ops (R3 gate) to skip the "
                    "brief running-to-blocked transition. Defaults to "
                    "'running', which preserves the usual dispatch path."
                ),
            },
            "skills": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Skill names to force-load into the dispatched "
                    "worker. The kanban lifecycle is already injected "
                    "automatically; use this to pin a task to a specialist "
                    "context — e.g. ['translation'] for a translation "
                    "task, ['github-code-review'] for a reviewer task. "
                    "The names must match skills installed on the "
                    "assignee's profile."
                ),
            },
            "goal_mode": {
                "type": "boolean",
                "description": (
                    "Run the dispatched worker in a goal loop. When true, "
                    "after each turn an auxiliary judge checks the worker's "
                    "response against this card's title/body; if the work "
                    "isn't done and budget remains, the worker keeps going "
                    "in the same session until the judge agrees it's "
                    "complete (or the goal-turn budget is exhausted, which "
                    "blocks the task for human review). Use this for "
                    "open-ended cards where one shot rarely finishes the "
                    "work. Defaults to false (classic single-shot worker)."
                ),
            },
            "goal_max_turns": {
                "type": "integer",
                "description": (
                    "Turn budget for goal_mode workers. Caps how many "
                    "continuation turns the worker may take before the task "
                    "is blocked for review. Ignored unless goal_mode is "
                    "true. Defaults to the goal-engine default (20)."
                ),
            },
            "execution_tier": {
                "type": "string",
                "enum": ["routine", "deep"],
                "description": (
                    "Task class. On an owner-governed board Hermes pins "
                    "provider, model and effort from it through the Raphael "
                    "model policy; defaults to the creator's own tier, else "
                    "routine."
                ),
            },
            "risk_tier": {
                "type": "integer",
                "enum": [0, 1, 2],
                "description": (
                    "The card's risk tier: 0 low, 1 medium, 2 high. Accepted "
                    "only on an owner-governed board. Hermes pins the card's "
                    "effort from it: high, or max for tier 2 and security "
                    "review. A card without a tier counts as tier 2."
                ),
            },
            "model": {
                "type": "string",
                "description": (
                    "Pin the dispatched worker to this model instead of "
                    "the assignee profile's configured model. Use the "
                    "exact model name the target provider expects. Omit "
                    "to use the profile default. Refused on owner-governed "
                    "boards."
                ),
            },
            "provider": {
                "type": "string",
                "description": (
                    "Provider the 'model' belongs to (e.g. 'openrouter', "
                    "'anthropic', 'nous'). Set this whenever the model "
                    "is not from the assignee profile's configured "
                    "provider — a model name alone is resolved against "
                    "the profile's provider and will fail if it belongs "
                    "to a different one. Requires 'model'. Refused on "
                    "owner-governed boards."
                ),
            },
            "board": _board_schema_prop(),
        },
        "required": ["title", "assignee"],
    },
}

KANBAN_UNBLOCK_SCHEMA = {
    "name": "kanban_unblock",
    "description": (
        "Unblock a Kanban task. It moves to ready when all parents are done, "
        "or todo while any parent remains open. Orchestrator-only — only "
        "profiles with the kanban toolset can unblock routed work; "
        "dispatcher-spawned task workers never see this tool."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "task_id": {
                "type": "string",
                "description": "Blocked task id to move to ready or parent-gated todo.",
            },
            "board": _board_schema_prop(),
        },
        "required": ["task_id"],
    },
}

KANBAN_LINK_SCHEMA = {
    "name": "kanban_link",
    "description": (
        "Add a parent→child dependency edge after both tasks already "
        "exist. The child won't promote to 'ready' until all parents "
        "are 'done'. Cycles and self-links are rejected."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "parent_id": {"type": "string", "description": "Parent task id."},
            "child_id":  {"type": "string", "description": "Child task id."},
            "board": _board_schema_prop(),
        },
        "required": ["parent_id", "child_id"],
    },
}

# Mirrors ``kanban_db.VALID_RECOMMENDATION_KINDS`` so building the schema does
# not force a kanban_db import at module import time (see ``_connect``). A test
# pins the two lists together so they cannot drift.
_RECOMMENDATION_KINDS = (
    "skill",
    "permission",
    "connection",
    "pipeline",
    "provider_model_policy",
    "profile_setting",
)

KANBAN_RECOMMEND_SCHEMA = {
    "name": "kanban_recommend",
    "description": (
        "Recommend one capability your owner may want to give you, for "
        "human review. Use this when a capability gap is blocking or "
        "slowing your work — a skill you don't have loaded, a permission "
        "you lack, a service you aren't connected to, a pipeline that "
        "should exist, a provider/model policy, or a profile setting that "
        "fits this work better. This is advice only: it creates a card a "
        "human reviews "
        "and decides on. It installs, connects, enables, and changes "
        "nothing, it does not unblock your current task, and nothing "
        "happens automatically as a result. Scope is taken from your "
        "current task (project and profile) — you cannot recommend for "
        "another task, project, profile, or board, and you cannot approve "
        "your own recommendation. Re-sending the same recommendation is "
        "harmless but pointless: it returns the existing card rather than "
        "nagging your owner twice. Keep ``subject_id`` a stable, "
        "non-secret identifier and never put credentials, tokens, or "
        "other secrets in any field."
    ),
    "parameters": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "kind": {
                "type": "string",
                "enum": list(_RECOMMENDATION_KINDS),
                "description": (
                    "What kind of capability this is about: 'skill', "
                    "'permission', 'connection', 'pipeline', "
                    "'provider_model_policy', or 'profile_setting'."
                ),
            },
            "subject_id": {
                "type": "string",
                "maxLength": 200,
                "description": (
                    "Stable, non-secret identifier of the capability itself "
                    "(e.g. a skill name). Used to recognise repeats of the "
                    "same recommendation, so keep it consistent."
                ),
            },
            "label": {
                "type": "string",
                "maxLength": 200,
                "description": (
                    "Short owner-facing label for the review card, e.g. "
                    "'Load the translation skill'."
                ),
            },
            "rationale": {
                "type": "string",
                "maxLength": 4000,
                "description": (
                    "Optional short explanation of why this would help, in "
                    "terms a human reviewer can judge."
                ),
            },

            "evidence": {
                "type": "object",
                "additionalProperties": False,
                "description": (
                    "Bounded owner-review evidence. Describe the need, expected "
                    "benefit, risks, cost, rollback, and every requested scope "
                    "widening explicitly. This is evidence only, never an apply request."
                ),
                "properties": {
                    "schema_version": {"type": "integer", "const": 1},
                    "need": {"type": "string", "maxLength": 2000},
                    "expected_benefit": {"type": "string", "maxLength": 2000},
                    "requested_scope": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "credential_access": {
                                "type": "boolean",
                                "description": "True if secret references or credentials are requested.",
                            },
                            "connector_access": {
                                "type": "boolean",
                                "description": "Must be true for every connection recommendation.",
                            },
                            "data_access": {"type": "boolean"},
                            "network_access": {"type": "boolean"},
                            "external_write": {"type": "boolean"},
                            "paid_route": {"type": "boolean"},
                            "production_effect": {"type": "boolean"},
                            "permission_widening": {
                                "type": "boolean",
                                "description": "Must be true for every permission recommendation.",
                            },
                        },
                        "required": [
                            "credential_access",
                            "connector_access",
                            "data_access",
                            "network_access",
                            "external_write",
                            "paid_route",
                            "production_effect",
                            "permission_widening",
                        ],
                    },
                    "risks": {"type": "string", "maxLength": 2000},
                    "cost": {"type": "string", "maxLength": 2000},
                    "rollback": {"type": "string", "maxLength": 2000},
                },
                "required": [
                    "schema_version",
                    "need",
                    "expected_benefit",
                    "requested_scope",
                    "risks",
                    "cost",
                    "rollback",
                ],
            },

        },
        "required": ["kind", "subject_id", "label", "evidence"],
    },
}


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

registry.register(
    name="kanban_show",
    toolset="kanban",
    schema=KANBAN_SHOW_SCHEMA,
    handler=_handle_show,
    check_fn=_check_kanban_mode,
    emoji="📋",
)

registry.register(
    name="kanban_list",
    toolset="kanban",
    schema=KANBAN_LIST_SCHEMA,
    handler=_handle_list,
    check_fn=_check_kanban_orchestrator_mode,
    emoji="📋",
)

registry.register(
    name="kanban_complete",
    toolset="kanban",
    schema=KANBAN_COMPLETE_SCHEMA,
    handler=_handle_complete,
    check_fn=_check_kanban_mode,
    emoji="✔",
)

registry.register(
    name="kanban_block",
    toolset="kanban",
    schema=KANBAN_BLOCK_SCHEMA,
    handler=_handle_block,
    check_fn=_check_kanban_mode,
    emoji="⏸",
)

registry.register(
    name="kanban_request_review",
    toolset="kanban",
    schema=KANBAN_REQUEST_REVIEW_SCHEMA,
    handler=_handle_request_review,
    check_fn=_check_kanban_mode,
    emoji="👀",
)

registry.register(
    name="kanban_request_changes",
    toolset="kanban",
    schema=KANBAN_REQUEST_CHANGES_SCHEMA,
    handler=_handle_request_changes,
    check_fn=_check_kanban_mode,
    emoji="↩",
)

registry.register(
    name="kanban_review_findings",
    toolset="kanban",
    schema=KANBAN_REVIEW_FINDINGS_SCHEMA,
    handler=_handle_review_findings,
    check_fn=_check_kanban_review_findings_mode,
    emoji="🔎",
)

registry.register(
    name="kanban_heartbeat",
    toolset="kanban",
    schema=KANBAN_HEARTBEAT_SCHEMA,
    handler=_handle_heartbeat,
    check_fn=_check_kanban_mode,
    emoji="💓",
)

registry.register(
    name="kanban_comment",
    toolset="kanban",
    schema=KANBAN_COMMENT_SCHEMA,
    handler=_handle_comment,
    check_fn=_check_kanban_mode,
    emoji="💬",
)

registry.register(
    name="kanban_attach",
    toolset="kanban",
    schema=KANBAN_ATTACH_SCHEMA,
    handler=_handle_attach,
    check_fn=_check_kanban_mode,
    emoji="📎",
)

registry.register(
    name="kanban_attach_url",
    toolset="kanban",
    schema=KANBAN_ATTACH_URL_SCHEMA,
    handler=_handle_attach_url,
    check_fn=_check_kanban_mode,
    emoji="📎",
)

registry.register(
    name="kanban_attachments",
    toolset="kanban",
    schema=KANBAN_ATTACHMENTS_SCHEMA,
    handler=_handle_attachments,
    check_fn=_check_kanban_mode,
    emoji="📎",
)

registry.register(
    name="kanban_read",
    toolset="kanban",
    schema=KANBAN_READ_SCHEMA,
    handler=_handle_read,
    check_fn=_check_kanban_mode,
    emoji="\U0001F4D6",
)

registry.register(
    name="kanban_status_report",
    toolset="kanban",
    schema=KANBAN_STATUS_REPORT_SCHEMA,
    handler=_handle_status_report,
    check_fn=_check_kanban_status_report_mode,
    emoji="\U0001F4CA",
)

registry.register(
    name="kanban_receipts_summary",
    toolset="kanban",
    schema=KANBAN_RECEIPTS_SUMMARY_SCHEMA,
    handler=_handle_receipts_summary,
    check_fn=_check_kanban_status_report_mode,
    emoji="\U0001F9FE",
)

registry.register(
    name="kanban_create",
    toolset="kanban",
    schema=KANBAN_CREATE_SCHEMA,
    handler=_handle_create,
    check_fn=_check_kanban_mode,
    emoji="➕",
)

registry.register(
    name="kanban_unblock",
    toolset="kanban",
    schema=KANBAN_UNBLOCK_SCHEMA,
    handler=_handle_unblock,
    check_fn=_check_kanban_orchestrator_mode,
    emoji="▶",
)

registry.register(
    name="kanban_link",
    toolset="kanban",
    schema=KANBAN_LINK_SCHEMA,
    handler=_handle_link,
    check_fn=_check_kanban_mode,
    emoji="🔗",
)

registry.register(
    name="kanban_recommend",
    toolset="kanban",
    schema=KANBAN_RECOMMEND_SCHEMA,
    handler=_handle_recommend,
    check_fn=_check_kanban_recommend_mode,
    emoji="💡",
)
