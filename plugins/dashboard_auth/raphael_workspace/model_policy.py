"""Fail-closed model policy for Raphael's owner-facing Models surface.

The native Hermes profile config remains the only runtime model authority.
This module adds no registry, router, credential store, or fallback engine: it
only narrows the existing OAuth/model/profile endpoints for Raphael's dedicated
machine credential and validates the admitted profile assignments.
"""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import json
import logging
import re
import threading
from dataclasses import dataclass
from typing import Any, Mapping, Optional

from fastapi import HTTPException, Request

logger = logging.getLogger(__name__)

# fcntl is Unix-only; msvcrt is the Windows equivalent. One of the two is what
# makes the enrollment registry safe against a concurrent process, so absence
# of BOTH fails the write closed rather than degrading to an unlocked rewrite.
msvcrt = None
try:
    import fcntl
except ImportError:  # pragma: no cover - platform-specific fallback
    fcntl = None
    try:
        import msvcrt
    except ImportError:
        pass

from hermes_cli.dashboard_auth.audit import (
    AuditBatch,
    AuditEvent,
    AuditRollbackUncertain,
    AuditWriteError,
    audit_log_batch,
    begin_audit_batch,
    commit_audit_batch,
)
from hermes_cli.dashboard_auth.token_auth import (
    register_machine_token_family,
    register_token_route,
    register_token_route_template,
    transport_peer_ip,
)
from hermes_cli.kanban_risk_tier import PINNED_EFFORTS, uses_risk_effort
from plugins.dashboard_auth.raphael_workspace import token_store


@dataclass(frozen=True)
class ModelAssignment:
    profile: str
    provider: str
    model: str
    model_label: str
    reasoning_effort: str
    recommended: bool = False


_PROFILE_IDS = (
    "default",
    "raphael-planner",
    "raphael-business",
    "raphael-designer",
    "raphael-claude-worker",
    "raphael-builder",
    "raphael-verifier",
)


_RECOMMENDED_PROVIDERS = {
    "default": "anthropic",
    "raphael-planner": "anthropic",
    "raphael-business": "anthropic",
    "raphael-designer": "anthropic",
    "raphael-claude-worker": "anthropic",
    "raphael-builder": "anthropic",
    "raphael-verifier": "openai-codex",
}


def _assignment(
    profile: str,
    provider: str,
    model: str,
    model_label: str,
    reasoning_effort: str,
) -> ModelAssignment:
    return ModelAssignment(
        profile=profile,
        provider=provider,
        model=model,
        model_label=model_label,
        reasoning_effort=reasoning_effort,
        recommended=_RECOMMENDED_PROVIDERS.get(profile) == provider,
    )


_ASSIGNMENTS = {
    ("raphael-planner", "anthropic"): _assignment(
        "raphael-planner", "anthropic", "claude-opus-5-5", "Claude Opus 5.5", "max"
    ),
    ("default", "anthropic"): _assignment(
        "default", "anthropic", "claude-opus-5-5", "Claude Opus 5.5", "max"
    ),
    ("raphael-planner", "openai-codex"): _assignment(
        "raphael-planner", "openai-codex", "gpt-6.1-sol", "GPT-6.1 Sol", "max"
    ),
    ("default", "openai-codex"): _assignment(
        "default", "openai-codex", "gpt-6.1-sol", "GPT-6.1 Sol", "max"
    ),
    ("raphael-business", "anthropic"): _assignment(
        "raphael-business", "anthropic", "claude-sonnet-5-5", "Claude Sonnet 5.5", "high"
    ),
    ("raphael-business", "openai-codex"): _assignment(
        "raphael-business", "openai-codex", "gpt-5.6-terra", "GPT-5.6 Terra", "max"
    ),
    ("raphael-designer", "anthropic"): _assignment(
        "raphael-designer", "anthropic", "claude-opus-5-5", "Claude Opus 5.5", "max"
    ),
    ("raphael-claude-worker", "anthropic"): _assignment(
        "raphael-claude-worker", "anthropic", "claude-sonnet-5-5", "Claude Sonnet 5.5 + Claude Code", "max"
    ),
    ("raphael-builder", "anthropic"): _assignment(
        "raphael-builder", "anthropic", "claude-sonnet-5-5", "Claude Sonnet 5.5", "max"
    ),
    ("raphael-verifier", "openai-codex"): _assignment(
        "raphael-verifier", "openai-codex", "gpt-6.3-astra", "GPT-6.3 Astra", "xhigh"
    ),
    # Independent verification exists to be independent OF the implementation
    # family: Claude writes the code, so a Claude verifier is the same family
    # reviewing itself, and the OpenAI GPT-6.3 Astra / xhigh lane (deep work
    # included) stays the only recommended verifier route. The
    # Anthropic entry below is the named, non-recommended "Claude Security"
    # lane: security analysis runs on two explicitly identified lanes (Codex
    # Security on the recommended route, Claude Security on this one), so a
    # finding is never verified only by the family that wrote the code. It is
    # the strongest Claude model and never a weaker Claude lane than the one
    # that did the building. Admitted, never recommended.
    ("raphael-verifier", "anthropic"): _assignment(
        "raphael-verifier", "anthropic", "claude-opus-5-5", "Claude Opus 5.5", "max"
    ),
}

# A role-wide entry would also admit other task tiers.
# Each alternate route requires a lock for its exact role and tier.
# A role-wide model update names a provider and a model, never these routes, so it never moves them.
_TASK_ONLY_ROUTES = {
    ("raphael-claude-worker", "openai-codex", "deep"): _assignment(
        "raphael-claude-worker", "openai-codex", "gpt-6.2-sol", "GPT-6.2 Sol", "max",
    ),
    # Founder item 216 (a), 2026-12-02: the routine Worker gets the same route, retry-only (see _RETRY_ONLY_ROUTES).
    ("raphael-claude-worker", "openai-codex", "routine"): _assignment(
        "raphael-claude-worker", "openai-codex", "gpt-6.2-sol", "GPT-6.2 Sol", "max",
    ),
    ("raphael-builder", "openai-codex", "routine"): _assignment(
        "raphael-builder", "openai-codex", "gpt-6.2-sol", "GPT-6.2 Sol", "max",
    ),
}

# Deep overrides require a role-wide assignment. Without an override, deep
# work uses the role-wide route.
_CLAUDE_DEEP_PROFILES = frozenset({
    "raphael-planner",
    "raphael-business",
    "raphael-claude-worker",
    "raphael-builder",
})

_DEEP_ROUTES: dict[tuple[str, str], tuple[str, str, str]] = {
    **{
        (profile, "anthropic"): (
            "claude-opus-5-5",
            "Claude Opus 5.5 + Claude Code"
            if profile == "raphael-claude-worker"
            else "Claude Opus 5.5",
            "max",
        )
        for profile in _CLAUDE_DEEP_PROFILES
    },
}

_EXECUTION_TIERS = frozenset({"routine", "deep"})


def _matrix_assignment(profile: str, provider: str) -> ModelAssignment:
    """The hard-coded base route, before any owner-approved model update."""
    key = (str(profile or "").strip(), str(provider or "").strip())
    try:
        return _ASSIGNMENTS[key]
    except KeyError as exc:
        raise ValueError("unadmitted Raphael model assignment") from exc


def assignment_for(profile: str, provider: str) -> ModelAssignment:
    """Return the one admitted assignment for ``profile`` and ``provider``."""
    return _apply_model_updates(
        _matrix_assignment(profile, provider), _model_updates()
    )[0]


def validate_assignment(
    profile: str,
    provider: str,
    model: str,
    reasoning_effort: str,
    *,
    disable_fallbacks: bool,
) -> ModelAssignment:
    """Reject anything except an exact, fallback-free admitted assignment."""
    expected = assignment_for(profile, provider)
    if (
        str(model or "").strip() != expected.model
        or str(reasoning_effort or "").strip().lower() != expected.reasoning_effort
        or disable_fallbacks is not True
    ):
        raise ValueError("unadmitted Raphael model assignment")
    return expected


def normalize_execution_tier(value: Any) -> str:
    """Return one non-owner-facing task class, rejecting invented variants."""
    tier = str(value or "").strip().lower()
    if tier not in _EXECUTION_TIERS:
        raise ValueError("unadmitted Raphael execution tier")
    return tier


def _matrix_task_assignment(
    profile: str, provider: str, execution_tier: str
) -> ModelAssignment:
    """The hard-coded task route, before any owner-approved model update."""
    tier = normalize_execution_tier(execution_tier)
    profile_id = str(profile or "").strip()
    provider_id = str(provider or "").strip()
    task_route = _TASK_ONLY_ROUTES.get((profile_id, provider_id, tier))
    if task_route is not None:
        return task_route
    base = _matrix_assignment(profile_id, provider_id)
    if tier == "deep":
        deep = _DEEP_ROUTES.get((base.profile, base.provider))
        if deep is not None:
            return _assignment(base.profile, base.provider, *deep)
    return base


def task_assignment_for(
    profile: str, provider: str, execution_tier: str
) -> ModelAssignment:
    """Resolve one immutable task route from role, selected provider, and risk.

    The planner may classify work as ``routine`` or ``deep`` but never chooses a
    provider, model id, or effort.  Deep Claude planning, business, coding, and
    delivery work moves to the currently qualified Opus lane (see
    ``_DEEP_ROUTES``). A task-only route admits just the listed tier and is
    returned exactly as qualified, never moved by a model update. Other tasks
    use their admitted profile assignment.
    """
    tier = normalize_execution_tier(execution_tier)
    key = (str(profile or "").strip(), str(provider or "").strip(), tier)
    route = _matrix_task_assignment(*key)
    if key in _TASK_ONLY_ROUTES:
        return route
    return _apply_model_updates(route, _model_updates())[0]


def validate_runtime_assignment(
    profile: str,
    provider: str,
    model: str,
    reasoning_effort: str,
    *,
    disable_fallbacks: bool,
) -> ModelAssignment:
    """Accept a route this policy lineage admitted for a recorded unpinned run.

    This is a history question, asked only when reading back an unpinned
    runtime receipt: "was this fallback-free route one this role was allowed
    to run on this provider?" Current authority answers it for the matrix as
    it stands — the base route or its deep lane. Lineage authority answers it
    for a run recorded before an approved matrix migration: the same
    ``_SUPERSEDED_ROUTES`` fact that lets a historical seal verify, consulted
    on both tiers because a run may have been routine or deep work. Without
    it every pre-migration receipt silently read as unknown.

    Reading history confers no live authority. ``mint_policy_lock``,
    ``validate_assignment`` and :func:`resolve_task_assignment` never consult
    the lineage, so a superseded route accepted here still cannot mint a
    lock, be configured, or start new work. A fallback-capable run, a route
    the lineage never admitted for this exact role/provider, an unknown pair,
    an incomplete route and every never-admissible value are still refused.
    A receipt without a task lock needs a role-wide route.
    """
    if disable_fallbacks is not True:
        raise ValueError("unadmitted Raphael model assignment")
    _matrix_assignment(profile, provider)
    candidates = {
        task_assignment_for(profile, provider, "routine"),
        task_assignment_for(profile, provider, "deep"),
    }
    for candidate in candidates:
        if (
            str(model or "").strip() == candidate.model
            and str(reasoning_effort or "").strip().lower()
            == candidate.reasoning_effort
        ):
            return candidate
    for tier in ("routine", "deep"):
        parts = _normalized_lock_parts(
            profile, provider, model, reasoning_effort, tier
        )
        if _route_authority_error(*parts, admit_superseded=True) is None:
            assignee, provider_id, model_id, effort, _tier = parts
            # Never recommended: a superseded route describes what a past run
            # was allowed to use, not something anyone should select.
            return ModelAssignment(
                profile=assignee,
                provider=provider_id,
                model=model_id,
                model_label=model_id,
                reasoning_effort=effort,
                recommended=False,
            )
    raise ValueError("unadmitted Raphael model assignment")


def _configured_route(profile: str) -> tuple[str, str, str, bool]:
    """Read ``(provider, model, effort, fallbacks_disabled)`` from native config."""
    from hermes_cli.config import load_config_readonly
    from hermes_cli.profiles import get_profile_dir
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    token = set_hermes_home_override(str(get_profile_dir(profile)))
    try:
        config = load_config_readonly()
    finally:
        reset_hermes_home_override(token)
    model_config = config.get("model")
    agent_config = config.get("agent")
    if not isinstance(model_config, Mapping) or not isinstance(agent_config, Mapping):
        raise ValueError("unadmitted Raphael model assignment")
    fallback_providers = config.get("fallback_providers")
    fallback_model = config.get("fallback_model")
    fallbacks_disabled = (
        isinstance(fallback_providers, list)
        and not fallback_providers
        and (
            fallback_model is None
            or (isinstance(fallback_model, str) and not fallback_model.strip())
        )
    )
    return (
        str(model_config.get("provider") or ""),
        str(model_config.get("default") or model_config.get("model") or ""),
        str(agent_config.get("reasoning_effort") or ""),
        fallbacks_disabled,
    )


def _superseded_configured_assignment(
    profile: str,
    provider: str,
    model: str,
    reasoning_effort: str,
    *,
    disable_fallbacks: bool,
) -> Optional[ModelAssignment]:
    """Return the superseded base route this lineage admitted here, else None.

    Lineage authority, not current authority: the answer is "this policy once
    admitted exactly this fallback-free route as this role's base route on
    this provider", the same ``_SUPERSEDED_ROUTES`` fact that lets a historical
    seal verify. A configured route is the role's base assignment, which is
    exactly its routine task route, so only the routine lineage can vouch for
    it — a superseded deep lane was never a configured route and does not
    become one here. Every never-admissible value, unknown pair and incomplete
    route is refused by the same checks lock validation applies.
    """
    if disable_fallbacks is not True:
        return None
    # A task-only route is no role-wide base route, so no lineage vouches for it.
    try:
        _matrix_assignment(profile, provider)
    except ValueError:
        return None
    parts = _normalized_lock_parts(
        profile, provider, model, reasoning_effort, "routine"
    )
    if _route_authority_error(*parts, admit_superseded=True) is not None:
        return None
    assignee, provider, model, reasoning_effort, _tier = parts
    # Never recommended: a superseded route is something existing work may be
    # held to, not something anyone should select.
    return ModelAssignment(
        profile=assignee,
        provider=provider,
        model=model,
        model_label=model,
        reasoning_effort=reasoning_effort,
        recommended=False,
    )


def configured_assignment_for(profile: str) -> ModelAssignment:
    """Read the profile's native, fallback-free route and prove its authority.

    The question this answers is "which approved route is this role's existing
    work on right now", which the rollout fence asks immediately BEFORE a
    route change so it can pin that work. During an approved matrix migration
    the role's on-disk route is, by definition, the superseded one, so a
    current-only read here refused the very change that moves the role onto
    the new route — the governed old->new transition dead-locked at 409.

    So the current admitted base route is accepted, and so is a base route
    this policy lineage admitted for this exact role/provider and has since
    superseded. Anything the lineage never admitted there, and any route that
    still allows a fallback, is refused exactly as before.

    Reading is not minting. A superseded route returned here confers no new
    authority: ``mint_policy_lock`` never consults the lineage, so work the
    fence tries to pin onto it gets no lock and is parked for re-approval
    rather than left runnable, and :func:`resolve_task_assignment` refuses new
    work until the role is on the current route.
    """
    provider, model, effort, fallbacks_disabled = _configured_route(profile)
    try:
        return validate_assignment(
            profile, provider, model, effort, disable_fallbacks=fallbacks_disabled,
        )
    except ValueError:
        superseded = _superseded_configured_assignment(
            profile, provider, model, effort, disable_fallbacks=fallbacks_disabled,
        )
        if superseded is None:
            raise
        return superseded


def resolve_task_assignment(profile: str, execution_tier: str) -> ModelAssignment:
    """Resolve a new task against the provider selected for its role.

    New work is a current-authority question, so the configured route must be
    the one this policy admits RIGHT NOW. The configured read also admits a
    superseded route so existing work can be pinned to it; a role still on
    one gets no new task until its route is approved again.
    """
    configured = configured_assignment_for(profile)
    current = assignment_for(profile, configured.provider)
    if (configured.model, configured.reasoning_effort) != (
        current.model,
        current.reasoning_effort,
    ):
        raise ValueError("unadmitted Raphael model assignment")
    return task_assignment_for(profile, configured.provider, execution_tier)


# ---------------------------------------------------------------------------
# Durable task-route lock provenance
# ---------------------------------------------------------------------------
#
# A locked task stores its authority as ``<authority>:v<version>:<digest>``.
# The digest binds the *whole* authority — assignee, provider, model, effort
# and execution tier — so no single field of a locked row can be edited (by
# hand, by a migration, or by a future code path) without the lock ceasing to
# validate.  Validation additionally re-derives the route from this module's
# matrix: a lock is valid only for the route the current policy admits for
# that exact assignee/provider/tier, or for a route this policy lineage
# admitted there before and has since superseded (``_SUPERSEDED_ROUTES``,
# ``_SUPERSEDED_PINNED_ROUTES``, ``_RETIRED_VERIFIER_ROUTE``), so
# already-minted receipts stay verifiable after a matrix migration while a
# route that was never admitted there is invalid.  Minting never consults
# this history.  There is exactly one authority name and one version:
# anything else is unknown provenance and fails closed.

POLICY_LOCK_AUTHORITY = "raphael"
POLICY_LOCK_VERSION = 1

# Never-admissible values, enforced independently of the matrix so a route
# can never be admitted by a future matrix edit alone.
_FORBIDDEN_MODEL_MARKERS = ("fable", "ultracode")
_FORBIDDEN_EFFORTS = frozenset({"ultra"})

# Routes this policy lineage once admitted for an exact assignee/provider/tier
# and has since superseded, as ``(model, reasoning_effort)``.  Validation-only
# history: a lock minted for one of these while it was current still verifies,
# but no new lock can be minted for it.  Each entry names the one tier it was
# admitted on, so a historical route never verifies for a different role,
# provider or tier.  Pairs whose route never changed have no entry.
_OPUS_5_MAX = ("claude-opus-5", "max")
_OPUS_55_MAX = ("claude-opus-5-5", "max")
_SONNET_5_MAX = ("claude-sonnet-5", "max")
_SONNET_5_HIGH = ("claude-sonnet-5", "high")
_SOL_56_MAX = ("gpt-5.6-sol", "max")
_SOL_6_MAX = ("gpt-6-sol", "max")
_ASTRA_6_XHIGH = ("gpt-6-astra", "xhigh")
# The approved Sol update moved both verifier tiers before the switch to Astra.
# Named here so these locks verify even when the update record cannot be read.
_VERIFIER_SOL_MAX = {("gpt-6.1-sol", "max"), ("gpt-6.2-sol", "max")}
_VERIFIER_SOL_HIGH = frozenset((model, "high") for model, _ in _VERIFIER_SOL_MAX)

_SUPERSEDED_ROUTES: Mapping[tuple[str, str, str], frozenset[tuple[str, str]]] = {
    ("default", "anthropic", "routine"): frozenset({_OPUS_5_MAX}),
    ("default", "anthropic", "deep"): frozenset({_OPUS_5_MAX}),
    ("default", "openai-codex", "routine"): frozenset({_SOL_56_MAX, _SOL_6_MAX}),
    ("default", "openai-codex", "deep"): frozenset({_SOL_56_MAX, _SOL_6_MAX}),
    ("raphael-planner", "anthropic", "routine"): frozenset({_SONNET_5_MAX}),
    ("raphael-planner", "anthropic", "deep"): frozenset({_OPUS_5_MAX}),
    ("raphael-planner", "openai-codex", "routine"): frozenset({_SOL_56_MAX, _SOL_6_MAX}),
    ("raphael-planner", "openai-codex", "deep"): frozenset({_SOL_56_MAX, _SOL_6_MAX}),
    ("raphael-business", "anthropic", "routine"): frozenset({_SONNET_5_HIGH}),
    ("raphael-business", "anthropic", "deep"): frozenset({_OPUS_5_MAX}),
    ("raphael-designer", "anthropic", "routine"): frozenset({_OPUS_5_MAX}),
    ("raphael-designer", "anthropic", "deep"): frozenset({_OPUS_5_MAX}),
    ("raphael-claude-worker", "anthropic", "routine"): frozenset({_SONNET_5_MAX, _OPUS_55_MAX}),
    ("raphael-claude-worker", "anthropic", "deep"): frozenset({_OPUS_5_MAX}),
    ("raphael-builder", "anthropic", "routine"): frozenset({_SONNET_5_MAX, _OPUS_55_MAX}),
    ("raphael-builder", "anthropic", "deep"): frozenset({_OPUS_5_MAX}),
    ("raphael-verifier", "openai-codex", "routine"): frozenset({_SOL_56_MAX, _SOL_6_MAX, *_VERIFIER_SOL_MAX}),
    ("raphael-verifier", "openai-codex", "deep"): frozenset({_SOL_56_MAX, _ASTRA_6_XHIGH, *_VERIFIER_SOL_MAX}),
    ("raphael-verifier", "anthropic", "routine"): frozenset({_OPUS_5_MAX}),
    ("raphael-verifier", "anthropic", "deep"): frozenset({_OPUS_5_MAX}),
}

# Only lock validation admits these historical pins. They grant no profile authority.
_SUPERSEDED_PINNED_ROUTES: Mapping[tuple[str, str, str], frozenset[tuple[str, str]]] = {
    ("raphael-verifier", "openai-codex", "routine"): _VERIFIER_SOL_HIGH,
    ("raphael-verifier", "openai-codex", "deep"): _VERIFIER_SOL_HIGH,
    ("raphael-business", "anthropic", "routine"): frozenset({_SONNET_5_MAX}),
    ("raphael-claude-worker", "anthropic", "routine"): frozenset({("claude-opus-5-5", "high")}),
    ("raphael-builder", "anthropic", "routine"): frozenset({("claude-opus-5-5", "high")}),
}

# The verifier's first route left the Sol family, so the update record no longer
# leads from its present route to the Sol versions the owner approved. Replayed
# from this retired base it does, as validation-only history for both tiers.
# The record is not split at the switch: after a rollback the earlier release
# seals checks on whatever Sol version the record names then, and those have to
# verify at the next release. A Sol version approved later opens nothing here,
# because nothing can mint a verifier lock on it or start new work with it.
_RETIRED_VERIFIER_ROUTE = _assignment(
    "raphael-verifier", "openai-codex", "gpt-6.1-sol", "GPT-6.1 Sol", "max"
)

_LOCK_RE = re.compile(r"\A([a-z][a-z0-9-]{0,31}):v(\d{1,4}):([0-9a-f]{64})\Z")


def _lock_digest(
    assignee: str, provider: str, model: str, reasoning_effort: str, execution_tier: str
) -> str:
    canonical = json.dumps(
        {
            "authority": POLICY_LOCK_AUTHORITY,
            "version": POLICY_LOCK_VERSION,
            "assignee": assignee,
            "provider": provider,
            "model": model,
            "reasoning_effort": reasoning_effort,
            "execution_tier": execution_tier,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# Only the owner's retry of the one named card mints these routes' locks; no other caller may.
_RETRY_ONLY_ROUTES = frozenset({
    ("raphael-builder", "openai-codex", "routine"),
    ("raphael-claude-worker", "openai-codex", "routine"),
})


def mint_policy_lock(
    assignee: str,
    provider: str,
    model: str,
    reasoning_effort: str,
    execution_tier: str,
    *,
    owner_retry: bool = False,
) -> str:
    """Return the durable lock for one exact owner-approved task route.

    Raises ``ValueError`` unless the five components are together an admitted
    route right now, so an unmintable route can never become a stored lock.
    A route in ``_RETRY_ONLY_ROUTES`` is minted only for the owner's retry of
    the named card, which passes the boolean ``True``; no other value counts.
    """
    parts = _normalized_lock_parts(
        assignee, provider, model, reasoning_effort, execution_tier
    )
    error = _route_authority_error(*parts, admit_pinned_effort=True)
    if error:
        raise ValueError(error)
    if (parts[0], parts[1], parts[4]) in _RETRY_ONLY_ROUTES and owner_retry is not True:
        raise ValueError(
            f"policy-locked route {parts[0]!r}/{parts[1]!r}/{parts[4]!r} "
            "is approved only by the owner's retry of the named card"
        )
    return f"{POLICY_LOCK_AUTHORITY}:v{POLICY_LOCK_VERSION}:{_lock_digest(*parts)}"


def _normalized_lock_parts(
    assignee: Any, provider: Any, model: Any, reasoning_effort: Any, execution_tier: Any
) -> tuple[str, str, str, str, str]:
    return (
        str(assignee or "").strip(),
        str(provider or "").strip(),
        str(model or "").strip(),
        str(reasoning_effort or "").strip().lower(),
        str(execution_tier or "").strip().lower(),
    )


def _route_authority_error(
    assignee: str,
    provider: str,
    model: str,
    reasoning_effort: str,
    execution_tier: str,
    *,
    admit_superseded: bool = False,
    admit_pinned_effort: bool = False,
) -> Optional[str]:
    """Return why this five-tuple is not an admitted locked route, else None.

    ``admit_superseded`` additionally accepts a route recorded in
    ``_SUPERSEDED_ROUTES`` for this exact assignee/provider/tier, a model an
    owner-approved update moved this exact route off (see
    :func:`_apply_model_updates`), and each model the updates reach from
    ``_RETIRED_VERIFIER_ROUTE``.  Only readers of history pass it: lock
    validation, the saved route and a run's receipt.  Minting always requires
    the current route.

    A task-only route is its qualified entry alone: a role-wide model update
    never moves it, so the update history admits no other model for it.

    ``admit_pinned_effort`` applies risk pins only where the route allows them.
    A task-only route accepts the effort in its qualified assignment.
    A role's configured route and an unpinned run's history use the base effort.

    Both together, which only seal validation (:func:`policy_lock_error`)
    passes, also accept ``_SUPERSEDED_PINNED_ROUTES`` for this exact
    assignee/provider/tier and the allowed efforts on previous versions.
    """
    if not assignee or not provider or not model or not reasoning_effort:
        return (
            "policy-locked route is incomplete "
            f"(assignee={assignee or None!r}, provider={provider or None!r}, "
            f"model={model or None!r}, reasoning_effort={reasoning_effort or None!r})"
        )
    lowered = model.lower()
    for marker in _FORBIDDEN_MODEL_MARKERS:
        if marker in lowered:
            return f"policy-locked route names a forbidden model {model!r}"
    if reasoning_effort in _FORBIDDEN_EFFORTS:
        return (
            "policy-locked route names a forbidden reasoning effort "
            f"{reasoning_effort!r}"
        )
    try:
        route = _matrix_task_assignment(assignee, provider, execution_tier)
    except ValueError:
        return (
            "policy-locked route names no admitted authority for "
            f"{assignee!r}/{provider!r}/{execution_tier or None!r}"
        )
    # A task-only route is exactly its qualified entry: a role-wide update never
    # moves it and leaves no earlier model for it. Any other route reads the
    # update record once, for its current route, the models it ran before an
    # owner-approved update moved it, and the verifier's retired route.
    task_only = (assignee, provider, execution_tier) in _TASK_ONLY_ROUTES
    updates = () if task_only else _model_updates()
    expected, updated_from = _apply_model_updates(route, updates)
    efforts = {expected.reasoning_effort}
    use_pinned_efforts = admit_pinned_effort and not task_only
    if use_pinned_efforts and uses_risk_effort(expected.reasoning_effort):
        efforts.update(PINNED_EFFORTS)
    admitted = {(expected.model, effort) for effort in efforts}
    if admit_superseded:
        admitted |= _SUPERSEDED_ROUTES.get(
            (expected.profile, expected.provider, execution_tier), frozenset()
        )
        admitted |= {(model, effort) for model in updated_from for effort in efforts}
    if admit_superseded and use_pinned_efforts:
        admitted |= _SUPERSEDED_PINNED_ROUTES.get(
            (expected.profile, expected.provider, execution_tier), frozenset()
        )
    retired = _RETIRED_VERIFIER_ROUTE
    if admit_superseded and (assignee, provider) == (retired.profile, retired.provider):
        last, earlier = _apply_model_updates(retired, updates)
        # The efforts this lane had on Sol, never the fixed effort of its present model.
        sol_efforts = PINNED_EFFORTS if use_pinned_efforts else (retired.reasoning_effort,)
        admitted |= {(name, effort) for name in {last.model, *earlier} for effort in sol_efforts}
    if (model, reasoning_effort) not in admitted:
        return (
            f"policy-locked route {model!r}/{reasoning_effort!r} is not the "
            f"admitted route for {assignee!r}/{provider!r}/{execution_tier!r}"
        )
    return None


def policy_lock_error(
    lock: Any,
    assignee: Any,
    provider: Any,
    model: Any,
    reasoning_effort: Any,
    execution_tier: Any,
) -> Optional[str]:
    """Return why ``lock`` does not authorize this exact route, else None.

    Fails closed on every ambiguity: an unparseable or foreign authority, a
    version this build does not mint, a digest that does not bind these exact
    five components, an incomplete route, and a route this policy lineage never
    admitted for that exact assignee/provider/tier are all invalid.  A route
    the lineage admitted there and has since superseded still verifies, so a
    matrix migration never invalidates an already-minted receipt.  Never treats
    an invalid lock as absent — callers ask about a lock only after deciding
    one is present.
    """
    text = str(lock or "").strip()
    if not text:
        return "policy lock is missing"
    match = _LOCK_RE.match(text)
    if match is None:
        return "policy lock provenance is unreadable"
    authority, version, digest = match.group(1), int(match.group(2)), match.group(3)
    if authority != POLICY_LOCK_AUTHORITY:
        return f"policy lock names an unknown authority {authority!r}"
    if version != POLICY_LOCK_VERSION:
        return (
            f"policy lock is stale (authority version {version}, "
            f"current {POLICY_LOCK_VERSION})"
        )
    parts = _normalized_lock_parts(
        assignee, provider, model, reasoning_effort, execution_tier
    )
    error = _route_authority_error(
        *parts, admit_superseded=True, admit_pinned_effort=True
    )
    if error:
        return error
    if digest != _lock_digest(*parts):
        return "policy lock digest does not bind this route"
    return None


def admitted_provider_ids() -> tuple[str, ...]:
    return ("anthropic", "openai-codex")


def admitted_profile_ids() -> tuple[str, ...]:
    """Return the exact native profiles visible in Advanced settings."""
    return _PROFILE_IDS


# ---------------------------------------------------------------------------
# Reviewer-role selector
# ---------------------------------------------------------------------------
#
# WHO performs independent review is the POLICY's decision, not the kernel's.
# The kernel asks for it through this single, duck-typed selector — the one
# source of truth for which role(s) may accept a review handover.  Today that
# is the read-only audit reviewer role; tomorrow the policy could name a
# different roster.  The kernel intersects this answer with
# ``admitted_profile_ids()`` so a nomination the policy does not admit can
# never widen the reviewer pool, and it resolves ``None`` (fail closed) when
# the result is empty or ambiguous.

_REVIEWER_PROFILE_IDS = ("raphael-verifier",)


def reviewer_profile_ids() -> tuple[str, ...]:
    """Return the role(s) that perform independent review.

    The kernel resolves one exactly-one candidate from this nomination,
    intersected with the admitted roster.  An empty or ambiguous result fails
    closed (no reviewer assigned, card parked unassigned).  Returning multiple
    roles is reserved for future fan-out or tiebreaker logic — today only a
    single-element tuple is expected to resolve.
    """
    return _REVIEWER_PROFILE_IDS


# ---------------------------------------------------------------------------
# Explicit Raphael policy enrollment
# ---------------------------------------------------------------------------
#
# Whether a profile is governed by this policy is a PERSISTED Hermes-owned
# fact, never an inference from the route the profile currently happens to
# run. Inferring it means an enrolled role that has drifted (or been
# hand-edited) silently stops being governed exactly when governance matters
# most, and an ordinary profile that coincidentally shares a name and model
# starts being governed when it should stay native and unrestricted.
#
# The record is written only by the trusted Models-machine mutation, only for
# admitted profile ids, and lives under the hermes root (NOT under any single
# profile home) so it resolves identically while a request is scoped to a
# named profile.

ENROLLMENT_SCHEMA_VERSION = 1
ENROLLMENT_AUTHORITY = "raphael-models-machine"


class EnrollmentUnavailable(RuntimeError):
    """The enrollment record could not be read or written; fail closed."""


def enrollment_path():
    """Where the Hermes-owned Raphael enrollment record lives."""
    from hermes_constants import get_default_hermes_root

    return get_default_hermes_root() / "raphael" / "model_policy_enrollment.json"


# Re-entrancy depth for the registry lock, per THREAD (never inherited by a
# new one). ``flock`` is per-descriptor: a second acquire from the same process
# on a second descriptor blocks forever, so a transaction that wants to hold
# the lock across enrollment AND the steps that must succeed for it to stand
# has to join the outer hold rather than take it again.
_enrollment_lock_depth = threading.local()


@contextlib.contextmanager
def _enrollment_registry_lock():
    """Hold the one cross-process lock that orders enrollment mutations.

    Enrollment is a read-modify-replace of a single shared JSON document, so
    two processes enrolling DIFFERENT profiles concurrently would each write
    back the document they read and the later writer would drop the other's
    role — silently un-governing a role that a Models-machine write believed it
    had enrolled. A kernel-held ``flock`` on a stable sibling lock file (the
    same shape ``kanban_db`` uses for its ``<db>.init.lock``) serializes the
    whole read/merge/replace, so no retry loop is needed and no temporary file
    is orphaned. Fails closed: with no lock there is no enrollment write.

    Re-entrant on the same thread (see :func:`enrollment_transaction`), so an
    outer holder can call :func:`enroll_profiles` / :func:`restore_enrollment`
    without deadlocking against its own descriptor.
    """
    from pathlib import Path

    path = Path(enrollment_path())
    if getattr(_enrollment_lock_depth, "value", 0):
        _enrollment_lock_depth.value += 1
        try:
            yield path
        finally:
            _enrollment_lock_depth.value -= 1
        return
    lock_path = path.with_name(path.name + ".lock")
    handle = None
    try:
        if fcntl is None and msvcrt is None:  # pragma: no cover - exotic platform
            raise RuntimeError("no OS file-locking primitive is available")
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = lock_path.open("a+b")
        if fcntl is not None:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        else:  # pragma: no cover - Windows-only path
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
    except (OSError, RuntimeError) as exc:
        if handle is not None:
            handle.close()
        raise EnrollmentUnavailable(
            "the Raphael policy enrollment record could not be locked"
        ) from exc
    _enrollment_lock_depth.value = 1
    try:
        yield path
    finally:
        _enrollment_lock_depth.value = 0
        try:
            if fcntl is not None:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            else:  # pragma: no cover - Windows-only path
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
        handle.close()


@contextlib.contextmanager
def enrollment_transaction(profiles):
    """Enroll roles and hold the registry through everything that must follow.

    Enrollment and the strict audit record are one operation: neither is
    complete without the other. Holding the registry lock across BOTH makes
    them one registry transaction, which is what lets the rollback be a plain
    restore of the exact prior text.

    Without the outer hold, the rollback is unsafe under concurrency: this
    batch releases the lock after enrolling, a second batch enrolls a different
    role and commits, and then this batch's failure restores a whole-document
    snapshot that predates — and therefore erases — the other batch's
    successful enrollment. Serializing the two batches means the loser's
    snapshot already contains the winner's role, so restoring it preserves it.

    Ordering: always taken UNDER the caller's profile route locks (see
    ``hermes_cli.config.apply_profile_route_batch``), never the other way
    round, so the two lock families cannot deadlock.
    """
    with _enrollment_registry_lock():
        snapshot = enroll_profiles(profiles)
        try:
            yield snapshot
        except BaseException:
            restore_enrollment(snapshot)
            raise


def _load_enrollment(path) -> tuple:
    """Return ``(exact prior file text or None, validated document)``.

    The raw text is kept so a failed post-write step can restore the registry
    byte-for-byte — including "the file did not exist" — rather than a
    re-serialized equivalent.
    """
    try:
        if not path.is_file():
            return None, {"version": ENROLLMENT_SCHEMA_VERSION, "profiles": {}}
        text = path.read_text(encoding="utf-8")
        raw = json.loads(text)
    except (OSError, ValueError) as exc:
        raise EnrollmentUnavailable(
            "the Raphael policy enrollment record could not be read"
        ) from exc
    if (
        not isinstance(raw, dict)
        or raw.get("version") != ENROLLMENT_SCHEMA_VERSION
        or not isinstance(raw.get("profiles"), dict)
    ):
        raise EnrollmentUnavailable(
            "the Raphael policy enrollment record is not a shape this build wrote"
        )
    return text, raw


def _read_enrollment() -> dict:
    """Return the raw enrollment document, or raise when it is unusable."""
    from pathlib import Path

    return _load_enrollment(Path(enrollment_path()))[1]


def enrolled_profile_ids() -> frozenset[str]:
    """Return the profiles explicitly enrolled into Raphael policy.

    Raises :class:`EnrollmentUnavailable` when the record exists but cannot be
    read or is not this build's shape: a route-affecting write must refuse
    rather than assume "nothing is governed". Only admitted ids are returned,
    so a record naming a profile this build does not admit cannot widen
    governance either.
    """
    admitted = set(admitted_profile_ids())
    entries = _read_enrollment()["profiles"]
    return frozenset(
        name
        for name, entry in entries.items()
        if name in admitted
        and isinstance(entry, dict)
        and entry.get("authority") == ENROLLMENT_AUTHORITY
    )


def is_profile_enrolled(profile: str) -> bool:
    """Whether this exact profile is under Raphael policy right now."""
    return str(profile or "").strip() in enrolled_profile_ids()


def enroll_profiles(profiles) -> Optional[str]:
    """Enroll every named profile under one held registry lock.

    Returns the registry's EXACT prior file text (``None`` when there was no
    file), so a caller whose later step fails can restore the registry to the
    state it had before this call — see :func:`restore_enrollment`.

    Called by the trusted Models-machine mutation only, and only for admitted
    profile ids — an ordinary profile can never be pulled under the policy by
    any other surface. The document is re-read INSIDE the lock and merged, so a
    concurrent enrollment of a different profile is preserved rather than
    overwritten. Idempotent: enrolling an already-enrolled profile writes
    nothing.
    """
    from utils import atomic_json_write

    admitted = admitted_profile_ids()
    canonical = []
    for profile in profiles:
        name = str(profile or "").strip()
        if name not in admitted:
            raise ValueError("unadmitted Raphael profile id")
        canonical.append(name)

    with _enrollment_registry_lock() as path:
        prior_text, document = _load_enrollment(path)
        entries = document["profiles"]
        changed = False
        for name in canonical:
            entry = entries.get(name)
            if (
                isinstance(entry, dict)
                and entry.get("authority") == ENROLLMENT_AUTHORITY
            ):
                continue
            entries[name] = {"authority": ENROLLMENT_AUTHORITY}
            changed = True
        if changed:
            try:
                atomic_json_write(path, document)
            except OSError as exc:
                raise EnrollmentUnavailable(
                    "the Raphael policy enrollment record could not be written"
                ) from exc
        return prior_text


def enroll_profile(profile: str) -> None:
    """Record that ``profile`` is governed by Raphael policy from now on."""
    enroll_profiles([profile])


def restore_enrollment(snapshot: Optional[str]) -> None:
    """Put the registry back to the exact text :func:`enroll_profiles` saw.

    ``None`` means the record did not exist and is removed again. Restoring
    goes through the same lock as the mutation, and through the same atomic
    replace, so permissions, ownership and symlinks survive.
    """
    from utils import atomic_write_text

    with _enrollment_registry_lock() as path:
        try:
            if snapshot is None:
                path.unlink(missing_ok=True)
            else:
                atomic_write_text(path, snapshot, preserve_mode=True)
        except OSError as exc:
            raise EnrollmentUnavailable(
                "the Raphael policy enrollment record could not be restored"
            ) from exc


# ---------------------------------------------------------------------------
# Owner-approved model updates
# ---------------------------------------------------------------------------
#
# The route matrix is written in code, so on its own a new model version needs
# a code edit. One small Hermes-owned record lets an owner Decision move a
# model to its next version instead. Each entry is ONE Decision and covers
# every role and tier that runs the model it names. It changes only that
# model's version inside the same provider: never a provider, an effort or a
# role. An entry outside that boundary, or with no owner decision reference,
# is ignored, and a record that cannot be read leaves the matrix in force and
# refuses every write.
#
# Like the enrollment record it lives under the hermes root (NOT under any
# single profile home), so a worker whose HERMES_HOME is its profile home
# reads the same record, and it is written only under the enrollment registry
# lock.

_MODEL_UPDATES_SCHEMA_VERSION = 1
_MODEL_UPDATE_FIELDS = frozenset({
    "provider", "from_model", "to_model", "decision_ref", "approved_at", "state",
})
_MODEL_UPDATE_STATES = ("active", "rolled_back")
# One run of version digits, such as "5" or "6.1": the only part of a model id
# an update may change.
_VERSION_PART_RE = re.compile(r"[0-9]+(?:\.[0-9]+)*")


def _model_updates_path():
    """Where the Hermes-owned Raphael model update record lives."""
    from hermes_constants import get_default_hermes_root

    return get_default_hermes_root() / "raphael" / "model_policy_updates.json"


def _model_update_undo_path():
    """Where an unfinished undo keeps what its recovery needs, beside the record."""
    return _model_updates_path().with_name("model_policy_updates.undo.json")


def _refuse_while_undo_pending(entry: dict) -> None:
    """Only a pending undo's own flip is written until that undo is settled.

    Until it is committed, its recovery may put the whole prior record text
    back, which would erase any other entry written in between.
    """
    try:
        pending = json.loads(_model_update_undo_path().read_text(encoding="utf-8"))
    except FileNotFoundError:
        return
    except (OSError, ValueError) as exc:
        raise EnrollmentUnavailable("an unfinished model update undo could not be read") from exc
    if isinstance(pending, dict) and pending.get("phase") == "committed":
        return  # Only its receipt is owed; the record is not put back.
    stored = pending.get("entry") if isinstance(pending, dict) else None
    if not isinstance(stored, dict) or entry != {**stored, "state": "rolled_back"}:
        raise EnrollmentUnavailable("an unfinished model update undo is not settled yet")


def _load_model_updates(path, *, exact: bool = False) -> tuple:
    """Return ``(exact prior file text or None, validated document)``.

    Only a missing record reads as empty. Anything else at the path that is not
    a record of this build's shape, a directory included, fails closed.
    """
    try:
        try:  # A strict read takes only a missing file for no record: any other failed lookup raises.
            missing = not (path.stat() if _STRICT_MODEL_UPDATES.get() else path.exists())
        except FileNotFoundError:
            missing = True
        if missing:
            return None, {"version": _MODEL_UPDATES_SCHEMA_VERSION, "updates": []}
        if not path.is_file():
            raise EnrollmentUnavailable(
                "the Raphael model update record is not a file"
            )
        text = path.read_bytes().decode("utf-8") if exact else path.read_text(encoding="utf-8")
        raw = json.loads(text)
    except (OSError, ValueError) as exc:
        raise EnrollmentUnavailable(
            "the Raphael model update record could not be read"
        ) from exc
    if (
        not isinstance(raw, dict)
        or raw.get("version") != _MODEL_UPDATES_SCHEMA_VERSION
        or not isinstance(raw.get("updates"), list)
    ):
        raise EnrollmentUnavailable(
            "the Raphael model update record is not a shape this build wrote"
        )
    return text, raw


def _model_family(model: str) -> tuple:
    """``model`` with each run of version parts folded into one placeholder."""
    family = []
    for part in model.split("-"):
        if _VERSION_PART_RE.fullmatch(part):
            if family and family[-1] is None:
                continue
            part = None
        family.append(part)
    return tuple(family)


def _is_model_update(entry: Any) -> bool:
    """Whether ``entry`` is one owner Decision inside the record's boundary.

    Exactly this build's fields, so no entry can name a role, an effort or a
    second provider. The provider is admitted, the decision reference and the
    approval time are present, neither model is never-admissible, and the two
    models differ in their version parts only.
    """
    if not isinstance(entry, dict) or set(entry) != _MODEL_UPDATE_FIELDS:
        return False
    decision_ref = entry["decision_ref"]
    approved_at = entry["approved_at"]
    if (
        entry["provider"] not in admitted_provider_ids()
        or entry["state"] not in _MODEL_UPDATE_STATES
        or not isinstance(decision_ref, str)
        or not decision_ref.strip()
        or not (
            (isinstance(approved_at, str) and approved_at.strip())
            or (type(approved_at) is int and approved_at >= 0)
        )
    ):
        return False
    from_model, to_model = entry["from_model"], entry["to_model"]
    for model in (from_model, to_model):
        if not isinstance(model, str) or not model or model != model.strip():
            return False
        if any(marker in model.lower() for marker in _FORBIDDEN_MODEL_MARKERS):
            return False
    if from_model == to_model:
        return False
    return _model_family(from_model) == _model_family(to_model)


def read_model_updates() -> tuple[dict, ...]:
    """Return the owner-approved model updates the policy applies, in order.

    Entries outside the record's boundary are left out. Raises
    :class:`EnrollmentUnavailable` when the record cannot be read; every route
    read then applies the hard-coded matrix (see :func:`_model_updates`).
    """
    _prior_text, document = _load_model_updates(_model_updates_path())
    return tuple(
        dict(entry) for entry in document["updates"] if _is_model_update(entry)
    )


def _model_updates() -> tuple[dict, ...]:
    """The updates every route read applies: none when the record is unreadable."""
    try:
        return read_model_updates()
    except EnrollmentUnavailable:
        if _STRICT_MODEL_UPDATES.get():
            raise
        return ()


_STRICT_MODEL_UPDATES = contextvars.ContextVar("raphael_strict_model_updates", default=False)


def strict_configured_assignment_for(profile: str) -> ModelAssignment:
    """:func:`configured_assignment_for`, but a record that cannot be read raises, not reads as no updates."""
    token = _STRICT_MODEL_UPDATES.set(True)
    try:
        return configured_assignment_for(profile)
    finally:
        _STRICT_MODEL_UPDATES.reset(token)


def _apply_model_updates(
    route: ModelAssignment, updates
) -> tuple[ModelAssignment, frozenset[str]]:
    """Return ``route`` as the updates move it, and the models it ran before.

    Entries apply in record order, so a later Decision can move the version an
    earlier one introduced. An active entry moves the route when it starts from
    the model the route runs now, and the effort never changes. Every model an
    entry moved the route through (the ``from_model`` an active entry
    replaced, the ``to_model`` of one rolled back) still verifies the locks
    sealed on it, but only the current model can be minted.
    """
    model = route.model
    reached = {model}
    for update in updates:
        if update["provider"] != route.provider or update["from_model"] not in reached:
            continue
        reached.add(update["to_model"])
        if update["state"] == "active" and update["from_model"] == model:
            model = update["to_model"]
    if model != route.model:
        # Named by its exact model id, never by the replaced model's label.
        route = _assignment(
            route.profile, route.provider, model, model, route.reasoning_effort
        )
    return route, frozenset(reached - {model})


def model_after_approved_updates(
    assignee: Any, provider: Any, model: Any, execution_tier: Any
) -> Optional[str]:
    """Return the present model of a route that updates moved off ``model``.

    None unless the approved update record proves it for this exact role,
    provider and tier. So also when one of them is missing or not admitted, when
    the record cannot be read, and on a task-only route, which no update moves.
    """
    assignee, provider, model, _, tier = _normalized_lock_parts(
        assignee, provider, model, None, execution_tier
    )
    if (assignee, provider, tier) in _TASK_ONLY_ROUTES:
        return None
    try:
        route = _matrix_task_assignment(assignee, provider, tier)
    except ValueError:
        return None
    present, updated_from = _apply_model_updates(route, _model_updates())
    return present.model if model in updated_from else None


def _matrix_routes():
    """Routes that the role-wide model update flow manages."""
    yield from _ASSIGNMENTS.values()
    for (profile, provider), deep in _DEEP_ROUTES.items():
        yield _assignment(profile, provider, *deep)


def apply_model_update_record(update: Mapping[str, Any], *, exact: bool = False) -> Optional[str]:
    """Record one owner Decision's model update, or mark it rolled back.

    Returns the record's EXACT prior file text (``None`` when there was no
    file), so a caller whose later step fails can put it back — see
    :func:`restore_model_update_record`. *exact* (opt-in) keeps its newlines untranslated.

    One Decision is one entry. A new entry is active and starts from a model
    some role runs now; the only later change is that same entry going from
    ``active`` to ``rolled_back``. Recording what is already recorded writes
    nothing. The record is re-read INSIDE the enrollment registry lock, and an
    unreadable one is refused and left exactly as it is.
    """
    from utils import atomic_json_write

    entry = dict(update)
    if not _is_model_update(entry):
        raise ValueError("unadmitted Raphael model update")

    with _enrollment_registry_lock():
        _refuse_while_undo_pending(entry)
        path = _model_updates_path()
        prior_text, document = _load_model_updates(path, exact=exact)
        updates = document["updates"]
        current = [existing for existing in updates if _is_model_update(existing)]
        runs_now, ran = set(), set()
        for route in _matrix_routes():
            if route.provider == entry["provider"]:
                moved, updated_from = _apply_model_updates(route, current)
                runs_now.add(moved.model)
                ran |= updated_from | {moved.model}
        # An entry about a model no role on its provider ever ran changes
        # nothing, so it is refused rather than recorded.
        if entry["from_model"] not in ran:
            raise ValueError("unadmitted Raphael model update")
        recorded = [
            index
            for index, existing in enumerate(updates)
            if isinstance(existing, dict)
            and existing.get("decision_ref") == entry["decision_ref"]
        ]
        if not recorded:
            # A new Decision moves a model some role runs now.
            if entry["state"] != "active" or entry["from_model"] not in runs_now:
                raise ValueError("unadmitted Raphael model update")
            updates.append(entry)
        else:
            existing = updates[recorded[0]]
            if (
                len(recorded) != 1
                or not _is_model_update(existing)
                or {**existing, "state": None} != {**entry, "state": None}
            ):
                raise ValueError("this decision already records another model update")
            if existing["state"] == entry["state"]:
                return prior_text
            if entry["state"] != "rolled_back":
                raise ValueError("a rolled-back model update needs a new decision")
            updates[recorded[0]] = entry
        try:
            atomic_json_write(path, document)
        except OSError as exc:
            raise EnrollmentUnavailable(
                "the Raphael model update record could not be written"
            ) from exc
        return prior_text


def restore_model_update_record(snapshot: Optional[str], *, exact: bool = False) -> None:
    """Put the record back to the exact text :func:`apply_model_update_record` saw.

    ``None`` means the record did not exist and is removed again. Restoring
    goes through the same lock as the write, and through the same atomic
    replace, so permissions, ownership and symlinks survive. *exact* (opt-in)
    writes an ``exact=True`` snapshot back byte for byte.
    """
    from utils import atomic_write_text

    with _enrollment_registry_lock():
        path = _model_updates_path()
        try:
            if snapshot is None:
                path.unlink(missing_ok=True)
            else:
                atomic_write_text(path, snapshot, preserve_mode=True, exact=exact)
        except OSError as exc:
            raise EnrollmentUnavailable(
                "the Raphael model update record could not be restored"
            ) from exc


def model_machine_request(request: Any) -> bool:
    """True only for a verified bearer from the Models token provider."""
    state = getattr(request, "state", None)
    if not getattr(state, "token_authenticated", False):
        return False
    principal = getattr(state, "token_principal", None)
    return getattr(principal, "provider", None) == "raphael-models-token"


def require_models_machine_profile(
    request: Any,
    profile: Optional[str],
    *,
    allowed: tuple[Optional[str], ...],
) -> Optional[str]:
    """Bind Models-machine calls to the explicitly admitted profile set."""
    if not model_machine_request(request):
        return profile
    requested = str(profile or "").strip()
    canonical = None if not requested or requested.lower() == "current" else requested
    if canonical not in allowed:
        raise HTTPException(status_code=400, detail="Invalid profile")
    return canonical


def project_oauth_start(provider: str, payload: Mapping[str, Any]) -> dict:
    """Whitelist only fields required to finish the admitted native flow."""
    result = {
        "session_id": payload.get("session_id"),
        "flow": payload.get("flow"),
        "expires_in": payload.get("expires_in"),
    }
    if provider == "anthropic":
        result["auth_url"] = payload.get("auth_url")
    elif provider == "openai-codex":
        result.update({
            "user_code": payload.get("user_code"),
            "verification_url": payload.get("verification_url"),
            "poll_interval": payload.get("poll_interval"),
        })
    return result


def project_oauth_result(payload: Mapping[str, Any]) -> dict:
    """Return only the stable OAuth completion fields consumed by Workspace."""
    status = str(payload.get("status") or "")
    if status not in {"pending", "approved", "denied", "expired", "error"}:
        status = "error"
    return {"ok": payload.get("ok") is True, "status": status}


def project_oauth_poll(payload: Mapping[str, Any]) -> dict:
    """Remove provider error text and timing internals from machine polling."""
    status = str(payload.get("status") or "")
    if status not in {"pending", "approved", "denied", "expired", "error"}:
        status = "error"
    return {
        "session_id": str(payload.get("session_id") or ""),
        "status": status,
    }


def project_oauth_payload(payload: Mapping[str, Any]) -> dict:
    """Project the native provider list to non-secret admitted status only."""
    allowed = set(admitted_provider_ids())
    providers = []
    raw_rows = payload.get("providers")
    if isinstance(raw_rows, list):

        def _logged_in(raw: Any) -> bool:
            status = raw.get("status") if isinstance(raw, Mapping) else None
            return isinstance(status, Mapping) and status.get("logged_in") is True

        # Since 2026-09-23 every Claude lane borrows the one Server 1 Claude
        # Code login, which the native "anthropic" entry deliberately does not
        # read; for the owner that login is the Anthropic connection.
        claude_code_login = any(
            isinstance(raw, Mapping) and raw.get("id") == "claude-code" and _logged_in(raw)
            for raw in raw_rows
        )
        for raw in raw_rows:
            if not isinstance(raw, Mapping):
                continue
            provider_id = str(raw.get("id") or "")
            if provider_id not in allowed:
                continue
            logged_in = _logged_in(raw) or (
                provider_id == "anthropic" and claude_code_login
            )
            providers.append({
                "id": provider_id,
                "name": "Anthropic" if provider_id == "anthropic" else "OpenAI",
                "flow": "pkce" if provider_id == "anthropic" else "device_code",
                "status": {"logged_in": logged_in},
            })
    return {"providers": providers}


def _admitted_models_for(
    profile: Optional[str], provider: str, updates: tuple[dict, ...]
) -> set[str]:
    """Model ids selectable through a role-wide provider assignment.

    With no profile named (a generic availability read) this stays the whole
    provider-wide admitted set, exactly as before. The caller reads the update
    record one time and passes it in as ``updates``; this never reads it again.
    """
    key = str(profile or "").strip()
    if not key:
        return {
            _apply_model_updates(assignment, updates)[0].model
            for assignment in _ASSIGNMENTS.values()
            if assignment.provider == provider
        }
    try:
        base = _matrix_assignment(key, provider)
    except ValueError:
        return set()
    models = {_apply_model_updates(base, updates)[0].model}
    for tier in _EXECUTION_TIERS:
        route = _matrix_task_assignment(key, provider, tier)
        # A task-only route stays as qualified, as in task_assignment_for.
        if (key, provider, tier) not in _TASK_ONLY_ROUTES:
            route = _apply_model_updates(route, updates)[0]
        models.add(route.model)
    return models


def _assignment_payload(assignment: ModelAssignment) -> dict:
    return {
        "profile": assignment.profile,
        "provider": assignment.provider,
        "model": assignment.model,
        "model_label": assignment.model_label,
        "reasoning_effort": assignment.reasoning_effort,
        "recommended": assignment.recommended,
    }


def project_options_payload(
    payload: Mapping[str, Any],
    *,
    profile: Optional[str] = None,
    revision: Optional[str] = None,
) -> dict:
    """Project native availability plus Hermes' canonical role policy.

    For a named profile, selectable models come from role-wide assignments
    and their task tiers. A task-only provider needs a task lock.
    """
    # An owner undo can replace the record while this response is built.
    updates = _model_updates()
    admitted = {
        provider: _admitted_models_for(profile, provider, updates)
        for provider in admitted_provider_ids()
    }
    rows = []
    raw_rows = payload.get("providers")
    if isinstance(raw_rows, list):
        for raw in raw_rows:
            if not isinstance(raw, Mapping):
                continue
            provider = str(raw.get("slug") or raw.get("id") or "")
            if provider not in admitted:
                continue
            models = raw.get("models")
            safe_models = []
            if isinstance(models, list):
                for item in models:
                    model_id = (
                        str(item.get("id") or item.get("model") or "")
                        if isinstance(item, Mapping)
                        else str(item or "")
                    )
                    if model_id in admitted[provider]:
                        safe_models.append(model_id)
            base_assignment = _ASSIGNMENTS.get((str(profile or ""), provider))
            task_routes = None
            if base_assignment is not None:
                base_assignment, _ = _apply_model_updates(base_assignment, updates)
                task_routes = {}
                for tier in sorted(_EXECUTION_TIERS):
                    key = (base_assignment.profile, provider, tier)
                    route = _matrix_task_assignment(*key)
                    # A task-only route stays as qualified, as in task_assignment_for.
                    if key not in _TASK_ONLY_ROUTES:
                        route, _ = _apply_model_updates(route, updates)
                    task_routes[tier] = _assignment_payload(route)
            rows.append({
                "slug": provider,
                "authenticated": raw.get("authenticated") is True,
                "models": safe_models,
                "assignment": (
                    _assignment_payload(base_assignment)
                    if base_assignment is not None
                    else None
                ),
                "task_routes": task_routes,
            })
    return {"profile": profile, "revision": revision, "providers": rows}


_LITERAL_ROUTES = (
    ("GET", "/api/providers/oauth"),
    ("POST", "/api/providers/oauth/anthropic/start"),
    ("POST", "/api/providers/oauth/openai-codex/start"),
    ("POST", "/api/providers/oauth/anthropic/submit"),
    ("DELETE", "/api/providers/oauth/anthropic"),
    ("DELETE", "/api/providers/oauth/openai-codex"),
    # The machine-wide build sign-in (a pasted Claude Code setup token) and the
    # Claude usage left on the account; neither route ever answers the token.
    ("PUT", "/api/providers/build-sign-in"),
    ("GET", "/api/providers/build-sign-in"),
    ("GET", "/api/providers/usage/anthropic"),
    ("GET", "/api/model/options"),
    ("GET", "/api/model/info"),
    ("PUT", "/api/profiles/raphael-planner/model"),
    ("PUT", "/api/profiles/default/model"),
    ("PUT", "/api/profiles/raphael-business/model"),
    ("PUT", "/api/profiles/raphael-designer/model"),
    ("PUT", "/api/profiles/raphael-claude-worker/model"),
    ("PUT", "/api/profiles/raphael-builder/model"),
    ("PUT", "/api/profiles/raphael-verifier/model"),
    # One all-or-nothing multi-role selection. Workspace calls this instead of
    # emulating a transaction across several single-profile writes.
    ("POST", "/api/profiles/model-batch"),
    # Settings: undo the last model update, start a practice update.
    ("POST", "/api/model-updates/undo"),
    ("POST", "/api/model-updates/practice"),
)
_TEMPLATE_ROUTES = (("GET", "/api/providers/oauth/openai-codex/poll/{session_id}"),)


def register_models_machine_routes() -> None:
    register_machine_token_family(token_store.MODELS_TOKEN_PREFIX, strict_audit=True)
    for method, path in _LITERAL_ROUTES:
        register_token_route(
            path,
            method=method,
            required_scope=token_store.MODELS_SCOPE,
            optional=True,
            strict_audit=True,
        )
    for method, path in _TEMPLATE_ROUTES:
        register_token_route_template(
            path,
            method=method,
            required_scope=token_store.MODELS_SCOPE,
            optional=True,
            strict_audit=True,
        )


def audit_models_machine_success(
    request: Request,
    *,
    action: str,
    profile: Optional[str] = None,
    provider: Optional[str] = None,
    model: Optional[str] = "unknown",
) -> None:
    """Durably audit a successful Models-machine request, or fail closed.

    For a read, which has nothing to roll back: one line, one ``fsync``, 503 on
    an unwritable log. Route and enrollment changes never come through here —
    they go through :func:`journal_models_machine_batch_success`, whose record
    is only exposed once the change itself is durably committed.

    ``model`` is the model the caller already read for its answer, recorded
    exactly as passed. An action with no model of its own passes none and
    records ``"unknown"``.
    """
    entries = _models_machine_entries(request, action=action, roles=[(profile, provider, model)])
    if entries is None:
        return
    try:
        audit_log_batch(entries, strict=True)
        request.state.token_route_audited = True
    except AuditWriteError as exc:
        raise HTTPException(status_code=503, detail="Service Unavailable") from exc


def _models_machine_entries(
    request: Request,
    *,
    action: str,
    roles: "list[tuple[Optional[str], Optional[str], Optional[str]]]",
) -> "Optional[list[tuple[AuditEvent, dict]]]":
    """One record per role, or ``None`` when this is not a Models-machine call.

    Each role is ``(profile, provider, model)`` exactly as the caller passed it.
    Nothing here reads the configuration or the model policy a second time: the
    record holds what the read reported or what the write put on disk, never a
    later reading that may already describe a different route.
    """
    if not model_machine_request(request):
        return None
    principal = request.state.token_principal
    route_template = getattr(
        request.state, "token_route_template", request.url.path
    )
    ip = transport_peer_ip(request)
    return [
        (
            AuditEvent.TOKEN_AUTH_SUCCESS,
            {
                "provider": principal.provider,
                "principal": principal.principal,
                "credential_id": principal.credential_id,
                "grant": token_store.MODELS_GRANT,
                "source": "raphael-models",
                "method": request.method,
                "route_template": route_template,
                "action": action,
                "profile": profile,
                "model_provider": provider,
                "model": model,
                "decision": "allow",
                "status": 200,
                "ip": ip,
            },
        )
        for profile, provider, model in roles
    ]


class _JournalledBatchAudit:
    """A journalled Models-machine batch awaiting its commit."""

    def __init__(self, batch: "Optional[AuditBatch]"):
        self._batch = batch

    def commit(self) -> None:
        if self._batch is None:
            return
        try:
            commit_audit_batch(self._batch)
        except AuditRollbackUncertain as exc:
            # A different fact from "nothing was recorded": the commit line
            # reached the log and could not be proven gone, so the log may
            # already be asserting this batch. Failing the request here made the
            # caller roll the whole operation back, which is the one outcome
            # this two-phase record exists to prevent — a durable
            # ``decision=allow`` for routes that were reverted.
            #
            # So the batch is treated as COMMITTED and rolled forward. Every
            # write it owed (the configs, the enrollment) had already landed
            # before this call; the only thing in doubt is whether the audit
            # line survives a power loss, and a log that may be missing a
            # record for a change that really happened is strictly weaker than
            # a log asserting one that did not. Reported once, loudly, for an
            # operator.
            logger.error(
                "Models batch audit commit could not be confirmed durable; the "
                "route change stands and the dashboard-auth log may be missing "
                "its record: %s",
                exc,
            )
            return
        except AuditWriteError as exc:
            raise HTTPException(
                status_code=503, detail="Service Unavailable"
            ) from exc


def journal_models_machine_batch_success(
    request: Request,
    *,
    action: str,
    roles: "list[tuple[Optional[str], Optional[str]]]",
    models: Optional[Mapping[str, Optional[str]]] = None,
) -> _JournalledBatchAudit:
    """Journal a whole Models-machine route operation, or fail closed.

    One record per role, and ONE durable batch for the operation, exposed only
    once the caller commits it. Auditing each role as it completed — or even
    auditing them together while the operation could still be reverted — would
    leave a rolled-back batch's roles recorded as ``decision="allow"``: a
    durable claim of success for a change that never took effect. A short
    write, a failed ``fsync`` after the bytes landed, a rollback, a restart, or
    a concurrent batch all leave this one uncommitted, and an uncommitted batch
    is not a record of anything.

    The caller commits as the LAST durable act of the operation, so what the
    log ends up asserting is what actually happened.

    ``models`` maps each role's profile to the model the caller wrote for it,
    recorded exactly as passed. A role it does not name records ``"unknown"``.
    """
    entries = _models_machine_entries(
        request,
        action=action,
        roles=[
            (profile, provider, (models or {}).get(profile, "unknown"))
            for profile, provider in roles
        ],
    )
    if entries is None:
        return _JournalledBatchAudit(None)
    try:
        batch = begin_audit_batch(entries)
    except AuditWriteError as exc:
        raise HTTPException(status_code=503, detail="Service Unavailable") from exc
    request.state.token_route_audited = True
    return _JournalledBatchAudit(batch)
