"""Item 32Q: Raphael may manage only its admitted native model lanes."""

import contextlib
import errno
import hashlib
import io
import json
import os
import stat
from types import SimpleNamespace
from pathlib import Path

import pytest
import yaml
from fastapi import HTTPException

from hermes_cli import web_server
from hermes_cli.web_models import (
    ProfileModelBatchEntry,
    ProfileModelBatchUpdate,
    ProfileModelUpdate,
)
from hermes_cli.web_routers import profiles as profile_routes
from plugins.dashboard_auth.raphael_workspace import model_policy
from plugins.dashboard_auth.raphael_workspace.model_policy import (
    assignment_for,
    configured_assignment_for,
    model_machine_request,
    normalize_execution_tier,
    project_oauth_poll,
    project_oauth_result,
    project_oauth_start,
    project_options_payload,
    require_models_machine_profile,
    resolve_task_assignment,
    task_assignment_for,
    validate_assignment,
    validate_runtime_assignment,
)


@pytest.mark.parametrize(
    ("profile", "provider", "model", "label", "effort"),
    [
        ("raphael-planner", "anthropic", "claude-opus-5-5", "Claude Opus 5.5", "max"),
        ("default", "anthropic", "claude-opus-5-5", "Claude Opus 5.5", "max"),
        ("raphael-business", "anthropic", "claude-sonnet-5-5", "Claude Sonnet 5.5", "high"),
        ("raphael-designer", "anthropic", "claude-opus-5-5", "Claude Opus 5.5", "max"),
        (
            "raphael-claude-worker", "anthropic", "claude-sonnet-5-5",
            "Claude Sonnet 5.5 + Claude Code", "max",
        ),
        ("raphael-builder", "anthropic", "claude-sonnet-5-5", "Claude Sonnet 5.5", "max"),
        ("raphael-verifier", "openai-codex", "gpt-6.3-astra", "GPT-6.3 Astra", "xhigh"),
        ("raphael-verifier", "anthropic", "claude-opus-5-5", "Claude Opus 5.5", "max"),
        ("raphael-planner", "openai-codex", "gpt-6.1-sol", "GPT-6.1 Sol", "max"),
        ("default", "openai-codex", "gpt-6.1-sol", "GPT-6.1 Sol", "max"),
        ("raphael-business", "openai-codex", "gpt-5.6-terra", "GPT-5.6 Terra", "max"),
    ],
)
def test_admitted_assignment_is_role_bound(profile, provider, model, label, effort):
    assignment = assignment_for(profile, provider)
    assert assignment.provider == provider
    assert assignment.model == model
    assert assignment.model_label == label
    assert assignment.reasoning_effort == effort
    validate_assignment(
        profile,
        assignment.provider,
        assignment.model,
        assignment.reasoning_effort,
        disable_fallbacks=True,
    )


@pytest.mark.parametrize(
    ("profile", "provider", "model", "effort", "disable_fallbacks"),
    [
        ("raphael-planner", "anthropic", "claude-fable-5", "max", True),
        ("default", "anthropic", "claude-opus-ultracode-1", "max", True),
        ("raphael-planner", "anthropic", "claude-opus-5", "max", True),
        ("default", "anthropic", "claude-sonnet-5", "max", True),
        ("default", "openai-codex", "gpt-5.6-terra", "xhigh", True),
        ("default", "openai-codex", "gpt-5.6-sol", "xhigh", True),
        ("default", "openai-codex", "gpt-5.6-sol", "xhigh", False),
        ("other-profile", "anthropic", "claude-opus-5", "max", True),
        # High-risk coding may not leave the Claude family, and independent
        # verification may only fall back to the strongest Claude model, never
        # to the builder's own Sonnet lane.
        ("raphael-builder", "openai-codex", "gpt-5.6-terra", "max", True),
        ("raphael-builder", "openai-codex", "gpt-5.6-sol", "max", True),
        ("raphael-verifier", "anthropic", "claude-sonnet-5", "max", True),
        ("raphael-verifier", "anthropic", "claude-opus-5", "high", True),
        ("raphael-verifier", "anthropic", "claude-opus-5-5", "high", True),
        # A superseded base route is history for lock validation only; it is
        # never a configurable profile route again.
        ("default", "anthropic", "claude-opus-5", "max", True),
        ("default", "openai-codex", "gpt-5.6-sol", "max", True),
        ("raphael-verifier", "openai-codex", "gpt-5.6-sol", "max", True),
        ("default", "openai-codex", "gpt-6-sol", "max", True),
        ("raphael-planner", "openai-codex", "gpt-6-sol", "max", True),
        ("raphael-verifier", "openai-codex", "gpt-6-sol", "max", True),
        ("raphael-builder", "anthropic", "claude-sonnet-5", "max", True),
        # The superseded deep-only Astra lane was never a base route, and
        # business routine keeps its owner-approved effort rather than
        # drifting up to max.
        ("raphael-verifier", "openai-codex", "gpt-6-astra", "xhigh", True),
        ("raphael-business", "anthropic", "claude-sonnet-5", "max", True),
        ("raphael-business", "openai-codex", "gpt-6-sol", "max", True),
    ],
)
def test_unadmitted_or_fallback_capable_assignment_fails_closed(
    profile, provider, model, effort, disable_fallbacks
):
    with pytest.raises(ValueError):
        validate_assignment(
            profile,
            provider,
            model,
            effort,
            disable_fallbacks=disable_fallbacks,
        )


# The owner-approved effective policy: (profile, provider) -> routine, deep, as
# (model, model_label, reasoning_effort).
_OPUS_55 = ("claude-opus-5-5", "Claude Opus 5.5", "max")
_OPUS_55_WORKER = ("claude-opus-5-5", "Claude Opus 5.5 + Claude Code", "max")
_SONNET_55 = ("claude-sonnet-5-5", "Claude Sonnet 5.5", "max")
_SONNET_55_WORKER = ("claude-sonnet-5-5", "Claude Sonnet 5.5 + Claude Code", "max")
_SOL_61 = ("gpt-6.1-sol", "GPT-6.1 Sol", "max")
_ASTRA_63 = ("gpt-6.3-astra", "GPT-6.3 Astra", "xhigh")
_APPROVED_ROUTES = {
    ("default", "anthropic"): (_OPUS_55, _OPUS_55),
    ("raphael-planner", "anthropic"): (_OPUS_55, _OPUS_55),
    ("raphael-designer", "anthropic"): (_OPUS_55, _OPUS_55),
    ("raphael-claude-worker", "anthropic"): (_SONNET_55_WORKER, _OPUS_55_WORKER),
    ("raphael-builder", "anthropic"): (_SONNET_55, _OPUS_55),
    ("raphael-business", "anthropic"): (
        ("claude-sonnet-5-5", "Claude Sonnet 5.5", "high"), _OPUS_55,
    ),
    ("raphael-verifier", "openai-codex"): (_ASTRA_63, _ASTRA_63),
    ("raphael-verifier", "anthropic"): (_OPUS_55, _OPUS_55),
    ("default", "openai-codex"): (_SOL_61, _SOL_61),
    ("raphael-planner", "openai-codex"): (_SOL_61, _SOL_61),
    ("raphael-business", "openai-codex"): (
        ("gpt-5.6-terra", "GPT-5.6 Terra", "max"),
        ("gpt-5.6-terra", "GPT-5.6 Terra", "max"),
    ),
}


@pytest.mark.parametrize(("profile", "provider"), sorted(_APPROVED_ROUTES))
def test_every_task_route_resolves_to_the_approved_effective_policy(profile, provider):
    routine_route, deep_route = _APPROVED_ROUTES[(profile, provider)]
    for tier, (model, label, effort) in (
        ("routine", routine_route), ("deep", deep_route),
    ):
        route = task_assignment_for(profile, provider, tier)
        assert (route.profile, route.provider) == (profile, provider)
        assert (route.model, route.model_label, route.reasoning_effort) == (
            model, label, effort,
        ), tier
        # Every approved route is also exactly what a new lock may bind.
        assert model_policy.mint_policy_lock(
            profile, provider, model, effort, tier,
        ).startswith(f"{model_policy.POLICY_LOCK_AUTHORITY}:v")
        # ...and the runtime validator admits it for the role.
        assert validate_runtime_assignment(
            profile, provider, model, effort, disable_fallbacks=True,
        ) == route
    # The routine route is the role's configured base route.
    assert task_assignment_for(profile, provider, "routine") == assignment_for(
        profile, provider
    )


def test_the_matrix_admits_no_new_role_provider_pairs():
    """The migration re-points existing lanes; it never wakes a new one."""
    assert set(model_policy._ASSIGNMENTS) == set(_APPROVED_ROUTES)
    # A deep route exists only where a base route is already admitted.
    assert set(model_policy._DEEP_ROUTES) <= set(model_policy._ASSIGNMENTS)


def test_preserved_efforts_survive_the_migration():
    """Only the OpenAI verifier and routine Anthropic business work differ from max."""
    for profile, provider in _APPROVED_ROUTES:
        if (profile, provider) == ("raphael-business", "anthropic"):
            continue
        expected = "xhigh" if (profile, provider) == ("raphael-verifier", "openai-codex") else "max"
        assert assignment_for(profile, provider).reasoning_effort == expected
        assert task_assignment_for(profile, provider, "routine").reasoning_effort == expected
    business = task_assignment_for("raphael-business", "anthropic", "routine")
    assert (business.model, business.reasoning_effort) == ("claude-sonnet-5-5", "high")
    business_deep = task_assignment_for("raphael-business", "anthropic", "deep")
    assert (business_deep.model, business_deep.reasoning_effort) == (
        "claude-opus-5-5", "max",
    )


def test_task_route_uses_opus_max_only_for_deep_anthropic_work():
    routine = task_assignment_for(
        "raphael-claude-worker", "anthropic", "routine"
    )
    deep = task_assignment_for("raphael-claude-worker", "anthropic", "deep")

    assert (routine.model, routine.reasoning_effort) == (
        "claude-sonnet-5-5",
        "max",
    )
    assert (deep.model, deep.reasoning_effort) == ("claude-opus-5-5", "max")
    assert deep.model_label == "Claude Opus 5.5 + Claude Code"
    # The OpenAI family has no deep lane: every OpenAI pair, the verifier's
    # included, keeps its base route for deep work.
    for profile in ("default", "raphael-planner", "raphael-business", "raphael-verifier"):
        assert task_assignment_for(
            profile, "openai-codex", "deep"
        ) == assignment_for(profile, "openai-codex")


def test_deep_builder_cannot_leave_the_claude_family():
    """At the deep tier, delivery/infrastructure work is high-risk coding: Claude only.

    Both directions matter. The OpenAI builder assignment must not exist
    (option exposure and setup selection both read the matrix), and no lock
    naming that route may be mintable.
    """
    tier = "deep"
    with pytest.raises(ValueError):
        assignment_for("raphael-builder", "openai-codex")
    with pytest.raises(ValueError):
        task_assignment_for("raphael-builder", "openai-codex", tier)
    for model, effort in (
        ("gpt-5.6-terra", "max"),
        ("gpt-6.1-sol", "max"),
        ("gpt-6.2-sol", "max"),
        ("gpt-6-sol", "max"),
        ("gpt-6-astra", "xhigh"),
    ):
        with pytest.raises(ValueError):
            model_policy.mint_policy_lock(
                "raphael-builder", "openai-codex", model, effort, tier,
            )
    # The admitted deep builder lane is Claude Opus 5.5 at max, and nothing else.
    deep = task_assignment_for("raphael-builder", "anthropic", "deep")
    assert (deep.provider, deep.model, deep.reasoning_effort) == (
        "anthropic", "claude-opus-5-5", "max",
    )
    assert model_policy.mint_policy_lock(
        "raphael-builder", "anthropic", "claude-opus-5-5", "max", "deep",
    ).startswith(f"{model_policy.POLICY_LOCK_AUTHORITY}:v")


@pytest.mark.parametrize(
    ("role", "approved_tiers"),
    [("raphael-claude-worker", ("routine", "deep")), ("raphael-builder", ("routine",))],
)
def test_openai_task_route_requires_an_exact_lock(role, approved_tiers):
    """Each alternate OpenAI route needs a lock for its exact role and tier; the deep Builder has none.

    The routine routes are retry-only (the routine Worker since item 216 (a)), so only the owner's retry mints them.
    """
    with pytest.raises(ValueError):
        assignment_for(role, "openai-codex")
    for tier in ("routine", "deep"):
        if tier in approved_tiers:
            lane = task_assignment_for(role, "openai-codex", tier)
            assert (lane.model, lane.reasoning_effort) == ("gpt-6.2-sol", "max")
            assert model_policy.mint_policy_lock(
                role, "openai-codex", lane.model, lane.reasoning_effort, tier,
                owner_retry=tier == "routine",
            ).startswith(f"{model_policy.POLICY_LOCK_AUTHORITY}:v")
        else:
            with pytest.raises(ValueError):
                task_assignment_for(role, "openai-codex", tier)
            with pytest.raises(ValueError):
                model_policy.mint_policy_lock(role, "openai-codex", "gpt-6.2-sol", "max", tier)
        for model, effort in (
            ("gpt-5.6-terra", "max"),
            ("gpt-6.1-sol", "max"),
            ("gpt-6-sol", "max"),
            ("gpt-6-astra", "xhigh"),
            ("gpt-6.2-sol", "high"),
        ):
            with pytest.raises(ValueError):
                model_policy.mint_policy_lock(role, "openai-codex", model, effort, tier)

    deep = task_assignment_for(role, "anthropic", "deep")
    assert (deep.provider, deep.model, deep.reasoning_effort) == (
        "anthropic", "claude-opus-5-5", "max",
    )
    assert model_policy.mint_policy_lock(
        role, deep.provider, deep.model, deep.reasoning_effort, "deep",
    ).startswith(f"{model_policy.POLICY_LOCK_AUTHORITY}:v")


RETRY_ONLY_ROUTE = ("raphael-builder", "openai-codex", "gpt-6.2-sol", "max", "routine")
DEEP_WORKER_ROUTE = ("raphael-claude-worker", "openai-codex", "gpt-6.2-sol", "max", "deep")


def _lock_the_previous_head_minted(*route):
    """The lock of the head before the retry-only gate: its authority, its version and the digest of the five parts."""
    return (
        f"{model_policy.POLICY_LOCK_AUTHORITY}:v{model_policy.POLICY_LOCK_VERSION}"
        f":{model_policy._lock_digest(*route)}"
    )


def _old_refusal(route):
    """The message the ordinary mint gave this route before the gate: the route check's own text."""
    return model_policy._route_authority_error(
        *model_policy._normalized_lock_parts(*route), admit_pinned_effort=True,
    )


ROUTINE_WORKER_ROUTE = ("raphael-claude-worker", "openai-codex", "gpt-6.2-sol", "max", "routine")


@pytest.mark.parametrize("route", [RETRY_ONLY_ROUTE, ROUTINE_WORKER_ROUTE], ids=["builder", "worker"])
def test_only_an_owner_retry_mints_the_routine_builder_alternate_lock(route):
    with pytest.raises(ValueError, match="retry") as refused:
        model_policy.mint_policy_lock(*route)
    assert _old_refusal(route) is None
    assert str(refused.value)
    with pytest.raises(ValueError, match="retry"):
        model_policy.mint_policy_lock(*route, owner_retry=False)

    lock = model_policy.mint_policy_lock(*route, owner_retry=True)
    assert model_policy.policy_lock_error(lock, *route) is None
    # The lock has the same form as the lock that the head before the gate stored for a route, and it verifies.
    stored = _lock_the_previous_head_minted(*route)
    assert lock == stored
    assert model_policy.policy_lock_error(stored, *route) is None


@pytest.mark.parametrize("flag", [1, "yes", "True", None, 0, "", [True], 1.0], ids=repr)
def test_only_the_boolean_true_is_an_owner_retry(flag):
    with pytest.raises(ValueError, match="retry"):
        model_policy.mint_policy_lock(*RETRY_ONLY_ROUTE, owner_retry=flag)


def test_a_retry_flag_is_keyword_only():
    with pytest.raises(TypeError):
        model_policy.mint_policy_lock(*RETRY_ONLY_ROUTE, True)


@pytest.mark.parametrize(
    "route",
    [
        pytest.param(("raphael-builder ", " openai-codex", "gpt-6.2-sol", " MAX ", " Routine"), id="spaced_and_cased"),
        pytest.param(("raphael-builder", "openai-codex", "gpt-6.2-sol ", "Max", "ROUTINE"), id="cased"),
    ],
)
def test_the_normalized_route_is_what_the_gate_reads(route):
    with pytest.raises(ValueError, match="retry"):
        model_policy.mint_policy_lock(*route)
    assert model_policy.mint_policy_lock(*route, owner_retry=True) == _lock_the_previous_head_minted(
        *RETRY_ONLY_ROUTE
    )


@pytest.mark.parametrize(
    "route",
    [
        pytest.param(("raphael-builder", "openai-codex", "gpt-6.2-sol", "max", "deep"), id="builder_deep"),
        pytest.param(("raphael-builder", "openai-codex", "gpt-6.2", "max", "routine"), id="wrong_model"),
        pytest.param(("raphael-builder", "openai-codex", "gpt-6.2-sol", "high", "routine"), id="wrong_effort"),
        pytest.param(("raphael-builder", "openai-codex", "gpt-6.2-sol", "max", "urgent"), id="wrong_tier"),
        pytest.param(("raphael-builder", "openai-codex", "gpt-6.2-sol", "max", ""), id="no_tier"),
        pytest.param(("raphael-builder", "openai-codex", "", "", "routine"), id="empty"),
        pytest.param(("raphael-builder", "openai-codex", None, None, "routine"), id="missing"),
        pytest.param(("raphael-builder", "openai-codex", "gpt-6.2-sol\x00", "max", "routine"), id="nul_in_model"),
        pytest.param(("raphael-builder\x00", "openai-codex", "gpt-6.2-sol", "max", "routine"), id="nul_in_role"),
        pytest.param(("raphael-builder", "openai-codex", "gpt-6.2-sol", "max", "routine\x00"), id="nul_in_tier"),
        pytest.param(("raphaël-builder", "openai-codex", "gpt-6.2-sol", "max", "routine"), id="multibyte_role"),
        pytest.param(("raphael-builder", "openai-codex", "gpt-6.2-sol中文", "max", "routine"), id="multibyte_model"),
        pytest.param(("raphael-builder", "openai-codex", "gpt-6.2-sol", "max", "routîne"), id="multibyte_tier"),
    ],
)
def test_a_route_the_gate_does_not_hold_is_refused_by_the_route_check_with_or_without_a_retry(route):
    expected = _old_refusal(route)
    assert expected
    for flag in (False, True):
        with pytest.raises(ValueError) as refused:
            model_policy.mint_policy_lock(*route, owner_retry=flag)
        assert str(refused.value) == expected
    with pytest.raises(ValueError) as refused:
        model_policy.mint_policy_lock(*route)
    assert str(refused.value) == expected


def test_the_retry_only_gate_leaves_the_deep_worker_lane_and_every_claude_route_to_the_plain_call():
    plain = model_policy.mint_policy_lock(*DEEP_WORKER_ROUTE)
    assert plain == _lock_the_previous_head_minted(*DEEP_WORKER_ROUTE)
    assert model_policy.policy_lock_error(plain, *DEEP_WORKER_ROUTE) is None
    assert model_policy.mint_policy_lock(*DEEP_WORKER_ROUTE, owner_retry=True) == plain

    for role in ("raphael-builder", "raphael-claude-worker"):
        for tier in ("routine", "deep"):
            claude = task_assignment_for(role, "anthropic", tier)
            for effort in {claude.reasoning_effort, "max"}:
                route = (role, "anthropic", claude.model, effort, tier)
                lock = model_policy.mint_policy_lock(*route)
                assert lock == _lock_the_previous_head_minted(*route)
                assert model_policy.policy_lock_error(lock, *route) is None
                assert model_policy.mint_policy_lock(*route, owner_retry=True) == lock
    role_wide = assignment_for("raphael-planner", "anthropic")
    route = ("raphael-planner", "anthropic", role_wide.model, role_wide.reasoning_effort, "routine")
    assert model_policy.mint_policy_lock(*route) == _lock_the_previous_head_minted(*route)


def test_role_wide_model_update_does_not_move_the_task_only_route():
    """A role-wide update that shares the task-only model leaves that route alone.

    An update names a provider and a model, never the task route, so the
    route, its one mintable lock and the locks it admits stay as qualified.
    """
    role, provider, tier = "raphael-claude-worker", "openai-codex", "deep"
    model, effort = "gpt-6.2-sol", "max"
    route = (role, provider, model, effort, tier)
    updates = [
        ("gpt-6.1-sol", "gpt-6.2-sol"),
        ("gpt-6.2-sol", "gpt-6.3-sol"),  # starts from the task-only model
        ("gpt-6.3-sol", "gpt-6.4-sol"),  # a follow-on update
    ]
    decisions = [
        {
            "provider": provider,
            "from_model": from_model,
            "to_model": to_model,
            "decision_ref": f"decision-{number}",
            "approved_at": "2026-11-26T09:00:00Z",
            "state": "active",
        }
        for number, (from_model, to_model) in enumerate(updates, start=1)
    ]

    # No role-wide route runs the task-only model, so no update can start from it yet.
    with pytest.raises(ValueError):
        model_policy.apply_model_update_record(decisions[1])
    lane = task_assignment_for(role, provider, tier)
    assert (lane.model, lane.reasoning_effort) == (model, effort)
    lock = model_policy.mint_policy_lock(*route)

    for count, decision in enumerate(decisions, start=1):
        model_policy.apply_model_update_record(decision)
        step = f"after {decision['from_model']} -> {decision['to_model']}"

        assert task_assignment_for(role, provider, tier) == lane, step
        assert model_policy.mint_policy_lock(*route) == lock, step
        assert model_policy.policy_lock_error(lock, *route) is None, step
        recorded = [d["to_model"] for d in decisions[:count]]
        for successor in [name for name in recorded if name != model]:
            moved = (role, provider, successor, effort, tier)
            with pytest.raises(ValueError):
                model_policy.mint_policy_lock(*moved)
            assert model_policy.policy_lock_error(_sealed(*moved), *moved) is not None, step

        # The update still moves every role-wide route that ran its from-model.
        for planner in (
            assignment_for("raphael-planner", provider),
            task_assignment_for("raphael-planner", provider, tier),
        ):
            assert (planner.model, planner.reasoning_effort) == (decision["to_model"], "max"), step
        for verifier in (
            assignment_for("raphael-verifier", provider),
            task_assignment_for("raphael-verifier", provider, tier),
        ):
            assert (verifier.model, verifier.reasoning_effort) == (
                "gpt-6.3-astra", "xhigh",
            ), step

    for claude in (
        assignment_for(role, "anthropic"),
        task_assignment_for(role, "anthropic", "routine"),
    ):
        assert (claude.model, claude.reasoning_effort) == ("claude-sonnet-5-5", "max")
    deep = task_assignment_for(role, "anthropic", "deep")
    assert (deep.model, deep.reasoning_effort) == ("claude-opus-5-5", "max")
    with pytest.raises(ValueError):
        assignment_for(role, provider)
    # The routine task-only route of item 216 (a) does not move either.
    routine = task_assignment_for(role, provider, "routine")
    assert (routine.model, routine.reasoning_effort) == (model, effort)


@pytest.mark.parametrize("tier", ["routine", "deep"])
def test_independent_review_recommends_openai_and_admits_only_the_claude_security_lane(tier):
    """The verifier stays independent of the builder's lane.

    The OpenAI route remains the recommended one (GPT-6.3 Astra / xhigh for routine
    and deep work alike); the named Claude Security lane
    resolves to Claude Opus 5.5 / max on every tier and is never presented as
    recommended, and a Sonnet lane is refused.
    """
    claude_lane = assignment_for("raphael-verifier", "anthropic")
    assert (claude_lane.model, claude_lane.reasoning_effort, claude_lane.recommended) == (
        "claude-opus-5-5", "max", False,
    )
    assert task_assignment_for("raphael-verifier", "anthropic", tier) == claude_lane
    assert model_policy.mint_policy_lock(
        "raphael-verifier", "anthropic", "claude-opus-5-5", "max", tier,
    ).startswith(f"{model_policy.POLICY_LOCK_AUTHORITY}:v")
    with pytest.raises(ValueError):
        model_policy.mint_policy_lock(
            "raphael-verifier", "anthropic", "claude-sonnet-5", "max", tier,
        )
    expected = ("gpt-6.3-astra", "xhigh")
    verifier = task_assignment_for("raphael-verifier", "openai-codex", tier)
    assert verifier.recommended is True
    assert (verifier.provider, verifier.model, verifier.reasoning_effort) == (
        "openai-codex", *expected,
    )
    assert model_policy.mint_policy_lock(
        "raphael-verifier", "openai-codex", *expected, tier,
    ).startswith(f"{model_policy.POLICY_LOCK_AUTHORITY}:v")
    # The superseded OpenAI verifier routes mint on no tier.
    for superseded in (("gpt-6-sol", "max"), ("gpt-6-astra", "xhigh")):
        with pytest.raises(ValueError):
            model_policy.mint_policy_lock(
                "raphael-verifier", "openai-codex", *superseded, tier,
            )


def _sealed(
    assignee, provider, model, effort, tier,
    *, authority="raphael", version=1,
):
    """A lock in the stored ``<authority>:v<version>:<digest>`` format.

    Computed here from the documented canonical form rather than through the
    module, so it is byte-for-byte what an earlier build stored for a route —
    including one the current matrix no longer mints.
    """
    canonical = json.dumps(
        {
            "authority": authority,
            "version": version,
            "assignee": assignee,
            "provider": provider,
            "model": model,
            "reasoning_effort": effort,
            "execution_tier": tier,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return f"{authority}:v{version}:{digest}"


# Routes minted under the previous matrices (Opus 5, the changed-profile Sonnet 5
# lanes, every Sol 5.6 lane, every GPT-6 Sol lane, the verifier's GPT-6 Astra
# deep lane and the routine lanes Sonnet 5.5 replaced), each on the
# role/provider/tier it was admitted for.
_HISTORICAL_ROUTES = [
    *(("raphael-verifier", "openai-codex", model, "max", tier)
      for model in ("gpt-6.1-sol", "gpt-6.2-sol") for tier in ("routine", "deep")),
    ("default", "anthropic", "claude-opus-5", "max", "routine"),
    ("default", "anthropic", "claude-opus-5", "max", "deep"),
    ("raphael-designer", "anthropic", "claude-opus-5", "max", "routine"),
    ("raphael-planner", "anthropic", "claude-opus-5", "max", "deep"),
    ("raphael-business", "anthropic", "claude-opus-5", "max", "deep"),
    ("raphael-claude-worker", "anthropic", "claude-opus-5", "max", "deep"),
    ("raphael-builder", "anthropic", "claude-opus-5", "max", "deep"),
    ("raphael-verifier", "anthropic", "claude-opus-5", "max", "routine"),
    ("raphael-planner", "anthropic", "claude-sonnet-5", "max", "routine"),
    ("raphael-claude-worker", "anthropic", "claude-sonnet-5", "max", "routine"),
    ("raphael-builder", "anthropic", "claude-sonnet-5", "max", "routine"),
    ("default", "openai-codex", "gpt-5.6-sol", "max", "routine"),
    ("raphael-planner", "openai-codex", "gpt-5.6-sol", "max", "deep"),
    ("raphael-verifier", "openai-codex", "gpt-5.6-sol", "max", "routine"),
    ("raphael-verifier", "openai-codex", "gpt-5.6-sol", "max", "deep"),
    ("default", "openai-codex", "gpt-6-sol", "max", "routine"),
    ("default", "openai-codex", "gpt-6-sol", "max", "deep"),
    ("raphael-planner", "openai-codex", "gpt-6-sol", "max", "routine"),
    ("raphael-planner", "openai-codex", "gpt-6-sol", "max", "deep"),
    ("raphael-verifier", "openai-codex", "gpt-6-sol", "max", "routine"),
    ("raphael-verifier", "openai-codex", "gpt-6-astra", "xhigh", "deep"),
    ("raphael-business", "anthropic", "claude-sonnet-5", "high", "routine"),
    ("raphael-claude-worker", "anthropic", "claude-opus-5-5", "max", "routine"),
    ("raphael-builder", "anthropic", "claude-opus-5-5", "max", "routine"),
]

# The seals a card's risk tier pinned on those replaced routine lanes beside
# their base efforts: high next to max on the role's own model, so max on
# business's high lane. Seal history only, never a route or a run's history.
_PINNED_HISTORICAL_ROUTES = [
    *(("raphael-verifier", "openai-codex", model, "high", tier)
      for model in ("gpt-6.1-sol", "gpt-6.2-sol") for tier in ("routine", "deep")),
    ("raphael-claude-worker", "anthropic", "claude-opus-5-5", "high", "routine"),
    ("raphael-builder", "anthropic", "claude-opus-5-5", "high", "routine"),
    ("raphael-business", "anthropic", "claude-sonnet-5", "max", "routine"),
]


@pytest.mark.parametrize("route", _HISTORICAL_ROUTES + _PINNED_HISTORICAL_ROUTES)
def test_a_historical_seal_still_verifies_but_can_no_longer_be_minted(route):
    """A migration never invalidates an already-claimed receipt, and never
    lets a superseded route become a new selection."""
    lock = _sealed(*route)
    assert model_policy.policy_lock_error(lock, *route) is None
    with pytest.raises(ValueError):
        model_policy.mint_policy_lock(*route)


@pytest.mark.parametrize("route", _PINNED_HISTORICAL_ROUTES)
def test_a_pinned_historical_seal_grants_no_other_authority(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, route
):
    """A replaced lane's pinned seal is receipt history only: never the role's
    configured route, never an unpinned run's history, and never its model at
    an effort no risk tier pins."""
    profile, provider, model, effort, tier = route
    assert model_policy._superseded_configured_assignment(
        profile, provider, model, effort, disable_fallbacks=True,
    ) is None
    _on_disk_route(monkeypatch, tmp_path, provider, model, effort)
    with pytest.raises(ValueError):
        configured_assignment_for(profile)
    with pytest.raises(ValueError):
        validate_runtime_assignment(
            profile, provider, model, effort, disable_fallbacks=True
        )
    for other in ("none", "minimal", "low", "medium", "xhigh", "ultra"):
        moved = (profile, provider, model, other, tier)
        assert model_policy.policy_lock_error(_sealed(*moved), *moved) is not None


@pytest.mark.parametrize("route", [
    ("raphael-business", "anthropic", "claude-sonnet-5-5", "high", "routine"),
    ("raphael-business", "openai-codex", "gpt-5.6-terra", "max", "deep"),
    ("raphael-verifier", "openai-codex", "gpt-6.3-astra", "xhigh", "deep"),
    ("raphael-builder", "anthropic", "claude-sonnet-5-5", "max", "routine"),
])
def test_a_current_route_mints_the_same_seal_it_validates(route):
    lock = model_policy.mint_policy_lock(*route)
    assert lock == _sealed(*route)
    assert model_policy.policy_lock_error(lock, *route) is None


def test_a_tampered_or_foreign_seal_still_fails_closed():
    route = ("raphael-builder", "anthropic", "claude-opus-5", "max", "deep")
    lock = _sealed(*route)
    assert model_policy.policy_lock_error(lock, *route) is None

    head, digest = lock.rsplit(":", 1)
    flipped = f"{head}:{('0' if digest[0] != '0' else '1')}{digest[1:]}"
    assert model_policy.policy_lock_error(flipped, *route) == (
        "policy lock digest does not bind this route"
    )
    # A valid seal does not transfer to any other field of the route.
    assert model_policy.policy_lock_error(
        lock, "raphael-builder", "anthropic", "claude-opus-5-5", "max", "deep",
    ) == "policy lock digest does not bind this route"
    assert model_policy.policy_lock_error(
        lock, "raphael-claude-worker", "anthropic", "claude-opus-5", "max", "deep",
    ) == "policy lock digest does not bind this route"

    foreign = _sealed(*route, authority="mallory")
    assert "unknown authority" in model_policy.policy_lock_error(foreign, *route)
    future = _sealed(*route, version=2)
    assert "stale" in model_policy.policy_lock_error(future, *route)
    assert model_policy.policy_lock_error(
        "raphael:v1:not-a-digest", *route
    ) == "policy lock provenance is unreadable"
    # An invalid lock is never treated as absent.
    assert model_policy.policy_lock_error("", *route) == "policy lock is missing"


@pytest.mark.parametrize("lane", sorted(model_policy._ASSIGNMENTS))
@pytest.mark.parametrize("tier", ["routine", "deep"])
def test_a_card_seal_admits_only_the_efforts_for_its_lane(lane, tier):
    """The OpenAI reviewer has a fixed effort. All other routes allow the risk pin."""
    profile, provider = lane
    model = task_assignment_for(profile, provider, tier).model
    allowed = {"xhigh"} if lane == ("raphael-verifier", "openai-codex") else {"high", "max"}
    for effort in allowed:
        route = (profile, provider, model, effort, tier)
        lock = model_policy.mint_policy_lock(*route)
        assert lock == _sealed(*route)
        assert model_policy.policy_lock_error(lock, *route) is None
    for effort in {"none", "minimal", "low", "medium", "high", "max", "xhigh", "ultra"} - allowed:
        route = (profile, provider, model, effort, tier)
        with pytest.raises(ValueError):
            model_policy.mint_policy_lock(*route)
        assert model_policy.policy_lock_error(_sealed(*route), *route) is not None


def test_tier_2_work_runs_at_max_on_the_high_base_lane_but_the_role_does_not():
    """Decision 5: business routine on Sonnet 5.5 may seal a card at max, while
    the role's own configured route stays exactly its high base route."""
    route = ("raphael-business", "anthropic", "claude-sonnet-5-5", "max", "routine")
    lock = model_policy.mint_policy_lock(*route)
    assert model_policy.policy_lock_error(lock, *route) is None
    with pytest.raises(ValueError):
        validate_assignment(
            "raphael-business", "anthropic", "claude-sonnet-5-5", "max",
            disable_fallbacks=True,
        )
    with pytest.raises(ValueError):
        validate_assignment(
            "default", "anthropic", "claude-opus-5-5", "high", disable_fallbacks=True,
        )


@pytest.mark.parametrize("route", [
    # High is admitted only on the lane's own model: never on another lane's
    # model, a superseded model that predates the risk-tier pins, or a tier the
    # model does not serve.
    ("raphael-business", "anthropic", "claude-opus-5-5", "high", "routine"),
    ("raphael-verifier", "anthropic", "claude-sonnet-5", "high", "routine"),
    ("default", "anthropic", "claude-opus-5", "high", "routine"),
    ("raphael-claude-worker", "anthropic", "claude-sonnet-5", "high", "routine"),
    ("raphael-builder", "anthropic", "claude-sonnet-5", "high", "routine"),
    ("raphael-planner", "anthropic", "claude-sonnet-5", "high", "routine"),
    ("raphael-claude-worker", "anthropic", "claude-opus-5", "high", "deep"),
    ("raphael-verifier", "openai-codex", "gpt-6-sol", "high", "routine"),
    # Business's Terra lane is not a verifier route.
    ("raphael-verifier", "openai-codex", "gpt-5.6-terra", "max", "routine"),
    # A historical route on a tier it was never admitted on.
    ("raphael-business", "anthropic", "claude-opus-5", "max", "routine"),
    ("raphael-claude-worker", "anthropic", "claude-sonnet-5", "max", "deep"),
    # Business's pinned Sonnet 5 / max seal holds for no other role, provider
    # or tier.
    ("raphael-designer", "anthropic", "claude-sonnet-5", "max", "routine"),
    ("default", "anthropic", "claude-sonnet-5", "max", "routine"),
    ("raphael-business", "openai-codex", "claude-sonnet-5", "max", "routine"),
    ("raphael-business", "anthropic", "claude-sonnet-5", "max", "deep"),
    # The verifier's superseded Astra lane was deep-only, and the verifier's
    # only; its GPT-6 Sol lane was never its deep route.
    ("raphael-verifier", "openai-codex", "gpt-6-astra", "xhigh", "routine"),
    ("raphael-planner", "openai-codex", "gpt-6-astra", "xhigh", "deep"),
    ("raphael-verifier", "openai-codex", "gpt-6-sol", "max", "deep"),
    # Superseded model at an effort it never had.
    ("raphael-verifier", "openai-codex", "gpt-5.6-sol", "xhigh", "routine"),
])
def test_a_seal_for_a_route_never_admitted_there_is_rejected(route):
    error = model_policy.policy_lock_error(_sealed(*route), *route)
    assert error is not None
    assert "is not the admitted route for" in error
    with pytest.raises(ValueError):
        model_policy.mint_policy_lock(*route)


@pytest.mark.parametrize(("route", "fragment"), [
    (("raphael-builder", "anthropic", "claude-fable-5", "max", "deep"),
     "forbidden model"),
    (("default", "anthropic", "claude-opus-ultracode-1", "max", "routine"),
     "forbidden model"),
    (("raphael-builder", "anthropic", "claude-opus-5-5", "ultra", "deep"),
     "forbidden reasoning effort"),
    (("raphael-builder", "anthropic", "claude-opus-5", "ultra", "deep"),
     "forbidden reasoning effort"),
    (("raphael-builder", "openai-codex", "gpt-5.6-sol", "max", "deep"),
     "no admitted authority"),
    (("other-profile", "anthropic", "claude-opus-5", "max", "deep"),
     "no admitted authority"),
    (("raphael-builder", "anthropic", "claude-opus-5", "max", "ultra"),
     "no admitted authority"),
])
def test_forbidden_and_unadmitted_seals_are_rejected(route, fragment):
    error = model_policy.policy_lock_error(_sealed(*route), *route)
    assert error is not None and fragment in error
    with pytest.raises(ValueError):
        model_policy.mint_policy_lock(*route)


def test_removed_lanes_are_not_exposed_as_selectable_options():
    """A role's option payload offers no model it may not actually run."""
    native = {
        "providers": [
            {
                "slug": "anthropic",
                "authenticated": True,
                "models": [
                    "claude-sonnet-5", "claude-opus-5", "claude-opus-5-5",
                ],
            },
            {
                "slug": "openai-codex",
                "authenticated": True,
                "models": [
                    "gpt-5.6-sol", "gpt-6-sol", "gpt-6.1-sol", "gpt-6.2-sol",
                    "gpt-6-astra", "gpt-6.3-astra",
                    "gpt-5.6-terra",
                ],
            },
        ]
    }
    builder = project_options_payload(native, profile="raphael-builder")
    by_slug = {row["slug"]: row for row in builder["providers"]}
    assert by_slug["openai-codex"]["assignment"] is None
    assert by_slug["openai-codex"]["task_routes"] is None
    assert by_slug["openai-codex"]["models"] == []
    # Superseded models are history, not options.
    assert by_slug["anthropic"]["models"] == ["claude-opus-5-5"]

    verifier = project_options_payload(native, profile="raphael-verifier")
    by_slug = {row["slug"]: row for row in verifier["providers"]}
    assert by_slug["anthropic"]["assignment"]["model"] == "claude-opus-5-5"
    assert by_slug["anthropic"]["assignment"]["recommended"] is False
    assert by_slug["anthropic"]["models"] == ["claude-opus-5-5"]
    assert by_slug["openai-codex"]["assignment"]["recommended"] is True
    assert by_slug["openai-codex"]["models"] == ["gpt-6.3-astra"]
    assert by_slug["openai-codex"]["task_routes"]["routine"]["model"] == "gpt-6.3-astra"
    assert by_slug["openai-codex"]["task_routes"]["deep"]["model"] == "gpt-6.3-astra"
    assert (
        by_slug["openai-codex"]["task_routes"]["deep"]["reasoning_effort"] == "xhigh"
    )


def test_task_route_rejects_invented_tiers_and_forbidden_runtime_choices():
    with pytest.raises(ValueError):
        normalize_execution_tier("ultra")
    with pytest.raises(ValueError):
        validate_runtime_assignment(
            "raphael-claude-worker",
            "anthropic",
            "claude-fable-5",
            "max",
            disable_fallbacks=True,
        )
    with pytest.raises(ValueError):
        validate_runtime_assignment(
            "raphael-claude-worker",
            "anthropic",
            "claude-opus-5-5",
            "max",
            disable_fallbacks=False,
        )
    # A superseded route is never a live route: a past run recorded on it
    # still reads back, but it can mint no lock and is no base assignment.
    for profile, provider, model in (
        ("raphael-claude-worker", "anthropic", "claude-opus-5"),
        ("raphael-claude-worker", "anthropic", "claude-sonnet-5"),
        ("raphael-verifier", "openai-codex", "gpt-5.6-sol"),
        ("raphael-verifier", "openai-codex", "gpt-6-sol"),
    ):
        assert validate_runtime_assignment(
            profile, provider, model, "max", disable_fallbacks=True,
        ).recommended is False
        for tier in ("routine", "deep"):
            with pytest.raises(ValueError):
                model_policy.mint_policy_lock(profile, provider, model, "max", tier)
        with pytest.raises(ValueError):
            validate_assignment(
                profile, provider, model, "max", disable_fallbacks=True
            )


def test_model_options_project_one_canonical_base_and_task_routes():
    result = project_options_payload(
        {
            "providers": [
                {
                    "slug": "anthropic",
                    "authenticated": True,
                    "models": [
                        "claude-sonnet-5",
                        "claude-opus-5",
                        "claude-opus-5-5",
                        "claude-fable-5",
                        "claude-opus-ultracode-1",
                    ],
                },
                {
                    "slug": "openai-codex",
                    "authenticated": True,
                    "models": ["gpt-5.6-sol", "gpt-6-sol", "gpt-5.6-terra"],
                },
            ]
        },
        profile="raphael-claude-worker",
    )

    assert result["profile"] == "raphael-claude-worker"
    anthropic = result["providers"][0]
    assert anthropic["models"] == ["claude-opus-5-5"]
    assert anthropic["assignment"]["model"] == "claude-sonnet-5-5"
    # Workspace consumes this as a closed set of exactly the two task classes,
    # each carrying the same fields as the base assignment.
    assert set(anthropic["task_routes"]) == {"routine", "deep"}
    assert anthropic["task_routes"]["routine"]["model"] == "claude-sonnet-5-5"
    assert anthropic["task_routes"]["deep"]["model"] == "claude-opus-5-5"
    assert anthropic["task_routes"]["deep"]["model_label"] == (
        "Claude Opus 5.5 + Claude Code"
    )
    for route in anthropic["task_routes"].values():
        assert set(route) == set(anthropic["assignment"])
        assert (route["profile"], route["provider"]) == (
            "raphael-claude-worker",
            "anthropic",
        )
    # A role/provider pair with no admitted assignment publishes no routes,
    # which is how Workspace knows that provider cannot serve the role.
    codex = result["providers"][1]
    assert (codex["assignment"], codex["task_routes"]) == (None, None)
    assert "fable" not in str(result).lower()
    assert "ultracode" not in str(result).lower()


def test_new_work_uses_the_provider_currently_selected_for_its_role(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.setattr(
        "hermes_cli.profiles.get_profile_dir", lambda _profile: tmp_path
    )
    monkeypatch.setattr(
        "hermes_cli.config.load_config_readonly",
        lambda: {
            "model": {
                "provider": "openai-codex",
                "default": "gpt-6.1-sol",
            },
            "agent": {"reasoning_effort": "max"},
            "fallback_providers": [],
        },
    )
    monkeypatch.setattr(
        "hermes_constants.set_hermes_home_override", lambda _path: object()
    )
    monkeypatch.setattr(
        "hermes_constants.reset_hermes_home_override", lambda _token: None
    )

    configured = configured_assignment_for("raphael-planner")
    deep = resolve_task_assignment("raphael-planner", "deep")

    assert configured.provider == "openai-codex"
    assert (deep.provider, deep.model, deep.reasoning_effort) == (
        "openai-codex",
        "gpt-6.1-sol",
        "max",
    )
    _on_disk_route(monkeypatch, tmp_path, "openai-codex", "gpt-6.3-astra", "xhigh")
    verifier_deep = resolve_task_assignment("raphael-verifier", "deep")
    assert (
        verifier_deep.provider, verifier_deep.model, verifier_deep.reasoning_effort
    ) == ("openai-codex", "gpt-6.3-astra", "xhigh")


def _on_disk_route(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    provider: str,
    model: str,
    effort: str,
    *,
    fallback_providers=(),
):
    """Make every profile's native config carry exactly this route."""
    monkeypatch.setattr(
        "hermes_cli.profiles.get_profile_dir", lambda _profile: tmp_path
    )
    monkeypatch.setattr(
        "hermes_cli.config.load_config_readonly",
        lambda: {
            "model": {"provider": provider, "default": model},
            "agent": {"reasoning_effort": effort},
            "fallback_providers": list(fallback_providers),
        },
    )
    monkeypatch.setattr(
        "hermes_constants.set_hermes_home_override", lambda _path: object()
    )
    monkeypatch.setattr(
        "hermes_constants.reset_hermes_home_override", lambda _token: None
    )


# A role's configured route as the previous matrix left it on disk: its
# superseded BASE (routine) route on that provider.
_SUPERSEDED_CONFIGURED_ROUTES = [
    ("default", "anthropic", "claude-opus-5", "max"),
    ("default", "openai-codex", "gpt-5.6-sol", "max"),
    ("raphael-planner", "anthropic", "claude-sonnet-5", "max"),
    ("raphael-planner", "openai-codex", "gpt-5.6-sol", "max"),
    ("raphael-designer", "anthropic", "claude-opus-5", "max"),
    ("raphael-claude-worker", "anthropic", "claude-sonnet-5", "max"),
    ("raphael-builder", "anthropic", "claude-sonnet-5", "max"),
    ("raphael-verifier", "openai-codex", "gpt-5.6-sol", "max"),
    ("raphael-verifier", "anthropic", "claude-opus-5", "max"),
    ("default", "openai-codex", "gpt-6-sol", "max"),
    ("raphael-planner", "openai-codex", "gpt-6-sol", "max"),
    ("raphael-verifier", "openai-codex", "gpt-6-sol", "max"),
    ("raphael-verifier", "openai-codex", "gpt-6.1-sol", "max"),
    ("raphael-verifier", "openai-codex", "gpt-6.2-sol", "max"),
]


@pytest.mark.parametrize("route", _SUPERSEDED_CONFIGURED_ROUTES)
def test_a_superseded_configured_route_is_readable_but_grants_no_new_authority(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, route
):
    """The fence can read the route existing work is on; nothing new can use it.

    This is the read that refused a governed old->new migration with 409: the
    role's on-disk route is the superseded one until the change lands.
    """
    profile, provider, model, effort = route
    _on_disk_route(monkeypatch, tmp_path, provider, model, effort)

    configured = configured_assignment_for(profile)

    assert (
        configured.profile, configured.provider, configured.model,
        configured.reasoning_effort, configured.recommended,
    ) == (profile, provider, model, effort, False)
    # New work is refused rather than quietly started on another route...
    with pytest.raises(ValueError):
        resolve_task_assignment(profile, "routine")
    with pytest.raises(ValueError):
        resolve_task_assignment(profile, "deep")
    # ...no new lock can be minted for it on any tier...
    for tier in ("routine", "deep"):
        with pytest.raises(ValueError):
            model_policy.mint_policy_lock(profile, provider, model, effort, tier)
    # ...and the strict base check still refuses it. A past run recorded on
    # it reads back as history, which is not authority.
    with pytest.raises(ValueError):
        validate_assignment(profile, provider, model, effort, disable_fallbacks=True)
    assert validate_runtime_assignment(
        profile, provider, model, effort, disable_fallbacks=True
    ).recommended is False


@pytest.mark.parametrize("route", [
    # Another role's superseded route: Sonnet 5 / max was never business's.
    ("raphael-business", "anthropic", "claude-sonnet-5", "max"),
    # A superseded DEEP lane was never anyone's configured base route.
    ("raphael-planner", "anthropic", "claude-opus-5", "max"),
    ("raphael-builder", "anthropic", "claude-opus-5", "max"),
    # A superseded model at an effort it never had.
    ("raphael-verifier", "openai-codex", "gpt-5.6-sol", "xhigh"),
    ("default", "anthropic", "claude-opus-5", "high"),
    # A superseded deep-only lane was never a base route.
    ("raphael-verifier", "openai-codex", "gpt-6-astra", "xhigh"),
    # The builder has no role-wide lane on this provider, then or now.
    ("raphael-builder", "openai-codex", "gpt-5.6-sol", "max"),
    # Its task-only routine route is no configured route either.
    ("raphael-builder", "openai-codex", "gpt-6.2-sol", "max"),
    # Never-admissible values stay refused regardless of lineage.
    ("default", "anthropic", "claude-fable-5", "max"),
    ("default", "anthropic", "claude-opus-ultracode-1", "max"),
    ("default", "anthropic", "claude-opus-5", "ultra"),
    # A profile this policy does not govern.
    ("other-profile", "anthropic", "claude-opus-5", "max"),
    # Incomplete.
    ("default", "anthropic", "", "max"),
    ("default", "", "claude-opus-5", "max"),
])
def test_a_configured_route_the_lineage_never_admitted_there_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, route
):
    profile, provider, model, effort = route
    _on_disk_route(monkeypatch, tmp_path, provider, model, effort)

    with pytest.raises(ValueError):
        configured_assignment_for(profile)
    with pytest.raises(ValueError):
        resolve_task_assignment(profile, "routine")


def test_the_route_fence_pins_nothing_for_a_builder_saved_on_its_task_only_route(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from hermes_cli import kanban_db, owner_workspace as ow

    _on_disk_route(monkeypatch, tmp_path, "openai-codex", "gpt-6.2-sol", "max")
    kanban_db.init_db()
    with kanban_db.connect() as conn:
        task_id = kanban_db.create_task(
            conn, title="receipt-owned owner work", assignee="raphael-builder",
            execution_tier="routine",
        )
    monkeypatch.setattr(
        ow, "_owner_receipt_task_ids", lambda: {kanban_db.DEFAULT_BOARD: {task_id}},
    )

    with pytest.raises(ow.OwnerWorkspaceError) as excinfo:
        ow.fence_effective_task_routes("raphael-builder")

    assert excinfo.value.code == "invalid_model_route"
    with kanban_db.connect() as conn:
        task = kanban_db.get_task(conn, task_id)
    assert (task.provider_override, task.model_override, task.model_policy_lock) == (
        None, None, None,
    )


@pytest.mark.parametrize("route", [
    ("default", "anthropic", "claude-opus-5", "max"),
    ("default", "anthropic", "claude-opus-5-5", "max"),
])
def test_a_fallback_capable_configured_route_is_refused_on_every_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, route
):
    profile, provider, model, effort = route
    _on_disk_route(
        monkeypatch, tmp_path, provider, model, effort,
        fallback_providers=[{"provider": "openrouter", "model": "anything"}],
    )

    with pytest.raises(ValueError):
        configured_assignment_for(profile)


@pytest.mark.parametrize(("profile", "provider"), sorted(model_policy._ASSIGNMENTS))
def test_a_current_configured_route_still_resolves_and_mints_new_work(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, profile, provider
):
    current = assignment_for(profile, provider)
    _on_disk_route(
        monkeypatch, tmp_path, provider, current.model, current.reasoning_effort
    )

    assert configured_assignment_for(profile) == current
    for tier in ("routine", "deep"):
        route = resolve_task_assignment(profile, tier)
        assert route == task_assignment_for(profile, provider, tier)
        lock = model_policy.mint_policy_lock(
            profile, route.provider, route.model, route.reasoning_effort, tier,
        )
        assert model_policy.policy_lock_error(
            lock, profile, route.provider, route.model, route.reasoning_effort, tier,
        ) is None


# Routes a run recorded before the matrix migration may carry in an unpinned
# runtime receipt. Routine lineage first, then deep lanes that were never the
# role's base route, so reading history must consult both tiers.
_SUPERSEDED_ROUTINE_RUNTIME_ROUTES = [
    ("default", "anthropic", "claude-opus-5", "max"),
    ("raphael-planner", "anthropic", "claude-sonnet-5", "max"),
    ("raphael-verifier", "openai-codex", "gpt-5.6-sol", "max"),
    ("raphael-verifier", "openai-codex", "gpt-6-sol", "max"),
]
_SUPERSEDED_DEEP_RUNTIME_ROUTES = [
    ("raphael-planner", "anthropic", "claude-opus-5", "max"),
    ("raphael-business", "anthropic", "claude-opus-5", "max"),
    ("raphael-builder", "anthropic", "claude-opus-5", "max"),
    ("raphael-claude-worker", "anthropic", "claude-opus-5", "max"),
    ("raphael-verifier", "openai-codex", "gpt-6-astra", "xhigh"),
]
_SUPERSEDED_RUNTIME_ROUTES = (
    _SUPERSEDED_ROUTINE_RUNTIME_ROUTES + _SUPERSEDED_DEEP_RUNTIME_ROUTES
)


@pytest.mark.parametrize("route", _SUPERSEDED_RUNTIME_ROUTES)
def test_a_superseded_runtime_route_reads_back_as_history(route):
    profile, provider, model, effort = route

    read = validate_runtime_assignment(
        profile, provider, model, effort, disable_fallbacks=True
    )

    assert (
        read.profile, read.provider, read.model, read.reasoning_effort,
        read.recommended,
    ) == (profile, provider, model, effort, False)


@pytest.mark.parametrize("route", _SUPERSEDED_DEEP_RUNTIME_ROUTES)
def test_a_superseded_deep_lane_is_history_only_on_the_deep_tier(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, route
):
    """A deep lane reads back from a run receipt, never as a configured route."""
    profile, provider, model, effort = route
    assert validate_runtime_assignment(
        profile, provider, model, effort, disable_fallbacks=True
    ).model == model
    _on_disk_route(monkeypatch, tmp_path, provider, model, effort)
    with pytest.raises(ValueError):
        configured_assignment_for(profile)


@pytest.mark.parametrize(("profile", "provider"), sorted(model_policy._ASSIGNMENTS))
def test_a_current_runtime_route_still_reads_as_the_current_assignment(
    profile, provider
):
    for tier in ("routine", "deep"):
        route = task_assignment_for(profile, provider, tier)
        assert validate_runtime_assignment(
            profile, provider, route.model, route.reasoning_effort,
            disable_fallbacks=True,
        ) == route


@pytest.mark.parametrize("route", [
    # Another role's superseded route: Sonnet 5 / max was the planner's and
    # builder's, never business's; Sol 5.6 was never business's on OpenAI.
    ("raphael-business", "anthropic", "claude-sonnet-5", "max"),
    ("raphael-business", "openai-codex", "gpt-5.6-sol", "max"),
    # A superseded model at an effort it never had.
    ("raphael-verifier", "openai-codex", "gpt-5.6-sol", "xhigh"),
    ("default", "anthropic", "claude-opus-5", "high"),
    # The builder has no role-wide lane on this provider, then or now.
    ("raphael-builder", "openai-codex", "gpt-5.6-sol", "max"),
    ("other-profile", "anthropic", "claude-opus-5", "max"),
    # Never-admissible values stay refused regardless of lineage.
    ("default", "anthropic", "claude-fable-5", "max"),
    ("default", "anthropic", "claude-opus-ultracode-1", "max"),
    ("default", "anthropic", "claude-opus-5", "ultra"),
    # Incomplete.
    ("default", "anthropic", "", "max"),
    ("default", "anthropic", "claude-opus-5", ""),
    ("default", "", "claude-opus-5", "max"),
    ("", "anthropic", "claude-opus-5", "max"),
])
def test_a_runtime_route_the_lineage_never_admitted_there_is_refused(route):
    profile, provider, model, effort = route
    with pytest.raises(ValueError):
        validate_runtime_assignment(
            profile, provider, model, effort, disable_fallbacks=True
        )


@pytest.mark.parametrize(
    "route", _SUPERSEDED_RUNTIME_ROUTES + [
        ("default", "anthropic", "claude-opus-5-5", "max"),
    ],
)
def test_a_fallback_capable_runtime_route_is_refused_even_when_admitted(route):
    profile, provider, model, effort = route
    with pytest.raises(ValueError):
        validate_runtime_assignment(
            profile, provider, model, effort, disable_fallbacks=False
        )


@pytest.mark.parametrize("route", _SUPERSEDED_RUNTIME_ROUTES)
def test_reading_a_superseded_runtime_route_grants_no_authority(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, route
):
    """The line between history and authority: it reads, it never mints."""
    profile, provider, model, effort = route
    assert validate_runtime_assignment(
        profile, provider, model, effort, disable_fallbacks=True
    ).recommended is False

    for tier in ("routine", "deep"):
        with pytest.raises(ValueError):
            model_policy.mint_policy_lock(profile, provider, model, effort, tier)
    with pytest.raises(ValueError):
        validate_assignment(profile, provider, model, effort, disable_fallbacks=True)
    _on_disk_route(monkeypatch, tmp_path, provider, model, effort)
    for tier in ("routine", "deep"):
        with pytest.raises(ValueError):
            resolve_task_assignment(profile, tier)


def test_machine_request_is_bound_to_the_models_provider():
    allowed = SimpleNamespace(
        state=SimpleNamespace(
            token_authenticated=True,
            token_principal=SimpleNamespace(provider="raphael-models-token"),
        )
    )
    interactive = SimpleNamespace(state=SimpleNamespace(token_authenticated=False))
    wrong_machine = SimpleNamespace(
        state=SimpleNamespace(
            token_authenticated=True,
            token_principal=SimpleNamespace(provider="raphael-connections-token"),
        )
    )

    assert model_machine_request(allowed) is True
    assert model_machine_request(interactive) is False
    assert model_machine_request(wrong_machine) is False


def test_profile_model_write_persists_canonical_reasoning_effort(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    saved = []
    monkeypatch.setattr(
        web_server,
        "load_config",
        lambda: {
            "model": {"default": "gpt-5.6-sol", "provider": "openai-codex"},
            "agent": {"reasoning_effort": "high"},
            "fallback_model": "legacy-fallback",
            "fallback_providers": ["legacy-provider"],
        },
    )
    monkeypatch.setattr(web_server, "save_config", saved.append)

    web_server._write_profile_model(
        tmp_path,
        "anthropic",
        "claude-opus-5",
        reasoning_effort=" MAX ",
        disable_fallbacks=True,
    )

    assert saved[0]["agent"]["reasoning_effort"] == "max"
    assert saved[0]["fallback_providers"] == []
    assert "fallback_model" not in saved[0]


def test_profile_model_write_is_a_compare_and_swap_when_a_revision_is_stated(
    tmp_path: Path,
):
    """Stating a revision must still reach save_config's compare-and-swap.

    Nothing is monkeypatched: this is the real config write against a real
    profile home, so the revision a caller echoes back is the one the CAS
    compares against.
    """
    from hermes_cli import config as hermes_config

    first = web_server._write_profile_model(
        tmp_path, "anthropic", "claude-opus-5",
        reasoning_effort="max", disable_fallbacks=True,
    )
    assert first == profile_routes._profile_route_revision(tmp_path)

    # The revision the caller holds is accepted...
    second = web_server._write_profile_model(
        tmp_path, "openai-codex", "gpt-5.6-sol",
        reasoning_effort="max", disable_fallbacks=True,
        expected_revision=first,
    )
    assert second == profile_routes._profile_route_revision(tmp_path) != first

    # ...and the now-stale one is refused instead of silently overwriting.
    with pytest.raises(hermes_config.RouteRevisionConflict):
        web_server._write_profile_model(
            tmp_path, "anthropic", "claude-opus-5",
            reasoning_effort="max", disable_fallbacks=True,
            expected_revision=first,
        )
    assert profile_routes._profile_route_revision(tmp_path) == second


def test_machine_profile_scope_is_exact_and_interactive_callers_are_unchanged():
    machine = SimpleNamespace(
        state=SimpleNamespace(
            token_authenticated=True,
            token_principal=SimpleNamespace(provider="raphael-models-token"),
        )
    )
    interactive = SimpleNamespace(state=SimpleNamespace(token_authenticated=False))

    assert (
        require_models_machine_profile(
            machine, "raphael-planner", allowed=(None, "default", "raphael-planner")
        )
        == "raphael-planner"
    )
    assert (
        require_models_machine_profile(machine, "current", allowed=(None, "default"))
        is None
    )
    with pytest.raises(HTTPException) as exc:
        require_models_machine_profile(
            machine, "other-profile", allowed=(None, "default")
        )
    assert exc.value.status_code == 400
    assert (
        require_models_machine_profile(
            interactive, "other-profile", allowed=(None, "default")
        )
        == "other-profile"
    )


def test_machine_oauth_projection_removes_error_and_timing_details():
    assert project_oauth_start(
        "openai-codex",
        {
            "session_id": "session-safe",
            "flow": "device_code",
            "expires_in": 900,
            "user_code": "ABCD-EFGH",
            "verification_url": "https://auth.openai.com/codex/device",
            "poll_interval": 5,
            "internal": "SECRET",
        },
    ) == {
        "session_id": "session-safe",
        "flow": "device_code",
        "expires_in": 900,
        "user_code": "ABCD-EFGH",
        "verification_url": "https://auth.openai.com/codex/device",
        "poll_interval": 5,
    }
    assert project_oauth_result({
        "ok": False,
        "status": "error",
        "message": "SECRET provider response",
    }) == {"ok": False, "status": "error"}
    assert project_oauth_poll({
        "session_id": "session-safe",
        "status": "pending",
        "error_message": "SECRET provider response",
        "expires_at": 123,
    }) == {"session_id": "session-safe", "status": "pending"}


def _machine_request():
    return SimpleNamespace(
        method="PUT",
        url=SimpleNamespace(path="/api/profiles/default/model"),
        state=SimpleNamespace(
            token_authenticated=True,
            token_principal=SimpleNamespace(provider="raphael-models-token"),
        ),
    )


@pytest.fixture
def machine_route_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """A real profile home plus a real, isolated enrollment registry."""
    home = tmp_path / "hermes"
    home.mkdir()
    registry = tmp_path / "raphael" / "model_policy_enrollment.json"
    monkeypatch.setattr(model_policy, "enrollment_path", lambda: registry)
    monkeypatch.setattr(profile_routes, "_resolve_profile_dir", lambda name: home)
    monkeypatch.setattr(
        "hermes_cli.profiles.get_profile_dir", lambda _profile: home
    )
    audits: list = []
    monkeypatch.setattr(
        model_policy,
        "journal_models_machine_batch_success",
        lambda *args, **kwargs: (
            audits.append((args, kwargs)) or SimpleNamespace(commit=lambda: None)
        ),
    )
    return SimpleNamespace(home=home, registry=registry, audits=audits)


@pytest.mark.asyncio
@pytest.mark.parametrize(("saved_on", "later_update"), [
    ("gpt-6.2-sol", None), ("gpt-6.2.1-sol", "active"), ("gpt-6.2.1-sol", "rolled_back"),
])
async def test_verifier_switch_from_superseded_sol_via_anthropic_to_openai(
    machine_route_env, saved_on, later_update,
):
    profile = "raphael-verifier"
    home = machine_route_env.home
    request = _machine_request()
    request.url.path = f"/api/profiles/{profile}/model"
    revision = web_server._write_profile_model(
        home, "openai-codex", saved_on, reasoning_effort="max", disable_fallbacks=True,
    )
    for provider, previous, current, states in (
        ("openai-codex", "gpt-6.1-sol", "gpt-6.2-sol", ["active"]),
        ("anthropic", "claude-opus-5-5", "claude-opus-5-6", ["active"]),
        # An Undo marks an entry that was active first.
        ("openai-codex", "gpt-6.2-sol", "gpt-6.2.1-sol",
         {None: [], "active": ["active"], "rolled_back": ["active", "rolled_back"]}[later_update]),
    ):
        for state in states:
            model_policy.apply_model_update_record({
                "provider": provider, "from_model": previous, "to_model": current,
                "state": state, "decision_ref": current, "approved_at": "2026-12-26T00:00:00Z",
            })
    assert assignment_for("raphael-planner", "openai-codex").model == (
        "gpt-6.2.1-sol" if later_update == "active" else "gpt-6.2-sol"
    )
    for read in (configured_assignment_for, model_policy.strict_configured_assignment_for):
        old = read(profile)
        assert (old.model, old.reasoning_effort, old.recommended) == (saved_on, "max", False)
    with pytest.raises(ValueError):
        resolve_task_assignment(profile, "routine")

    for provider, model, effort in (
        ("anthropic", "claude-opus-5-6", "max"),
        ("openai-codex", "gpt-6.3-astra", "xhigh"),
    ):
        native = {"providers": [{"slug": provider, "authenticated": True, "models": [model]}]}
        option, = project_options_payload(native, profile=profile)["providers"]
        route = option["assignment"]
        assert option["models"] == [model]
        result = await profile_routes.update_profile_model_endpoint(
            profile, ProfileModelUpdate(
                provider=provider, model=route["model"], reasoning_effort=route["reasoning_effort"],
                disable_fallbacks=True, expected_revision=revision,
            ), request,
        )
        revision = result["revision"]
        saved = configured_assignment_for(profile)
        assert (saved.provider, saved.model, saved.reasoning_effort) == (provider, model, effort)
        for tier in ("routine", "deep"):
            assert resolve_task_assignment(profile, tier) == saved


@pytest.mark.asyncio
async def test_profile_model_machine_update_returns_exact_applied_assignment(
    machine_route_env,
):
    body = ProfileModelUpdate(
        provider="anthropic",
        model="claude-opus-5-5",
        reasoning_effort="max",
        disable_fallbacks=True,
    )

    result = await profile_routes.update_profile_model_endpoint(
        "default", body, _machine_request()
    )

    assert result == {
        "ok": True,
        "provider": "anthropic",
        "model": "claude-opus-5-5",
        "reasoning_effort": "max",
        # The Hermes-owned route revision the caller must echo back on its
        # next conditional write.
        "revision": profile_routes._profile_route_revision(machine_route_env.home),
    }
    assert machine_route_env.audits
    # The write is not complete until the role is durably governed.
    assert model_policy.is_profile_enrolled("default") is True


@pytest.mark.asyncio
@pytest.mark.parametrize("raw_body", [
    {"provider": "anthropic", "model": "claude-opus-5-5", "reasoning_effort": "max",
     "disable_fallbacks": True, "expected_revision": None},
])
async def test_present_but_null_expected_revision_is_refused_before_any_write(
    machine_route_env, raw_body
):
    """Pydantic collapses omitted and explicit null; the endpoint must not.

    An explicit null would otherwise silently downgrade a conditional write to
    an unconditional one — the exact thing the caller was protecting against.
    """
    body = ProfileModelUpdate(**raw_body)
    assert body.expected_revision is None

    with pytest.raises(HTTPException) as exc:
        await profile_routes.update_profile_model_endpoint(
            "default", body, _machine_request()
        )

    assert exc.value.status_code == 400
    assert not (machine_route_env.home / "config.yaml").exists()
    assert not machine_route_env.registry.exists()


@pytest.mark.asyncio
async def test_omitted_expected_revision_stays_supported(machine_route_env):
    """Documented compatibility: not sending the field is still allowed."""
    body = ProfileModelUpdate(
        provider="anthropic", model="claude-opus-5-5",
        reasoning_effort="max", disable_fallbacks=True,
    )
    assert "expected_revision" not in body.model_fields_set

    result = await profile_routes.update_profile_model_endpoint(
        "default", body, _machine_request()
    )
    assert result["ok"] is True


@pytest.mark.asyncio
async def test_stale_and_exact_expected_revision_behave_as_a_compare_and_swap(
    machine_route_env,
):
    first = await profile_routes.update_profile_model_endpoint(
        "default",
        ProfileModelUpdate(
            provider="anthropic", model="claude-opus-5-5",
            reasoning_effort="max", disable_fallbacks=True,
        ),
        _machine_request(),
    )
    # Exact revision is accepted.
    second = await profile_routes.update_profile_model_endpoint(
        "default",
        ProfileModelUpdate(
            provider="openai-codex", model="gpt-6.1-sol",
            reasoning_effort="max", disable_fallbacks=True,
            expected_revision=first["revision"],
        ),
        _machine_request(),
    )
    assert second["revision"] != first["revision"]
    # The now-stale one is refused.
    with pytest.raises(HTTPException) as exc:
        await profile_routes.update_profile_model_endpoint(
            "default",
            ProfileModelUpdate(
                provider="anthropic", model="claude-opus-5-5",
                reasoning_effort="max", disable_fallbacks=True,
                expected_revision=first["revision"],
            ),
            _machine_request(),
        )
    assert exc.value.status_code == 409
    assert (
        profile_routes._profile_route_revision(machine_route_env.home)
        == second["revision"]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_point", ["enrollment", "audit"])
async def test_a_post_write_failure_restores_config_and_enrollment(
    machine_route_env, monkeypatch: pytest.MonkeyPatch, failure_point: str
):
    """A failure response must never leave the new route live.

    Config, enrollment and the strict audit record are one operation: if the
    later steps fail, the exact prior config bytes and the exact prior
    enrollment registry are restored before the error is returned.
    """
    home = machine_route_env.home
    # Establish a first, successful state to roll back TO.
    first = await profile_routes.update_profile_model_endpoint(
        "default",
        ProfileModelUpdate(
            provider="anthropic", model="claude-opus-5-5",
            reasoning_effort="max", disable_fallbacks=True,
        ),
        _machine_request(),
    )
    config_before = (home / "config.yaml").read_text(encoding="utf-8")
    registry_before = machine_route_env.registry.read_text(encoding="utf-8")

    def _boom(*_args, **_kwargs):
        raise RuntimeError("injected")

    if failure_point == "enrollment":
        monkeypatch.setattr(model_policy, "enroll_profiles", _boom)
    else:
        monkeypatch.setattr(
            model_policy, "journal_models_machine_batch_success", _boom
        )

    with pytest.raises(HTTPException):
        await profile_routes.update_profile_model_endpoint(
            "default",
            ProfileModelUpdate(
                provider="openai-codex", model="gpt-6.1-sol",
                reasoning_effort="max", disable_fallbacks=True,
                expected_revision=first["revision"],
            ),
            _machine_request(),
        )

    # Re-read from disk, not from memory: the route that is actually live.
    assert (home / "config.yaml").read_text(encoding="utf-8") == config_before
    assert machine_route_env.registry.read_text(encoding="utf-8") == registry_before
    assert profile_routes._profile_route_revision(home) == first["revision"]


def _enroll_worker(
    registry_path: str, profile: str, barrier_dir: str, index: int, workers: int
):
    """Enroll one profile, released together with every sibling process."""
    import os
    import time as _time
    from pathlib import Path as _Path

    from plugins.dashboard_auth.raphael_workspace import model_policy as mp

    mp.enrollment_path = lambda: _Path(registry_path)
    (_Path(barrier_dir) / f"ready-{index}").write_text("1", encoding="utf-8")
    deadline = _time.monotonic() + 30
    while len(os.listdir(barrier_dir)) < workers:
        if _time.monotonic() >= deadline:
            raise TimeoutError("barrier never released")
        _time.sleep(0.005)
    mp.enroll_profile(profile)


def test_concurrent_enrollments_of_different_profiles_all_survive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Enrollment is a shared read-modify-replace; no role may be lost.

    Barrier-driven so every process reads the registry at the same instant and
    then writes it back. Without one cross-process lock the later writer drops
    the earlier one's role. No retry: one attempt each must be enough.
    """
    import multiprocessing as mp_lib

    registry = tmp_path / "raphael" / "model_policy_enrollment.json"
    barrier_dir = tmp_path / "barrier"
    barrier_dir.mkdir()
    roles = [
        "default", "raphael-planner", "raphael-business",
        "raphael-designer", "raphael-builder", "raphael-verifier",
    ]
    ctx = mp_lib.get_context("spawn")
    procs = [
        ctx.Process(
            target=_enroll_worker,
            args=(str(registry), role, str(barrier_dir), index, len(roles)),
        )
        for index, role in enumerate(roles)
    ]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join(timeout=90)
    assert [proc.exitcode for proc in procs] == [0] * len(roles)

    monkeypatch.setattr(model_policy, "enrollment_path", lambda: registry)
    assert model_policy.enrolled_profile_ids() == frozenset(roles)


@pytest.fixture
def machine_batch_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Real per-profile homes plus a real, isolated enrollment registry."""
    root = tmp_path / "profiles"
    root.mkdir()
    registry = tmp_path / "raphael" / "model_policy_enrollment.json"

    def _home(name: str) -> Path:
        directory = root / str(name)
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    monkeypatch.setattr(model_policy, "enrollment_path", lambda: registry)
    monkeypatch.setattr(profile_routes, "_resolve_profile_dir", _home)
    monkeypatch.setattr("hermes_cli.profiles.get_profile_dir", _home)
    audited: list = []
    monkeypatch.setattr(
        model_policy,
        "journal_models_machine_batch_success",
        lambda *args, **kwargs: (
            audited.extend(profile for profile, _provider in kwargs["roles"])
            or SimpleNamespace(commit=lambda: None)
        ),
    )
    return SimpleNamespace(home=_home, registry=registry, audited=audited)


def _machine_batch_request():
    return SimpleNamespace(
        method="POST",
        url=SimpleNamespace(path="/api/profiles/model-batch"),
        state=SimpleNamespace(
            token_authenticated=True,
            token_principal=SimpleNamespace(provider="raphael-models-token"),
        ),
    )


def _batch_entry(profile: str, provider: str, **overrides) -> ProfileModelBatchEntry:
    """One entry on the role's admitted route for that provider."""
    admitted = assignment_for(profile, provider)
    return ProfileModelBatchEntry(**{
        "profile": profile,
        "provider": admitted.provider,
        "model": admitted.model,
        "reasoning_effort": admitted.reasoning_effort,
        **overrides,
    })


async def _apply_batch(entries) -> dict:
    return await profile_routes.update_profile_model_batch_endpoint(
        ProfileModelBatchUpdate(assignments=list(entries)), _machine_batch_request(),
    )


@pytest.mark.asyncio
async def test_batch_governs_every_role_including_one_that_already_matches(
    machine_batch_env,
):
    """Matching config bytes are not the same fact as being governed.

    A role skipped for "already correct" would stay selected-looking and
    unenrolled, so the operation covers it too — and because the write is a
    no-op on the effective route, covering it does not manufacture a change.
    """
    home = machine_batch_env.home
    roles = ["default", "raphael-planner", "raphael-business"]
    # ``default`` is put on exactly the route the batch will ask for, outside
    # the policy, so its bytes already match while nothing about it is enrolled.
    matching = assignment_for("default", "anthropic")
    home("default").joinpath("config.yaml").write_text(
        yaml.safe_dump({
            "model": {"provider": matching.provider, "default": matching.model},
            "agent": {"reasoning_effort": matching.reasoning_effort},
            "fallback_providers": [],
        }),
        encoding="utf-8",
    )
    assert model_policy.enrolled_profile_ids() == frozenset()
    before = profile_routes._profile_route_revision(home("default"))

    result = await _apply_batch(_batch_entry(role, "anthropic") for role in roles)

    assert result["ok"] is True
    assert {row["profile"] for row in result["applied"]} == set(roles)
    # Validated, enrolled and audited — every role, no exception for the one
    # whose file did not need to change.
    assert model_policy.enrolled_profile_ids() == frozenset(roles)
    assert sorted(machine_batch_env.audited) == sorted(roles)
    # ...and the already-correct role's effective route never moved.
    after = profile_routes._profile_route_revision(home("default"))
    assert after == before
    assert next(
        row["revision"] for row in result["applied"] if row["profile"] == "default"
    ) == before


def test_an_unprovable_audit_rollback_never_fails_the_batch(
    monkeypatch: pytest.MonkeyPatch,
):
    """The commit line reached the log and could not be proven gone, so the log
    may already assert this batch. Failing here made the caller revert the
    routes, which is the exact split the two-phase record exists to prevent."""
    from hermes_cli.dashboard_auth.audit import AuditBatch, AuditRollbackUncertain

    def _uncertain(_batch):
        raise AuditRollbackUncertain("the commit line could not be removed")

    monkeypatch.setattr(model_policy, "commit_audit_batch", _uncertain)
    audit = model_policy._JournalledBatchAudit(
        AuditBatch("abc123", ({"event": "token_auth_success"},))
    )
    # Rolled FORWARD: no exception, so nothing reverts the applied routes.
    audit.commit()


def test_an_audit_write_that_left_nothing_behind_still_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
):
    """The adjacent case: the log says nothing about this operation, so the
    caller's rollback makes the log and the world agree."""
    from hermes_cli.dashboard_auth.audit import AuditBatch, AuditWriteError

    def _failed(_batch):
        raise AuditWriteError("nothing was written")

    monkeypatch.setattr(model_policy, "commit_audit_batch", _failed)
    audit = model_policy._JournalledBatchAudit(
        AuditBatch("abc123", ({"event": "token_auth_success"},))
    )
    with pytest.raises(HTTPException) as exc:
        audit.commit()
    assert exc.value.status_code == 503


@pytest.mark.asyncio
async def test_a_batch_whose_audit_rollback_is_unprovable_keeps_its_routes(
    machine_batch_env, monkeypatch: pytest.MonkeyPatch
):
    """End to end: a committed audit may never coexist with reverted routes."""
    from hermes_cli.dashboard_auth.audit import AuditBatch, AuditRollbackUncertain

    home = machine_batch_env.home
    roles = ["default", "raphael-planner"]

    def _uncertain(_batch):
        raise AuditRollbackUncertain("the commit line could not be removed")

    monkeypatch.setattr(model_policy, "commit_audit_batch", _uncertain)
    monkeypatch.setattr(
        model_policy,
        "journal_models_machine_batch_success",
        lambda *args, **kwargs: model_policy._JournalledBatchAudit(
            AuditBatch("abc123", ({"event": "token_auth_success"},))
        ),
    )

    result = await _apply_batch(_batch_entry(role, "anthropic") for role in roles)

    assert result["ok"] is True
    # The routes and the enrollment stand; nothing was rolled back.
    assert model_policy.enrolled_profile_ids() == frozenset(roles)
    for role in roles:
        expected = assignment_for(role, "anthropic")
        live = yaml.safe_load(
            home(role).joinpath("config.yaml").read_text(encoding="utf-8")
        )
        assert live["model"]["default"] == expected.model


@pytest.mark.asyncio
@pytest.mark.parametrize("index", [0, 1, 2])
async def test_a_present_null_expected_revision_on_any_batch_item_is_refused(
    machine_batch_env, index
):
    """The single-write rule holds for EVERY item, not just the first.

    Pydantic collapses omitted and explicit null, so a null anywhere in the
    batch would silently downgrade that role's conditional write.
    """
    roles = ["default", "raphael-planner", "raphael-business"]
    entries = [_batch_entry(role, "anthropic") for role in roles]
    entries[index] = _batch_entry(
        roles[index], "anthropic", expected_revision=None,
    )
    assert "expected_revision" in entries[index].model_fields_set
    assert all(
        "expected_revision" not in entry.model_fields_set
        for position, entry in enumerate(entries)
        if position != index
    )

    with pytest.raises(HTTPException) as exc:
        await _apply_batch(entries)

    assert exc.value.status_code == 400
    # Refused in the preflight: no role was written and none was enrolled.
    for role in roles:
        assert not machine_batch_env.home(role).joinpath("config.yaml").exists()
    assert not machine_batch_env.registry.exists()


@pytest.mark.asyncio
async def test_batch_rollback_covers_the_profile_whose_own_write_then_failed(
    machine_batch_env, monkeypatch: pytest.MonkeyPatch
):
    """A write-then-raise already changed that profile's file: restore it too.

    Also covers the two snapshot shapes: a role that HAD a config goes back to
    its exact bytes and mode, and a role that had none goes back to having
    none.
    """
    home = machine_batch_env.home
    established = ["default", "raphael-planner"]
    # Deterministic order is sorted, so this role is reached last — every other
    # role has already been written when it raises.
    failing = "raphael-planner"
    # ``raphael-designer`` deliberately has no config at all beforehand.
    fresh = "raphael-designer"

    first = await _apply_batch(
        _batch_entry(role, "anthropic") for role in established
    )
    revisions = {row["profile"]: row["revision"] for row in first["applied"]}
    # A managed deployment leaves config.yaml group-readable, so give one role
    # that mode: its prior mode is then deliberately NOT the 0600 a guarded
    # write leaves behind, and restoring it proves the mode is really restored
    # instead of the post-write mode being compared to itself.
    home("default").joinpath("config.yaml").chmod(0o640)
    before = {
        role: home(role).joinpath("config.yaml").read_text(encoding="utf-8")
        for role in established
    }
    modes = {
        role: stat.S_IMODE(home(role).joinpath("config.yaml").stat().st_mode)
        for role in established
    }
    assert modes["default"] == 0o640
    assert modes[failing] != modes["default"]
    registry_before = machine_batch_env.registry.read_text(encoding="utf-8")
    assert not home(fresh).joinpath("config.yaml").exists()

    real_write = profile_routes._write_profile_model
    write_order: list = []

    def write_then_raise(profile_dir, *args, **kwargs):
        revision = real_write(profile_dir, *args, **kwargs)
        write_order.append(profile_dir.name)
        if profile_dir.name == failing:
            raise RuntimeError("injected after the bytes were already written")
        return revision

    monkeypatch.setattr(profile_routes, "_write_profile_model", write_then_raise)

    with pytest.raises(HTTPException) as exc:
        await _apply_batch([
            *(
                _batch_entry(
                    role, "openai-codex", expected_revision=revisions[role],
                )
                for role in established
            ),
            _batch_entry(fresh, "anthropic"),
        ])
    assert exc.value.status_code == 409
    # Each role's real write returned before the next one started, and the
    # failing role raised only after its own bytes were on disk — so the
    # rollback below covers a preceding role that HAD a config, a preceding
    # role that had none, and the role whose own write then failed.
    assert write_order == ["default", fresh, failing]

    for role in established:
        path = home(role).joinpath("config.yaml")
        assert path.read_text(encoding="utf-8") == before[role]
        assert stat.S_IMODE(path.stat().st_mode) == modes[role]
    assert not home(fresh).joinpath("config.yaml").exists()
    assert machine_batch_env.registry.read_text(encoding="utf-8") == registry_before
    assert model_policy.enrolled_profile_ids() == frozenset(established)


def test_enrollment_restore_puts_back_the_exact_prior_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Rollback must restore content, and absence, exactly."""
    registry = tmp_path / "raphael" / "model_policy_enrollment.json"
    monkeypatch.setattr(model_policy, "enrollment_path", lambda: registry)

    absent_snapshot = model_policy.enroll_profiles(["default"])
    assert absent_snapshot is None
    assert model_policy.is_profile_enrolled("default") is True

    existing_snapshot = model_policy.enroll_profiles(["raphael-planner"])
    assert existing_snapshot is not None
    assert model_policy.is_profile_enrolled("raphael-planner") is True

    model_policy.restore_enrollment(existing_snapshot)
    assert registry.read_text(encoding="utf-8") == existing_snapshot
    assert model_policy.enrolled_profile_ids() == frozenset({"default"})

    model_policy.restore_enrollment(absent_snapshot)
    assert not registry.exists()
    assert model_policy.enrolled_profile_ids() == frozenset()


# ---------------------------------------------------------------------------
# Concurrent enrollment + rollback, and audit truth afterwards
# ---------------------------------------------------------------------------
#
# These use the REAL audit sink (``$HERMES_HOME/logs/dashboard-auth.log``),
# never a list stub: the whole claim under test is what the durable trail says
# after a rolled-back operation.


_AUDITED_ACTION = "assign"


def _audit_log_path():
    from hermes_cli.dashboard_auth.audit import _resolve_log_path

    return _resolve_log_path()


def _audit_lines(path=None) -> list:
    """Everything the log actually asserts happened.

    Reads through the module's own reader, so an entry belonging to a batch
    that was never committed is not counted as a record — which is the whole
    claim these tests make about a rolled-back operation.

    ``path`` must be supplied by any test that undoes its patches first:
    ``monkeypatch.undo()`` also reverts conftest's ``HERMES_HOME`` sandbox, so
    a path-less read after it answers from a different, empty log.
    """
    from hermes_cli.dashboard_auth.audit import read_audit_records

    return read_audit_records(path)


def _raw_audit_lines(path) -> list:
    """What an ordinary one-JSON-object-per-line consumer of this log sees.

    The log's documented production format is one JSON object per line, so
    this is a real reading of it — and it must not report a rolled-back
    operation's roles as allowed either.
    """
    if not path.is_file():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(record, dict):
            continue
        nested = record.get("records")
        records.extend(
            item for item in (nested if isinstance(nested, list) else [record])
            if isinstance(item, dict)
        )
    return records


def _allowed_roles(entries, action: str = _AUDITED_ACTION) -> list:
    return [
        entry["profile"]
        for entry in entries
        if entry.get("action") == action and entry.get("decision") == "allow"
    ]


def _audited_roles(action: str = _AUDITED_ACTION, path=None) -> list:
    return _allowed_roles(_audit_lines(path), action)


def _real_audit_request():
    """A Models-machine request the REAL strict audit writer can serialise."""
    return SimpleNamespace(
        method="POST",
        url=SimpleNamespace(path="/api/profiles/model-batch"),
        client=SimpleNamespace(host="127.0.0.1"),
        headers={},
        state=SimpleNamespace(
            token_authenticated=True,
            token_route_template="/api/profiles/model-batch",
            token_principal=SimpleNamespace(
                provider="raphael-models-token",
                principal="raphael-models",
                credential_id="cred-1",
            ),
        ),
    )


@pytest.fixture
def real_audit_batch_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Real per-profile homes, a real registry, and the REAL audit sink."""
    root = tmp_path / "profiles"
    root.mkdir()
    registry = tmp_path / "raphael" / "model_policy_enrollment.json"

    def _home(name: str) -> Path:
        directory = root / str(name)
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    monkeypatch.setattr(model_policy, "enrollment_path", lambda: registry)
    monkeypatch.setattr(profile_routes, "_resolve_profile_dir", _home)
    monkeypatch.setattr("hermes_cli.profiles.get_profile_dir", _home)
    return SimpleNamespace(home=_home, registry=registry)


async def _apply_real_batch(entries) -> dict:
    return await profile_routes.update_profile_model_batch_endpoint(
        ProfileModelBatchUpdate(assignments=list(entries)), _real_audit_request(),
    )


@pytest.mark.asyncio
async def test_a_successful_batch_is_audited_once_per_role_in_the_real_log(
    real_audit_batch_env,
):
    roles = ["default", "raphael-business", "raphael-planner"]

    result = await _apply_real_batch(
        _batch_entry(role, "anthropic") for role in roles
    )

    assert result["ok"] is True
    assert sorted(_audited_roles()) == sorted(roles)
    assert model_policy.enrolled_profile_ids() == frozenset(roles)


@pytest.mark.asyncio
async def test_a_rolled_back_batch_leaves_no_effective_success_in_the_real_log(
    real_audit_batch_env, monkeypatch: pytest.MonkeyPatch
):
    """A later role fails after earlier roles were already written.

    Auditing each role as it completed would leave those earlier roles on
    record as ``decision="allow"`` for a change that was reverted. The real
    log must contain nothing for ANY role of the batch.
    """
    home = real_audit_batch_env.home
    roles = ["default", "raphael-business", "raphael-planner"]
    # Deterministic order is sorted, so this one is written last.
    failing = sorted(roles)[-1]

    real_write = profile_routes._write_profile_model
    written: list = []

    def write_then_fail(profile_dir, *args, **kwargs):
        revision = real_write(profile_dir, *args, **kwargs)
        written.append(profile_dir.name)
        if profile_dir.name == failing:
            raise RuntimeError("this role's provider rejected the assignment")
        return revision

    monkeypatch.setattr(profile_routes, "_write_profile_model", write_then_fail)

    with pytest.raises(HTTPException) as exc:
        await _apply_real_batch(_batch_entry(role, "anthropic") for role in roles)

    assert exc.value.status_code == 409
    # The earlier roles really were written before the failure...
    assert written == sorted(roles)
    # ...and none of them is recorded as an allowed change.
    assert _audited_roles() == []
    # Nothing effective remains anywhere else either.
    assert model_policy.enrolled_profile_ids() == frozenset()
    for role in roles:
        assert not home(role).joinpath("config.yaml").exists()


@pytest.mark.asyncio
async def test_an_unwritable_audit_log_refuses_the_batch_and_reverts_it(
    real_audit_batch_env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A change that cannot be durably audited must not stay live."""
    from hermes_cli.dashboard_auth import audit as audit_mod

    roles = ["default", "raphael-business"]
    # The audit log's own parent is a regular FILE, so the directory it needs
    # can never be created — an unwritable sink, with nothing else patched.
    blocked = tmp_path / "audit-parent-is-a-file"
    blocked.write_text("not a directory", encoding="utf-8")
    monkeypatch.setattr(
        audit_mod, "_resolve_log_path", lambda: blocked / "dashboard-auth.log",
    )

    with pytest.raises(HTTPException) as exc:
        await _apply_real_batch(_batch_entry(role, "anthropic") for role in roles)

    assert exc.value.status_code == 503
    assert model_policy.enrolled_profile_ids() == frozenset()
    for role in roles:
        assert not real_audit_batch_env.home(role).joinpath("config.yaml").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["short_write", "fsync"])
async def test_a_partly_durable_audit_leaves_no_effective_allow_record(
    real_audit_batch_env, monkeypatch: pytest.MonkeyPatch, failure
):
    """An append is not all-or-nothing; the record it makes must be.

    ``short_write`` leaves complete early entries on disk. ``fsync`` fails only
    after the WHOLE batch reached the file. Either way the operation is
    reverted, so neither may leave a role recorded as allowed.
    """
    from hermes_cli.dashboard_auth import audit as audit_mod

    roles = ["default", "raphael-business"]
    audit_path = _audit_log_path()
    log_path = audit_mod._resolve_log_path()

    def _is_audit_log(fd) -> bool:
        """Whether this descriptor is the AUDIT log's own.

        ``os.write``/``os.fsync`` are module-wide, and this operation also
        journals its own undo record durably. Narrowing to the audit log is
        what keeps this test about the audit append rather than about whichever
        durable write happens to come first.
        """
        try:
            return (
                log_path.is_file()
                and audit_mod.os.fstat(fd).st_ino == log_path.stat().st_ino
            )
        except (FileNotFoundError, OSError):
            return False

    if failure == "short_write":
        real_write = audit_mod.os.write

        def _short(fd, data):
            if _is_audit_log(fd):
                return real_write(fd, data[: data.index(b"\n") + 1])
            return real_write(fd, data)

        monkeypatch.setattr(audit_mod.os, "write", _short)
    else:
        # Only the AUDIT log's own fsync fails: the config writes have their
        # own, and failing those would be a different (write-time) failure.
        real_fsync = audit_mod.os.fsync

        def _boom(fd):
            if _is_audit_log(fd):
                raise OSError("fsync failed")
            return real_fsync(fd)

        monkeypatch.setattr(audit_mod.os, "fsync", _boom)

    with pytest.raises(HTTPException) as exc:
        await _apply_real_batch(_batch_entry(role, "anthropic") for role in roles)
    monkeypatch.undo()

    assert exc.value.status_code == 503
    assert _audited_roles(path=audit_path) == []
    # And the same is true of the log's own documented format: a reverted
    # operation leaves no line that reads as an allowed role.
    assert _allowed_roles(_raw_audit_lines(audit_path)) == []
    assert model_policy.enrolled_profile_ids() == frozenset()
    for role in roles:
        assert not real_audit_batch_env.home(role).joinpath("config.yaml").exists()


@pytest.mark.asyncio
async def test_a_batch_that_is_never_committed_is_reverted(
    real_audit_batch_env, monkeypatch: pytest.MonkeyPatch
):
    """The commit is the last durable act; losing it reverts the batch."""
    from hermes_cli.dashboard_auth import audit as audit_mod

    roles = ["default", "raphael-business"]
    audit_path = _audit_log_path()

    def _boom(_batch):
        raise audit_mod.AuditWriteError("the batch could not be made durable")

    monkeypatch.setattr(model_policy, "commit_audit_batch", _boom)

    with pytest.raises(HTTPException) as exc:
        await _apply_real_batch(_batch_entry(role, "anthropic") for role in roles)

    assert exc.value.status_code == 503
    assert _audited_roles() == []
    assert _allowed_roles(_raw_audit_lines(audit_path)) == []
    # The prepared bytes really are on disk — and still assert nothing, to
    # either reader.
    assert audit_path.read_text(encoding="utf-8").count(
        audit_mod.AuditEvent.BATCH_PREPARED.value
    ) == len(roles)
    assert model_policy.enrolled_profile_ids() == frozenset()
    for role in roles:
        assert not real_audit_batch_env.home(role).joinpath("config.yaml").exists()


@pytest.mark.asyncio
async def test_a_successful_batch_is_one_allow_record_per_role_to_both_readers(
    real_audit_batch_env,
):
    """The success path is unchanged, and readable straight off the line."""
    roles = ["default", "raphael-business"]
    audit_path = _audit_log_path()

    await _apply_real_batch(_batch_entry(role, "anthropic") for role in roles)

    assert _audited_roles(path=audit_path) == roles
    assert _allowed_roles(_raw_audit_lines(audit_path)) == roles
    assert model_policy.enrolled_profile_ids() == frozenset(roles)


def test_a_batch_audit_record_is_all_or_nothing(tmp_path: Path, monkeypatch):
    """One unencodable entry means NO line is appended, not a partial record."""
    from hermes_cli.dashboard_auth import audit as audit_mod

    log_path = tmp_path / "logs" / "dashboard-auth.log"
    monkeypatch.setattr(audit_mod, "_resolve_log_path", lambda: log_path)

    audit_mod.audit_log_batch(
        [(audit_mod.AuditEvent.TOKEN_AUTH_SUCCESS, {"profile": "default"})],
        strict=True,
    )
    assert len(log_path.read_text(encoding="utf-8").splitlines()) == 1

    with pytest.raises(TypeError):
        audit_mod.audit_log_batch(
            [
                (audit_mod.AuditEvent.TOKEN_AUTH_SUCCESS, {"profile": "first"}),
                (audit_mod.AuditEvent.TOKEN_AUTH_SUCCESS, {"profile": object()}),
            ],
            strict=True,
        )

    # The first entry of the failed batch never landed.
    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert "first" not in log_path.read_text(encoding="utf-8")


def _concurrent_batch_worker(
    role: str, barrier_dir: str, index: int, workers: int, fail: bool, out: str
):
    """Run ONE whole Models-machine batch in its own process.

    Every worker writes its readiness marker and then waits for every sibling,
    so all of them enter the shared enrollment registry at the same instant.
    The failing worker enrolls first and only then raises, from inside the
    registry transaction — the interleaving where a snapshot-based rollback
    could erase a sibling's committed enrollment.
    """
    import asyncio
    import json as _json
    import os as _os
    import time as _time
    from pathlib import Path as _Path

    from hermes_cli.web_models import ProfileModelBatchEntry, ProfileModelBatchUpdate
    from hermes_cli.web_routers import profiles as routes
    from plugins.dashboard_auth.raphael_workspace import model_policy as mp

    if fail:
        def _enrolled_then_boom(request, *, action, roles, models=None):
            # Held INSIDE the registry transaction, so the sibling genuinely
            # contends for the lock instead of finishing first by luck.
            _time.sleep(0.25)
            raise RuntimeError("injected after this batch had already enrolled")

        mp.journal_models_machine_batch_success = _enrolled_then_boom

    admitted = mp.assignment_for(role, "anthropic")
    entry = ProfileModelBatchEntry(
        profile=role,
        provider=admitted.provider,
        model=admitted.model,
        reasoning_effort=admitted.reasoning_effort,
    )

    (_Path(barrier_dir) / f"ready-{index}").write_text("1", encoding="utf-8")
    deadline = _time.monotonic() + 30
    while len(_os.listdir(barrier_dir)) < workers:
        if _time.monotonic() >= deadline:
            raise TimeoutError("barrier never released")
        _time.sleep(0.005)

    outcome = {"role": role, "ok": None, "status": None}
    try:
        asyncio.run(
            routes.update_profile_model_batch_endpoint(
                ProfileModelBatchUpdate(assignments=[entry]),
                _real_audit_request(),
            )
        )
        outcome["ok"] = True
    except HTTPException as exc:
        outcome.update(ok=False, status=exc.status_code)
    _Path(out).write_text(_json.dumps(outcome), encoding="utf-8")


def test_a_concurrent_batch_rollback_never_erases_the_other_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Two real processes, one barrier, no retries, no deadlock.

    Whichever wins the registry lock, the durable outcome must be the same:
    the successful role's route, enrollment and audit line all survive, and the
    rolled-back role leaves nothing behind — including its exact prior config
    bytes and permission mode.
    """
    import multiprocessing as mp_lib

    home = tmp_path / "concurrent"
    hermes = home / ".hermes"
    profiles_root = hermes / "profiles"
    failing, surviving = "raphael-planner", "raphael-business"
    for role in (failing, surviving):
        (profiles_root / role).mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("HERMES_HOME", str(hermes))

    # The failing role starts with a config a managed deployment would leave:
    # different bytes AND a different mode from what a guarded write produces.
    prior = profiles_root / failing / "config.yaml"
    prior.write_text(
        yaml.safe_dump({"display": {"skin": "slate"}}), encoding="utf-8"
    )
    prior.chmod(0o640)
    prior_text = prior.read_text(encoding="utf-8")

    barrier_dir = tmp_path / "barrier"
    barrier_dir.mkdir()
    ctx = mp_lib.get_context("spawn")
    outs = {}
    procs = []
    for index, (role, fail) in enumerate(((failing, True), (surviving, False))):
        outs[role] = tmp_path / f"out-{role}.json"
        procs.append(ctx.Process(
            target=_concurrent_batch_worker,
            args=(role, str(barrier_dir), index, 2, fail, str(outs[role])),
        ))
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join(timeout=120)

    # No deadlock, and no worker retried anything.
    assert [proc.is_alive() for proc in procs] == [False, False]
    assert [proc.exitcode for proc in procs] == [0, 0]
    assert json.loads(outs[surviving].read_text(encoding="utf-8"))["ok"] is True
    failed = json.loads(outs[failing].read_text(encoding="utf-8"))
    assert failed["ok"] is False and failed["status"] == 409

    # Registry: only the role that actually committed.
    assert model_policy.enrolled_profile_ids() == frozenset({surviving})

    # Configs: the survivor's exact admitted, fallback-free route is live.
    # Read back through the canonical validator, which is what actually decides
    # whether a role is on an admitted route.
    assert configured_assignment_for(surviving) == assignment_for(
        surviving, "anthropic"
    )
    # ...and the rolled-back role is byte-for-byte, mode-for-mode as it was.
    assert prior.read_text(encoding="utf-8") == prior_text
    assert stat.S_IMODE(prior.stat().st_mode) == 0o640

    # The audit trail says exactly what happened: the survivor, nobody else.
    assert _audited_roles() == [surviving]


# ---------------------------------------------------------------------------
# Owner-only Models options read: the shared OpenAI account's own catalog
# ---------------------------------------------------------------------------

# The live account-scoped Codex catalog, keyed by the bearer it is asked with.
# Only the ROOT's shared grant belongs to an account entitled to the GPT-6
# lanes; a profile's own independent grant is a different, smaller account.
_ROOT_ACCOUNT_TOKEN = "root-shared-codex-access"
_OTHER_ACCOUNT_TOKEN = "profile-own-codex-access"
_ACCOUNT_CATALOGS = {
    _ROOT_ACCOUNT_TOKEN: ["gpt-6.3-astra", "gpt-6.1-sol", "gpt-6-sol", "gpt-6-astra", "gpt-5.6-terra"],
    _OTHER_ACCOUNT_TOKEN: ["gpt-5.6-terra"],
}


@pytest.fixture
def codex_accounts(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Real root/profile auth stores; only the remote account API is faked."""
    from hermes_cli import codex_models
    from hermes_cli.profiles import get_profile_dir
    from hermes_constants import get_default_hermes_root

    # The Codex CLI's own files are a compatibility hint the static fallback
    # reads; keep them out of the picture so each row says where it came from.
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex-cli"))
    asked_with: list = []

    def _account_catalog(access_token):
        asked_with.append(access_token)
        return list(_ACCOUNT_CATALOGS.get(access_token, []))

    monkeypatch.setattr(codex_models, "_fetch_models_from_api", _account_catalog)

    def _scoped_build(_ctx, *, explicit_only, include_unconfigured, refresh):
        # The picker's own Codex row source, run under whatever scope the
        # endpoint established.
        from hermes_cli.models import cached_provider_model_ids

        return {
            "providers": [{
                "slug": "openai-codex",
                "authenticated": True,
                "models": cached_provider_model_ids(
                    "openai-codex", force_refresh=refresh
                ),
            }],
        }

    monkeypatch.setattr(
        "hermes_cli.inventory.build_model_options_payload", _scoped_build
    )
    monkeypatch.setattr("hermes_cli.inventory.load_picker_context", lambda: None)
    monkeypatch.setattr(
        model_policy, "audit_models_machine_success", lambda *_a, **_k: None
    )

    root = get_default_hermes_root()

    def _store(home: Path, document: dict) -> Path:
        home.mkdir(parents=True, exist_ok=True)
        path = home / "auth.json"
        path.write_text(json.dumps(document), encoding="utf-8")
        return path

    def _pool_grant(token: str) -> dict:
        # A grant held only as a pool row: the shape a root login leaves and
        # the one the named-role catalog read could not see.
        return {
            "version": 1,
            "providers": {},
            "credential_pool": {"openai-codex": [{
                "id": "codex-grant",
                "source": "device_code",
                "auth_type": "oauth",
                "access_token": token,
                "refresh_token": f"{token}-refresh",
            }]},
        }

    def _profile(name: str) -> Path:
        verifier = name == "raphael-verifier"
        home = get_profile_dir(name)
        home.mkdir(parents=True, exist_ok=True)
        (home / "config.yaml").write_text(
            yaml.safe_dump({
                "model": {"provider": "openai-codex", "default": "gpt-6.3-astra" if verifier else "gpt-6.1-sol"},
                "agent": {"reasoning_effort": "xhigh" if verifier else "max"},
                "fallback_providers": [],
            }),
            encoding="utf-8",
        )
        return home

    return SimpleNamespace(
        root=root,
        store=_store,
        pool_grant=_pool_grant,
        profile=_profile,
        asked_with=asked_with,
    )


def _options_request(*, machine: bool):
    principal = SimpleNamespace(provider="raphael-models-token")
    return SimpleNamespace(
        method="GET",
        url=SimpleNamespace(path="/api/model/options"),
        state=SimpleNamespace(
            token_authenticated=machine,
            token_principal=principal if machine else None,
        ),
    )


def _codex_models(payload: dict) -> list:
    row = next(
        row for row in payload["providers"]
        if (row.get("slug") or row.get("id")) == "openai-codex"
    )
    return list(row["models"])


@pytest.mark.asyncio
@pytest.mark.parametrize(("profile", "expected"), [
    ("raphael-verifier", {"gpt-6.3-astra"}),
    ("raphael-planner", {"gpt-6.1-sol"}),
])
async def test_owner_models_read_lists_the_shared_account_it_actually_runs_on(
    codex_accounts, profile, expected
):
    """A named role with no grant of its own runs on the root's shared grant.

    Its owner-only Models read now lists THAT account's live catalog — the same
    one the root's own read lists — instead of the static fallback, and does
    so without moving any credential into the profile.
    """
    root_auth = codex_accounts.store(
        codex_accounts.root, codex_accounts.pool_grant(_ROOT_ACCOUNT_TOKEN)
    )
    root_bytes = root_auth.read_bytes()
    home = codex_accounts.profile(profile)

    # The root's own, unprojected catalog read.
    root_read = await web_server.get_model_options(
        _options_request(machine=False), profile="default", refresh=True
    )
    role_read = await web_server.get_model_options(
        _options_request(machine=True), profile=profile, refresh=True
    )

    # One account, one catalog: the role's admitted models are listed from the
    # same source the root reads.
    assert set(_codex_models(role_read)) == expected
    assert expected <= set(_codex_models(root_read))
    assert set(codex_accounts.asked_with) == {_ROOT_ACCOUNT_TOKEN}
    # Nothing was copied: the profile still holds no grant, and the root's
    # store is byte-for-byte what it was.
    assert not (home / "auth.json").exists()
    assert root_auth.read_bytes() == root_bytes


@pytest.mark.asyncio
async def test_generic_profile_reads_keep_their_own_isolated_catalog(codex_accounts):
    """Outside the owner's Models machine nothing about the scoped read moves."""
    codex_accounts.store(
        codex_accounts.root, codex_accounts.pool_grant(_ROOT_ACCOUNT_TOKEN)
    )
    codex_accounts.profile("raphael-verifier")

    interactive = await web_server.get_model_options(
        _options_request(machine=False), profile="raphael-verifier", refresh=True
    )

    # The profile-scoped read never reached the shared account, and the static
    # fallback it lands on never advertises the account-gated lane.
    assert "gpt-6-astra" not in _codex_models(interactive)
    assert codex_accounts.asked_with == []


@pytest.mark.asyncio
async def test_a_role_with_its_own_grant_never_reads_the_root_account(codex_accounts):
    """An independent grant is a different account and is never swapped out."""
    codex_accounts.store(
        codex_accounts.root, codex_accounts.pool_grant(_ROOT_ACCOUNT_TOKEN)
    )
    home = codex_accounts.profile("raphael-verifier")
    own_auth = codex_accounts.store(
        home, codex_accounts.pool_grant(_OTHER_ACCOUNT_TOKEN)
    )
    own_bytes = own_auth.read_bytes()

    role_read = await web_server.get_model_options(
        _options_request(machine=True), profile="raphael-verifier", refresh=True
    )

    # Only the role's own account was asked, and it lists no GPT-6 lane.
    assert _ROOT_ACCOUNT_TOKEN not in codex_accounts.asked_with
    assert "gpt-6-astra" not in _codex_models(role_read)
    assert "gpt-6.1-sol" not in _codex_models(role_read)
    assert "gpt-6.3-astra" not in _codex_models(role_read)
    assert own_auth.read_bytes() == own_bytes


@pytest.mark.asyncio
async def test_no_account_catalog_is_claimed_when_the_root_has_no_grant(
    codex_accounts,
):
    codex_accounts.store(codex_accounts.root, {"version": 1, "providers": {}})
    codex_accounts.profile("raphael-verifier")

    role_read = await web_server.get_model_options(
        _options_request(machine=True), profile="raphael-verifier", refresh=True
    )

    assert codex_accounts.asked_with == []
    assert "gpt-6-astra" not in _codex_models(role_read)


@pytest.mark.asyncio
@pytest.mark.parametrize("foreign", ["someone-else", "raphael-intruder", "../default"])
async def test_owner_models_read_refuses_a_foreign_profile(codex_accounts, foreign):
    codex_accounts.store(
        codex_accounts.root, codex_accounts.pool_grant(_ROOT_ACCOUNT_TOKEN)
    )

    with pytest.raises(HTTPException) as exc:
        await web_server.get_model_options(
            _options_request(machine=True), profile=foreign, refresh=True
        )

    assert exc.value.status_code == 400
    assert codex_accounts.asked_with == []


def test_oauth_projection_counts_the_claude_code_login_as_anthropic():
    """Every Claude lane borrows the one Claude Code login (2026-09-23), so the
    owner's Anthropic connection is that login when no PKCE or key is present."""
    projected = model_policy.project_oauth_payload({
        "providers": [
            {"id": "anthropic", "status": {"logged_in": False, "source": None}},
            {"id": "claude-code", "status": {"logged_in": True, "source": "claude_code_cli"}},
            {"id": "openai-codex", "status": {"logged_in": True}},
        ]
    })
    rows = {row["id"]: row for row in projected["providers"]}
    assert set(rows) == {"anthropic", "openai-codex"}
    assert rows["anthropic"]["status"] == {"logged_in": True}


def test_oauth_projection_keeps_anthropic_disconnected_without_any_login():
    projected = model_policy.project_oauth_payload({
        "providers": [
            {"id": "anthropic", "status": {"logged_in": False}},
            {"id": "claude-code", "status": {"logged_in": False}},
        ]
    })
    rows = {row["id"]: row for row in projected["providers"]}
    assert rows["anthropic"]["status"] == {"logged_in": False}


# Finding 1 of the first review: the strict read of the model authority, which
# the shared role selection uses, raises when the policy record cannot be read;
# the ordinary read keeps its fallback to the hard-coded matrix. Finding 3: the
# opt-in exact capture and restore of the prior record keeps its bytes.
_UPDATE = {
    "provider": "anthropic", "from_model": "claude-sonnet-5-5", "to_model": "claude-sonnet-5-6",
    "decision_ref": "decision-1", "approved_at": 1, "state": "active",
}
_UNREADABLE_RECORDS = {
    "empty": b"",
    "NUL": b"\x00",
    "not UTF-8": b'{"version": 1, "updates": []}\xff',
    "malformed": b'{"version": 1, "updates": [',
    "version zero": b'{"version": 0, "updates": []}',
    "negative version": b'{"version": -1, "updates": []}',
}


@contextlib.contextmanager
def _record_open_fails():
    """Every open of the record raises EIO inside the block; yields the list of refused opens."""
    real_open, record, refused = io.open, os.fspath(model_policy._model_updates_path()), []

    def failing(file, *args, **kwargs):
        if isinstance(file, (str, os.PathLike)) and os.fspath(file) == record:
            refused.append(file)
            raise OSError(errno.EIO, "synthetic input-output error")
        return real_open(file, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(io, "open", failing)
        yield refused


@pytest.mark.parametrize("kind", [*_UNREADABLE_RECORDS, "a directory", "a read that raises"])
def test_the_strict_authority_read_refuses_a_record_that_cannot_be_read(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, kind
):
    _on_disk_route(monkeypatch, tmp_path, "anthropic", "claude-sonnet-5-5", "max")
    path = model_policy._model_updates_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    if kind == "a directory":
        path.mkdir()
    elif kind in _UNREADABLE_RECORDS:
        path.write_bytes(_UNREADABLE_RECORDS[kind])
    else:  # A readable record that moves the role's route, so only the fault explains the answers below.
        model_policy.apply_model_update_record(_UPDATE)
        assert assignment_for("raphael-builder", "anthropic").model == "claude-sonnet-5-6"
    faulted = _record_open_fails if kind == "a read that raises" else contextlib.nullcontext

    with faulted() as refused, pytest.raises(model_policy.EnrollmentUnavailable):
        model_policy.strict_configured_assignment_for("raphael-builder")
    assert refused is None or len(refused) == 1
    with faulted() as refused, pytest.raises(model_policy.EnrollmentUnavailable):
        model_policy._load_model_updates(path, exact=True)
    assert refused is None or len(refused) == 1

    # The ordinary read keeps its fallback (and the strict read left no strictness behind).
    with faulted() as refused:
        route = configured_assignment_for("raphael-builder")
    assert refused is None or refused
    assert (route.provider, route.model, route.reasoning_effort) == ("anthropic", "claude-sonnet-5-5", "max")


@contextlib.contextmanager
def _record_lookup_fails(error: int):
    """Every lookup (stat) of the record raises ``error`` inside the block; yields the list of refused lookups."""
    real_stat, record, refused = os.stat, os.fspath(model_policy._model_updates_path()), []

    def failing(file, *args, **kwargs):
        if isinstance(file, (str, os.PathLike)) and os.fspath(file) == record:
            refused.append(file)
            raise OSError(error, os.strerror(error), record)
        return real_stat(file, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(os, "stat", failing)
        yield refused


# Second review, finding 1: only a missing record is no record for the strict read.
# ELOOP and ENOTDIR are errors an existence probe reads as absence; EIO is the control.
@pytest.mark.parametrize("error", [errno.ELOOP, errno.ENOTDIR, errno.EIO], ids=["ELOOP", "ENOTDIR", "EIO"])
def test_the_strict_authority_read_refuses_a_record_whose_lookup_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, error
):
    _on_disk_route(monkeypatch, tmp_path, "anthropic", "claude-sonnet-5-5", "max")
    model_policy.apply_model_update_record(_UPDATE)  # Readable, and it moves the role's route.
    assert assignment_for("raphael-builder", "anthropic").model == "claude-sonnet-5-6"

    with _record_lookup_fails(error) as refused, pytest.raises(model_policy.EnrollmentUnavailable):
        model_policy.strict_configured_assignment_for("raphael-builder")
    assert len(refused) == 1

    # The ordinary read keeps its behaviour: no record read, so the hard-coded matrix.
    with _record_lookup_fails(error) as refused:
        route = configured_assignment_for("raphael-builder")
    assert refused
    assert (route.provider, route.model, route.reasoning_effort) == ("anthropic", "claude-sonnet-5-5", "max")


@pytest.mark.parametrize("stored", ["missing", "previous version", "CRLF", "multibyte"])
def test_the_strict_authority_read_answers_as_the_ordinary_read_when_the_record_reads(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, stored
):
    model = "claude-sonnet-5-5" if stored == "missing" else "claude-sonnet-5-6"
    _on_disk_route(monkeypatch, tmp_path, "anthropic", model, "max")
    path = model_policy._model_updates_path()
    if stored != "missing":  # Stored by the native writer, as the previous version stores it.
        model_policy.apply_model_update_record(
            {**_UPDATE, "decision_ref": "décision-日本 ✓"} if stored == "multibyte" else _UPDATE
        )
    if stored == "CRLF":
        path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))

    route = model_policy.strict_configured_assignment_for("raphael-builder")
    assert route == configured_assignment_for("raphael-builder")
    assert (route.provider, route.model, route.reasoning_effort) == ("anthropic", model, "max")


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"], ids=["LF previous version", "CRLF", "lone CR"])
def test_an_exact_prior_record_goes_back_byte_for_byte(newline):
    from utils import atomic_json_write

    path = model_policy._model_updates_path()
    atomic_json_write(path, {"version": 1, "updates": [
        {**_UPDATE, "decision_ref": "décision-0 ✓", "state": "rolled_back"},
    ]})
    original = path.read_bytes().replace(b"\n", newline.encode())
    path.write_bytes(original)
    # The default read keeps its newline translation, so every ordinary caller is unchanged.
    assert model_policy._load_model_updates(path)[0] == original.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")

    prior = model_policy.apply_model_update_record(_UPDATE, exact=True)
    assert prior is not None and prior.encode("utf-8") == original and path.read_bytes() != original
    model_policy.restore_model_update_record(prior, exact=True)
    assert path.read_bytes() == original
