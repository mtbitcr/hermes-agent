"""Owner-approved model version updates (model update flow plan, card 1).

The admitted route matrix is hard-coded in ``model_policy``. One small record
under the ROOT Hermes home, ``raphael/model_policy_updates.json``, lets an
owner Decision move a model to its next version without a code edit (D1). One
entry is one Decision and covers every role that uses that model (D2).

The record is a list of owner decisions, never a model catalog: an entry moves
only the version of a model inside the same provider. It never names a role, an
effort or a second provider, an entry without a decision reference is ignored,
and a record that cannot be read leaves the hard-coded matrix in force and
refuses every write.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from hermes_cli.dashboard_auth.audit import read_audit_records
from hermes_cli.profiles import get_profile_dir
from hermes_constants import get_default_hermes_root
from plugins.dashboard_auth.raphael_workspace import model_policy
from plugins.dashboard_auth.raphael_workspace.model_policy import (
    EnrollmentUnavailable,
    admitted_profile_ids,
    admitted_provider_ids,
    assignment_for,
    configured_assignment_for,
    mint_policy_lock,
    policy_lock_error,
    project_options_payload,
    resolve_task_assignment,
    strict_configured_assignment_for,
    task_assignment_for,
    validate_assignment,
    validate_runtime_assignment,
)

_TIERS = ("routine", "deep")

# One owner Decision each, as ``(provider, from_model, to_model)``.
_OPUS = ("anthropic", "claude-opus-5-5", "claude-opus-6")
_SONNET = ("anthropic", "claude-sonnet-5-5", "claude-sonnet-6")
_SOL = ("openai-codex", "gpt-6.1-sol", "gpt-6.2-sol")


def _record_path() -> Path:
    """Where the record lives: under the ROOT home, never a profile home."""
    return get_default_hermes_root() / "raphael" / "model_policy_updates.json"


def _entry(
    update,
    *,
    state="active",
    decision_ref="decision-1",
    approved_at="2026-11-16T09:00:00Z",
    **fields,
) -> dict:
    provider, from_model, to_model = update
    return {
        "provider": provider,
        "from_model": from_model,
        "to_model": to_model,
        "decision_ref": decision_ref,
        "approved_at": approved_at,
        "state": state,
        **fields,
    }


# A well-formed Decision recorded beside every entry the policy must ignore, so
# "ignored" is proven per entry and the record is known to have been read.
_CONTROL = _entry(_SOL, decision_ref="decision-control")


def _write_record(*entries) -> Path:
    path = _record_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"version": 1, "updates": list(entries)}), encoding="utf-8"
    )
    return path


def _routes() -> dict:
    """Every admitted ``(role, provider, tier)`` route the policy resolves now."""
    routes = {}
    for profile in admitted_profile_ids():
        for provider in admitted_provider_ids():
            try:
                assignment_for(profile, provider)
            except ValueError:
                continue
            for tier in _TIERS:
                routes[(profile, provider, tier)] = task_assignment_for(
                    profile, provider, tier
                )
    return routes


def _with_control_applied(routes: dict) -> dict:
    """``routes`` after the control Decision alone."""
    provider, from_model, to_model = _SOL
    return {
        key: (
            replace(route, model=to_model, model_label=to_model)
            if key[1] == provider and route.model == from_model
            else route
        )
        for key, route in routes.items()
    }


def _stored_lock(assignee, provider, model, effort, tier) -> str:
    """A lock in the stored format, from the documented canonical form."""
    canonical = json.dumps(
        {
            "authority": "raphael",
            "version": 1,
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
    return "raphael:v1:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _snapshot(path: Path):
    if path.is_dir():
        return ("directory", sorted(child.name for child in path.iterdir()))
    return path.read_bytes()


# ---------------------------------------------------------------------------
# An active entry replaces the version everywhere the model is used
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("update", [
    _OPUS, _SONNET, _SOL, ("openai-codex", "gpt-6.3-astra", "gpt-6.4-astra"),
], ids=lambda u: u[2])
def test_active_entry_moves_every_role_and_tier_that_used_from_model(update):
    provider, from_model, to_model = update
    before = _routes()
    users = {
        key
        for key, route in before.items()
        if key[1] == provider and route.model == from_model
    }
    assert users, "the hard-coded matrix must use from_model somewhere"

    _write_record(_entry(update))

    after = _routes()
    assert after.keys() == before.keys()
    for key, route in before.items():
        if key in users:
            # Only the version moves: same role, provider, effort and
            # recommendation, and the route is named by its exact model id
            # rather than keeping the old model's label.
            assert after[key] == replace(route, model=to_model, model_label=to_model)
        else:
            assert after[key] == route
    for profile, provider_id, tier in after:
        if tier == "routine":
            assert assignment_for(profile, provider_id) == after[
                (profile, provider_id, tier)
            ]


def test_options_projection_offers_to_model_in_place_of_from_model():
    native = {
        "providers": [{
            "slug": "anthropic",
            "authenticated": True,
            "models": ["claude-opus-5-5", "claude-opus-6", "claude-sonnet-5-5"],
        }],
    }
    _write_record(_entry(_OPUS))

    def _offered(profile):
        (row,) = project_options_payload(native, profile=profile)["providers"]
        return row["models"]

    assert _offered("raphael-planner") == ["claude-opus-6"]
    # The builder's routine lane is Sonnet; only its Opus deep lane moved.
    assert _offered("raphael-builder") == ["claude-opus-6", "claude-sonnet-5-5"]
    assert _offered(None) == ["claude-opus-6", "claude-sonnet-5-5"]


def test_planner_switch_offers_the_approved_openai_version():
    provider, _from_model, to_model = _SOL
    model_policy.apply_model_update_record(_entry(_SOL))
    native = {
        "providers": [{
            "slug": provider,
            "authenticated": True,
            "models": [to_model],
        }],
    }

    (option,) = project_options_payload(native, profile="raphael-planner")["providers"]

    assert option["models"] == [to_model]
    assert option["assignment"]["model"] == to_model
    for tier in _TIERS:
        assert option["task_routes"][tier] == option["assignment"]


def test_options_response_uses_one_model_update_snapshot_during_undo(monkeypatch):
    provider, from_model, to_model = _SOL
    update = _entry(_SOL)
    model_policy.apply_model_update_record(update)
    native = {
        "providers": [{
            "slug": provider,
            "authenticated": True,
            "models": [from_model, to_model],
        }],
    }
    assignment_payload = model_policy._assignment_payload
    undone = False

    def payload_during_undo(assignment):
        nonlocal undone
        # The owner can undo the update while the response renders a task route.
        if not undone:
            undone = True
            model_policy.apply_model_update_record({**update, "state": "rolled_back"})
        return assignment_payload(assignment)

    monkeypatch.setattr(model_policy, "_assignment_payload", payload_during_undo)

    for expected_model in (to_model, from_model):
        (option,) = project_options_payload(native, profile="raphael-planner")["providers"]
        assert option["models"] == [expected_model]
        assert option["assignment"]["model"] == expected_model
        for tier in _TIERS:
            assert option["task_routes"][tier] == option["assignment"]


def _native_with_every_matrix_model() -> dict:
    """A native listing: one row per admitted provider, offering every model the matrix names on it."""
    routes = [*model_policy._matrix_routes(), *model_policy._TASK_ONLY_ROUTES.values()]
    return {
        "providers": [
            {
                "slug": provider,
                "authenticated": True,
                "models": list(
                    dict.fromkeys(r.model for r in routes if r.provider == provider)
                ),
            }
            for provider in admitted_provider_ids()
        ],
    }


# Names that match no matrix key as written: empty, padded, unknown, multibyte and NUL.
_ODD_PROFILES = ("", " raphael-planner ", "no-such-role", "raphaël\x00")


def _options_from_the_matrix_readers(native: dict, profile, revision) -> dict:
    """The answer with no update record, built only from readers the projection does not own."""
    key = str(profile or "").strip()
    rows = []
    for raw in native["providers"]:
        provider = raw["slug"]
        if not key:
            offered = {
                assignment_for(route.profile, route.provider).model
                for route in model_policy._ASSIGNMENTS.values()
                if route.provider == provider
            }
        else:
            try:
                offered = {assignment_for(key, provider).model}
            except ValueError:
                offered = set()
            else:
                offered |= {
                    task_assignment_for(key, provider, tier).model for tier in _TIERS
                }
        base = model_policy._ASSIGNMENTS.get((str(profile or ""), provider))
        rows.append({
            "slug": provider,
            "authenticated": raw["authenticated"] is True,
            "models": [model for model in raw["models"] if model in offered],
            "assignment": (
                None if base is None else model_policy._assignment_payload(base)
            ),
            "task_routes": (
                None
                if base is None
                else {
                    tier: model_policy._assignment_payload(
                        task_assignment_for(base.profile, provider, tier)
                    )
                    for tier in sorted(_TIERS)
                }
            ),
        })
    return {"profile": profile, "revision": revision, "providers": rows}


def _count_calls(monkeypatch, name: str) -> list:
    """Wrap ``model_policy.<name>``; the returned list gains one item per call."""
    real = getattr(model_policy, name)
    calls = []

    def counting(*args, **kwargs):
        calls.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(model_policy, name, counting)
    return calls


def test_options_with_no_model_update_record_equal_the_matrix_answer_byte_for_byte(
    monkeypatch,
):
    assert not _record_path().exists()
    native = _native_with_every_matrix_model()
    profiles = (None, *admitted_profile_ids(), *_ODD_PROFILES)
    expected = {
        profile: json.dumps(_options_from_the_matrix_readers(native, profile, "rev-1"))
        for profile in profiles
    }
    for profile in (None, *admitted_profile_ids()):
        assert any(row["models"] for row in json.loads(expected[profile])["providers"])

    def assert_every_answer_is_the_matrix_answer(state):
        for profile in profiles:
            answer = project_options_payload(native, profile=profile, revision="rev-1")
            assert json.dumps(answer) == expected[profile], (state, profile)

    # The record is absent.
    assert_every_answer_is_the_matrix_answer("absent")

    # The record is there and holds no update.
    _write_record()
    assert_every_answer_is_the_matrix_answer("empty")

    # The record cannot be read, whatever is at its path: every unreadable shape
    # the policy fails closed on, and one more whose text carries a NUL.
    shapes = {
        **_UNREADABLE,
        "nul-text": lambda path: path.write_bytes(b'{"version": 1, "updates": []}\x00'),
    }
    for state, make in shapes.items():
        path = _record_path()
        if path.is_dir():
            path.rmdir()
        else:
            path.unlink()
        make(path)
        assert_every_answer_is_the_matrix_answer(state)

    # The read of the record raises the error the policy already treats as "no update".
    reads = []

    def unreadable():
        reads.append(True)
        raise EnrollmentUnavailable("the Raphael model update record could not be read")

    monkeypatch.setattr(model_policy, "read_model_updates", unreadable)
    assert_every_answer_is_the_matrix_answer("raises")
    assert len(reads) >= len(profiles)


def test_task_only_route_in_the_options_is_not_moved_by_an_approved_update(monkeypatch):
    provider, from_model, to_model = _SOL
    profile = "raphael-planner"
    # A route qualified for one tier on the very model the update replaces: an
    # update applied to it would move it.
    task_only = replace(
        model_policy._ASSIGNMENTS[(profile, provider)],
        model=from_model,
        model_label="Qualified for this task alone",
        reasoning_effort="high",
    )
    monkeypatch.setitem(
        model_policy._TASK_ONLY_ROUTES, (profile, provider, "routine"), task_only
    )
    model_policy.apply_model_update_record(_entry(_SOL))
    model_policy.apply_model_update_record(_entry(_OPUS, decision_ref="decision-2"))
    assert assignment_for(profile, provider).model == to_model
    native = {
        "providers": [{
            "slug": provider,
            "authenticated": True,
            "models": [from_model, to_model],
        }],
    }

    def written():
        return (
            {child.name: _snapshot(child) for child in sorted(_record_path().parent.iterdir())},
            dict(model_policy._ASSIGNMENTS),
            dict(model_policy._TASK_ONLY_ROUTES),
            dict(model_policy._DEEP_ROUTES),
        )

    locks = _count_calls(monkeypatch, "_enrollment_registry_lock")
    before = written()
    (option,) = project_options_payload(native, profile=profile)["providers"]

    assert option["task_routes"]["routine"] == model_policy._assignment_payload(task_only)
    assert option["task_routes"]["deep"]["model"] == to_model
    assert option["assignment"]["model"] == to_model
    assert option["models"] == [from_model, to_model]
    for tier in _TIERS:
        assert option["task_routes"][tier] == model_policy._assignment_payload(
            task_assignment_for(profile, provider, tier)
        )

    # A task-only route with no role-wide route beside it offers nothing, update or not.
    (builder,) = project_options_payload(native, profile="raphael-builder")["providers"]
    assert builder["models"] == []
    assert builder["assignment"] is None
    assert builder["task_routes"] is None

    # Every other route gets the update, as the policy readers give it: the
    # role's base route, and each tier route with its deep lane.
    every_model = _native_with_every_matrix_model()
    compared = 0
    for role in admitted_profile_ids():
        for row in project_options_payload(every_model, profile=role)["providers"]:
            if row["assignment"] is None:
                continue
            compared += 1
            slug = row["slug"]
            assert row["assignment"] == model_policy._assignment_payload(
                assignment_for(role, slug)
            ), (role, slug)
            for tier in _TIERS:
                assert row["task_routes"][tier] == model_policy._assignment_payload(
                    task_assignment_for(role, slug, tier)
                ), (role, slug, tier)
    assert compared

    # Building the options wrote no record or route and took no lock.
    assert written() == before
    assert not locks


def test_one_options_answer_reads_the_model_update_record_exactly_one_time(monkeypatch):
    model_policy.apply_model_update_record(_entry(_SOL))
    native = _native_with_every_matrix_model()
    reader = _count_calls(monkeypatch, "_model_updates")
    file_reads = _count_calls(monkeypatch, "_load_model_updates")

    for profile in (None, *admitted_profile_ids(), *_ODD_PROFILES):
        reader.clear()
        file_reads.clear()
        project_options_payload(native, profile=profile)
        assert len(reader) == 1, repr(profile)
        assert len(file_reads) == 1, repr(profile)


# ---------------------------------------------------------------------------
# Locks: the old route keeps verifying and can never be minted again
# ---------------------------------------------------------------------------

_SEALED_LANES = (
    ("raphael-planner", "routine"),
    ("raphael-planner", "deep"),
    ("raphael-builder", "deep"),
)


def test_lock_minted_on_from_model_before_the_entry_still_validates_and_cannot_be_minted():
    provider, from_model, to_model = _OPUS
    # Seals minted while from_model was current, at the base effort and at a
    # risk-tier pinned effort.
    sealed = [
        (mint_policy_lock(*route), route)
        for route in (
            (profile, provider, from_model, effort, tier)
            for profile, tier in _SEALED_LANES
            for effort in ("max", "high")
        )
    ]

    _write_record(_entry(_OPUS))

    for lock, route in sealed:
        assert policy_lock_error(lock, *route) is None
        with pytest.raises(ValueError):
            mint_policy_lock(*route)
        assignee, _provider, _model, effort, tier = route
        moved = (assignee, provider, to_model, effort, tier)
        assert policy_lock_error(mint_policy_lock(*moved), *moved) is None
    # The retired route verifies only where it was used: never on a role,
    # provider or tier that did not run from_model.
    for stray in (
        ("raphael-business", provider, from_model, "high", "routine"),
        ("raphael-planner", "openai-codex", from_model, "max", "routine"),
    ):
        assert policy_lock_error(_stored_lock(*stray), *stray) is not None


def test_rolled_back_entry_restores_from_model_and_to_model_locks_still_validate():
    provider, from_model, to_model = _OPUS
    before = _routes()
    active = _entry(_OPUS)
    model_policy.apply_model_update_record(active)
    sealed = [
        (mint_policy_lock(*route), route)
        for route in (
            (profile, provider, to_model, effort, tier)
            for profile, tier in _SEALED_LANES
            for effort in ("max", "high")
        )
    ]

    # The Undo marks the same entry rolled back.
    model_policy.apply_model_update_record({**active, "state": "rolled_back"})

    assert _routes() == before
    assert list(model_policy.read_model_updates()) == [
        {**active, "state": "rolled_back"}
    ]
    for lock, route in sealed:
        assert policy_lock_error(lock, *route) is None
        with pytest.raises(ValueError):
            mint_policy_lock(*route)
    for profile, tier in _SEALED_LANES:
        restored = (profile, provider, from_model, "max", tier)
        assert policy_lock_error(mint_policy_lock(*restored), *restored) is None


def test_a_later_decision_moves_the_version_an_earlier_one_introduced():
    provider = "anthropic"
    before = _routes()
    first = _entry(_OPUS)
    second = _entry(
        (provider, "claude-opus-6", "claude-opus-7"), decision_ref="decision-2"
    )
    sealed = []
    for decision, model in ((first, "claude-opus-6"), (second, "claude-opus-7")):
        model_policy.apply_model_update_record(decision)
        route = ("raphael-planner", provider, model, "high", "deep")
        sealed.append((mint_policy_lock(*route), route))

    moved = _routes()
    for key, route in before.items():
        if key[1] == provider and route.model == "claude-opus-5-5":
            assert moved[key].model == "claude-opus-7"
        else:
            assert moved[key] == route

    # Undone latest first, the matrix is back and every sealed lock verifies.
    model_policy.apply_model_update_record({**second, "state": "rolled_back"})
    assert assignment_for("raphael-planner", provider).model == "claude-opus-6"
    model_policy.apply_model_update_record({**first, "state": "rolled_back"})
    assert _routes() == before
    for lock, route in sealed:
        assert policy_lock_error(lock, *route) is None
        with pytest.raises(ValueError):
            mint_policy_lock(*route)


# ---------------------------------------------------------------------------
# The reviewer left the Sol family: each approved Sol version stays history
# ---------------------------------------------------------------------------

_REVIEWER = ("raphael-verifier", "openai-codex")
_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra")
_SOL_NEXT = ("openai-codex", "gpt-6.2-sol", "gpt-6.2.1-sol")
_SOL_OTHER = ("openai-codex", "gpt-6.2-sol", "gpt-6.2.2-sol")
_ASTRA_NEXT = ("openai-codex", "gpt-6.3-astra", "gpt-6.4-astra")

# The owner's record as the code before the switch stored it. The reviewer ran
# on every version an entry names, the undone ones included.
_SOL_HISTORIES = {
    "active": (_entry(_SOL), _entry(_SOL_NEXT, decision_ref="decision-2")),
    "undone": (
        _entry(_SOL),
        _entry(_SOL_NEXT, decision_ref="decision-2", state="rolled_back"),
    ),
    "undone-then-another": (
        _entry(_SOL),
        _entry(_SOL_NEXT, decision_ref="decision-2", state="rolled_back"),
        _entry(_SOL_OTHER, decision_ref="decision-3"),
    ),
    "all-undone": (
        _entry(_SOL, state="rolled_back"),
        _entry(_SOL_NEXT, decision_ref="decision-2", state="rolled_back"),
    ),
}


def _verifies(*route) -> bool:
    return policy_lock_error(_stored_lock(*route), *route) is None


def _mintable(route) -> bool:
    try:
        mint_policy_lock(*route)
    except ValueError:
        return False
    return True


@pytest.mark.parametrize("tier", _TIERS)
@pytest.mark.parametrize("effort", ["high", "max"])
@pytest.mark.parametrize("history", sorted(_SOL_HISTORIES))
def test_a_reviewer_lock_on_each_approved_sol_version_outlives_the_switch_to_astra(
    history, effort, tier
):
    entries = _SOL_HISTORIES[history]
    _write_record(*entries)

    for model in ("gpt-6.1-sol", *(entry["to_model"] for entry in entries)):
        route = (*_REVIEWER, model, effort, tier)
        assert policy_lock_error(_stored_lock(*route), *route) is None, model
        with pytest.raises(ValueError):
            mint_policy_lock(*route)

    current = task_assignment_for(*_REVIEWER, tier)
    assert (current.model, current.reasoning_effort) == ("gpt-6.3-astra", "xhigh")
    assert assignment_for(*_REVIEWER) == current


@pytest.mark.parametrize("tier", _TIERS)
@pytest.mark.parametrize("stray", [
    pytest.param((*_REVIEWER, "gpt-6.2.2-sol", "max"), id="no-entry-names-it"),
    pytest.param((*_REVIEWER, "gpt-6.2.1-sol", "xhigh"), id="the-effort-of-astra"),
    pytest.param((*_REVIEWER, "gpt-6.2.1-sol", "medium"), id="an-effort-no-tier-pins"),
    pytest.param(("raphael-verifier", "anthropic", "gpt-6.2.1-sol", "max"), id="second-route"),
    pytest.param(("raphael-builder", "openai-codex", "gpt-6.2.1-sol", "max"), id="builder-task-only"),
    pytest.param(("raphael-claude-worker", "openai-codex", "gpt-6.2.1-sol", "max"), id="worker-task-only"),
])
def test_the_sol_history_verifies_only_on_the_reviewer_lane_it_belongs_to(stray, tier):
    _write_record(*_SOL_HISTORIES["active"])
    # Beside a lock the same record keeps valid, so the refusal is the route's.
    assert _verifies(*_REVIEWER, "gpt-6.2.1-sol", "max", tier)

    assert not _verifies(*stray, tier)
    with pytest.raises(ValueError):
        mint_policy_lock(*stray, tier)


_IGNORED_SOL_STEPS = {
    "no-decision-ref": {
        key: value for key, value in _entry(_SOL_NEXT).items() if key != "decision_ref"
    },
    "blank-decision-ref": _entry(_SOL_NEXT, decision_ref="  "),
    "unknown-state": _entry(_SOL_NEXT, state="pending"),
    "role-named": _entry(_SOL_NEXT, profile="raphael-verifier"),
    "effort-named": _entry(_SOL_NEXT, reasoning_effort="max"),
    "nul-in-the-model": _entry(("openai-codex", "gpt-6.2-sol", "gpt-6.2.1-sol\x00")),
    "multibyte-model": _entry(("openai-codex", "gpt-6.2-sol", "gpt-6.2.1-söl")),
    "starts-from-a-version-never-reached": _entry(
        ("openai-codex", "gpt-6.0.9-sol", "gpt-6.2.1-sol")
    ),
}


@pytest.mark.parametrize("case", sorted(_IGNORED_SOL_STEPS))
def test_an_entry_the_record_ignores_gives_the_reviewer_no_sol_version(case):
    entry = _IGNORED_SOL_STEPS[case]
    _write_record(_entry(_SOL), entry, _entry(_SOL_OTHER, decision_ref="decision-3"))

    for tier in _TIERS:
        for effort in ("high", "max"):
            # The record was read: the step beside the ignored one counts.
            assert _verifies(*_REVIEWER, "gpt-6.2.2-sol", effort, tier)
            for model in (entry["to_model"], "gpt-6.2.1-sol"):
                assert not _verifies(*_REVIEWER, model, effort, tier)


@pytest.mark.parametrize("tier", _TIERS)
def test_astra_and_sol_versions_stay_valid_side_by_side_and_only_the_newest_astra_mints(tier):
    before = (*_REVIEWER, "gpt-6.3-astra", "xhigh", tier)
    sealed = mint_policy_lock(*before)

    first, second = _SOL_HISTORIES["active"]
    _write_record(first, _entry(_ASTRA_NEXT, decision_ref="decision-astra"), second)

    assert policy_lock_error(sealed, *before) is None
    models = (
        "gpt-6.1-sol", "gpt-6.2-sol", "gpt-6.2.1-sol", "gpt-6.3-astra", "gpt-6.4-astra",
    )
    routes = [(*_REVIEWER, model, effort, tier) for model in models for effort in _EFFORTS]
    # Each family keeps the efforts its own lane had, and never the other's.
    assert {route[2:4] for route in routes if _verifies(*route)} == {
        *((model, effort) for model in models[:3] for effort in ("high", "max")),
        *((model, "xhigh") for model in models[3:]),
    }
    assert {route[2:4] for route in routes if _mintable(route)} == {("gpt-6.4-astra", "xhigh")}


def test_one_check_of_a_reviewer_lock_reads_the_record_exactly_one_time(monkeypatch):
    """The present route and the Sol history come from the same entries, so an
    Undo that lands during the check cannot give it two states of the record."""
    _write_record(*_SOL_HISTORIES["active"])
    route = (*_REVIEWER, "gpt-6.2.1-sol", "max", "deep")
    lock = _stored_lock(*route)
    file_reads = _count_calls(monkeypatch, "_load_model_updates")

    assert policy_lock_error(lock, *route) is None
    assert len(file_reads) == 1


@pytest.mark.parametrize("history", ["active", "undone"])
def test_a_reviewer_saved_on_an_approved_sol_version_reads_back_and_takes_no_new_work(history):
    profile, provider = _REVIEWER
    model = "gpt-6.2.1-sol"
    _write_record(*_SOL_HISTORIES[history])
    reads = (configured_assignment_for, strict_configured_assignment_for)

    _native_route(profile, provider, model, effort="max")
    receipt = validate_runtime_assignment(profile, provider, model, "max", disable_fallbacks=True)
    for route in (*(read(profile) for read in reads), receipt):
        assert (
            route.profile, route.provider, route.model, route.reasoning_effort, route.recommended,
        ) == (profile, provider, model, "max", False)
    # Readable is not selectable: no new task, and it cannot be saved again.
    for tier in _TIERS:
        with pytest.raises(ValueError):
            resolve_task_assignment(profile, tier)
    with pytest.raises(ValueError):
        validate_assignment(profile, provider, model, "max", disable_fallbacks=True)

    # A risk pin was never the saved route, nor the history of an unpinned run.
    for effort in ("high", "xhigh"):
        _native_route(profile, provider, model, effort=effort)
        for read in reads:
            with pytest.raises(ValueError):
                read(profile)
        with pytest.raises(ValueError):
            validate_runtime_assignment(profile, provider, model, effort, disable_fallbacks=True)


def test_a_sol_version_approved_after_the_switch_opens_nothing_for_the_reviewer():
    """Why the record needs no mark of the switch: a later Sol entry verifies
    for the reviewer too, but nothing can mint, save or start on it."""
    profile, provider = _REVIEWER
    model = "gpt-6.2.1-sol"
    for entry in _SOL_HISTORIES["active"]:
        model_policy.apply_model_update_record(entry)
    # The update is in force for the roles that still run on Sol.
    planner = ("raphael-planner", provider, model, "max", "deep")
    assert policy_lock_error(mint_policy_lock(*planner), *planner) is None

    for tier in _TIERS:
        assert not [
            effort for effort in _EFFORTS
            if _mintable((profile, provider, model, effort, tier))
        ]
        assert task_assignment_for(profile, provider, tier).model == "gpt-6.3-astra"
    for effort in _EFFORTS:
        with pytest.raises(ValueError):
            validate_assignment(profile, provider, model, effort, disable_fallbacks=True)
    _native_route(profile, provider, model)
    for tier in _TIERS:
        with pytest.raises(ValueError):
            resolve_task_assignment(profile, tier)


# ---------------------------------------------------------------------------
# The record's boundary: only a version, inside the same provider
# ---------------------------------------------------------------------------

_OUT_OF_BOUNDS = {
    "forbidden-marker": _entry(("anthropic", "claude-opus-5-5", "claude-opus-fable-6")),
    "forbidden-marker-any-case": _entry(
        ("anthropic", "claude-opus-5-5", "Claude-Opus-6-UltraCode")
    ),
    "unadmitted-provider": _entry(("openrouter", "claude-opus-5-5", "claude-opus-6")),
    "provider-that-never-ran-the-model": _entry(
        ("openai-codex", "claude-opus-5-5", "claude-opus-6")
    ),
    "other-provider-model": _entry(("anthropic", "claude-opus-5-5", "gpt-7-sol")),
    "provider-change": _entry(_OPUS, to_provider="openai-codex"),
    "effort-change": _entry(_OPUS, reasoning_effort="high"),
    "role-named": _entry(_OPUS, profile="raphael-planner"),
    "other-model-not-a-version": _entry(
        ("anthropic", "claude-sonnet-5-5", "claude-opus-6")
    ),
    "variant-not-a-version": _entry(
        ("anthropic", "claude-opus-5-5", "claude-opus-5-5-fast")
    ),
    "unknown-state": _entry(_OPUS, state="pending"),
}


@pytest.mark.parametrize("case", sorted(_OUT_OF_BOUNDS))
def test_out_of_bounds_entry_is_ignored_and_hard_coded_route_stays(case):
    before = _routes()
    entry = _OUT_OF_BOUNDS[case]
    # Recorded active AND rolled back: honoured either way it would move a
    # route or make its to_model verify.
    recorded = [entry]
    if entry["state"] == "active":
        recorded.append(
            {**entry, "decision_ref": "decision-2", "state": "rolled_back"}
        )
    path = _write_record(*recorded, _CONTROL)

    assert _routes() == _with_control_applied(before)
    for (profile, provider, tier), route in before.items():
        stray = (profile, provider, entry["to_model"], route.reasoning_effort, tier)
        assert policy_lock_error(_stored_lock(*stray), *stray) is not None
        with pytest.raises(ValueError):
            mint_policy_lock(*stray)

    # The writer refuses what the reader ignores, and writes nothing.
    prior = path.read_bytes()
    with pytest.raises(ValueError):
        model_policy.apply_model_update_record(entry)
    assert path.read_bytes() == prior


_NO_DECISION = {
    "missing": {
        key: value for key, value in _entry(_OPUS).items() if key != "decision_ref"
    },
    "null": _entry(_OPUS, decision_ref=None),
    "empty": _entry(_OPUS, decision_ref=""),
    "blank": _entry(_OPUS, decision_ref="   "),
    "not-text": _entry(_OPUS, decision_ref=7),
}


@pytest.mark.parametrize("case", sorted(_NO_DECISION))
def test_entry_without_decision_ref_is_ignored(case):
    before = _routes()
    entry = _NO_DECISION[case]
    path = _write_record(entry, _CONTROL)

    assert _routes() == _with_control_applied(before)
    with pytest.raises(ValueError):
        mint_policy_lock("raphael-planner", "anthropic", "claude-opus-6", "max", "routine")

    prior = path.read_bytes()
    with pytest.raises(ValueError):
        model_policy.apply_model_update_record(entry)
    assert path.read_bytes() == prior


# ---------------------------------------------------------------------------
# An unreadable record fails closed
# ---------------------------------------------------------------------------

_UNREADABLE = {
    "not-json": lambda path: path.write_bytes(b"\xff\xfe{ not json"),
    "directory": lambda path: path.mkdir(),
    "unknown-version": lambda path: path.write_text(
        json.dumps({"version": 2, "updates": [_entry(_OPUS)]}), encoding="utf-8"
    ),
    "updates-not-a-list": lambda path: path.write_text(
        json.dumps({"version": 1, "updates": {"0": _entry(_OPUS)}}), encoding="utf-8"
    ),
    "not-an-object": lambda path: path.write_text(
        json.dumps([_entry(_OPUS)]), encoding="utf-8"
    ),
}


@pytest.mark.parametrize("case", sorted(_UNREADABLE))
def test_unreadable_record_fails_closed_and_refuses_writes(case):
    before = _routes()
    path = _write_record(_entry(_OPUS))
    on_update = ("raphael-planner", "anthropic", "claude-opus-6", "max", "routine")
    assert assignment_for("raphael-planner", "anthropic").model == "claude-opus-6"
    lock = mint_policy_lock(*on_update)

    path.unlink()
    _UNREADABLE[case](path)
    unreadable = _snapshot(path)

    # The hard-coded matrix applies, and nothing the record admitted still
    # verifies or mints.
    assert _routes() == before
    assert policy_lock_error(lock, *on_update) is not None
    with pytest.raises(ValueError):
        mint_policy_lock(*on_update)

    # Every write refuses and leaves the record exactly as it is.
    with pytest.raises(EnrollmentUnavailable):
        model_policy.read_model_updates()
    for update in (
        _entry(_SONNET, decision_ref="decision-2"),
        _entry(_OPUS, state="rolled_back"),
    ):
        with pytest.raises(EnrollmentUnavailable):
            model_policy.apply_model_update_record(update)
    assert _snapshot(path) == unreadable


def _assert_the_reviewer_keeps_only_the_sol_locks_named_in_code() -> None:
    for tier in _TIERS:
        for effort in ("high", "max"):
            for model in ("gpt-6.1-sol", "gpt-6.2-sol"):
                assert _verifies(*_REVIEWER, model, effort, tier)
            assert not _verifies(*_REVIEWER, "gpt-6.2.1-sol", effort, tier)


_NO_SOL_STEP = {
    "missing": lambda path: None,
    "empty-file": lambda path: path.write_bytes(b""),
    "no-entries": lambda path: path.write_text(
        json.dumps({"version": 1, "updates": []}), encoding="utf-8"
    ),
    "nul-bytes": lambda path: path.write_bytes(b"\x00" * 16),
    "multibyte-text": lambda path: path.write_text("Prüfung → später ✓", encoding="utf-8"),
    **_UNREADABLE,
}


@pytest.mark.parametrize("case", sorted(_NO_SOL_STEP))
def test_without_a_readable_record_the_reviewer_keeps_only_the_sol_locks_named_in_code(case):
    path = _write_record(*_SOL_HISTORIES["active"])
    assert _verifies(*_REVIEWER, "gpt-6.2.1-sol", "max", "deep")

    path.unlink()
    _NO_SOL_STEP[case](path)

    _assert_the_reviewer_keeps_only_the_sol_locks_named_in_code()


def test_a_record_read_that_raises_leaves_the_reviewer_only_the_sol_locks_named_in_code(
    monkeypatch,
):
    path = _write_record(*_SOL_HISTORIES["active"])
    assert _verifies(*_REVIEWER, "gpt-6.2.1-sol", "max", "deep")
    real_read_text = Path.read_text

    def refuse_the_record(self, *args, **kwargs):
        if self == path:
            raise OSError("the disk refused the read")
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", refuse_the_record)

    _assert_the_reviewer_keeps_only_the_sol_locks_named_in_code()


# ---------------------------------------------------------------------------
# The writer: one Decision, one entry, under the enrollment lock
# ---------------------------------------------------------------------------


def test_writes_hold_the_enrollment_lock_and_restore_puts_back_the_exact_prior_text(
    monkeypatch,
):
    held = []
    real_lock = model_policy._enrollment_registry_lock

    @contextlib.contextmanager
    def _spy():
        with real_lock() as locked:
            held.append(True)
            yield locked

    monkeypatch.setattr(model_policy, "_enrollment_registry_lock", _spy)

    def _locked(write, *args):
        count = len(held)
        result = write(*args)
        assert len(held) > count, "a record write ran outside the enrollment lock"
        return result

    path = _record_path()
    # No record yet: the prior text is None, and restoring it removes the file.
    snapshot = _locked(model_policy.apply_model_update_record, _entry(_OPUS))
    assert snapshot is None and path.is_file()
    _locked(model_policy.restore_model_update_record, snapshot)
    assert not path.exists()

    # An existing record comes back byte for byte.
    prior = json.dumps(
        {"version": 1, "updates": [_entry(_SOL, decision_ref="decision-sol")]},
        indent=4,
    ) + "\n"
    path.write_text(prior, encoding="utf-8")
    snapshot = _locked(model_policy.apply_model_update_record, _entry(_OPUS))
    assert snapshot == prior
    assert [entry["decision_ref"] for entry in model_policy.read_model_updates()] == [
        "decision-sol",
        "decision-1",
    ]
    _locked(model_policy.restore_model_update_record, snapshot)
    assert path.read_bytes() == prior.encode("utf-8")


def test_one_decision_is_one_entry_that_only_moves_from_active_to_rolled_back():
    active = _entry(_OPUS)
    model_policy.apply_model_update_record(active)
    # Re-applying the same Decision changes nothing.
    model_policy.apply_model_update_record(active)
    for refused in (
        # The same Decision cannot be re-pointed at another model.
        _entry(_SONNET),
        # A Decision never recorded as active cannot be rolled back.
        _entry(_SONNET, decision_ref="decision-2", state="rolled_back"),
    ):
        with pytest.raises(ValueError):
            model_policy.apply_model_update_record(refused)

    model_policy.apply_model_update_record({**active, "state": "rolled_back"})
    # Applying it again takes a new Decision.
    with pytest.raises(ValueError):
        model_policy.apply_model_update_record(active)
    assert list(model_policy.read_model_updates()) == [
        {**active, "state": "rolled_back"}
    ]


# ---------------------------------------------------------------------------
# The Models audit names the model
# ---------------------------------------------------------------------------


def _models_request(path: str, method: str = "PUT"):
    return SimpleNamespace(
        method=method,
        url=SimpleNamespace(path=path),
        client=SimpleNamespace(host="127.0.0.1"),
        headers={},
        state=SimpleNamespace(
            token_authenticated=True,
            token_route_template=path,
            token_principal=SimpleNamespace(
                provider="raphael-models-token",
                principal="raphael-models",
                credential_id="cred-1",
            ),
        ),
    )


def _write_native_config(profile: str, text: str) -> Path:
    """Write ``profile``'s real config.yaml, where the real resolver puts its home.

    The config loader caches on (mtime_ns, size), so every rewrite is made
    strictly larger than the file it replaces: no two versions of one file share
    a size, and no read can be answered from a stale cache entry.
    """
    home = get_profile_dir(profile)
    home.mkdir(parents=True, exist_ok=True)
    path = home / "config.yaml"
    if path.is_file():
        shortfall = path.stat().st_size - len(text.encode("utf-8"))
        if shortfall >= 0:
            text += "#" * (shortfall + 1) + "\n"
    path.write_text(text, encoding="utf-8")
    return path


def _native_route(profile: str, provider: str, model: str, *, effort="max", fallbacks=False) -> Path:
    """Configure ``profile`` natively on ``provider``/``model`` at the specified effort."""
    return _write_native_config(
        profile,
        yaml.safe_dump({
            "model": {"provider": provider, "default": model},
            "agent": {"reasoning_effort": effort},
            "fallback_providers": (
                [{"provider": "openrouter", "model": "anthropic/claude-sonnet-4"}]
                if fallbacks
                else []
            ),
        }),
    )


def _audit_info_and_batch(profile: str, provider: str, model: "str | None") -> None:
    """Audit one successful read and one committed route batch for ``profile``."""
    model_policy.audit_models_machine_success(
        _models_request("/api/model/info", method="GET"),
        action="info",
        profile=profile,
        provider=provider,
        model=model,
    )
    model_policy.journal_models_machine_batch_success(
        _models_request("/api/profiles/model-batch"),
        action="assign",
        roles=[(profile, provider)],
        models={profile: model},
    ).commit()


def _audited_models() -> list:
    return [
        (record["profile"], record["model_provider"], record.get("model", "absent"))
        for record in read_audit_records()
        if record.get("source") == "raphael-models"
    ]


def test_models_audit_entry_carries_model():
    # The matching control: each audited role is natively configured on the
    # model the policy admits it, so the audit and the admission agree.
    _native_route("raphael-planner", "anthropic", "claude-opus-5-5")
    model_policy.audit_models_machine_success(
        _models_request("/api/profiles/raphael-planner/model"),
        action="assign",
        profile="raphael-planner",
        provider="anthropic",
        model="claude-opus-5-5",
    )
    _write_record(_entry(_OPUS))
    # The batch put the planner on the new version and left the others alone.
    _native_route("raphael-planner", "anthropic", "claude-opus-6")
    _native_route("raphael-builder", "anthropic", "claude-sonnet-5-5")
    _native_route("raphael-verifier", "openai-codex", "gpt-6.3-astra", effort="xhigh")
    model_policy.journal_models_machine_batch_success(
        _models_request("/api/profiles/model-batch"),
        action="assign",
        roles=[
            ("raphael-planner", "anthropic"),
            ("raphael-builder", "anthropic"),
            ("raphael-verifier", "openai-codex"),
        ],
        models={
            "raphael-planner": "claude-opus-6",
            "raphael-builder": "claude-sonnet-5-5",
            "raphael-verifier": "gpt-6.3-astra",
        },
    ).commit()
    model_policy.audit_models_machine_success(
        _models_request("/api/providers/oauth"),
        action="providers",
        profile="raphael-planner",
        model=None,
    )

    audited = [
        (record["profile"], record["model_provider"], record.get("model", "absent"))
        for record in read_audit_records()
        if record.get("source") == "raphael-models"
    ]
    assert audited == [
        ("raphael-planner", "anthropic", "claude-opus-5-5"),
        ("raphael-planner", "anthropic", "claude-opus-6"),
        ("raphael-builder", "anthropic", "claude-sonnet-5-5"),
        ("raphael-verifier", "openai-codex", "gpt-6.3-astra"),
        ("raphael-planner", None, None),
    ]


# The audit names the model the profile is natively configured with: what the
# read reported, or what the write just put on disk. What the policy admits is
# a different fact, and the record moves only that one.


@pytest.mark.parametrize("fallbacks", [False, True], ids=["no-fallback", "fallback"])
def test_audit_names_the_native_model_while_an_active_entry_admits_the_next(
    fallbacks,
):
    provider, from_model, to_model = _OPUS
    _native_route("default", provider, from_model, fallbacks=fallbacks)
    model_policy.apply_model_update_record(_entry(_OPUS))
    assert assignment_for("default", provider).model == to_model

    _audit_info_and_batch("default", provider, from_model)

    assert _audited_models() == [("default", provider, from_model)] * 2


def test_audit_names_the_native_model_after_its_entry_is_rolled_back():
    provider, from_model, to_model = _OPUS
    active = _entry(_OPUS)
    model_policy.apply_model_update_record(active)
    _native_route("default", provider, to_model)
    model_policy.apply_model_update_record({**active, "state": "rolled_back"})
    assert assignment_for("default", provider).model == from_model

    _audit_info_and_batch("default", provider, to_model)

    assert _audited_models() == [("default", provider, to_model)] * 2


@pytest.mark.parametrize("case", sorted(_UNREADABLE))
def test_audit_names_the_native_model_while_the_record_is_unreadable(case):
    provider, from_model, to_model = _OPUS
    model_policy.apply_model_update_record(_entry(_OPUS))
    _native_route("default", provider, to_model)
    path = _record_path()
    path.unlink()
    _UNREADABLE[case](path)
    with pytest.raises(EnrollmentUnavailable):
        model_policy.read_model_updates()
    assert assignment_for("default", provider).model == from_model

    _audit_info_and_batch("default", provider, to_model)

    assert _audited_models() == [("default", provider, to_model)] * 2


# Native configuration that names no model on the audited provider.
_UNKNOWN_MODEL = {
    "other-provider": lambda profile: _native_route(
        profile, "openai-codex", "gpt-6.1-sol"
    ),
    "empty-model": lambda profile: _write_native_config(
        profile,
        yaml.safe_dump({"model": {"provider": "anthropic"}, "fallback_providers": []}),
    ),
    # Cannot be read: the native reader refuses each of these.
    "model-not-a-mapping": lambda profile: _write_native_config(
        profile, yaml.safe_dump({"model": "claude-opus-5-5"})
    ),
    "missing-profile-home": lambda profile: None,
}


@pytest.mark.parametrize("case", sorted(_UNKNOWN_MODEL))
def test_audit_model_is_unknown_unless_the_native_route_names_one_there(case):
    profile, provider = "raphael-planner", "anthropic"
    _UNKNOWN_MODEL[case](profile)
    # The policy admits a model there all the same; that is not what this
    # profile is configured with, so it is not what the audit names.
    assert assignment_for(profile, provider).model == "claude-opus-5-5"

    _audit_info_and_batch(profile, provider, None)

    assert _audited_models() == [(profile, provider, None)] * 2


# The real callers pass the model they already hold: what the read answered, or
# what the write put on disk. The audit records exactly that and reads nothing
# again to find it.


@pytest.mark.parametrize("profile", [None, "raphael-planner"], ids=["current", "named"])
def test_an_ordinary_read_records_the_exact_model_it_read(profile):
    from hermes_cli import web_server

    provider, from_model, _to_model = _OPUS
    _native_route(profile or "default", provider, from_model)

    answer = web_server.get_model_info(
        _models_request("/api/model/info", method="GET"), profile=profile
    )

    assert answer["model"] == from_model
    assert _audited_models() == [(profile, provider, from_model)]


@pytest.mark.asyncio
async def test_a_single_write_records_the_exact_model_it_wrote():
    from hermes_cli.web_models import ProfileModelUpdate
    from hermes_cli.web_routers import profiles as profile_routes

    role, provider = "raphael-planner", "anthropic"
    admitted = assignment_for(role, provider)
    path = _native_route(role, provider, "claude-sonnet-5-5")

    await profile_routes.update_profile_model_endpoint(
        role,
        ProfileModelUpdate(
            provider=provider,
            model=admitted.model,
            reasoning_effort=admitted.reasoning_effort,
            disable_fallbacks=True,
        ),
        _models_request(f"/api/profiles/{role}/model"),
    )

    written = yaml.safe_load(path.read_text(encoding="utf-8"))["model"]["default"]
    assert written == admitted.model
    assert _audited_models() == [(role, provider, written)]


@pytest.mark.asyncio
async def test_a_batch_of_two_roles_records_the_exact_model_written_for_each_role():
    from hermes_cli.web_models import ProfileModelBatchEntry, ProfileModelBatchUpdate
    from hermes_cli.web_routers import profiles as profile_routes

    provider = "anthropic"
    admitted = {
        role: assignment_for(role, provider)
        for role in ("raphael-planner", "raphael-builder")
    }
    assert admitted["raphael-planner"].model != admitted["raphael-builder"].model
    # Each role starts on the other's model, so both writes are real changes and
    # a model recorded against the wrong role cannot pass.
    paths = {
        "raphael-planner": _native_route(
            "raphael-planner", provider, admitted["raphael-builder"].model
        ),
        "raphael-builder": _native_route(
            "raphael-builder", provider, admitted["raphael-planner"].model
        ),
    }

    await profile_routes.update_profile_model_batch_endpoint(
        ProfileModelBatchUpdate(assignments=[
            ProfileModelBatchEntry(
                profile=role,
                provider=provider,
                model=assignment.model,
                reasoning_effort=assignment.reasoning_effort,
            )
            for role, assignment in admitted.items()
        ]),
        _models_request("/api/profiles/model-batch", method="POST"),
    )

    written = {
        role: yaml.safe_load(path.read_text(encoding="utf-8"))["model"]["default"]
        for role, path in paths.items()
    }
    assert written == {role: assignment.model for role, assignment in admitted.items()}
    assert sorted(_audited_models()) == sorted(
        (role, provider, model) for role, model in written.items()
    )


def test_a_read_records_its_own_snapshot_when_the_config_changes_before_its_audit(
    monkeypatch,
):
    from hermes_cli import web_server

    profile = "raphael-planner"
    provider, from_model, to_model = _OPUS
    path = _native_route(profile, provider, from_model)
    read = web_server.load_config

    def _read_then_changed():
        snapshot = read()
        # Another writer lands after this read and before its audit.
        _native_route(profile, provider, to_model)
        return snapshot

    monkeypatch.setattr(web_server, "load_config", _read_then_changed)

    answer = web_server.get_model_info(
        _models_request("/api/model/info", method="GET"), profile=profile
    )

    assert answer["model"] == from_model
    assert yaml.safe_load(path.read_text(encoding="utf-8"))["model"]["default"] == to_model
    assert _audited_models() == [(profile, provider, from_model)]


# ---------------------------------------------------------------------------
# A dispatched worker reads the ROOT record
# ---------------------------------------------------------------------------


def test_worker_environment_reads_the_record_under_the_root_home(monkeypatch):
    from hermes_cli.kanban_db import kanban_db_path

    root = get_default_hermes_root()
    board = "raphael-models"
    worker = "raphael-builder"
    _write_record(_entry(_SONNET))
    profile_home = root / "profiles" / worker
    # A record under the profile home is not the policy's and is never read.
    decoy = profile_home / "raphael" / "model_policy_updates.json"
    decoy.parent.mkdir(parents=True)
    decoy.write_text(
        json.dumps({
            "version": 1,
            "updates": [_entry(
                ("anthropic", "claude-sonnet-5-5", "claude-sonnet-7"),
                decision_ref="decision-decoy",
            )],
        }),
        encoding="utf-8",
    )

    # Exactly what the dispatcher injects into a worker it spawns.
    monkeypatch.setenv("HERMES_KANBAN_DB", str(kanban_db_path(board=board)))
    monkeypatch.setenv("HERMES_KANBAN_BOARD", board)
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_worker_1")
    monkeypatch.setenv("HERMES_HOME", str(profile_home))

    assert get_default_hermes_root() == root
    assert assignment_for(worker, "anthropic").model == "claude-sonnet-6"
    assert task_assignment_for(worker, "anthropic", "routine").model == "claude-sonnet-6"
    route = (worker, "anthropic", "claude-sonnet-6", "max", "routine")
    assert policy_lock_error(mint_policy_lock(*route), *route) is None
    assert [entry["decision_ref"] for entry in model_policy.read_model_updates()] == [
        "decision-1"
    ]
