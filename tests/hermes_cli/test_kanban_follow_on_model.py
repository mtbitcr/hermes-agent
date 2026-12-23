"""A follow-on card starts on the present model of its role and tier when an owner-approved update has replaced the
model it would copy.

``_continuation`` makes the one follow-on card of each return: from a review, from a failed check and from a moved main
branch. Refused a lock on the route it copies, it asks the policy whether the update record moved exactly this role,
provider and tier off that model, and if so locks the model they run now. Real boards and git, built as the existing
tests of each return build them; the direct scenes call ``_continuation`` itself. Every model comes from the policy
module, so a later update of its table changes nothing here."""

from __future__ import annotations

import contextlib
import json
import re
import sqlite3
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli.kanban_risk_tier import PINNED_EFFORTS
from plugins.dashboard_auth.raphael_workspace import model_policy
from tests.hermes_cli.test_kanban_delivery import board  # noqa: F401  (board is a fixture)
from tests.hermes_cli.test_kanban_delivery_admission import _admission
from tests.hermes_cli.test_kanban_delivery_auto_merge import armed  # noqa: F401  (armed is a fixture)
from tests.hermes_cli.test_kanban_delivery_exact_base_arm import _setting, exact  # noqa: F401  (exact is a fixture)
from tests.hermes_cli.test_kanban_delivery_github import REPO
from tests.hermes_cli.test_kanban_delivery_publish_step import _approved, _tick
from tests.hermes_cli.test_kanban_delivery_red_check import UNLISTED, red  # noqa: F401  (red is a fixture)
from tests.hermes_cli.test_kanban_delivery_review_cards import _raw, world  # noqa: F401  (world is a fixture)
from tests.hermes_cli.test_kanban_delivery_review_return import (
    BUILDER, CONTINUED, _changes_requested, _governed, _held, _ran, _ready, _registered, _reviewed,
)
from tests.hermes_cli.test_kanban_delivery_update import _approved_head, _main_moves
from tests.hermes_cli.test_kanban_follow_on_added_files import _call, _direct

TIERS = ("deep", "routine")
STOPPED = ("This work is paused because its approved model route cannot be confirmed. It needs to be approved again "
           "before it can run.")
# The fixture that builds the scene of each return in its existing tests.
WAYS = {"review": "armed", "failed_check": "red", "moved_main": "exact"}
# Each path from a moved main to the card: what main changed, a file beside H's or H's own file as H has it; whether H
# was published by then; and the branch of the card, an update card's or the one back to the builder's.
MOVED = {
    "update_card": ("src/impl/other.py", "other = 1\n", True, "delivery-update/"),
    "back_to_the_builder": ("src/impl/feature.py", "ok = True\n", True, "delivery-return/"),
    "update_card_before_publication": ("src/impl/other.py", "other = 1\n", False, "delivery-update/"),
    "back_to_the_builder_before_publication": ("src/impl/feature.py", "ok = True\n", False, "delivery-return/"),
}


def _next(model):
    """The version an update moves ``model`` to: its last number alone changes, far enough to meet no other model."""
    return re.sub(r"\d+(?=\D*$)", lambda last: str(int(last[0]) + 100), model)


def _entry(old, **fields):
    """The record's entry of the one Decision that replaces ``old``, as the kernel stores it."""
    return {"provider": "anthropic", "from_model": old, "to_model": _next(old), "decision_ref": f"decision-{old}",
            "approved_at": "2026-12-21T22:00:00Z", "state": "active", **fields}


def _decision(old, state="active"):
    """The owner's Decision that replaces ``old``, or its undo, through the record's own writer; the new model."""
    model_policy.apply_model_update_record(_entry(old, state=state))
    return _next(old)


def _present(tier="deep"):
    return model_policy.task_assignment_for(BUILDER, "anthropic", tier).model


def _sealed(tid, tier="deep"):
    """The source card sealed on its builder's present model (_governed), at the pinned effort that is not its route's
    own, so that an effort which moved with the model would show. Returns the model and that effort."""
    model, _ = _governed(kb, tid, tier)
    own = model_policy.task_assignment_for(BUILDER, "anthropic", tier).reasoning_effort
    effort = next(pinned for pinned in PINNED_EFFORTS if pinned != own)
    _raw(kb.kanban_db_path(), "UPDATE tasks SET reasoning_effort = ?, model_policy_lock = ? WHERE id = ?", effort,
         kb.mint_policy_lock(BUILDER, "anthropic", model, effort, tier), tid)
    return model, effort


def _source(request, way, path="update_card"):
    """A source card whose head H comes back by ``way`` in the next pass, as the existing tests of that return build
    it; for a moved main, by ``path``."""
    scene = request.getfixturevalue(WAYS[way])
    _, root, repo, gh = scene
    if way == "review":
        return _changes_requested(scene)[0]
    if way == "failed_check":
        tid, _ = _ready(scene)
        gh["tests"] = [UNLISTED]
        return tid
    file, text, published, _ = MOVED[path]
    if published:
        tid, _, _ = _approved_head(scene)
        _setting(root, "true")
    else:  # H is approved for publication, and main moves before the pass that would publish it
        tid, _ = _approved(kb, repo)
        _raw(kb.kanban_db_path(), "UPDATE tasks SET risk_tier = 2 WHERE id = ?", tid)
        _registered(kb.kanban_db_path(), tid, repo)
        _admission(root, REPO)
    _main_moves(scene, file, text)
    return tid


def _go(tid):
    """One pass of the delivery step; the one follow-on card of ``tid``, as the row of its table."""
    _tick(kb)
    [card] = _raw(kb.kanban_db_path(), CONTINUED, tid)
    return card


def _made(scene):
    """The one follow-on card a direct call makes, and the reason the call returns for stopping it."""
    made = _call(scene)
    [card] = _raw(scene.db, CONTINUED, scene.tid)
    assert made["rework"] == card["id"]
    return card, made.get("parked")


def _payloads(card, kind):
    return [json.loads(row["payload"]) for row in _raw(
        kb.kanban_db_path(), "SELECT payload FROM task_events WHERE task_id = ? AND kind = ? ORDER BY id", card, kind)]


def _takes(tid, card, old, present, effort, tier="deep"):
    """The follow-on ``card`` of ``tid`` is ready for its builder on ``present``, at the source's tier and ``effort``,
    with the lock of just that route, which the kernel accepts. A model other than ``old`` is recorded once, on the
    new card alone."""
    route = [BUILDER, "anthropic", present, effort, tier]
    assert [card[key] for key in (
        "assignee", "provider_override", "model_override", "reasoning_effort", "execution_tier")] == route
    assert (card["status"], card["model_policy_lock"]) == ("ready", kb.mint_policy_lock(*route))
    with kb.connect_closing() as conn:
        assert kb.route_authority_error(conn, card["id"]) is None
    changed = [{"from": old, "to": present, "source": "approved_model_update"}] if present != old else []
    assert [_payloads(task, "model_route_repinned") for task in (card["id"], tid)] == [changed, []]


def _refusal(model, effort, tier="deep"):
    return (f"policy-locked route {model!r}/{effort!r} is not the admitted route for "
            f"{BUILDER!r}/'anthropic'/{tier!r}")


def _stops(tid, card, refusal):
    """The follow-on ``card`` of ``tid`` is made and stopped as before this change: with the kernel's message, on the
    route as stored, for ``refusal``, and with its release refused (_held), which writes the message once more."""
    assert [payload["reason"] for payload in _payloads(card["id"], "blocked")] == [STOPPED]
    assert _payloads(card["id"], "model_route_repinned") == []
    _held(kb, tid, card, {"rework": card["id"], "parked": refusal}, "")


# ---------------------------------------------------------------------------
# The three returns
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tier", TIERS)
def test_a_review_return_takes_the_present_model(request, tier):
    tid = _source(request, "review")
    old, effort = _sealed(tid, tier)
    new = _decision(old)

    card = _go(tid)

    _takes(tid, card, old, new, effort, tier)


@pytest.mark.parametrize("tier", TIERS)
def test_a_failed_check_takes_the_present_model(request, tier):
    tid = _source(request, "failed_check")
    old, effort = _sealed(tid, tier)
    new = _decision(old)

    card = _go(tid)

    _takes(tid, card, old, new, effort, tier)


@pytest.mark.parametrize("tier", TIERS)
@pytest.mark.parametrize("path", list(MOVED))
def test_a_moved_main_branch_takes_the_present_model(request, path, tier):
    tid = _source(request, "moved_main", path)
    old, effort = _sealed(tid, tier)
    new = _decision(old)

    card = _go(tid)

    _takes(tid, card, old, new, effort, tier)
    _, _, published, branch = MOVED[path]
    assert card["branch_name"].startswith(branch)
    assert [row["number"] is not None for row in _raw(
        kb.kanban_db_path(), "SELECT pull_request_number AS number FROM kanban_deliveries WHERE source_task_id = ?",
        tid)] == [published]


@pytest.mark.parametrize("way", list(WAYS))
def test_a_never_approved_model_still_stops_the_card(request, way):
    """A version of the model that nobody approved, although the record holds an update of this very role and tier."""
    tid = _source(request, way)
    old, effort = _sealed(tid)
    never = _next(_decision(old))
    _raw(kb.kanban_db_path(), "UPDATE tasks SET model_override = ? WHERE id = ?", never, tid)

    card = _go(tid)

    _stops(tid, card, _refusal(never, effort))


@pytest.mark.parametrize("tier", TIERS)
def test_a_model_replaced_for_the_other_tier_only_stops_the_card(board, tier):
    scene = _direct(board)
    present, effort = _sealed(scene.tid, tier)
    other = _present(next(name for name in TIERS if name != tier))
    if other == present:
        pytest.skip("both tiers run one model now")
    _decision(other)
    _raw(scene.db, "UPDATE tasks SET model_override = ? WHERE id = ?", other, scene.tid)

    card, parked = _made(scene)

    assert parked == _refusal(other, effort, tier)
    _stops(scene.tid, card, parked)


def test_a_model_that_only_the_policy_table_replaced_stops_the_card(board):
    """Its replacement came with a change of the code, not with an update of the owner that the record would show."""
    scene = _direct(board)
    present, effort = _sealed(scene.tid)
    replaced = {model for model, _ in model_policy._SUPERSEDED_ROUTES.get((BUILDER, "anthropic", "deep"), ())}
    old = next(iter(sorted(replaced - {present})), None)
    if old is None:
        pytest.skip("the table has replaced no model of this route")
    _decision(present)
    _raw(scene.db, "UPDATE tasks SET model_override = ? WHERE id = ?", old, scene.tid)

    card, parked = _made(scene)

    assert parked == _refusal(old, effort)
    _stops(scene.tid, card, parked)


# What happened before the return: the source card's "run" on the model of that moment, an "update" of the present
# model, and the "undo" of the last update.
HISTORIES = {
    "two_updates_after_the_run": ("run", "update", "update"),
    "two_updates_around_the_run": ("update", "run", "update"),
    "undone_after_a_run_on_the_new_model": ("update", "run", "undo"),
    "undone_after_a_run_on_the_earlier_model": ("run", "update", "undo"),
    "the_second_of_two_undone_after_a_run_on_it": ("update", "update", "run", "undo"),
    "the_second_of_two_undone_after_a_run_on_the_first_model": ("run", "update", "update", "undo"),
}


@pytest.mark.parametrize("history", list(HISTORIES))
def test_two_updates_and_undone_updates_give_the_present_model(board, history):
    scene, models = _direct(board), [_present()]
    for step in HISTORIES[history]:
        if step == "run":
            old, effort = _sealed(scene.tid)
        elif step == "update":
            models.append(_decision(models[-1]))
        else:
            models.pop()
            _decision(models[-1], state="rolled_back")

    card, parked = _made(scene)

    assert parked is None
    _takes(scene.tid, card, old, models[-1], effort)


# ---------------------------------------------------------------------------
# No proof, and the other forms of the source route
# ---------------------------------------------------------------------------


def _read_raises(path, monkeypatch):
    """Every read of the record fails after the file was found; a mode would not stop root."""
    read = Path.read_text

    def failing(self, *args, **options):
        if self == path:
            raise PermissionError(13, "denied", str(self))
        return read(self, *args, **options)

    monkeypatch.setattr(Path, "read_text", failing)


_INCOMPLETE = "policy-locked route is incomplete (assignee={}, provider={}, model={}, reasoning_effort={})"
_TASK = "UPDATE tasks SET {} WHERE id = ?"
# The part of the source route that is missing or not admitted, and the refusal, which names the model as stored.
ROUTES = {
    "role_missing": (
        "UPDATE task_events SET payload = json_remove(payload, '$.implementer') WHERE task_id = ? "
        "AND kind = 'review_requested'", _INCOMPLETE.format("None", "'anthropic'", "{old!r}", "{effort!r}")),
    "provider_missing": (
        _TASK.format("provider_override = NULL"),
        _INCOMPLETE.format("{builder!r}", "None", "{old!r}", "{effort!r}")),
    "model_missing": (
        _TASK.format("model_override = NULL"),
        _INCOMPLETE.format("{builder!r}", "'anthropic'", "None", "{effort!r}")),
    "effort_missing": (
        _TASK.format("reasoning_effort = NULL"),
        _INCOMPLETE.format("{builder!r}", "'anthropic'", "{old!r}", "None")),
    "effort_not_admitted": (
        _TASK.format("reasoning_effort = 'low'"),
        "policy-locked route {old!r}/'low' is not the admitted route for {builder!r}/'anthropic'/'deep'"),
    "tier_missing": (
        _TASK.format("execution_tier = NULL"),
        "policy-locked route names no admitted authority for {builder!r}/'anthropic'/None"),
}
RECORDS = {
    "record_missing": lambda path, monkeypatch: path.unlink(),
    "record_unreadable": lambda path, monkeypatch: path.write_bytes(b"\xff\xfe{ not json"),
    "record_read_raises": _read_raises,
}


@pytest.mark.parametrize("gone", [*ROUTES, *RECORDS])
def test_without_proof_the_card_stops(board, monkeypatch, gone):
    """The source card ran between two updates. So without the record its model is not the one of the policy's own table
    either, and nothing shows that the owner replaced it."""
    scene = _direct(board)
    _decision(_present())
    old, effort = _sealed(scene.tid)
    _decision(old)
    if gone in ROUTES:
        change, refusal = ROUTES[gone]
        _raw(scene.db, change, scene.tid)
        refusal = refusal.format(builder=BUILDER, old=old, effort=effort)
    else:
        RECORDS[gone](model_policy._model_updates_path(), monkeypatch)
        refusal = _refusal(old, effort)

    card, parked = _made(scene)

    assert parked == refusal
    _stops(scene.tid, card, refusal)


def test_a_present_model_is_locked_without_a_question_about_updates(board, monkeypatch):
    scene = _direct(board)
    _decision(_present())
    model, effort = _sealed(scene.tid)
    monkeypatch.setattr(model_policy, "model_after_approved_updates", lambda *route: pytest.fail("asked"))

    card, parked = _made(scene)

    assert parked is None
    _takes(scene.tid, card, model, model, effort)


def test_a_manual_source_card_keeps_its_model_as_before(board):
    """The policy does not govern a card with no tier and no lock: its model stays what its maker chose."""
    scene = _direct(board)
    old, effort = _sealed(scene.tid)
    _raw(scene.db, "UPDATE tasks SET execution_tier = NULL, model_policy_lock = NULL WHERE id = ?", scene.tid)
    _decision(old)

    card, parked = _made(scene)

    assert (card["status"], parked, card["model_override"], card["model_policy_lock"]) == ("ready", None, old, None)
    assert _payloads(card["id"], "model_route_repinned") == []


# ---------------------------------------------------------------------------
# The order of the update and the card
# ---------------------------------------------------------------------------


def _meanwhile(monkeypatch, before=lambda: None, after=lambda: None):
    """Another writer of the record while one card is made: ``before`` or ``after`` the read between the two locks."""
    read = model_policy.model_after_approved_updates

    def between(*route):
        before()
        present = read(*route)
        after()
        return present

    monkeypatch.setattr(model_policy, "model_after_approved_updates", between)


def test_an_update_recorded_before_the_card_is_made_gives_the_present_model(request):
    """As it was reported: the builder ran on the model, its card review left the reviewer's route on the source card,
    the update replaced the model, and then main moved. The model comes from the receipt of the builder's run."""
    tid = _source(request, "moved_main")
    old = _reviewed(kb, tid, "deep")
    _ran(kb.kanban_db_path(), tid, BUILDER, 100, "anthropic", old, "high")
    new = _decision(old)

    card = _go(tid)

    _takes(tid, card, old, new, "high")


def test_an_update_recorded_after_the_card_is_made_leaves_it_able_to_start(request, armed):
    tid = _source(request, "review")
    old, effort = _sealed(tid)
    card = _go(tid)
    _takes(tid, card, old, old, effort)

    _decision(old)
    (armed[1] / "profiles" / BUILDER).mkdir(parents=True)
    started = _go(tid)

    kept = ("id", "assignee", "provider_override", "model_override", "reasoning_effort", "execution_tier",
            "model_policy_lock")
    assert (started["status"], [started[key] for key in kept]) == ("running", [card[key] for key in kept])
    with kb.connect_closing() as conn:
        assert kb.route_authority_error(conn, card["id"]) is None
    assert _payloads(card["id"], "model_route_repinned") == []


def test_another_update_between_the_read_and_the_second_lock_stops_the_card(board, monkeypatch):
    scene = _direct(board)
    old, effort = _sealed(scene.tid)
    new = _decision(old)
    _meanwhile(monkeypatch, after=lambda: _decision(new))

    card, parked = _made(scene)

    assert parked == _refusal(old, effort)
    _stops(scene.tid, card, parked)


@pytest.mark.parametrize("change", ["undone_before_the_read", "undone_after_the_read", "missing_after_the_read"])
def test_any_other_change_of_the_record_between_the_two_locks_stops_the_card(board, monkeypatch, change):
    """The model as stored is the present one again after each of these, so the release of the stopped card finds its
    route approved."""
    scene = _direct(board)
    old, effort = _sealed(scene.tid)
    _decision(old)
    if change == "missing_after_the_read":
        _meanwhile(monkeypatch, after=lambda: model_policy._model_updates_path().unlink())
    else:
        when = change.removeprefix("undone_").removesuffix("_the_read")
        _meanwhile(monkeypatch, **{when: lambda: _decision(old, state="rolled_back")})

    card, parked = _made(scene)

    assert (card["status"], card["block_kind"], card["model_override"], card["model_policy_lock"], parked) == (
        "blocked", "needs_input", old, None, _refusal(old, effort))
    assert [payload["reason"] for payload in _payloads(card["id"], "blocked")] == [STOPPED]
    with kb.connect_closing() as conn:
        assert kb.unblock_task(conn, card["id"]) is True
    [released] = _raw(scene.db, CONTINUED, scene.tid)
    _takes(scene.tid, released, old, old, effort)


# ---------------------------------------------------------------------------
# What stays as it is
# ---------------------------------------------------------------------------


def test_a_card_that_already_stopped_stays_as_it_is(board, monkeypatch):
    """A follow-on card that the code before this change stopped on the replaced model: the next pass for the same
    head finds that card and moves nothing."""
    scene = _direct(board)
    old, effort = _sealed(scene.tid)
    _decision(old)
    with monkeypatch.context() as earlier:
        earlier.setattr(model_policy, "model_after_approved_updates", lambda *route: None)
        stopped, _ = _made(scene)
    _stops(scene.tid, stopped, _refusal(old, effort))

    assert _made(scene) == (stopped, None)


def test_the_source_card_and_the_update_record_stay_as_they_are(board):
    scene = _direct(board)
    old, effort = _sealed(scene.tid)
    new = _decision(old)
    folder = model_policy._model_updates_path().parent

    def stored():
        return (_raw(scene.db, "SELECT * FROM tasks WHERE id = ?", scene.tid),
                {path.name: path.read_bytes() for path in folder.iterdir()})

    before = stored()

    card, _ = _made(scene)

    _takes(scene.tid, card, old, new, effort)
    assert stored() == before


def test_a_change_that_cannot_be_recorded_makes_no_card(board):
    """The event's row fails after the card's own rows were written: nothing stays, and the next pass makes the card."""
    scene = _direct(board)
    old, effort = _sealed(scene.tid)
    new = _decision(old)

    def failing(conn):
        conn.execute("CREATE TEMP TRIGGER repin_fails BEFORE INSERT ON main.task_events "
                     "WHEN NEW.kind = 'model_route_repinned' BEGIN SELECT RAISE(ABORT, 'disk full'); END")

    def stored():
        return [_raw(scene.db, f"SELECT * FROM {table} ORDER BY rowid")
                for table in ("tasks", "task_events", "task_links")]

    before = stored()

    with pytest.raises(sqlite3.Error, match="disk full"):
        _call(scene, setup=failing)

    assert stored() == before
    card, _ = _made(scene)
    _takes(scene.tid, card, old, new, effort)


# ---------------------------------------------------------------------------
# What the record proves
# ---------------------------------------------------------------------------


def _stored(*entries):
    """The record's file as an earlier version of the kernel left it, written past the writer's own checks."""
    path = model_policy._model_updates_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"version": 1, "updates": list(entries)}), encoding="utf-8")
    return path


def test_an_update_is_proof_for_its_exact_role_provider_and_tier_only():
    """A Decision replaces every model the policy gives out now. For each role, provider and tier that proves the move
    off the one model they ran: not off other work's model, nor off one that only the policy's own table replaced, nor
    on a task-only route, which no update moves."""
    routes = {}
    for role in model_policy.admitted_profile_ids():
        for provider in model_policy.admitted_provider_ids():
            for tier in TIERS:
                with contextlib.suppress(ValueError):  # a route the policy does not admit
                    routes[role, provider, tier] = model_policy.task_assignment_for(role, provider, tier).model
    present = {(provider, model) for (_, provider, _), model in routes.items()}
    earlier = {model for replaced in model_policy._SUPERSEDED_ROUTES.values() for model, _ in replaced}
    _stored(*[_entry(model, provider=provider) for provider, model in sorted(present)])

    for route, ran in routes.items():
        role, provider, tier = route
        for model in earlier.union(model for _, model in present):
            moved = _next(ran) if model == ran and route not in model_policy._TASK_ONLY_ROUTES else None
            assert model_policy.model_after_approved_updates(role, provider, model, tier) == moved, (route, model)


# What could stand in the place of an argument's right value.
ODD = {"negative": lambda right: -1, "zero": lambda right: 0, "empty": lambda right: "", "blank": lambda right: " \t\n",
       "missing": lambda right: None, "multibyte": lambda right: f"{right}é", "nul": lambda right: f"{right}\0"}


@pytest.mark.parametrize("odd", list(ODD))
def test_an_argument_that_names_no_replaced_route_gives_none(odd):
    """Beside the same arguments as they are, and spaced as the lock accepts them, which give the present model."""
    present = model_policy.model_after_approved_updates
    route = {"assignee": BUILDER, "provider": "anthropic", "model": _present(), "execution_tier": "deep"}
    new = _decision(route["model"])

    assert present(**route) == present(**{name: f" {right}\n" for name, right in route.items()}) == new
    for name, right in route.items():
        assert present(**{**route, name: ODD[odd](right)}) is None, name


ENTRIES = {
    "as_an_earlier_version_stored_it": ({}, True),
    "approved_at_zero": ({"approved_at": 0}, True),
    "approved_at_a_negative_time": ({"approved_at": -1}, False),
    "reference_multibyte": ({"decision_ref": "Entscheid für 模型"}, True),
    "reference_with_a_nul": ({"decision_ref": "decision\0one"}, True),
    "reference_empty": ({"decision_ref": ""}, False),
    "reference_missing": ({"decision_ref": None}, False),
    "state_unknown": ({"state": "paused"}, False),
    "another_provider": ({"provider": "openai-codex"}, False),
}


@pytest.mark.parametrize("case", list(ENTRIES))
def test_only_an_entry_the_policy_applies_is_proof(case):
    fields, proven = ENTRIES[case]
    old = _present()
    _stored(_entry(old, **fields))

    assert model_policy.model_after_approved_updates(BUILDER, "anthropic", old, "deep") == (
        _next(old) if proven else None)


def _rewritten(path, **fields):
    path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), **fields}), encoding="utf-8")


# What else can be found at the record's path, made from the record of the update.
FILES = {
    "empty": lambda path: path.write_bytes(b""),
    "with_a_nul": lambda path: path.write_bytes(path.read_bytes() + b"\0"),
    "torn": lambda path: path.write_bytes(path.read_bytes()[:-3]),
    "a_folder": lambda path: (path.unlink(), path.mkdir()),
    "of_version_zero": lambda path: _rewritten(path, version=0),
    "of_a_negative_version": lambda path: _rewritten(path, version=-1),
    "of_a_later_version": lambda path: _rewritten(path, version=2),
    "with_no_list": lambda path: _rewritten(path, updates=None),
    "with_no_updates": lambda path: _rewritten(path, updates=[]),
}


@pytest.mark.parametrize("case", list(FILES))
def test_a_file_that_is_no_record_of_the_update_is_no_proof(case):
    old = _present()
    FILES[case](_stored(_entry(old)))

    assert model_policy.model_after_approved_updates(BUILDER, "anthropic", old, "deep") is None
