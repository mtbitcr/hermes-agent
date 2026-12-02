"""Plan an accepted suggestion in the daily review, and link its card at the owner's plan commit."""

import contextlib
import json
import os
import re
import sqlite3
import subprocess
import threading
import time
from datetime import datetime, timezone

import pytest
import yaml

from hermes_cli import kanban_db, owner_model_updates as updates, owner_project_review as review, owner_workspace, projects_db
from hermes_cli import owner_project_review_record as record, owner_project_summary_events as events
from hermes_cli.kanban_recommendation_closure import delivery_after_undo
from hermes_cli.owner_project_review_refusal import refusal_sentences
from tests.hermes_cli.test_owner_project_review_plans import _approved_plan
from tests.hermes_cli.test_owner_project_review_record import (  # noqa: F401
    _decide, _model_update_subject, _suggestion, _written_at, root,
)
from tests.hermes_cli.test_owner_workspace import (  # noqa: F401
    _auto_approve, _bootstrap_board, _commit_project_plan, _with_approver, ctx,
)
from tools import approval

NOW = int(datetime(2026, 11, 10, 7, tzinfo=timezone.utc).timestamp())
ROOM = "Reserve a meeting room"
HALL = "Book the conference hall"
HINT = f"Ask Raphael in the Project chat to add {HALL} for your accepted suggestion {ROOM}."
# A title equivalent to the accepted suggestion's label under the content-link rule of the closures.
SAME = "Reserve the meeting room"
# One more add title of the same work as HALL, and a title with five words of its own for the two-pair case.
SAME_HALL = "Book a conference hall"
HALL_WORDS = "Book conference hall seating visitors"
# The labels of update_world's two suggestions of the model update kind.
UPDATE = "Try the new planner model"
POLICY = "Keep the planner on one model"
# A worker profile that a reviewed plan names as an assignee while it exists, and that the tests rename afterwards.
WORKER = "raphael-builder"


def _project_board(project):
    return kanban_db.connect_closing(kanban_db.kanban_db_path(board=project.board_slug), board=project.board_slug)


def _summary_board():
    return kanban_db.connect_closing(kanban_db.kanban_db_path(board="project-summaries"), board="project-summaries")


@pytest.fixture
def world(root, ctx):
    """One Project with its first daily review open: an accepted suggestion with no card, an accepted one whose
    made-from card is done, a rejected one, and a plan-made card with a newer owner comment."""
    return _world(root, ctx)


@pytest.fixture
def update_world(root, ctx):
    """The world above with two more accepted suggestions with no card: the practice model update of 2026-11-19, which
    the owner's Update settles, and one of the same kind whose subject is no model update."""
    return _world(root, ctx, _model_policy)


def _model_policy(board, project):
    # Each is accepted by the owner's decision, the step the Update takes before it applies a model update. Of the
    # two subjects, parse_subject reads only the first as a model update.
    update = _suggestion(board, project, UPDATE, _model_update_subject(), kind=updates._KIND)
    policy = _suggestion(board, project, POLICY, "planner-route", kind=updates._KIND)
    assert updates.parse_subject(updates._KIND, "planner-route") is None
    _decide(board, update, "accepted", "Try the new model on the planner.")
    _decide(board, policy, "accepted", "The planner needs one model.")
    return {"update": update, "policy": policy}


@pytest.fixture
def closure_world(root, ctx):
    """The world above with the owner_review.closure setting on: the made-from card of "Arrange the catering" is a done
    task of the frozen input, so the suggestion and that card are an eligible pair."""
    return _world(root, ctx, closure=True)


def _world(root, ctx, more=None, *, closure=False, link_delivered=True):
    with _written_at(NOW - 86400):
        setup = _bootstrap_board(ctx)
        [booked] = _approved_plan(ctx, setup)["created_task_ids"]
    with projects_db.connect_closing(root / "projects.db") as registry:
        project = projects_db.get_project(registry, setup["project_id"])
    with _written_at(NOW - 86400), _project_board(project) as board:
        kanban_db.add_comment(board, booked, "default", "The venue needs confirmation.")
        accepted = _suggestion(board, project, ROOM, "meeting-room")
        linked = _suggestion(board, project, "Arrange the catering", "catering")
        rejected = _suggestion(board, project, "Hire a string quartet", "music")
        _decide(board, accepted, "accepted", "The visit needs a room.")
        _decide(board, linked, "accepted", "The guests need lunch.")
        _decide(board, rejected, "rejected", "The visit is short.")
        card = kanban_db.create_task(board, title="Order lunch for the guests", project_id=project.id,
                                     made_from_recommendation=linked)
        if link_delivered:
            assert kanban_db.complete_task(board, card, summary="Lunch is ordered.")
        target = {"task_id": booked, "expected_status": kanban_db.get_task(board, booked).status,
                  "expected_revision": kanban_db.task_event_revision(board, booked)}
        extra = more(board, project) if more else {}
    config = {"owner_review": {"enabled": True, "allowlist": [project.id], "closure": closure}}
    (root / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    assert review.review_tick(NOW) == 1
    with projects_db.connect_closing(root / "projects.db") as registry:
        review_task = registry.execute(
            "SELECT open_task_id FROM project_review_state WHERE project_id=?", (project.id,),
        ).fetchone()[0]
    return {"root": root, "project": project, "review_task": review_task, "booked": booked, "target": target,
            "card": card, "accepted": accepted, "linked": linked, "rejected": rejected, **extra}


def _add(title):
    return {"action": "add", "reason": "The owner accepted the suggestion.", "title": title,
            "body": f"{title} for the visit.", "assignee": "default", "execution_tier": "routine", "risk_tier": 0,
            "existing_parents": [], "new_parents": []}


def _plan(*changes):
    return {"request_title": "Plan the meeting room", "summary": "Book a conference hall for the visit.",
            "specification": "Add one card that books a conference hall.",
            "current_milestone": "Prepare the first visit.", "owner_visible_result": "The visit has a conference hall.",
            "later_milestones": [], "changes": list(changes) or [_add(HALL)]}


def _result(world, *, plan=None, pairs=None, classes=None, closures=()):
    """A review result: every suggestion is answered unless ``classes`` names its class and evidence."""
    claims = {tid: ("answered", [f"suggestions:{tid}"]) for tid in (world["accepted"], world["linked"], world["rejected"])}
    claims.update(classes or {})
    value = {
        "summary": {"outcome": "The meeting room suggestion is accepted.", "next_action": f"{HALL}.",
                    "owner_decision": None},
        "brief": {"headline": "The meeting room has no card yet.", "what_changed": f"{ROOM} is accepted and has no card.",
                  "next_step": f"{HALL}.", "needs_you": None},
        "classification": [{"item": tid, "class": name, "evidence": evidence} for tid, (name, evidence) in claims.items()],
        "proposed_closures": list(closures),
    }
    if plan is not None:
        value["plan_proposal"] = plan
    if pairs is not None:
        value["plan_suggestions"] = pairs
    return value


def _complete(world, value):
    with _summary_board() as board:
        assert kanban_db.claim_task(board, world["review_task"]) is not None
        assert kanban_db.complete_task(board, world["review_task"], summary="Reviewed the visit.",
                                       metadata={"project_review": value})


def _rewrite(world, value):
    """The completed run's result, replaced in place: the next judgement of the same frozen input."""
    with _summary_board() as board:
        run = kanban_db.latest_run(board, world["review_task"])
        with kanban_db.write_txn(board):
            board.execute("UPDATE task_runs SET metadata=? WHERE id=?", (json.dumps({"project_review": value}), run.id))


def _parse(world):
    with _summary_board() as board:
        return review.parse_review_result(board, world["review_task"], project_id=world["project"].id,
                                          now=NOW + 1, stale_days=14)


def _commit(ctx, world, plan, *, key, choice="once"):
    """The owner's normal plan commit from the Project chat, approved or denied."""
    approver = _with_approver(ctx.session, choice)
    try:
        return _commit_project_plan(ctx, idempotency_key=key, project_id=world["project"].id, trigger="owner_request",
                                    **plan)
    finally:
        approver.join()


def _silence(ctx, world, plan, *, key):
    """The owner's normal plan commit that ends with no answer of the owner: its approval times out."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(owner_workspace, "_confirm", lambda *args, **kwargs: {"approved": False, "reason": "timeout"})
        return _commit_project_plan(ctx, idempotency_key=key, project_id=world["project"].id, trigger="owner_request",
                                    **plan)


@contextlib.contextmanager
def _waiting_plan(ctx, world, plan, *, key):
    """The owner's normal plan commit held at its real approval; leaving the block is the owner's approval.

    Yields a dict that holds the commit's "result" once the block has ended; an error the commit raised is raised there.
    """
    approval.register_gateway_notify(ctx.session, lambda data: None)
    done = {}

    def commit():
        try:
            done["result"] = _commit_project_plan(ctx, idempotency_key=key, project_id=world["project"].id,
                                                  trigger="owner_request", **plan)
        except Exception as exc:
            done["error"] = exc

    thread = threading.Thread(target=commit, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not approval.list_gateway_approvals(ctx.session):
        assert thread.is_alive() and time.monotonic() < deadline, f"the plan never reached its approval: {done}"
        time.sleep(0.01)
    choice = "deny"
    try:
        yield done
        choice = "once"
    finally:
        _auto_approve(ctx.session, choice)
        thread.join(timeout=30)
        approval.unregister_gateway_notify(ctx.session)
    assert not thread.is_alive(), "the approved plan did not finish"
    if "error" in done:
        raise done["error"]


def _links(world):
    with _project_board(world["project"]) as board:
        return sorted(tuple(row) for row in board.execute("SELECT card_id,recommendation_id FROM recommendation_made_from"))


def _work_titles(world):
    with _project_board(world["project"]) as board:
        return sorted(row[0] for row in board.execute(
            "SELECT title FROM tasks WHERE project_id=? AND task_kind='work'", (world["project"].id,)))


def _trigger(world, card):
    proposals = record.build_review_input(world["project"], events.Cursors(0, 0, 0), None)["sources"]["proposals"]
    [plan] = [item for item in proposals if item["created_task_ids"] == [card]]
    return plan["trigger"]


def _paired_hint(title):
    return f"Ask Raphael in the Project chat to add {title} for your accepted suggestion {ROOM}."


def _brief(world):
    """The Project's latest stored brief, read back from the root registry: its next step and accepted source."""
    with projects_db.connect_closing(world["root"] / "projects.db") as registry:
        return tuple(registry.execute(
            "SELECT next_step,source_task_id,source_run_id,source_digest FROM project_review_briefs WHERE project_id=? "
            "ORDER BY review_date DESC LIMIT 1", (world["project"].id,)).fetchone())


def _next_review(world):
    """News opens the next day's review: its task."""
    with _written_at(NOW + 3600), _project_board(world["project"]) as board:
        kanban_db.add_comment(board, world["booked"], "default", "The hall must seat forty guests.")
    assert review.review_tick(NOW + 86400) == 1
    with projects_db.connect_closing(world["root"] / "projects.db") as registry:
        return registry.execute("SELECT open_task_id FROM project_review_state WHERE project_id=?",
                                (world["project"].id,)).fetchone()[0]


def _recheck(world, plan, task, **pairs):
    """The hint the review rechecks for ``plan`` against the frozen input of ``task``; without ``pairs`` as the
    accepted-advice read calls it."""
    from hermes_cli.owner_project_review_proposals import proposal_hint

    with _summary_board() as board:
        sources, _cut = review._frozen_sources(kanban_db.get_task(board, task).body)
    with review._review_evidence_board(world["project"].id) as (board, registry, live):
        return proposal_hint(plan, sources, board, registry, live, now=NOW + 86400, limit=review._BRIEF_LIMITS["next_step"],
                             max_bytes=record.TOTAL_INPUT_CAP_BYTES, **pairs)


def _request(project_id, plan):
    """The digest of the owner's exact approval of ``plan``, built the way the owner commit builds it."""
    changes, risk = owner_workspace._normalize_project_changes(plan["changes"])
    return owner_workspace._digest({
        "project_id": project_id, "trigger": "owner_request",
        **{name: plan[name] for name in ("request_title", "summary", "specification", "current_milestone",
                                         "owner_visible_result")},
        "later_milestones": owner_workspace._normalize_later_milestones(plan["later_milestones"]),
        "risk_level": risk, "changes": changes})


def test_t1_a_result_with_a_valid_plan_suggestions_pair_is_accepted(world):
    _complete(world, _result(world, plan=_plan(), pairs=[{"change": 0, "suggestion": world["accepted"]}]))

    result = _parse(world)

    # The kernel's own sentence names the stored label of the paired suggestion.
    assert result.brief["next_step"] == result.summary["next_action"] == HINT
    assert result.source_run_id is not None and result.source_digest is not None
    assert review.review_tick(NOW + 1) == 0
    with projects_db.connect_closing(world["root"] / "projects.db") as registry:
        stored = registry.execute(
            "SELECT next_step,source_digest FROM project_review_briefs WHERE project_id=?", (world["project"].id,),
        ).fetchone()
    assert tuple(stored) == (HINT, result.source_digest)


def test_t1_a_pair_after_two_long_changes_keeps_its_phrase_in_the_bounded_hint(world):
    from hermes_cli.owner_project_review_proposals import _render

    titles = ("Arrange comfortable seating for the guests in the reception room",
              "Prepare fresh refreshments for visitors before the evening reception",
              "Organize suitable transport for visitors after the evening reception")
    plan = _plan(*(_add(title) for title in titles))
    _complete(world, _result(world, plan=plan, pairs=[{"change": 2, "suggestion": world["accepted"]}]))

    result = _parse(world)

    assert review.review_tick(NOW + 1) == 0
    with projects_db.connect_closing(world["root"] / "projects.db") as registry:
        shown = projects_db.get_project_review_brief(registry, world["project"].id)["next_step"]
    # The paired change comes first, with the stored label; the count names the change the bounded hint leaves out.
    assert shown == result.brief["next_step"] == (
        "Ask Raphael in the Project chat to add Organize suitable transport for visitors after the evening… "
        f"for your accepted suggestion {ROOM}; add Arrange comfortable seating for the guests in the reception…; "
        "and 1 more change.")
    assert f" for your accepted suggestion {ROOM}" in shown and len(shown) <= 240
    # The same plan without a pair keeps its hint as it was: its own order, and all three changes fit.
    assert _render(plan["changes"], {"tasks": []}, limit=240) == (
        "Ask Raphael in the Project chat to add Arrange comfortable seating for the guests in the reception…; "
        "add Prepare fresh refreshments for visitors before the evening…; "
        "add Organize suitable transport for visitors after the evening….")


@pytest.mark.parametrize("title", [ROOM, SAME])
def test_t1_a_pair_titled_like_its_own_accepted_suggestion_keeps_its_hint_and_its_accepted_advice(world, title):
    from hermes_cli.owner_project_review_origin import accepted_review_source
    from hermes_cli.owner_project_review_view import project_review_advice_view

    project, plan = world["project"], _plan(_add(title))
    _complete(world, _result(world, plan=plan, pairs=[{"change": 0, "suggestion": world["accepted"]}]))

    assert review.review_tick(NOW + 1) == 0

    # The real harvest keeps the paired hint with the stored label, and stores the accepted source.
    next_step, task, run, digest = _brief(world)
    assert next_step == _paired_hint(title)
    assert (task, run is not None, digest is not None) == (world["review_task"], True, True)
    assert accepted_review_source(project.id) is not None
    # The accepted-advice read rechecks the same hint with the pairs the harvest checked and stored.
    assert project_review_advice_view(project.id) == {"review_date": "2026-11-10", "proposal": plan}
    assert _recheck(world, plan, world["review_task"]) == _paired_hint(title)


def test_t1_a_same_label_pair_after_two_unrelated_changes_keeps_its_phrase_first(world):
    from hermes_cli.owner_project_review_view import project_review_advice_view

    plan = _plan(_add("Print the visitor badges"), _add("Check the reception desk"), _add(ROOM))
    _complete(world, _result(world, plan=plan, pairs=[{"change": 2, "suggestion": world["accepted"]}]))

    assert review.review_tick(NOW + 1) == 0

    next_step, task, _run, _digest = _brief(world)
    assert next_step == (f"Ask Raphael in the Project chat to add {ROOM} for your accepted suggestion {ROOM}; "
                         "add Print the visitor badges; add Check the reception desk.")
    assert task == world["review_task"]
    assert project_review_advice_view(world["project"].id) == {"review_date": "2026-11-10", "proposal": plan}


@pytest.mark.parametrize("case", ["unpaired_plan", "unpaired_change", "other_suggestion", "work_card"])
def test_t1_a_duplicate_outside_its_checked_pair_still_gets_no_hint(world, case):
    """Controls: only the paired suggestion of its own add change is exempt. Actual work, any other suggestion, a
    plan with no pair and a change with no pair keep the duplicate check."""
    from hermes_cli.owner_project_review_view import project_review_advice_view

    plan, pairs = _plan(_add(ROOM)), [{"change": 0, "suggestion": world["accepted"]}]
    if case == "unpaired_plan":
        pairs = None
    elif case == "unpaired_change":
        plan = _plan(_add(HALL), _add(SAME))
    elif case == "other_suggestion":
        # The label of the rejected suggestion of the frozen input.
        plan = _plan(_add("Hire a string quartet"))
    elif case == "work_card":
        # The title of the done card of the frozen input.
        plan = _plan(_add("Order lunch for the guests"))
    _complete(world, _result(world, plan=plan, pairs=pairs))

    result = _parse(world)

    assert result.brief["next_step"] == result.summary["next_action"] == f"{HALL}."
    assert result.source_run_id is None
    assert review.review_tick(NOW + 1) == 0
    assert _brief(world)[:2] == (f"{HALL}.", None)
    assert project_review_advice_view(world["project"].id) is None


@pytest.mark.parametrize(("case", "code"), [
    ("unknown", "review_plan_suggestion_unknown"),
    ("rejected", "review_plan_suggestion_not_open"),
    ("not_add", "review_plan_suggestion_change_invalid"),
    ("twice", "review_plan_suggestion_duplicate"),
    ("linked", "review_plan_suggestion_linked"),
    ("no_plan", "review_plan_suggestions_invalid"),
])
def test_t2_each_wrong_pair_is_refused_with_its_own_code(world, case, code):
    plan, pairs = _plan(), [{"change": 0, "suggestion": world["accepted"]}]
    if case == "unknown":
        pairs[0]["suggestion"] = "t_not_in_the_input"
    elif case in ("rejected", "linked"):
        pairs[0]["suggestion"] = world[case]
    elif case == "not_add":
        plan = _plan(_add(HALL), {"action": "postpone", "reason": "The venue is not confirmed.", "target": world["target"]})
        pairs[0]["change"] = 1
    elif case == "twice":
        plan = _plan(_add(HALL), _add("Print the name badges"))
        pairs.append({"change": 1, "suggestion": world["accepted"]})
    value = _result(world, plan=plan, pairs=pairs)
    if case == "no_plan":
        value["plan_proposal"] = None
    _complete(world, value)

    with pytest.raises(review.ReviewRefused) as refused:
        _parse(world)

    assert refused.value.code == code


def test_t3_the_frozen_input_marks_each_suggestion_with_its_linked_card(world):
    with _summary_board() as board:
        body = kanban_db.get_task(board, world["review_task"]).body
    sources, _cut = review._frozen_sources(body)

    linked = {item["id"]: item.get("linked_card", "absent") for item in sources["suggestions"]}
    assert linked == {world["accepted"]: None, world["linked"]: world["card"], world["rejected"]: None}
    # The instruction ahead of the data names the pair list.
    assert "plan_suggestions" in body.split("<<<BEGIN UNTRUSTED DATA")[0]
    # A board from before the lineage table: every suggestion reads null.
    path = kanban_db.kanban_db_path(board=world["project"].board_slug)
    with contextlib.closing(sqlite3.connect(path)) as board:
        board.execute("DROP TABLE recommendation_made_from")
        board.commit()
    frozen = record.build_review_input(world["project"], events.Cursors(0, 0, 0), None)
    assert {item["id"]: item.get("linked_card", "absent") for item in frozen["sources"]["suggestions"]} == dict.fromkeys(linked)


def test_t3_the_instruction_requires_planning_an_accepted_suggestion_with_a_null_linked_card(world):
    with _summary_board() as board:
        body = kanban_db.get_task(board, world["review_task"]).body
    instruction = " ".join(body.split("<<<BEGIN UNTRUSTED DATA")[0].lower().split())

    assert "must plan" in instruction
    assert "plans three" in instruction
    assert "refuses" in instruction


def test_t4_a_delivered_linked_card_settles_its_accepted_suggestion_and_the_review_closes_it(closure_world):
    world = closure_world
    linked, card = world["linked"], world["card"]
    proposal = {"recommendation_id": linked, "card_id": card, "reason": "Lunch for the guests is ordered.",
                "evidence": [f"suggestions:{linked}", f"tasks:{card}"]}
    _complete(world, _result(world, classes={linked: ("superseded", [f"tasks:{card}"])}, closures=[proposal]))

    result = _parse(world)

    classes = {item["item"]: (item["class"], item["evidence"]) for item in result.classification}
    assert classes[linked] == ("superseded", [f"tasks:{card}"])
    # Every other accepted suggestion stays answered.
    assert classes[world["accepted"]] == ("answered", [f"suggestions:{world['accepted']}"])
    [frozen] = [item for item in result.sources["suggestions"] if item["id"] == linked]
    assert result.proposed_closures == [{**proposal, "card_state": "done",
                                         "expected_lifecycle_version": frozen["lifecycle_version"]}]
    with _written_at(NOW + 1):
        review.review_tick(NOW + 1)
    with _project_board(world["project"]) as board:
        closure = board.execute(
            "SELECT card_id,card_state,closed_by,review_date FROM recommendation_closures WHERE recommendation_id=?",
            (linked,),
        ).fetchone()
        decision = board.execute("SELECT recommendation_decision FROM tasks WHERE id=?", (linked,)).fetchone()[0]
    assert tuple(closure) == (card, "done", "project-review", "2026-11-10")
    assert decision == "accepted"


@pytest.mark.parametrize("live", ["open", "linked_since_the_review"])
def test_t5_the_exact_reviewed_plan_links_its_card_in_the_card_transaction(world, ctx, live):
    plan = _plan()
    _complete(world, _result(world, plan=plan, pairs=[{"change": 0, "suggestion": world["accepted"]}]))
    review.review_tick(NOW + 1)
    before = _links(world)

    if live == "open":
        committed = _commit(ctx, world, plan, key="accepted-room-plan")
        [card] = committed["created_task_ids"]
        assert _links(world) == sorted(before + [(card, world["accepted"])])
        assert _trigger(world, card) == "scheduled_review"
        return
    # The kernel checks the live store in the card's transaction: a card linked since the review fails the whole plan.
    with _project_board(world["project"]) as board:
        other = kanban_db.create_task(board, title="Hold the meeting room", project_id=world["project"].id,
                                      made_from_recommendation=world["accepted"])
    with pytest.raises(owner_workspace.OwnerWorkspaceError) as failed:
        _commit(ctx, world, plan, key="accepted-room-plan")
    assert failed.value.code == "crash_recovery_failed"
    assert _links(world) == sorted(before + [(other, world["accepted"])])
    assert HALL not in _work_titles(world)


@pytest.mark.parametrize("title", [ROOM, SAME, HALL])
def test_t5_a_pair_titled_like_its_own_suggestion_links_its_card_at_the_exact_plan_commit(world, ctx, title):
    """The same-label pairs, and the differently titled control: the owner's exactly approved commit links the card."""
    from hermes_cli.owner_project_review_origin import confirmed_plan_links

    project, accepted, plan = world["project"], world["accepted"], _plan(_add(title))
    _complete(world, _result(world, plan=plan, pairs=[{"change": 0, "suggestion": accepted}]))
    assert review.review_tick(NOW + 1) == 0
    before = _links(world)
    next_step, task, run, digest = _brief(world)
    facts = {"hint": next_step, "source": (task, run is not None, digest is not None),
             "pairs": confirmed_plan_links(project.id, _request(project.id, plan))}

    committed = _commit(ctx, world, plan, key="same-label-room-plan")

    [card] = committed["created_task_ids"]
    assert title in _work_titles(world)
    # The provenance and the new made-from row of the created card, read back from the registry and the Project board.
    facts.update(trigger=_trigger(world, card), made_from=sorted(set(_links(world)) - set(before)))
    assert facts == {"hint": _paired_hint(title), "source": (world["review_task"], True, True),
                     "pairs": [(0, accepted)], "trigger": "scheduled_review", "made_from": [(card, accepted)]}


def test_t5_after_the_owner_denies_a_same_label_pair_the_next_review_gives_no_hint_and_refuses_it(world, ctx):
    """Control: the one denial rule (origin._denied_plan) still answers for a same-label pair."""
    from hermes_cli.owner_project_review_view import project_review_advice_view

    project, plan, pairs = world["project"], _plan(_add(ROOM)), [{"change": 0, "suggestion": world["accepted"]}]
    _complete(world, _result(world, plan=plan, pairs=pairs))
    review.review_tick(NOW + 1)
    assert _commit(ctx, world, plan, key="denied-same-label-plan", choice="deny")["error"] == "confirmation_denied"
    later = _next_review(world)
    _complete({**world, "review_task": later}, _result(world, plan=plan, pairs=pairs))

    assert _recheck(world, plan, later, pairs=pairs) is None
    review.review_tick(NOW + 86401)

    with projects_db.connect_closing(world["root"] / "projects.db") as registry:
        later_briefs = registry.execute("SELECT COUNT(*) FROM project_review_briefs WHERE source_task_id=?",
                                        (later,)).fetchone()[0]
        refusal = registry.execute("SELECT last_refusal FROM project_review_state WHERE project_id=?",
                                   (project.id,)).fetchone()[0]
    assert later_briefs == 0
    assert json.loads(refusal)["code"] == "review_plan_suggestion_denied"
    assert project_review_advice_view(project.id) is None


def test_t5_a_silence_on_a_same_label_pair_denies_nothing(world, ctx):
    """Control: a receipt with the reason timeout denies nothing; the next review gives the hint and accepts the pair."""
    from hermes_cli.owner_project_review_view import project_review_advice_view

    project, plan, pairs = world["project"], _plan(_add(ROOM)), [{"change": 0, "suggestion": world["accepted"]}]
    _complete(world, _result(world, plan=plan, pairs=pairs))
    review.review_tick(NOW + 1)
    assert _silence(ctx, world, plan, key="silent-same-label-plan")["reason"] == "timeout"
    later = _next_review(world)
    _complete({**world, "review_task": later}, _result(world, plan=plan, pairs=pairs))

    review.review_tick(NOW + 86401)

    with projects_db.connect_closing(world["root"] / "projects.db") as registry:
        refusal = registry.execute("SELECT last_refusal FROM project_review_state WHERE project_id=?",
                                   (project.id,)).fetchone()[0]
    assert (_brief(world)[:2], refusal) == ((_paired_hint(ROOM), later), None)
    assert project_review_advice_view(project.id) == {"review_date": "2026-11-11", "proposal": plan}


def _reviewed(world, *adds, pairs=None):
    """The harvested review of ``world``: a plan of ``adds`` (default: the hall) paired with its accepted suggestion."""
    plan = _plan(*adds)
    _complete(world, _result(world, plan=plan, pairs=pairs or [{"change": 0, "suggestion": world["accepted"]}]))
    review.review_tick(NOW + 1)
    return plan


def _completed(add, **fields):
    """The same add change as the review's, with the fields the planner completes in the Project chat."""
    return {**add, **fields}


def _two_pair_review(root, ctx, *adds):
    """A world with a second accepted suggestion and its harvested review: the first two adds are paired with the two."""

    def second(board, project):
        other = _suggestion(board, project, "Reserve the visitor parking", "parking")
        _decide(board, other, "accepted", "The visitors drive.")
        return {"other": other}

    world = _world(root, ctx, second)
    plan = _plan(*adds)
    pairs = [{"change": 0, "suggestion": world["accepted"]}, {"change": 1, "suggestion": world["other"]}]
    claims = {world["other"]: ("answered", [f"suggestions:{world['other']}"])}
    _complete(world, _result(world, plan=plan, pairs=pairs, classes=claims))
    review.review_tick(NOW + 1)
    return world, plan


def _reviewed_then_renamed(world, *adds):
    """The harvested review of ``adds``, which name the real worker profile WORKER; the profile is renamed afterwards."""
    from hermes_cli.profiles import create_profile, profile_exists, rename_profile

    create_profile(WORKER, no_alias=True)
    plan = _reviewed(world, *adds)
    rename_profile(WORKER, f"{WORKER}-retired")
    assert not profile_exists(WORKER)
    return plan


def test_t6_a_changed_plan_with_the_same_add_title_links_its_card_and_keeps_owner_request(world, ctx):
    plan = _reviewed(world)
    before = _links(world)

    committed = _commit(ctx, world, {**plan, "summary": "Book a conference hall for the guests."}, key="changed-room-plan")

    [card] = committed["created_task_ids"]
    assert HALL in _work_titles(world)
    assert _links(world) == sorted(before + [(card, world["accepted"])])
    assert _trigger(world, card) == "owner_request"


def test_t6_the_plan_the_planner_completes_in_the_chat_links_its_card_and_the_next_review_sees_the_link(world, ctx):
    """The case of 2026-11-20: another summary, body and a write scope; the next review cannot plan the card again."""
    plan = _reviewed(world)
    before = _links(world)
    [add] = plan["changes"]
    changed = {**plan, "summary": "Book a hall; the files are known now.", "changes": [_completed(
        add, body="Book the hall and confirm the seating.", responsibility="R09", owned_paths=["src/hall"])]}

    (world["root"] / "repo").mkdir()
    with projects_db.connect_closing(world["root"] / "projects.db") as registry:
        registry.execute("UPDATE projects SET primary_path=? WHERE id=?", (str(world["root"] / "repo"), world["project"].id))
        registry.commit()

    committed = _commit(ctx, world, changed, key="completed-room-plan")

    [card] = committed["created_task_ids"]
    assert _links(world) == sorted(before + [(card, world["accepted"])])
    assert _trigger(world, card) == "owner_request"
    later = _next_review(world)
    with _summary_board() as board:
        sources, _cut = review._frozen_sources(kanban_db.get_task(board, later).body)
    assert {item["id"]: item.get("linked_card") for item in sources["suggestions"]}[world["accepted"]] == card
    _complete({**world, "review_task": later}, _result(
        world, plan=plan, pairs=[{"change": 0, "suggestion": world["accepted"]}]))
    review.review_tick(NOW + 86401)
    with projects_db.connect_closing(world["root"] / "projects.db") as registry:
        refusal = registry.execute("SELECT last_refusal FROM project_review_state WHERE project_id=?",
                                   (world["project"].id,)).fetchone()[0]
    assert json.loads(refusal)["code"] == "review_plan_suggestion_linked"


def test_t6_a_changed_plan_whose_add_title_differs_creates_its_card_and_writes_no_row(world, ctx):
    plan = _reviewed(world)
    before = _links(world)

    committed = _commit(ctx, world, {**plan, "changes": [_add("Print the name badges")]}, key="other-title-plan")

    assert len(committed["created_task_ids"]) == 1
    assert "Print the name badges" in _work_titles(world)
    assert _links(world) == before


def test_t6_two_add_changes_with_the_title_of_one_pair_create_both_cards_and_write_no_row(world, ctx):
    plan = _reviewed(world)
    before = _links(world)
    twin = _completed(_add(SAME_HALL), body="The second booking.")

    committed = _commit(ctx, world, {**plan, "changes": [_add(HALL), twin]}, key="twin-title-plan")

    assert len(committed["created_task_ids"]) == 2
    assert {HALL, SAME_HALL} <= set(_work_titles(world))
    assert _links(world) == before


def test_t6_a_suggestion_linked_after_the_review_gets_no_row_from_a_changed_plan_and_the_plan_does_not_fail(world, ctx):
    plan = _reviewed(world)
    with _project_board(world["project"]) as board:
        other = kanban_db.create_task(board, title="Hold the meeting room", project_id=world["project"].id,
                                      made_from_recommendation=world["accepted"])
    before = _links(world)

    committed = _commit(ctx, world, {**plan, "summary": "Book a conference hall for the guests."}, key="late-link-plan")

    assert len(committed["created_task_ids"]) == 1
    assert HALL in _work_titles(world)
    assert (other, world["accepted"]) in before
    assert _links(world) == before


def test_t6_an_add_title_that_matches_the_adds_of_two_pairs_links_no_card(root, ctx):
    def second(board, project):
        other = _suggestion(board, project, "Reserve the visitor parking", "parking")
        _decide(board, other, "accepted", "The visitors drive.")
        return {"other": other}

    world = _world(root, ctx, second)
    first, again = _add(f"{HALL_WORDS} today"), _add(f"{HALL_WORDS} soon")
    plan = {**_plan(first, again)}
    claims = {world["other"]: ("answered", [f"suggestions:{world['other']}"])}
    pairs = [{"change": 0, "suggestion": world["accepted"]}, {"change": 1, "suggestion": world["other"]}]
    _complete(world, _result(world, plan=plan, pairs=pairs, classes=claims))
    review.review_tick(NOW + 1)
    before = _links(world)

    committed = _commit(ctx, world, {**plan, "changes": [_add(HALL_WORDS)]}, key="two-pairs-plan")

    assert len(committed["created_task_ids"]) == 1
    assert HALL_WORDS in _work_titles(world)
    assert _links(world) == before


def test_t6_a_changed_plan_links_its_card_by_the_title_the_review_showed_not_the_stored_prefixed_one(world, ctx):
    plan = _reviewed(world, _add(f"R09 — {HALL}"))
    # The owner saw the title without the planner's bookkeeping prefix.
    assert _brief(world)[:2] == (_paired_hint(HALL), world["review_task"])
    before = _links(world)

    committed = _commit(ctx, world, {**plan, "changes": [_add(HALL)]}, key="shown-title-plan")

    [card] = committed["created_task_ids"]
    assert HALL in _work_titles(world)
    assert _links(world) == sorted(before + [(card, world["accepted"])])
    assert _trigger(world, card) == "owner_request"


def test_t6_a_changed_plan_links_no_card_when_a_stored_prefix_hid_that_the_shown_title_matches_two_pairs(root, ctx):
    world, plan = _two_pair_review(root, ctx, _add(f"{HALL_WORDS} today"), _add(f"R09 — {HALL_WORDS} soon"))
    # The two shown titles differ, so the harvest accepts the plan.
    assert _brief(world)[1] == world["review_task"]
    before = _links(world)

    committed = _commit(ctx, world, {**plan, "changes": [_add(HALL_WORDS)]}, key="shown-two-pairs-plan")

    assert len(committed["created_task_ids"]) == 1
    assert HALL_WORDS in _work_titles(world)
    assert _links(world) == before


def test_t6_a_changed_plan_links_its_card_when_the_paired_add_of_the_review_names_a_renamed_profile(world, ctx):
    plan = _reviewed_then_renamed(world, {**_add(HALL), "assignee": WORKER})
    # The harvest accepted the plan while the profile existed: the owner was shown the pair.
    assert _brief(world)[:2] == (_paired_hint(HALL), world["review_task"])
    before = _links(world)

    committed = _commit(ctx, world, {**plan, "changes": [_add(HALL)]}, key="renamed-paired-plan")

    [card] = committed["created_task_ids"]
    assert HALL in _work_titles(world)
    assert _links(world) == sorted(before + [(card, world["accepted"])])
    assert _trigger(world, card) == "owner_request"


def test_t6_a_changed_plan_links_its_card_when_only_an_unpaired_add_of_the_review_names_a_renamed_profile(world, ctx):
    unpaired = "Print the name badges"
    plan = _reviewed_then_renamed(world, _add(HALL), {**_add(unpaired), "assignee": WORKER})
    # The harvest accepted the plan while the profile existed: the owner was shown the pair and the unpaired add.
    assert _brief(world)[:2] == (f"{_paired_hint(HALL)[:-1]}; add {unpaired}.", world["review_task"])
    before = _links(world)

    committed = _commit(ctx, world, {**plan, "changes": [_add(HALL)]}, key="renamed-unpaired-plan")

    [card] = committed["created_task_ids"]
    assert HALL in _work_titles(world)
    assert _links(world) == sorted(before + [(card, world["accepted"])])
    assert _trigger(world, card) == "owner_request"


def test_t6_a_changed_plan_waiting_for_its_approval_makes_its_card_when_another_plan_links_the_suggestion_meanwhile(
        world, ctx):
    plan = _reviewed(world)
    initial = _links(world)
    other = owner_workspace.OwnerContext(actor="default", profile="default", session="run_owt_other")

    with _waiting_plan(ctx, world, {**plan, "changes": [_add(SAME_HALL)]}, key="waiting-changed-plan") as waiting:
        [exact] = _commit(other, world, plan, key="exact-room-plan")["created_task_ids"]
        linked = _links(world)

    assert linked == sorted(initial + [(exact, world["accepted"])])
    assert len(waiting["result"]["created_task_ids"]) == 1
    assert SAME_HALL in _work_titles(world)
    assert _links(world) == linked


def test_t6_a_changed_plan_waiting_for_its_approval_links_its_card_to_a_review_accepted_meanwhile(world, ctx):
    initial = _links(world)

    with _waiting_plan(ctx, world, _plan(_add(SAME_HALL)), key="waiting-changed-plan") as waiting:
        _reviewed(world)

    [card] = waiting["result"]["created_task_ids"]
    assert _links(world) == sorted(initial + [(card, world["accepted"])])
    assert _trigger(world, card) == "owner_request"


def test_t6_every_pair_of_the_review_resolves_for_a_changed_plan_on_the_card_connection_in_the_worker_environment(
        root, ctx):
    from hermes_cli.owner_project_review_origin import changed_plan_links

    def second(board, project):
        other = _suggestion(board, project, "Reserve the visitor parking", "parking")
        _decide(board, other, "accepted", "The visitors drive.")
        return {"other": other}

    world = _world(root, ctx, second)
    pairs = [{"change": 0, "suggestion": world["accepted"]}, {"change": 1, "suggestion": world["other"]}]
    claims = {world["other"]: ("answered", [f"suggestions:{world['other']}"])}
    _complete(world, _result(world, plan=_plan(_add(HALL), _add("Reserve the visitor parking")), pairs=pairs,
                             classes=claims))
    review.review_tick(NOW + 1)
    # The same two works in other words, the second first.
    changes, _risk = owner_workspace._normalize_project_changes([_add("Reserve visitor parking"), _add(SAME_HALL)])
    profile_home = root / "profiles" / "raphael-planner"
    profile_home.mkdir(parents=True)

    with _project_board(world["project"]) as board, pytest.MonkeyPatch.context() as env:
        env.setenv("HERMES_HOME", str(profile_home))
        env.setenv("HERMES_PROFILE", "raphael-planner")
        env.setenv("HERMES_KANBAN_BOARD", "project-summaries")
        env.setenv("HERMES_KANBAN_DB", str(kanban_db.kanban_db_path(board="project-summaries")))
        env.setenv("HERMES_KANBAN_TASK", world["review_task"])
        assert projects_db.projects_db_path() == profile_home / "projects.db"
        links = changed_plan_links(board, world["project"].id, changes)

    assert len(links) == len(pairs)
    assert sorted(links) == sorted([(1, world["accepted"]), (0, world["other"])])
    assert not (profile_home / "projects.db").exists()


def test_t7_a_denied_plan_writes_nothing_and_the_next_review_does_not_propose_it_again(world, ctx):
    plan = _plan()
    before = (_links(world), _work_titles(world))

    denied = _commit(ctx, world, plan, key="denied-room-plan", choice="deny")

    assert (denied["ok"], denied["error"]) == (False, "confirmation_denied")
    assert (_links(world), _work_titles(world)) == before
    # The next review proposes the same plan: no hint reaches the owner, and nothing is pinned as accepted advice.
    _complete(world, _result(world, plan=plan))
    result = _parse(world)
    assert result.brief["next_step"] == result.summary["next_action"] == f"{HALL}."
    assert result.source_run_id is None
    # The same pair is refused.
    _rewrite(world, _result(world, plan=plan, pairs=[{"change": 0, "suggestion": world["accepted"]}]))
    with pytest.raises(review.ReviewRefused) as refused:
        _parse(world)
    assert refused.value.code == "review_plan_suggestion_denied"


def test_t7_a_denied_reviewed_plan_is_not_proposed_again_for_its_suggestion_in_other_words(world, ctx):
    from hermes_cli.owner_project_review_proposals import proposal_hint
    from hermes_cli.owner_project_review_view import project_review_advice_view

    project, plan, pairs = world["project"], _plan(), [{"change": 0, "suggestion": world["accepted"]}]
    # A review pairs the accepted suggestion with a plan, and the harvest accepts it: the owner sees the hint.
    _complete(world, _result(world, plan=plan, pairs=pairs))
    assert _parse(world).brief["next_step"] == HINT
    assert review.review_tick(NOW + 1) == 0
    with projects_db.connect_closing(world["root"] / "projects.db") as registry:
        assert registry.execute("SELECT next_step FROM project_review_briefs WHERE project_id=?",
                                (project.id,)).fetchone()[0] == HINT
    assert project_review_advice_view(project.id) == {"review_date": "2026-11-10", "proposal": plan}

    # The owner denies exactly that reviewed plan in the Project chat.
    assert _commit(ctx, world, plan, key="denied-reviewed-plan", choice="deny")["error"] == "confirmation_denied"
    assert project_review_advice_view(project.id) is None

    # News opens the next day's review, which pairs the same suggestion with a reworded plan.
    with _written_at(NOW + 3600), _project_board(project) as board:
        kanban_db.add_comment(board, world["booked"], "default", "The hall must seat forty guests.")
    assert review.review_tick(NOW + 86400) == 1
    with projects_db.connect_closing(world["root"] / "projects.db") as registry:
        later = registry.execute("SELECT open_task_id FROM project_review_state WHERE project_id=?",
                                 (project.id,)).fetchone()[0]
    assert later != world["review_task"]
    reworded = {**_plan(_add("Reserve the large conference hall")), "summary": "Reserve a large hall for the visit."}
    _complete({**world, "review_task": later}, _result(world, plan=reworded, pairs=pairs))
    # Only the first plan's exact approval was denied: the reworded plan has a digest of its own.
    with projects_db.connect_closing(world["root"] / "projects.db") as registry:
        denials = [row[0] for row in registry.execute(
            "SELECT request_digest FROM owner_workspace_receipts WHERE status='denied' "
            "AND operation='owner_project_plan_commit'")]
    assert denials == [_request(project.id, plan)] and _request(project.id, reworded) not in denials

    with _summary_board() as board:
        with pytest.raises(review.ReviewRefused) as refused:
            review.parse_review_result(board, later, project_id=project.id, now=NOW + 86400, stale_days=14)
        sources, _cut = review._frozen_sources(kanban_db.get_task(board, later).body)
    assert refused.value.code == "review_plan_suggestion_denied"
    # No hint names the reworded plan for the suggestion whose reviewed plan the owner denied.
    with review._review_evidence_board(project.id) as (board, registry, live):
        assert proposal_hint(reworded, sources, board, registry, live, now=NOW + 86400, limit=240,
                             max_bytes=record.TOTAL_INPUT_CAP_BYTES, pairs=pairs) is None
    # The real harvest of that review, while the brief history holds the pair: no hint is stored, the pair is refused.
    review.review_tick(NOW + 86401)
    with projects_db.connect_closing(world["root"] / "projects.db") as registry:
        briefs = registry.execute("SELECT next_step,source_task_id FROM project_review_briefs WHERE project_id=?",
                                  (project.id,)).fetchall()
        refusal = registry.execute("SELECT last_refusal FROM project_review_state WHERE project_id=?",
                                   (project.id,)).fetchone()[0]
    assert [tuple(brief) for brief in briefs] == [(HINT, world["review_task"])]
    assert json.loads(refusal)["code"] == "review_plan_suggestion_denied"


def test_t7_a_silence_denies_nothing_and_the_next_review_gives_the_hint_and_accepts_the_pair(world, ctx):
    from hermes_cli.owner_project_review_view import project_review_advice_view

    project, plan, pairs = world["project"], _plan(), [{"change": 0, "suggestion": world["accepted"]}]
    _complete(world, _result(world, plan=plan, pairs=pairs))
    assert review.review_tick(NOW + 1) == 0
    before = (_links(world), _work_titles(world))

    # The owner gives no answer: the approval times out, and the receipt records the silence.
    silent = _silence(ctx, world, plan, key="silent-room-plan")

    assert silent == {"ok": False, "error": "confirmation_denied", "reason": "timeout"}
    assert (_links(world), _work_titles(world)) == before
    with projects_db.connect_closing(world["root"] / "projects.db") as registry:
        [receipt] = registry.execute("SELECT * FROM owner_workspace_receipts WHERE status='denied' "
                                     "AND operation='owner_project_plan_commit'").fetchall()
    assert receipt["request_digest"] == _request(project.id, plan)
    assert owner_workspace._is_retryable_confirmation_timeout(receipt)
    # News opens the next day's review, which pairs the same suggestion with the same plan.
    with _written_at(NOW + 3600), _project_board(project) as board:
        kanban_db.add_comment(board, world["booked"], "default", "The hall must seat forty guests.")
    assert review.review_tick(NOW + 86400) == 1
    with projects_db.connect_closing(world["root"] / "projects.db") as registry:
        later = registry.execute("SELECT open_task_id FROM project_review_state WHERE project_id=?",
                                 (project.id,)).fetchone()[0]
    _complete({**world, "review_task": later}, _result(world, plan=plan, pairs=pairs))

    review.review_tick(NOW + 86401)

    # The real harvest gives the hint and accepts the pair: the silence denied nothing.
    with projects_db.connect_closing(world["root"] / "projects.db") as registry:
        brief = registry.execute("SELECT next_step,source_task_id FROM project_review_briefs WHERE project_id=? "
                                 "ORDER BY review_date DESC LIMIT 1", (project.id,)).fetchone()
        refusal = registry.execute("SELECT last_refusal FROM project_review_state WHERE project_id=?",
                                   (project.id,)).fetchone()[0]
    assert (tuple(brief), refusal) == ((HINT, later), None)
    assert project_review_advice_view(project.id) == {"review_date": "2026-11-11", "proposal": plan}


def test_t7_after_its_pair_left_the_brief_history_the_review_gives_the_hint_again(world, ctx):
    """The accepted limit of the owner rule of 2026-11-17: the 90 briefs of the history remember a denial."""
    project, pairs = world["project"], [{"change": 0, "suggestion": world["accepted"]}]
    _complete(world, _result(world, plan=_plan(), pairs=pairs))
    assert review.review_tick(NOW + 1) == 0
    assert _commit(ctx, world, _plan(), key="denied-room-plan", choice="deny")["error"] == "confirmation_denied"
    # Daily review ticks until the normal retention drops the brief that paired the plan with the suggestion.
    for day in range(1, 92):
        review.review_tick(NOW + day * 86400)
        with projects_db.connect_closing(world["root"] / "projects.db") as registry:
            task = registry.execute("SELECT open_task_id FROM project_review_state WHERE project_id=?",
                                    (project.id,)).fetchone()[0]
        if task:
            _complete({**world, "review_task": task}, _result(world))
            review.review_tick(NOW + day * 86400 + 1)
    with projects_db.connect_closing(world["root"] / "projects.db") as registry:
        assert registry.execute("SELECT COUNT(*) FROM project_review_briefs WHERE source_task_id=?",
                                (world["review_task"],)).fetchone()[0] == 0
    when = NOW + 92 * 86400
    with _written_at(when - 3600), _project_board(project) as board:
        kanban_db.add_comment(board, world["booked"], "default", "The hall needs forty seats.")
    assert review.review_tick(when) == 1
    with projects_db.connect_closing(world["root"] / "projects.db") as registry:
        later = registry.execute("SELECT open_task_id FROM project_review_state WHERE project_id=?",
                                 (project.id,)).fetchone()[0]
    reworded = {**_plan(_add("Reserve the large conference hall")), "summary": "Reserve a larger hall for the visit."}
    _complete({**world, "review_task": later}, _result(world, plan=reworded, pairs=pairs))

    review.review_tick(when + 1)

    with projects_db.connect_closing(world["root"] / "projects.db") as registry:
        brief = registry.execute("SELECT next_step,source_task_id FROM project_review_briefs WHERE project_id=? "
                                 "ORDER BY review_date DESC LIMIT 1", (project.id,)).fetchone()
    assert tuple(brief) == (HINT.replace(HALL, "Reserve the large conference hall"), later)


def _update_result(world, *, classes=None, **kwargs):
    """A review result for update_world: its two suggestions of the model update kind are answered too, unless
    ``classes`` names their class and evidence."""
    claims = {tid: ("answered", [f"suggestions:{tid}"]) for tid in (world["update"], world["policy"])}
    return _result(world, classes={**claims, **(classes or {})}, **kwargs)


def test_a_pair_for_an_accepted_model_update_is_refused_with_its_own_code(update_world):
    """The plan of 2026-11-19: a card to carry the practice model update that the owner's Update applied."""
    world = update_world
    plan, pairs = _plan(_add("Move the planner to the new model")), [{"change": 0, "suggestion": world["update"]}]
    _complete(world, _update_result(world, plan=plan, pairs=pairs))

    with pytest.raises(review.ReviewRefused) as refused:
        _parse(world)

    assert refused.value.code == "review_plan_suggestion_needs_no_card"


def test_a_result_of_2026_11_19_that_leaves_the_applied_model_update_unplanned_is_accepted(update_world):
    """The result of 2026-11-19 with no pair for the applied model update, and its class from the kernel's evidence:
    superseded by suggestions:<id>, whose item says needs_card false. Each other accepted suggestion with no linked
    card keeps its pair. On the base this result was refused with review_class_evidence_required, as the result of
    that day was, by the class rule at the end of _classify_review: a worker's class must be answered, stale, current
    or the kernel's own class, and the base's own class for each decided suggestion was answered, with no branch for
    one that its Update settles."""
    world = update_world
    update = world["update"]
    plan = _plan(_add(HALL), _add("Write down which model the planner keeps"))
    pairs = [{"change": 0, "suggestion": world["accepted"]}, {"change": 1, "suggestion": world["policy"]}]
    value = _update_result(world, plan=plan, pairs=pairs, classes={update: ("superseded", [f"suggestions:{update}"])})
    value["brief"]["what_changed"] = f"The practice model update is applied and needs no card. {ROOM} has no card yet."
    _complete(world, value)

    result = _parse(world)

    classes = {item["item"]: (item["class"], item["evidence"]) for item in result.classification}
    assert classes[update] == ("superseded", [f"suggestions:{update}"])
    for tid in (world["accepted"], world["policy"]):
        assert classes[tid] == ("answered", [f"suggestions:{tid}"])
    assert result.source_run_id is not None
    assert review.review_tick(NOW + 1) == 0
    with projects_db.connect_closing(world["root"] / "projects.db") as registry:
        stored = registry.execute(
            "SELECT classification FROM project_review_briefs WHERE project_id=?", (world["project"].id,),
        ).fetchone()[0]
    assert [item["class"] for item in json.loads(stored) if item["item"] == update] == ["superseded"]


@pytest.mark.parametrize("planned", ["accepted", "policy"], ids=["other_kind", "same_kind_other_subject"])
def test_each_other_accepted_suggestion_with_no_linked_card_is_planned_as_today(update_world, planned):
    """Beside an applied model update, an accepted suggestion of another kind and one of the same kind whose subject
    is no model update keep their pair and its hint."""
    world = update_world
    _complete(world, _update_result(world, plan=_plan(), pairs=[{"change": 0, "suggestion": world[planned]}]))

    result = _parse(world)

    assert result.brief["next_step"] == HINT.replace(ROOM, {"accepted": ROOM, "policy": POLICY}[planned])
    assert result.source_run_id is not None


def _input_from_before_the_upgrade(world):
    """Turn the open review task's stored input into one made before the upgrade: the model update item's data line
    loses its needs_card mark. Only this test rewrites a stored input, to stand for a review queued before the
    upgrade; the kernel never does."""
    mark = ',"needs_card":false'
    with _summary_board() as board:
        body = kanban_db.get_task(board, world["review_task"]).body
        assert body.count(mark) == 1
        with kanban_db.write_txn(board):
            board.execute("UPDATE tasks SET body=? WHERE id=?", (body.replace(mark, ""), world["review_task"]))
        old = kanban_db.get_task(board, world["review_task"]).body
    # The data holds no mark now, and nothing else changed: one line differs, the model update item's, by its mark.
    assert "needs_card" not in old.split("<<<BEGIN UNTRUSTED DATA", 1)[1]
    [(marked, unmarked)] = [pair for pair in zip(body.splitlines(), old.splitlines(), strict=True) if pair[0] != pair[1]]
    item = json.loads(marked[2:])
    assert item.pop("needs_card") is False and item["id"] == world["update"] and json.loads(unmarked[2:]) == item


def test_a_review_queued_before_the_upgrade_refuses_a_pair_for_an_accepted_model_update(update_world):
    """The plan of 2026-11-19 on an input made before the upgrade, whose model update item holds no needs_card mark:
    the suggestion's board row, a model update by parse_subject, refuses the pair with its own code."""
    world = update_world
    _input_from_before_the_upgrade(world)
    plan, pairs = _plan(_add("Move the planner to the new model")), [{"change": 0, "suggestion": world["update"]}]
    _complete(world, _update_result(world, plan=plan, pairs=pairs))

    with pytest.raises(review.ReviewRefused) as refused:
        _parse(world)

    assert refused.value.code == "review_plan_suggestion_needs_no_card"


def test_a_review_queued_before_the_upgrade_accepts_a_result_that_leaves_the_model_update_unplanned(update_world):
    """The result of 2026-11-19 on an input made before the upgrade: no pair for the applied model update, whose item
    holds no needs_card mark, and its class superseded by suggestions:<id>, the kernel's class from the suggestion's
    board row, a model update by parse_subject. Before the change this result was refused with
    review_class_evidence_required by the class rule at the end of _classify_review: a worker's class must be
    answered, stale, current or the kernel's own class, and the kernel's own class for the item with no mark was
    answered."""
    world = update_world
    update = world["update"]
    _input_from_before_the_upgrade(world)
    plan = _plan(_add(HALL), _add("Write down which model the planner keeps"))
    pairs = [{"change": 0, "suggestion": world["accepted"]}, {"change": 1, "suggestion": world["policy"]}]
    value = _update_result(world, plan=plan, pairs=pairs, classes={update: ("superseded", [f"suggestions:{update}"])})
    value["brief"]["what_changed"] = f"The practice model update is applied and needs no card. {ROOM} has no card yet."
    _complete(world, value)

    result = _parse(world)

    classes = {item["item"]: (item["class"], item["evidence"]) for item in result.classification}
    assert classes[update] == ("superseded", [f"suggestions:{update}"])
    for tid in (world["accepted"], world["policy"]):
        assert classes[tid] == ("answered", [f"suggestions:{tid}"])
    assert review.review_tick(NOW + 1) == 0
    with projects_db.connect_closing(world["root"] / "projects.db") as registry:
        stored = registry.execute(
            "SELECT classification FROM project_review_briefs WHERE project_id=?", (world["project"].id,),
        ).fetchone()[0]
    assert [(item["class"], item["evidence"]) for item in json.loads(stored) if item["item"] == update] == [
        ("superseded", [f"suggestions:{update}"])]


def test_the_instruction_plans_an_accepted_suggestion_only_when_its_item_does_not_say_needs_card_false(world):
    with _summary_board() as board:
        body = kanban_db.get_task(board, world["review_task"]).body
    instruction = " ".join(body.split("<<<BEGIN UNTRUSTED DATA")[0].split())

    [rule] = [sentence for sentence in instruction.split(". ") if "must plan" in sentence]
    assert "accepted suggestion with a null linked_card" in rule
    assert "only when its item does not hold needs_card false" in rule


def _deferred(board, project):
    deferred = _suggestion(board, project, "Print the visit badges", "badges")
    _decide(board, deferred, "deferred", "Not before the visit is confirmed.")
    return {"deferred": deferred}


@pytest.fixture
def deferred_world(root, ctx):
    return _world(root, ctx, _deferred)


def _stored_classes(world):
    with projects_db.connect_closing(world["root"] / "projects.db") as registry:
        stored = registry.execute(
            "SELECT classification FROM project_review_briefs WHERE project_id=?", (world["project"].id,),
        ).fetchone()[0]
    return {item["item"]: (item["class"], item["evidence"]) for item in json.loads(stored)}


def test_a_planned_accepted_suggestion_called_still_actionable_is_accepted_and_stored_answered(world):
    """The result of 2026-11-20: the review plans the accepted suggestion and calls it still actionable."""
    tid = world["accepted"]
    claim = {tid: ("still actionable", [f"suggestions:{tid}", f"tasks:{world['booked']}"])}
    _complete(world, _result(world, plan=_plan(), pairs=[{"change": 0, "suggestion": tid}], classes=claim))

    result = _parse(world)

    assert result.brief["next_step"] == HINT
    assert review.review_tick(NOW + 1) == 0
    assert _stored_classes(world)[tid] == ("answered", [f"suggestions:{tid}"])


def test_an_accepted_model_update_called_still_actionable_is_accepted_and_stored_superseded(update_world):
    """The result of 2026-11-19: no pair for the applied model update, which the review calls still actionable."""
    world = update_world
    update = world["update"]
    plan = _plan(_add(HALL), _add("Write down which model the planner keeps"))
    pairs = [{"change": 0, "suggestion": world["accepted"]}, {"change": 1, "suggestion": world["policy"]}]
    claim = {update: ("still actionable", [f"suggestions:{update}"])}
    _complete(world, _update_result(world, plan=plan, pairs=pairs, classes=claim))

    result = _parse(world)

    assert result.source_run_id is not None
    assert review.review_tick(NOW + 1) == 0
    assert _stored_classes(world)[update] == ("superseded", [f"suggestions:{update}"])


@pytest.mark.parametrize("which", ["rejected", "deferred"])
def test_a_rejected_or_deferred_suggestion_called_still_actionable_is_still_refused(deferred_world, which):
    world = deferred_world
    tid = world[which]
    claims = {world["deferred"]: ("answered", [f"suggestions:{world['deferred']}"]),
              tid: ("still actionable", [f"suggestions:{tid}"])}
    _complete(world, _result(world, classes=claims))

    with pytest.raises(review.ReviewRefused) as refused:
        _parse(world)

    assert refused.value.code == "review_class_evidence_required"


def test_an_accepted_suggestion_called_superseded_with_no_checkable_evidence_is_still_refused(world):
    tid = world["accepted"]
    _complete(world, _result(world, classes={tid: ("superseded", [f"suggestions:{tid}"])}))

    with pytest.raises(review.ReviewRefused) as refused:
        _parse(world)

    assert refused.value.code == "review_class_evidence_required"


def _closure(world):
    """The closure the review proposes for the delivered linked card, with its two required references."""
    linked, card = world["linked"], world["card"]
    return {"recommendation_id": linked, "card_id": card, "reason": "Lunch for the guests is ordered.",
            "evidence": [f"suggestions:{linked}", f"tasks:{card}"]}


def _delivered(world, suggestion, card):
    """What _delivered_match says of the suggestion's linked card, read from the frozen input and the live board."""
    with _summary_board() as board:
        sources, _cut = review._frozen_sources(kanban_db.get_task(board, world["review_task"]).body)
    [frozen] = [item for item in sources["tasks"] if item["id"] == card]
    with review._review_evidence_board(world["project"].id) as (board, _registry, _project):
        return review._delivered_match(board, world["project"].id, suggestion, frozen)


def _harvested(world):
    """The tick that harvests the completed result: the code of its refusal, None when the result was accepted."""
    return _harvested_at(world, NOW + 1)


def _harvested_at(world, now):
    """The same, by the tick at ``now``: the harvest of a later review or retry."""
    with _written_at(now):
        assert review.review_tick(now) == 0
    with projects_db.connect_closing(world["root"] / "projects.db") as registry:
        refusal = registry.execute(
            "SELECT last_refusal FROM project_review_state WHERE project_id=?", (world["project"].id,),
        ).fetchone()[0]
    return json.loads(refusal)["code"] if refusal else None


def _closure_rows(world):
    with _project_board(world["project"]) as board:
        return [tuple(row) for row in board.execute(
            "SELECT recommendation_id,card_id,card_state,closed_by,review_date FROM recommendation_closures")]


def _briefs(world):
    with projects_db.connect_closing(world["root"] / "projects.db") as registry:
        return registry.execute(
            "SELECT COUNT(*) FROM project_review_briefs WHERE project_id=?", (world["project"].id,),
        ).fetchone()[0]


# The refusal of a result that leaves out the closure of an eligible pair: an accepted suggestion whose linked card of
# the frozen input passes every check of the review's closures.
MISSING = "review_delivered_closure_missing"


def test_the_result_of_0605z_superseded_with_only_the_suggestion_reference_is_accepted_and_closes_the_suggestion(closure_world):
    """The result of 2026-11-21 06:05Z: superseded with suggestions:<id> alone, which the kernel computed as answered."""
    world = closure_world
    linked, card = world["linked"], world["card"]
    assert _delivered(world, linked, card) == "done"
    _complete(world, _result(world, classes={linked: ("superseded", [f"suggestions:{linked}"])}, closures=[_closure(world)]))

    assert _harvested(world) is None
    assert _stored_classes(world)[linked] == ("superseded", [f"tasks:{card}"])
    assert _closure_rows(world) == [(linked, card, "done", "project-review", "2026-11-10")]


def test_a_delivered_linked_card_called_answered_is_stored_superseded_and_its_proposed_closure_is_written(closure_world):
    world = closure_world
    linked, card = world["linked"], world["card"]
    assert _delivered(world, linked, card) == "done"
    _complete(world, _result(world, classes={linked: ("answered", [f"suggestions:{linked}"])}, closures=[_closure(world)]))

    assert _harvested(world) is None
    assert _stored_classes(world)[linked] == ("superseded", [f"tasks:{card}"])
    assert _closure_rows(world) == [(linked, card, "done", "project-review", "2026-11-10")]


def test_a_delivered_linked_card_called_answered_with_no_proposed_closure_is_refused_while_closure_is_on(closure_world):
    world = closure_world
    linked, card = world["linked"], world["card"]
    assert _delivered(world, linked, card) == "done"
    _complete(world, _result(world, classes={linked: ("answered", [f"suggestions:{linked}"])}))

    assert _harvested(world) == MISSING
    assert _briefs(world) == 0
    assert _closure_rows(world) == []


def _open_card(board, project):
    badges = _suggestion(board, project, "Print the visit badges", "badges")
    _decide(board, badges, "accepted", "The guests need badges.")
    card = kanban_db.create_task(board, title="Print the badges for the guests", project_id=project.id,
                                 made_from_recommendation=badges)
    return {"badges": badges, "badges_card": card}


@pytest.fixture
def open_card_world(root, ctx):
    """The world above with one more accepted suggestion whose made-from card is still open, so not delivered. The
    closure setting is on and the catering card stays unfinished too, so no pair needs a closure."""
    return _world(root, ctx, _open_card, closure=True, link_delivered=False)


def test_an_accepted_suggestion_whose_linked_card_is_not_delivered_is_stored_answered_as_today(open_card_world):
    world = open_card_world
    badges = world["badges"]
    assert _delivered(world, badges, world["badges_card"]) is None
    _complete(world, _result(world, classes={badges: ("answered", [f"suggestions:{badges}"])}))

    assert _harvested(world) is None
    assert _stored_classes(world)[badges] == ("answered", [f"suggestions:{badges}"])
    assert _closure_rows(world) == []


def _retry_body(world):
    """The task body of the same day's retry, which the tick opens an hour after a refusal."""
    with _written_at(NOW + 1 + 3600):
        assert review.review_tick(NOW + 1 + 3600) == 1
    with projects_db.connect_closing(world["root"] / "projects.db") as registry:
        [task_id] = registry.execute(
            "SELECT open_task_id FROM project_review_state WHERE project_id=?", (world["project"].id,),
        ).fetchone()
    with _summary_board() as board:
        return kanban_db.get_task(board, task_id).body


def test_the_failing_run_answered_with_no_closure_for_its_eligible_pair_is_refused_with_the_retry_reason(closure_world):
    """The run of owner fact 1: closure on, one eligible pair, the class answered and an empty closure list."""
    world = closure_world
    linked, card = world["linked"], world["card"]
    assert _delivered(world, linked, card) == "done"
    _complete(world, _result(world, classes={linked: ("answered", [f"suggestions:{linked}"])}))

    assert _harvested(world) == MISSING
    assert _closure_rows(world) == []
    # The existing retry path: the next run of the same day is told what was missing.
    line = "Your last result for this date was refused: " + refusal_sentences(MISSING, {})
    assert "proposed_closures is missing a closure that the task instructions required." in line
    assert line in _retry_body(world).splitlines()


def test_the_same_run_with_one_valid_closure_for_its_eligible_pair_is_accepted_and_the_kernel_writes_the_row(closure_world):
    world = closure_world
    linked, card = world["linked"], world["card"]
    _complete(world, _result(world, classes={linked: ("answered", [f"suggestions:{linked}"])}, closures=[_closure(world)]))

    assert _harvested(world) is None
    assert _briefs(world) == 1
    assert _closure_rows(world) == [(linked, card, "done", "project-review", "2026-11-10")]


def test_an_unfinished_linked_card_makes_no_eligible_pair_so_an_empty_closure_list_is_accepted(root, ctx):
    world = _world(root, ctx, closure=True, link_delivered=False)
    linked, card = world["linked"], world["card"]
    assert _delivered(world, linked, card) is None
    _complete(world, _result(world))

    assert _harvested(world) is None
    assert _stored_classes(world)[linked] == ("answered", [f"suggestions:{linked}"])
    assert _closure_rows(world) == []


def _card_of_another_project(board, _project):
    # The kernel records no made-from link across Projects, so the done card moves to another Project afterwards.
    [(card,)] = board.execute("SELECT card_id FROM recommendation_made_from").fetchall()
    with kanban_db.write_txn(board):
        board.execute("UPDATE tasks SET project_id=? WHERE id=?", ("p_garden_plan", card))
    return {}


def test_a_linked_card_of_another_project_makes_no_eligible_pair_so_an_empty_closure_list_is_accepted(root, ctx):
    world = _world(root, ctx, _card_of_another_project, closure=True)
    linked, card = world["linked"], world["card"]
    with _summary_board() as board:
        sources, _cut = review._frozen_sources(kanban_db.get_task(board, world["review_task"]).body)
    assert [item["linked_card"] for item in sources["suggestions"] if item["id"] == linked] == [card]
    assert card not in {item["id"] for item in sources["tasks"]}
    _complete(world, _result(world))

    assert _harvested(world) is None
    assert _stored_classes(world)[linked] == ("answered", [f"suggestions:{linked}"])
    assert _closure_rows(world) == []


@pytest.mark.parametrize("proposed", [False, True], ids=["empty_list", "one_valid_closure"])
def test_a_result_made_stale_by_a_close_since_the_freeze_is_handled_by_the_stale_rule_and_writes_no_closure(
    closure_world, proposed,
):
    world = closure_world
    linked, card = world["linked"], world["card"]
    _complete(world, _result(world, classes={linked: ("answered", [f"suggestions:{linked}"])},
                             closures=[_closure(world)] if proposed else ()))
    # Another gateway's review closes the pair after the freeze: the suggestion's audit revision moves.
    with _written_at(NOW), _project_board(world["project"]) as board:
        row = board.execute("SELECT * FROM tasks WHERE id=?", (linked,)).fetchone()
        assert kanban_db.close_recommendation_delivered(
            board, linked, card, reason="Lunch is ordered.", review_date="2026-11-10",
            expected_lifecycle_version=kanban_db.recommendation_lifecycle_snapshot(row)["lifecycle_version"],
        )["status"] == "closed"

    # The existing stale rule: no failure, no refusal and no brief; one further review of the day opens.
    with _written_at(NOW + 1):
        assert review.review_tick(NOW + 1) == 1
    with projects_db.connect_closing(world["root"] / "projects.db") as registry:
        assert tuple(registry.execute(
            "SELECT failures,last_refusal FROM project_review_state WHERE project_id=?", (world["project"].id,),
        ).fetchone()) == (0, None)
    assert _briefs(world) == 0
    # Only the other review's closure: the stale result wrote none.
    with _project_board(world["project"]) as board:
        assert [tuple(row) for row in board.execute(
            "SELECT recommendation_id,reason,closed_at FROM recommendation_closures")] == [(linked, "Lunch is ordered.", NOW)]


def _more_delivered_links(board, project):
    """Three more accepted suggestions, each with its made-from card done: four eligible pairs with the catering one."""
    links = []
    for label, subject, title in (("Print the program", "program", "Print the visit program"),
                                  ("Book the bus", "bus", "Book a bus for the guests"),
                                  ("Set up the tables", "tables", "Set up the lunch tables")):
        tid = _suggestion(board, project, label, subject)
        _decide(board, tid, "accepted", "The visit needs it.")
        card = kanban_db.create_task(board, title=title, project_id=project.id, made_from_recommendation=tid)
        assert kanban_db.complete_task(board, card, summary="It is done.")
        links.append((tid, card))
    return {"links": links}


@pytest.mark.parametrize(("proposed", "refusal"), [(3, None), (2, MISSING)], ids=["three", "two"])
def test_with_four_eligible_pairs_three_valid_closures_are_accepted_and_two_are_refused(root, ctx, proposed, refusal):
    world = _world(root, ctx, _more_delivered_links, closure=True)
    pairs = [(world["linked"], world["card"]), *world["links"]]
    assert [_delivered(world, tid, card) for tid, card in pairs] == ["done"] * 4
    # Any three of the four meet the rule: these leave out the catering pair.
    chosen = pairs[1:1 + proposed]
    closures = [{"recommendation_id": tid, "card_id": card, "reason": "The linked work is done.",
                 "evidence": [f"suggestions:{tid}", f"tasks:{card}"]} for tid, card in chosen]
    claims = {tid: ("answered", [f"suggestions:{tid}"]) for tid, _card in world["links"]}
    _complete(world, _result(world, classes=claims, closures=closures))

    assert _harvested(world) == refusal
    written = [(tid, card, "done", "project-review", "2026-11-10") for tid, card in chosen]
    assert sorted(_closure_rows(world)) == (sorted(written) if refusal is None else [])


def test_with_closure_off_an_eligible_pair_needs_no_closure_and_an_empty_closure_list_is_accepted(world):
    linked, card = world["linked"], world["card"]
    assert _delivered(world, linked, card) == "done"
    _complete(world, _result(world, classes={linked: ("answered", [f"suggestions:{linked}"])}))

    assert _harvested(world) is None
    assert _stored_classes(world)[linked] == ("superseded", [f"tasks:{card}"])
    assert _closure_rows(world) == []


def _busy(*_args, **_kwargs):
    raise sqlite3.OperationalError("database is locked")


def test_a_stored_result_with_no_closure_for_its_eligible_pair_is_read_and_finished_as_today(world):
    """The shape of owner fact 1, stored while the closure setting was off; a busy board cut its finish short. With the
    setting on, the next tick finishes it through the existing read path: no refusal and no closure, its texts stay."""
    linked, card = world["linked"], world["card"]
    _complete(world, _result(world, classes={linked: ("answered", [f"suggestions:{linked}"])}))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(kanban_db, "archive_task", _busy)
        assert _harvested(world) is None
    stored = (_brief(world), _stored_classes(world))
    assert stored[1][linked] == ("superseded", [f"tasks:{card}"])
    with _summary_board() as board:
        assert kanban_db.get_task(board, world["review_task"]).status == "done"
    config = {"owner_review": {"enabled": True, "allowlist": [world["project"].id], "closure": True}}
    (world["root"] / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")

    with _written_at(NOW + 2):
        assert review.review_tick(NOW + 2) == 0

    with _summary_board() as board:
        assert kanban_db.get_task(board, world["review_task"]).status == "archived"
    with projects_db.connect_closing(world["root"] / "projects.db") as registry:
        assert tuple(registry.execute(
            "SELECT failures,last_refusal FROM project_review_state WHERE project_id=?", (world["project"].id,),
        ).fetchone()) == (0, None)
    assert (_brief(world), _stored_classes(world)) == stored
    assert _closure_rows(world) == []


# What the published instruction says of an eligible pair's closure. Owner rule 1: it says nothing of the owner's Undo.
MUST_PROPOSE = "must propose its closure"


def _published(task):
    with _summary_board() as board:
        return kanban_db.get_task(board, task).body


def _instruction(body):
    """The instruction part of a published task body, ahead of its data, on one line."""
    return " ".join(body.split("<<<BEGIN UNTRUSTED DATA")[0].split())


def test_with_closure_on_the_published_review_requires_the_closure_of_a_suggestion_with_no_closure_and_names_no_undo(
    closure_world,
):
    instruction = _instruction(_published(closure_world["review_task"]))

    assert MUST_PROPOSE in instruction
    assert "an accepted suggestion with no closure whose linked_card" in instruction
    assert "undo" not in instruction.lower()


def test_with_closure_off_the_published_review_requires_no_closure(world):
    instruction = _instruction(_published(world["review_task"]))

    assert "must propose" not in instruction
    assert "undo" not in instruction.lower()
    assert "Propose at most three closures." in instruction


def test_a_missing_closure_refusal_does_not_require_a_closure_of_the_retry_once_the_owner_turns_closure_off(
    closure_world,
):
    world = closure_world
    linked = world["linked"]
    claims = {linked: ("answered", [f"suggestions:{linked}"])}
    _complete(world, _result(world, classes=claims))
    assert _harvested(world) == MISSING
    config = {"owner_review": {"enabled": True, "allowlist": [world["project"].id], "closure": False}}
    (world["root"] / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")

    body = _retry_body(world)
    line = "Your last result for this date was refused: " + refusal_sentences(MISSING, {})
    assert "must propose" not in _instruction(body)
    assert line in body.splitlines()
    # The retry reason defers to the instructions of the task that reads it.
    assert "If these task instructions require closures" in line
    with projects_db.connect_closing(world["root"] / "projects.db") as registry:
        [retry] = registry.execute(
            "SELECT open_task_id FROM project_review_state WHERE project_id=?", (world["project"].id,),
        ).fetchone()
    _complete({**world, "review_task": retry}, _result(world, classes=claims))

    assert _harvested_at(world, NOW + 2 + 3600) is None
    assert _briefs(world) == 1
    assert _closure_rows(world) == []


def _closed_then_undone(world):
    """The first review closes the catering suggestion with its done card; the owner then undoes that closure."""
    linked, card = world["linked"], world["card"]
    _complete(world, _result(world, classes={linked: ("answered", [f"suggestions:{linked}"])}, closures=[_closure(world)]))
    assert _harvested(world) is None
    assert _closure_rows(world) == [(linked, card, "done", "project-review", "2026-11-10")]
    with _written_at(NOW + 2), _project_board(world["project"]) as board:
        [closed_at] = board.execute(
            "SELECT closed_at FROM recommendation_closures WHERE recommendation_id=?", (linked,),
        ).fetchone()
        assert kanban_db.undo_recommendation_closure(
            board, linked, actor="default", reason="The lunch order needs a check.", expected_closed_at=closed_at,
        )["status"] == "undone"


def _frozen_pair(world, task):
    """The catering suggestion and its card as the frozen input of ``task`` holds them."""
    sources, _cut = review._frozen_sources(_published(task))
    [suggestion] = [item for item in sources["suggestions"] if item["id"] == world["linked"]]
    [card] = [item for item in sources["tasks"] if item["id"] == world["card"]]
    return suggestion, card


def _live_closures(world):
    with _project_board(world["project"]) as board:
        return board.execute("SELECT COUNT(*) FROM recommendation_closures WHERE undone_at IS NULL").fetchone()[0]


@pytest.mark.parametrize(("proposed", "refusal"), [(False, None), (True, "review_closure_evidence_required")],
                         ids=["empty_list", "one_closure"])
def test_after_the_owners_undo_with_no_newer_delivery_the_next_review_needs_no_closure_of_the_still_done_card(
    closure_world, proposed, refusal,
):
    """The probe of the review: the owner undoes the closure and only comments on the still-done card."""
    world = closure_world
    linked, card = world["linked"], world["card"]
    _closed_then_undone(world)
    with _written_at(NOW + 3), _project_board(world["project"]) as board:
        kanban_db.add_comment(board, card, "default", "The caterer confirmed the order.")
    later = _next_review(world)

    suggestion, frozen_card = _frozen_pair(world, later)
    assert (suggestion["decision"], suggestion["closure"]["undone_at"], frozen_card["delivery_state"]) == (
        "accepted", NOW + 2, "done")
    assert "undo" not in _instruction(_published(later)).lower()
    _complete({**world, "review_task": later}, _result(
        world, classes={linked: ("answered", [f"suggestions:{linked}"])}, closures=[_closure(world)] if proposed else ()))

    assert _harvested_at(world, NOW + 86401) == refusal
    # The day's brief is stored next to the first day's only when the result is accepted.
    assert _briefs(world) == (2 if refusal is None else 1)
    assert _live_closures(world) == 0


@pytest.mark.parametrize("proposed", [False, True], ids=["empty_list", "one_closure"])
def test_after_the_owners_undo_a_newer_delivery_of_the_card_requires_no_closure_and_a_valid_one_is_still_written(
    closure_world, proposed,
):
    """Owner rule 1: the undone closure row leaves the suggestion out of the required closures; the existing checks
    still accept a proposed one."""
    world = closure_world
    linked, card = world["linked"], world["card"]
    _closed_then_undone(world)
    # The card is reopened and done again: a completed event follows the Undo.
    with _written_at(NOW + 3), _project_board(world["project"]) as board:
        with kanban_db.write_txn(board):
            board.execute("UPDATE tasks SET status='ready' WHERE id=?", (card,))
        assert kanban_db.complete_task(board, card, summary="Lunch is ordered again.")
    later = _next_review(world)

    suggestion, frozen_card = _frozen_pair(world, later)
    assert "completed" in [event["kind"] for event in frozen_card["events"]
                           if event["at"] > suggestion["closure"]["undone_at"]]
    _complete({**world, "review_task": later}, _result(
        world, classes={linked: ("answered", [f"suggestions:{linked}"])}, closures=[_closure(world)] if proposed else ()))

    assert _harvested_at(world, NOW + 86401) is None
    assert _closure_rows(world) == [(linked, card, "done", "project-review", "2026-11-11" if proposed else "2026-11-10")]
    assert _live_closures(world) == (1 if proposed else 0)


def _accepted_with_no_closure(world, later):
    """The published review ``later`` requires a closure and says nothing of Undo; its result with no proposal for the
    undone pair is accepted: no refusal, the day's brief is stored, and no new closure."""
    linked, card = world["linked"], world["card"]
    instruction = _instruction(_published(later))
    assert MUST_PROPOSE in instruction
    assert "undo" not in instruction.lower()
    _complete({**world, "review_task": later}, _result(world, classes={linked: ("answered", [f"suggestions:{linked}"])}))

    assert _harvested_at(world, NOW + 86401) is None
    assert _briefs(world) == 2
    assert _live_closures(world) == 0
    assert _closure_rows(world) == [(linked, card, "done", "project-review", "2026-11-10")]


def test_after_the_owners_undo_a_delivery_in_the_second_of_the_undo_requires_no_closure(closure_world):
    """Owner rule 1, first case of its proof: the card is done again in the same second as the Undo."""
    world = closure_world
    linked, card = world["linked"], world["card"]
    _closed_then_undone(world)
    with _written_at(NOW + 2), _project_board(world["project"]) as board:
        with kanban_db.write_txn(board):
            board.execute("UPDATE tasks SET status='ready' WHERE id=?", (card,))
        assert kanban_db.complete_task(board, card, summary="Lunch is ordered again.")
    later = _next_review(world)

    suggestion, frozen_card = _frozen_pair(world, later)
    assert (suggestion["decision"], suggestion["closure"]["undone_at"], frozen_card["delivery_state"]) == (
        "accepted", NOW + 2, "done")
    assert [event["at"] for event in frozen_card["events"] if event["kind"] == "completed"] == [NOW + 2]
    _accepted_with_no_closure(world, later)


def test_after_the_owners_undo_a_delivery_left_out_of_the_inputs_events_requires_no_closure(closure_world):
    """Owner rule 1, second case of its proof: twenty comments come first in the card's events of the next input."""
    world = closure_world
    linked, card = world["linked"], world["card"]
    _closed_then_undone(world)
    with _written_at(NOW + 3), _project_board(world["project"]) as board:
        for check in range(1, 21):
            kanban_db.add_comment(board, card, "default", f"Lunch order check {check}.")
        with kanban_db.write_txn(board):
            board.execute("UPDATE tasks SET status='ready' WHERE id=?", (card,))
        assert kanban_db.complete_task(board, card, summary="Lunch is ordered again.")
    later = _next_review(world)

    suggestion, frozen_card = _frozen_pair(world, later)
    assert (suggestion["decision"], suggestion["closure"]["undone_at"], frozen_card["delivery_state"]) == (
        "accepted", NOW + 2, "done")
    # The reader keeps 20 events of the card past the Project's event cursor: the comments, not the completion.
    assert [event["kind"] for event in frozen_card["events"]] == ["commented"] * 20
    # The live board holds that completion after the Undo, in the event order the kernel reads.
    with _project_board(world["project"]) as board:
        assert delivery_after_undo(board, linked, card)
    _accepted_with_no_closure(world, later)


def _stale_then_further_review(world, caplog, code):
    """The harvest of a stale result by the existing stale rule: no failure, no refusal, no brief and no closure. The
    same tick opens the day's one further review from a fresh freeze: its task."""
    with _written_at(NOW + 1):
        assert review.review_tick(NOW + 1) == 1
    assert f"stale result of Project {world['project'].id} task {world['review_task']} ({code})" in caplog.text
    with projects_db.connect_closing(world["root"] / "projects.db") as registry:
        failures, refusal, further = registry.execute(
            "SELECT failures,last_refusal,open_task_id FROM project_review_state WHERE project_id=?", (world["project"].id,),
        ).fetchone()
    assert (failures, refusal) == (0, None)
    assert _briefs(world) == 0
    assert _closure_rows(world) == []
    with _summary_board() as board:
        assert kanban_db.get_task(board, further).idempotency_key.endswith(":again")
    return further


def _failures(world):
    """The Project's count of failed reviews in a row."""
    with projects_db.connect_closing(world["root"] / "projects.db") as registry:
        return registry.execute(
            "SELECT failures FROM project_review_state WHERE project_id=?", (world["project"].id,),
        ).fetchone()[0]


def _closure_switched_on(world):
    """The owner switches the closure setting on after the review was published with it off, so without the rule."""
    assert MUST_PROPOSE not in _instruction(_published(world["review_task"]))
    config = {"owner_review": {"enabled": True, "allowlist": [world["project"].id], "closure": True}}
    (world["root"] / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")


def _comment_after_the_parse(world, monkeypatch, card):
    """A normal comment on ``card`` that lands after parse_review_result returns, before the fenced store."""
    parse = review.parse_review_result

    def parse_then_comment(*args, **kwargs):
        result = parse(*args, **kwargs)
        with _project_board(world["project"]) as board:
            kanban_db.add_comment(board, card, "default", "The caterer confirmed the order.")
        return result

    monkeypatch.setattr(review, "parse_review_result", parse_then_comment)


def test_a_review_published_with_closure_off_is_stale_once_the_owner_turns_closure_on_and_the_further_review_requires_it(
    world, caplog,
):
    """Owner rule 3, case one: the published instruction held no closure rule, so a result that the setting switched on
    after the publication would refuse for its missing closure is stale. The further review is frozen with the setting
    on, states the rule, and its closure is written."""
    linked, card = world["linked"], world["card"]
    _closure_switched_on(world)
    claims = {linked: ("answered", [f"suggestions:{linked}"])}
    _complete(world, _result(world, classes=claims))

    further = _stale_then_further_review(world, caplog, "review_closure_rule_unpublished")
    assert MUST_PROPOSE in _instruction(_published(further))
    _complete({**world, "review_task": further}, _result(world, classes=claims, closures=[_closure(world)]))

    assert _harvested_at(world, NOW + 2) is None
    assert _briefs(world) == 1
    assert _closure_rows(world) == [(linked, card, "done", "project-review", "2026-11-10")]


@pytest.mark.parametrize("case", ["one_valid_closure", "no_eligible_pair", "missing_card_evidence"])
def test_a_review_published_with_closure_off_and_harvested_with_closure_on_is_judged_as_on_main_unless_a_closure_is_missing(
    root, ctx, caplog, case,
):
    """Owner rule 3, point 4: only a result that the count check would refuse for a missing closure is stale. A valid
    proposal is stored and written, an input with no eligible pair stores its brief, and a proposal missing its card
    evidence is refused with its reason and one counted failure."""
    world = _world(root, ctx, link_delivered=case != "no_eligible_pair")
    linked, card = world["linked"], world["card"]
    _closure_switched_on(world)
    closures = {"one_valid_closure": [_closure(world)], "no_eligible_pair": [],
                "missing_card_evidence": [{**_closure(world), "evidence": [f"suggestions:{linked}"]}]}[case]
    _complete(world, _result(world, classes={linked: ("answered", [f"suggestions:{linked}"])}, closures=closures))

    refused = case == "missing_card_evidence"
    assert _harvested(world) == ("review_closure_evidence_required" if refused else None)
    assert "stale result" not in caplog.text
    assert (_failures(world), _briefs(world)) == ((1, 0) if refused else (0, 1))
    written = [(linked, card, "done", "project-review", "2026-11-10")]
    assert _closure_rows(world) == (written if case == "one_valid_closure" else [])


def test_a_review_published_with_closure_on_writes_no_closure_once_the_owner_turns_closure_off(closure_world):
    """Owner rule 2, point 4: the proof of the pair is unchanged, so the result is accepted, and the live setting
    still decides each write."""
    world = closure_world
    linked = world["linked"]
    config = {"owner_review": {"enabled": True, "allowlist": [world["project"].id], "closure": False}}
    (world["root"] / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    _complete(world, _result(world, classes={linked: ("answered", [f"suggestions:{linked}"])}, closures=[_closure(world)]))

    assert _harvested(world) is None
    with projects_db.connect_closing(world["root"] / "projects.db") as registry:
        assert registry.execute(
            "SELECT failures FROM project_review_state WHERE project_id=?", (world["project"].id,),
        ).fetchone()[0] == 0
    assert _briefs(world) == 1
    assert _closure_rows(world) == []


@pytest.mark.parametrize(("claimed", "evidence"), [("answered", "suggestions:{linked}"), ("superseded", "tasks:{card}")],
                         ids=["answered", "superseded"])
def test_a_comment_on_the_done_card_since_the_freeze_makes_the_result_stale_and_the_further_review_writes_its_closure(
    closure_world, caplog, claimed, evidence,
):
    """Owner rule 3, case two: the result holds the required proposal, and a normal comment on the still-done linked
    card after publication moves its event revision, so the proof of the pair differs from the frozen one. The result
    is stale, not refused; the further review is frozen with the new revision, and its closure is written."""
    world = closure_world
    linked, card = world["linked"], world["card"]
    claims = {linked: (claimed, [evidence.format(linked=linked, card=card)])}
    _complete(world, _result(world, classes=claims, closures=[_closure(world)]))
    with _written_at(NOW), _project_board(world["project"]) as board:
        kanban_db.add_comment(board, card, "default", "The caterer confirmed the order.")
        assert kanban_db.get_task(board, card).status == "done"
    assert _delivered(world, linked, card) is None

    further = _stale_then_further_review(world, caplog, "review_delivery_state_changed")
    _complete({**world, "review_task": further}, _result(world, classes=claims, closures=[_closure(world)]))

    assert _harvested_at(world, NOW + 2) is None
    assert _briefs(world) == 1
    assert _closure_rows(world) == [(linked, card, "done", "project-review", "2026-11-10")]


def test_a_comment_on_the_done_card_since_the_freeze_stores_a_result_with_no_proposal_and_a_later_review_closes_it(
    closure_world, caplog,
):
    """Owner rule 3, point 4: the stale rule checks only the result's own proposals. The card is no longer proven
    delivered, so the brief is stored with no closure, as on main; the next day's review closes it."""
    world = closure_world
    linked, card = world["linked"], world["card"]
    claims = {linked: ("answered", [f"suggestions:{linked}"])}
    _complete(world, _result(world, classes=claims))
    with _written_at(NOW), _project_board(world["project"]) as board:
        kanban_db.add_comment(board, card, "default", "The caterer confirmed the order.")
    assert _delivered(world, linked, card) is None

    assert _harvested(world) is None
    assert "stale result" not in caplog.text
    assert (_failures(world), _briefs(world), _closure_rows(world)) == (0, 1, [])
    later = _next_review(world)
    _complete({**world, "review_task": later}, _result(world, classes=claims, closures=[_closure(world)]))

    assert _harvested_at(world, NOW + 86401) is None
    assert _briefs(world) == 2
    assert _closure_rows(world) == [(linked, card, "done", "project-review", "2026-11-11")]


@pytest.mark.parametrize("timing", ["before_the_harvest", "after_the_parse"])
def test_a_comment_on_the_unproposed_fourth_card_keeps_the_three_proposed_closures_and_the_brief(
    root, ctx, monkeypatch, caplog, timing,
):
    """Owner rule 3, case two: a pair the result did not propose is never checked by the stale rule, neither before the
    parse nor at the fenced final read, so three valid closures of the cap are stored and written."""
    world = _world(root, ctx, _more_delivered_links, closure=True)
    closures = [{"recommendation_id": tid, "card_id": card, "reason": "The linked work is done.",
                 "evidence": [f"suggestions:{tid}", f"tasks:{card}"]} for tid, card in world["links"]]
    claims = {tid: ("answered", [f"suggestions:{tid}"]) for tid, _card in world["links"]}
    _complete(world, _result(world, classes=claims, closures=closures))
    if timing == "before_the_harvest":
        with _written_at(NOW), _project_board(world["project"]) as board:
            kanban_db.add_comment(board, world["card"], "default", "The caterer confirmed the order.")
    else:
        _comment_after_the_parse(world, monkeypatch, world["card"])

    assert _harvested(world) is None
    assert "stale result" not in caplog.text
    assert (_failures(world), _briefs(world)) == (0, 1)
    assert sorted(_closure_rows(world)) == sorted(
        (tid, card, "done", "project-review", "2026-11-10") for tid, card in world["links"])


@pytest.mark.parametrize("closure", [False, True], ids=["switched_off", "left_on"])
def test_a_comment_on_the_linked_card_after_the_parse_makes_the_required_proposal_stale_at_the_fenced_read(
    closure_world, monkeypatch, caplog, closure,
):
    """Owner rule 3, case two at the fenced final read: the task published the rule and the result holds the required
    proposal, so a proof that changes after the parse makes it stale, whatever the live closure setting."""
    world = closure_world
    linked = world["linked"]
    config = {"owner_review": {"enabled": True, "allowlist": [world["project"].id], "closure": closure}}
    (world["root"] / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    _complete(world, _result(world, classes={linked: ("answered", [f"suggestions:{linked}"])}, closures=[_closure(world)]))
    _comment_after_the_parse(world, monkeypatch, world["card"])

    _stale_then_further_review(world, caplog, "review_delivery_state_changed")


def _unassigned_done_card(board, _project):
    """A done work card with no Project assignment: the frozen reader's row scope holds it."""
    card = kanban_db.create_task(board, title="Print the name badges")
    assert kanban_db.complete_task(board, card, summary="The badges are printed.")
    return {"unassigned": card}


@pytest.mark.parametrize("case", ["unassigned_done_card", "comment_without_the_rule", "comment_after_no_card_evidence"])
def test_owner_rule_3_point_6_an_optional_or_invalid_proposal_is_refused_with_its_reason_and_one_counted_failure(
    root, ctx, case,
):
    """Owner rule 3, points 4 and 6: a proposal that is not the required one of a published rule is judged as on main,
    also when it names an unchanged done card with no Project, or when a normal comment lands on its card."""
    world = _world(root, ctx, _unassigned_done_card, closure=case != "comment_without_the_rule")
    linked, card, unassigned = world["linked"], world["card"], world["unassigned"]
    sources, _cut = review._frozen_sources(_published(world["review_task"]))
    assert [item["delivery_state"] for item in sources["tasks"] if item["id"] == unassigned] == ["done"]
    proposal = {
        "unassigned_done_card": {"recommendation_id": world["accepted"], "card_id": unassigned,
                                 "reason": "The badges are printed.",
                                 "evidence": [f"suggestions:{world['accepted']}", f"tasks:{unassigned}"]},
        "comment_without_the_rule": _closure(world),
        "comment_after_no_card_evidence": {**_closure(world), "evidence": [f"suggestions:{linked}"]},
    }[case]
    _complete(world, _result(world, classes={linked: ("answered", [f"suggestions:{linked}"])}, closures=[proposal]))
    if case != "unassigned_done_card":
        with _written_at(NOW), _project_board(world["project"]) as board:
            kanban_db.add_comment(board, card, "default", "The caterer confirmed the order.")

    assert _harvested(world) == "review_closure_evidence_required"
    assert _failures(world) == 1
    assert _briefs(world) == 0
    assert _closure_rows(world) == []


def test_a_close_and_undo_of_the_pair_since_the_freeze_makes_its_proposed_closure_stale_not_refused(closure_world, caplog):
    """Owner rule 2, point 2: the decision cursor covers only pending suggestions, so a close and its Undo since the
    freeze move only the accepted suggestion's audit revision. A result proposing the closure is stale, not refused."""
    world = closure_world
    linked, card = world["linked"], world["card"]
    _complete(world, _result(world, classes={linked: ("answered", [f"suggestions:{linked}"])}, closures=[_closure(world)]))
    with _written_at(NOW), _project_board(world["project"]) as board:
        row = board.execute("SELECT * FROM tasks WHERE id=?", (linked,)).fetchone()
        assert kanban_db.close_recommendation_delivered(
            board, linked, card, reason="Lunch is ordered.", review_date="2026-11-10",
            expected_lifecycle_version=kanban_db.recommendation_lifecycle_snapshot(row)["lifecycle_version"],
        )["status"] == "closed"
        assert kanban_db.undo_recommendation_closure(
            board, linked, actor="default", reason="The lunch order needs a check.", expected_closed_at=NOW,
        )["status"] == "undone"

    with _written_at(NOW + 1):
        assert review.review_tick(NOW + 1) == 1
    stale = "review_recommendation_state_changed"
    assert f"stale result of Project {world['project'].id} task {world['review_task']} ({stale})" in caplog.text
    with projects_db.connect_closing(world["root"] / "projects.db") as registry:
        assert tuple(registry.execute(
            "SELECT failures,last_refusal FROM project_review_state WHERE project_id=?", (world["project"].id,),
        ).fetchone()) == (0, None)
    assert _briefs(world) == 0


def _point_5_result(world):
    """The completed result obeys its published task: it proposes the closure only when the task requires it."""
    linked = world["linked"]
    proposes = MUST_PROPOSE in _instruction(_published(world["review_task"]))
    _complete(world, _result(world, classes={linked: ("answered", [f"suggestions:{linked}"])},
                             closures=[_closure(world)] if proposes else ()))
    return world


def _point_5_tick(world):
    """The harvest. Its return value differs between main and the repair, so only the Project's failure count, its
    refusal and the closures are asserted."""
    with _written_at(NOW + 1):
        review.review_tick(NOW + 1)
    with projects_db.connect_closing(world["root"] / "projects.db") as registry:
        failures, refusal = registry.execute(
            "SELECT failures,last_refusal FROM project_review_state WHERE project_id=?", (world["project"].id,),
        ).fetchone()
    assert failures == 0
    assert refusal is None
    assert _closure_rows(world) == []


def test_owner_rule_2_point_5_closure_switched_on_after_publication_counts_no_failure(world):
    """Owner rule 2, point 5: the review is published with closure off, the owner then switches closure on, and the
    result that obeys the published task is harvested."""
    config = {"owner_review": {"enabled": True, "allowlist": [world["project"].id], "closure": True}}
    (world["root"] / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    _point_5_tick(_point_5_result(world))


def test_owner_rule_2_point_5_new_event_on_the_linked_card_after_publication_counts_no_failure(closure_world):
    """Owner rule 2, point 5: the review is published with closure on, its result obeys the published task, and a
    normal comment on the still-done linked card follows before the harvest."""
    world = _point_5_result(closure_world)
    with _written_at(NOW), _project_board(world["project"]) as board:
        kanban_db.add_comment(board, world["card"], "default", "The caterer confirmed the order.")
    _point_5_tick(world)


def _handed_over(world, monkeypatch, value):
    """The worker completes the published review through the registered kanban_complete tool, under the environment
    the dispatcher injects (the pattern of test_owner_review_handover), and the hand-over accepts the result."""
    import model_tools
    import tools.kanban_tools  # noqa: F401

    with _summary_board() as board:
        task = kanban_db.claim_task(board, world["review_task"])
    assert task is not None and task.status == "running"
    (world["root"] / "profiles" / task.assignee).mkdir(parents=True, exist_ok=True)
    workspace = world["root"].parent / f"workspace-{task.id}"
    workspace.mkdir(exist_ok=True)
    captured = {}

    class _Proc:
        pid = 4242

    def _popen(cmd, *args, **kwargs):
        kwargs["stdout"].close()  # the worker log the dispatcher opened for the child
        captured["env"] = dict(kwargs["env"])
        return _Proc()

    with monkeypatch.context() as worker:
        worker.setattr(kanban_db, "_resolve_hermes_argv", lambda: ["hermes"])
        worker.setattr(subprocess, "Popen", _popen)
        assert kanban_db._default_spawn(task, str(workspace), board="project-summaries") == 4242
        env = captured["env"]
        assert env["HERMES_KANBAN_TASK"] == task.id and env["HERMES_KANBAN_BOARD"] == "project-summaries"
        for key in set(os.environ) - set(env):
            worker.delenv(key)
        for key, setting in env.items():
            if os.environ.get(key) != setting:
                worker.setenv(key, setting)
        done = json.loads(model_tools.handle_function_call(
            "kanban_complete", {"summary": "Reviewed the visit.", "metadata": {"project_review": value}}))
    assert done.get("ok") is True, done


def _commented(world):
    """One normal comment on the still-done linked card of the catering pair, after the hand-over."""
    with _written_at(NOW), _project_board(world["project"]) as board:
        kanban_db.add_comment(board, world["card"], "default", "The caterer confirmed the order.")
        assert kanban_db.get_task(board, world["card"]).status == "done"
    assert _delivered(world, world["linked"], world["card"]) is None


def _second_pair(board, project):
    """A second eligible pair besides the catering one, and an unchanged done card with no Project assignment."""
    tid = _suggestion(board, project, "Print the program", "program")
    _decide(board, tid, "accepted", "The visit needs it.")
    card = kanban_db.create_task(board, title="Print the visit program", project_id=project.id,
                                 made_from_recommendation=tid)
    assert kanban_db.complete_task(board, card, summary="It is done.")
    return {"second": (tid, card), **_unassigned_done_card(board, project)}


def _proposal(tid, card, evidence=None):
    return {"recommendation_id": tid, "card_id": card, "reason": "The linked work is done.",
            "evidence": evidence or [f"suggestions:{tid}", f"tasks:{card}"]}


FAULTS = {"unassigned_done_card": "review_closure_evidence_required",
          "missing_evidence": "review_closure_evidence_required",
          "duplicate": "review_closure_evidence_required",
          "unproved_class": "review_class_evidence_required"}


def _mixed_result(world, fault):
    """The valid required proposal of the catering pair, then the second pair, with one independent fault of an
    unchanged entry: the refusal of main."""
    (tid, card), accepted = world["second"], world["accepted"]
    claims = {tid: ("answered", [f"suggestions:{tid}"])}
    closures = {
        "unassigned_done_card": [_proposal(tid, card), _proposal(accepted, world["unassigned"])],
        "missing_evidence": [_proposal(tid, card, [f"suggestions:{tid}"])],
        "duplicate": [_proposal(tid, card), _proposal(tid, card)],
        "unproved_class": [_proposal(tid, card)],
    }[fault]
    if fault == "unproved_class":
        claims[accepted] = ("superseded", [f"suggestions:{accepted}"])
    return _result(world, classes=claims, closures=[_closure(world), *closures])


def _refused_once(world, caplog, code):
    """The harvest records the refusal's reason and one counted failure, and stores no brief and no closure."""
    assert _harvested(world) == code
    assert "stale result" not in caplog.text
    assert (_failures(world), _briefs(world), _closure_rows(world)) == (1, 0, [])


@pytest.mark.parametrize("fault", list(FAULTS))
def test_owner_rule_4_a_changed_required_proof_keeps_the_independent_refusal_of_a_mixed_result(
    root, ctx, monkeypatch, caplog, fault,
):
    """Owner rule 4: the proof of the required pair changed after the publication, and an unchanged entry of the same
    result is wrong. The ordinary validation comes first, so the result keeps that refusal and its counted failure."""
    world = _world(root, ctx, _second_pair, closure=True)
    _handed_over(world, monkeypatch, _mixed_result(world, fault))
    _commented(world)

    _refused_once(world, caplog, FAULTS[fault])


@pytest.mark.parametrize("fault", list(FAULTS))
def test_owner_rule_4_the_unchanged_control_of_each_mixed_result_is_refused_as_on_main(
    root, ctx, monkeypatch, caplog, fault,
):
    world = _world(root, ctx, _second_pair, closure=True)
    _handed_over(world, monkeypatch, _mixed_result(world, fault))

    _refused_once(world, caplog, FAULTS[fault])


def test_owner_rule_4_a_changed_required_proof_alone_is_stale_with_no_counted_failure(closure_world, monkeypatch, caplog):
    world = closure_world
    linked = world["linked"]
    _handed_over(world, monkeypatch, _result(world, classes={linked: ("answered", [f"suggestions:{linked}"])},
                                             closures=[_closure(world)]))
    _commented(world)

    _stale_then_further_review(world, caplog, "review_delivery_state_changed")


def test_owner_rule_4_the_unchanged_valid_result_stores_one_brief_and_writes_one_closure(closure_world, monkeypatch):
    world = closure_world
    linked, card = world["linked"], world["card"]
    _handed_over(world, monkeypatch, _result(world, classes={linked: ("answered", [f"suggestions:{linked}"])},
                                             closures=[_closure(world)]))

    assert _harvested(world) is None
    assert (_failures(world), _briefs(world)) == (0, 1)
    assert _closure_rows(world) == [(linked, card, "done", "project-review", "2026-11-10")]


def test_owner_rule_4_the_fenced_reads_missing_closure_refusal_keeps_its_reason_when_the_required_proof_changed(
    root, ctx, monkeypatch, caplog,
):
    """The changed pair counts as eligible and proposed, as at the freeze; the unchanged second pair is left out."""
    world = _world(root, ctx, _second_pair, closure=True)
    tid, _card = world["second"]
    _handed_over(world, monkeypatch, _result(world, classes={tid: ("answered", [f"suggestions:{tid}"])},
                                             closures=[_closure(world)]))
    _commented(world)

    _refused_once(world, caplog, MISSING)


def test_owner_rule_4_a_changed_required_proof_within_the_cap_of_three_is_stale_and_not_a_missing_closure(
    root, ctx, monkeypatch, caplog,
):
    """Four eligible pairs: the result proposes the changed catering pair and two unchanged ones, the cap of three."""
    world = _world(root, ctx, _more_delivered_links, closure=True)
    claims = {tid: ("answered", [f"suggestions:{tid}"]) for tid, _card in world["links"]}
    closures = [_closure(world), *(_proposal(tid, card) for tid, card in world["links"][:2])]
    _handed_over(world, monkeypatch, _result(world, classes=claims, closures=closures))
    _commented(world)

    _stale_then_further_review(world, caplog, "review_delivery_state_changed")


def _pending_delivered(board, project):
    """A pending suggestion with a delivered card made from it, and the accepted catering card left undelivered."""
    pending = _suggestion(board, project, "Print the visitor badges", "badges")
    card = kanban_db.create_task(board, title="Print the visitor badges", project_id=project.id,
                                 made_from_recommendation=pending)
    assert kanban_db.complete_task(board, card, summary="The badges are printed.")
    return {"pending": pending, "pending_card": card}


def _published_class(instruction, decision, suggestion):
    """The class and evidence the published step 5 asks for an ``decision`` suggestion with a live closure, read from
    the instruction text alone: the one sentence of step 5 about a live closure that names the decision must be exactly
    the clause pairing the class with its sole ``suggestions:<id>`` reference; only the old generic wording, a sentence
    naming no decision plus the next, is read the same way as one complete clause."""
    step5 = instruction.split(" 5. ", 1)[1].split(" 6. ", 1)[0]
    sentences = re.split(r"(?<=\.)\s+", step5)
    named = [i for i, text in enumerate(sentences) if "live closure" in text and decision in text]
    anonymous = [i for i, text in enumerate(sentences) if "live closure" in text
                 and not {"accepted", "pending"} & set(re.findall(r"[a-z]+", text.lower()))]
    if named:
        clause = " ".join(sentences[i] for i in named)
        shape = (rf"For an? {decision} suggestion with a live closure, ask for (answered|superseded) "
                 r"with (suggestions:<id>) as its evidence\.")
    else:
        [index] = anonymous[:1] or pytest.fail(f"step 5 says nothing of a live closure of a {decision} suggestion")
        clause = " ".join(sentences[index:index + 2])
        shape = r"A live closure makes its suggestion (answered|superseded)\. Use (suggestions:<id>) as its evidence\."
    match = re.fullmatch(shape, clause) or pytest.fail(f"step 5 has a live closure rule of another shape: {clause!r}")
    return match.group(1), [match.group(2).replace("<id>", suggestion)]


_RULE_ACCEPTED = "For an accepted suggestion with a live closure, ask for answered with suggestions:<id> as its evidence."
_RULE_PENDING = "For a pending suggestion with a live closure, ask for superseded with suggestions:<id> as its evidence."
_OLD_GENERIC = "A live closure makes its suggestion superseded. Use suggestions:<id> as its evidence."


def _published_text():
    return " ".join(review.INSTRUCTION.split())


def _step5_with(rules):
    return f"4. Include a title. 5. Classify every suggestion. {rules} 6. Return null."


def test_owner_rule_published_class_reads_the_class_and_reference_of_the_real_instruction():
    text = _published_text()
    assert _RULE_ACCEPTED in text and _RULE_PENDING in text
    assert _published_class(text, "accepted", "s1") == ("answered", ["suggestions:s1"])
    assert _published_class(text, "pending", "s2") == ("superseded", ["suggestions:s2"])


@pytest.mark.parametrize("decision, rule", [("accepted", _RULE_ACCEPTED), ("pending", _RULE_PENDING)])
@pytest.mark.parametrize("wrong", ["tasks:<id> as its evidence instead of suggestions:<id>.", "tasks:<id> as its evidence."])
def test_owner_rule_published_class_fails_on_a_wrong_reference_wording_for_each_decision(decision, rule, wrong):
    reworded = rule.replace("suggestions:<id> as its evidence.", wrong)
    assert reworded != rule
    text = _published_text().replace(rule, reworded)
    with pytest.raises(pytest.fail.Exception):
        _published_class(text, decision, "s1")


def test_owner_rule_published_class_fails_when_both_published_rules_name_tasks_instead_of_suggestions():
    text = _published_text().replace("with suggestions:<id> as its evidence", "with tasks:<id> as its evidence instead of suggestions:<id>")
    assert text.count("instead of suggestions:<id>") == 2
    for decision in ("accepted", "pending"):
        with pytest.raises(pytest.fail.Exception):
            _published_class(text, decision, "s1")


@pytest.mark.parametrize("rules", [
    "For an accepted suggestion with a live closure, ask for answered with tasks:<id> as its evidence.",
    "For an accepted suggestion with a live closure, ask for stale with suggestions:<id> as its evidence.",
    "For an accepted suggestion with a live closure, ask for answered with suggestions:<id> and tasks:<id> as its evidence.",
    "For an accepted suggestion with a live closure, ask for answered with suggestions:<id> as its evidence instead of tasks:<id>.",
    "For a pending suggestion with a live closure, ask for answered with suggestions:<id> as its evidence.",
    "",
])
def test_owner_rule_published_class_fails_on_a_tasks_only_reference_a_foreign_class_extra_text_or_a_missing_rule(rules):
    with pytest.raises(pytest.fail.Exception):
        _published_class(_step5_with(rules), "accepted", "s1")


def test_owner_rule_published_class_still_reads_the_old_generic_wording_as_one_complete_clause():
    for decision in ("accepted", "pending"):
        assert _published_class(_step5_with(_OLD_GENERIC), decision, "s1") == ("superseded", ["suggestions:s1"])
    for wrong in ("A live closure makes its suggestion superseded. Use tasks:<id> as its evidence.",
                  "A live closure makes its suggestion superseded. Use tasks:<id> as its evidence instead of suggestions:<id>.",
                  "A live closure makes its suggestion superseded. Use suggestions:<id> as its evidence or tasks:<id>.",
                  "A live closure makes its suggestion superseded."):
        with pytest.raises(pytest.fail.Exception):
            _published_class(_step5_with(wrong), "accepted", "s1")


def _two_dates(world, subject, *, first, decision):
    """Day one saves a brief and the closure; day two answers as its published instruction asks."""
    claims = {tid: ("answered", [f"suggestions:{tid}"]) for tid in (world.get("pending"),) if tid}
    claims.update(first)
    closure = _closure(world) if subject == world["linked"] else {
        "recommendation_id": subject, "card_id": world["pending_card"], "reason": "The badges are printed.",
        "evidence": [f"suggestions:{subject}", f"tasks:{world['pending_card']}"]}
    _complete(world, _result(world, classes=claims, closures=[closure]))
    assert _harvested(world) is None
    assert _briefs(world) == 1
    [(_, card, _, _, first_date)] = [row for row in _closure_rows(world) if row[0] == subject]
    assert first_date == "2026-11-10"
    assert _live_closures(world) == 1

    later = _next_review(world)
    sources, _cut = review._frozen_sources(_published(later))
    [suggestion] = [item for item in sources["suggestions"] if item["id"] == subject]
    assert (suggestion["decision"], suggestion["closure"]["undone_at"]) == (decision, None)
    assert card not in {item["id"] for item in sources["tasks"]}
    asked, evidence = _published_class(_instruction(_published(later)), decision, subject)
    claims = {tid: ("answered", [f"suggestions:{tid}"]) for tid in (world["accepted"], world["linked"], world["rejected"],
                                                                   world.get("pending")) if tid}
    claims[subject] = (asked, evidence)
    _complete({**world, "review_task": later}, _result(world, classes=claims))
    assert _harvested_at(world, NOW + 86401) is None
    assert _briefs(world) == 2
    assert _closure_rows(world) == [(subject, card, "done", "project-review", "2026-11-10")]
    assert _live_closures(world) == 1
    return asked, _stored_classes_on(world, "2026-11-11")[subject]


def _stored_classes_on(world, review_date):
    with projects_db.connect_closing(world["root"] / "projects.db") as registry:
        stored = registry.execute(
            "SELECT classification FROM project_review_briefs WHERE project_id=? AND review_date=?",
            (world["project"].id, review_date)).fetchone()[0]
    return {item["item"]: (item["class"], item["evidence"]) for item in json.loads(stored)}


def test_the_later_review_asks_answered_with_its_suggestion_reference_for_an_accepted_suggestion_with_a_live_closure(
    closure_world,
):
    """Two Vienna dates: the first closes the catering suggestion, the second finds its done card past the cursor."""
    world = closure_world
    linked = world["linked"]
    first = {linked: ("answered", [f"suggestions:{linked}"])}
    asked, stored = _two_dates(world, linked, first=first, decision="accepted")

    assert asked == "answered"
    assert stored == ("answered", [f"suggestions:{linked}"])


def test_the_later_review_still_asks_superseded_with_its_suggestion_reference_for_a_pending_suggestion_with_a_live_closure(
    root, ctx,
):
    world = _world(root, ctx, _pending_delivered, closure=True, link_delivered=False)
    pending = world["pending"]
    first = {pending: ("superseded", [f"tasks:{world['pending_card']}"])}
    asked, stored = _two_dates(world, pending, first=first, decision="pending")

    assert asked == "superseded"
    assert stored == ("superseded", [f"suggestions:{pending}"])
