"""The review return: a published head H whose required review cards are all done, and on which the reviewer
bot's latest review of one of them requests changes, returns its work to the source card's builder through one
continuation card, its branch at H. Real boards and git; GitHub is the real transport with only its exchange and
App token replaced by a table (the world of test_kanban_delivery_auto_merge.py), so every call passes the allowlist."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from tests.hermes_cli import test_kanban_delivery_review_cards as review_cards
from tests.hermes_cli.test_kanban_delivery import (  # noqa: F401  (board is a fixture)
    IMPLEMENTER, REVIEWER, _approve, _git, board,
)
from tests.hermes_cli.test_kanban_delivery_auto_merge import (  # noqa: F401  (armed is a fixture)
    OTHER, _arms, _done, _lenses, _published_as, _reviews, armed,
)
from tests.hermes_cli.test_kanban_delivery_github import REPO
from tests.hermes_cli.test_kanban_delivery_publish_step import _events, _tick
from tests.hermes_cli.test_kanban_delivery_review_cards import (  # noqa: F401  (world is a fixture)
    _cards, _raw, _source, _state, world,
)

# The source card's continuation: its task_links child that is none of its review cards.
CONTINUED = ("SELECT * FROM tasks WHERE id IN (SELECT child_id FROM task_links WHERE parent_id = ?) "
             "AND idempotency_key IS NULL")
KEPT = ("owned_paths", "risk_tier", "execution_tier", "requires_review")
BUILDER = "raphael-claude-worker"
# Owner rule 3 of round 3: a source card _governed sealed, then left so that no lock binds its route for its builder,
# beside the start of the reason its continuation parks with: governed by its lock alone, with no tier, or by a blank
# tier alone, which create_task strips; or owner receipt-bound on a model not admitted, on a provider with no model,
# or with no tier on an effort create_task refuses. ROUTE: the fields the continuation copies.
UNLOCKABLE = {"lock_only": ("execution_tier = NULL", "names no admitted"),
              "blank_tier": ("execution_tier = ' ', model_policy_lock = NULL", "names no admitted"),
              "unadmitted": ("owner_receipt_bound = 1, model_policy_lock = NULL, model_override = 'claude-unadmitted'",
                             "'claude-unadmitted'"),
              "provider_only": ("owner_receipt_bound = 1, model_policy_lock = NULL, model_override = NULL",
                                "is incomplete"),
              "unknown_effort": ("owner_receipt_bound = 1, execution_tier = NULL, model_policy_lock = NULL, "
                                 "reasoning_effort = 'not-admitted'", "names no admitted")}
ROUTE = ("owner_receipt_bound", "execution_tier", "provider_override", "model_override", "reasoning_effort")


def _branch(tid, head):
    """Owner rule 2: the continuation's branch, named from the source card id and H only."""
    return f"delivery-return/{tid}-{head[:12]}"


def _registered(db, tid, folder, home=None, project="delivery-project"):
    """The source card of ``project``, whose primary folder in the project registry of ``home`` (the profile's
    own when None) is ``folder``: the continuation's repository under the owner's rule of round 2."""
    from hermes_cli import projects_db

    with projects_db.connect_closing(home and home / "projects.db") as registry:
        if projects_db.get_project(registry, project) is None:
            projects_db.create_project(registry, name=project, id=project, primary_path=str(folder))
    _raw(db, "UPDATE tasks SET project_id = ? WHERE id = ?", project, tid)


def _ready(world, tier=2, name="feature"):
    """H published, its source card of the project whose primary folder is the repository."""
    kb, root, repo, gh = world
    tid, head = review_cards._ready(world, tier, name)
    _registered(kb.kanban_db_path(), tid, repo)
    return tid, head


def _clone(repo, name, repository=REPO):
    """A clone of the repository beside it, so holding H, its origin naming ``repository``."""
    _git(repo.parent, "clone", "-q", str(repo), name)
    _git(repo.parent / name, "remote", "set-url", "origin", f"https://github.com/{repository}.git")
    return repo.parent / name


def _governed(kb, tid, tier):
    """The source card sealed on its builder's admitted route for execution tier ``tier`` at its risk tier's
    effort, its accepted handover naming raphael-claude-worker as its builder. Returns the model and effort."""
    from hermes_cli.kanban_risk_tier import pinned_reasoning_effort
    from plugins.dashboard_auth.raphael_workspace import model_policy

    db = kb.kanban_db_path()
    route = model_policy.task_assignment_for(BUILDER, "anthropic", tier)
    effort = pinned_reasoning_effort(_raw(db, "SELECT risk_tier FROM tasks WHERE id = ?", tid)[0]["risk_tier"], None)
    _raw(db, "UPDATE tasks SET assignee = ?, execution_tier = ?, provider_override = ?, model_override = ?, "
         "reasoning_effort = ?, model_policy_lock = ? WHERE id = ?", BUILDER, tier, route.provider, route.model,
         effort, kb.mint_policy_lock(BUILDER, route.provider, route.model, effort, tier), tid)
    _raw(db, "UPDATE task_events SET payload = json_set(payload, '$.implementer', ?) "
         "WHERE task_id = ? AND kind = 'review_requested'", BUILDER, tid)
    return route.model, effort


def _held(kb, tid, card, returned, why):
    """Owner rule 3 of round 3: the continuation ``card`` of the governed source card ``tid`` is created parked with
    the reason, starting ``why``, that the return event ``returned`` names. It keeps the source's ROUTE as it is, a
    provider with no model included, and, of a source governed by its lock alone, that lock, which binds no route
    with no tier. So the kernel's own predicate holds it governed: its route authority fails for that reason, and
    an unapproved route edit and an unblock without route approval are refused, so it stays parked."""
    db = kb.kanban_db_path()
    (source,) = _raw(db, "SELECT * FROM tasks WHERE id = ?", tid)
    parked = [json.loads(event["payload"])["detail"] for event in _raw(
        db, "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'model_route_unapproved'", card["id"])]
    assert (card["status"], card["block_kind"], returned["rework"]) == ("blocked", "needs_input", card["id"])
    assert parked == [returned["parked"]] and returned["parked"].startswith(f"policy-locked route {why}")
    alone = not (source["execution_tier"] or source["owner_receipt_bound"])
    assert [card[key] for key in ROUTE] == [source[key] for key in ROUTE]
    assert card["model_policy_lock"] == (source["model_policy_lock"] if alone else None)
    conn = kb.connect()
    try:
        assert kb.task_is_policy_governed(card) and kb.route_authority_error(conn, card["id"]) == returned["parked"]
        with pytest.raises(RuntimeError, match="owner-governed"):
            kb.set_model_override(conn, card["id"], "claude-unapproved", "anthropic")
        assert kb.unblock_task(conn, card["id"]) is False
    finally:
        conn.close()
    assert _raw(db, "SELECT status, model_override FROM tasks WHERE id = ?", card["id"]) == [
        {"status": "blocked", "model_override": card["model_override"]}]


def _legacy(kb, tid):
    """The source card as sealed before the pins: owner receipt-bound at risk tier 2 with no pinned effort, on its
    builder's routine route at high, which the pin of a new card at that tier would move to max."""
    model = _governed(kb, tid, "routine")[0]
    _raw(kb.kanban_db_path(), "UPDATE tasks SET risk_tier = 2, owner_receipt_bound = 1, pinned_effort = NULL, "
         "reasoning_effort = 'high', model_policy_lock = ? WHERE id = ?",
         kb.mint_policy_lock(BUILDER, "anthropic", model, "high", "routine"), tid)


def _copied(kb, tid, continued, returned):
    """Owner rule 3 of round 3: the one continuation of the _legacy source card ``tid`` is ready on the source's
    ROUTE, effort included, with the very lock the source holds, which proves both routes, and no recorded pin;
    the one return event ``returned`` names it and parks nothing."""
    db = kb.kanban_db_path()
    (source,) = _raw(db, "SELECT * FROM tasks WHERE id = ?", tid)
    (card,) = continued
    assert ([payload["rework"] for payload in returned], "parked" in returned[0]) == ([card["id"]], False)
    copied = (*ROUTE, "model_policy_lock", "pinned_effort")
    assert (card["status"], [card[key] for key in copied]) == ("ready", [source[key] for key in copied])
    assert (card["reasoning_effort"], card["risk_tier"]) == ("high", 2)
    with kb.connect_closing() as conn:
        assert [kb.route_authority_error(conn, task) for task in (tid, card["id"])] == [None, None]


def _reviewed(kb, tid, tier):
    """The _governed source card of execution tier ``tier`` as its card review leaves it once that approves it: on
    its reviewer's route, raphael-verifier's on openai-codex, with that route's lock, so no lock binds that route for
    its builder; its accepted handover still names raphael-claude-worker as its builder. Returns the builder's model."""
    from plugins.dashboard_auth.raphael_workspace import model_policy

    model = _governed(kb, tid, tier)[0]
    route = model_policy.task_assignment_for(REVIEWER, "openai-codex", tier)
    _raw(kb.kanban_db_path(), "UPDATE tasks SET assignee = ?, provider_override = ?, model_override = ?, "
         "reasoning_effort = ?, model_policy_lock = ? WHERE id = ?", REVIEWER, route.provider, route.model,
         route.reasoning_effort, kb.mint_policy_lock(REVIEWER, route.provider, route.model, route.reasoning_effort,
                                                     tier), tid)
    return model


def _run(db, card, started, *findings):
    """A finished run of ``card`` that recorded ``findings``, as kanban_complete's metadata records them."""
    _raw(db, "INSERT INTO task_runs (task_id, profile, status, outcome, started_at, ended_at, metadata) "
         "VALUES (?, 'raphael-verifier', 'done', 'completed', ?, ?, ?)",
         card, started, started + 1, json.dumps({"findings": list(findings)}))


def _ran(db, card, profile, started, *route):
    """A finished run of ``card`` by ``profile``. Given its ``route``, provider, model and effort, its metadata
    carries the runtime receipt the kernel stamps on it from the worker session's own accounting; else none."""
    receipt = {"schema_version": 3, "engine": "hermes", "profile": profile, "route_evidence": "dominant-session-usage",
               **dict(zip(("provider", "model", "reasoning_effort"), route))}
    _raw(db, "INSERT INTO task_runs (task_id, profile, status, outcome, started_at, ended_at, metadata) "
         "VALUES (?, ?, 'done', 'completed', ?, ?, ?)", card, profile, started, started + 1,
         json.dumps({"worker_session_id": f"session-{started}", **({"runtime_receipt": receipt} if route else {})}))


def _returned(kb, tid):
    return [payload for kind, payload in _events(kb, tid)
            if kind == "delivery_review_waiting" and payload["code"] == "review_returned"]


def _branches(repo):
    return _git(repo, "branch", "--list", "wt/*", "delivery-return/*")


def _changes_requested(armed):
    """H's card done after its recorded runs; the bot's latest review on H of R12 requests changes, as R12's
    own handback recorded. The title has an internal prefix."""
    kb, root, repo, gh = armed
    db = kb.kanban_db_path()
    tid, head = _ready(armed)
    _raw(db, "UPDATE tasks SET title = 'B03 — build feature' WHERE id = ?", tid)
    _tick(kb)
    cards = {card["responsibility"]: card["id"] for card in _cards(kb)}
    _run(db, cards["R12"], 100, "an older finding")
    _run(db, cards["R12"], 200, "src/impl/feature.py: validate the input", {"severity": "high", "problem": "no check"})
    _done(db)
    _raw(db, "INSERT INTO task_events (task_id, kind, created_at) VALUES (?, 'changes_requested', 0)", cards["R12"])
    _reviews(gh, ("CHANGES_REQUESTED", head, cards["R12"]))
    return tid, head, cards


def _branching(monkeypatch, change):
    """The _run_git seam runs ``change`` once, as it makes the continuation's branch."""
    from hermes_cli import kanban_delivery

    run_git, changes = kanban_delivery._run_git, [change]

    def branching(workdir, *args):
        if args[:1] == ("branch",) and changes:
            changes.pop()()
        return run_git(workdir, *args)

    monkeypatch.setattr(kanban_delivery, "_run_git", branching)


def _checkout_elsewhere(kb, repo, tid, layout):
    """The source card's workspace: its branch checked out by git outside its repository, at an external path,
    there advanced one commit past H, or in an external folder named .worktrees; at an external path or under
    another clone's .worktrees, then removed by native cleanup with H reachable from a remote-tracking ref; or
    in the repository after git moved its Git directory to a separate folder. Returns it."""
    folder = repo.parent / "elsewhere" / (".worktrees" if layout == "dot_worktrees" else "")
    if layout == "other_clone":
        folder = _clone(repo, "clone") / ".worktrees"
    if layout == "separate_git_dir":
        _git(repo, "init", "-q", "--separate-git-dir", str(repo.parent / "gitdata"))
        folder = repo / ".worktrees"
    checkout = folder / tid
    _git(repo, "worktree", "add", str(checkout), _source(kb, tid)["branch_name"])
    _raw(kb.kanban_db_path(), "UPDATE tasks SET workspace_path = ? WHERE id = ?", str(checkout), tid)
    if layout == "advanced":
        _git(checkout, "commit", "--allow-empty", "-qm", "past H")
    if layout in ("removed", "other_clone"):
        _git(repo, "update-ref", f"refs/remotes/origin/delivery/{tid}", _git(checkout, "rev-parse", "HEAD"))
        with kb.connect_closing() as conn:
            kb._cleanup_workspace(conn, tid)
        assert not checkout.exists()
    return checkout


def _claimed_apart(kb, root, repo, tid, head, source):
    """The kernel claims the continuation in a worktree of its own, not ``source``, on its branch at H in the
    project's primary folder, the repository: Git's common directory is the repository's, H the recorded base."""
    (root / "profiles" / IMPLEMENTER).mkdir(parents=True)
    _tick(kb)
    (claimed,) = _raw(kb.kanban_db_path(), CONTINUED, tid)
    workspace = Path(claimed["workspace_path"])
    assert (claimed["status"], claimed["branch_name"], claimed["base_commit"]) == ("running", _branch(tid, head), head)
    assert workspace.resolve() != source.resolve() and _git(workspace, "rev-parse", "HEAD") == head
    assert _git(repo, "rev-parse", f"refs/heads/{_branch(tid, head)}") == head
    common = ("rev-parse", "--path-format=absolute", "--git-common-dir")
    assert _git(workspace, *common) == _git(repo, *common)


def test_a_returned_review_creates_one_claimable_continuation_with_its_findings_and_branch_at_h(armed):
    """Required behaviors 1 and 3 to 5: review_returned once for H and one ready continuation for the builder,
    with the source's paths, tiers and review requirement and the returned card's latest findings, its branch
    at H; nothing is sent to GitHub, a second pass makes nothing, and the claim's recorded base is H."""
    from hermes_cli.owner_workspace import owner_title

    kb, root, repo, gh = armed
    db = kb.kanban_db_path()
    tid, head, cards = _changes_requested(armed)

    _tick(kb)

    (card,) = _raw(db, CONTINUED, tid)
    (source,) = _raw(db, "SELECT * FROM tasks WHERE id = ?", tid)
    assert _returned(kb, tid) == [{"delivery_id": 1, "head": head, "pull_request_number": 41,
                                   "code": "review_returned", "cards": [cards["R12"]], "rework": card["id"]}]
    assert (card["assignee"], card["status"], card["title"]) == (IMPLEMENTER, "ready", owner_title(source["title"]))
    assert (source["title"], card["title"]) == ("B03 — build feature", "build feature")
    assert [card[key] for key in KEPT] == [source[key] for key in KEPT] == ['["src/impl"]', 2, None, 1]
    assert f"head {head} of pull request 41" in card["body"]
    assert f"Review card {cards['R12']}:\nsrc/impl/feature.py: validate the input\n" in card["body"]
    assert '"problem": "no check"' in card["body"] and "an older finding" not in card["body"]
    assert card["branch_name"] == _branch(tid, head) and _git(repo, "rev-parse", f"refs/heads/{_branch(tid, head)}") == head
    assert gh["writes"] == [] and {method for method, _ in gh["calls"]} == {"GET"}
    assert _state(kb, head) == "review_cards_created"
    events = _events(kb, tid)

    _tick(kb)

    assert (len(_raw(db, CONTINUED, tid)), _events(kb, tid), gh["writes"]) == (1, events, [])
    (root / "profiles" / IMPLEMENTER).mkdir(parents=True)
    _tick(kb)
    (claimed,) = _raw(db, CONTINUED, tid)
    assert (claimed["id"], claimed["status"], claimed["base_commit"]) == (card["id"], "running", head)
    assert _git(Path(claimed["workspace_path"]), "rev-parse", "HEAD") == head
    assert (_events(kb, tid), gh["writes"]) == (events, [])


def test_the_findings_are_bounded_to_8000_characters_in_all(armed):
    """Required behavior 3: the returned card's two findings of 6,000 characters each are cut to 8,000 in all, the
    first whole."""
    kb, root, repo, gh = armed
    db = kb.kanban_db_path()
    tid, head = _ready(armed)
    _tick(kb)
    cards = {card["responsibility"]: card["id"] for card in _cards(kb)}
    _run(db, cards["R12"], 100, "¶" * 6000, "§" * 6000)
    _done(db)
    _reviews(gh, *[("CHANGES_REQUESTED", head, card) for card in cards.values()])

    _tick(kb)

    (card,) = _raw(db, CONTINUED, tid)
    assert [payload["cards"] for payload in _returned(kb, tid)] == [[cards["R12"]]]
    findings = card["body"][card["body"].index(f"Review card {cards['R12']}:"):]
    assert len(findings) == 8000 and findings.count("¶") == 6000 and 0 < findings.count("§") < 2000


@pytest.mark.parametrize("case", ["approved", "approved_after_changes", "changes_by_another_account"])
def test_an_approving_review_creates_no_continuation(armed, case):
    """Safety rule 4: the bot's latest review of each card approves H, also after its earlier request for
    changes, and another account's request counts for nothing: H arms once, and nothing returns."""
    kb, root, repo, gh = armed
    db = kb.kanban_db_path()
    tid, head = _ready(armed)
    _tick(kb)
    _done(db)
    security = {card["responsibility"]: card["id"] for card in _cards(kb)}["R12"]
    earlier = [("CHANGES_REQUESTED", head, security)] if case == "approved_after_changes" else []
    later = [("CHANGES_REQUESTED", head, security, "someone")] if case == "changes_by_another_account" else []
    _reviews(gh, *earlier, *_lenses(kb, head), *later)

    _tick(kb)
    _tick(kb)

    assert (_raw(db, CONTINUED, tid), _returned(kb, tid), _branches(repo)) == ([], [], "")
    assert [body["sha"] for body in _arms(gh)] == [head]


@pytest.mark.parametrize("case", ["card_open", "moved", "closed"])
def test_nothing_returns_while_a_card_is_open_or_after_the_pull_request_leaves_h(armed, case):
    """Required behavior 1 and safety rule 1: a card still open, or the pull request read again off H or
    closed, returns nothing; a later pass with every card done and H open returns the work once."""
    kb, root, repo, gh = armed
    db = kb.kanban_db_path()
    tid, head, cards = _changes_requested(armed)
    if case == "card_open":
        _raw(db, "UPDATE tasks SET status = 'ready' WHERE id = ?", cards["R12"])
    else:
        gh["hooks"]["GET"] = lambda: gh["ended"].update({41: False}) if case == "closed" else gh.update(pull_head=OTHER)

    _tick(kb)

    left = "" if case == "card_open" else _branch(tid, head)
    assert (_raw(db, CONTINUED, tid), _returned(kb, tid), _branches(repo), gh["writes"]) == ([], [], left, [])
    if case != "card_open":
        assert gh["calls"][-2:] == [("GET", f"/repos/{REPO}/pulls/41/reviews"), ("GET", f"/repos/{REPO}/pulls/41")]
    _done(db)
    gh.update(pull_head=None, ended={})
    _tick(kb)
    _tick(kb)
    assert len(_raw(db, CONTINUED, tid)) == len(_returned(kb, tid)) == 1


@pytest.mark.parametrize("after", ["moved", "closed", "failed"])
def test_nothing_returns_when_the_pull_request_leaves_h_while_the_branch_is_made(armed, monkeypatch, after):
    """Safety rule 1 under owner rule 2: the pull request moves off H, closes or cannot be read while the
    continuation's branch is made. The read after the branch stops the pass: no continuation and no review_returned,
    only the branch at H; a later pass, the pull request open at H again, reuses it and returns the work once."""
    from hermes_cli.kanban_delivery_github import GitHubTransportError

    kb, root, repo, gh = armed
    db = kb.kanban_db_path()
    tid, head, cards = _changes_requested(armed)

    def failed():
        raise GitHubTransportError("network_error")

    _branching(monkeypatch, {"moved": lambda: gh.update(pull_head=OTHER), "closed": lambda: gh["ended"].update(
        {41: False}), "failed": lambda: gh["hooks"].update(PULL=failed)}[after])

    _tick(kb)

    assert (_raw(db, CONTINUED, tid), _returned(kb, tid), _branches(repo), gh["writes"]) == ([], [], _branch(tid, head), [])
    gh.update(pull_head=None, ended={})
    _tick(kb)
    assert (len(_raw(db, CONTINUED, tid)), len(_returned(kb, tid)), gh["writes"]) == (1, 1, [])


@pytest.mark.parametrize("fails", ["branch", "record"])
def test_no_partial_state_survives_a_failure_between_the_reservation_and_the_action(armed, monkeypatch, fails):
    """Safety rule 3 under owner rule 2: git refuses the card's branch, so nothing is recorded or made; or the
    return's record fails after the branch was made at H before the write transaction and the card in it: the
    pass leaves no record and no card, only that branch at H, which no pass deletes. The next pass reuses it
    and returns the work once."""
    from hermes_cli import kanban_delivery

    kb, root, repo, gh = armed
    db = kb.kanban_db_path()
    tid, head, cards = _changes_requested(armed)
    run_git, waiting, seen = kanban_delivery._run_git, kanban_delivery._waiting, []

    def refused(workdir, *args):
        return subprocess.CompletedProcess(args, 128) if args[:1] == ("branch",) else run_git(workdir, *args)

    def failing(conn, row, code, **details):
        if code != "review_returned":
            return waiting(conn, row, code, **details)
        seen.append(_branches(repo))
        raise RuntimeError("the record failed")

    monkeypatch.setattr(kanban_delivery, *(("_run_git", refused) if fails == "branch" else ("_waiting", failing)))

    _tick(kb)

    left = "" if fails == "branch" else _branch(tid, head)
    assert (_raw(db, CONTINUED, tid), _returned(kb, tid), _branches(repo)) == ([], [], left)
    assert len(seen) == (fails == "record") and all(seen)  # the branch existed when the record failed
    assert not left or _git(repo, "rev-parse", f"refs/heads/{left}") == head
    monkeypatch.setattr(kanban_delivery, "_run_git", run_git)
    monkeypatch.setattr(kanban_delivery, "_waiting", waiting)
    _tick(kb)
    _tick(kb)
    (card,) = _raw(db, CONTINUED, tid)
    assert (len(_returned(kb, tid)), card["branch_name"], _branches(repo)) == (1, _branch(tid, head), _branch(tid, head))
    assert _git(repo, "rev-parse", f"refs/heads/{_branch(tid, head)}") == head


@pytest.mark.parametrize("tier", ["routine", "deep"])
def test_a_governed_sources_continuation_is_claimable_on_its_builders_route(armed, tier):
    """Owner rule 1: the source card is governed, of execution tier ``tier``, its builder raphael-claude-worker.
    The review return's continuation has the source's route and tier and the lock minted for the builder, so it
    is ready and not parked, and the kernel claims it with H as its recorded base, on its branch at H."""
    kb, root, repo, gh = armed
    db = kb.kanban_db_path()
    tid, head, cards = _changes_requested(armed)
    model, effort = _governed(kb, tid, tier)

    _tick(kb)

    (card,) = _raw(db, CONTINUED, tid)
    assert [payload["rework"] for payload in _returned(kb, tid)] == [card["id"]]
    assert (card["assignee"], card["status"], card["execution_tier"]) == (BUILDER, "ready", tier)
    assert (card["provider_override"], card["model_override"], card["reasoning_effort"]) == ("anthropic", model, effort)
    assert card["model_policy_lock"] and kb.policy_lock_error(
        card["model_policy_lock"], BUILDER, "anthropic", model, effort, tier) is None
    (root / "profiles" / BUILDER).mkdir(parents=True)
    _tick(kb)
    (claimed,) = _raw(db, CONTINUED, tid)
    assert (claimed["id"], claimed["status"], claimed["base_commit"]) == (card["id"], "running", head)
    assert (claimed["branch_name"], _git(Path(claimed["workspace_path"]), "rev-parse", "HEAD")) == (_branch(tid, head), head)


@pytest.mark.parametrize("route", ["admitted", "incomplete", "unadmitted", "lock_only", "provider_only", "blank_tier",
                                   "unknown_effort"])
def test_a_governed_sources_continuation_keeps_its_receipt_binding_and_parks_with_why_when_unlockable(armed, route):
    """Owner rule 3 of round 3: the source card is owner receipt-bound, on its builder's admitted route, on no
    route at all, on a model not admitted, on a provider with no model or, with no tier, on an effort create_task
    refuses; or it is governed by its lock alone, with no tier, or by a blank tier alone. The continuation copies
    the source's owner_receipt_bound. Locked for its builder, it is ready; when its route cannot be locked, it is
    created parked with the reason, the return event names it, and it stays governed on the source's tier and route
    as stored (_held). A governed source gives no manual card."""
    kb, root, repo, gh = armed
    db = kb.kanban_db_path()
    tid, head, cards = _changes_requested(armed)
    if route != "incomplete":
        _governed(kb, tid, "routine")
    change, why = UNLOCKABLE.get(route, ("owner_receipt_bound = 1", "is incomplete"))
    _raw(db, f"UPDATE tasks SET {change} WHERE id = ?", tid)

    _tick(kb)

    (card,) = _raw(db, CONTINUED, tid)
    (returned,) = _returned(kb, tid)
    parked = [json.loads(event["payload"])["detail"] for event in _raw(
        db, "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'model_route_unapproved'", card["id"])]
    bound = int(route not in ("lock_only", "blank_tier"))
    assert (card["owner_receipt_bound"], returned["rework"]) == (bound, card["id"])
    if route == "admitted":
        assert (card["status"], card["execution_tier"], parked, "parked" in returned) == ("ready", "routine", [], False)
        assert kb.policy_lock_error(card["model_policy_lock"], BUILDER, "anthropic", card["model_override"],
                                    card["reasoning_effort"], "routine") is None
        return
    _held(kb, tid, card, returned, why)


def test_a_legacy_sources_continuation_keeps_its_exact_route_and_lock(armed):
    """Owner rule 3 of round 3: the source card was sealed before the pins (_legacy), at high on risk tier 2. The
    review return's continuation copies its route as it is, with the lock its builder gets for those fields, the
    source's own, and no recorded pin: the pin of a new card does not move it to max (_copied)."""
    kb, root, repo, gh = armed
    tid, head, cards = _changes_requested(armed)
    _legacy(kb, tid)

    _tick(kb)

    _copied(kb, tid, _raw(kb.kanban_db_path(), CONTINUED, tid), _returned(kb, tid))


@pytest.mark.parametrize("tier", ["routine", "deep"])
def test_a_reviewed_sources_continuation_runs_on_its_builders_route_from_its_last_run_receipt(armed, tier):
    """Test A: the source card of execution tier ``tier`` stores its reviewer's route once its card review approved it
    (_reviewed). The continuation takes the provider, model and effort that the runtime receipt of the builder's
    latest run of the source records, not an older run's or the reviewer's, with the source's tier, and the lock
    minted from that route: it is ready, not parked as needing input, and the kernel claims it with H as its base."""
    kb, root, repo, gh = armed
    db = kb.kanban_db_path()
    tid, head, cards = _changes_requested(armed)
    model = _reviewed(kb, tid, tier)
    _ran(db, tid, BUILDER, 100, "anthropic", model, "max")
    _ran(db, tid, BUILDER, 200, "anthropic", model, "high")
    _ran(db, tid, REVIEWER, 300, "openai-codex", "gpt-6.3-astra", "xhigh")

    _tick(kb)

    (card,) = _raw(db, CONTINUED, tid)
    (returned,) = _returned(kb, tid)
    unapproved = _raw(db, "SELECT id FROM task_events WHERE task_id = ? AND kind = 'model_route_unapproved'", card["id"])
    assert (returned["rework"], "parked" in returned, unapproved) == (card["id"], False, [])
    assert (card["assignee"], card["status"], card["block_kind"]) == (BUILDER, "ready", None)
    assert [card[key] for key in ROUTE[1:]] == [tier, "anthropic", model, "high"]
    assert card["model_policy_lock"] == kb.mint_policy_lock(BUILDER, "anthropic", model, "high", tier)
    (root / "profiles" / BUILDER).mkdir(parents=True)
    _tick(kb)
    (claimed,) = _raw(db, CONTINUED, tid)
    assert (claimed["id"], claimed["status"], claimed["base_commit"]) == (card["id"], "running", head)


@pytest.mark.parametrize("ran", ["no_builder_run", "no_receipt"])
def test_a_reviewed_sources_continuation_keeps_todays_route_without_its_builders_run_receipt(armed, ran):
    """Test B: the _reviewed source card has no run by its builder, only its reviewer's with a receipt, or its
    builder's latest run has no runtime receipt, an older run's aside. The continuation is made on today's route,
    unchanged: the source's as stored, on which no lock binds its builder, so it is created parked with the
    reason and stays governed (_held)."""
    kb, root, repo, gh = armed
    db = kb.kanban_db_path()
    tid, head, cards = _changes_requested(armed)
    model = _reviewed(kb, tid, "routine")
    if ran == "no_receipt":
        _ran(db, tid, BUILDER, 100, "anthropic", model, "max")
        _ran(db, tid, BUILDER, 200)
    _ran(db, tid, REVIEWER, 300, "openai-codex", "gpt-6.3-astra", "xhigh")

    _tick(kb)

    (card,) = _raw(db, CONTINUED, tid)
    (returned,) = _returned(kb, tid)
    _held(kb, tid, card, returned,
          "'gpt-6.3-astra'/'xhigh' is not the admitted route for 'raphael-claude-worker'/'openai-codex'/'routine'")


def test_a_reviewed_sources_continuation_parks_on_its_builders_route_from_a_provider_default_receipt(armed):
    """Test A's _reviewed source card, its builder's latest run of it stamped by the kernel with the native receipt
    of a builder session that set no effort of its own: the provider and model that session ran on, at the effort
    "provider-default", which a card holds as NULL, the worker profile's own effort. The continuation takes that
    route, not an older run's or the reviewer's, with the source's tier. No lock binds a route with no effort, so
    it is created parked with that reason on the builder's route, not today's, and stays governed: its route
    authority fails for that reason and an unblock without route approval is refused."""
    from hermes_state import SessionDB

    kb, root, repo, gh = armed
    db = kb.kanban_db_path()
    tid, head, cards = _changes_requested(armed)
    model = _reviewed(kb, tid, "routine")
    _ran(db, tid, BUILDER, 100, "anthropic", model, "max")
    _ran(db, tid, BUILDER, 200)
    _ran(db, tid, REVIEWER, 300, "openai-codex", "gpt-6.3-astra", "xhigh")
    (root / "profiles" / BUILDER).mkdir(parents=True)
    with SessionDB(db_path=root / "profiles" / BUILDER / "state.db") as sessions:
        sessions.create_session("session-200", source="kanban", model=model, model_config={}, profile_name=BUILDER)
        sessions.update_token_counts("session-200", input_tokens=10, output_tokens=4, model=model,
                                     billing_provider="anthropic", api_call_count=1)
    (run,) = _raw(db, "SELECT id FROM task_runs WHERE task_id = ? AND started_at = 200", tid)
    with kb.connect_closing() as conn:
        stamped = kb._stamp_run_receipt(conn, tid, run["id"], None)
    _raw(db, "UPDATE task_runs SET metadata = ? WHERE id = ?", json.dumps(stamped), run["id"])
    receipt = [stamped["runtime_receipt"][key] for key in ("provider", "model", "reasoning_effort")]
    assert receipt == ["anthropic", model, "provider-default"]

    _tick(kb)

    (card,) = _raw(db, CONTINUED, tid)
    (returned,) = _returned(kb, tid)
    parked = [json.loads(event["payload"])["detail"] for event in _raw(
        db, "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'model_route_unapproved'", card["id"])]
    assert (card["assignee"], card["status"], card["block_kind"], returned["rework"]) == (
        BUILDER, "blocked", "needs_input", card["id"])
    assert [card[key] for key in ROUTE[1:]] == ["routine", "anthropic", model, None]
    assert (card["model_policy_lock"], parked) == (None, [returned["parked"]])
    assert returned["parked"] == (f"policy-locked route is incomplete (assignee={BUILDER!r}, provider='anthropic', "
                                  f"model={model!r}, reasoning_effort=None)")
    with kb.connect_closing() as conn:
        assert kb.task_is_policy_governed(card) and kb.route_authority_error(conn, card["id"]) == returned["parked"]
        assert kb.unblock_task(conn, card["id"]) is False


@pytest.mark.parametrize("layout", ["external", "advanced", "dot_worktrees", "removed", "other_clone", "separate_git_dir"])
def test_a_source_checked_out_outside_its_repository_continues_in_a_worktree_of_its_own(armed, layout):
    """The source card's checkout is linked from outside its repository, there advanced past H, in an external
    folder named .worktrees, removed from an external path or from under another clone, or in a repository whose
    Git directory is separate. The review return makes the branch at H in the primary folder of the source card's
    project; the kernel claims the continuation in a worktree of its own there on that branch, H its base."""
    kb, root, repo, gh = armed
    tid, head, cards = _changes_requested(armed)
    source = _checkout_elsewhere(kb, repo, tid, layout)

    _tick(kb)

    _claimed_apart(kb, root, repo, tid, head, source)


@pytest.mark.parametrize("found", ["at_h", "elsewhere"])
def test_the_branch_named_from_the_source_and_h_is_reused_at_h_and_refuses_elsewhere(armed, found):
    """Owner rule 2: the continuation's branch is named from the source card id and H only. A branch of that
    name already at H is reused as the card's branch; one at another commit refuses the return, so nothing is
    recorded or made on any pass, and that ref stays as it was. No pass deletes a branch."""
    kb, root, repo, gh = armed
    db = kb.kanban_db_path()
    tid, head, cards = _changes_requested(armed)
    main = _git(repo, "rev-parse", "main")
    _git(repo, "branch", _branch(tid, head), head if found == "at_h" else main)

    _tick(kb)
    _tick(kb)

    assert _git(repo, "rev-parse", f"refs/heads/{_branch(tid, head)}") == (head if found == "at_h" else main)
    assert (_branches(repo), gh["writes"]) == (_branch(tid, head), [])
    if found == "elsewhere":
        assert (_raw(db, CONTINUED, tid), _returned(kb, tid)) == ([], [])
        return
    (card,) = _raw(db, CONTINUED, tid)
    assert card["branch_name"] == _branch(tid, head) and [p["rework"] for p in _returned(kb, tid)] == [card["id"]]


@pytest.mark.parametrize("moved", [False, True], ids=["at_h", "moved"])
def test_the_return_goes_ahead_only_while_its_branch_points_at_h_in_the_write_transaction(armed, monkeypatch, moved):
    """Owner rule 1 of round 3: the branch proved at H before the write transaction is read once more inside it.
    Still at H, the return goes ahead and its continuation records H as its expected base from its creation. Moved
    to another commit after the proof, as the pull request is read again, it refuses: no card and no return on
    this pass or the next, and the ref stays where it was moved."""
    kb, root, repo, gh = armed
    db = kb.kanban_db_path()
    tid, head, cards = _changes_requested(armed)
    ref, main = f"refs/heads/{_branch(tid, head)}", _git(repo, "rev-parse", "main")
    if moved:
        _branching(monkeypatch, lambda: gh["hooks"].update(PULL=lambda: _git(repo, "update-ref", ref, main)))

    _tick(kb)
    _tick(kb)

    assert (_git(repo, "rev-parse", ref), gh["writes"]) == (main if moved else head, [])
    based = [card["base_commit"] for card in _raw(db, CONTINUED, tid)]
    assert (based, len(_returned(kb, tid))) == (([], 0) if moved else ([head], 1))


def test_the_continuations_own_delivery_closes_the_earlier_pull_request(armed):
    """The continuation, claimed at H, built on and published as pull request 42, closes pull request 41 of H
    once through the merged replacement step, and nothing is armed."""
    kb, root, repo, gh = armed
    db = kb.kanban_db_path()
    tid, head, cards = _changes_requested(armed)
    _tick(kb)
    (root / "profiles" / IMPLEMENTER).mkdir(parents=True)
    _tick(kb)
    (card,) = _raw(db, CONTINUED, tid)
    workspace = Path(card["workspace_path"])
    (workspace / "src" / "impl" / "feature.py").write_text("ok = 3\n", encoding="utf-8")
    _git(workspace, "commit", "-qam", "fix: validate the input")
    continued = _git(workspace, "rev-parse", "HEAD")
    conn = kb.connect()
    try:
        kb.complete_task(conn, card["id"], summary="validated the input",
                         expected_run_id=kb.get_task(conn, card["id"]).current_run_id)
        assert _approve(kb, conn, card["id"]) is True
    finally:
        conn.close()
    _published_as(db, gh, card["id"], continued, 42)

    _tick(kb)
    _tick(kb)

    assert [write for write in gh["writes"] if write[0] == "PATCH"] == [
        ("PATCH", f"/repos/{REPO}/pulls/41", {"state": "closed"})]
    assert [(p["pull_request_number"], p["replaced_by"]) for kind, p in _events(kb, tid)
            if kind == "delivery_replaced"] == [(41, card["id"])]
    assert (_state(kb, head), _arms(gh), len(_returned(kb, tid))) == ("replaced", [], 1)
