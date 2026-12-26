"""The owner pages tell the truth about waiting and stopped work.

Every new answer is served only to a reader that names the
``owner_waiting_v1`` response capability; a reader that does not name it gets
exactly today's shape and selection. Each test builds a real board in its own
temporary home through the real kernel calls and reads it back through the
same projections the owner Workspace is served from.
"""

from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

from hermes_cli import kanban_db, owner_workspace as ow, projects_db
from tests.hermes_cli.test_owner_workspace import _retry_authorized_context

_NEXT_STEP = "Raphael cannot go on with this work in the way it was planned. What should it do?"
# The same question where a place shows no question object: its two choices follow it on the one line.
_NEXT_LINE = (
    "Raphael cannot go on with this work in the way it was planned. What should it do? "
    "1. Find another way that needs nothing more from me. "
    "2. Leave out the part that does not work, and finish the rest."
)
_WORKER = "raphael-worker"
_REVIEWER = "raphael-reviewer"
_SECRET = "sk-" + "a" * 24
_PATH = "/srv/placeholder/config.yaml"
_FILE_LINK = "file:///srv/placeholder/index.html"
_INTERNAL_ID = "task_1234abcd"
_KERNEL_TASK_ID = "t_0000abcd"
_PROJECT_ID = "p_0000abcd"
_HOME_PATH = "~/notes.txt"
_COMMIT_ID = "0000abcd" * 5
_DECISION_FALLBACK = "Raphael needs your answer before this work can continue."
_RECEIPT_FALLBACK = "Work stopped and needs attention."
_REWORK_SUMMARY = "The review asked for changes; the work went back for rework."


class _Clock:
    """The kernel's own clock, pinned so recorded times are exact."""

    def __init__(self, now: int) -> None:
        self.now = now

    def time(self) -> float:
        return float(self.now)

    def __getattr__(self, name):
        return getattr(time, name)


@pytest.fixture
def owner() -> ow.OwnerContext:
    return ow.resolve_owner_context()


@pytest.fixture
def clock(monkeypatch) -> _Clock:
    fake = _Clock(int(time.time()) - 3_600)
    monkeypatch.setattr(kanban_db, "time", fake)
    return fake


def _iso(value: int) -> str:
    return datetime.fromtimestamp(value, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _project(owner: ow.OwnerContext, name: str) -> dict:
    """Commit one owner Project whose board may dispatch."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ow, "_confirm", lambda *_args, **_kwargs: {"approved": True})
        project = ow.bootstrap(owner, idempotency_key=f"setup-{name}", name=name)
    assert project["ok"] is True
    kanban_db.write_board_dispatch_state(project["board"], dispatch_enabled=True)
    project["slug"] = next(
        item["slug"] for item in ow.list_committed_projects(owner)
        if str(item["project_id"]) == project["project_id"]
    )
    return project


def _board(project: dict):
    return contextlib.closing(kanban_db.connect(board=project["board"]))


def _card(conn, project: dict, title: str, **kwargs) -> str:
    return kanban_db.create_task(
        conn, title=title, assignee=_WORKER,
        project_id=project["project_id"], **kwargs,
    )


def _stopped(conn, project: dict, title: str, *, kind: str, reason: str) -> str:
    """A card a worker ran and then stopped with a typed reason."""
    task_id = _card(conn, project, title)
    assert kanban_db.claim_task(conn, task_id) is not None
    assert kanban_db.block_task(conn, task_id, reason=reason, kind=kind) is True
    return task_id


def _gave_up(conn, project: dict, title: str) -> str:
    """A card the repeated-failure breaker stopped."""
    task_id = _card(conn, project, title)
    assert kanban_db.claim_task(conn, task_id) is not None
    assert kanban_db._record_task_failure(
        conn, task_id, "worker crashed repeatedly",
        outcome="crashed", failure_limit=1,
        release_claim=False, end_run=False,
    ) is True
    assert kanban_db.get_task(conn, task_id).status == "blocked"
    return task_id


def _owner_move(conn, task_id: str, *, to_status: str) -> None:
    """The owner's own compare-and-swap move, as the owner kernel records it."""
    task = kanban_db.get_task(conn, task_id)
    moved = kanban_db.cas_transition_task(
        conn, task_id,
        expected_status=task.status,
        expected_revision=kanban_db.task_event_revision(conn, task_id),
        to_status=to_status,
        event_kind="owner_move",
        event_payload={"actor": "owner", "to_status": to_status},
    )
    assert moved["moved"] is True, moved


def _park_for_review(conn, task_id: str) -> None:
    task = kanban_db.get_task(conn, task_id)
    assert kanban_db.request_review(
        conn, task_id, summary="candidate ready", reviewer=_REVIEWER,
        expected_run_id=task.current_run_id,
    ) is True


def _returned(conn, task_id: str) -> None:
    """The reviewer claims the parked card and asks for changes."""
    review = kanban_db.claim_review_task(conn, task_id)
    assert review is not None
    ok, _who = kanban_db.request_changes(
        conn, task_id, reason="Tighten the placeholder section",
        expected_run_id=review.current_run_id,
    )
    assert ok is True


def _vouched_rework(conn, task_id: str) -> list[str]:
    """The rework cards the kernel vouched for, read from the raw events."""
    ids = []
    for row in conn.execute(
        "SELECT payload FROM task_events "
        "WHERE task_id = ? AND kind = 'review_followup_recorded' ORDER BY id",
        (task_id,),
    ):
        followup = json.loads(row["payload"]).get("followup_task_id")
        if followup not in ids:
            ids.append(followup)
    return ids


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        [
            "git", "-C", str(cwd),
            "-c", "user.name=Test User",
            "-c", "user.email=test@example.com",
            "-c", "commit.gpgsign=false",
            *args,
        ],
        check=True, capture_output=True, text=True,
    ).stdout.strip()


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(
        ["git", "init", "-b", "main", str(repo)],
        check=True, capture_output=True, text=True,
    )
    (repo / "README.md").write_text("base\n", encoding="utf-8")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-m", "init")
    return repo


def _commit_version(workspace: Path, version: int) -> str:
    path = workspace / "src" / "guide" / "draft.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"placeholder draft {version}\n", encoding="utf-8")
    _git(workspace, "add", "src/guide/draft.md")
    _git(workspace, "commit", "-m", f"draft {version}")
    return _git(workspace, "rev-parse", "HEAD")


def _decisions_for(owner, project: dict, **kwargs) -> list[dict]:
    return [
        item for item in ow.list_owner_decisions(owner, **kwargs)["data"]
        if item["project_slug"] == project["slug"]
    ]


def _tasks_by_title(snapshot: dict) -> dict[str, dict]:
    return {
        task["title"]: task
        for column in snapshot["columns"]
        for task in column["tasks"]
    }


def test_active_work_lists_running_then_review_then_ready_and_planned_is_not_complete(
    owner, clock,
):
    """P1: running, review, ready in that order, most recently started first."""
    project = _project(owner, "Workshop Pilot")
    with _board(project) as conn:
        gate = _card(conn, project, "Book the placeholder venue")
        _card(conn, project, "Plan the placeholder follow-up", parents=[gate])
        scheduled = _card(conn, project, "Send the placeholder reminder")
        assert kanban_db.schedule_task(
            conn, scheduled, reason="Wait for the placeholder date",
        ) is True
        checked = _card(conn, project, "Check the placeholder draft")
        clock.now += 10
        assert kanban_db.claim_task(conn, checked) is not None
        _park_for_review(conn, checked)
        older = _card(conn, project, "Collect the placeholder notes")
        clock.now += 10
        assert kanban_db.claim_task(conn, older) is not None
        newer = _card(conn, project, "Write the placeholder summary")
        clock.now += 10
        assert kanban_db.claim_task(conn, newer) is not None
        statuses = {
            row["title"]: row["status"]
            for row in conn.execute(
                "SELECT title, status FROM tasks WHERE project_id = ? "
                "AND task_kind = 'work'",
                (project["project_id"],),
            )
        }
    assert sorted(statuses.values()) == [
        "ready", "review", "running", "running", "scheduled", "todo",
    ]

    steward = ow.read_project_snapshot(
        owner, project["slug"], owner_waiting=True,
    )["steward"]

    assert steward["active_work"] == [
        {"title": "Write the placeholder summary", "state": "In progress"},
        {"title": "Collect the placeholder notes", "state": "In progress"},
        {"title": "Check the placeholder draft", "state": "Being checked"},
        {"title": "Book the placeholder venue", "state": "Ready"},
    ]
    assert steward["truncated"]["active_work"] is False
    assert steward["execution"]["state"] == "working"

    # A board holding only planned and scheduled work is not complete.
    quiet = _project(owner, "Quiet Pilot")
    with _board(quiet) as conn:
        later = _card(conn, quiet, "Order the placeholder supplies")
        assert kanban_db.schedule_task(conn, later, reason="Next month") is True
        _card(conn, quiet, "Unpack the placeholder supplies", parents=[later])
    quiet_steward = ow.project_steward_snapshot(
        project_id=quiet["project_id"], owner_waiting=True,
    )
    assert quiet_steward["active_work"] == []
    assert quiet_steward["execution"]["state"] == "waiting_for_approval"
    assert quiet_steward["execution"]["state"] != "complete"


def test_returned_reviews_are_rework_not_progress_or_attention(owner, tmp_path):
    """P2: two returns on two versions, then an approval."""
    project = _project(owner, "Guide Pilot")
    repo = _repo(tmp_path)
    with _board(project) as conn:
        guide = _card(
            conn, project, "Write the placeholder guide",
            workspace_kind="worktree", workspace_path=str(repo),
            branch_name="feature/placeholder-guide", owned_paths=["src/guide"],
        )
        claimed = kanban_db.claim_task(conn, guide)
        assert claimed is not None
        workspace, branch = kanban_db._resolve_worktree_workspace(claimed)
        kanban_db.set_workspace_path(conn, guide, workspace)
        kanban_db.set_branch_name(conn, guide, branch)
        kanban_db.record_worktree_base(conn, guide, workspace)
        heads = []
        for version in (1, 2):
            heads.append(_commit_version(Path(workspace), version))
            _park_for_review(conn, guide)
            _returned(conn, guide)
            assert kanban_db.claim_task(conn, guide) is not None
        assert heads[0] != heads[1]
        _commit_version(Path(workspace), 3)
        _park_for_review(conn, guide)
        rework = _vouched_rework(conn, guide)
        assert len(rework) == 2
        assert {kanban_db.get_task(conn, item).status for item in rework} == {"triage"}

        # A card someone merely TITLED like rework is ordinary work.
        lookalike = _card(conn, project, "Rework: Tidy the placeholder index")
        assert kanban_db.claim_task(conn, lookalike) is not None
        assert kanban_db.complete_task(conn, lookalike, summary="tidied") is True

    open_snapshot = ow.read_project_snapshot(
        owner, project["slug"], owner_waiting=True,
    )
    steward = open_snapshot["steward"]
    # Open rework cards raise no attention and read as no problem.
    assert steward["needs_attention"] == []
    assert steward["counts"]["needs_attention"] == 0
    assert steward["execution"]["state"] == "working"
    # A returned review's receipt says rework, with its outcome unchanged.
    returned = [
        run["receipt"] for run in open_snapshot["runs"]
        if run["receipt"]["summary"] == _REWORK_SUMMARY
    ]
    assert len(returned) == 2
    assert {receipt["outcome"] for receipt in returned} == {"attention"}
    assert all(
        run["receipt"]["summary"] != _RECEIPT_FALLBACK
        for run in open_snapshot["runs"]
    )

    with _board(project) as conn:
        review = kanban_db.claim_review_task(conn, guide)
        assert review is not None
        verdict = kanban_db.submit_review_findings(
            conn, guide, findings=[], candidate_digest="placeholder-clean",
            expected_run_id=review.current_run_id,
        )
        assert verdict["outcome"] == "passed", verdict
        assert {kanban_db.get_task(conn, item).status for item in rework} == {"done"}

    steward = ow.project_steward_snapshot(
        project_id=project["project_id"], owner_waiting=True,
    )
    assert [item["title"] for item in steward["progress"]] == [
        "Write the placeholder guide", "Rework: Tidy the placeholder index",
    ] or [item["title"] for item in steward["progress"]] == [
        "Rework: Tidy the placeholder index", "Write the placeholder guide",
    ]
    assert steward["counts"]["completed_in_window"] == 2
    assert steward["needs_attention"] == []


def test_a_capability_stop_is_an_owner_decision_with_a_fixed_question(owner):
    """A capability stop and a breaker stop each ask their own question."""
    project = _project(owner, "Venue Pilot")
    reason = "Please connect the placeholder calendar account so I can book the room."
    with _board(project) as conn:
        _stopped(
            conn, project, "Book the placeholder room", kind="capability",
            reason=reason,
        )
        _stopped(
            conn, project, "Deploy the placeholder page", kind="capability",
            reason=f"Need the deploy key {_SECRET} to continue",
        )
        _stopped(
            conn, project, "Read the placeholder settings", kind="capability",
            reason=f"Cannot open {_PATH} for reading",
        )
        _stopped(
            conn, project, "Resume the placeholder import", kind="capability",
            reason=f"Waiting on {_INTERNAL_ID} before continuing",
        )
        _gave_up(conn, project, "Retry the placeholder upload")

    decisions = {
        item["title"]: item
        for item in _decisions_for(owner, project, owner_waiting=True)
    }
    assert set(decisions) == {
        "Book the placeholder room", "Deploy the placeholder page",
        "Read the placeholder settings", "Resume the placeholder import",
        "Retry the placeholder upload",
    }
    # Nothing but the owner starts work again that the breaker gave up on, and its error is not for the owner.
    assert decisions["Retry the placeholder upload"]["reason"] == kanban_db.GAVE_UP_OWNER_REASON
    assert {(item["authority"], item["kind"]) for item in decisions.values()} == {
        ("task", "owner_input"),
    }
    assert decisions["Book the placeholder room"]["reason"] == _NEXT_LINE
    for title in (
        "Deploy the placeholder page", "Read the placeholder settings",
        "Resume the placeholder import",
    ):
        assert decisions[title]["reason"] == _NEXT_LINE
    assert all(
        item["decision_ref"].startswith("decision_") for item in decisions.values()
    )

    steward = ow.project_steward_snapshot(
        project_id=project["project_id"], owner_waiting=True,
    )
    assert steward["execution"] == {
        "state": "waiting_for_you",
        "summary": "Raphael needs your answer before the plan can continue.",
        "paused": False,
    }
    assert {item["title"] for item in steward["decisions_needed"]} == set(decisions)
    assert steward["needs_attention"] == []
    assert steward["counts"]["needs_attention"] == 0

    # The helper itself: bounded, cleaned, and never showing private detail.
    assert ow.owner_stop_reason(reason) == reason
    long_reason = "Please confirm the placeholder plan. " * 30
    assert ow.owner_stop_reason(long_reason) == _DECISION_FALLBACK
    for private in (
        f"Need the deploy key {_SECRET} to continue",
        f"Cannot open {_PATH} for reading",
        f"Waiting on {_INTERNAL_ID} before continuing",
        "",
        None,
    ):
        assert ow.owner_stop_reason(private) == _DECISION_FALLBACK
        assert ow.owner_stop_reason(
            private, fallback=_RECEIPT_FALLBACK,
        ) == _RECEIPT_FALLBACK

    # The ids and error text workers really write, on both kinds of stop,
    # fall back whole on every owner surface; a question without them still
    # comes through.
    leaks = {
        "approval": f"Waiting for the owner to approve {_KERNEL_TASK_ID} before booking",
        "settings": f"Cannot read {_PATH}: permission denied",
        "import": "[Errno 2] No such file or directory: '/srv/placeholder/x'",
        "notes": f"Cannot open {_HOME_PATH} for reading",
        "draft": f"Should I publish the draft at commit {_COMMIT_ID}?",
    }
    question = "Should we book it for the fifth or the nineteenth?"
    # A file: link and this platform's own Project id fall back the same way,
    # and a question about a file still comes through. They get a second
    # Project because the steward lists at most 12 decisions per Project. So do
    # an id wrapped in underscores and a separator look-alike.
    link_leaks = {
        "page": f"Cannot open {_FILE_LINK}: the browser is not available",
        "move": f"Should I move this into {_PROJECT_ID} first?",
        "wrapped": f"Waiting for _{_KERNEL_TASK_ID}_ to finish first",
        "operator": "Please check notes⧵draft.md",
    }
    link_question = "Which file: the first or the second?"
    # A path with a doubled slash, or one written without its leading slash,
    # falls back the same way.
    path_leaks = {
        "share": "Cannot open //srv/placeholder/x for reading",
        "doubled": "The upload failed (see /srv//placeholder/x)",
        "relative": "Saved the list to srv/placeholder/list.txt, please check it",
        "file": "Please check config/settings.py",
        "windows": "Cannot read config\\settings.py",
    }
    path_question = "Should we book it for next Monday or next Tuesday?"
    # A file name's extension may be long, start with a digit, or be the whole
    # name; a short relative path reads like a choice.
    name_leaks = {
        "long": "Please check config/application.properties",
        "hidden": "Please check config/.sample",
        "numeric": "Please check config/archive.7z",
        "spaced": "Please check config/my notes.py",
        "choice": "Cannot open A/B: permission denied",
    }
    name_question = "Should the placeholder room be booked for two hours?"
    # A short commit id may be all digits or all letters, and a path may sit
    # past the point where the shown reason is cut.
    hex_leaks = {
        "digits": "Rebased onto 1234567 first",
        "letters": "Rebased onto abcdefa first",
        "tail": "Please confirm the placeholder plan. " * 14 + "Then open /srv/placeholder/x",
        "overlay": "Cannot open A\u20e5B: permission denied",
        "double": "Cannot open A\u20ebB: permission denied",
    }
    hex_question = "Should the placeholder lunch start at noon?"
    # A drive letter names a file without any slash, and a variation selector is
    # not part of any script.
    mark_leaks = {
        "drive": "Cannot read C:placeholder.txt",
        "selector": "Please confirm 1\ufe0f.",
    }
    mark_question = "Should the placeholder dinner start at seven?"
    for project_name, project_leaks, question_title, project_question in (
        ("Worker Text Pilot", leaks, "Choose the placeholder date", question),
        ("Worker Link Pilot", link_leaks, "Choose the placeholder file", link_question),
        ("Worker Path Pilot", path_leaks, "Choose the placeholder day", path_question),
        ("Worker Name Pilot", name_leaks, "Choose the placeholder hours", name_question),
        ("Worker Hex Pilot", hex_leaks, "Choose the placeholder lunch", hex_question),
        ("Worker Mark Pilot", mark_leaks, "Choose the placeholder dinner", mark_question),
    ):
        worker_text = _project(owner, project_name)
        leaked = []
        with _board(worker_text) as conn:
            for kind in ("capability", "needs_input"):
                for name, leak in project_leaks.items():
                    title = f"Check the placeholder {name} ({kind.replace('_', ' ')})"
                    _stopped(conn, worker_text, title, kind=kind, reason=leak)
                    leaked.append(title)
            _stopped(
                conn, worker_text, question_title, kind="needs_input",
                reason=project_question,
            )
        shown = dict.fromkeys(leaked, _NEXT_LINE) | {
            question_title: project_question,
        }

        assert {
            item["title"]: (item["kind"], item["reason"])
            for item in _decisions_for(owner, worker_text, owner_waiting=True)
        } == {title: ("owner_input", text) for title, text in shown.items()}
        worker_steward = ow.project_steward_snapshot(
            project_id=worker_text["project_id"], owner_waiting=True,
        )
        assert {
            item["title"]: item["reason"] for item in worker_steward["decisions_needed"]
        } == shown
        worker_snapshot = ow.read_project_snapshot(
            owner, worker_text["slug"], run_context=True, owner_waiting=True,
        )
        tasks = _tasks_by_title(worker_snapshot)
        assert {title: tasks[title]["owner_wait"]["reason"] for title in shown} == shown
        stop_reasons: dict[str, list] = {}
        for run in worker_snapshot["runs"]:
            stop_reasons.setdefault(run["task_title"], []).append(
                run["receipt"].get("stop_reason")
            )
        assert stop_reasons == {title: [_NEXT_LINE] for title in leaked} | {
            question_title: [project_question],
        }

    for private in (
        *leaks.values(),
        *link_leaks.values(),
        *path_leaks.values(),
        "Open ./settings.py first",
        "The draft is in notes\\placeholder\\drafts",
        "Saved it as 'notes/list.txt' for you",
        "Look in \u043a\u043e\u043d\u0444\u0438\u0433/\u0444\u0430\u0439\u043b for it",
        "See https://example.test/help/owner for the steps",
        "Saved the placeholder list to ~/placeholder/list.txt, please check it",
        "The upload failed (see /srv/placeholder/x)",
        "Should I publish file:///srv/placeholder/draft.html as it is?",
        "Project p_0000abcd0000abcd0000abcd has no repository configured",
        # Any slash may be a path, so none is explained away: dates, versions,
        # choices, and look-alikes of both separators fall back too.
        "Should we book it for 12/05 or 19/05?",
        "Book it for 12/05/2026.", "Python 3.11/3.12 both work", "Use v1.2/v1.3",
        "Plan the A/B test", "Is it yes/no.", "Is it and/or.",
        "Cannot open A∕B: permission denied",
        "Cannot open A／B: permission denied",
        "The draft is in notes＼drafts",
        # Only letters, marks and digits of any script, spaces and plain
        # punctuation come through: no look-alike list to keep complete, and an
        # id or commit wrapped in other characters is still an id.
        "Cannot open A⫽B: permission denied",
        "The draft is in notes⟍drafts",
        "Cannot open A̸B: permission denied",
        f"Project _{_PROJECT_ID}_ has no repository",
        f"Rebuilt _{_COMMIT_ID}_ first",
        "Rebased onto 0a1b2c3d first",
        "Ask owner@example.test first",
        "Should p_values be reported?",
        *hex_leaks.values(),
        "Waiting on ABCDEFA",
        "Waiting on _abcdefa_",
        # A mark counts only as part of a script's writing: overlays and other
        # generic combining or enclosing marks fall back.
        "Cannot open A\u0335B: permission denied",
        "Ask about A\u20dd first",
        "Cannot open A\U0001d167B: permission denied",
        *mark_leaks.values(),
        "Cannot read d:notes first",
        "Please confirm A\U000e0100.",
    ):
        assert ow.owner_stop_reason(private) == _DECISION_FALLBACK
        assert ow.owner_stop_reason(
            private, fallback=_RECEIPT_FALLBACK,
        ) == _RECEIPT_FALLBACK
    # Neither fixed sentence, nor an ordinary question, trips a pattern.
    for ordinary in (
        reason, question, link_question, path_question,
        "Is it yes or no?", "Book it for the fifth of December.",
        "Можно ли перенести "
        "встречу — «после "
        "обеда»?",
        "Ist der Termin für Montag geplant?",
        "Is 50% of the budget enough?", "Should R&D approve it first?",
        "Waiting for your feedback on the draft.",
        "Is the Cafe\u0301 booked for noon?",
        "Meet at 12:30 in room A.", "Note: the placeholder plan is ready.",
        "Is option A: yes or no?",
        "\u0915\u094d\u092f\u093e \u092f\u0939 \u0920\u0940\u0915 \u0939\u0948?",
        _DECISION_FALLBACK, _RECEIPT_FALLBACK,
    ):
        for fallback in (_DECISION_FALLBACK, _RECEIPT_FALLBACK):
            assert ow.owner_stop_reason(ordinary, fallback=fallback) == ordinary
    # A line break in what the worker wrote is shown as a space.
    assert ow.owner_stop_reason("Please confirm\nthe placeholder plan.") == (
        "Please confirm the placeholder plan."
    )


def test_a_stopped_run_receipt_carries_its_stop_reason(owner):
    """P3: only a blocked run's receipt gains stop_reason."""
    project = _project(owner, "Receipt Pilot")
    reason = "Please connect the placeholder calendar account."
    with _board(project) as conn:
        _stopped(
            conn, project, "Book the placeholder room", kind="capability",
            reason=reason,
        )
        _stopped(
            conn, project, "Ask about the placeholder budget", kind="needs_input",
            reason=f"Is {_SECRET} the right key?",
        )
        finished = _card(conn, project, "Send the placeholder invite")
        assert kanban_db.claim_task(conn, finished) is not None
        assert kanban_db.complete_task(conn, finished, summary="sent") is True
        _gave_up(conn, project, "Retry the placeholder upload")

    snapshot = ow.read_project_snapshot(
        owner, project["slug"], run_context=True, owner_waiting=True,
    )
    receipts: dict[str, list[dict]] = {}
    for run in snapshot["runs"]:
        receipts.setdefault(run["task_title"], []).append(run["receipt"])
    [stopped] = receipts["Book the placeholder room"]
    assert stopped["stop_reason"] == _NEXT_LINE
    assert stopped["summary"] == _RECEIPT_FALLBACK
    [private] = receipts["Ask about the placeholder budget"]
    assert private["stop_reason"] == _NEXT_LINE
    for title in ("Send the placeholder invite", "Retry the placeholder upload"):
        assert receipts[title]
        assert all("stop_reason" not in receipt for receipt in receipts[title])


def test_owner_wait_marks_only_cards_still_waiting_on_the_owner(owner):
    """P4: owner_wait follows the stop until it is answered or moved."""
    project = _project(owner, "Plan Pilot")
    question = "Which placeholder venue should we book?"
    with _board(project) as conn:
        waiting = _stopped(
            conn, project, "Choose the placeholder venue", kind="needs_input",
            reason=question,
        )
        answered = _stopped(
            conn, project, "Choose the placeholder date", kind="needs_input",
            reason="Which placeholder date?",
        )
        assert kanban_db.unblock_task(conn, answered) is True
        moved = _stopped(
            conn, project, "Choose the placeholder menu", kind="needs_input",
            reason="Which placeholder menu?",
        )
        _owner_move(conn, moved, to_status="todo")
        # Moved back by the owner: blocked again, but by the owner's hand.
        _owner_move(conn, moved, to_status="blocked")
        assert kanban_db.get_task(conn, moved).status == "blocked"
        stopped_at = conn.execute(
            "SELECT created_at FROM task_events WHERE task_id = ? "
            "AND kind = 'blocked' ORDER BY id DESC LIMIT 1",
            (waiting,),
        ).fetchone()["created_at"]
        waits = kanban_db.task_owner_waits(conn, [waiting, answered, moved])

    assert waits == {
        waiting: {"kind": "needs_input", "since": stopped_at, "reason": question},
    }
    tasks = _tasks_by_title(
        ow.read_project_snapshot(owner, project["slug"], owner_waiting=True)
    )
    assert tasks["Choose the placeholder venue"]["owner_wait"] == {
        "since": _iso(stopped_at), "reason": question,
    }
    assert "owner_wait" not in tasks["Choose the placeholder date"]
    assert "owner_wait" not in tasks["Choose the placeholder menu"]


def test_waiting_since_is_the_stop_time_not_the_creation_time(owner, clock):
    """P4: Decisions created_at and steward waiting_since are the stop time."""
    project = _project(owner, "Timing Pilot")
    created = clock.now
    with _board(project) as conn:
        question = _card(conn, project, "Choose the placeholder venue")
        capability = _card(conn, project, "Book the placeholder room")
        moved = _card(conn, project, "Choose the placeholder menu")
        clock.now = created + 900
        assert kanban_db.claim_task(conn, question) is not None
        assert kanban_db.block_task(
            conn, question, reason="Which placeholder venue?", kind="needs_input",
        ) is True
        clock.now = created + 1_200
        assert kanban_db.claim_task(conn, capability) is not None
        assert kanban_db.block_task(
            conn, capability, reason="Please connect the placeholder calendar.",
            kind="capability",
        ) is True
        clock.now = created + 1_500
        assert kanban_db.claim_task(conn, moved) is not None
        assert kanban_db.block_task(
            conn, moved, reason="Which placeholder menu?", kind="needs_input",
        ) is True
        clock.now = created + 1_600
        _owner_move(conn, moved, to_status="todo")
        _owner_move(conn, moved, to_status="blocked")

    decisions = {
        item["title"]: item
        for item in _decisions_for(owner, project, owner_waiting=True)
    }
    assert decisions["Choose the placeholder venue"]["created_at"] == _iso(created + 900)
    assert decisions["Choose the placeholder venue"]["reason"] == "Which placeholder venue?"
    assert decisions["Book the placeholder room"]["created_at"] == _iso(created + 1_200)
    # No current stop event: the creation time and the fixed sentence.
    assert decisions["Choose the placeholder menu"]["created_at"] == _iso(created)
    assert decisions["Choose the placeholder menu"]["reason"] == _DECISION_FALLBACK

    steward = ow.project_steward_snapshot(
        project_id=project["project_id"], owner_waiting=True,
    )
    needed = {item["title"]: item for item in steward["decisions_needed"]}
    assert needed["Choose the placeholder venue"] == {
        "title": "Choose the placeholder venue",
        "state": "Waiting for your answer",
        "reason": "Which placeholder venue?",
        "waiting_since": _iso(created + 900),
    }
    assert needed["Book the placeholder room"]["waiting_since"] == _iso(created + 1_200)
    assert needed["Choose the placeholder menu"]["waiting_since"] == _iso(created)
    assert needed["Choose the placeholder menu"]["reason"] == _DECISION_FALLBACK


def test_without_the_capability_every_output_keeps_todays_shape_and_selection(owner):
    """A reader that does not name owner_waiting_v1 sees today's answers."""
    project = _project(owner, "Legacy Pilot")
    with _board(project) as conn:
        gate = _card(conn, project, "Book the placeholder venue")
        _card(conn, project, "Plan the placeholder follow-up", parents=[gate])
        scheduled = _card(conn, project, "Send the placeholder reminder")
        assert kanban_db.schedule_task(conn, scheduled, reason="Later") is True
        _stopped(
            conn, project, "Book the placeholder room", kind="capability",
            reason="Please connect the placeholder calendar account.",
        )
        _stopped(
            conn, project, "Choose the placeholder menu", kind="needs_input",
            reason="Which placeholder menu?",
        )
        reviewed = _card(conn, project, "Check the placeholder draft")
        assert kanban_db.claim_task(conn, reviewed) is not None
        _park_for_review(conn, reviewed)
        _returned(conn, reviewed)
        [rework] = _vouched_rework(conn, reviewed)
        assert kanban_db.get_task(conn, rework).status == "triage"

    snapshot = ow.read_project_snapshot(owner, project["slug"])
    steward = snapshot["steward"]
    assert steward == ow.project_steward_snapshot(
        project_id=project["project_id"], lookback_days=7,
    ) | {"generated_at": steward["generated_at"]}
    # Today's selection: planned and scheduled count as active work, the
    # capability stop and the open rework card count as attention.
    assert sorted(item["title"] for item in steward["active_work"]) == [
        "Book the placeholder venue", "Check the placeholder draft",
        "Plan the placeholder follow-up", "Send the placeholder reminder",
    ]
    assert {item["title"] for item in steward["needs_attention"]} == {
        "Book the placeholder room", "Rework: Check the placeholder draft",
    }
    assert steward["decisions_needed"] == [
        {"title": "Choose the placeholder menu", "state": "Waiting for your answer"},
    ]
    for task in _tasks_by_title(snapshot).values():
        assert "owner_wait" not in task
    for run in snapshot["runs"]:
        assert set(run) == {"started_at", "finished_at", "receipt"}
        assert "stop_reason" not in run["receipt"]
        assert run["receipt"]["summary"] != _REWORK_SUMMARY
    assert _RECEIPT_FALLBACK in {run["receipt"]["summary"] for run in snapshot["runs"]}

    decisions = _decisions_for(owner, project)
    assert [(item["title"], item["kind"], item["reason"]) for item in decisions] == [
        ("Choose the placeholder menu", "owner_input", _DECISION_FALLBACK),
    ]
    assert set(decisions[0]) == {
        "decision_ref", "authority", "kind", "project_slug", "project_name",
        "title", "reason", "created_at",
    }


def test_an_idea_in_triage_is_no_problem_but_work_that_came_back_there_is_one(owner):
    project = _project(owner, "Placeholder ideas")
    with kanban_db.connect_closing(board=project["board"]) as conn:
        _card(conn, project, "Offer placeholder vouchers", triage=True)
        _card(conn, project, "Book the placeholder venue")

    def steward() -> dict:
        return ow.read_project_snapshot(owner, project["slug"], owner_waiting=True)["steward"]

    assert steward()["needs_attention"] == []
    assert steward()["execution"]["state"] == "working"

    with kanban_db.connect_closing(board=project["board"]) as conn:
        looping = _stopped(
            conn, project, "Reconnect the placeholder mailbox", kind="transient",
            reason="The placeholder mailbox does not answer.",
        )
        assert kanban_db.unblock_task(conn, looping)
        assert kanban_db.claim_task(conn, looping) is not None
        assert kanban_db.block_task(
            conn, looping, reason="The placeholder mailbox does not answer.", kind="transient",
            expected_run_id=kanban_db.get_task(conn, looping).current_run_id,
        )
        assert kanban_db.get_task(conn, looping).status == "triage"

    assert [item["title"] for item in steward()["needs_attention"]] == ["Reconnect the placeholder mailbox"]
    assert steward()["execution"]["state"] == "needs_attention"


def _with_an_idea(owner, **dispatch) -> dict:
    """A Project that holds one idea and nothing else, with its board's dispatch state as *dispatch* sets it."""
    project = _project(owner, "Placeholder ideas")
    with kanban_db.connect_closing(board=project["board"]) as conn:
        _card(conn, project, "Offer placeholder vouchers", triage=True)
    kanban_db.write_board_dispatch_state(project["board"], **dispatch)
    return project


def _execution(owner, project: dict) -> dict:
    return ow.read_project_snapshot(owner, project["slug"], owner_waiting=True)["steward"]["execution"]


@pytest.mark.parametrize("dispatch_enabled", [True, False])
def test_a_project_with_only_an_idea_waits_for_an_approval(owner, dispatch_enabled):
    project = _with_an_idea(owner, dispatch_enabled=dispatch_enabled)

    assert _execution(owner, project) == {
        "state": "waiting_for_approval",
        "summary": "Raphael is waiting for an approved milestone before starting work.",
        "paused": False,
    }


def test_a_project_with_only_an_idea_keeps_the_text_of_the_owners_pause(owner):
    project = _with_an_idea(owner, dispatch_enabled=False, dispatch_paused_by_owner=True)

    assert _execution(owner, project) == {
        "state": "paused", "summary": "Raphael is paused and will not start new work.", "paused": True,
    }


def test_an_idea_beside_finished_work_leaves_the_project_complete(owner):
    project = _with_an_idea(owner, dispatch_enabled=True)
    with kanban_db.connect_closing(board=project["board"]) as conn:
        finished = _card(conn, project, "Book the placeholder venue")
        assert kanban_db.claim_task(conn, finished) is not None
        assert kanban_db.complete_task(conn, finished, summary="booked") is True

    assert _execution(owner, project) == {
        "state": "complete", "summary": "The approved work is complete.", "paused": False,
    }


def test_a_worker_pinned_to_its_board_reads_every_projects_waits(
    tmp_path, monkeypatch,
):
    """The production proof, read under the environment a worker really gets.

    The dispatcher pins a worker to its own board (``HERMES_KANBAN_DB`` +
    ``HERMES_KANBAN_BOARD``), names its task (``HERMES_KANBAN_TASK``) and points
    ``HERMES_HOME`` at a profile home under the shared root. The steward read
    and the Decisions list must still reach the OTHER Project's board and the
    root register from there.
    """
    import sqlite3
    root = tmp_path / "hermes_root"
    profile_home = root / "profiles" / "worker"
    profile_home.mkdir(parents=True)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(root))
    kanban_db._INITIALIZED_PATHS.clear()
    kanban_db.init_db()
    owner = ow.resolve_owner_context()
    first = _project(owner, "First Pilot")
    second = _project(owner, "Second Pilot")
    # The Projects live in the root registry. The Decisions list still reads
    # the active profile's own registry, so the worker holds a copy of it.
    with contextlib.closing(sqlite3.connect(root / "projects.db")) as source:
        with contextlib.closing(sqlite3.connect(profile_home / "projects.db")) as target:
            source.backup(target)
    monkeypatch.setenv("HERMES_HOME", str(profile_home))
    with _board(first) as conn:
        pinned = _stopped(
            conn, first, "Book the placeholder room", kind="capability",
            reason="Please connect the placeholder calendar.",
        )
    with _board(second) as conn:
        _stopped(
            conn, second, "Choose the placeholder venue", kind="needs_input",
            reason="Which placeholder venue?",
        )
        _stopped(
            conn, second, "Book the placeholder hall", kind="capability",
            reason="Please connect the placeholder booking account.",
        )
        _gave_up(conn, second, "Retry the placeholder upload")

    paths = {
        project["slug"]: kanban_db.board_dir(project["board"]) / "kanban.db"
        for project in (first, second)
    }

    # Exactly what ``_default_spawn`` injects into the worker subprocess.
    board_db = paths[first["slug"]]
    monkeypatch.setenv("HERMES_KANBAN_DB", str(board_db))
    monkeypatch.setenv("HERMES_KANBAN_BOARD", first["board"])
    monkeypatch.setenv("HERMES_KANBAN_TASK", pinned)
    with contextlib.closing(kanban_db.connect()) as conn:
        opened = conn.execute("PRAGMA database_list").fetchone()[2]
    assert os.path.realpath(opened) == os.path.realpath(board_db)

    decisions = ow.list_owner_decisions(owner, owner_waiting=True)["data"]
    stewards = {
        project["slug"]: ow.project_steward_snapshot(
            project_id=project["project_id"], owner_waiting=True,
        )
        for project in (first, second)
    }

    # The independent count, straight from each board's own rows.
    expected: dict[str, int] = {}
    for project in (first, second):
        path = paths[project["slug"]]
        with contextlib.closing(kanban_db.connect(db_path=path)) as conn:
            expected[project["slug"]] = conn.execute(
                "SELECT COUNT(*) AS n FROM tasks WHERE project_id = ? "
                "AND task_kind = 'work' AND status = 'blocked' "
                "AND (block_kind IN ('needs_input', 'capability') "
                "OR id IN (SELECT task_id FROM task_events WHERE kind = 'gave_up'))",
                (project["project_id"],),
            ).fetchone()["n"]
    assert expected == {first["slug"]: 1, second["slug"]: 3}
    for slug, count in expected.items():
        assert sum(
            item["project_slug"] == slug and item["kind"] == "owner_input"
            for item in decisions
        ) == count
        assert len(stewards[slug]["decisions_needed"]) == count
        assert stewards[slug]["execution"]["state"] == "waiting_for_you"
    assert stewards[second["slug"]]["needs_attention"] == []

    # Pinned to one board, the worker still reaches the root.
    assert kanban_db.kanban_home() == root
    assert kanban_db.register_db_path() == root / "kanban" / "board_register.db"
    entry = kanban_db.get_register_entry(second["board"])
    assert entry is not None
    assert entry.lifecycle is kanban_db.BoardLifecycle.LIVE


def test_activity_uses_each_attempts_own_stop_after_a_resume(owner):
    project = _project(owner, "Cake menu")
    with _board(project) as conn:
        task = _stopped(conn, project, "Cake photo", kind="capability", reason="The picture viewer is missing.")
        assert kanban_db.unblock_task(conn, task)
        assert kanban_db.claim_task(conn, task) is not None
        assert kanban_db.block_task(conn, task, kind="needs_input", reason="Which cake should we show?")
    snapshot = ow.read_project_snapshot(owner, project["slug"], run_context=True, owner_waiting=True)
    assert [run["receipt"]["stop_reason"] for run in snapshot["runs"]] == [
        "Which cake should we show?",
        _NEXT_LINE,
    ]


_TECHNICAL = {
    "capability": "The page check has no build folder.",
    "needs_input": f"Please open {_PATH} for the cake photo.",
}


@pytest.mark.parametrize("kinds", [("capability", "needs_input"), ("needs_input", "capability")])
def test_the_fixed_question_brings_both_choices_to_every_place_once(owner, kinds):
    """A1: the waiting line, the lead's list and Activity show the choices too. Decisions shows them one time."""
    project = _project(owner, "Cake menu")
    earlier, current = kinds
    with _board(project) as conn:
        task = _stopped(conn, project, "Cake photo", kind=earlier, reason=_TECHNICAL[earlier])
        assert kanban_db.unblock_task(conn, task)
        assert kanban_db.claim_task(conn, task) is not None
        assert kanban_db.block_task(conn, task, kind=current, reason=_TECHNICAL[current])

    snapshot = ow.read_project_snapshot(owner, project["slug"], run_context=True, owner_waiting=True)
    assert _tasks_by_title(snapshot)["Cake photo"]["owner_wait"]["reason"] == _NEXT_LINE
    assert [wait["reason"] for wait in snapshot["steward"]["decisions_needed"]] == [_NEXT_LINE]
    lead = ow.project_steward_snapshot(project_id=project["project_id"], owner_waiting=True)
    assert [wait["reason"] for wait in lead["decisions_needed"]] == [_NEXT_LINE]
    # The current stop, then the one before it.
    assert [run["receipt"]["stop_reason"] for run in snapshot["runs"]] == [_NEXT_LINE, _NEXT_LINE]

    # Without the question object the reason is the only place for the choices. With it, the reason leaves them out.
    alone, = ow.list_owner_decisions(owner, owner_waiting=True)["data"]
    assert "question" not in alone and alone["reason"] == _NEXT_LINE
    asked, = ow.list_owner_decisions(owner, owner_waiting=True, owner_answer=True)["data"]
    question = asked["question"]
    assert asked["reason"] == question["text"] == _NEXT_STEP
    assert _NEXT_LINE == " ".join([
        question["text"], *(f"{choice['n']}. {choice['sentence']}" for choice in question["choices"]),
    ])

    assert "\n" not in _NEXT_LINE and len(_NEXT_LINE.encode("utf-16-le")) <= 2 * 500
    shown = json.dumps([snapshot, lead, alone, asked])
    assert "build folder" not in shown and _PATH not in shown


def test_a_later_breaker_stop_does_not_replace_an_earlier_activity_question(owner):
    project = _project(owner, "Cake delivery")
    with _board(project) as conn:
        task = _stopped(conn, project, "Cake order", kind="needs_input", reason="Which cake should we show?")
        assert kanban_db.unblock_task(conn, task)
        assert kanban_db.claim_task(conn, task) is not None
        kanban_db._record_spawn_failure(conn, task, "Cannot start", failure_limit=1)
    snapshot = ow.read_project_snapshot(owner, project["slug"], run_context=True, owner_waiting=True)
    assert _tasks_by_title(snapshot)["Cake order"]["owner_wait"]["reason"] == kanban_db.GAVE_UP_OWNER_REASON
    assert [run["receipt"]["stop_reason"] for run in snapshot["runs"] if "stop_reason" in run["receipt"]] == [
        "Which cake should we show?",
    ]


@pytest.mark.parametrize(("reason", "display", "beside_choices"), [
    pytest.param("Can I use " + "glpat-" + "z" * 20 + " for this?", _NEXT_LINE, _NEXT_STEP, id="masked"),
    pytest.param("How big?\nWhich  color?", "How big? Which color?", "How big? Which color?", id="lines"),
])
def test_plain_stop_display_on_every_read(owner, reason, display, beside_choices):
    project = _project(owner, "Cake menu")
    with _board(project) as conn:
        _stopped(conn, project, "Cake order", kind="needs_input", reason=reason)
    snapshot = ow.read_project_snapshot(owner, project["slug"], run_context=True, owner_waiting=True)
    assert _tasks_by_title(snapshot)["Cake order"]["owner_wait"]["reason"] == display
    assert snapshot["steward"]["decisions_needed"][0]["reason"] == display
    assert snapshot["runs"][0]["receipt"]["stop_reason"] == display
    for answer in (False, True):
        item, = ow.list_owner_decisions(owner, owner_waiting=True, owner_answer=answer)["data"]
        assert item["reason"] == (beside_choices if answer else display)
        if answer:
            assert item["question"]["text"] == (_NEXT_STEP if display == _NEXT_LINE else reason)
            assert len(item["question"]["choices"]) == (2 if display == _NEXT_LINE else 0)


def _with_short_key(length: int) -> str:
    """A name of ``length`` characters with a key of two characters. The mask of the key has three."""
    return "Bake the cake ".ljust(length - 22, "s") + ' with TOKEN="ab" today'


@pytest.mark.parametrize("over", [0, 1])
def test_a_masked_title_or_project_name_is_whole_or_replaced_in_every_place(owner, over):
    """A title has room for 240 characters and a Project name for 160, the mask included. No place cuts them."""
    title, name = _with_short_key(239 + over), _with_short_key(159 + over)
    project = _project(owner, "Cake menu")
    with projects_db.connect_closing() as conn:
        assert projects_db.update_project(conn, project["project_id"], name=name)
    with _board(project) as conn:
        _stopped(conn, project, title, kind="needs_input", reason="Which cake should we show?")
    if over:
        title = "This piece of work has a title Raphael cannot show here."
        name = "This project has a name Raphael cannot show here."
    title, name = (text.replace('"ab"', '"***"') for text in (title, name))

    snapshot = ow.read_project_snapshot(owner, project["slug"], run_context=True, owner_waiting=True)
    lead = ow.project_steward_snapshot(project_id=project["project_id"], owner_waiting=True)
    item, = ow.list_owner_decisions(owner, owner_waiting=True)["data"]
    assert [
        *_tasks_by_title(snapshot), snapshot["runs"][0]["task_title"],
        snapshot["steward"]["decisions_needed"][0]["title"], lead["decisions_needed"][0]["title"], item["title"],
    ] == [title] * 5
    assert [
        snapshot["project"]["name"], snapshot["steward"]["project"]["name"], lead["project"]["name"],
        item["project_name"],
    ] == [name] * 4


def test_activity_shows_the_whole_reason_of_a_retry_and_a_masked_one_that_is_too_long_changes_nothing(owner):
    """A retry reason has room for 2000 characters. The mask of a short phone number is three characters longer."""
    project = _project(owner, "Cake delivery")
    with _board(project) as conn:
        task = _stopped(conn, project, "Cake order", kind="capability", reason="The picture viewer is missing.")

    def retry(length: int) -> str:
        reason = "The baker has flour. ".ljust(length - 22, "s") + " Call +12345678 again."
        args = {"idempotency_key": f"retry-{length}", "project_id": project["project_id"], "task_id": task}
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(ow, "_confirm", lambda *_args, **_kwargs: {"approved": True})
            ow.retry_task(_retry_authorized_context(owner, **args, reason=reason), **args, reason=reason)
        return reason.replace("+12345678", "+123****5678")

    def receipt() -> dict:
        run, = ow.read_project_snapshot(owner, project["slug"], run_context=True, owner_waiting=True)["runs"]
        return run["receipt"]

    before = receipt()
    with pytest.raises(ow.OwnerWorkspaceError, match="at most 2000 characters"):
        retry(1998)
    assert receipt() == before and "owner_retry" not in before
    shown = retry(1997)
    assert receipt()["owner_retry"]["reason"] == shown and len(shown) == 2000


@pytest.mark.parametrize("payload", [{}, {"kind": "unknown"}])
@pytest.mark.parametrize("resume", [False, True])
def test_activity_requires_a_known_kind_before_showing_a_stop(owner, payload, resume):
    project = _project(owner, "Cake menu")
    with _board(project) as conn:
        task = _stopped(conn, project, "Cake photo", kind="capability", reason="Install a viewer before running this check.")
        if resume:
            assert kanban_db.unblock_task(conn, task)
        with kanban_db.write_txn(conn):
            conn.execute("UPDATE task_events SET payload = ? WHERE task_id = ? AND kind = 'blocked'",
                         (json.dumps(payload), task))
    snapshot = ow.read_project_snapshot(owner, project["slug"], run_context=True, owner_waiting=True)
    assert snapshot["runs"][0]["receipt"]["stop_reason"] == "Work stopped and needs attention."


def test_activity_hides_the_dependency_reason_and_keeps_the_brief_stop_summary(owner):
    project = _project(owner, "Cake menu")
    with _board(project) as conn:
        parent = _card(conn, project, "Bake the cake")
        task = _card(conn, project, "Take a picture")
        assert kanban_db.claim_task(conn, task) is not None
        kanban_db.link_tasks(conn, parent_id=parent, child_id=task)
        assert kanban_db.block_task(conn, task, kind="dependency", reason="Install the picture viewer in the git worktree.")
        _stopped(conn, project, "Send the menu", kind="transient", reason="The mailbox is busy.")
    snapshot = ow.read_project_snapshot(owner, project["slug"], run_context=True, owner_waiting=True)
    assert {run["task_title"]: run["receipt"]["stop_reason"] for run in snapshot["runs"]} == {
        "Take a picture": "This work is waiting for other work to finish.",
        "Send the menu": "The mailbox is busy.",
    }


@pytest.mark.parametrize(("stored", "display"), [
    (None, _RECEIPT_FALLBACK),
    ("", _RECEIPT_FALLBACK),
    ("Install a viewer.", _RECEIPT_FALLBACK),
    ('["Install a viewer."]', _RECEIPT_FALLBACK),
    ("null", _RECEIPT_FALLBACK),
    ('{"kind": "capability"}', _NEXT_LINE),
    ('{"kind": "needs_input"}', _NEXT_LINE),
    ('{"kind": "needs_input", "reason": -1}', _NEXT_LINE),
])
@pytest.mark.parametrize("resume", [False, True])
def test_activity_shows_a_whole_text_for_every_stored_stop(owner, stored, display, resume):
    project = _project(owner, "Cake menu")
    with _board(project) as conn:
        task = _stopped(conn, project, "Cake photo", kind="capability", reason="Install a viewer before running this check.")
        if resume:
            assert kanban_db.unblock_task(conn, task)
        with kanban_db.write_txn(conn):
            conn.execute("UPDATE task_events SET payload = ? WHERE task_id = ? AND kind = 'blocked'", (stored, task))
    snapshot = ow.read_project_snapshot(owner, project["slug"], run_context=True, owner_waiting=True)
    assert snapshot["runs"][0]["receipt"]["stop_reason"] == display
    assert "viewer" not in json.dumps(snapshot)


def test_activity_never_shows_the_stop_of_another_card(owner):
    project = _project(owner, "Cake menu")
    with _board(project) as conn:
        first = _stopped(conn, project, "Cake photo", kind="needs_input", reason="Which cake should we show?")
        second = _stopped(conn, project, "Cake order", kind="needs_input", reason="How many cakes do we need?")
        with kanban_db.write_txn(conn):
            conn.execute(
                "UPDATE task_events SET run_id = (SELECT MAX(id) FROM task_runs WHERE task_id = ?) "
                "WHERE task_id = ? AND kind = 'blocked'", (first, second),
            )
    snapshot = ow.read_project_snapshot(owner, project["slug"], run_context=True, owner_waiting=True)
    assert sorted(run["receipt"]["stop_reason"] for run in snapshot["runs"]) == [
        "Which cake should we show?", _RECEIPT_FALLBACK,
    ]


@pytest.mark.parametrize(("reader", "page"), [
    ("owner_wait_texts", "project"), ("_run_stop_reasons", "project"), ("owner_wait_texts", "lead"),
])
def test_a_failed_read_of_a_stop_shows_no_text_in_its_place(owner, monkeypatch, reader, page):
    project = _project(owner, "Cake menu")
    with _board(project) as conn:
        _stopped(conn, project, "Cake photo", kind="capability", reason="Install a viewer before running this check.")
    real = getattr(ow, reader)

    class _Unreadable:
        def execute(self, *_args):
            raise sqlite3.OperationalError("disk I/O error")

    def shown():
        if page == "lead":
            steward = ow.project_steward_snapshot(project_id=project["project_id"], owner_waiting=True)
            return steward["decisions_needed"][0]["reason"]
        snapshot = ow.read_project_snapshot(owner, project["slug"], run_context=True, owner_waiting=True)
        return snapshot["runs"][0]["receipt"]["stop_reason"]

    with monkeypatch.context() as patch:
        patch.setattr(ow, reader, lambda _conn, *args: real(_Unreadable(), *args))
        with pytest.raises(ow.OwnerWorkspaceError) as raised:
            shown()
    assert raised.value.code == "snapshot_unavailable"
    assert shown() == _NEXT_LINE


def test_a_worker_pinned_to_its_board_reads_the_owners_question_on_every_board(tmp_path, monkeypatch):
    """The dispatcher gives a worker its own board and a profile home. Every other board must still answer."""
    root = tmp_path / "hermes_root"
    profile_home = root / "profiles" / "worker"
    profile_home.mkdir(parents=True)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(root))
    kanban_db._INITIALIZED_PATHS.clear()
    kanban_db.init_db()
    owner = ow.resolve_owner_context()
    first, second = _project(owner, "Cake menu"), _project(owner, "Concert dates")
    with contextlib.closing(sqlite3.connect(root / "projects.db")) as source:
        with contextlib.closing(sqlite3.connect(profile_home / "projects.db")) as target:
            source.backup(target)
    monkeypatch.setenv("HERMES_HOME", str(profile_home))
    question = "May we publish the concert dates?"
    with _board(first) as conn:
        pinned = _stopped(conn, first, "Cake photo", kind="capability", reason="Install a viewer before running this check.")
    with _board(second) as conn:
        _stopped(conn, second, "Concert poster", kind="capability", reason="The poster check needs a git worktree.")
        _stopped(conn, second, "Concert page", kind="capability", reason="The page check has no build folder.")
        _stopped(conn, second, "Concert news", kind="needs_input", reason=question)
    files = {project["slug"]: kanban_db.board_dir(project["board"]) / "kanban.db" for project in (first, second)}

    # Exactly what ``_default_spawn`` injects into the worker subprocess.
    monkeypatch.setenv("HERMES_KANBAN_DB", str(files[first["slug"]]))
    monkeypatch.setenv("HERMES_KANBAN_BOARD", first["board"])
    monkeypatch.setenv("HERMES_KANBAN_TASK", pinned)

    # The independent count, straight from each board file.
    counted = {}
    for slug, path in files.items():
        with contextlib.closing(sqlite3.connect(path)) as conn:
            counted[slug] = dict(conn.execute(
                "SELECT block_kind, COUNT(*) FROM tasks WHERE status = 'blocked' GROUP BY block_kind",
            ).fetchall())
    assert counted == {first["slug"]: {"capability": 1}, second["slug"]: {"capability": 2, "needs_input": 1}}

    decisions = ow.list_owner_decisions(owner, owner_waiting=True, owner_answer=True)["data"]
    for project in (first, second):
        count = counted[project["slug"]]
        asked = [question] * count.get("needs_input", 0)
        items = [item for item in decisions if item["project_slug"] == project["slug"]]
        assert sorted(item["reason"] for item in items) == sorted([_NEXT_STEP] * count["capability"] + asked)
        assert sorted(item["question"]["text"] for item in items) == sorted([_NEXT_STEP] * count["capability"] + asked)
        expected = sorted([_NEXT_LINE] * count["capability"] + asked)
        steward = ow.project_steward_snapshot(project_id=project["project_id"], owner_waiting=True)
        assert sorted(item["reason"] for item in steward["decisions_needed"]) == expected
        snapshot = ow.read_project_snapshot(owner, project["slug"], run_context=True, owner_waiting=True)
        assert sorted(run["receipt"]["stop_reason"] for run in snapshot["runs"]) == expected

    assert kanban_db.register_db_path() == root / "kanban" / "board_register.db"
    assert kanban_db.get_register_entry(second["board"]).lifecycle is kanban_db.BoardLifecycle.LIVE
