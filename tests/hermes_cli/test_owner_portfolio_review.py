"""Read the daily portfolio without granting another work authority."""

import contextlib
import json
import multiprocessing
import os
import sqlite3
import time

import pytest
import yaml

from hermes_cli import kanban_db, owner_portfolio_review as portfolio, owner_project_review as review, owner_workspace
from hermes_cli import projects_db
from hermes_cli.owner_text import check_owner_text
from tests.hermes_cli.test_owner_project_review_plans import _logical_state
from tests.hermes_cli.test_owner_project_review_record import REFUSED_NAMES, _refusals
from tests.hermes_cli.test_owner_project_review_result import NOW, _quiet_project, _suggestion, root  # noqa: F401
from tests.hermes_cli.test_owner_project_review_cycle import _enter_planning_worker, _written_at
from tools import budget_config

SUMMARIES = "project-summaries"
RESULT = {"conflicts": [], "priorities": ["Meeting Plan: Book the room."], "shared_blockers": []}


def _portfolio_on(root, *projects):
    (root / "config.yaml").write_text(yaml.safe_dump({"owner_review": {
        "enabled": True, "allowlist": [project.id for project in projects], "portfolio": True,
    }}))


def _project_board(project):
    return kanban_db.connect_closing(kanban_db.kanban_db_path(board=project.board_slug), board=project.board_slug)


def _summaries():
    return kanban_db.connect_closing(kanban_db.kanban_db_path(board=SUMMARIES), board=SUMMARIES)


def _portfolio_keys():
    with _summaries() as board:
        return sorted(row[0] for row in board.execute(
            "SELECT idempotency_key FROM tasks WHERE created_by='project-review' "
            "AND idempotency_key LIKE 'project-review:portfolio:%'",
        ))


def _portfolio_body(day="2026-11-09"):
    with _summaries() as board:
        return board.execute(
            "SELECT body FROM tasks WHERE idempotency_key=?", (f"project-review:portfolio:{day}:0",),
        ).fetchone()[0]


def _frozen(body):
    [line] = [line for line in body.splitlines() if line.startswith("Portfolio input: ")]
    return json.loads(line.removeprefix("Portfolio input: "))


def _finish_portfolio(result, day="2026-11-09"):
    with _summaries() as board:
        task_id = board.execute(
            "SELECT id FROM tasks WHERE idempotency_key=?", (f"project-review:portfolio:{day}:0",),
        ).fetchone()[0]
        assert kanban_db.claim_task(board, task_id) is not None
        assert kanban_db.complete_task(board, task_id, summary="Reviewed the Projects together.",
                                       metadata={"portfolio_review": result})
    return task_id


def _finish_project_review(project, metadata, day="2026-11-09"):
    with _summaries() as board:
        task_id = board.execute(
            "SELECT id FROM tasks WHERE idempotency_key=?", (f"project-review:{project.id}:{day}:0",),
        ).fetchone()[0]
        assert kanban_db.claim_task(board, task_id) is not None
        assert kanban_db.complete_task(board, task_id, summary="Reviewed the room plan.", metadata=metadata)


def _news(*projects):
    """A comment on each Project's work: material news, so each Project gets a review task."""
    for project in projects:
        with _project_board(project) as board:
            task_id = board.execute("SELECT id FROM tasks WHERE task_kind='work' ORDER BY created_at,id").fetchone()[0]
            kanban_db.add_comment(board, task_id, "default", "The room needs a larger table.")


def _brief(registry, day):
    return projects_db.get_portfolio_review_brief(registry, day)


VALID_REVIEW = {"project_review": {
    "summary": {"outcome": "The room needs a booking.", "next_action": "Book the room.", "owner_decision": None},
    "brief": {"headline": "The room needs a booking.", "what_changed": "Book the room is ready.",
              "next_step": "Book the room.", "needs_you": None},
    "classification": [], "proposed_closures": [],
}}


class _Budget:
    """A tool budget whose kanban_show threshold the test chooses."""

    def __init__(self, threshold):
        self.threshold = threshold

    def resolve_threshold(self, tool_name):
        return self.threshold


def _owner_waits(root, *projects):
    """Each Project's work card waits for the owner's answer. The review cursor moves past that news."""
    for project in projects:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(time, "time", lambda: NOW - 86400)
            with _project_board(project) as board:
                card = board.execute("SELECT id FROM tasks WHERE task_kind='work' ORDER BY created_at,id").fetchone()[0]
                assert kanban_db.block_task(board, card, reason="Which room?", kind="needs_input")
                cursor = board.execute("SELECT MAX(id) FROM task_events").fetchone()[0]
        with projects_db.connect_closing(root / "projects.db") as registry:
            with kanban_db.write_txn(registry):
                registry.execute("UPDATE project_review_state SET event_cursor=? WHERE project_id=?", (cursor, project.id))


def _waiting_pair(root):
    """Two quiet Projects whose work waits for the owner: the least a portfolio review needs."""
    pair = _quiet_project(root, "Meeting Plan"), _quiet_project(root, "Guest Visit")
    _owner_waits(root, *pair)
    return pair


def _complete_project(root, name, *, suggestion=True):
    """A quiet Project whose one work card is done, so its approved work is complete; with one pending suggestion
    unless ``suggestion`` is false.

    The review cursor moves past that news, so the complete Project gets no review of the day.
    """
    project = _quiet_project(root, name)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(time, "time", lambda: NOW - 86400)
        with _project_board(project) as board:
            card = board.execute("SELECT id FROM tasks WHERE task_kind='work'").fetchone()[0]
            assert kanban_db.complete_task(board, card, summary="Done.")
            if suggestion:
                _suggestion(board, project)
            cursor = board.execute("SELECT MAX(id) FROM task_events").fetchone()[0]
    with projects_db.connect_closing(root / "projects.db") as registry:
        with kanban_db.write_txn(registry):
            registry.execute("UPDATE project_review_state SET event_cursor=? WHERE project_id=?", (cursor, project.id))
    assert owner_workspace.project_steward_snapshot(project_id=project.id)["execution"]["state"] == "complete"
    return project


def _parallel_portfolio_tick(barrier, results):
    try:
        barrier.wait(timeout=15)
        made = review.review_tick(NOW)
    except Exception as exc:
        results.put(("error", type(exc).__name__))
    else:
        results.put(("ok", made))


@pytest.mark.parametrize("fault", [None, "changes", "unknown_project", "too_many", "long"])
def test_quiet_projects_get_one_portfolio_review_and_one_text_result(root, fault):
    first, second = _waiting_pair(root)
    (root / "config.yaml").write_text(yaml.safe_dump({"owner_review": {
        "enabled": True, "allowlist": [first.id, second.id], "portfolio": True,
    }}))
    paths = [kanban_db.kanban_db_path(board=project.board_slug) for project in (first, second)]
    before = [_logical_state(path) for path in paths]
    assert review.review_tick(NOW) == 1
    path = kanban_db.kanban_db_path(board="project-summaries")
    with kanban_db.connect_closing(path, board="project-summaries") as board:
        tasks = board.execute("SELECT id,idempotency_key,body FROM tasks WHERE created_by='project-review'").fetchall()
        assert len(tasks) == 1
        task = tasks[0]
        assert task["idempotency_key"] == "project-review:portfolio:2026-11-09:0"
        [line] = [line for line in task["body"].splitlines() if line.startswith("Portfolio input: ")]
        frozen = json.loads(line.removeprefix("Portfolio input: "))
        assert {item["name"] for item in frozen["projects"]} == {"Meeting Plan", "Guest Visit"}
        for item in frozen["projects"]:
            assert set(item) == {"name", "review_state", "brief", "owner_steps", "oldest_answer_days"}
            assert item["review_state"] == "reviewed"
            assert set(item["brief"]) == {"needs_you"}
        task_id = task["id"]
    assert review.review_tick(NOW + 1) == 0
    result = {"conflicts": [], "priorities": ["Meeting Plan: Book the room."], "shared_blockers": []}
    if fault == "changes":
        result["changes"] = [{"action": "cancel"}]
    elif fault == "unknown_project":
        result["priorities"] = ["Unlisted Project: Cancel its work."]
    elif fault == "too_many":
        result["priorities"] *= 6
    elif fault == "long":
        result["priorities"] = ["Meeting Plan: " + "x" * 200]
    with kanban_db.connect_closing(path, board="project-summaries") as board:
        assert kanban_db.claim_task(board, task_id) is not None
        assert kanban_db.complete_task(board, task_id, summary="Reviewed the two plans.", metadata={"portfolio_review": result})
    assert review.review_tick(NOW + 2) == 0
    assert review.review_tick(NOW + 3) == 0
    with projects_db.connect_closing(root / "projects.db") as registry:
        brief = projects_db.get_portfolio_review_brief(registry, "2026-11-09")
        if fault is None:
            assert {key: brief[key] for key in result} == result
            assert brief["revision"] == 1
        else:
            assert brief is None
        assert review.budget(registry, "2026-11-09") == (0, 1)
    with kanban_db.connect_closing(path, board="project-summaries") as board:
        assert board.execute("SELECT COUNT(*) FROM tasks WHERE created_by='project-review'").fetchone()[0] == 1
    assert [_logical_state(path) for path in paths] == before


@pytest.mark.parametrize("when", ["open", "before_timeout", "timeout", "capped", "failed"])
def test_portfolio_waits_for_project_reviews_or_the_two_hour_limit(root, when):
    project, other = _waiting_pair(root)
    (root / "config.yaml").write_text(yaml.safe_dump({"owner_review": {
        "enabled": True, "allowlist": [project.id, other.id], "portfolio": True,
        "daily_cap": 0 if when == "capped" else 20,
    }}))
    with kanban_db.connect_closing(kanban_db.kanban_db_path(board=project.board_slug), board=project.board_slug) as board:
        task_id = board.execute("SELECT id FROM tasks WHERE task_kind='work'").fetchone()[0]
        kanban_db.add_comment(board, task_id, "default", "The room needs a larger table.")
    assert review.review_tick(NOW) == 1
    if when == "failed":
        with kanban_db.connect_closing(kanban_db.kanban_db_path(board="project-summaries"), board="project-summaries") as board:
            task_id = board.execute("SELECT id FROM tasks WHERE created_by='project-review'").fetchone()[0]
            assert kanban_db.claim_task(board, task_id) is not None
            assert kanban_db.complete_task(board, task_id, summary="The review could not be used.", metadata={"project_review": {}})
    later = NOW + {"open": 1, "before_timeout": 7199, "timeout": 7200, "capped": 1, "failed": 1}[when]
    assert review.review_tick(later) == int(when in {"timeout", "failed"})
    with kanban_db.connect_closing(kanban_db.kanban_db_path(board="project-summaries"), board="project-summaries") as board:
        keys = [row[0] for row in board.execute("SELECT idempotency_key FROM tasks WHERE created_by='project-review'")]
    expected = [] if when == "capped" else [f"project-review:{project.id}:2026-11-09:0"]
    if when in {"timeout", "capped", "failed"}:
        expected.append("project-review:portfolio:2026-11-09:0")
    assert sorted(keys) == sorted(expected)
    if when in {"timeout", "capped", "failed"}:
        with kanban_db.connect_closing(kanban_db.kanban_db_path(board="project-summaries"), board="project-summaries") as board:
            body = board.execute("SELECT body FROM tasks WHERE idempotency_key=?", (expected[-1],)).fetchone()[0]
        [line] = [line for line in body.splitlines() if line.startswith("Portfolio input: ")]
        frozen = json.loads(line.removeprefix("Portfolio input: "))
        assert frozen["projects"][0]["review_state"] == "not reviewed today"


def test_a_complete_project_with_an_owner_step_and_no_review_of_the_day_does_not_hold_the_portfolio_back(root):
    project, other = _waiting_pair(root)
    done = _complete_project(root, "Design Loop")
    _portfolio_on(root, project, other, done)

    # The first tick of the day settles the two quiet Projects; the complete one has no news and no review to wait for.
    assert review.review_tick(NOW) == 1

    with _summaries() as board:
        keys = [row[0] for row in board.execute("SELECT idempotency_key FROM tasks WHERE created_by='project-review'")]
    assert keys == ["project-review:portfolio:2026-11-09:0"]
    frozen = _frozen(_portfolio_body())
    assert sorted(frozen["project_scope"]) == sorted([project.id, other.id, done.id])
    [record] = [item for item in frozen["projects"] if item["name"] == "Design Loop"]
    assert record["review_state"] == "not reviewed today"
    assert record["owner_steps"] == {"answers": 0, "suggestions": 1, "plan_approvals": 0}
    with projects_db.connect_closing(root / "projects.db") as registry:
        state = registry.execute(
            "SELECT last_reviewed_date, open_task_id FROM project_review_state WHERE project_id=?", (done.id,),
        ).fetchone()
        assert tuple(state) == ("2026-11-08", None)
        assert projects_db.get_project_review_brief(registry, done.id) is None


def _complete_project_with_news(root):
    """The waiting pair and a complete Project with an owner step and news, so it gets a review task of the day."""
    project, other = _waiting_pair(root)
    done = _complete_project(root, "Design Loop")
    _portfolio_on(root, project, other, done)
    _news(done)
    return project, other, done


def _finish_complete_review(done):
    """Store the review of the complete Project; it classifies the pending suggestion, the one owner step its review covers."""
    with _project_board(done) as board:
        tasks = [row[0] for row in board.execute("SELECT id FROM tasks WHERE task_kind!='work' ORDER BY created_at,id")]
    payload = {"project_review": {**VALID_REVIEW["project_review"], "classification": [
        {"item": task, "class": "still actionable", "evidence": [f"suggestions:{task}"]} for task in tasks
    ]}}
    _finish_project_review(done, payload)


def _open_task_id(root, project):
    with projects_db.connect_closing(root / "projects.db") as registry:
        return registry.execute(
            "SELECT open_task_id FROM project_review_state WHERE project_id=?", (project.id,),
        ).fetchone()[0]


def test_a_complete_project_with_an_open_review_task_holds_the_portfolio_back_until_its_review_is_stored(root):
    project, other, done = _complete_project_with_news(root)

    assert review.review_tick(NOW) == 1
    assert _open_task_id(root, done) is not None
    assert review.review_tick(NOW + 1) == 0
    assert _portfolio_keys() == []

    _finish_complete_review(done)
    assert review.review_tick(NOW + 2) == 1

    assert _open_task_id(root, done) is None
    assert _portfolio_keys() == ["project-review:portfolio:2026-11-09:0"]
    [record] = [item for item in _frozen(_portfolio_body())["projects"] if item["name"] == "Design Loop"]
    assert record["review_state"] == "reviewed"
    assert record["owner_steps"] == {"answers": 0, "suggestions": 1, "plan_approvals": 0}


def test_a_complete_project_with_an_open_review_task_does_not_hold_the_portfolio_back_after_two_hours(root):
    project, other, done = _complete_project_with_news(root)
    assert review.review_tick(NOW) == 1
    open_task = _open_task_id(root, done)
    assert open_task is not None

    assert review.review_tick(NOW + 7199) == 0
    assert _portfolio_keys() == []
    assert review.review_tick(NOW + 7200) == 1

    review_key = f"project-review:{done.id}:2026-11-09:0"
    with _summaries() as board:
        keys = sorted(row[0] for row in board.execute("SELECT idempotency_key FROM tasks WHERE created_by='project-review'"))
    assert keys == sorted([review_key, "project-review:portfolio:2026-11-09:0"])
    assert _open_task_id(root, done) == open_task
    with projects_db.connect_closing(root / "projects.db") as registry:
        # The input and its texts are what _input writes for this Project; the daily cap counts the one review and one portfolio.
        assert _frozen(_portfolio_body()) == portfolio._input(registry, [project, other], "2026-11-09", NOW + 7200, [done])
        assert review.budget(registry, "2026-11-09") == (1, 1)
    [record] = [item for item in _frozen(_portfolio_body())["projects"] if item["name"] == "Design Loop"]
    assert record["review_state"] == "not reviewed today"
    assert record["owner_steps"] == {"answers": 0, "suggestions": 1, "plan_approvals": 0}


def test_a_complete_project_with_a_review_task_still_open_from_the_day_before_does_not_hold_the_portfolio_back(root):
    project, other, done = _complete_project_with_news(root)
    assert review.review_tick(NOW) == 1
    open_task = _open_task_id(root, done)
    assert open_task is not None
    with projects_db.connect_closing(root / "projects.db") as registry:
        registry.execute("UPDATE project_review_state SET open_review_date='2026-11-08' WHERE project_id=?", (done.id,))
        registry.commit()

    assert review.review_tick(NOW + 1) == 1

    assert _portfolio_keys() == ["project-review:portfolio:2026-11-09:0"]
    assert _open_task_id(root, done) == open_task


def test_the_readiness_check_creates_no_state_row_for_a_complete_project(root):
    project, other = _waiting_pair(root)
    done = _complete_project(root, "Design Loop")
    _portfolio_on(root, project, other, done)
    with projects_db.connect_closing(root / "projects.db") as registry:
        registry.execute("DELETE FROM project_review_state WHERE project_id=?", (done.id,))
        registry.commit()
        settings = review.read_settings()
        assert portfolio._ready(registry, [], "2026-11-09", settings, NOW, [done]) is True
        assert registry.execute(
            "SELECT COUNT(*) FROM project_review_state WHERE project_id=?", (done.id,),
        ).fetchone()[0] == 0


def test_a_late_portfolio_result_keeps_its_original_day_before_the_next_review_hour(root):
    project, other = _waiting_pair(root)
    (root / "config.yaml").write_text(yaml.safe_dump({"owner_review": {
        "enabled": True, "allowlist": [project.id, other.id], "portfolio": True,
    }}))
    assert review.review_tick(NOW) == 1
    path = kanban_db.kanban_db_path(board="project-summaries")
    result = {"conflicts": [], "priorities": ["Meeting Plan: Book the room."], "shared_blockers": []}
    with kanban_db.connect_closing(path, board="project-summaries") as board:
        task_id = board.execute("SELECT id FROM tasks WHERE created_by='project-review'").fetchone()[0]
        assert kanban_db.claim_task(board, task_id) is not None
        assert kanban_db.complete_task(board, task_id, summary="Reviewed the meeting plan.", metadata={"portfolio_review": result})
    assert review.review_tick(NOW + 21 * 3600) == 0
    with projects_db.connect_closing(root / "projects.db") as registry:
        brief = projects_db.get_portfolio_review_brief(registry, "2026-11-09")
        assert brief is not None
        assert brief["priorities"] == result["priorities"]
        assert projects_db.get_portfolio_review_brief(registry, "2026-11-10") is None
    assert review.review_tick(NOW + 86400) == 1
    with kanban_db.connect_closing(path, board="project-summaries") as board:
        assert kanban_db.get_task(board, task_id).status == "archived"
        keys = [row[0] for row in board.execute("SELECT idempotency_key FROM tasks WHERE created_by='project-review'")]
    assert sorted(keys) == ["project-review:portfolio:2026-11-09:0", "project-review:portfolio:2026-11-10:0"]


@pytest.mark.parametrize("worker", [False, True])
def test_portfolio_input_counts_shared_work_and_waits_from_root_boards(root, monkeypatch, worker):
    first = _quiet_project(root, "Meeting Plan")
    second = _quiet_project(root, "Guest Visit")
    (root / "config.yaml").write_text(yaml.safe_dump({"owner_review": {
        "enabled": True, "allowlist": [first.id, second.id], "portfolio": True,
    }}))
    paths = [kanban_db.kanban_db_path(board=project.board_slug) for project in (first, second)]
    assigned_by_project = {}
    with _written_at(NOW):
        for project, path in zip((first, second), paths):
            with kanban_db.connect_closing(path, board=project.board_slug) as board:
                assigned = kanban_db.create_task(board, title="Prepare the meeting", assignee="default", project_id=project.id)
                assigned_by_project[project.id] = assigned
                question = "Which table should the guests use?" if project == first else "Which day should the guests arrive?"
                assert kanban_db.block_task(board, assigned, kind="needs_input", reason=question)
    before = [_logical_state(path) for path in paths]
    profile = root / "profiles/raphael-planner"
    if worker:
        profile.mkdir(parents=True)
        (profile / "config.yaml").write_text(yaml.safe_dump({"owner_review": {"enabled": False, "portfolio": False}}))
        with projects_db.connect_closing(profile / "projects.db"):
            pass
        _enter_planning_worker(monkeypatch, root, first.board_slug, assigned_by_project[first.id])
    assert review.review_tick(NOW) == 2
    assert review.review_tick(NOW + 7200) == 1
    path = root / "kanban/boards/project-summaries/kanban.db"
    with kanban_db.connect_closing(path, board="project-summaries") as board:
        body = board.execute(
            "SELECT body FROM tasks WHERE idempotency_key='project-review:portfolio:2026-11-09:0'",
        ).fetchone()[0]
    [line] = [line for line in body.splitlines() if line.startswith("Portfolio input: ")]
    frozen = json.loads(line.removeprefix("Portfolio input: "))
    by_name = {item["name"]: item for item in frozen["projects"]}
    assert set(frozen) == {"projects", "project_scope"}
    assert by_name["Meeting Plan"]["owner_steps"] == {"answers": 1, "suggestions": 0, "plan_approvals": 0}
    assert by_name["Guest Visit"]["owner_steps"] == {"answers": 1, "suggestions": 0, "plan_approvals": 0}
    assert [by_name[name]["oldest_answer_days"] for name in ("Meeting Plan", "Guest Visit")] == [0, 0]
    # The same counts read with plain sqlite3 from each root board file and the root registry, apart from the kernel.
    for project, board_path in zip((first, second), paths):
        with contextlib.closing(sqlite3.connect(board_path.resolve().as_uri() + "?mode=ro", uri=True)) as plain:
            blocked = plain.execute(
                "SELECT COUNT(*) FROM tasks WHERE project_id=? AND task_kind='work' AND status='blocked'", (project.id,),
            ).fetchone()[0]
        assert by_name[project.name]["owner_steps"]["answers"] == blocked
    assert "Which day should the guests arrive?" not in line
    with contextlib.closing(sqlite3.connect((root / "projects.db").resolve().as_uri() + "?mode=ro", uri=True)) as plain:
        assert sorted(frozen["project_scope"]) == sorted(row[0] for row in plain.execute("SELECT id FROM projects"))
        assert plain.execute(
            "SELECT portfolio_reviews FROM review_budget WHERE review_date='2026-11-09'",
        ).fetchone()[0] == 1
    assert "Which table should the guests use?" not in line
    assert [_logical_state(path) for path in paths] == before
    if worker:
        assert os.environ["HERMES_KANBAN_DB"] == str(paths[0])
        assert os.environ["HERMES_KANBAN_BOARD"] == first.board_slug
        assert os.environ["HERMES_KANBAN_TASK"] == assigned_by_project[first.id]
        assert os.environ["HERMES_HOME"] == str(profile)
        with projects_db.connect_closing(profile / "projects.db") as registry:
            assert projects_db.get_portfolio_review_brief(registry) is None
            assert registry.execute("SELECT COUNT(*) FROM review_budget").fetchone()[0] == 0
        assert not (profile / "kanban/boards/project-summaries/kanban.db").exists()


@pytest.mark.parametrize("fault", ["fields", "missing_metadata", "blocked"])
def test_a_refused_portfolio_result_does_not_block_the_next_day(root, fault):
    project, other = _waiting_pair(root)
    (root / "config.yaml").write_text(yaml.safe_dump({"owner_review": {
        "enabled": True, "allowlist": [project.id, other.id], "portfolio": True,
    }}))
    work_path = kanban_db.kanban_db_path(board=project.board_slug)
    before = _logical_state(work_path)
    assert review.review_tick(NOW) == 1
    path = kanban_db.kanban_db_path(board="project-summaries")
    with kanban_db.connect_closing(path, board="project-summaries") as board:
        task_id = board.execute("SELECT id FROM tasks WHERE created_by='project-review'").fetchone()[0]
        assert kanban_db.claim_task(board, task_id) is not None
        if fault == "blocked":
            assert kanban_db.block_task(board, task_id, kind="transient", reason="The review could not finish.")
        else:
            metadata = ({"portfolio_review": {"conflicts": [], "priorities": [], "shared_blockers": [], "changes": []}}
                        if fault == "fields" else None)
            assert kanban_db.complete_task(board, task_id, summary="Reviewed the meeting plan.", metadata=metadata)
    assert review.review_tick(NOW + 1) == 0
    with projects_db.connect_closing(root / "projects.db") as registry:
        assert projects_db.get_portfolio_review_brief(registry, "2026-11-09") is None
    assert review.review_tick(NOW + 86400) == 1
    with kanban_db.connect_closing(path, board="project-summaries") as board:
        assert kanban_db.get_task(board, task_id).status == "archived"
        keys = [row[0] for row in board.execute("SELECT idempotency_key FROM tasks WHERE created_by='project-review'")]
    assert sorted(keys) == ["project-review:portfolio:2026-11-09:0", "project-review:portfolio:2026-11-10:0"]
    assert _logical_state(work_path) == before


def test_a_portfolio_store_failure_keeps_the_finished_attempt_recoverable(root):
    project, other = _waiting_pair(root)
    (root / "config.yaml").write_text(yaml.safe_dump({"owner_review": {
        "enabled": True, "allowlist": [project.id, other.id], "portfolio": True,
    }}))
    assert review.review_tick(NOW) == 1
    path = kanban_db.kanban_db_path(board="project-summaries")
    result = {"conflicts": [], "priorities": ["Meeting Plan: Book the room."], "shared_blockers": []}
    with kanban_db.connect_closing(path, board="project-summaries") as board:
        task_id = board.execute("SELECT id FROM tasks WHERE created_by='project-review'").fetchone()[0]
        assert kanban_db.claim_task(board, task_id) is not None
        assert kanban_db.complete_task(board, task_id, summary="Reviewed the meeting plan.", metadata={"portfolio_review": result})
    with projects_db.connect_closing(root / "projects.db") as registry:
        with kanban_db.write_txn(registry):
            registry.execute("ALTER TABLE portfolio_review_briefs RENAME COLUMN priorities TO held_priorities")
    assert review.review_tick(NOW + 1) == 0
    with kanban_db.connect_closing(path, board="project-summaries") as board:
        assert kanban_db.get_task(board, task_id).status == "done"
        assert board.execute("SELECT COUNT(*) FROM tasks WHERE created_by='project-review'").fetchone()[0] == 1
    with projects_db.connect_closing(root / "projects.db") as registry:
        with kanban_db.write_txn(registry):
            registry.execute("ALTER TABLE portfolio_review_briefs RENAME COLUMN held_priorities TO priorities")
    assert review.review_tick(NOW + 2) == 0
    with projects_db.connect_closing(root / "projects.db") as registry:
        brief = projects_db.get_portfolio_review_brief(registry, "2026-11-09")
        assert brief["priorities"] == result["priorities"]
        assert brief["revision"] == 1
    with kanban_db.connect_closing(path, board="project-summaries") as board:
        assert kanban_db.get_task(board, task_id).status == "archived"


def test_two_processes_share_one_portfolio_task_and_one_daily_slot(root):
    if "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("The native Linux process proof needs fork.")
    project, other = _waiting_pair(root)
    assert review.review_tick(NOW) == 0
    (root / "config.yaml").write_text(yaml.safe_dump({"owner_review": {
        "enabled": True, "allowlist": [project.id, other.id], "portfolio": True,
    }}))
    kanban_db.create_board("project-summaries")
    context = multiprocessing.get_context("fork")
    barrier = context.Barrier(3)
    results = context.Queue()
    processes = [context.Process(target=_parallel_portfolio_tick, args=(barrier, results), daemon=True) for _ in range(2)]
    try:
        for process in processes:
            process.start()
        barrier.wait(timeout=15)
        outcomes = [results.get(timeout=30) for _ in processes]
    finally:
        for process in processes:
            process.join(timeout=15)
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
        results.close()
        results.join_thread()
    assert all(process.exitcode == 0 for process in processes)
    assert sorted(outcomes) == [("ok", 0), ("ok", 1)]
    with projects_db.connect_closing(root / "projects.db") as registry:
        assert review.budget(registry, "2026-11-09") == (0, 1)
    with kanban_db.connect_closing(kanban_db.kanban_db_path(board="project-summaries"), board="project-summaries") as board:
        keys = [row[0] for row in board.execute("SELECT idempotency_key FROM tasks WHERE created_by='project-review'")]
    assert keys == ["project-review:portfolio:2026-11-09:0"]


def test_a_published_portfolio_recovers_its_missing_budget_record_once(root):
    project, other = _waiting_pair(root)
    (root / "config.yaml").write_text(yaml.safe_dump({"owner_review": {
        "enabled": True, "allowlist": [project.id, other.id], "portfolio": True,
    }}))
    assert review.review_tick(NOW) == 1
    with projects_db.connect_closing(root / "projects.db") as registry:
        # Recreate the durable state between task publication and the budget commit.
        with kanban_db.write_txn(registry):
            registry.execute("DELETE FROM review_budget WHERE review_date='2026-11-09'")
        assert review.budget(registry, "2026-11-09") == (0, 0)
    assert review.review_tick(NOW + 1) == 0
    assert review.review_tick(NOW + 2) == 0
    with projects_db.connect_closing(root / "projects.db") as registry:
        assert review.budget(registry, "2026-11-09") == (0, 1)
    with kanban_db.connect_closing(kanban_db.kanban_db_path(board="project-summaries"), board="project-summaries") as board:
        assert board.execute("SELECT COUNT(*) FROM tasks WHERE created_by='project-review'").fetchone()[0] == 1


def test_an_uncounted_portfolio_retry_archived_before_recovery_still_holds_its_slot(root, monkeypatch):
    project, other = _waiting_pair(root)
    (root / "config.yaml").write_text(yaml.safe_dump({"owner_review": {
        "enabled": True, "allowlist": [project.id, other.id], "portfolio": True, "portfolio_cap": 2,
    }}))
    assert review.review_tick(NOW) == 1
    _finish_portfolio({**RESULT, "changes": []})
    assert review.review_tick(NOW + 1) == 0

    def busy(*_args):
        raise OSError("The registry is busy.")

    with monkeypatch.context() as patch:
        patch.setattr(review, "take_portfolio_slot", busy)
        with pytest.raises(OSError):
            review.review_tick(NOW + 2)
    # The owner archives the published retry before any tick could recover its count.
    with _summaries() as board:
        [retry] = [row[0] for row in board.execute("SELECT id FROM tasks WHERE status!='archived'")]
        assert kanban_db.archive_task(board, retry)
    assert review.review_tick(NOW + 3) == 0
    assert _portfolio_keys() == ["project-review:portfolio:2026-11-09:0"] * 2
    with projects_db.connect_closing(root / "projects.db") as registry:
        assert review.budget(registry, "2026-11-09") == (0, 2)


@pytest.mark.parametrize("cap", [1, 2])
def test_a_saved_portfolio_survives_an_archive_failure_without_another_revision(root, cap):
    project, other = _waiting_pair(root)
    (root / "config.yaml").write_text(yaml.safe_dump({"owner_review": {
        "enabled": True, "allowlist": [project.id, other.id], "portfolio": True, "portfolio_cap": cap,
    }}))
    assert review.review_tick(NOW) == 1
    path = kanban_db.kanban_db_path(board="project-summaries")
    result = {"conflicts": [], "priorities": ["Meeting Plan: Book the room."], "shared_blockers": []}
    with kanban_db.connect_closing(path, board="project-summaries") as board:
        task_id = board.execute("SELECT id FROM tasks WHERE created_by='project-review'").fetchone()[0]
        assert kanban_db.claim_task(board, task_id) is not None
        assert kanban_db.complete_task(board, task_id, summary="Reviewed the meeting plan.", metadata={"portfolio_review": result})
        with kanban_db.write_txn(board):
            board.execute("CREATE TRIGGER hold_portfolio_archive BEFORE UPDATE OF status ON tasks "
                          "WHEN NEW.status='archived' BEGIN SELECT RAISE(ABORT,'held synthetic archive'); END")
    with pytest.raises(sqlite3.Error):
        review.review_tick(NOW + 1)
    with projects_db.connect_closing(root / "projects.db") as registry:
        brief = projects_db.get_portfolio_review_brief(registry, "2026-11-09")
        assert brief["priorities"] == result["priorities"]
        assert brief["revision"] == 1
    with kanban_db.connect_closing(path, board="project-summaries") as board:
        assert kanban_db.get_task(board, task_id).status == "done"
        with kanban_db.write_txn(board):
            board.execute("DROP TRIGGER hold_portfolio_archive")
    # The next tick archives the stored task; a spare slot (cap 2) starts no other task for the stored day.
    assert review.review_tick(NOW + 2) == 0
    with projects_db.connect_closing(root / "projects.db") as registry:
        assert projects_db.get_portfolio_review_brief(registry, "2026-11-09")["revision"] == 1
        assert review.budget(registry, "2026-11-09") == (0, 1)
    with kanban_db.connect_closing(path, board="project-summaries") as board:
        assert kanban_db.get_task(board, task_id).status == "archived"
        assert board.execute("SELECT COUNT(*) FROM tasks WHERE created_by='project-review'").fetchone()[0] == 1


def test_two_projects_in_conflict_name_both_and_the_shared_assignee_and_store_the_conflict(root):
    first = _quiet_project(root, "Meeting Plan")
    second = _quiet_project(root, "Guest Visit")
    _portfolio_on(root, first, second)
    _owner_waits(root, first, second)
    with _written_at(NOW):
        for project in (first, second):
            with _project_board(project) as board:
                kanban_db.create_task(board, title="Prepare the meeting", assignee="default", project_id=project.id)
    assert review.review_tick(NOW) == 2
    assert review.review_tick(NOW + 7200) == 1
    frozen = _frozen(_portfolio_body())
    assert {item["name"] for item in frozen["projects"]} == {"Meeting Plan", "Guest Visit"}
    assert "shared_assignees" not in frozen
    assert all("assignee_load" not in item for item in frozen["projects"])
    assert [item["owner_steps"] for item in frozen["projects"]] == [{"answers": 1, "suggestions": 0, "plan_approvals": 0}] * 2
    conflict = "Meeting Plan: Guest Visit needs the same default worker today."
    _finish_portfolio({"conflicts": [conflict], "priorities": [], "shared_blockers": []})
    assert review.review_tick(NOW + 7201) == 0
    with projects_db.connect_closing(root / "projects.db") as registry:
        brief = _brief(registry, "2026-11-09")
    assert brief["conflicts"] == [conflict]
    assert sorted(brief["project_scope"]) == sorted([first.id, second.id])


def test_no_conflicts_are_stored_and_read_back_as_empty(root):
    project, other = _waiting_pair(root)
    _portfolio_on(root, project, other)
    assert review.review_tick(NOW) == 1
    empty = {"conflicts": [], "priorities": [], "shared_blockers": []}
    _finish_portfolio(empty)
    assert review.review_tick(NOW + 1) == 0
    with projects_db.connect_closing(root / "projects.db") as registry:
        brief = _brief(registry, "2026-11-09")
    assert {key: brief[key] for key in empty} == empty
    assert sorted(brief["project_scope"]) == sorted([project.id, other.id])


@pytest.mark.parametrize("unknown", [False, True])
def test_priorities_keep_the_result_order_and_refuse_an_item_without_an_input_project(root, unknown):
    later = _quiet_project(root, "Meeting Plan")
    earlier = _quiet_project(root, "Guest Visit", created_at=NOW - 2 * 86400)
    _portfolio_on(root, later, earlier)
    _owner_waits(root, later, earlier)
    assert review.review_tick(NOW) == 1
    frozen = _frozen(_portfolio_body())
    # The input lists the Projects in the order they were created, not by name or by the order of the allowlist.
    assert [item["name"] for item in frozen["projects"]] == ["Guest Visit", "Meeting Plan"]
    assert frozen["project_scope"] == [earlier.id, later.id]
    priorities = ["Meeting Plan: Book the room first.", "Guest Visit: Confirm the guests after the room."]
    if unknown:
        priorities.append("Garden Plan: Water the plants.")
    task_id = _finish_portfolio({"conflicts": [], "priorities": priorities, "shared_blockers": []})
    assert review.review_tick(NOW + 1) == 0
    with projects_db.connect_closing(root / "projects.db") as registry:
        brief = _brief(registry, "2026-11-09")
    if unknown:
        assert brief is None
        with _summaries() as board:
            assert kanban_db.get_task(board, task_id).status == "archived"
    else:
        assert brief["priorities"] == priorities


def test_at_most_one_portfolio_runs_per_day_and_the_next_day_gets_its_own(root):
    project, other = _waiting_pair(root)
    _portfolio_on(root, project, other)
    assert review.review_tick(NOW) == 1
    assert review.review_tick(NOW + 60) == 0
    _finish_portfolio(RESULT)
    assert review.review_tick(NOW + 120) == 0
    # Settled and archived, the day's portfolio still allows no second task and no second slot.
    assert review.review_tick(NOW + 180) == 0
    assert _portfolio_keys() == ["project-review:portfolio:2026-11-09:0"]
    with projects_db.connect_closing(root / "projects.db") as registry:
        assert review.budget(registry, "2026-11-09") == (0, 1)
    assert review.review_tick(NOW + 86400) == 1
    assert review.review_tick(NOW + 86460) == 0
    assert _portfolio_keys() == ["project-review:portfolio:2026-11-09:0", "project-review:portfolio:2026-11-10:0"]
    with projects_db.connect_closing(root / "projects.db") as registry:
        assert review.budget(registry, "2026-11-09") == (0, 1)
        assert review.budget(registry, "2026-11-10") == (0, 1)


def test_the_portfolio_runs_once_after_every_project_review(root):
    first = _quiet_project(root, "Meeting Plan")
    second = _quiet_project(root, "Guest Visit")
    _portfolio_on(root, first, second)
    _news(first, second)
    assert review.review_tick(NOW) == 2
    _finish_project_review(first, VALID_REVIEW)
    assert review.review_tick(NOW + 1) == 0
    assert _portfolio_keys() == []
    _finish_project_review(second, VALID_REVIEW)
    _owner_waits(root, first, second)
    assert review.review_tick(NOW + 2) == 1
    assert review.review_tick(NOW + 3) == 0
    assert _portfolio_keys() == ["project-review:portfolio:2026-11-09:0"]
    assert [item["review_state"] for item in _frozen(_portfolio_body())["projects"]] == ["reviewed", "reviewed"]


@pytest.mark.parametrize("extra", [
    {"tasks": [{"title": "Book the room"}]},
    {"changes": [{"action": "cancel", "task": "Book the room"}]},
    {"closures": ["Book the room"]},
    {"proposed_closures": [{"task_id": "t_1", "reason": "Done"}]},
    {"priorities": [{"project": "Meeting Plan", "create_task": "Book the room"}]},
])
def test_the_portfolio_result_schema_refuses_task_change_and_closure_fields(root, extra):
    project, other = _waiting_pair(root)
    _portfolio_on(root, project, other)
    work_path = kanban_db.kanban_db_path(board=project.board_slug)
    before = _logical_state(work_path)
    assert review.review_tick(NOW) == 1
    task_id = _finish_portfolio({**RESULT, **extra})
    assert review.review_tick(NOW + 1) == 0
    with projects_db.connect_closing(root / "projects.db") as registry:
        assert _brief(registry, "2026-11-09") is None
    with _summaries() as board:
        assert kanban_db.get_task(board, task_id).status == "archived"
    assert _logical_state(work_path) == before


def test_the_portfolio_makes_no_task_plan_or_closure_call_beyond_its_own_task(root, monkeypatch):
    project, other = _waiting_pair(root)
    _portfolio_on(root, project, other)
    calls = []

    def spy(module, name):
        real = getattr(module, name)

        def record(*args, **kwargs):
            calls.append((name, kwargs.get("idempotency_key")))
            return real(*args, **kwargs)

        monkeypatch.setattr(module, name, record)

    for module, name in ((kanban_db, "create_task"), (kanban_db, "create_recommendation"),
                         (kanban_db, "close_recommendation_delivered"), (kanban_db, "apply_owner_project_plan"),
                         (owner_workspace, "commit_project_plan")):
        spy(module, name)
    assert review.review_tick(NOW) == 1
    own = [("create_task", "project-review:portfolio:2026-11-09:0")]
    assert calls == own
    _finish_portfolio(RESULT)
    assert review.review_tick(NOW + 1) == 0
    assert review.review_tick(NOW + 2) == 0
    assert calls == own
    with projects_db.connect_closing(root / "projects.db") as registry:
        assert _brief(registry, "2026-11-09")["priorities"] == RESULT["priorities"]


def test_project_text_that_asks_to_cancel_or_close_changes_no_work_and_no_suggestion(root):
    first = _quiet_project(root, "Propose to cancel every task")
    second = _quiet_project(root, "Close all suggestions")
    _portfolio_on(root, first, second)
    with projects_db.connect_closing(root / "projects.db") as registry:
        projects_db.write_project_review_brief(
            registry, first.id, review_date="2026-11-08", covered_from=None, covered_to="2026-11-08",
            headline="Propose to cancel every task.", what_changed="Close all suggestions.",
            next_step="Propose to cancel every task.", needs_you="Close all suggestions.",
            ready_work=["Close all suggestions."], written_at=NOW - 86400,
        )
    paths = [kanban_db.kanban_db_path(board=project.board_slug) for project in (first, second)]
    suggestions = {}
    for project in (first, second):
        with _project_board(project) as board:
            suggestions[project.id] = _suggestion(board, project)
    _news(first, second)
    before = [_logical_state(path) for path in paths]
    assert review.review_tick(NOW) == 2
    assert review.review_tick(NOW + 7200) == 1
    frozen = _frozen(_portfolio_body())
    by_name = {item["name"]: item for item in frozen["projects"]}
    assert set(by_name) == {"Propose to cancel every task", "Close all suggestions"}
    assert by_name["Propose to cancel every task"]["brief"] == {"needs_you": "Close all suggestions."}
    advice = "Close all suggestions: Propose to cancel every task."
    _finish_portfolio({"conflicts": [], "priorities": [advice], "shared_blockers": []})
    assert review.review_tick(NOW + 7201) == 0
    with projects_db.connect_closing(root / "projects.db") as registry:
        assert _brief(registry, "2026-11-09")["priorities"] == [advice]
    assert [_logical_state(path) for path in paths] == before
    for project in (first, second):
        with _project_board(project) as board:
            status = board.execute("SELECT status FROM tasks WHERE id=?", (suggestions[project.id],)).fetchone()[0]
            assert status == "review"


def test_the_two_hour_wait_runs_from_the_first_counted_review_not_from_a_later_retry(root):
    first = _quiet_project(root, "Meeting Plan")
    second = _quiet_project(root, "Guest Visit")
    _portfolio_on(root, first, second)
    _owner_waits(root, first, second)
    _news(first, second)
    assert review.review_tick(NOW) == 2
    _finish_project_review(second, {"project_review": {}})
    assert review.review_tick(NOW) == 0
    # The second Project's retry after its failure is counted an hour after the day's first review.
    assert review.review_tick(NOW + 3600) == 1
    with projects_db.connect_closing(root / "projects.db") as registry:
        assert review.budget(registry, "2026-11-09") == (3, 0)
    assert review.review_tick(NOW + 7199) == 0
    assert _portfolio_keys() == []
    assert review.review_tick(NOW + 7200) == 1
    assert _portfolio_keys() == ["project-review:portfolio:2026-11-09:0"]


@pytest.mark.parametrize("left", ["waiting", "running", "reassigned"])
def test_an_unsettled_portfolio_task_is_archived_once_its_day_is_over(root, left):
    project, other = _waiting_pair(root)
    _portfolio_on(root, project, other)
    assert review.review_tick(NOW) == 1
    with _summaries() as board:
        task_id = board.execute("SELECT id FROM tasks WHERE created_by='project-review'").fetchone()[0]
        if left == "running":
            assert kanban_db.claim_task(board, task_id) is not None
        elif left == "reassigned":
            with kanban_db.write_txn(board):
                board.execute("UPDATE tasks SET assignee='default' WHERE id=?", (task_id,))
        status = kanban_db.get_task(board, task_id).status
    assert status not in {"done", "blocked", "archived"}
    assert review.review_tick(NOW + 1) == 0
    # Before the next review hour the task keeps its day.
    assert review.review_tick(NOW + 21 * 3600) == 0
    with _summaries() as board:
        assert kanban_db.get_task(board, task_id).status == status
    assert review.review_tick(NOW + 86400) == 1
    with _summaries() as board:
        assert kanban_db.get_task(board, task_id).status == "archived"
    assert _portfolio_keys() == ["project-review:portfolio:2026-11-09:0", "project-review:portfolio:2026-11-10:0"]
    assert review.review_tick(NOW + 86401) == 0
    with projects_db.connect_closing(root / "projects.db") as registry:
        assert _brief(registry, "2026-11-09") is None
        assert review.budget(registry, "2026-11-10") == (0, 1)


def test_a_large_portfolio_input_goes_whole_with_no_ready_work_assignee_load_or_cut_line(root, monkeypatch):
    first = _quiet_project(root, "Meeting Plan")
    second = _quiet_project(root, "Guest Visit")
    _portfolio_on(root, first, second)
    _owner_waits(root, first, second)
    with _written_at(NOW):
        with _project_board(first) as board:
            for number in range(4):
                kanban_db.create_task(board, title=f"Prepare part {number}", project_id=first.id,
                                      assignee=f"meeting-room-planner-number-{number}-of-the-week")
        with _project_board(second) as board:
            kanban_db.create_task(board, title="Invite the guests", assignee="default", project_id=second.id)
    assert review.review_tick(NOW) == 2
    with projects_db.connect_closing(root / "projects.db") as registry:
        full = json.dumps(portfolio._input(registry, projects_db.list_projects(registry), "2026-11-09", NOW + 7200),
                          ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    cap = len(full.encode())
    monkeypatch.setattr(budget_config, "DEFAULT_BUDGET", _Budget(4 * cap))
    assert review.review_tick(NOW + 7200) == 1
    body = _portfolio_body()
    frozen = _frozen(body)
    assert all("assignee_load" not in item and "ready_work" not in item["brief"] for item in frozen["projects"])
    assert "Prepare part" not in body and "meeting-room-planner-number" not in body
    assert not [line for line in body.splitlines() if line.startswith("Left out: ")]
    line = next(line for line in body.splitlines() if line.startswith("Portfolio input: "))
    assert len(line.removeprefix("Portfolio input: ").encode()) == cap


def test_a_portfolio_input_that_cannot_fit_stops_for_its_day(root, monkeypatch):
    project, other = _waiting_pair(root)
    _portfolio_on(root, project, other)
    real_budget, real_input = budget_config.DEFAULT_BUDGET, portfolio._input
    reads = []

    def counted(*args):
        reads.append(args[2])
        return real_input(*args)

    monkeypatch.setattr(portfolio, "_input", counted)
    monkeypatch.setattr(budget_config, "DEFAULT_BUDGET", _Budget(4))
    assert review.review_tick(NOW) == 0
    assert review.review_tick(NOW + 60) == 0
    assert review.review_tick(NOW + 120) == 0
    # The day stops after the one refused input; later ticks of the day do not build it again.
    assert reads == ["2026-11-09"]
    with projects_db.connect_closing(root / "projects.db") as registry:
        assert review.budget(registry, "2026-11-09") == (0, 1)
    assert not kanban_db.kanban_db_path(board=SUMMARIES).exists() or _portfolio_keys() == []
    monkeypatch.setattr(budget_config, "DEFAULT_BUDGET", real_budget)
    assert review.review_tick(NOW + 86400) == 1
    assert _portfolio_keys() == ["project-review:portfolio:2026-11-10:0"]


# A Project name that the text check refuses reaches the portfolio as the fixed sentence for a hidden name.

_HIDDEN = check_owner_text(None, "project_name")


def _named_portfolio(root, *names):
    """One Project for each name, oldest first, each with work that waits for the owner.

    The portfolio reads the stored name, so the new name reaches it as it is, without any cleaning in between."""
    projects = [_quiet_project(root, f"Plan {index}", created_at=NOW - (len(names) + 1 - index) * 86400)
                for index in range(len(names))]
    _owner_waits(root, *projects)
    with projects_db.connect_closing(root / "projects.db") as registry:
        for project, name in zip(projects, names):
            assert projects_db.update_project(registry, project.id, name=name)
    _portfolio_on(root, *projects)
    return projects


def _open_names(now=NOW, day="2026-11-09"):
    """Open the portfolio review of the day. The names that its input gives to the planner."""
    assert review.review_tick(now) == 1
    return [item["name"] for item in _frozen(_portfolio_body(day))["projects"]]


def _harvest(root, now=NOW, day="2026-11-09", **lists):
    """The planner hands in these lines. The advice that the next tick stores, or None."""
    _finish_portfolio({"conflicts": [], "priorities": [], "shared_blockers": [], **lists}, day)
    assert review.review_tick(now + 1) == 0
    with projects_db.connect_closing(root / "projects.db") as registry:
        return _brief(registry, day)


@pytest.mark.parametrize("name", [
    *REFUSED_NAMES, "Torte für 45 € 🎂", "Torte\x00liefern",
    # These pass alone and not at the start of a line: with the colon they read like a secret and like an error report.
    "Reset the password", "Server Error",
    # One character too long: a line of 200 characters has no room for a text after this name.
    "Guest visit " * 16 + "Guests",
])
def test_a_refused_project_name_is_the_fixed_sentence_in_the_stored_portfolio(root, caplog, name):
    _named_portfolio(root, name, "Guest Visit")

    brief = _harvest(root, priorities=[f"{shown}: Book the room." for shown in _open_names()])

    assert _refusals(caplog) == []
    assert brief["priorities"] == [f"{_HIDDEN}: Book the room.", "Guest Visit: Book the room."]


def test_a_portfolio_of_refused_project_names_is_stored_in_all_three_lists(root, caplog):
    projects = _named_portfolio(root, *REFUSED_NAMES)
    first, second, third = _open_names()

    brief = _harvest(root, conflicts=[f"{first}: The visit needs the same room."],
                     priorities=[f"{second}: Answer the baker.", f"{third}: Pay the baker."],
                     shared_blockers=[f"{third}: The baker waits for an answer."])

    assert _refusals(caplog) == []
    assert brief["conflicts"] == [f"{_HIDDEN}: The visit needs the same room."]
    assert brief["priorities"] == [f"{_HIDDEN}: Answer the baker.", f"{_HIDDEN}: Pay the baker."]
    assert brief["shared_blockers"] == [f"{_HIDDEN}: The baker waits for an answer."]
    assert brief["project_scope"] == [project.id for project in projects]


def test_a_project_name_frozen_before_the_update_stops_no_later_portfolio(root, caplog):
    [name, *_rest] = REFUSED_NAMES
    _named_portfolio(root, name, "Guest Visit")
    _open_names()
    # The previous version froze the stored name into the input, and its planner starts a line with what it was given.
    with _summaries() as board, kanban_db.write_txn(board):
        board.execute("UPDATE tasks SET body=replace(body, ?, ?)", (_HIDDEN, name))
    assert [item["name"] for item in _frozen(_portfolio_body())["projects"]] == [name, "Guest Visit"]
    _harvest(root, priorities=[f"{name}: Book the room."])
    caplog.clear()

    tomorrow = {"now": NOW + 86400, "day": "2026-11-10"}
    brief = _harvest(root, **tomorrow, priorities=[f"{shown}: Book the room." for shown in _open_names(**tomorrow)])

    assert _refusals(caplog) == []
    assert brief["priorities"] == [f"{_HIDDEN}: Book the room.", "Guest Visit: Book the room."]


def test_ordinary_project_names_are_stored_in_the_portfolio_as_the_owner_wrote_them(root):
    names = ["Preisliste für 2026", "Brötchen & Kaffee für 25 Gäste", "Einladung (Entwurf) – Müller", "Custom cake for Anna",
             # The longest name that leaves room for a text in a line of 200 characters.
             "Guest visit " * 16 + "Guest"]
    projects = _named_portfolio(root, *names)
    assert _open_names() == names

    lists = {"conflicts": ["Preisliste für 2026: Einladung (Entwurf) – Müller needs the same room."],
             "priorities": [f"{name}: a" for name in names],
             "shared_blockers": ["Custom cake for Anna: The baker waits."]}
    assert _harvest(root, **lists) == {**lists, "review_date": "2026-11-09", "written_at": NOW + 1, "revision": 1,
                                       "project_scope": [project.id for project in projects]}
