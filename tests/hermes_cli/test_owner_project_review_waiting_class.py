"""A card that waits for the owner keeps its daily review, and a class refusal names the item.

Reviews are driven through the real tick and a plain completion, so the harvest alone judges the result. The stored
refusal and the next review task of the same day are read back as the retry tests read them.
"""

from __future__ import annotations

import json
import time

import pytest

from hermes_cli import kanban_db, owner_project_review as review, projects_db
from hermes_cli import owner_project_review_record as records, owner_project_summary_events as events
from hermes_cli.owner_project_review_refusal import refusal_line, refusal_sentences
from tests.hermes_cli.test_owner_project_review_result import NOW, _quiet_project, root  # noqa: F401
from tests.hermes_cli.test_owner_project_review_retry_reason import (
    DAY, HOUR, LEAD_IN, _body, _clock, _finish, _key, _payload, _refusal_lines, _stored,
)

CODE = "review_class_evidence_required"
GENERAL = "A class of the result is not shown by the records of its item."


def _card(root, monkeypatch, state):
    """A Project with one card in ``state``: waiting for the owner, answered by the owner, or delivered."""
    project = _quiet_project(root)
    _clock(monkeypatch, NOW)
    with kanban_db.connect_closing(kanban_db.kanban_db_path(board=project.board_slug), board=project.board_slug) as board:
        task = board.execute("SELECT id FROM tasks LIMIT 1").fetchone()[0]
        if state in {"wait", "answered"}:
            assert kanban_db.block_task(board, task, reason="Which room?", kind="needs_input")
        if state == "answered":
            assert kanban_db.unblock_task(board, task)
        if state == "done":
            assert kanban_db.complete_task(board, task, summary="The room is booked.")
            other = kanban_db.create_task(board, title="Send the invitations", project_id=project.id)
            kanban_db.add_comment(board, other, "default", "The invitations are ready to send.")
    if state == "done":
        with projects_db.connect_closing(root / "projects.db") as registry:
            projects_db.write_project_review_brief(
                registry, project.id, review_date="2026-11-08", covered_from=None, covered_to="2026-11-08",
                headline="The room needs work.", what_changed="Book the room is ready.", next_step="Book the room.",
                classification=[{"item": task, "class": "still actionable"}], written_at=NOW - 86400,
            )
    return project, task


def _judge(root, project, claim, *, at=NOW):
    """One review task, completed with ``claim`` as its whole classification and judged by the next tick."""
    assert review.review_tick(at) == 1
    _finish(root, _key(project), _payload(classification=[claim]))
    assert review.review_tick(at + 1) == 0


def _saved(project):
    frozen = records.build_review_input(project, events.Cursors(), None)
    return frozen["sources"]["earlier_reviews"][0]["classification"]


def _failures(root, project):
    with projects_db.connect_closing(root / "projects.db") as registry:
        return registry.execute("SELECT failures FROM project_review_state WHERE project_id=?", (project.id,)).fetchone()[0]


def test_a_waiting_item_named_current_with_its_question_is_stored_as_still_actionable_for_the_owner(root, monkeypatch):
    project, task = _card(root, monkeypatch, "wait")
    _judge(root, project, {"item": task, "class": "current", "evidence": [f"decisions:wait:{task}"]})

    assert _failures(root, project) == 0
    with projects_db.connect_closing(root / "projects.db") as registry:
        assert projects_db.get_project_review_brief(registry, project.id)["review_date"] == DAY
    (item,) = _saved(project)
    assert (item["item"], item["class"], item["actor"], item["evidence"]) == (
        task, "still actionable", "owner", [f"decisions:wait:{task}"])
    with kanban_db.connect_closing(kanban_db.kanban_db_path(board=project.board_slug), board=project.board_slug) as board:
        assert kanban_db.get_task(board, task).status == "blocked"


def test_a_waiting_item_named_answered_is_refused_and_the_detail_names_the_item(root, monkeypatch):
    project, task = _card(root, monkeypatch, "wait")
    _judge(root, project, {"item": task, "class": "answered", "evidence": [f"decisions:wait:{task}"]})

    assert json.loads(_stored(root, project)) == {"date": DAY, "code": CODE, "detail": {"item": task, "class": "answered"}}
    assert _failures(root, project) == 1
    sentence = refusal_sentences(CODE, {"item": task, "class": "answered"})
    assert f"Item {task}, class answered: the records do not show the claimed class." in sentence
    assert "still actionable with that question as evidence" in sentence


@pytest.mark.parametrize(("claim", "evidence"), [
    ("current", "none"), ("current", "task"), ("stale", "wait"), ("superseded", "wait"), ("still actionable", "task"),
])
def test_every_other_claim_for_a_waiting_item_is_refused_as_before(root, monkeypatch, claim, evidence):
    project, task = _card(root, monkeypatch, "wait")
    refs = {"wait": [f"decisions:wait:{task}"], "task": [f"tasks:{task}"]}.get(evidence, [])
    _judge(root, project, {"item": task, "class": claim, "evidence": refs})

    stored = json.loads(_stored(root, project))
    assert (stored["code"], stored["detail"]["item"], stored["detail"]["class"]) == (CODE, task, claim)
    assert _failures(root, project) == 1


@pytest.mark.parametrize("state", ["answered", "done"])
def test_an_item_whose_records_show_answered_but_named_still_actionable_is_refused_with_its_class(root, monkeypatch, state):
    project, task = _card(root, monkeypatch, state)
    _judge(root, project, {"item": task, "class": "still actionable", "evidence": [f"tasks:{task}"]})

    detail = {"item": task, "class": "still actionable", "shown": "answered"}
    assert json.loads(_stored(root, project)) == {"date": DAY, "code": CODE, "detail": detail}
    assert _failures(root, project) == 1

    _clock(monkeypatch, NOW + 1 + HOUR)
    assert review.review_tick(NOW + 1 + HOUR) == 1
    retry = _body(root, _key(project, failures=1))
    line = LEAD_IN + refusal_sentences(CODE, detail)
    assert f"Item {task}, class still actionable: the records of this item show the class answered." in line
    assert _refusal_lines(retry) == [line]


def test_the_refusal_sentence_follows_the_detail_it_is_given():
    shown = refusal_sentences(CODE, {"item": "t_1", "class": "stale", "shown": "current"})
    assert "Item t_1, class stale: the records of this item show the class current." in shown
    none = refusal_sentences(CODE, {"item": "t_1", "class": "stale"})
    assert "the records do not show the claimed class" in none and "records of this item show" not in none
    assert "open question to the owner is still actionable with that question as evidence" in none
    assert f"({CODE})" in none


@pytest.mark.parametrize("detail", [
    None, {}, {"item": "t_1"}, {"class": "stale"}, {"item": "t_1", "class": "invented"},
    {"item": "t_1", "class": "stale", "shown": "invented"}, {"item": "t_1", "class": "stale", "shown": ["answered"]},
    {"item": "t_1", "class": "stale", "other": 1}, {"item": "", "class": "stale"}, {"item": 7, "class": "stale"},
    {"item": "t\x00_1", "class": "stale"}, {"item": "t_1\n", "class": "stale"}, {"item": ["t_1"], "class": ["stale"]},
])
def test_a_missing_or_damaged_detail_gives_the_one_general_sentence(detail):
    sentence = refusal_sentences(CODE, detail)
    assert GENERAL in sentence and "records of this item" not in sentence and "records do not show" not in sentence


def test_a_multibyte_item_is_told_as_printable_ascii_and_a_stored_old_refusal_gives_the_general_sentence():
    sentence = refusal_sentences(CODE, {"item": "t_é中", "class": "answered"})
    assert 'Item "t_\\u00e9\\u4e2d", class answered' in sentence and sentence.isascii() and sentence.isprintable()

    # A refusal stored by the version before this change holds no detail for this code.
    old = json.dumps({"date": DAY, "code": CODE, "detail": {}}, separators=(",", ":"))
    line = refusal_line({"last_refusal": old}, DAY)
    assert line == LEAD_IN + refusal_sentences(CODE, {}) and GENERAL in line
    assert refusal_line({"last_refusal": old}, "2026-11-10") == ""
