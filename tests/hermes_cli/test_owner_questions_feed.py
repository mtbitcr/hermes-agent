"""The Decisions list serves the question of a stopped card to ``owner_answer_v1``.

Card P2 of the plan for how the owner answers a stopped card, with decisions
S2 to S4, S6 and S10 and section 5.1. ``list_owner_decisions(owner_answer=True)``
adds ``question`` to each owner-input item of a work card that waits on the
owner now, with no missing named input and no design options. A reader that
does not name the token gets exactly today's list. Each test builds a real
board in its own temporary home through the real kernel calls.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import dataclasses
import hashlib
import json
import sqlite3
import threading
from types import SimpleNamespace
from urllib.parse import quote

import pytest
import yaml
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway import owner_heads_up
from gateway.config import Platform, PlatformConfig
from gateway.platforms.api_server import APIServerAdapter
from gateway.platforms.base import SendResult
from hermes_cli import owner_named_inputs as oni
from hermes_cli.config import get_config_path
from hermes_constants import get_hermes_home

from hermes_cli import kanban_added_test_file as atf
from hermes_cli import kanban_db as kb
from hermes_cli import owner_questions as oq
from hermes_cli import owner_workspace as ow
from hermes_cli.profiles import get_active_profile_name
from tools import kanban_tools  # noqa: F401  (registers kanban_recommend)
from tools.registry import registry

_WORKER = "raphael-worker"
_NEXT_STEP = "Raphael cannot go on with this work in the way it was planned. What should it do?"
_NEXT_CHOICES = [
    {"n": 1, "sentence": "Find another way that needs nothing more from me."},
    {"n": 2, "sentence": "Leave out the part that does not work, and finish the rest."},
]
# The same question where a place shows no question object: its two choices follow it on the one line.
_NEXT_LINE = (
    "Raphael cannot go on with this work in the way it was planned. What should it do? "
    "1. Find another way that needs nothing more from me. "
    "2. Leave out the part that does not work, and finish the rest."
)
_FIXED = "Raphael needs your answer before this work can continue."
_QUESTION = "Which sign up page should Raphael build first?"
_CHOICES = [
    {"n": 1, "sentence": "Build the short form with one field."},
    {"n": 2, "sentence": "Build the long form with every field."},
]
_PLAIN = "Raphael needs your answer on the sign up page."
_PATH = "/srv/placeholder/config.yaml"


@pytest.fixture
def owner() -> ow.OwnerContext:
    return ow.resolve_owner_context()


def _project(owner: ow.OwnerContext, name: str = "Sign up") -> dict:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ow, "_confirm", lambda *_args, **_kwargs: {"approved": True})
        project = ow.bootstrap(owner, idempotency_key=f"setup-{name}", name=name)
    assert project["ok"] is True
    kb.write_board_dispatch_state(project["board"], dispatch_enabled=True)
    project["slug"] = next(
        item["slug"] for item in ow.list_committed_projects(owner)
        if str(item["project_id"]) == project["project_id"]
    )
    return project


def _board(project: dict):
    return contextlib.closing(kb.connect(board=project["board"]))


def _running(conn, project: dict, title: str) -> tuple[str, int]:
    task_id = kb.create_task(
        conn, title=title, assignee=_WORKER, project_id=project["project_id"],
    )
    claimed = kb.claim_task(conn, task_id)
    assert claimed is not None and claimed.status == "running"
    return task_id, claimed.current_run_id


def _stopped(conn, project: dict, title: str, *, kind: str = "needs_input", reason: str = _PLAIN) -> str:
    task_id, _run = _running(conn, project, title)
    assert kb.block_task(conn, task_id, reason=reason, kind=kind) is True
    return task_id


def _asked(
    conn, project: dict, title: str, *, stop: str = "question", question: str = _QUESTION,
    choices=None, words: str = "optional",
) -> str:
    task_id, run = _running(conn, project, title)
    oq.declare_owner_question(
        conn, task_id, stop, question, copy.deepcopy(_CHOICES if choices is None else choices), words,
        board=project["board"], expected_run_id=run,
    )
    return task_id


def _newest_blocked(conn, task_id: str) -> int:
    return max(event.id for event in kb.list_events(conn, task_id) if event.kind == "blocked")


def _stop_ref(owner: ow.OwnerContext, task_id: str, event_id: int) -> str:
    canonical = "\x00".join((owner.profile, task_id, str(event_id)))
    return "stop_" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]


def _item(owner, project: dict, task_id: str, **flags) -> dict:
    ref = ow._owner_decision_ref(owner, authority="task", native_id=task_id)
    return next(
        item for item in ow.list_owner_decisions(owner, **flags)["data"]
        if item["decision_ref"] == ref
    )


def _items(owner, project: dict, **flags) -> list[dict]:
    return [
        item for item in ow.list_owner_decisions(owner, **flags)["data"]
        if item["project_slug"] == project["slug"]
    ]


def _json(body: dict) -> str:
    return json.dumps(body, sort_keys=True)


def test_the_token_is_owner_answer_v1():
    assert ow.OWNER_ANSWER_CAPABILITY == "owner_answer_v1"


def test_without_the_token_the_list_equals_todays_on_the_whole_body(owner):
    project = _project(owner)
    with _board(project) as conn:
        plain = _stopped(conn, project, "Plain stop")
        asked = _asked(conn, project, "Asked stop")
    for flags in ({}, {"owner_waiting": True}):
        today = ow.list_owner_decisions(owner, **flags)
        answered = ow.list_owner_decisions(owner, owner_answer=True, **flags)
        assert "question" not in _json(today)
        stripped = copy.deepcopy(answered)
        for item, plain_item in zip(stripped["data"], today["data"]):
            if item.pop("question", None) is not None:
                # Its time is when the stop began, not the card's own (finding 2).
                item["created_at"] = plain_item["created_at"]
        # Same items, same order, same words, with only ``question`` and its time set apart.
        assert _json(stripped) == _json(today)
        assert [item["decision_ref"] for item in answered["data"]] == [
            item["decision_ref"] for item in today["data"]
        ]
    expected = {
        "decision_ref": ow._owner_decision_ref(owner, authority="task", native_id=plain),
        "authority": "task",
        "kind": "owner_input",
        "project_slug": project["slug"],
        "project_name": "Sign up",
        "title": "Plain stop",
        "reason": _FIXED,
        "created_at": _item(owner, project, plain)["created_at"],
    }
    assert _item(owner, project, plain) == expected
    assert _item(owner, project, asked)["reason"] == _FIXED


def test_a_declared_question_is_served_with_its_choices_and_stop_ref(owner):
    project = _project(owner)
    with _board(project) as conn:
        asked = _asked(conn, project, "Asked stop")
        limit = _asked(
            conn, project, "Limit stop", stop="review_limit", question="The reviewer asked for a shorter form.",
            choices=[], words="required",
        )
        event_id = _newest_blocked(conn, asked)
        limit_event = _newest_blocked(conn, limit)
    served = _item(owner, project, asked, owner_answer=True)
    assert served["question"] == {
        "object": "hermes.owner_workspace.owner_question",
        "stop": "question",
        "stop_ref": _stop_ref(owner, asked, event_id),
        "text": _QUESTION,
        "choices": _CHOICES,
        "words": "optional",
        "words_limit": 1000,
    }
    assert served["reason"] == _FIXED
    review = _item(owner, project, limit, owner_answer=True)["question"]
    assert review["stop"] == "review_limit"
    assert review["stop_ref"] == _stop_ref(owner, limit, limit_event)
    assert review["text"] == "The reviewer asked for a shorter form."
    assert review["choices"] == [
        {"n": 1, "sentence": "Repair it once more with the reviewer's corrections."},
        {"n": 2, "sentence": "Stop this work and release nothing."},
    ]
    assert review["words"] == "optional"
    assert served["question"]["stop_ref"].startswith("stop_")
    assert len(served["question"]["stop_ref"]) == 5 + 32


def test_a_plain_needs_input_stop_is_served_as_plain_with_words_required(owner):
    project = _project(owner)
    with _board(project) as conn:
        plain = _stopped(conn, project, "Plain stop")
        pathy = _stopped(conn, project, "Pathy stop", reason=f"Raphael cannot read {_PATH} yet.")
        capability = _stopped(conn, project, "Capability stop", kind="capability", reason=_PLAIN)
        event_id = _newest_blocked(conn, plain)
    served = _item(owner, project, plain, owner_answer=True)
    assert served["question"] == {
        "object": "hermes.owner_workspace.owner_question",
        "stop": "plain",
        "stop_ref": _stop_ref(owner, plain, event_id),
        "text": ow.owner_stop_reason(_PLAIN),
        "choices": [],
        "words": "required",
        "words_limit": 1000,
    }
    assert served["question"]["text"] == _PLAIN
    # The item's own words stay today's: only the question carries the reason.
    assert served["reason"] == _FIXED
    assert _item(owner, project, pathy, owner_answer=True)["question"]["text"] == _NEXT_STEP
    both = {"owner_answer": True, "owner_waiting": True}
    assert _item(owner, project, plain, **both)["question"]["text"] == _PLAIN
    assert _item(owner, project, plain, **both)["reason"] == _PLAIN
    current = _item(owner, project, capability, **both)
    assert current["question"]["stop"] == "plain"
    assert current["question"]["words"] == "optional"
    assert current["question"]["choices"] == _NEXT_CHOICES
    assert current["question"]["text"] == current["reason"] == _NEXT_STEP


def test_a_stop_with_missing_inputs_or_design_options_gets_no_question(owner):
    project = _project(owner)
    with _board(project) as conn:
        needs_file, _run = _running(conn, project, "Needs a file")
        kb._append_event(conn, needs_file, "named_inputs_declared", {
            "inputs": [{"n": 1, "name": "price list", "type": "csv", "file": "price-list.csv"}],
        })
        assert kb.block_task(conn, needs_file, reason=_PLAIN, kind="needs_input") is True
        designing, _run = _running(conn, project, "Needs a choice")
        kb._append_event(conn, designing, "design_options_declared", {"question": _QUESTION, "options": []})
        assert kb.block_task(conn, designing, reason=_PLAIN, kind="needs_input") is True
        plain = _stopped(conn, project, "Plain stop")
    for flags in (
        {"owner_answer": True},
        {"owner_answer": True, "owner_input_upload": True, "design_options": True},
    ):
        assert "question" not in _item(owner, project, needs_file, **flags)
        assert "question" not in _item(owner, project, designing, **flags)
        assert _item(owner, project, plain, **flags)["question"]["stop"] == "plain"


def test_a_declaration_that_now_fails_the_policy_gets_no_question(owner):
    project = _project(owner)
    with _board(project) as conn:
        asked = _asked(conn, project, "Asked stop")
        assert "question" in _item(owner, project, asked, owner_answer=True)
        row = conn.execute(
            "SELECT id, payload FROM task_events WHERE task_id = ? AND kind = ?", (asked, oq.DECLARED_EVENT),
        ).fetchone()
        payload = json.loads(row["payload"])
        payload["question"] = f"Should Raphael edit {_PATH} first?"
        with kb.write_txn(conn):
            conn.execute("UPDATE task_events SET payload = ? WHERE id = ?", (json.dumps(payload), row["id"]))
    served = _item(owner, project, asked, owner_answer=True)
    # No question, and not a plain one either: the owner reads today's item.
    assert "question" not in served
    assert served["reason"] == _FIXED
    assert served == _item(owner, project, asked)


def test_a_declaration_with_a_changed_choice_set_gets_no_question(owner):
    project = _project(owner)
    with _board(project) as conn:
        asked = _asked(conn, project, "Asked stop", stop="review_limit", question="The reviewer asked for a fix.", choices=[])
        row = conn.execute(
            "SELECT id, payload FROM task_events WHERE task_id = ? AND kind = ?", (asked, oq.DECLARED_EVENT),
        ).fetchone()
        payload = json.loads(row["payload"])
        payload["choices"] = payload["choices"][:1]
        with kb.write_txn(conn):
            conn.execute("UPDATE task_events SET payload = ? WHERE id = ?", (json.dumps(payload), row["id"]))
    assert "question" not in _item(owner, project, asked, owner_answer=True)


def test_stop_ref_changes_when_the_card_is_blocked_again_and_differs_between_owners(owner):
    project = _project(owner)
    with _board(project) as conn:
        task_id = _stopped(conn, project, "Plain stop")
        first = _item(owner, project, task_id, owner_answer=True)["question"]["stop_ref"]
        assert _item(owner, project, task_id, owner_answer=True)["question"]["stop_ref"] == first
        assert kb.unblock_task(conn, task_id) is True
        claimed = kb.claim_task(conn, task_id)
        assert claimed is not None
        assert kb.block_task(conn, task_id, reason=_PLAIN, kind="needs_input") is True
    second = _item(owner, project, task_id, owner_answer=True)["question"]["stop_ref"]
    assert second != first
    other = dataclasses.replace(owner, profile=owner.profile + "-other")
    with _board(project) as conn:
        mine = oq.decision_questions(conn, [task_id], owner)[task_id]["stop_ref"]
        theirs = oq.decision_questions(conn, [task_id], other)[task_id]["stop_ref"]
        event_id = _newest_blocked(conn, task_id)
    assert mine == second
    assert theirs != second
    assert theirs == _stop_ref(other, task_id, event_id)


def test_each_answered_capability_stop_asks_again_on_the_next_stop(owner):
    project = _project(owner)
    with _board(project) as conn:
        card = _stopped(conn, project, "Check the page", kind="capability")
        for count in (2, 3):
            previous = _item(owner, project, card, owner_answer=True)["question"]["stop_ref"]
            assert oq.accept_answer(conn, card, previous, 1, None, owner=owner) == "resumed"
            run = kb.claim_task(conn, card)
            assert run is not None
            assert kb.block_task(conn, card, kind="capability", reason=_PLAIN, expected_run_id=run.current_run_id)
            task = kb.get_task(conn, card)
            assert (task.status, task.block_recurrences) == ("blocked", count)
            event = kb.list_events(conn, card)[-1]
            assert (event.kind, event.payload["recurrences"]) == ("blocked", count)
            question = _item(owner, project, card, owner_answer=True)["question"]
            assert question["stop_ref"] == _stop_ref(owner, card, event.id) != previous
            assert (question["stop"], question["text"], question["choices"]) == ("plain", _NEXT_STEP, _NEXT_CHOICES)
            snapshot = ow.read_project_snapshot(owner, project["slug"], owner_waiting=True)
            assert [wait["reason"] for wait in snapshot["steward"]["decisions_needed"]] == [_NEXT_LINE]


@pytest.mark.parametrize("first_kind", ["capability", "transient"])
def test_an_answer_does_not_cover_a_later_automatic_unblock(owner, first_kind):
    project = _project(owner)
    with _board(project) as conn:
        card = _stopped(conn, project, "Check the page", kind=first_kind)
        stop = _current_ref(owner, conn, card)
        assert oq.accept_answer(conn, card, stop, 1, None, owner=owner) == "resumed"
        assert kb.claim_task(conn, card) is not None
        assert kb.block_task(conn, card, kind="capability", reason=_PLAIN)
        task = kb.get_task(conn, card)
        count = 2 if first_kind == "capability" else 1
        assert (task.status, task.block_recurrences) == ("blocked", count)
        assert kb.unblock_task(conn, card)
        assert kb.claim_task(conn, card) is not None
        assert kb.block_task(conn, card, kind="capability", reason=_PLAIN)
        task = kb.get_task(conn, card)
        assert (task.status, task.block_recurrences) == ("triage", count + 1)
        assert kb.list_events(conn, card)[-1].kind == "block_loop_detected"


def test_an_archive_and_restore_end_the_previous_answer(owner):
    project = _project(owner)
    with _board(project) as conn:
        card = _stopped(conn, project, "Check the page", kind="capability")
        stop = _current_ref(owner, conn, card)
        assert oq.accept_answer(conn, card, stop, 1, None, owner=owner) == "resumed"
        for source, target in (("ready", "archived"), ("archived", "ready")):
            assert kb.cas_transition_task(
                conn, card, expected_status=source, expected_revision=kb.task_event_revision(conn, card),
                to_status=target, event_kind="owner_move", event_payload={"expected_status": source, "to_status": target},
            )["moved"]
        assert kb.claim_task(conn, card) is not None
        assert kb.block_task(conn, card, kind="capability", reason=_PLAIN)
        assert kb.get_task(conn, card).status == "triage"


def test_a_resumed_card_has_no_question_until_it_stops_again(owner):
    project = _project(owner)
    with _board(project) as conn:
        asked = _asked(conn, project, "Asked stop")
        assert kb.unblock_task(conn, asked) is True
    assert ow._owner_decision_ref(owner, authority="task", native_id=asked) not in [
        item["decision_ref"] for item in _items(owner, project, owner_answer=True)
    ]
    with _board(project) as conn:
        claimed = kb.claim_task(conn, asked)
        assert claimed is not None
        assert kb.block_task(conn, asked, reason=_PLAIN, kind="needs_input") is True
    # The old declaration no longer counts: the new stop is a plain one.
    assert _item(owner, project, asked, owner_answer=True)["question"]["stop"] == "plain"


def test_many_stopped_cards_each_get_their_own_stop_ref(owner):
    project = _project(owner)
    with _board(project) as conn:
        ids = [_stopped(conn, project, f"Stop {n}") for n in range(6)]
    served = _items(owner, project, owner_answer=True)
    assert {item["title"] for item in served} == {f"Stop {n}" for n in range(6)}
    assert all(item["question"]["stop"] == "plain" for item in served)
    assert len({item["question"]["stop_ref"] for item in served}) == len(ids)


# The served route: the repair of the four review findings of card P2.

_OLD = "Raphael cannot reach the placeholder calendar yet."
_PRICES = b"sku,price\nA,1\n"
_LATER = 600


@pytest.fixture
def served(monkeypatch) -> ow.OwnerContext:
    monkeypatch.setattr("gateway.run._hermes_home", get_hermes_home())
    path = get_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump({"gateway": {"api_server": {"owner_workspace": {"enabled": True}}}}), encoding="utf-8",
    )
    return ow.resolve_owner_context()


def _app() -> web.Application:
    adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={}))
    app = web.Application()
    for method, path, handler in adapter._http_route_table():
        if method == "GET" and path == "/v1/owner-workspace/decisions":
            app.router.add_route(method, path, handler)
    return app


async def _served(*tokens: str) -> list[dict]:
    """The Decisions list the route serves for one ``capabilities`` parameter."""
    url = "/v1/owner-workspace/decisions"
    if tokens:
        url += "?capabilities=" + quote(",".join(tokens), safe=",")
    async with TestClient(TestServer(_app())) as client:
        response = await client.get(url)
        assert response.status == 200, await response.text()
        return (await response.json())["data"]


def _served_item(data: list[dict], owner, task_id: str) -> dict | None:
    ref = ow._owner_decision_ref(owner, authority="task", native_id=task_id)
    return next((item for item in data if item["decision_ref"] == ref), None)


def _event_time(conn, event_id: int) -> int:
    return int(conn.execute("SELECT created_at FROM task_events WHERE id = ?", (event_id,)).fetchone()[0])


def _shift(conn, sql: str, *params) -> None:
    with kb.write_txn(conn):
        conn.execute(sql, params)


@pytest.mark.asyncio
async def test_a_current_capability_stop_is_served_with_only_owner_answer_v1(served):
    owner = served
    project = _project(owner)
    with _board(project) as conn:
        capability = _stopped(conn, project, "Capability stop", kind="capability", reason=_PLAIN)
        event_id = _newest_blocked(conn, capability)
        _shift(conn, "UPDATE tasks SET created_at = created_at - ? WHERE id = ?", _LATER, capability)
        stopped_at = _event_time(conn, event_id)
    item = _served_item(await _served("owner_answer_v1"), owner, capability)
    assert item is not None
    assert item["kind"] == "owner_input"
    assert item["reason"] == _FIXED
    assert item["created_at"] == ow._owner_timestamp(stopped_at)
    assert item["question"] == {
        "object": "hermes.owner_workspace.owner_question",
        "stop": "plain",
        "stop_ref": _stop_ref(owner, capability, event_id),
        "text": _NEXT_STEP,
        "choices": _NEXT_CHOICES,
        "words": "optional",
        "words_limit": 1000,
    }
    # Without the answer token a capability stop still joins only for owner_waiting_v1.
    for tokens in ((), ("owner_input_upload_v1",), ("design_options_v1",)):
        assert _served_item(await _served(*tokens), owner, capability) is None
    waiting = _served_item(await _served("owner_waiting_v1"), owner, capability)
    assert waiting is not None and "question" not in waiting and waiting["reason"] == _NEXT_LINE


@pytest.mark.asyncio
async def test_created_at_of_a_question_is_when_the_stop_began_for_owner_answer_v1_alone(served):
    owner = served
    project = _project(owner)
    with _board(project) as conn:
        plain = _stopped(conn, project, "Plain stop")
        asked = _asked(conn, project, "Asked stop")
        stops = {task_id: _newest_blocked(conn, task_id) for task_id in (plain, asked)}
        for task_id in stops:
            _shift(conn, "UPDATE tasks SET created_at = created_at - ? WHERE id = ?", _LATER, task_id)
        began = {task_id: _event_time(conn, event_id) for task_id, event_id in stops.items()}
        created = {
            task_id: int(conn.execute("SELECT created_at FROM tasks WHERE id = ?", (task_id,)).fetchone()[0])
            for task_id in stops
        }
    for task_id in stops:
        assert created[task_id] != began[task_id]
        answered = _served_item(await _served("owner_answer_v1"), owner, task_id)
        assert answered["created_at"] == ow._owner_timestamp(began[task_id])
        both = _served_item(await _served("owner_answer_v1", "owner_waiting_v1"), owner, task_id)
        assert both["created_at"] == ow._owner_timestamp(began[task_id])
        # The legacy paths keep their own times.
        assert _served_item(await _served(), owner, task_id)["created_at"] == ow._owner_timestamp(created[task_id])
        waiting = _served_item(await _served("owner_waiting_v1"), owner, task_id)
        assert waiting["created_at"] == ow._owner_timestamp(began[task_id])
    # An item with no question keeps the card's creation time.
    with _board(project) as conn:
        row = conn.execute(
            "SELECT id, payload FROM task_events WHERE task_id = ? AND kind = ?", (asked, oq.DECLARED_EVENT),
        ).fetchone()
        payload = json.loads(row["payload"])
        payload["question"] = f"Should Raphael edit {_PATH} first?"
        _shift(conn, "UPDATE task_events SET payload = ? WHERE id = ?", json.dumps(payload), row["id"])
    unasked = _served_item(await _served("owner_answer_v1"), owner, asked)
    assert "question" not in unasked
    assert unasked["created_at"] == ow._owner_timestamp(created[asked])


@pytest.mark.asyncio
async def test_a_new_question_after_the_last_named_input_is_served(served):
    owner = served
    project = _project(owner)
    with _board(project) as conn:
        card, _run = _running(conn, project, "Needs a file")
        kb._append_event(conn, card, "named_inputs_declared", {
            "inputs": [{"n": 1, "name": "price list", "type": "csv", "file": "price-list.csv"}],
        })
        assert kb.block_task(conn, card, reason=_PLAIN, kind="needs_input") is True
    both = ("owner_answer_v1", "owner_input_upload_v1")
    held = _served_item(await _served(*both), owner, card)
    assert [entry["n"] for entry in held["missing_inputs"]] == [1] and "question" not in held
    with _board(project) as conn:
        assert oni.accept_upload(conn, card, 1, _PRICES, "text/csv", board=project["board"]) == "released"
        claimed = kb.claim_task(conn, card)
        assert claimed is not None
        oq.declare_owner_question(
            conn, card, "question", _QUESTION, copy.deepcopy(_CHOICES), "optional",
            board=project["board"], expected_run_id=claimed.current_run_id,
        )
        event_id = _newest_blocked(conn, card)
        assert oni.missing_inputs(conn, card) == []
    for tokens in (("owner_answer_v1",), both, ("owner_answer_v1", "design_options_v1")):
        item = _served_item(await _served(*tokens), owner, card)
        assert item["question"]["stop"] == "question"
        assert item["question"]["text"] == _QUESTION
        assert item["question"]["stop_ref"] == _stop_ref(owner, card, event_id)
    # The upload fields the reader already got stay as they were.
    assert _served_item(await _served(*both), owner, card)["missing_inputs"] == []
    assert "missing_inputs" not in _served_item(await _served("owner_answer_v1"), owner, card)


@pytest.mark.asyncio
async def test_one_item_never_mixes_two_stops_when_the_card_stops_again_between_reads(served, monkeypatch):
    owner = served
    project = _project(owner)
    with _board(project) as conn:
        card = _stopped(conn, project, "Plain stop", reason=_OLD)
        old_event = _newest_blocked(conn, card)
        _shift(conn, "UPDATE task_events SET created_at = created_at - ? WHERE id = ?", _LATER, old_event)
        old_at = _event_time(conn, old_event)
    fired: list[threading.Thread] = []
    failures: list[BaseException] = []
    real = ow.decision_missing_inputs

    def resume_claim_declare() -> None:
        try:
            with _board(project) as other:
                assert kb.unblock_task(other, card) is True
                claimed = kb.claim_task(other, card)
                assert claimed is not None
                oq.declare_owner_question(
                    other, card, "question", _QUESTION, copy.deepcopy(_CHOICES), "optional",
                    board=project["board"], expected_run_id=claimed.current_run_id,
                )
        except BaseException as exc:  # reported by the test thread
            failures.append(exc)

    def stops_again(conn, task_ids):
        if not fired:
            # Another connection commits between two reads of the request. Under a rollback
            # journal that commit waits for the request's read to end, so it runs on its own
            # thread: a read that is not one snapshot has seen it by the time this returns.
            writer = threading.Thread(target=resume_claim_declare)
            fired.append(writer)
            writer.start()
            writer.join(timeout=3)
        return real(conn, task_ids)

    monkeypatch.setattr(ow, "decision_missing_inputs", stops_again)
    tokens = ("owner_answer_v1", "owner_waiting_v1")
    item = _served_item(await _served(*tokens), owner, card)
    assert len(fired) == 1
    fired[0].join(timeout=60)
    assert not fired[0].is_alive() and failures == []
    with _board(project) as conn:
        new_event = _newest_blocked(conn, card)
        new_at = _event_time(conn, new_event)
    assert new_event != old_event and new_at != old_at
    old = {
        "reason": _OLD, "text": _OLD, "stop": "plain", "stop_ref": _stop_ref(owner, card, old_event),
        "created_at": ow._owner_timestamp(old_at),
    }
    new = {
        "reason": _QUESTION, "text": _QUESTION, "stop": "question", "stop_ref": _stop_ref(owner, card, new_event),
        "created_at": ow._owner_timestamp(new_at),
    }
    seen = {
        "reason": item["reason"], "text": item["question"]["text"], "stop": item["question"]["stop"],
        "stop_ref": item["question"]["stop_ref"], "created_at": item["created_at"],
    }
    assert seen in (old, new)
    # The next read sees the new stop whole.
    item = _served_item(await _served(*tokens), owner, card)
    assert (item["reason"], item["question"]["text"], item["question"]["stop_ref"]) == (
        new["reason"], new["text"], new["stop_ref"],
    )


# Card P5: the owner continues a briefly stopped card.

_BRIEF = "The network dropped for a moment."
_BRIEF_TEXT = "This work stopped for a short-lived reason. Should Raphael continue it?"
_CONTINUE = [{"n": 1, "sentence": "Continue the work."}]
_ANSWERING = ({"owner_answer": True}, {"owner_answer": True, "owner_waiting": True})
_NOT_ANSWERING = ({}, {"owner_waiting": True}, {"owner_input_upload": True}, {"design_options": True})
_NOT_BRIEF = {
    "released": lambda conn, card: kb.unblock_task(conn, card),
    "claimed again": lambda conn, card: (kb.unblock_task(conn, card), kb.claim_task(conn, card)),
    "triage": lambda conn, card: _shift(conn, "UPDATE tasks SET status = 'triage' WHERE id = ?", card),
    "done": lambda conn, card: _shift(conn, "UPDATE tasks SET status = 'done' WHERE id = ?", card),
    "control card": lambda conn, card: _shift(conn, "UPDATE tasks SET task_kind = 'control' WHERE id = ?", card),
    "recommendation card": lambda conn, card: _shift(
        conn, "UPDATE tasks SET task_kind = 'recommendation' WHERE id = ?", card,
    ),
    "no block kind": lambda conn, card: _shift(conn, "UPDATE tasks SET block_kind = NULL WHERE id = ?", card),
    "dependency": lambda conn, card: _shift(conn, "UPDATE tasks SET block_kind = 'dependency' WHERE id = ?", card),
    "no stop event": lambda conn, card: _shift(
        conn, "DELETE FROM task_events WHERE task_id = ? AND kind = 'blocked'", card,
    ),
}


def _briefly(conn, project: dict, title: str, *, reason: str = _BRIEF) -> str:
    return _stopped(conn, project, title, kind="transient", reason=reason)


def _gave_up(conn, project: dict, title: str) -> str:
    """A card the kernel blocked as transient and then gave up on: still blocked, its block kind kept."""
    task_id = _briefly(conn, project, title)
    assert kb.unblock_task(conn, task_id) is True
    assert kb.claim_task(conn, task_id) is not None
    kb._record_spawn_failure(conn, task_id, "spawn failed", failure_limit=1)
    status, block_kind = conn.execute("SELECT status, block_kind FROM tasks WHERE id = ?", (task_id,)).fetchone()
    assert (status, block_kind) == ("blocked", "transient")
    newest = conn.execute(
        "SELECT kind FROM task_events WHERE task_id = ? AND kind IN ('blocked', 'unblocked', 'gave_up') "
        "ORDER BY id DESC LIMIT 1", (task_id,),
    ).fetchone()[0]
    assert newest == "gave_up"
    return task_id


def _brief_question(owner, task_id: str, event_id: int) -> dict:
    return {
        "object": "hermes.owner_workspace.owner_question",
        "stop": "stopped_briefly",
        "stop_ref": _stop_ref(owner, task_id, event_id),
        "text": _BRIEF_TEXT,
        "choices": copy.deepcopy(_CONTINUE),
        "words": "optional",
        "words_limit": 1000,
    }


def _current_ref(owner, conn, task_id: str) -> str:
    return _stop_ref(owner, task_id, _newest_blocked(conn, task_id))


def _record(conn, task_id: str) -> dict:
    """What the board holds of one card: its stop, the answers and comments on it, and how often it was resumed."""
    status, block_kind = conn.execute("SELECT status, block_kind FROM tasks WHERE id = ?", (task_id,)).fetchone()
    return {
        "status": status,
        "block_kind": block_kind,
        "answers": [
            json.loads(payload) for (payload,) in conn.execute(
                "SELECT payload FROM task_events WHERE task_id = ? AND kind = ? ORDER BY id",
                (task_id, oq.ANSWERED_EVENT),
            ).fetchall()
        ],
        "comments": [
            (author, body) for author, body in conn.execute(
                "SELECT author, body FROM task_comments WHERE task_id = ? ORDER BY id", (task_id,),
            ).fetchall()
        ],
        "unblocked": conn.execute(
            "SELECT COUNT(*) FROM task_events WHERE task_id = ? AND kind = 'unblocked'", (task_id,),
        ).fetchone()[0],
    }


def _written(conn) -> tuple[int, int]:
    """How many events and how many comments the whole board holds."""
    return (
        conn.execute("SELECT COUNT(*) FROM task_events").fetchone()[0],
        conn.execute("SELECT COUNT(*) FROM task_comments").fetchone()[0],
    )


def _found(owner, task_id: str, **flags) -> dict | None:
    ref = ow._owner_decision_ref(owner, authority="task", native_id=task_id)
    return next((item for item in ow.list_owner_decisions(owner, **flags)["data"] if item["decision_ref"] == ref), None)


def test_a_current_brief_stop_is_served_with_the_question_to_continue_and_the_time_of_its_stop(owner):
    project = _project(owner)
    with _board(project) as conn:
        brief = _briefly(conn, project, "Brief stop")
        event_id = _newest_blocked(conn, brief)
        _shift(conn, "UPDATE tasks SET created_at = created_at - ? WHERE id = ?", _LATER, brief)
        stopped_at = _event_time(conn, event_id)
        created = int(conn.execute("SELECT created_at FROM tasks WHERE id = ?", (brief,)).fetchone()[0])
    assert created != stopped_at
    expected = {
        "decision_ref": ow._owner_decision_ref(owner, authority="task", native_id=brief),
        "authority": "task",
        "kind": "owner_input",
        "project_slug": project["slug"],
        "project_name": "Sign up",
        "title": "Brief stop",
        "reason": _FIXED,
        "created_at": ow._owner_timestamp(stopped_at),
        "question": _brief_question(owner, brief, event_id),
    }
    for flags in _ANSWERING:
        assert _found(owner, brief, **flags) == expected
        assert _found(owner, brief, **flags) == expected  # the same stop_ref on every read
        assert [item["title"] for item in _items(owner, project, **flags)].count("Brief stop") == 1
    assert expected["question"]["stop_ref"].startswith("stop_") and len(expected["question"]["stop_ref"]) == 5 + 32


def test_brief_stops_of_two_projects_are_each_served_once_under_their_own_project(owner):
    first, second = _project(owner), _project(owner, "Checkout")
    with _board(first) as conn:
        _briefly(conn, first, "Brief one")
    with _board(second) as conn:
        _briefly(conn, second, "Brief two")
        _briefly(conn, second, "Brief three")
    for flags in _ANSWERING:
        served = [item for item in ow.list_owner_decisions(owner, **flags)["data"] if item["title"].startswith("Brief")]
        assert sorted((item["title"], item["project_slug"]) for item in served) == sorted([
            ("Brief one", first["slug"]), ("Brief two", second["slug"]), ("Brief three", second["slug"]),
        ])
        assert all(item["question"]["stop"] == "stopped_briefly" for item in served)
        assert len({item["question"]["stop_ref"] for item in served}) == 3


def test_decision_questions_serves_a_brief_stop_beside_the_stops_it_served_before(owner):
    project = _project(owner)
    with _board(project) as conn:
        brief = _briefly(conn, project, "Brief stop")
        plain = _stopped(conn, project, "Plain stop")
        asked = _asked(conn, project, "Asked stop")
        capability = _stopped(conn, project, "Capability stop", kind="capability")
        cards = [brief, plain, asked, capability]
        refs = {card: _current_ref(owner, conn, card) for card in cards}
        brief_event = _newest_blocked(conn, brief)
        served = oq.decision_questions(conn, cards, owner)
        alone = oq.decision_questions(conn, [brief], owner)
        nothing = (oq.decision_questions(conn, [], owner), oq.decision_questions(conn, ["t_missing"], owner))
    assert {card: question["stop"] for card, question in served.items()} == {
        brief: "stopped_briefly", plain: "plain", asked: "question", capability: "plain",
    }
    assert {card: question["stop_ref"] for card, question in served.items()} == refs
    assert served[brief] == _brief_question(owner, brief, brief_event)
    assert alone == {brief: _brief_question(owner, brief, brief_event)}
    assert nothing == ({}, {})


def test_the_list_of_a_reader_that_does_not_name_owner_answer_v1_is_the_same_with_a_brief_stop(owner):
    project = _project(owner)
    with _board(project) as conn:
        _stopped(conn, project, "Plain stop")
        _stopped(conn, project, "Capability stop", kind="capability")
        brief, _run = _running(conn, project, "Brief stop")
    before = [_json(ow.list_owner_decisions(owner, **flags)) for flags in _NOT_ANSWERING]
    with _board(project) as conn:
        assert kb.block_task(conn, brief, reason=_BRIEF, kind="transient") is True
    after = [_json(ow.list_owner_decisions(owner, **flags)) for flags in _NOT_ANSWERING]
    assert after == before
    assert all("Brief stop" not in body for body in after)
    # Control: the same card, read with the token, is served.
    assert _found(owner, brief, owner_answer=True)["question"]["stop"] == "stopped_briefly"


@pytest.mark.parametrize("ended", ["unblocked", *kb._STOP_SUPERSEDING_EVENT_KINDS])
def test_a_brief_stop_that_a_later_event_ended_is_not_served_and_takes_no_answer(owner, ended):
    project = _project(owner)
    with _board(project) as conn:
        control = _briefly(conn, project, "Current stop")
        card = _briefly(conn, project, "Ended stop")
        kb._append_event(conn, card, ended)
        stale = _current_ref(owner, conn, card)
        before = (_record(conn, card), _written(conn))
        assert oq.decision_questions(conn, [card], owner) == {}
        assert oq.accept_answer(conn, card, stale, 1, None, owner=owner) == "not_waiting"
        assert (_record(conn, card), _written(conn)) == before
    for flags in _ANSWERING:
        titles = [item["title"] for item in _items(owner, project, **flags)]
        assert "Current stop" in titles
        assert "Ended stop" not in titles
    assert _found(owner, control, owner_answer=True)["question"]["stop"] == "stopped_briefly"


def _newest_gave_up(conn, task_id: str) -> int:
    return max(event.id for event in kb.list_events(conn, task_id) if event.kind == "gave_up")


@pytest.mark.parametrize("blocked_before", [True, False], ids=["stopped-before", "never-stopped-before"])
def test_work_the_breaker_gave_up_on_asks_the_owner_and_one_choice_starts_it_again(owner, blocked_before):
    project = _project(owner)
    with _board(project) as conn:
        if blocked_before:
            card = _gave_up(conn, project, "Given up")
            old = _current_ref(owner, conn, card)
        else:
            card, _run = _running(conn, project, "Given up")
            kb._record_spawn_failure(conn, card, "spawn failed", failure_limit=1)
            old = _stop_ref(owner, card, 1)
        event_id = _newest_gave_up(conn, card)
        stopped_at = _event_time(conn, event_id)
        question = {
            "object": "hermes.owner_workspace.owner_question", "stop": "gave_up",
            "stop_ref": _stop_ref(owner, card, event_id), "text": kb.GAVE_UP_OWNER_REASON,
            "choices": [{"n": 1, "sentence": "Try the work again."}], "words": "optional", "words_limit": 1000,
        }
        assert oq.decision_questions(conn, [card], owner) == {card: question}
        before = (_record(conn, card), _written(conn))
        for stop_ref, choice, words in ((old, 1, None), (question["stop_ref"], 2, None)):
            assert oq.accept_answer(conn, card, stop_ref, choice, words, owner=owner) == "not_waiting"
        assert oq.accept_answer(conn, card, question["stop_ref"], None, "Yes.", owner=owner) == "not_allowed"
        assert (_record(conn, card), _written(conn)) == before
    for flags in _ANSWERING:
        found = _found(owner, card, **flags)
        assert (found["question"], found["kind"], found["created_at"]) == (
            question, "owner_input", ow._owner_timestamp(stopped_at),
        )
        assert "spawn failed" not in _json(found)
    # A reader that names neither token still never sees it.
    assert _found(owner, card) is None
    with _board(project) as conn:
        assert oq.accept_answer(conn, card, question["stop_ref"], 1, "The limit is over.", owner=owner) == "resumed"
        assert conn.execute("SELECT status, consecutive_failures FROM tasks WHERE id = ?", (card,)).fetchone()[:] == ("ready", 0)
        assert oq.accept_answer(conn, card, question["stop_ref"], 1, None, owner=owner) == "not_waiting"
    assert all(_found(owner, card, **flags) is None for flags in _ANSWERING)


@pytest.mark.parametrize("earlier", kb._STOP_SUPERSEDING_EVENT_KINDS)
def test_an_event_that_came_before_the_stop_does_not_end_it(owner, earlier):
    project = _project(owner)
    with _board(project) as conn:
        card, _run = _running(conn, project, "Brief stop")
        kb._append_event(conn, card, earlier)
        assert kb.block_task(conn, card, reason=_BRIEF, kind="transient") is True
        event_id = _newest_blocked(conn, card)
    for flags in _ANSWERING:
        assert _found(owner, card, **flags)["question"] == _brief_question(owner, card, event_id)


@pytest.mark.parametrize(
    "tail",
    [(), ("unblocked",), ("gave_up",), ("unblocked", "blocked"), ("p5_marker",),
     *((kind,) for kind in kb._STOP_SUPERSEDING_EVENT_KINDS)],
    ids=lambda tail: "+".join(tail) or "no-event",
)
def test_a_brief_stop_ends_exactly_when_the_kernel_ends_a_needs_input_stop(owner, monkeypatch, tail):
    monkeypatch.setattr(kb, "_STOP_SUPERSEDING_EVENT_KINDS", (*kb._STOP_SUPERSEDING_EVENT_KINDS, "p5_marker"))
    project = _project(owner)
    with _board(project) as conn:
        cards = {}
        for kind in ("needs_input", "transient"):
            cards[kind] = _stopped(conn, project, f"{kind} card", kind=kind)
            for event in tail:
                kb._append_event(conn, cards[kind], event)
        waiting = cards["needs_input"] in kb.task_owner_waits(conn, [cards["needs_input"]])
        brief = cards["transient"] in oq.decision_questions(conn, [cards["transient"]], owner)
    # Work the breaker gave up on waits for the owner again, whatever stopped it before.
    assert waiting == (tail in ((), ("gave_up",), ("unblocked", "blocked")))
    assert brief == waiting


@pytest.mark.parametrize("state", sorted(_NOT_BRIEF))
def test_a_card_that_is_not_a_brief_stop_is_never_served_as_one(owner, state):
    project = _project(owner)
    with _board(project) as conn:
        card = _briefly(conn, project, "Not a brief stop")
        stop_ref = _current_ref(owner, conn, card)
        _NOT_BRIEF[state](conn, card)
        before = (_record(conn, card), _written(conn))
        served = oq.decision_questions(conn, [card], owner).get(card)
        assert served is None or served["stop"] != "stopped_briefly"
        assert oq.accept_answer(conn, card, stop_ref, 1, None, owner=owner) == "not_waiting"
        assert (_record(conn, card), _written(conn)) == before
    for flags in _ANSWERING:
        item = _found(owner, card, **flags)
        assert item is None or item.get("question", {}).get("stop") != "stopped_briefly"


def test_choice_one_resumes_a_brief_stop_once_with_one_event_and_one_comment(owner):
    project = _project(owner)
    with _board(project) as conn:
        brief = _briefly(conn, project, "Brief stop")
        other = _briefly(conn, project, "Other stop")
        stop_ref = _current_ref(owner, conn, brief)
        before, other_before = _record(conn, brief), _record(conn, other)
        assert (before["status"], before["block_kind"], before["answers"], before["comments"], before["unblocked"]) == (
            "blocked", "transient", [], [], 0,
        )
        assert oq.accept_answer(conn, brief, stop_ref, 1, None, owner=owner) == "resumed"
        after = _record(conn, brief)
        assert (after["status"], after["unblocked"]) == ("ready", 1)
        (answer,) = after["answers"]
        assert set(answer) == {"stop_ref", "choice", "words_length", "actor", "answered_at"}
        assert (answer["stop_ref"], answer["choice"], answer["words_length"], answer["actor"]) == (
            stop_ref, 1, 0, owner.actor,
        )
        assert after["comments"] == [("owner", f"The owner answered: {_BRIEF_TEXT}\nChoice 1: Continue the work.")]
        assert _record(conn, other) == other_before


@pytest.mark.parametrize("failing, written", [("add_comment", (1, 0)), ("_unblock_task_within_txn", (1, 1))])
def test_a_write_that_fails_after_the_event_is_written_leaves_the_brief_stop_untouched(owner, failing, written):
    project = _project(owner)
    with _board(project) as conn:
        brief = _briefly(conn, project, "Brief stop")
        control = _briefly(conn, project, "Control stop")
        stop_ref = _current_ref(owner, conn, brief)
        control_ref = _current_ref(owner, conn, control)
        before = (_record(conn, brief), _written(conn))
    seen = []

    def broken(conn, *_args, **_kwargs):
        seen.append((
            conn.execute("SELECT COUNT(*) FROM task_events WHERE kind = ?", (oq.ANSWERED_EVENT,)).fetchone()[0],
            conn.execute("SELECT COUNT(*) FROM task_comments").fetchone()[0],
        ))
        raise RuntimeError("the write failed")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(kb, failing, broken)
        with _board(project) as conn:
            with pytest.raises(RuntimeError, match="the write failed"):
                oq.accept_answer(conn, brief, stop_ref, 1, "Go on.", owner=owner)
            assert not conn.in_transaction
    # The event, and the comment for the second case, were in the transaction when it failed.
    assert seen == [written]
    with _board(project) as conn:
        assert (_record(conn, brief), _written(conn)) == before
    for flags in _ANSWERING:
        assert _found(owner, brief, **flags)["question"]["stop_ref"] == stop_ref
    with _board(project) as conn:
        assert oq.accept_answer(conn, control, control_ref, 1, None, owner=owner) == "resumed"
        assert oq.accept_answer(conn, brief, stop_ref, 1, "Go on.", owner=owner) == "resumed"
        record = _record(conn, brief)
    assert (len(record["answers"]), len(record["comments"]), record["unblocked"]) == (1, 1, 1)


def test_choice_one_with_words_is_accepted_and_the_words_are_in_the_comment(owner):
    words = "Bitte weiter — 続けてください 🙂\nZweite Zeile"
    project = _project(owner)
    with _board(project) as conn:
        brief = _briefly(conn, project, "Brief stop")
        stop_ref = _current_ref(owner, conn, brief)
        assert oq.accept_answer(conn, brief, stop_ref, 1, words, owner=owner) == "resumed"
        record = _record(conn, brief)
    assert record["comments"] == [
        ("owner", f"The owner answered: {_BRIEF_TEXT}\nChoice 1: Continue the work.\n{words}"),
    ]
    assert [answer["words_length"] for answer in record["answers"]] == [len(words)]
    assert (record["status"], record["unblocked"]) == ("ready", 1)


@pytest.mark.parametrize("words", [None, "Please go on.", "Bitte weiter 🙂 — 続けて\nZweite Zeile", "x" * 1000])
def test_words_with_no_choice_give_not_allowed_and_nothing_is_written(owner, words):
    project = _project(owner)
    with _board(project) as conn:
        brief = _briefly(conn, project, "Brief stop")
        stop_ref = _current_ref(owner, conn, brief)
        before = (_record(conn, brief), _written(conn))
        assert oq.accept_answer(conn, brief, stop_ref, None, words, owner=owner) == "not_allowed"
        assert (_record(conn, brief), _written(conn)) == before
    assert _found(owner, brief, owner_answer=True)["question"]["stop_ref"] == stop_ref


def test_a_wrong_stop_ref_a_choice_not_offered_and_a_second_answer_all_give_not_waiting(owner):
    project = _project(owner)
    with _board(project) as conn:
        brief = _briefly(conn, project, "Brief stop")
        other = _briefly(conn, project, "Other stop")
        event_id = _newest_blocked(conn, brief)
        right = _stop_ref(owner, brief, event_id)
        stranger = dataclasses.replace(owner, profile=owner.profile + "-other")
        wrong = [
            "stop_" + "0" * 32, "", _stop_ref(stranger, brief, event_id), _stop_ref(owner, brief, event_id + 1),
            _current_ref(owner, conn, other),
        ]
        before = (_record(conn, brief), _written(conn))
        for stop_ref in wrong:
            assert oq.accept_answer(conn, brief, stop_ref, 1, None, owner=owner) == "not_waiting"
            assert oq.accept_answer(conn, brief, stop_ref, None, "Please go on.", owner=owner) == "not_waiting"
        for choice in (2, 3, 4, 0, -1, 5):
            assert oq.accept_answer(conn, brief, right, choice, None, owner=owner) == "not_waiting"
            assert oq.accept_answer(conn, brief, right, choice, "Please go on.", owner=owner) == "not_waiting"
        assert oq.accept_answer(conn, "t_missing", right, 1, None, owner=owner) == "not_waiting"
        assert oq.accept_answer(conn, brief, right, 1, None, owner=dataclasses.replace(owner, profile="x")) == "not_waiting"
        assert (_record(conn, brief), _written(conn)) == before
        assert oq.accept_answer(conn, brief, right, 1, None, owner=owner) == "resumed"
        settled = (_record(conn, brief), _written(conn))
        assert oq.accept_answer(conn, brief, right, 1, "Again.", owner=owner) == "not_waiting"
        assert oq.accept_answer(conn, brief, right, 1, None, owner=owner) == "not_waiting"
        assert (_record(conn, brief), _written(conn)) == settled
        assert len(settled[0]["answers"]) == 1


def test_after_the_answer_the_brief_stop_is_not_served_again(owner):
    project = _project(owner)
    with _board(project) as conn:
        brief = _briefly(conn, project, "Brief stop")
        control = _briefly(conn, project, "Control stop")
        stop_ref = _current_ref(owner, conn, brief)
        assert _found(owner, brief, owner_answer=True) is not None
        assert oq.accept_answer(conn, brief, stop_ref, 1, None, owner=owner) == "resumed"
        assert oq.decision_questions(conn, [brief], owner) == {}
    for flags in _ANSWERING:
        assert _found(owner, brief, **flags) is None
        assert _found(owner, control, **flags) is not None
    for flags in _NOT_ANSWERING:
        assert _found(owner, brief, **flags) is None


def test_a_brief_stop_with_an_answer_on_record_is_left_out_while_the_card_stays_blocked(owner):
    project = _project(owner)
    with _board(project) as conn:
        brief = _briefly(conn, project, "Brief stop")
        control = _briefly(conn, project, "Control stop")
        stop_ref = _current_ref(owner, conn, brief)
        kb._append_event(conn, brief, oq.ANSWERED_EVENT, {
            "stop_ref": stop_ref, "choice": 1, "words_length": 0, "actor": owner.actor,
            "answered_at": ow._owner_timestamp(0),
        })
        before = (_record(conn, brief), _written(conn))
        assert oq.decision_questions(conn, [brief], owner) == {}
        assert oq.accept_answer(conn, brief, stop_ref, 1, None, owner=owner) == "not_waiting"
        assert (_record(conn, brief), _written(conn)) == before
        assert before[0]["status"] == "blocked"
    for flags in _ANSWERING:
        assert _found(owner, brief, **flags) is None
        assert _found(owner, control, **flags) is not None


def test_a_card_that_stops_briefly_again_after_its_resume_gets_a_new_stop_ref_and_is_served_again(owner):
    project = _project(owner)
    with _board(project) as conn:
        card = _briefly(conn, project, "Brief stop")
        first_event = _newest_blocked(conn, card)
        first_ref = _stop_ref(owner, card, first_event)
        assert oq.accept_answer(conn, card, first_ref, 1, None, owner=owner) == "resumed"
        # A stop of another kind must also leave the next brief stop with its own reference.
        assert kb.claim_task(conn, card) is not None
        assert kb.block_task(conn, card, reason=_PLAIN, kind="needs_input") is True
        assert kb.unblock_task(conn, card) is True
        assert kb.claim_task(conn, card) is not None
        assert kb.block_task(conn, card, reason=_BRIEF, kind="transient") is True
        assert tuple(conn.execute("SELECT status, block_kind FROM tasks WHERE id = ?", (card,)).fetchone()) == (
            "blocked", "transient",
        )
        second_event = _newest_blocked(conn, card)
        _shift(conn, "UPDATE tasks SET created_at = created_at - ? WHERE id = ?", 2 * _LATER, card)
        _shift(conn, "UPDATE task_events SET created_at = created_at - ? WHERE id = ?", _LATER, first_event)
        second_at = _event_time(conn, second_event)
    second_ref = _stop_ref(owner, card, second_event)
    assert second_event != first_event and second_ref != first_ref
    for flags in _ANSWERING:
        item = _found(owner, card, **flags)
        assert item["question"] == _brief_question(owner, card, second_event)
        assert item["created_at"] == ow._owner_timestamp(second_at)
    with _board(project) as conn:
        before = (_record(conn, card), _written(conn))
        assert oq.accept_answer(conn, card, first_ref, 1, None, owner=owner) == "not_waiting"
        assert (_record(conn, card), _written(conn)) == before
        assert oq.accept_answer(conn, card, second_ref, 1, "Go on again.", owner=owner) == "resumed"
        record = _record(conn, card)
    assert [answer["stop_ref"] for answer in record["answers"]] == [first_ref, second_ref]
    assert [author for author, _body in record["comments"]] == ["owner", "owner"]
    assert record["status"] == "ready"
    for flags in _ANSWERING:
        assert _found(owner, card, **flags) is None


_PRICE_LIST = [{"n": 1, "name": "price list", "type": "csv", "file": "price-list.csv"}]


def _needing_a_file(conn, project: dict, title: str, *, kind: str) -> str:
    card, _run = _running(conn, project, title)
    kb._append_event(conn, card, "named_inputs_declared", {"inputs": copy.deepcopy(_PRICE_LIST)})
    assert kb.block_task(conn, card, reason=_BRIEF, kind=kind) is True
    return card


def test_a_brief_stop_with_a_missing_named_input_keeps_its_own_route_as_a_capability_stop_does(owner):
    project = _project(owner)
    with _board(project) as conn:
        brief = _needing_a_file(conn, project, "Brief stop with a file", kind="transient")
        capability = _needing_a_file(conn, project, "Capability stop with a file", kind="capability")
        control = _briefly(conn, project, "Plain brief stop")
        control_event = _newest_blocked(conn, control)
        assert len(oni.missing_inputs(conn, brief)) == 1 and len(oni.missing_inputs(conn, capability)) == 1
        for card in (brief, capability):
            _shift(conn, "UPDATE tasks SET created_at = created_at - ? WHERE id = ?", _LATER, card)
        created = {
            card: int(conn.execute("SELECT created_at FROM tasks WHERE id = ?", (card,)).fetchone()[0])
            for card in (brief, capability)
        }
        stopped_at = _event_time(conn, _newest_blocked(conn, brief))
        assert created[brief] != stopped_at
        stop_ref = _current_ref(owner, conn, brief)
        before = (_record(conn, brief), _written(conn))
        assert oq.accept_answer(conn, brief, stop_ref, 1, None, owner=owner) == "not_waiting"
        assert oq.accept_answer(conn, brief, stop_ref, 1, "Please go on.", owner=owner) == "not_waiting"
        assert (_record(conn, brief), _written(conn)) == before
    for flags in ({"owner_answer": True}, {"owner_answer": True, "owner_input_upload": True}):
        item, held = _found(owner, brief, **flags), _found(owner, capability, **flags)
        assert item is not None and "question" not in item
        assert item["reason"] == _FIXED and item["created_at"] == ow._owner_timestamp(stopped_at)
        # The upload route takes only a card held needs_input, so a brief stop is offered no upload.
        assert "missing_inputs" not in item
        assert ("missing_inputs" in held) is ("owner_input_upload" in flags)
        own = ("decision_ref", "title", "created_at", "missing_inputs")
        assert {key: value for key, value in item.items() if key not in own} == {
            key: value for key, value in held.items() if key not in own
        }
        assert _found(owner, control, **flags)["question"] == _brief_question(owner, control, control_event)


def test_a_brief_stop_that_holds_design_options_keeps_its_own_route(owner, monkeypatch):
    project = _project(owner)
    with _board(project) as conn:
        brief = _briefly(conn, project, "Brief stop with options")
        stop_ref = _current_ref(owner, conn, brief)

    def holding(_conn, task_ids):
        return {task_id: {} for task_id in task_ids if task_id == brief}

    # A design declaration waits only on a needs_input hold, so no real brief stop holds one: stand its reader in.
    monkeypatch.setattr(ow, "decision_design_options", holding)
    monkeypatch.setattr("hermes_cli.owner_design_choices.decision_design_options", holding)
    item = _found(owner, brief, owner_answer=True)
    assert item is not None and "question" not in item
    with _board(project) as conn:
        before = (_record(conn, brief), _written(conn))
        assert oq.accept_answer(conn, brief, stop_ref, 1, None, owner=owner) == "not_waiting"
        assert (_record(conn, brief), _written(conn)) == before


def test_a_worker_cannot_declare_a_brief_stop(owner):
    assert oq.STOPS == ("question", "review_limit", "test_file", "files")
    project = _project(owner)
    with _board(project) as conn:
        card, run = _running(conn, project, "Working card")
        before = (_record(conn, card), _written(conn))
        for stop, text, choices in (
            ("stopped_briefly", _BRIEF_TEXT, copy.deepcopy(_CONTINUE)),
            ("stopped_briefly", _QUESTION, copy.deepcopy(_CHOICES)),
            ("transient", _QUESTION, copy.deepcopy(_CHOICES)),
            ("", _QUESTION, copy.deepcopy(_CHOICES)),
            (None, _QUESTION, copy.deepcopy(_CHOICES)),
        ):
            with pytest.raises(ValueError):
                oq.declare_owner_question(
                    conn, card, stop, text, choices, "optional", board=project["board"], expected_run_id=run,
                )
        assert (_record(conn, card), _written(conn)) == before
        assert conn.execute("SELECT status FROM tasks WHERE id = ?", (card,)).fetchone()[0] == "running"


def test_a_declaration_forged_as_a_brief_stop_is_not_served_and_takes_no_answer(owner):
    project = _project(owner)
    with _board(project) as conn:
        asked = _asked(conn, project, "Asked stop")
        row = conn.execute(
            "SELECT id, payload FROM task_events WHERE task_id = ? AND kind = ?", (asked, oq.DECLARED_EVENT),
        ).fetchone()
        payload = json.loads(row["payload"])
        payload.update(stop="stopped_briefly", question=_BRIEF_TEXT, choices=copy.deepcopy(_CONTINUE))
        _shift(conn, "UPDATE task_events SET payload = ? WHERE id = ?", json.dumps(payload), row["id"])
        stop_ref = _current_ref(owner, conn, asked)
        before = (_record(conn, asked), _written(conn))
        assert oq.decision_questions(conn, [asked], owner) == {}
        assert oq.accept_answer(conn, asked, stop_ref, 1, None, owner=owner) == "not_waiting"
        assert (_record(conn, asked), _written(conn)) == before
    served = _found(owner, asked, owner_answer=True)
    # Today's item, with no question, as for any declaration that fails its checks.
    assert "question" not in served and served == _found(owner, asked)


def test_a_failed_read_of_the_brief_stops_fails_the_list_and_the_answer_and_no_other_reader_makes_it(owner):
    project = _project(owner)
    with _board(project) as conn:
        brief = _briefly(conn, project, "Brief stop")
        _stopped(conn, project, "Plain stop")
        stop_ref = _current_ref(owner, conn, brief)
    calls: list[list[str]] = []

    def locked(conn, task_ids, profile):
        calls.append(list(task_ids))
        raise sqlite3.OperationalError("database is locked")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(oq, "brief_stops", locked)
        for flags in _ANSWERING:
            with pytest.raises(ow.OwnerWorkspaceError) as raised:
                ow.list_owner_decisions(owner, **flags)
            assert raised.value.code == "snapshot_unavailable"
        assert calls
        calls.clear()
        for flags in _NOT_ANSWERING:
            assert {item["title"] for item in _items(owner, project, **flags)} == {"Plain stop"}
        assert calls == []
        with _board(project) as conn:
            before = (_record(conn, brief), _written(conn))
            with pytest.raises(sqlite3.OperationalError, match="database is locked"):
                oq.accept_answer(conn, brief, stop_ref, 1, None, owner=owner)
            assert not conn.in_transaction
            assert (_record(conn, brief), _written(conn)) == before
    for flags in _ANSWERING:
        assert _found(owner, brief, **flags)["question"]["stop_ref"] == stop_ref
    with _board(project) as conn:
        assert oq.accept_answer(conn, brief, stop_ref, 1, None, owner=owner) == "resumed"


def _ranked(conn, cards: list[str]) -> None:
    """Give each card its own creation time, the first of *cards* the newest."""
    top = int(conn.execute("SELECT MAX(created_at) FROM tasks").fetchone()[0])
    for rank, card in enumerate(cards):
        _shift(conn, "UPDATE tasks SET created_at = ? WHERE id = ?", top + 100 - rank, card)


def test_an_old_current_brief_stop_is_read_though_newer_cards_that_are_not_brief_stops_fill_the_page(owner, monkeypatch):
    monkeypatch.setattr(ow, "_OWNER_DECISIONS_LIMIT", 3)
    project = _project(owner)
    with _board(project) as conn:
        other = [_briefly(conn, project, f"Not a brief stop {n}") for n in range(4)]
        for card in other:
            _NOT_BRIEF["dependency"](conn, card)
        plain = [_stopped(conn, project, f"Plain {n}") for n in range(2)]
        current = _briefly(conn, project, "Current brief stop")
        _ranked(conn, [*other, *plain, current])
    for flags in _ANSWERING:
        feed = ow.list_owner_decisions(owner, **flags)
        assert sorted(item["title"] for item in feed["data"]) == ["Current brief stop", "Plain 0", "Plain 1"]
        assert feed["truncated"] is False


def test_a_brief_stop_is_merged_into_the_order_of_its_project_before_the_page_is_cut(owner, monkeypatch):
    monkeypatch.setattr(ow, "_OWNER_DECISIONS_LIMIT", 3)
    project = _project(owner)
    with _board(project) as conn:
        plain = {n: _stopped(conn, project, f"Plain {n}") for n in (1, 2, 3)}
        brief = _briefly(conn, project, "Brief stop")
        _ranked(conn, [brief, plain[3], plain[2], plain[1]])
    for flags in _ANSWERING:
        feed = ow.list_owner_decisions(owner, **flags)
        assert sorted(item["title"] for item in feed["data"]) == ["Brief stop", "Plain 2", "Plain 3"]
        assert feed["truncated"] is True
    # A reader that does not name the token is not cut earlier for a card it never sees.
    for flags in _NOT_ANSWERING:
        feed = ow.list_owner_decisions(owner, **flags)
        assert sorted(item["title"] for item in feed["data"]) == ["Plain 1", "Plain 2", "Plain 3"]
        assert feed["truncated"] is False


def test_brief_stops_are_found_among_more_cards_than_one_query_can_carry(owner):
    project = _project(owner)
    with _board(project) as conn:
        briefs = [_briefly(conn, project, f"Brief stop {n}") for n in range(3)]
        events = {card: _newest_blocked(conn, card) for card in briefs}
        ids = [f"t_absent{n:04d}" for n in range(1200)]
        for position, card in zip((10, 700, 1100), briefs):
            ids[position] = card
        conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 999)
        served = oq.decision_questions(conn, ids, owner)
    assert served == {card: _brief_question(owner, card, events[card]) for card in briefs}


@pytest.mark.parametrize("owner_waiting", [False, True])
def test_the_steward_snapshot_lists_a_brief_stop_among_attention_rows_and_not_among_decisions(owner, owner_waiting):
    project = _project(owner)
    with _board(project) as conn:
        _briefly(conn, project, "Brief stop")
        _stopped(conn, project, "Asking stop")
    snapshot = ow.project_steward_snapshot(project_id=project["project_id"], owner_waiting=owner_waiting)
    attention = {
        "title": "Brief stop", "state": ow._OWNER_STATE_LABELS["blocked"],
        "reason": ow._OWNER_BLOCK_REASONS["transient"],
    }
    assert attention in snapshot["needs_attention"]
    assert [entry["title"] for entry in snapshot["decisions_needed"]] == ["Asking stop"]
    assert snapshot["counts"]["needs_attention"] == 1


@pytest.mark.asyncio
async def test_the_served_list_carries_a_brief_stop_only_for_a_reader_that_names_owner_answer_v1(served):
    owner = served
    project = _project(owner)
    with _board(project) as conn:
        brief = _briefly(conn, project, "Brief stop")
        event_id = _newest_blocked(conn, brief)
        _shift(conn, "UPDATE tasks SET created_at = created_at - ? WHERE id = ?", _LATER, brief)
        stopped_at = _event_time(conn, event_id)
    for tokens in (
        ("owner_answer_v1",),
        ("owner_answer_v1", "owner_waiting_v1"),
        ("owner_answer_v1", "owner_input_upload_v1", "design_options_v1"),
    ):
        item = _served_item(await _served(*tokens), owner, brief)
        assert item is not None, tokens
        assert (item["authority"], item["kind"], item["reason"]) == ("task", "owner_input", _FIXED)
        assert item["created_at"] == ow._owner_timestamp(stopped_at)
        assert item["question"] == _brief_question(owner, brief, event_id)
    for tokens in (
        (), ("owner_waiting_v1",), ("owner_input_upload_v1",), ("design_options_v1",),
        ("owner_waiting_v1", "owner_input_upload_v1"),
    ):
        assert _served_item(await _served(*tokens), owner, brief) is None, tokens


def test_a_brief_stop_whose_blocked_event_has_no_payload_is_served_and_answered_as_any_other(owner):
    project = _project(owner)
    with _board(project) as conn:
        brief = _briefly(conn, project, "Brief stop")
        event_id = _newest_blocked(conn, brief)
        _shift(conn, "UPDATE task_events SET payload = NULL, created_at = created_at - ? WHERE id = ?", _LATER, event_id)
        stopped_at = _event_time(conn, event_id)
    for flags in _ANSWERING:
        item = _found(owner, brief, **flags)
        assert item["question"] == _brief_question(owner, brief, event_id)
        assert item["created_at"] == ow._owner_timestamp(stopped_at)
    with _board(project) as conn:
        assert oq.accept_answer(conn, brief, _stop_ref(owner, brief, event_id), 1, None, owner=owner) == "resumed"


def test_a_card_answered_at_an_earlier_stop_is_served_at_its_new_brief_stop(owner):
    project = _project(owner)
    with _board(project) as conn:
        card = _asked(conn, project, "Asked stop")
        old_ref = _current_ref(owner, conn, card)
        assert oq.accept_answer(conn, card, old_ref, 1, None, owner=owner) == "resumed"
        assert kb.claim_task(conn, card) is not None
        assert kb.block_task(conn, card, reason=_BRIEF, kind="transient") is True
        new_event = _newest_blocked(conn, card)
    for flags in _ANSWERING:
        assert _found(owner, card, **flags)["question"] == _brief_question(owner, card, new_event)
    with _board(project) as conn:
        assert oq.accept_answer(conn, card, old_ref, 1, None, owner=owner) == "not_waiting"
        assert oq.accept_answer(conn, card, _stop_ref(owner, card, new_event), 1, None, owner=owner) == "resumed"
        assert len(_record(conn, card)["answers"]) == 2


def test_a_declaration_left_by_an_earlier_stop_does_not_change_the_question_of_a_brief_stop(owner):
    project = _project(owner)
    with _board(project) as conn:
        card = _asked(conn, project, "Asked stop")
        assert kb.unblock_task(conn, card) is True
        assert kb.claim_task(conn, card) is not None
        assert kb.block_task(conn, card, reason=_BRIEF, kind="transient") is True
        event_id = _newest_blocked(conn, card)
        assert conn.execute(
            "SELECT COUNT(*) FROM task_events WHERE task_id = ? AND kind = ?", (card, oq.DECLARED_EVENT),
        ).fetchone()[0] == 1
    for flags in _ANSWERING:
        assert _found(owner, card, **flags)["question"] == _brief_question(owner, card, event_id)


def test_the_reason_the_kernel_recorded_for_a_brief_stop_is_never_shown(owner):
    secret = "internal-detail-7731"
    project = _project(owner)
    with _board(project) as conn:
        brief = _briefly(conn, project, "Brief stop", reason=f"{secret}\x00 réseau interrompu 🙂 ネットワーク")
        stop_ref = _current_ref(owner, conn, brief)
    for flags in _ANSWERING:
        feed = ow.list_owner_decisions(owner, **flags)
        assert secret not in json.dumps(feed, ensure_ascii=False)
        assert _found(owner, brief, **flags)["reason"] == _FIXED
    with _board(project) as conn:
        assert oq.accept_answer(conn, brief, stop_ref, 1, None, owner=owner) == "resumed"
        comments = _record(conn, brief)["comments"]
    assert len(comments) == 1 and secret not in comments[0][1]


@pytest.mark.asyncio
@pytest.mark.parametrize("tokens", [("owner_answer_v1",), ("owner_answer_v1", "owner_waiting_v1")])
async def test_one_item_never_mixes_two_brief_stops_when_the_card_stops_again_between_reads(served, monkeypatch, tokens):
    owner = served
    project = _project(owner)
    with _board(project) as conn:
        card = _briefly(conn, project, "Brief stop")
        old_event = _newest_blocked(conn, card)
        _shift(conn, "UPDATE task_events SET created_at = created_at - ? WHERE id = ?", _LATER, old_event)
        old_at = _event_time(conn, old_event)
    fired: list[threading.Thread] = []
    failures: list[BaseException] = []
    real = ow.decision_missing_inputs

    def stops_briefly_again() -> None:
        try:
            with _board(project) as other:
                assert kb.unblock_task(other, card) is True
                assert kb.claim_task(other, card) is not None
                assert kb.block_task(other, card, reason=_PLAIN, kind="needs_input") is True
                assert kb.unblock_task(other, card) is True
                assert kb.claim_task(other, card) is not None
                assert kb.block_task(other, card, reason=_OLD, kind="transient") is True
        except BaseException as exc:  # reported by the test thread
            failures.append(exc)

    def between_reads(conn, task_ids):
        if not fired:
            # Another connection commits between two reads of the request; see the test above.
            writer = threading.Thread(target=stops_briefly_again)
            fired.append(writer)
            writer.start()
            writer.join(timeout=3)
        return real(conn, task_ids)

    monkeypatch.setattr(ow, "decision_missing_inputs", between_reads)
    item = _served_item(await _served(*tokens), owner, card)
    assert item is not None and len(fired) == 1
    fired[0].join(timeout=60)
    assert not fired[0].is_alive() and failures == []
    with _board(project) as conn:
        new_event = _newest_blocked(conn, card)
        new_at = _event_time(conn, new_event)
    assert new_event != old_event and new_at != old_at
    old = (_stop_ref(owner, card, old_event), ow._owner_timestamp(old_at))
    new = (_stop_ref(owner, card, new_event), ow._owner_timestamp(new_at))
    assert (item["question"]["stop_ref"], item["created_at"]) in (old, new)
    # The next read sees the new stop whole.
    item = _served_item(await _served(*tokens), owner, card)
    assert (item["question"]["stop_ref"], item["created_at"]) == new


# Card F2: a card that asked the owner to add one test file is served as an ordinary
# question and takes no answer until card F3.

_TEST_FILE = "tests/hermes_cli/test_sign_up_form.py"
_FILE_QUESTION = (
    "Raphael wants to add the check of the sign up form to this work, "
    "because the form cannot be shown without it. May it?"
)
_FILE_CHOICES = [{"n": 1, "sentence": "Add this one check to this work."}]
_SERVED_KEYS = ["object", "stop", "stop_ref", "text", "choices", "words", "words_limit"]
_BASE = "c0ffee" + "0" * 34
_AT_BASE = ("100644", "ab" * 20)


def _question_of(length: int) -> str:
    """A plain question of exactly *length* code points, and more bytes than that."""
    text = "Should Raphael build the café sign up page" + " and then the café menu page" * 20
    return text[: length - 1] + "?"


def _asked_a_file(
    conn, project: dict, title: str, *, path: str = _TEST_FILE, question: str = _FILE_QUESTION, before=None,
) -> str:
    """A card that asked the owner for one test file through the real declaration; ``before(conn, card)`` runs while it still works."""
    card, run = _running(conn, project, title)
    # A card with no scope holds the whole repository, and the check would find the file held, so the project's other cards get a scope of their own.
    _shift(
        conn, "UPDATE tasks SET owned_paths = ? WHERE project_id = ? AND id != ? AND owned_paths IS NULL",
        json.dumps(["docs/unrelated_page.md"]), project["project_id"], card,
    )
    _shift(
        conn, "UPDATE tasks SET owned_paths = ?, base_commit = ?, workspace_path = ? WHERE id = ?",
        json.dumps(["hermes_cli/sign_up_form.py"]), _BASE, "/work/tree", card,
    )
    if before is not None:
        before(conn, card)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(atf, "_git_read_base_entry", lambda *_args, **_kwargs: _AT_BASE)
        oq.declare_owner_question(
            conn, card, "test_file", question, None, None,
            path=path, board=project["board"], expected_run_id=run,
        )
    return card


def _file_question(owner, card: str, blocked_event: int, text: str = _FILE_QUESTION) -> dict:
    """What the feed serves for a stopped card that asked for one test file."""
    return {
        "object": "hermes.owner_workspace.owner_question",
        "stop": "question",
        "stop_ref": _stop_ref(owner, card, blocked_event),
        "text": text,
        "choices": copy.deepcopy(_FILE_CHOICES),
        "words": "optional",
        "words_limit": 1000,
    }


def _stored(conn, card: str) -> tuple[int, dict]:
    """The id of the declaration event of *card* and the payload it holds."""
    row = conn.execute(
        "SELECT id, payload FROM task_events WHERE task_id = ? AND kind = ?", (card, oq.DECLARED_EVENT),
    ).fetchone()
    return row["id"], json.loads(row["payload"])


def _store(conn, declared_event: int, payload) -> None:
    _shift(conn, "UPDATE task_events SET payload = ? WHERE id = ?", json.dumps(payload), declared_event)


@pytest.mark.asyncio
async def test_a_test_file_stop_is_served_as_an_ordinary_question(served):
    """A card that asked for one test file is served, by the list and by the route, as an ordinary question with its one fixed choice and with none of the path, the blob and the base."""
    owner = served
    project = _project(owner)
    files = (
        (_TEST_FILE, _FILE_QUESTION),
        ("tests/hermes_cli/test_café_日本語.py", _question_of(500)),
    )
    with _board(project) as conn:
        cards = [
            _asked_a_file(conn, project, f"Needs a check {n}", path=path, question=question)
            for n, (path, question) in enumerate(files)
        ]
        asked = _asked(conn, project, "Asked stop")
        blocked = {card: _newest_blocked(conn, card) for card in (*cards, asked)}
        stored = {card: _stored(conn, card)[1] for card in cards}
        listed = oq.decision_questions(conn, [*cards, asked], owner)
    data = []
    for card, (path, question) in zip(cards, files):
        # Control: the stored declaration holds the three data of the stop, and the feed serves none of them.
        assert (stored[card]["path"], stored[card]["blob"], stored[card]["base"]) == (path, _AT_BASE[1], _BASE)
        data += [path, stored[card]["blob"], stored[card]["base"]]
        assert listed[card] == _file_question(owner, card, blocked[card], question)
        assert list(listed[card]) == _SERVED_KEYS
    assert list(listed[asked]) == _SERVED_KEYS
    assert listed[asked]["stop"] == "question" and listed[asked]["words_limit"] == 1000
    texts = [json.dumps(listed, ensure_ascii=False)]
    for tokens in (("owner_answer_v1",), ("owner_answer_v1", "owner_waiting_v1")):
        body = await _served(*tokens)
        for card, (_path, question) in zip(cards, files):
            assert _served_item(body, owner, card)["question"] == _file_question(owner, card, blocked[card], question)
        texts.append(json.dumps(body, ensure_ascii=False))
    for text in texts:
        assert all(question in text for _path, question in files)
        assert not [datum for datum in (*data, '"path"', '"blob"', '"base"') if datum in text]
    # A reader that does not name the token reads today's item.
    assert "question" not in _served_item(await _served(), owner, cards[0])


def test_a_stored_test_file_declaration_that_fails_its_check_is_not_served(owner, monkeypatch):
    """A stored test file declaration that fails its check is left out like a malformed one, takes no answer, and is judged without asking git."""
    project = _project(owner)
    with _board(project) as conn:
        card = _asked_a_file(conn, project, "Needs a check")
        control = _asked(conn, project, "Asked stop")
        declared, stored = _stored(conn, card)
        stop_ref = _current_ref(owner, conn, card)
        beside = oq.decision_questions(conn, [control], owner)
        whole = {card: _file_question(owner, card, _newest_blocked(conn, card)), **beside}
        assert list(beside) == [control]
        assert oq.decision_questions(conn, [card, control], owner) == whole
        choice = stored["choices"][0]
        variants = {
            f"{key} {name}": {**stored, key: value}
            for key in ("blob", "base")
            for name, value in (
                ("is none", None), ("is a number", 7), ("is in capitals", "AB" * 20), ("has 39 digits", "a" * 39),
                ("has 41 digits", "a" * 41), ("is 40 digits and a line break", "ab" * 20 + "\n"),
            )
        }
        variants |= {
            f"the path {name}": {**stored, "path": path}
            for name, path in (
                ("is padded", " " + _TEST_FILE), ("has a dot in front", "./" + _TEST_FILE),
                ("has a double slash", "tests//hermes_cli/test_sign_up_form.py"),
                ("climbs", "tests/../tests/hermes_cli/test_sign_up_form.py"), ("is absolute", "/" + _TEST_FILE),
                ("is a number", 7), ("is none", None),
            )
        }
        variants |= {
            "the choice has another sentence": {**stored, "choices": [{**choice, "sentence": "Add the check."}]},
            "the words are required": {**stored, "words": "required"},
            "the question holds the path": {**stored, "question": f"May Raphael add {_TEST_FILE} to this work?"},
            "the path comes first": {"path": stored["path"], **{key: stored[key] for key in stored if key != "path"}},
            "the object comes last": {**{key: stored[key] for key in stored if key != "object"}, "object": stored["object"]},
            "the keys are reversed": dict(reversed(list(stored.items()))),
            "schema_version is true": {**stored, "schema_version": True},
            "schema_version is 1.0": {**stored, "schema_version": 1.0},
            "the choice number is true": {**stored, "choices": [{**choice, "n": True}]},
            "the choice number is 1.0": {**stored, "choices": [{**choice, "n": 1.0}]},
        }
        asked_git: list[tuple] = []
        for reader in ("_git_read_base_entry", "_run_git", "check_added_test_file"):
            monkeypatch.setattr(atf, reader, lambda *args, **kwargs: asked_git.append((args, kwargs)))
        problems = []
        for name, payload in variants.items():
            _store(conn, declared, payload)
            before = (_record(conn, card), _written(conn))
            if oq.decision_questions(conn, [card, control], owner) != beside:
                problems.append(f"{name}: the card is still served, or the card beside it is not")
            item = _item(owner, project, card, owner_answer=True)
            if "question" in item or item != _item(owner, project, card):
                problems.append(f"{name}: the owner's item is not today's item")
            if oq.accept_answer(conn, card, stop_ref, 1, None, owner=owner) != "not_waiting":
                problems.append(f"{name}: its answer is not 'not_waiting'")
            if (_record(conn, card), _written(conn)) != before:
                problems.append(f"{name}: something was written")
            _store(conn, declared, stored)
            if oq.decision_questions(conn, [card, control], owner) != whole:
                problems.append(f"{name}: the original is not served again")
    assert problems == []
    assert asked_git == []


def _running_with_scope(conn, project: dict, title: str) -> tuple[str, int]:
    """A running card created with its scope, so that the kernel's record of its creation holds that scope."""
    task_id = kb.create_task(
        conn, title=title, assignee=_WORKER, project_id=project["project_id"],
        owned_paths=["hermes_cli/sign_up_form.py"], workspace_kind="worktree", workspace_path="/work/tree",
    )
    claimed = kb.claim_task(conn, task_id)
    assert claimed is not None and claimed.status == "running"
    return task_id, claimed.current_run_id


def _asked_a_file_with_scope(
    conn, project: dict, title: str, *, path: str = _TEST_FILE, question: str = _FILE_QUESTION, before=None,
) -> str:
    """The card of ``_asked_a_file``, created with its scope, so that the answer finds the scope of its stop on record."""
    card, run = _running_with_scope(conn, project, title)
    # A card with no scope holds the whole repository, and the check would find the file held, so the project's other cards get a scope of their own.
    _shift(
        conn, "UPDATE tasks SET owned_paths = ? WHERE project_id = ? AND id != ? AND owned_paths IS NULL",
        json.dumps(["docs/unrelated_page.md"]), project["project_id"], card,
    )
    _shift(
        conn, "UPDATE tasks SET base_commit = ?, workspace_path = ? WHERE id = ?",
        _BASE, "/work/tree", card,
    )
    if before is not None:
        before(conn, card)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(atf, "_git_read_base_entry", lambda *_args, **_kwargs: _AT_BASE)
        oq.declare_owner_question(
            conn, card, "test_file", question, None, None,
            path=path, board=project["board"], expected_run_id=run,
        )
    return card


def test_an_answer_to_a_test_file_stop_adds_its_one_file_or_is_recorded_with_its_refusal(owner):
    """An answer to a test file stop adds its one file and resumes the card while the file still holds, and else is recorded with the sentence of the refusal, adds nothing and leaves the card waiting; the checks before it are those of every stop."""
    project = _project(owner)
    with _board(project) as conn:
        control = _asked(conn, project, "Asked stop")
        card = _asked_a_file_with_scope(conn, project, "Needs a check")
        again = _asked_a_file_with_scope(conn, project, "Needs the same check")
        designing = _asked_a_file_with_scope(
            conn, project, "Needs a choice",
            before=lambda each_conn, each_card: kb._append_event(
                each_conn, each_card, "design_options_declared", {"question": _QUESTION, "options": []},
            ),
        )
        waiting = _asked_a_file_with_scope(
            conn, project, "Needs a file",
            before=lambda each_conn, each_card: kb._append_event(
                each_conn, each_card, "named_inputs_declared",
                {"inputs": [{"n": 1, "name": "price list", "type": "csv", "file": "price-list.csv"}]},
            ),
        )
        event_id = _newest_blocked(conn, card)
        right = _stop_ref(owner, card, event_id)
        right_again = _current_ref(owner, conn, again)
        control_ref = _current_ref(owner, conn, control)
        stranger = dataclasses.replace(owner, profile=owner.profile + "-other")
        wrong = [
            "stop_" + "0" * 32, "", _stop_ref(stranger, card, event_id), _stop_ref(owner, card, event_id + 1), control_ref,
        ]
        cards = (card, again, designing, waiting, control)

        def held(each: str):
            return conn.execute("SELECT owned_paths FROM tasks WHERE id = ?", (each,)).fetchone()[0]

        def everything():
            return ([_record(conn, each) for each in cards], _written(conn), [held(each) for each in cards])

        before = everything()
        assert (before[0][0]["status"], before[0][0]["block_kind"]) == ("blocked", "needs_input")
        for stop_ref in wrong:
            for choice, words in ((1, None), (2, "Please add it."), (None, "Please add it."), (None, None)):
                assert oq.accept_answer(conn, card, stop_ref, choice, words, owner=owner) == "not_waiting"
        assert oq.accept_answer(conn, "t_missing", right, 1, None, owner=owner) == "not_waiting"
        assert oq.accept_answer(conn, card, right, 1, None, owner=dataclasses.replace(owner, profile="x")) == "not_waiting"
        # A card that holds design options or waits for a file keeps its own route, whatever it declared last.
        for each in (designing, waiting):
            assert oq.accept_answer(conn, each, _current_ref(owner, conn, each), 1, None, owner=owner) == "not_waiting"
        assert everything() == before
        # The checks of the choice and of the form are those of every stop: no choice is not allowed, and a choice that is not offered is not waiting.
        for words in (None, "", "Please add it.", "Bitte ergänzen 🙂 — 続けて\nZweite Zeile", "Add it\x00 please", "x" * 1000):
            assert oq.accept_answer(conn, card, right, None, words, owner=owner) == "not_allowed"
            for choice in (2, 0, -1, 5):
                assert oq.accept_answer(conn, card, right, choice, words, owner=owner) == "not_waiting"
            assert everything() == before
        assert oq.decision_questions(conn, [card], owner)[card]["stop_ref"] == right
        # The one choice adds the one file the card asked for and resumes the card; the words stay words.
        added = (
            f"Owner added one owned path: {_TEST_FILE}, at blob {_AT_BASE[1]} of the card's base. "
            "Change only that file beyond your earlier work."
        )
        assert oq.accept_answer(conn, card, right, 1, "Please add tests/other.py too.", owner=owner) == "resumed"
        assert held(card) == json.dumps(["hermes_cli/sign_up_form.py", _TEST_FILE])
        record = _record(conn, card)
        assert (record["status"], record["unblocked"], [answer["choice"] for answer in record["answers"]]) == ("ready", 1, [1])
        assert record["comments"] == [("owner", "\n".join([
            f"The owner answered: {_FILE_QUESTION}", "Choice 1: Add this one check to this work.",
            "Please add tests/other.py too.", added,
        ]))]
        assert oq.accept_answer(conn, card, right, 1, None, owner=owner) == "not_waiting"
        assert _record(conn, card) == record
        # The same file for a second card is held by the first now: its answer is recorded with the sentence of the refusal, adds nothing, and the card waits.
        others = [_record(conn, each) for each in (designing, waiting, control)]
        assert oq.accept_answer(conn, again, right_again, 1, None, owner=owner) == "recorded"
        refused = _record(conn, again)
        assert (refused["status"], refused["block_kind"], refused["unblocked"]) == ("blocked", "needs_input", 0)
        assert [answer["choice"] for answer in refused["answers"]] == [1]
        assert refused["comments"] == [("owner", "\n".join([
            f"The owner answered: {_FILE_QUESTION}", "Choice 1: Add this one check to this work.",
            atf.SENTENCES["held_by_open_card"],
        ]))]
        assert held(again) == before[2][1]
        assert oq.accept_answer(conn, again, right_again, 1, None, owner=owner) == "not_waiting"
        assert _record(conn, again) == refused
        assert [_record(conn, each) for each in (designing, waiting, control)] == others
        # Control: the ordinary question beside it takes its answer as it did.
        assert oq.accept_answer(conn, control, control_ref, 1, None, owner=owner) == "resumed"
        assert held(control) == before[2][4]
    for flags in _ANSWERING:
        waiting_on = _found(owner, again, **flags)
        assert waiting_on is not None and "question" not in waiting_on


@pytest.mark.parametrize(("kind", "reason"), [
    ("capability", "Please give the cake check a git worktree workspace."),
    ("capability", "The browser check has no folder for the cake page."),
    ("capability", "Please install a picture viewer for the cake photos."),
    ("needs_input", "The cake needs a longer description. " * 16),
    ("needs_input", "Cake " * 100 + "?"),
    ("needs_input", f"Please open {_PATH} for the cake order."),
    ("needs_input", ""),
    ("needs_input", "1234"),
])
def test_plain_stop_offers_a_complete_next_step(owner, kind, reason):
    project = _project(owner)
    with _board(project) as conn:
        task = _stopped(conn, project, "Cake order", kind=kind, reason=reason)
    item = _item(owner, project, task, owner_answer=True, owner_waiting=True)
    question = item["question"]
    assert item["reason"] == question["text"] == _NEXT_STEP
    assert (question["stop"], question["choices"], question["words"]) == ("plain", _NEXT_CHOICES, "optional")


@pytest.mark.parametrize("reason", [
    "Which cake should we put on the menu?",
    "Welche Farbe soll der Salon bekommen?",
    "May we publish the concert dates?",
    'Soll die Bäckerei "Süße Grüße" heißen?',
    "どのケーキをメニューに載せますか？",
    "Cake " * 99 + "size?",
])
def test_plain_owner_question_keeps_every_character(owner, reason):
    project = _project(owner)
    with _board(project) as conn:
        task = _stopped(conn, project, "Opening day", reason=reason)
    item = _item(owner, project, task, owner_answer=True, owner_waiting=True)
    question = item["question"]
    assert item["reason"] == question["text"] == reason
    assert (question["choices"], question["words"]) == ([], "required")


def test_a_missing_file_keeps_its_own_wait_on_every_read(owner):
    project = _project(owner)
    with _board(project) as conn:
        _needing_a_file(conn, project, "Price sheet", kind="capability")
    items = _items(owner, project, owner_answer=True, owner_waiting=True, owner_input_upload=True)
    assert len(items) == 1
    assert all(item["reason"] == _BRIEF and "question" not in item and item["missing_inputs"] for item in items)
    snapshot = ow.read_project_snapshot(owner, project["slug"], run_context=True, owner_waiting=True)
    assert {item["reason"] for item in snapshot["steward"]["decisions_needed"]} == {_BRIEF}
    assert {run["receipt"]["stop_reason"] for run in snapshot["runs"]} == {_BRIEF}


def test_a_fixed_choice_cannot_answer_a_later_stop_of_the_same_card(owner):
    project = _project(owner)
    with _board(project) as conn:
        card = _stopped(conn, project, "Cake order", kind="capability")
        first = oq.decision_questions(conn, [card], owner)[card]["stop_ref"]
        assert kb.unblock_task(conn, card)
        assert kb.claim_task(conn, card) is not None
        assert kb.block_task(conn, card, kind="needs_input", reason="Cake " * 101)
        second = oq.decision_questions(conn, [card], owner)[card]["stop_ref"]
        assert first != second
        before = _record(conn, card)
        assert oq.accept_answer(conn, card, first, 1, None, owner=owner) == "not_waiting"
        assert oq.accept_answer(conn, card, second, None, "Go on.", owner=owner) == "not_allowed"
        assert oq.accept_answer(conn, card, second, 3, None, owner=owner) == "not_waiting"
        assert _record(conn, card) == before
        assert oq.accept_answer(conn, card, second, 2, None, owner=owner) == "resumed"


def test_a_missing_question_object_cannot_reveal_a_capability_reason(owner, monkeypatch):
    project = _project(owner)
    with _board(project) as conn:
        card = _stopped(conn, project, "Check the menu", kind="capability", reason="Please install a viewer.")
    # A failed second lookup can return no question even after the first read found a current wait.
    monkeypatch.setattr(oq, "decision_questions", lambda *_args: {})
    item = _item(owner, project, card, owner_answer=True, owner_waiting=True)
    assert "question" not in item
    assert item["reason"] == _NEXT_LINE


@pytest.mark.parametrize(("points", "astral", "keep"), [
    (499, False, True), (500, False, True), (501, False, False),
    (498, True, True), (499, True, True), (500, True, False), (501, True, False),
])
def test_plain_question_must_fit_both_reader_limits(owner, points, astral, keep):
    end = "𠮷oday?" if astral else "today?"
    reason = "Cake " * 98 + " " * (points - 496) + end
    assert len(reason) == points
    assert len(reason.encode("utf-16-le")) // 2 == points + int(astral)
    project = _project(owner)
    with _board(project) as conn:
        task = _stopped(conn, project, "Cake order", reason=reason)
    item = _item(owner, project, task, owner_answer=True, owner_waiting=True)
    question = item["question"]
    assert question["text"] == (reason if keep else _NEXT_STEP)
    assert question["choices"] == ([] if keep else _NEXT_CHOICES)
    assert item["reason"] == (" ".join(reason.split()) if keep else _NEXT_STEP)


def test_plain_question_keeps_lines_in_the_answer(owner):
    project = _project(owner)
    reason = "How big?\nWhich  color?"
    with _board(project) as conn:
        task = _stopped(conn, project, "Cake order", reason=reason)
    item = _item(owner, project, task, owner_answer=True, owner_waiting=True)
    question = item["question"]
    assert question["text"] == reason
    assert item["reason"] == "How big? Which color?"
    with _board(project) as conn:
        assert oq.accept_answer(conn, task, question["stop_ref"], None, "Small and blue.", owner=owner) == "resumed"
        assert _record(conn, task)["comments"] == [("owner", f"The owner answered: {reason}\nSmall and blue.")]


@pytest.mark.parametrize("stored", [
    {}, {"reason": None}, {"reason": 0}, {"reason": -1}, {"reason": ["Which cake?"]}, {"reason": " \n\t"},
    {"reason": "Which cake\x00?"}, {"reason": "Which cake \ud800?"},
])
def test_a_stored_reason_that_is_no_plain_question_still_gives_an_answerable_one(owner, stored):
    project = _project(owner)
    with _board(project) as conn:
        card = _stopped(conn, project, "Cake order")
        _shift(
            conn, "UPDATE task_events SET payload = ? WHERE id = ?",
            json.dumps({"kind": "needs_input", **stored}), _newest_blocked(conn, card),
        )
    item = _item(owner, project, card, owner_answer=True, owner_waiting=True)
    question = item["question"]
    assert item["reason"] == question["text"] == _NEXT_STEP
    assert (question["choices"], question["words"]) == (_NEXT_CHOICES, "optional")
    with _board(project) as conn:
        assert oq.accept_answer(conn, card, question["stop_ref"], 1, None, owner=owner) == "resumed"
        assert _record(conn, card)["comments"] == [
            ("owner", f"The owner answered: {_NEXT_STEP}\nChoice 1: {_NEXT_CHOICES[0]['sentence']}"),
        ]


@pytest.mark.parametrize("choice", [-1, 0, 3])
def test_a_number_beside_the_two_fixed_choices_writes_nothing(owner, choice):
    project = _project(owner)
    with _board(project) as conn:
        card = _stopped(conn, project, "Cake order", kind="capability")
        stop_ref = _current_ref(owner, conn, card)
        before = (_record(conn, card), _written(conn))
        assert oq.accept_answer(conn, card, stop_ref, choice, "Go on.", owner=owner) == "not_waiting"
        assert (_record(conn, card), _written(conn)) == before


@pytest.mark.parametrize("failing, written", [("add_comment", (1, 0)), ("_unblock_task_within_txn", (1, 1))])
def test_a_write_that_fails_leaves_the_fixed_question_open(owner, failing, written):
    project = _project(owner)
    with _board(project) as conn:
        card = _stopped(conn, project, "Cake order", kind="capability")
        stop_ref = _current_ref(owner, conn, card)
        before = (_record(conn, card), _written(conn))
    seen = []

    def broken(conn, *_args, **_kwargs):
        seen.append((
            conn.execute("SELECT COUNT(*) FROM task_events WHERE kind = ?", (oq.ANSWERED_EVENT,)).fetchone()[0],
            conn.execute("SELECT COUNT(*) FROM task_comments").fetchone()[0],
        ))
        raise sqlite3.OperationalError("database or disk is full")

    with pytest.MonkeyPatch.context() as patch, _board(project) as conn:
        patch.setattr(kb, failing, broken)
        with pytest.raises(sqlite3.OperationalError, match="disk is full"):
            oq.accept_answer(conn, card, stop_ref, 2, None, owner=owner)
        assert not conn.in_transaction
    assert seen == [written]
    with _board(project) as conn:
        assert (_record(conn, card), _written(conn)) == before
        assert oq.accept_answer(conn, card, stop_ref, 2, None, owner=owner) == "resumed"
        assert _record(conn, card)["comments"] == [
            ("owner", f"The owner answered: {_NEXT_STEP}\nChoice 2: {_NEXT_CHOICES[1]['sentence']}"),
        ]


def test_a_failed_read_of_the_wait_texts_fails_the_list(owner, monkeypatch):
    project = _project(owner)
    with _board(project) as conn:
        card = _stopped(conn, project, "Cake order", kind="capability")
    real = ow.owner_wait_texts

    class _Unreadable:
        def execute(self, *_args):
            raise sqlite3.OperationalError("disk I/O error")

    with monkeypatch.context() as patch:
        patch.setattr(ow, "owner_wait_texts", lambda _conn, waits: real(_Unreadable(), waits))
        with pytest.raises(ow.OwnerWorkspaceError) as raised:
            ow.list_owner_decisions(owner, owner_waiting=True)
    assert raised.value.code == "snapshot_unavailable"
    assert _item(owner, project, card, owner_waiting=True)["reason"] == _NEXT_LINE


def test_an_old_question_does_not_return_at_a_later_stop_of_the_same_card(owner):
    project = _project(owner)
    with _board(project) as conn:
        card = _asked(conn, project, "Cake order")
        assert kb.unblock_task(conn, card)
        assert kb.claim_task(conn, card) is not None
        assert kb.block_task(conn, card, kind="capability", reason="Please install a viewer.")
    item = _item(owner, project, card, owner_answer=True, owner_waiting=True)
    assert item["reason"] == item["question"]["text"] == _NEXT_STEP
    assert item["question"]["choices"] == _NEXT_CHOICES
    snapshot = ow.read_project_snapshot(owner, project["slug"], run_context=True, owner_waiting=True)
    assert [wait["reason"] for wait in snapshot["steward"]["decisions_needed"]] == [_NEXT_LINE]
    assert [run["receipt"]["stop_reason"] for run in snapshot["runs"]] == [_NEXT_LINE, _QUESTION]


def test_no_other_stop_shows_the_fixed_choices(owner):
    """Own words, a question with its own choices, a file, a design choice, a short stop and work that gave up."""
    project = _project(owner)
    with _board(project) as conn:
        _stopped(conn, project, "Own words")
        _asked(conn, project, "Own choices")
        _needing_a_file(conn, project, "File", kind="needs_input")
        designing, _run = _running(conn, project, "Design")
        kb._append_event(conn, designing, "design_options_declared", {"question": _FILE_QUESTION, "options": []})
        assert kb.block_task(conn, designing, reason=_FILE_QUESTION, kind="needs_input") is True
        _briefly(conn, project, "Short stop")
        _gave_up(conn, project, "Gave up")
    waits = {
        "Own words": _PLAIN, "Own choices": _QUESTION, "File": _BRIEF, "Design": _FILE_QUESTION,
        "Gave up": kb.GAVE_UP_OWNER_REASON,
    }
    snapshot = ow.read_project_snapshot(owner, project["slug"], run_context=True, owner_waiting=True)
    assert {
        task["title"]: task["owner_wait"]["reason"]
        for column in snapshot["columns"] for task in column["tasks"] if "owner_wait" in task
    } == waits
    assert {item["title"]: item["reason"] for item in snapshot["steward"]["decisions_needed"]} == waits
    # Work that gave up had one short stop before.
    assert sorted(
        (run["task_title"], run["receipt"]["stop_reason"]) for run in snapshot["runs"] if "stop_reason" in run["receipt"]
    ) == sorted([*(waits | {"Gave up": _BRIEF}).items(), ("Short stop", _BRIEF)])
    waiting = _items(owner, project, owner_waiting=True)
    assert {item["title"]: item["reason"] for item in waiting} == waits
    answering = _items(owner, project, owner_waiting=True, owner_answer=True)
    assert {item["title"]: item["reason"] for item in answering} == waits | {"Short stop": _FIXED}
    assert {item["title"]: item["question"]["choices"] for item in answering if "question" in item} == {
        "Own words": [], "Own choices": _CHOICES, "Short stop": _CONTINUE,
        "Gave up": [{"n": 1, "sentence": "Try the work again."}],
    }
    shown = json.dumps([snapshot, waiting, answering])
    assert all(choice["sentence"] not in shown for choice in _NEXT_CHOICES)


# Decisions shows the reason of a suggestion whole, or this sentence if it is missing or has more than 500 UTF-16 units.
# The tool names that limit, but its handler does not check it, and the store takes up to 4000 characters.
_SUGGESTED = "Raphael has suggested a capability change for your review."
_KEY = "sk-" + "a1b2c3d4" * 6


def _sentence(length: int, end: str = ".") -> str:
    """One sentence of exactly ``length`` characters."""
    return "The cake page needs new photos ".ljust(length - len(end), "x") + end


def _suggest(project: dict, reasons: dict[str, str | None]) -> dict[str, str]:
    """A worker makes one suggestion for each reason, ``None`` for no reason. Returns the native ids."""
    with _board(project) as conn:
        card = kb.create_task(
            conn, title="Cake order", assignee=get_active_profile_name(), project_id=project["project_id"],
        )
        assert kb.claim_task(conn, card) is not None
    made = {}
    with pytest.MonkeyPatch.context() as worker:
        worker.setenv("HERMES_KANBAN_TASK", card)
        worker.setenv("HERMES_KANBAN_BOARD", project["board"])
        for case, reason in reasons.items():
            answer = json.loads(registry.dispatch("kanban_recommend", {
                "kind": "skill", "subject_id": case, "label": "Use the cake skill",
                "evidence": {
                    "schema_version": 1, "need": "New photos", "expected_benefit": "A better page",
                    "requested_scope": dict.fromkeys(kb.RECOMMENDATION_SCOPE_FLAGS, False),
                    "risks": "Low", "cost": "None", "rollback": "Remove the skill",
                },
                **({} if reason is None else {"rationale": reason}),
            }))
            made[case] = answer["recommendation_id"]
    return made


async def _served_reasons(owner, made: dict[str, str]) -> dict[str, str]:
    """The reason of each suggestion as the Decisions route serves it."""
    cases = {
        ow._owner_decision_ref(owner, authority="recommendation", native_id=native): case
        for case, native in made.items()
    }
    return {cases[item["decision_ref"]]: item["reason"] for item in await _served() if item["decision_ref"] in cases}


@pytest.mark.asyncio
async def test_the_reason_of_a_suggestion_stays_whole_up_to_500_characters(served):
    cases = {
        "missing": (None, _SUGGESTED),
        "empty": ("", _SUGGESTED),
        "blank": (" \n\t", _SUGGESTED),
        "exactly 500": (_sentence(500), _sentence(500)),
        "500 without an end": (_sentence(500, ""), _sentence(500, "")),
        "500 umlauts": ("\u00fc" * 500, "\u00fc" * 500),
        "500 units in 250 characters": ("\U0001f382" * 250, "\U0001f382" * 250),
        "500 on one line": (f"{_sentence(300)}\n\n  {_sentence(199)}", f"{_sentence(300)} {_sentence(199)}"),
        "NUL": ("New\x00 photos", "New\x00 photos"),
    }
    made = _suggest(_project(served), {case: reason for case, (reason, _shown) in cases.items()})
    assert await _served_reasons(served, made) == {case: shown for case, (_reason, shown) in cases.items()}


@pytest.mark.asyncio
async def test_a_longer_reason_of_a_suggestion_is_replaced_whole(served):
    """No part of it is shown: a full stop inside a sentence looks like its end. The app counts UTF-16 units."""
    first, more = _sentence(300), _sentence(400)
    fits_without_its_mask = f'{_sentence(489)} TOKEN="ab"'
    assert len(fits_without_its_mask) == 500 < len(kb.redact_review_value(fits_without_its_mask))
    cases = {
        # Each holds a full stop that does not end its sentence.
        "vs.": f"{first} We compared Claude vs. Gemini {more}",
        "Dr.": f"{first} The photos are by Dr. Smith {more}",
        "Mr.": f"{first} The photos are by Mr. Smith {more}",
        "a list on one line": f"{first} 1. New photos 2. New prices 3. New texts {more}",
        "Step 8.": f"{first} Step 8. Order new photos {more}",
        "Option 7.": f"{first} Option 7. Wait for new photos {more}",
        "a German date": f"{first} Seit dem 3. Oktober fehlen Fotos {more}",
        "incl.": f"{first} It costs 40 euros incl. VAT {more}",
        # A whole sentence that fits is not shown alone either.
        "an end that fits": f"{first} {_sentence(200)}",
        "an end exactly at 500": f"{first} {_sentence(199)} {more}",
        "501 characters": _sentence(501),
        "4000 characters without an end": _sentence(4000, ""),
        "600 units in 300 characters": "\U0001f382" * 300,
        "line breaks": f"{first}\n\nNew photos.\n{more}",
        "NUL": f"{first} New\x00 photos. {more}",
        "too long with its key masked": f"{first} {_sentence(190, '')} {_KEY} is the key.",
        "too long only with its mask": fits_without_its_mask,
    }
    made = _suggest(_project(served), cases)
    assert await _served_reasons(served, made) == dict.fromkeys(cases, _SUGGESTED)


@pytest.mark.asyncio
async def test_the_tool_names_the_longest_reason_of_a_suggestion_that_decisions_shows(served):
    """A worker knows the limit only from the tool. Any other number there costs the owner the reason."""
    rationale = registry.get_schema("kanban_recommend")["parameters"]["properties"]["rationale"]
    limit = rationale["maxLength"]
    longest = _sentence(limit)
    made = _suggest(_project(served), {"longest": longest, "one more": _sentence(limit + 1)})
    assert await _served_reasons(served, made) == {"longest": longest, "one more": _SUGGESTED}
    assert str(limit) in rationale["description"].split()


@pytest.mark.asyncio
async def test_a_key_in_an_older_suggestion_is_masked_before_its_reason_is_measured(served):
    """The store masks a reason today. An older record can still hold the key and the line breaks as written."""
    first = _sentence(300)
    fits = f"{first}\n{_sentence(170, '')} {_KEY}."
    masked = kb.redact_review_value(fits).replace("\n", " ")
    assert len(masked) <= 500 < len(fits) and _KEY not in masked
    cases = {
        "fits": (fits, masked),
        "too long": (f"{first}\n{_sentence(190, '')} {_KEY} is the key. {_sentence(400)}", _SUGGESTED),
    }
    project = _project(served)
    made = _suggest(project, dict.fromkeys(cases))
    with _board(project) as conn:
        for case, (stored, _shown) in cases.items():
            _shift(conn, "UPDATE tasks SET recommendation_rationale = ? WHERE id = ?", stored, made[case])
    assert await _served_reasons(served, made) == {case: shown for case, (_stored, shown) in cases.items()}


# An answered stop that comes back waits for the owner again. Nothing but an answer to the last stop does that.

_HIDDEN = "block_loop_detected"


def _answer(owner, conn, card: str, choice: int = 1) -> str:
    return oq.accept_answer(conn, card, _current_ref(owner, conn, card), choice, None, owner=owner)


def _stop_again(conn, card: str, *, kind: str = "capability", reason: str = _PLAIN) -> tuple[str, int, str]:
    """Run the released card and stop it once more: its status, its count of repeats and its newest event."""
    run = kb.claim_task(conn, card)
    assert run is not None
    assert kb.block_task(conn, card, kind=kind, reason=reason, expected_run_id=run.current_run_id)
    task = kb.get_task(conn, card)
    newest = conn.execute("SELECT kind FROM task_events WHERE task_id = ? ORDER BY id DESC LIMIT 1", (card,))
    return task.status, task.block_recurrences, newest.fetchone()[0]


def _moved(conn, card: str, event_kind: str, to_status: str) -> bool:
    source = kb.get_task(conn, card).status
    return kb.cas_transition_task(
        conn, card, expected_status=source, expected_revision=kb.task_event_revision(conn, card),
        to_status=to_status, event_kind=event_kind, event_payload={"expected_status": source, "to_status": to_status},
    )["moved"]


def _set_on_the_board(conn, card: str, *statuses: str) -> bool:
    pytest.importorskip("multipart", reason="python-multipart is required to import plugin_api")
    from plugins.kanban.dashboard import plugin_api

    return all(plugin_api._set_status_direct(conn, card, status) for status in statuses)


def _started_from_a_plan(conn, card: str) -> bool:
    """A receipt parked the card, and its activation starts it."""
    _shift(conn, "UPDATE tasks SET status = ?, park_generation = 'receipt' WHERE id = ?", kb.PARKED_STATUS, card)
    return kb.activate_owner_work(conn, [card], generation="receipt") == [card]


def _failed_to_start(conn, card: str) -> bool:
    """The kernel gave up on the released card after a failed start."""
    assert kb.claim_task(conn, card) is not None
    kb._record_spawn_failure(conn, card, "spawn failed", failure_limit=1)
    return kb.list_events(conn, card)[-1].kind == "gave_up"


# Every way in which a stopped card goes on again without an ``owner_answer_recorded`` for its last stop.
_OTHER_WAYS_ON = {
    "a release": lambda conn, card: kb.unblock_task(conn, card),
    "a retry by the owner": lambda conn, card: kb.unblock_task(conn, card, owner_retry={
        "reason": "Please try once more.", "actor": "default", "profile": "default", "idempotency_key": "retry-1",
    }),
    "a promotion by hand": lambda conn, card: kb.promote_task(conn, card, actor="operator")[0],
    "a wait for a time": lambda conn, card: kb.schedule_task(conn, card) and kb.unblock_task(conn, card),
    "a status set on the board": lambda conn, card: _set_on_the_board(conn, card, "todo", "ready"),
    "a move by the owner": lambda conn, card: _moved(conn, card, "owner_move", "ready"),
    "a change of the plan": lambda conn, card: _moved(conn, card, "owner_project_plan_change", "ready"),
    "the start of a plan": _started_from_a_plan,
    "an archive and a restore": lambda conn, card: (
        kb.archive_task(conn, card) and _moved(conn, card, "owner_move", "ready")
    ),
    "a release after a failed start": lambda conn, card: (
        kb.unblock_task(conn, card) and _failed_to_start(conn, card) and kb.unblock_task(conn, card)
    ),
    "a sweep after a failed start": lambda conn, card: (
        kb.unblock_task(conn, card) and _failed_to_start(conn, card) and kb.recompute_ready(conn)
    ),
}
# What ends an answer that no stop used yet: a later stop of the kernel, an archive or a superseding move.
_ENDS_AN_ANSWER = {
    "a failed start": lambda conn, card: _failed_to_start(conn, card) and kb.unblock_task(conn, card),
    "an archive": lambda conn, card: kb.archive_task(conn, card) and _set_on_the_board(conn, card, "ready"),
    "a move by the owner": lambda conn, card: (
        _moved(conn, card, "owner_move", "scheduled") and _moved(conn, card, "owner_move", "ready")
    ),
    "a change of the plan": lambda conn, card: (
        _moved(conn, card, "owner_project_plan_change", "scheduled")
        and _moved(conn, card, "owner_project_plan_change", "ready")
    ),
    "the start of a plan": _started_from_a_plan,
}


@pytest.mark.parametrize("answered_before", [False, True], ids=["never answered", "an earlier stop answered"])
@pytest.mark.parametrize("way", _OTHER_WAYS_ON)
def test_a_card_that_goes_on_without_an_answer_to_its_last_stop_goes_to_triage(owner, way, answered_before):
    project = _project(owner)
    with _board(project) as conn:
        card = _stopped(conn, project, "Check the page", kind="capability")
        if answered_before:
            assert _answer(owner, conn, card) == "resumed"
            assert _stop_again(conn, card) == ("blocked", 2, "blocked")
        stops = 1 + answered_before
        assert _OTHER_WAYS_ON[way](conn, card)
        assert _stop_again(conn, card) == ("triage", stops + 1, _HIDDEN)
    assert _found(owner, card, owner_answer=True) is None


@pytest.mark.parametrize("later", _ENDS_AN_ANSWER)
def test_a_later_stop_archive_or_move_ends_an_answer_that_was_not_used_yet(owner, later):
    project = _project(owner)
    with _board(project) as conn:
        card = _stopped(conn, project, "Check the page", kind="capability")
        assert _answer(owner, conn, card) == "resumed"
        assert _ENDS_AN_ANSWER[later](conn, card)
        assert _stop_again(conn, card) == ("triage", 2, _HIDDEN)


def test_an_answer_to_a_card_that_failed_to_start_covers_its_next_stop(owner):
    project = _project(owner)
    with _board(project) as conn:
        card = _stopped(conn, project, "Check the page", kind="capability")
        assert kb.unblock_task(conn, card) and _failed_to_start(conn, card)
        stop = _item(owner, project, card, owner_answer=True)["question"]["stop_ref"]
        assert oq.accept_answer(conn, card, stop, 1, None, owner=owner) == "resumed"
        assert _stop_again(conn, card) == ("blocked", 2, "blocked")


@pytest.mark.parametrize(
    ("kind", "choice", "asks", "told"),
    [
        (
            "capability", 2, (_NEXT_STEP, _NEXT_CHOICES),
            "\n".join([_NEXT_STEP, *(f"{choice['n']}. {choice['sentence']}" for choice in _NEXT_CHOICES)]),
        ),
        ("transient", 1, (_BRIEF_TEXT, _CONTINUE), _BRIEF_TEXT),
    ],
    ids=["capability", "transient"],
)
def test_each_answered_stop_that_comes_back_is_told_in_a_new_message_with_the_same_words(
    owner, kind, choice, asks, told,
):
    """Decisions and the message of ``owner_heads_up`` ask the owner again, each stop one time."""
    get_config_path().write_text(yaml.safe_dump({
        "platforms": {"telegram": {
            "home_channel": {"platform": "telegram", "chat_id": "5550000000001", "name": "Home"},
        }},
        "gateway": {"api_server": {"owner_workspace": {"enabled": True}}},
    }), encoding="utf-8")
    sent, refs = [], []

    async def send(_chat, text, **_kwargs):
        sent.append(text)
        return SendResult(success=True)

    runner = SimpleNamespace(
        adapters={Platform.TELEGRAM: SimpleNamespace(send=send)}, _active_profile_name=lambda: "default",
    )

    def told_now() -> int:
        return asyncio.run(owner_heads_up.tick(runner))

    project = _project(owner)
    with _board(project) as conn:
        card = _stopped(conn, project, "Check the page", kind=kind)
        for count in (2, 3, None):
            assert (told_now(), told_now()) == (1, 0)
            question = _item(owner, project, card, owner_answer=True)["question"]
            assert (question["text"], question["choices"]) == asks
            refs.append(question["stop_ref"])
            if count is not None:
                assert _answer(owner, conn, card, choice) == "resumed"
                assert told_now() == 0
                assert _stop_again(conn, card, kind=kind) == ("blocked", count, "blocked")
    assert sent == [sent[0]] * 3 and told in sent[0]
    assert len(set(refs)) == 3


def test_an_answer_that_comes_too_late_for_its_stop_does_not_count(owner):
    project = _project(owner)
    with _board(project) as conn:
        card = _stopped(conn, project, "Check the page", kind="capability")
        first = _current_ref(owner, conn, card)
        assert _answer(owner, conn, card) == "resumed"
        assert _stop_again(conn, card) == ("blocked", 2, "blocked")
        before = _written(conn)
        assert oq.accept_answer(conn, card, first, 1, None, owner=owner) == "not_waiting"
        assert _written(conn) == before
        assert kb.unblock_task(conn, card)
        assert _stop_again(conn, card) == ("triage", 3, _HIDDEN)


def test_an_answer_counts_only_for_the_card_that_it_answered(owner):
    project = _project(owner)
    with _board(project) as conn:
        answered = _stopped(conn, project, "Check the page", kind="capability")
        released = _stopped(conn, project, "Check the form", kind="capability")
        assert kb.unblock_task(conn, released)
        assert _answer(owner, conn, answered) == "resumed"  # the newest event of the two cards
        assert _stop_again(conn, released) == ("triage", 2, _HIDDEN)
        assert _stop_again(conn, answered) == ("blocked", 2, "blocked")


def test_a_wait_for_a_time_after_an_answer_leaves_it_for_one_stop(owner):
    """The card did not stop in between, so the answered stop is still its last one until it stops again."""
    project = _project(owner)
    with _board(project) as conn:
        card = _stopped(conn, project, "Check the page", kind="capability")
        assert _answer(owner, conn, card) == "resumed"
        for expected in (("blocked", 2, "blocked"), ("triage", 3, _HIDDEN)):
            assert kb.schedule_task(conn, card) and kb.unblock_task(conn, card)
            assert _stop_again(conn, card) == expected


def test_the_order_of_a_stop_and_its_answer_comes_from_their_ids_and_not_from_the_clock(owner):
    project = _project(owner)
    moved_clock = "UPDATE task_events SET created_at = created_at + ? WHERE task_id = ? AND kind = ?"
    with _board(project) as conn:
        card = _stopped(conn, project, "Check the page", kind="capability")
        assert _answer(owner, conn, card) == "resumed"
        _shift(conn, moved_clock, -_LATER, card, oq.ANSWERED_EVENT)
        assert _stop_again(conn, card) == ("blocked", 2, "blocked")
        assert kb.unblock_task(conn, card)
        _shift(conn, moved_clock, 3 * _LATER, card, oq.ANSWERED_EVENT)
        assert _stop_again(conn, card) == ("triage", 3, _HIDDEN)


@pytest.mark.parametrize("gone", ["", " AND kind = 'blocked'"], ids=["every event", "the stop that was answered"])
def test_an_answered_card_whose_history_is_gone_goes_to_triage(owner, gone):
    project = _project(owner)
    with _board(project) as conn:
        card = _stopped(conn, project, "Check the page", kind="capability")
        assert _answer(owner, conn, card) == "resumed"
        _shift(conn, f"DELETE FROM task_events WHERE task_id = ?{gone}", card)
        assert _stop_again(conn, card) == ("triage", 2, _HIDDEN)


_FAULTS = {
    "the read of the history": lambda conn: conn.set_authorizer(
        lambda action, table, *_rest: sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_READ and table == "task_events" else sqlite3.SQLITE_OK
    ),
    "the read of the receipts": lambda conn: conn.set_authorizer(
        lambda action, _none, function, *_rest: sqlite3.SQLITE_DENY
        if (action, function) == (sqlite3.SQLITE_FUNCTION, "json_valid") else sqlite3.SQLITE_OK
    ),
    "the write of the stop": lambda conn: conn.execute(
        "CREATE TEMP TRIGGER stop_fails BEFORE INSERT ON main.task_events WHEN NEW.kind = 'blocked' "
        "BEGIN SELECT RAISE(ABORT, 'disk fault'); END"
    ),
}


@pytest.mark.parametrize("fault", _FAULTS)
def test_a_stop_that_cannot_be_recorded_changes_nothing_and_does_not_use_up_the_answer(owner, fault):
    project = _project(owner)
    with _board(project) as conn:
        card = _stopped(conn, project, "Check the page", kind="capability")
        assert _answer(owner, conn, card) == "resumed"
        run = kb.claim_task(conn, card)
        stop = {"kind": "capability", "reason": _PLAIN, "expected_run_id": run.current_run_id}
        before = _written(conn)
        _FAULTS[fault](conn)
        with pytest.raises(sqlite3.DatabaseError):
            kb.block_task(conn, card, **stop)
        conn.set_authorizer(None)
        conn.execute("DROP TRIGGER IF EXISTS stop_fails")
        task = kb.get_task(conn, card)
        assert (task.status, task.block_recurrences, task.current_run_id) == ("running", 1, run.current_run_id)
        assert _written(conn) == before
        assert kb.block_task(conn, card, **stop)
        task = kb.get_task(conn, card)
        assert (task.status, task.block_recurrences) == ("blocked", 2)


def test_a_repeat_in_any_script_asks_the_same_question(owner):
    reason = "Die Prüfung geht nicht: 東京 \x00 🚧."
    project = _project(owner)
    with _board(project) as conn:
        card = _stopped(conn, project, "Check the page", kind="capability")
        assert _answer(owner, conn, card) == "resumed"
        assert _stop_again(conn, card, reason=reason) == ("blocked", 2, "blocked")
        assert kb.list_events(conn, card)[-1].payload["reason"] == reason
    question = _item(owner, project, card, owner_answer=True)["question"]
    assert (question["text"], question["choices"]) == (_NEXT_STEP, _NEXT_CHOICES)


def test_a_card_that_the_previous_version_hid_gets_no_new_try_from_its_old_answer(owner):
    """That version sent the stop after an answer to triage. The stop is newer than the answer, so it ended it."""
    project = _project(owner)
    with _board(project) as conn:
        card = _stopped(conn, project, "Check the page", kind="capability")
        assert _answer(owner, conn, card) == "resumed"
        _stop_again(conn, card)
        _shift(conn, "UPDATE tasks SET status = 'triage' WHERE id = ?", card)
        _shift(
            conn, "UPDATE task_events SET kind = ? WHERE id = (SELECT MAX(id) FROM task_events WHERE task_id = ?)",
            _HIDDEN, card,
        )
        assert kb.specify_triage_task(conn, card, author="operator")
        assert _stop_again(conn, card) == ("triage", 3, _HIDDEN)


# A card that is archived takes its open review follow-up along. That archive ends the answers on the follow-up too.


def _followup(conn, project: dict, title: str = "Check the page") -> tuple[str, str]:
    """A card that its review sent back, and the follow-up the kernel recorded for it: unlinked, started and stopped."""
    from tests.hermes_cli.test_kanban_review_followup_resolution import _park_for_review, _vouched_followups

    card, _run = _running(conn, project, title)
    review = _park_for_review(conn, card)
    assert kb.request_changes(conn, card, reason="Fix the boundary.", expected_run_id=review) == (True, _WORKER)
    [followup] = _vouched_followups(conn, card)
    assert kb.unlink_tasks(conn, card, followup) and _set_on_the_board(conn, followup, "ready")
    assert _stop_again(conn, followup) == ("blocked", 1, "blocked")
    return card, followup


def _answered_followup(owner, conn, project: dict, title: str = "Check the page") -> tuple[str, str]:
    """The owner answered the stop of the follow-up on Decisions, and the follow-up waits for a time."""
    card, followup = _followup(conn, project, title)
    stop = _item(owner, project, followup, owner_answer=True)["question"]["stop_ref"]
    assert oq.accept_answer(conn, followup, stop, 1, None, owner=owner) == "resumed"
    assert kb.schedule_task(conn, followup)
    return card, followup


def _archived_with(conn, card: str, followup: str) -> bool:
    return kb.archive_task(conn, card) and kb.get_task(conn, followup).status == "archived"


def _archived_by_an_earlier_version(conn, card: str, followup: str) -> bool:
    """The same archive as an earlier version stored it: its only trace is the receipt on the main card."""
    newest = kb.list_events(conn, followup)[-1].id
    archived = _archived_with(conn, card, followup)
    _shift(conn, "DELETE FROM task_events WHERE task_id = ? AND id > ?", followup, newest)
    return archived


_ARCHIVES = {"this version": _archived_with, "an earlier version": _archived_by_an_earlier_version}


def _asks(owner, project: dict, card: str) -> tuple[dict | None, list[str]]:
    """The question of the card on Decisions, and each line that waits for the owner on the page of its Project."""
    item = _found(owner, card, owner_answer=True)
    waits = ow.read_project_snapshot(owner, project["slug"], owner_waiting=True)["steward"]["decisions_needed"]
    return item and item["question"], [wait["reason"] for wait in waits]


# What happens to the main card, whose record names the follow-up, while the follow-up goes back to work.
_BACK_TO_WORK = {
    "the main card stays": lambda conn, _card, followup: _set_on_the_board(conn, followup, "ready"),
    "the main card is deleted": lambda conn, card, followup: (
        kb.delete_archived_task(conn, card) and _set_on_the_board(conn, followup, "ready")
    ),
    "the history of the main card is cleaned up": lambda conn, _card, followup: (
        _set_on_the_board(conn, followup, "ready") and kb.gc_events(conn, older_than_seconds=-_LATER)
    ),
}


@pytest.mark.parametrize("back", _BACK_TO_WORK)
def test_the_archive_of_the_main_card_ends_the_answer_of_its_followup(owner, back):
    project = _project(owner)
    with _board(project) as conn:
        card, followup = _answered_followup(owner, conn, project)
        assert _archived_with(conn, card, followup)
        assert _BACK_TO_WORK[back](conn, card, followup)
        assert kb.claim_task(conn, followup) is not None
        with pytest.MonkeyPatch.context() as worker:
            worker.setenv("HERMES_KANBAN_TASK", followup)
            worker.setenv("HERMES_KANBAN_BOARD", project["board"])
            stop = json.loads(registry.dispatch("kanban_block", {"kind": "capability", "reason": _PLAIN}))
        newest = kb.list_events(conn, followup)[-1].kind
        assert (stop["status"], kb.get_task(conn, followup).block_recurrences, newest) == ("triage", 2, _HIDDEN)
    assert _asks(owner, project, followup) == (None, [])


@pytest.mark.parametrize("other", [False, True], ids=["no archive", "the archive of another main card"])
def test_the_answer_of_a_followup_counts_for_one_stop_while_its_main_card_is_not_archived(owner, other):
    project = _project(owner)
    with _board(project) as conn:
        _card, followup = _answered_followup(owner, conn, project)
        if other:
            assert _archived_with(conn, *_answered_followup(owner, conn, project, "Check the form"))
        assert _set_on_the_board(conn, followup, "todo", "ready")
        assert _stop_again(conn, followup) == ("blocked", 2, "blocked")
    question, waits = _asks(owner, project, followup)
    assert (question["text"], question["choices"], waits) == (_NEXT_STEP, _NEXT_CHOICES, [_NEXT_LINE])


@pytest.mark.parametrize("other", [False, True], ids=["alone", "another main card is archived later"])
@pytest.mark.parametrize("version", _ARCHIVES)
def test_an_answer_after_the_archive_of_the_main_card_counts_for_the_stop_that_it_answers(owner, version, other):
    project = _project(owner)
    with _board(project) as conn:
        card, followup = _answered_followup(owner, conn, project)
        assert _ARCHIVES[version](conn, card, followup) and _set_on_the_board(conn, followup, "ready")
        assert _failed_to_start(conn, followup)
        stop = _item(owner, project, followup, owner_answer=True)["question"]["stop_ref"]
        assert oq.accept_answer(conn, followup, stop, 1, None, owner=owner) == "resumed"
        if other:
            assert _ARCHIVES[version](conn, *_answered_followup(owner, conn, project, "Check the form"))
        assert _stop_again(conn, followup) == ("blocked", 2, "blocked")
    question, waits = _asks(owner, project, followup)
    assert (question["text"], question["choices"], waits) == (_NEXT_STEP, _NEXT_CHOICES, [_NEXT_LINE])


@pytest.mark.parametrize(
    ("answered", "gone", "kinds"),
    [
        (True, None, ["owner_answer_expired"]),
        (False, None, []),
        (True, "DELETE FROM task_events WHERE task_id = ?", []),
    ],
    ids=["answered", "never answered", "its history is gone"],
)
def test_the_archive_leaves_one_receipt_and_marks_only_a_followup_with_an_answer(owner, answered, gone, kinds):
    """The receipt of the main card stays the newest record, so nothing on the follow-up looks later than its end."""
    project = _project(owner)
    with _board(project) as conn:
        card, followup = _answered_followup(owner, conn, project) if answered else _followup(conn, project)
        if gone:
            _shift(conn, gone, followup)
        before = conn.execute("SELECT MAX(id) FROM task_events").fetchone()[0]
        assert _archived_with(conn, card, followup)
        written = conn.execute("SELECT task_id, kind, payload FROM task_events WHERE id > ? ORDER BY id", (before,))
        assert [tuple(row) for row in written] == [
            (card, "archived", None),
            *((followup, kind, None) for kind in kinds),
            (card, "review_followup_archived", json.dumps({"followup_task_id": followup})),
        ]


def test_a_card_whose_followup_was_deleted_is_archived_alone(owner):
    project = _project(owner)
    with _board(project) as conn:
        card, followup = _answered_followup(owner, conn, project)
        assert kb.delete_task(conn, followup)
        events, comments = _written(conn)
        assert kb.archive_task(conn, card)
        assert _written(conn) == (events + 1, comments)
        assert kb.list_events(conn, card)[-1].kind == "archived"


def _history_unreadable_from_the_archive_of(conn, followup: str) -> None:
    """The archive reads the history once before it: which follow-ups the main card recorded."""
    archived = []
    conn.create_function("followup_is_archived", 0, lambda: archived.append(followup))
    conn.execute(
        "CREATE TEMP TRIGGER archive_fails AFTER UPDATE OF status ON main.tasks "
        f"WHEN NEW.id = '{followup}' BEGIN SELECT followup_is_archived(); END"
    )
    conn.set_authorizer(
        lambda action, table, *_rest: sqlite3.SQLITE_DENY
        if archived and action == sqlite3.SQLITE_READ and table == "task_events" else sqlite3.SQLITE_OK
    )


def _event_unwritable(conn, card: str, kind: str) -> None:
    conn.execute(
        "CREATE TEMP TRIGGER archive_fails BEFORE INSERT ON main.task_events "
        f"WHEN NEW.task_id = '{card}' AND NEW.kind = '{kind}' BEGIN SELECT RAISE(ABORT, 'disk fault'); END"
    )


_ARCHIVE_FAULTS = {
    "the read of the answer": lambda conn, _card, followup: _history_unreadable_from_the_archive_of(conn, followup),
    "the end of the answer": lambda conn, _card, followup: _event_unwritable(conn, followup, "owner_answer_expired"),
    "the receipt": lambda conn, card, _followup: _event_unwritable(conn, card, "review_followup_archived"),
}


@pytest.mark.parametrize("fault", _ARCHIVE_FAULTS)
def test_an_archive_that_cannot_end_the_answer_of_the_followup_changes_neither_card(owner, fault):
    project = _project(owner)
    with _board(project) as conn:
        card, followup = _answered_followup(owner, conn, project)

        def state() -> tuple:
            return [tuple(row) for row in conn.execute("SELECT * FROM tasks ORDER BY id")], _written(conn)

        before = state()
        _ARCHIVE_FAULTS[fault](conn, card, followup)
        with pytest.raises(sqlite3.DatabaseError):
            kb.archive_task(conn, card)
        conn.set_authorizer(None)
        conn.execute("DROP TRIGGER archive_fails")
        assert state() == before
        assert _archived_with(conn, card, followup)


@pytest.mark.parametrize("clock", [0, -_LATER], ids=["the clock went on", "the clock was set back"])
def test_a_followup_that_an_earlier_version_archived_gets_no_new_try_from_its_old_answer(owner, clock):
    """Only the receipt on the main card tells of that archive. It is newer than the answer, so it ended it."""
    project = _project(owner)
    with _board(project) as conn:
        card, followup = _answered_followup(owner, conn, project)
        assert _archived_by_an_earlier_version(conn, card, followup)
        moved_clock = "UPDATE task_events SET created_at = created_at + ? WHERE kind = 'review_followup_archived'"
        _shift(conn, moved_clock, clock)
        assert _set_on_the_board(conn, followup, "ready")
        assert _stop_again(conn, followup) == ("triage", 2, _HIDDEN)
    assert _asks(owner, project, followup) == (None, [])


# Payloads of a receipt that is broken or names something else than the card.
_OTHER_RECEIPTS = {
    "no payload": lambda _card: None,
    "empty text": lambda _card: "",
    "no JSON": lambda card: f"closed {card}",
    "cut off": lambda card: json.dumps({"followup_task_id": card})[:-1],
    "bytes": lambda card: b"\xff\x00" + card.encode(),
    "an empty payload": lambda _card: "{}",
    "no followup_task_id": lambda card: json.dumps({"task_id": card}),
    "a list": lambda card: json.dumps([card]),
    "the bare name": lambda card: json.dumps(card),
    "null": lambda _card: json.dumps({"followup_task_id": None}),
    "zero": lambda _card: json.dumps({"followup_task_id": 0}),
    "a negative number": lambda _card: json.dumps({"followup_task_id": -1}),
    "a truth value": lambda _card: json.dumps({"followup_task_id": True}),
    "a list of names": lambda card: json.dumps({"followup_task_id": [card]}),
    "an object": lambda card: json.dumps({"followup_task_id": {"id": card}}),
    "an empty name": lambda _card: json.dumps({"followup_task_id": ""}),
    "a longer name in another script": lambda card: json.dumps({"followup_task_id": f"{card}東京"}, ensure_ascii=False),
    "a longer name after a NUL": lambda card: json.dumps({"followup_task_id": f"{card}\x00t"}),
    "a longer name after a raw NUL": lambda card: '{"followup_task_id": "' + card + '\x00t"}',
}


@pytest.mark.parametrize("receipt", _OTHER_RECEIPTS)
def test_a_receipt_that_does_not_name_the_card_ends_no_answer_and_makes_no_stop_fail(owner, receipt):
    project = _project(owner)
    with _board(project) as conn:
        card, followup = _answered_followup(owner, conn, project)
        _shift(
            conn,
            "INSERT INTO task_events (task_id, kind, payload, created_at) "
            "SELECT ?, 'review_followup_archived', ?, MAX(created_at) FROM task_events",
            card, _OTHER_RECEIPTS[receipt](followup),
        )
        assert kb.unblock_task(conn, followup)
        assert _stop_again(conn, followup) == ("blocked", 2, "blocked")


def test_receipts_that_cannot_be_read_do_not_touch_a_repeat_without_an_answer(owner):
    project = _project(owner)
    with _board(project) as conn:
        card = _stopped(conn, project, "Check the page", kind="capability")
        assert kb.unblock_task(conn, card)
        run = kb.claim_task(conn, card)
        _FAULTS["the read of the receipts"](conn)
        assert kb.block_task(conn, card, kind="capability", reason=_PLAIN, expected_run_id=run.current_run_id)
        conn.set_authorizer(None)
        task = kb.get_task(conn, card)
        assert (task.status, task.block_recurrences) == ("triage", 2)


# A chat that follows a card hears of it until the card itself is archived.

_CHAT = "chat-1"


def _sent_by_the_gateway() -> list[str]:
    """One run of the watcher in the gateway, with an adapter that records what it sends."""
    from tests.gateway.test_kanban_notifier import RecordingAdapter, _make_runner, _run_one_notifier_tick

    adapter = RecordingAdapter()
    with pytest.MonkeyPatch.context() as patch:
        asyncio.run(_run_one_notifier_tick(patch, _make_runner(adapter)))
    return [sent["text"] for sent in adapter.sent]


def _shown_in_the_terminal() -> list[str]:
    from tui_gateway.server import _collect_kanban_notifications

    return _collect_kanban_notifications({"session_key": _CHAT})


# Each reader that tells a chat about a card: the platform of the chat, one run, and what it tells of a follow-up that
# goes back to work and stops again. The terminal tells nothing of the hidden state.
_POLLERS = {
    "the gateway watcher": ("telegram", _sent_by_the_gateway, ["→ ready", "routed to TRIAGE"]),
    "the terminal session poller": ("tui", _shown_in_the_terminal, ["→ ready"]),
}


@pytest.mark.parametrize("poller", _POLLERS)
def test_the_chat_of_an_answered_followup_stays_when_its_main_card_is_archived(owner, poller):
    """That archive ends the answer and not the chat, because the follow-up can still go back to work."""
    platform, poll, told = _POLLERS[poller]
    project = _project(owner)
    with _board(project) as conn:
        card, followup = _answered_followup(owner, conn, project)
        kb.add_notify_sub(conn, task_id=followup, platform=platform, chat_id=_CHAT)
        assert poll() == []
        assert _archived_with(conn, card, followup)
        assert poll() == [] and len(kb.list_notify_subs(conn, task_id=followup)) == 1
        assert _set_on_the_board(conn, followup, "ready")
        assert _stop_again(conn, followup) == ("triage", 2, _HIDDEN)
        updates = poll()
        assert len(updates) == len(told)
        assert all(followup in update and state in update for update, state in zip(updates, told))
        assert len(kb.list_notify_subs(conn, task_id=followup)) == 1
    assert _asks(owner, project, followup) == (None, [])


@pytest.mark.parametrize("poller", _POLLERS)
def test_a_direct_archive_of_an_answered_followup_ends_its_chat(owner, poller):
    platform, poll, _told = _POLLERS[poller]
    project = _project(owner)
    with _board(project) as conn:
        _card, followup = _answered_followup(owner, conn, project)
        kb.add_notify_sub(conn, task_id=followup, platform=platform, chat_id=_CHAT)
        assert poll() == [] and len(kb.list_notify_subs(conn, task_id=followup)) == 1
        assert kb.archive_task(conn, followup)
        assert poll() == [] and kb.list_notify_subs(conn, task_id=followup) == []
