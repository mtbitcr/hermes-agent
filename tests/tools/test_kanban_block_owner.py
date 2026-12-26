"""A worker that can ask the owner must use the question tool on its card."""

import pytest

from agent.delegation_context import delegated_child_context, non_dispatcher_owned_context
from tests.tools.test_kanban_ask_owner import (
    ASK,
    TOOL,
    _dispatch,
    _every_row,
    _kanban_worker_schema_names,
    worker,  # noqa: F401
)


def test_worker_must_ask_one_question_without_changing_the_card(worker, monkeypatch):
    assert {"kanban_block", TOOL} <= _kanban_worker_schema_names(monkeypatch)
    before = _every_row(worker.stores)
    result = _dispatch("kanban_block", {"kind": "needs_input", "reason": "Which cake?"})
    assert result["error"] == (
        "The owner reads this and is not a programmer. Ask one question with kanban_ask_owner: "
        "plain words, and two to four choices when you can. If you lack a tool, a folder, an "
        "account or a machine, use the kind capability; the owner is then asked how to go on."
    )
    assert _every_row(worker.stores) == before
    assert _dispatch(TOOL, ASK)["block_kind"] == "needs_input"


def test_every_list_that_offers_the_stop_offers_the_question_tool_too():
    """The refusal names the question tool, so a worker that can be refused must hold it."""
    from agent.transports.hermes_tools_mcp_server import EXPOSED_TOOLS
    from toolsets import TOOLSETS, _HERMES_CORE_TOOLS

    lists = {name: toolset["tools"] for name, toolset in TOOLSETS.items()}
    lists.update({"core list": _HERMES_CORE_TOOLS, "codex endpoint": EXPOSED_TOOLS})
    offers = {name: TOOL in tools for name, tools in lists.items() if "kanban_block" in tools}
    assert {"kanban", "core list", "codex endpoint"} <= offers.keys()
    assert all(offers.values()), offers


@pytest.mark.parametrize("target", ["sibling", "foreign", "default_card"])
def test_another_card_is_refused_as_before_and_nothing_is_written(worker, target):
    """The question tool asks about the worker's own card, so it is no way out for another one."""
    before = _every_row(worker.stores)
    result = _dispatch("kanban_block", {
        "task_id": getattr(worker, target).id, "kind": "needs_input", "reason": "Which cake?",
    })
    assert "refusing to mutate" in result["error"] and TOOL not in result["error"]
    assert _every_row(worker.stores) == before


def test_a_delegated_child_is_refused_as_before_and_nothing_is_written(worker):
    before = _every_row(worker.stores)
    with delegated_child_context():
        result = _dispatch("kanban_block", {"kind": "needs_input", "reason": "Which cake?"})
    assert "error" in result and TOOL not in result["error"]
    assert _every_row(worker.stores) == before


def test_non_worker_can_still_block_for_input(worker):
    with non_dispatcher_owned_context():
        result = _dispatch("kanban_block", {
            "task_id": worker.mine.id, "kind": "needs_input", "reason": "Which cake?",
        })
    assert (result["status"], result["block_kind"]) == ("blocked", "needs_input")


def test_worker_can_still_report_a_missing_tool(worker):
    result = _dispatch("kanban_block", {"kind": "capability", "reason": "No picture viewer."})
    assert (result["status"], result["block_kind"]) == ("blocked", "capability")


def test_a_goal_card_is_sent_to_the_way_that_its_own_gate_names(worker, monkeypatch):
    """The goal gate refuses capability. A refusal that names it would send the worker around in a circle."""
    from hermes_cli import kanban_db as kb

    with kb.connect_closing(board="own-board") as conn, kb.write_txn(conn):
        conn.execute("UPDATE tasks SET goal_mode = 1 WHERE id = ?", (worker.mine.id,))
    monkeypatch.setenv("HERMES_KANBAN_GOAL_MODE", "1")
    before = _every_row(worker.stores)
    gate = _dispatch("kanban_block", {"kind": "capability", "reason": "No picture viewer."})["error"]
    refusal = _dispatch("kanban_block", {"kind": "needs_input", "reason": "Which cake?"})["error"]
    assert "call kanban_complete" in gate and "call kanban_complete" in refusal
    assert "capability" not in refusal
    assert refusal == (
        "The owner reads this and is not a programmer. Ask one question with kanban_ask_owner: "
        "plain words, and two to four choices when you can. If you lack a tool, a folder, an "
        "account or a machine, call kanban_complete and say what is missing; the completion judge decides."
    )
    assert _every_row(worker.stores) == before
    assert _dispatch(TOOL, ASK)["block_kind"] == "needs_input"


@pytest.mark.parametrize("run", [None, "", "one"])
def test_a_worker_without_a_run_cannot_declare_a_question_and_can_still_block(worker, monkeypatch, run):
    if run is None:
        monkeypatch.delenv("HERMES_KANBAN_RUN_ID")
    else:
        monkeypatch.setenv("HERMES_KANBAN_RUN_ID", run)
    assert "error" in _dispatch(TOOL, ASK)
    result = _dispatch("kanban_block", {"kind": "needs_input", "reason": "Which cake?"})
    assert (result["status"], result["block_kind"]) == ("blocked", "needs_input")


@pytest.mark.parametrize("run", ["0", "-1"])
def test_a_run_number_that_no_run_can_have_keeps_the_old_check(worker, monkeypatch, run):
    """The question tool cannot help this caller either, so it still gets the answer of the plain stop."""
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", run)
    before = _every_row(worker.stores)
    assert "error" in _dispatch(TOOL, ASK)
    result = _dispatch("kanban_block", {"kind": "needs_input", "reason": "Which cake?"})
    assert result["error"].startswith(f"could not block {worker.mine.id}")
    assert _every_row(worker.stores) == before
