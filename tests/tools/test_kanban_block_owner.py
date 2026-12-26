"""A worker that can ask the owner must use the question tool on its card, and a refused call does not end its work."""

import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from agent.delegation_context import delegated_child_context, non_dispatcher_owned_context
from agent.kanban_stop import build_kanban_stop_nudge, session_called_kanban_terminal
from tests.tools.test_kanban_ask_owner import (
    ASK,
    CALLERS,
    TOOL,
    _dispatch,
    _every_row,
    _kanban_worker_schema_names,
    caller,  # noqa: F401
    worker,  # noqa: F401
)
from tools.kanban_tools import _ok
from tools.registry import tool_error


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


# ---------------------------------------------------------------------------
# A refused call does not end the work: the turn reminder and the exit evidence
# ---------------------------------------------------------------------------

BLOCK, COMPLETE = "kanban_block", "kanban_complete"
REFUSED = tool_error("Ask one question with the question tool.")
ACCEPTED = _ok(task_id="t_abc", status="blocked")
NOTICE = "\n\n[Tool loop warning: repeated_exact_failure_warning; count=2; the same call failed again]"
HINT = "\n\n[Subdirectory context discovered: tests/AGENTS.md]\nKeep the tests small."
# What the executor writes in the place of a result.
NEVER_RAN = (
    "Error executing tool 'x': timed out after 30s",
    "Error: Invalid JSON arguments. Expecting value.",
    "[Tool execution cancelled - x was skipped due to user interrupt]",
    "[Tool execution skipped - x was not started]",
    "Skipped: other tool call in this response had invalid JSON.",
)
# Results in neither form of the board tools.
ODD = {
    "empty": "", "null": None, "a plain text": "done", "a list": [{"type": "text", "text": REFUSED}],
    "broken JSON": REFUSED[:-1], "a JSON list": '["error"]', "a JSON text": '"error"', "a JSON zero": "0",
}


def _asks(*calls):
    """One assistant row. A call is ``(tool, id)``, or ``(tool, call_id, id)`` as Codex sends it."""
    return {"role": "assistant", "content": "", "tool_calls": [
        {"type": "function", "id": ids[-1], **({"call_id": ids[0]} if len(ids) == 2 else {}),
         "function": {"name": tool, "arguments": "{}"}}
        for tool, *ids in calls
    ]}


def _answers(content, call_id=None, name=None):
    return {"role": "tool", "content": content, "tool_call_id": call_id, "name": name}


def _one(tool, *results):
    """One batch with one call, always with the same id, and its result when there is one."""
    return [_asks((tool, "c1")), *(_answers(content, "c1", tool) for content in results)]


def _conversations():
    """``(what happened, the rows, the work ended for the reminder, evidence for the dispatcher)``."""
    for tool in (COMPLETE, BLOCK):
        yield f"{tool} refused", _one(tool, REFUSED), False, False
        yield f"{tool} refused, with a notice behind it", _one(tool, REFUSED + NOTICE), False, False
        yield f"{tool} refused in many letters", _one(tool, tool_error("Gâteau \x00 蛋糕?")), False, False
        yield f"{tool} accepted", _one(tool, ACCEPTED), True, True
        yield f"{tool} unanswered", _one(tool), True, True
        for kind, content in ODD.items():
            yield f"{tool} answered with {kind}", _one(tool, content), True, True
        for text in NEVER_RAN:
            yield f"{tool} answered with {text[:24]}", _one(tool, text), False, True

    # The tools that count only when they are accepted.
    yield "question accepted", _one(TOOL, ACCEPTED), True, True
    yield "question accepted, with a hint behind it", _one(TOOL, ACCEPTED + HINT), True, True
    yield "question unanswered", _one(TOOL), False, False
    for kind, content in {"a refusal": REFUSED, **ODD}.items():
        yield f"question answered with {kind}", _one(TOOL, content), False, False
    for text in NEVER_RAN:
        yield f"question answered with {text[:24]}", _one(TOOL, text), False, False
    yield "design options accepted", _one("kanban_offer_design_options", ACCEPTED), True, False
    yield "design options refused", _one("kanban_offer_design_options", REFUSED), False, False
    yield "design options unanswered", _one("kanban_offer_design_options"), False, False
    yield "review request accepted", _one("kanban_request_review", ACCEPTED), True, True
    yield "review request refused", _one("kanban_request_review", REFUSED), False, False
    yield "review request unanswered", _one("kanban_request_review"), False, True

    # More than one call. The id is the same in each batch.
    yield "refused, then accepted", [*_one(COMPLETE, REFUSED), *_one(COMPLETE, ACCEPTED)], True, True
    yield "accepted, then refused", [*_one(COMPLETE, ACCEPTED), *_one(COMPLETE, REFUSED)], True, True
    yield "refused, then unanswered", [*_one(BLOCK, REFUSED), *_one(BLOCK)], True, True
    yield "unanswered, then refused", [*_one(BLOCK), *_one(BLOCK, REFUSED)], True, True
    yield "stop refused, then question accepted", [*_one(BLOCK, REFUSED), *_one(TOOL, ACCEPTED)], True, True
    yield "stop refused, then question refused", [*_one(BLOCK, REFUSED), *_one(TOOL, REFUSED)], False, False
    yield "stop refused, then question unanswered", [*_one(BLOCK, REFUSED), *_one(TOOL)], False, False

    # Which result belongs to which call. The rows have no name, so only the pairing can tell.
    show, stop = _asks(("kanban_show", "c1")), _asks((BLOCK, "c1"))
    refused, accepted = _answers(REFUSED, "c1"), _answers(ACCEPTED, "c1")
    yield "the id comes back in a later batch", [stop, refused, show, accepted], False, False
    yield "the id was used in an earlier batch", [show, accepted, stop, refused], False, False
    yield "a stop unanswered, its id comes back with a refusal", [stop, show, refused], True, True
    yield "a question unanswered, its id comes back with a success", [_asks((TOOL, "c1")), show, accepted], False, False
    both = _asks(("kanban_show", "c1"), (BLOCK, "c2"))
    yield "results in the other order", [both, _answers(REFUSED, "c2"), accepted], False, False
    yield "results with neither a name nor an id", [both, _answers(ACCEPTED), _answers(REFUSED)], False, False
    yield "results with no id, in the other order", [
        both, _answers(REFUSED, None, BLOCK), _answers(ACCEPTED, None, "kanban_show"),
    ], False, False
    yield "one id for two calls of a batch", [
        _asks(("kanban_show", "c1"), (BLOCK, "c1")), _answers(REFUSED, "c1", BLOCK), _answers(ACCEPTED, "c1", "kanban_show"),
    ], False, False
    yield "a result with an id that no call has", [stop, _answers(REFUSED, "other", BLOCK)], False, False
    for result_id in ("call_2", "fc_2", "call_2|fc_2"):
        other = ("kanban_show", "call_1", "fc_1")
        yield f"Codex stop refused, result {result_id}", [
            _asks(other, (BLOCK, "call_2", "fc_2")), _answers(REFUSED, result_id), _answers(ACCEPTED, "call_1"),
        ], False, False
        yield f"Codex question accepted, result {result_id}", [
            _asks(other, (TOOL, "call_2", "fc_2")), _answers(ACCEPTED, result_id), _answers(REFUSED, "call_1"),
        ], True, True
    # The dispatcher reads the newest 200 rows, so the first rows can be results without their call.
    yield "a refused result without its call", [_answers(REFUSED, "c1", BLOCK)], False, False
    yield "an accepted result without its call", [_answers(ACCEPTED, "c1", TOOL)], True, True


CONVERSATIONS = list(_conversations())
READINGS = [pytest.param(*case[1:], id=case[0]) for case in CONVERSATIONS]


@pytest.mark.parametrize("rows, ended, _evidence", READINGS)
def test_the_reminder_stays_away_only_when_a_call_ended_the_work(monkeypatch, rows, ended, _evidence):
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_abc")
    monkeypatch.delenv("HERMES_KANBAN_STOP_NUDGE", raising=False)
    prompt = {"role": "user", "content": "work kanban task t_abc"}
    assert session_called_kanban_terminal([prompt, *rows]) is ended
    assert (build_kanban_stop_nudge(messages=[prompt, *rows], attempts=1) is None) is ended
    assert build_kanban_stop_nudge(messages=[prompt, *rows], attempts=2) is None


@pytest.fixture(scope="module")
def stores(tmp_path_factory):
    """One board store and one session store for all cases: to build them for each case takes seconds."""
    from hermes_cli import kanban_db as kb
    from hermes_state import SessionDB

    home = tmp_path_factory.mktemp("stores")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("HERMES_HOME", str(home))
        kb.init_db(home / "kanban.db")
        db = SessionDB(db_path=home / "state.db")
    with kb.connect_closing(home / "kanban.db") as conn:
        yield SimpleNamespace(home=home, conn=conn, db=db)
    db.close()


def _evidence(stores, monkeypatch, rows):
    """What the dispatcher finds for a new running card whose worker left ``rows`` in its session store."""
    from hermes_cli import kanban_db as kb

    monkeypatch.setattr("hermes_cli.profiles.get_profile_dir", lambda _profile: stores.home)
    conn = stores.conn
    card = kb.claim_task(conn, kb.create_task(conn, title="home page build", assignee="builder"))
    stores.db.create_session(card.id, source="kanban", model="m")
    for row in rows:
        stores.db.append_message(
            card.id, row["role"], content=row["content"], tool_calls=row.get("tool_calls"),
            tool_call_id=row.get("tool_call_id"), tool_name=row.get("name"),
        )
    with kb.write_txn(conn):
        kb._link_run_session(conn, card.current_run_id, card.id)
    return kb._unreported_completion_evidence(conn, card.id)["evidence"]


@pytest.mark.parametrize("rows, _ended, evidence", READINGS)
def test_the_dispatcher_sees_evidence_only_in_a_call_that_may_have_ended_the_work(
        stores, monkeypatch, rows, _ended, evidence):
    assert _evidence(stores, monkeypatch, rows) == ("session_terminal_intent" if evidence else "none")


def test_a_session_read_that_raises_is_no_evidence(stores, monkeypatch):
    assert _evidence(stores, monkeypatch, _one(BLOCK, ACCEPTED)) == "session_terminal_intent"

    def broken(*_args, **_kwargs):
        raise OSError("the store went away")

    monkeypatch.setattr("hermes_state.SessionDB.get_messages", broken)
    assert _evidence(stores, monkeypatch, _one(BLOCK, ACCEPTED)) == "none"


@pytest.mark.parametrize("caller", CALLERS, indirect=True)
def test_the_reminder_names_the_question_tool_to_the_callers_that_have_it(worker, caller, monkeypatch):
    has_it = TOOL in _kanban_worker_schema_names(monkeypatch)
    text = build_kanban_stop_nudge(messages=[{"role": "user", "content": "work"}, *_one(BLOCK, REFUSED)])
    if caller == "no card":
        assert text is None
        return
    assert text is not None and (TOOL in text) is has_it
    assert BLOCK in text and COMPLETE in text
    if not has_it:
        assert text == build_kanban_stop_nudge(messages=[])


# ---------------------------------------------------------------------------
# The scenario of the finding, with the real turn loop, tools, board and session store
# ---------------------------------------------------------------------------

STOP = (BLOCK, {"kind": "needs_input", "reason": "Which page first, the home page or the shop page?"})


def _work(worker, monkeypatch, *script):
    """One turn of a real worker agent. Only the model is scripted: a step is a call or a closing text."""
    import run_agent
    from hermes_state import SessionDB

    monkeypatch.setattr("agent.process_bootstrap.OpenAI", lambda **_kwargs: SimpleNamespace(close=lambda: None))
    # The first heartbeat of the turn links the session to the run; another test may have sent one just now.
    monkeypatch.setattr("tools.kanban_tools._auto_heartbeat_last_attempt", float("-inf"))
    monkeypatch.setenv("HERMES_SESSION_ID", "sess-worker")
    steps, seen = list(script), []

    def respond(api_kwargs, **_kwargs):
        seen.append(api_kwargs)
        step = steps.pop(0)
        calls = None if isinstance(step, str) else [SimpleNamespace(
            id=f"call_{len(seen)}", call_id=None, response_item_id=None, type="function",
            function=SimpleNamespace(name=step[0], arguments=json.dumps(step[1])),
        )]
        message = SimpleNamespace(
            content=step if calls is None else None, tool_calls=calls, reasoning=None, reasoning_content=None,
        )
        choice = SimpleNamespace(message=message, finish_reason="tool_calls" if calls else "stop")
        return SimpleNamespace(choices=[choice], model="test-model", usage=None)

    db = SessionDB(db_path=worker.profile_home / "state.db")
    try:
        agent = run_agent.AIAgent(
            api_key="test-key-1234567890", base_url="https://openrouter.ai/api/v1", provider="openrouter",
            api_mode="chat_completions", model="test-model", enabled_toolsets=["kanban"], quiet_mode=True,
            skip_context_files=True, skip_memory=True, session_id="sess-worker", session_db=db,
        )
        agent._interruptible_api_call = agent._interruptible_streaming_api_call = respond
        final = agent.run_conversation(f"work kanban task {worker.mine.id}")["final_response"]
    finally:
        db.close()
    assert steps == [], "the turn ended before the script did"
    conversation = seen[-1]["messages"]
    return SimpleNamespace(
        final=final,
        reminders=[row["content"] for row in conversation
                   if row["role"] == "user" and "plain-text reply is NOT" in str(row["content"])],
        results=[row["content"] for row in conversation if row["role"] == "tool"],
        tools={tool["function"]["name"] for tool in seen[-1]["tools"]},
    )


def _leave_the_worker(worker, monkeypatch):
    """The process of the owner and of the dispatcher: the root home, without the pins of a worker."""
    for key in [key for key in os.environ if key.startswith("HERMES_KANBAN_")]:
        monkeypatch.delenv(key)
    monkeypatch.delenv("HERMES_PROFILE")
    monkeypatch.setenv("HERMES_HOME", str(worker.root))


def test_a_refused_worker_is_reminded_asks_the_owner_and_the_owner_can_answer(worker, monkeypatch):
    from hermes_cli import kanban_db as kb
    from hermes_cli import owner_questions as oq
    from hermes_cli import owner_workspace as ow

    turn = _work(worker, monkeypatch, STOP, "I wait for the owner.", (TOOL, ASK), "The owner has the question.")

    assert {TOOL, BLOCK, COMPLETE} <= turn.tools
    refused, accepted = (json.loads(result) for result in turn.results)
    assert TOOL in refused["error"] and accepted["block_kind"] == "needs_input"
    (reminder,) = turn.reminders
    assert TOOL in reminder
    assert turn.final == "The owner has the question."

    _leave_the_worker(worker, monkeypatch)
    owner = ow.resolve_owner_context()
    with kb.connect_closing(board="own-board") as conn:
        card = kb.get_task(conn, worker.mine.id)
        assert (card.status, card.block_kind) == ("blocked", "needs_input")
        question = oq.decision_questions(conn, [card.id], owner)[card.id]
        assert (question["stop"], question["text"], question["choices"]) == ("question", ASK["question"], ASK["choices"])
        assert oq.accept_answer(conn, card.id, question["stop_ref"], 2, None, owner=owner) == "resumed"
        assert kb.get_task(conn, card.id).status == "ready"


def test_a_refused_worker_that_ignores_both_reminders_is_tried_again(worker, monkeypatch):
    """It makes the refused call two times, so that the executor adds its own notice to the second refusal."""
    from hermes_cli import kanban_db as kb

    turn = _work(worker, monkeypatch, STOP, STOP, "I wait.", "I still wait.", "I wait for the owner.")

    first, second = turn.results
    assert "error" in json.loads(first) and second.startswith(first) and second != first
    assert len(turn.reminders) == 2 and all(TOOL in reminder for reminder in turn.reminders)

    _leave_the_worker(worker, monkeypatch)
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    ended = subprocess.Popen([sys.executable, "-c", ""])
    assert ended.wait(60) == 0
    kb._record_worker_exit(ended.pid, 0)
    with kb.connect_closing(board="own-board") as conn:
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET worker_pid = ? WHERE id = ?", (ended.pid, worker.mine.id))
        assert kb.latest_run(conn, worker.mine.id).metadata["worker_session_id"] == "sess-worker"
        assert worker.mine.id in kb.detect_crashed_workers(conn)
        run = kb.latest_run(conn, worker.mine.id)
        assert run.metadata["unreported_completion"]["evidence"] == "none"
        assert kb.get_task(conn, worker.mine.id).status == "ready"
