"""A worker that can ask the owner must use the question tool on its card, and a refused call does not end its work."""

import base64
import contextlib
import copy
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from agent.agent_runtime_helpers import sanitize_tool_call_arguments
from agent.context_compressor import _TOOL_RESULT_SUMMARIZERS, ContextCompressor, salvage_grown_transcript
from agent.conversation_loop import RUN_BUDGET_WRAPUP_NOTICE, _maybe_inject_run_budget_wrapup
from agent.delegation_context import delegated_child_context, non_dispatcher_owned_context
from agent.kanban_stop import build_kanban_stop_nudge, session_called_kanban_terminal
from tests.tools.test_kanban_ask_owner import (
    ASK,
    CALLERS,
    TOOL,
    _become_the_worker_of,
    _become_the_worker_of_a_review_task,
    _dispatch,
    _every_row,
    _kanban_worker_schema_names,
    _read,
    caller,  # noqa: F401
    worker,  # noqa: F401
)
from tests.tools.test_kanban_design_options import JPEG, PNG, _attach, _options
from tests.tools.test_kanban_design_options import QUESTION as DESIGN_QUESTION
from tests.tools.test_kanban_design_options import TOOL as OFFER
from tests.tools.test_kanban_render_drawing import _svg
from tests.tools.test_kanban_tools import _recommend_payload
from tests.tools.test_kanban_tools_request_review_handover import (
    _patch,
    _upload,
    fenced_root,  # noqa: F401
    worker_build,  # noqa: F401
)
from tests.tools.test_kanban_tools_review_findings import (
    IMPLEMENTER,
    REVIEWER,
    _finding,
    board,  # noqa: F401
    repo,  # noqa: F401
)
from tools.budget_config import BudgetConfig
from tools.kanban_tools import _ok
from tools.registry import tool_error
from tools.tool_result_storage import (
    PERSISTED_OUTPUT_CLOSING_TAG,
    PERSISTED_OUTPUT_TAG,
    enforce_turn_budget,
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


# ---------------------------------------------------------------------------
# A refused call does not end the work: the turn reminder and the exit evidence
# ---------------------------------------------------------------------------

BLOCK, COMPLETE, REVIEW = "kanban_block", "kanban_complete", "kanban_request_review"
REFUSED = tool_error("Ask one question with the question tool.")
# As long as the refusal of the stop: the platform rewrites old results from 200 characters on.
LONG_REFUSAL = tool_error("Ask one question with the question tool. " * 6)
# As long as the refusal of a patch with many paths: a full compaction demotes old results from 1,500 characters on.
LONGEST_REFUSAL = tool_error("Ask one question with the question tool. " * 40)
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
    # Near to a text of the platform, but written by none of its passes.
    "a word in brackets": "[done]", "words in brackets": "[all done] bye", "a sign in brackets": "[✓] done",
    "an output in brackets": "[page output demoted by hand] done",
    "a tool in brackets further on": "done, see [terminal] above",
}
BROKEN = '{"kind": needs_input}'
# Longer than the error that a board tool may give, so a preview of it ends inside its JSON.
CUT_REFUSAL = tool_error("Ask one question with the question tool. " * 60)


def _asks(*calls, arguments="{}"):
    """One assistant row. A call is ``(tool, id)``, or ``(tool, call_id, id)`` as Codex sends it."""
    return {"role": "assistant", "content": "", "tool_calls": [
        {"type": "function", "id": ids[-1], **({"call_id": ids[0]} if len(ids) == 2 else {}),
         "function": {"name": tool, "arguments": arguments}}
        for tool, *ids in calls
    ]}


def _answers(content, call_id=None, name=None):
    return {"role": "tool", "content": content, "tool_call_id": call_id, "name": name}


def _one(tool, *results, arguments="{}"):
    """One batch with one call, always with the same id, and its result when there is one."""
    return [_asks((tool, "c1"), arguments=arguments), *(_answers(content, "c1", tool) for content in results)]


# Rows that make the rows before them old. The salvage keeps the newest two results and needs a user row.
LATER = [
    _asks(("kanban_show", "l1"), ("kanban_show", "l2")), _answers("{}", "l1"), _answers("{}", "l2"),
    {"role": "user", "content": "Go on."},
]


def _shortened(rows):
    """The rows after the real compressor with its strongest settings."""
    compressor = ContextCompressor(
        "test-model", quiet_mode=True, config_context_length=200_000, protect_first_n=0, protect_last_n=1,
        proactive_prune_tokens=1, proactive_prune_min_result_chars=1, proactive_prune_min_reclaim_tokens=0,
    )
    return compressor.prune_tool_results_only([*rows, *LATER])[0][:len(rows)]


def _cleared(rows):
    """The rows after the salvage of a compression that did not make the conversation smaller."""
    return salvage_grown_transcript([*rows, *LATER], [*rows, *LATER])[:len(rows)]


def _demoted(rows, session_id=""):
    """The rows after the pass of a full compaction that keeps the newest six rounds of tool calls."""
    compressor = ContextCompressor("test-model", quiet_mode=True, config_context_length=200_000)
    compressor.bind_session_state(session_id=session_id)
    return compressor._demote_stale_tail_tools([*rows, *_one("kanban_show", "{}") * 6], 0)[:len(rows)]


def _repaired(rows):
    """The rows after the repair of broken arguments, which changes them in place."""
    rows = copy.deepcopy(rows)
    sanitize_tool_call_arguments(rows)
    return rows


def _wrapped(rows, saved=True):
    """The rows after the output budget of a turn, which here wraps every result: in a block that names the file
    with the full text, or, when that file could not be ``saved``, as the start of the text with a notice."""
    rows = copy.deepcopy(rows)
    results = [row for row in rows if row["role"] == "tool"]
    with tempfile.TemporaryDirectory() as home, pytest.MonkeyPatch.context() as patch:
        patch.setenv("HERMES_HOME", home)
        if not saved:
            # The file opens, and then not one byte can be written.
            file = Path(home, "cache", "spillover", "c1.txt")
            file.parent.mkdir(parents=True)
            file.symlink_to("/dev/full")
        enforce_turn_budget(results, config=BudgetConfig(turn_budget=0))
    assert all(row["content"].startswith(PERSISTED_OUTPUT_TAG) is saved for row in results)
    assert saved or all(row["content"].endswith(" could not be saved to sandbox.]") for row in results)
    return rows


def _out_of_time(rows):
    """The rows with the real notice of the run budget, which stands behind the newest result."""
    rows = copy.deepcopy(rows)
    assert _maybe_inject_run_budget_wrapup(SimpleNamespace(run_budget_seconds=1, _run_budget_started_at=1), rows)
    return rows


def _rewritten(tool):
    """``(how, the rows)``: a refusal of ``tool`` in each form that the platform makes of it."""
    reason = {"kind": "needs_input", "reason": "Gâteau\nor \x00 蛋糕?"}
    refused, codex = _one(tool, LONG_REFUSAL, arguments=json.dumps(reason)), _asks((tool, "call_1", "fc_1"))
    yield "shortened", _shortened(refused)
    yield "shortened, saved without its name", _shortened([refused[0], _answers(LONG_REFUSAL, "c1")])
    yield "shortened, with Codex ids", _shortened([codex, _answers(LONG_REFUSAL, "call_1", tool)])
    yield "shortened, its id comes back", _shortened([*refused, *_one("terminal", "ok", arguments='{"command": "ls"}')])
    yield "two times, the older one a duplicate", _shortened([*refused, *refused])
    yield "cleared", _cleared(refused)
    call, unnamed = _one(tool, LONGEST_REFUSAL)
    named = {**unnamed, "tool_name": tool}  # A live row holds the name two times, and this pass reads this one.
    yield "demoted", _demoted([call, named])
    yield "demoted, with a session id", _demoted([call, named], "sess-worker")
    yield "demoted, saved without its name", _demoted([call, unnamed])
    yield "shortened, then repaired", _repaired(_shortened(_one(tool, LONG_REFUSAL, arguments=BROKEN)))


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

    # What the platform writes in the place of an old result, or in front of one.
    for tool in (COMPLETE, BLOCK, REVIEW):
        for how, rows in _rewritten(tool):
            yield f"{tool} refused, {how}", rows, False, False
        old, accepted = _shortened(_one(tool, LONG_REFUSAL)), _one(tool, ACCEPTED)
        yield f"{tool} refused and shortened, then accepted", [*old, *accepted], True, True
        yield f"{tool} accepted, then refused and shortened", [*accepted, *old], True, True
        ended = tool != REVIEW  # The reminder counts a review request only with a success.
        yield f"{tool} refused and shortened, then unanswered", [*old, *_one(tool)], ended, True
        yield f"{tool} never ran, repaired", _repaired(_one(tool, NEVER_RAN[1], arguments=BROKEN)), False, True
        yield f"{tool} unanswered, repaired", _repaired(_one(tool, arguments=BROKEN)), ended, True
        yield f"{tool} refused, repaired", _repaired(_one(tool, REFUSED, arguments=BROKEN)), False, False
        yield f"{tool} accepted, repaired", _repaired(_one(tool, ACCEPTED, arguments=BROKEN)), True, True
        never_ran = _one(tool, NEVER_RAN[1] + " Please retry with valid JSON." * 2, arguments=BROKEN)
        yield f"{tool} never ran, repaired, then shortened", _shortened(_repaired(never_ran)), False, False
    for how, rows in _rewritten(TOOL):
        yield f"question refused, {how}", rows, False, False
    yield "question unanswered, repaired", _repaired(_one(TOOL, arguments=BROKEN)), False, False
    yield "question accepted, repaired", _repaired(_one(TOOL, ACCEPTED, arguments=BROKEN)), True, True

    # What the output budget of a turn puts in the place of a result.
    for tool in (COMPLETE, BLOCK, REVIEW, TOOL):
        ended, evidence = tool in (COMPLETE, BLOCK), tool != TOOL  # What a result that says nothing counts as.
        for saved, form in ((True, "in a block"), (False, "as a cut text")):
            refused = _wrapped(_one(tool, LONG_REFUSAL), saved)
            cut = _wrapped(_one(tool, CUT_REFUSAL), saved)
            letters = _wrapped(_one(tool, tool_error("Gâteau \x00 蛋糕?" * 200)), saved)
            accepted = _wrapped(_one(tool, ACCEPTED), saved)
            yield f"{tool} refused, {form}", refused, False, False
            yield f"{tool} refused, {form}, with a notice behind it", _out_of_time(refused), False, False
            # A worker saves its result with the notice, and the output budget comes after that.
            noticed = _wrapped(_out_of_time(_one(tool, LONG_REFUSAL)), saved)
            yield f"{tool} refused with a notice behind it, {form}", noticed, False, False
            yield f"{tool} refused, {form} that ends inside it", cut, False, False
            yield f"{tool} refused, {form} that ends inside it, with a notice behind it", _out_of_time(cut), False, False
            yield f"{tool} refused in many letters, {form} that ends inside it", letters, False, False
            broken = _repaired(_wrapped(_one(tool, CUT_REFUSAL, arguments=BROKEN), saved))
            yield f"{tool} refused, {form} that ends inside it, then repaired", broken, False, False
            yield f"{tool} refused, {form}, then shortened", _shortened(refused), False, False
            preview = _wrapped(_shortened(_one(tool, LONG_REFUSAL)), saved)
            yield f"{tool} refused and shortened, {form}", preview, False, False
            for text in NEVER_RAN:
                yield f"{tool} answered with {text[:24]}, {form}", _wrapped(_one(tool, text), saved), False, evidence
            yield f"{tool} accepted, {form}", accepted, True, True
            # Behind a block or a cut JSON, a notice keeps the preview from being read as a success.
            long = _wrapped(_one(tool, _ok(task_id="t_abc", note="蛋糕" * 800)), saved)
            yield f"{tool} accepted, {form} that ends inside it", long, True, True
            yield f"{tool} accepted, {form} that ends inside it, with a notice behind it", _out_of_time(long), ended, evidence
            yield f"{tool} answered with a plain text, {form}", _wrapped(_one(tool, "done"), saved), ended, evidence
            batch = [_asks((tool, "c0"), ("read_file", "c1")), *_wrapped([_answers(CUT_REFUSAL, "c1")], saved)]
            yield f"{tool} unanswered, beside a refusal {form}", batch, ended, evidence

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


@pytest.mark.parametrize("rows", [pytest.param(rows, id=how) for how, rows in _rewritten(BLOCK)])
def test_a_rewritten_refusal_no_longer_says_that_it_is_one(rows):
    """Otherwise its cases above could pass because the text of the tool still stands there."""
    assert not any("error" in row["content"] for row in rows if row["role"] == "tool")


@pytest.mark.parametrize("later", [*_TOOL_RESULT_SUMMARIZERS, "a_tool_of_a_plugin"])
def test_a_shortened_refusal_can_have_the_summary_of_any_tool(later):
    """The compressor takes the tool from the last call with this id, and the summaries of the tools differ."""
    refused, answered, *_ = _shortened([*_one(BLOCK, LONG_REFUSAL), *_one(later, "ok")])
    assert answered["content"] != LONG_REFUSAL
    assert not session_called_kanban_terminal([refused, answered]), answered["content"]


def test_the_rule_loads_neither_the_compressor_nor_the_agent():
    """The reminder may open no file, and the first import of one of the three opens files. This process has all.
    Without the tools of the process, the reminder has the text that every caller gets."""
    code = (
        "import json, sys; from agent.kanban_stop import build_kanban_stop_nudge as remind; "
        "print(remind(messages=json.loads(sys.argv[1])) == remind(messages=[]) != None, "
        "{'agent.context_compressor', 'model_tools', 'run_agent'} & set(sys.modules))"
    )
    rows = json.dumps(_shortened(_one(BLOCK, LONG_REFUSAL)))
    fresh = subprocess.run(
        [sys.executable, "-c", code, rows], capture_output=True, text=True, timeout=60,
        env={**os.environ, "HERMES_KANBAN_TASK": "t_abc"},
    )
    assert fresh.stdout.split() == ["True", "set()"], fresh.stderr


def test_a_session_read_that_raises_is_no_evidence(stores, monkeypatch):
    assert _evidence(stores, monkeypatch, _one(BLOCK, ACCEPTED)) == "session_terminal_intent"

    def broken(*_args, **_kwargs):
        raise OSError("the store went away")

    monkeypatch.setattr("hermes_state.SessionDB.get_messages", broken)
    assert _evidence(stores, monkeypatch, _one(BLOCK, ACCEPTED)) == "none"


def _resolved_names():
    """The tools that this caller really gets: its toolset, the limit of its card and the check of each tool."""
    import model_tools
    from tools.registry import invalidate_check_fn_cache

    invalidate_check_fn_cache()
    model_tools._clear_tool_defs_cache()
    tools = model_tools.get_tool_definitions(enabled_toolsets=["kanban"], quiet_mode=True)
    invalidate_check_fn_cache()
    return {tool["function"]["name"] for tool in tools}


def _become_the_worker_of_a_restricted_review_task(monkeypatch):
    """The review task with the limit that the spawn of the dispatcher sets for it."""
    from hermes_cli import kanban_db as kb

    review = _become_the_worker_of_a_review_task(monkeypatch)
    monkeypatch.setenv("HERMES_KANBAN_ALLOWED_TOOLS", ",".join(kb.REVIEW_TASK_TOOLS))
    return review


RESTRICTED = "restricted review task"


@pytest.mark.parametrize("caller", [*CALLERS, RESTRICTED], indirect=True)
def test_the_reminder_names_the_question_tool_to_the_callers_that_have_it(worker, caller, monkeypatch):
    if caller == RESTRICTED:
        _become_the_worker_of_a_restricted_review_task(monkeypatch)
    has_it = TOOL in _resolved_names()
    assert has_it is (caller in ("worker", "review task"))
    text = build_kanban_stop_nudge(messages=[{"role": "user", "content": "work"}, *_one(BLOCK, REFUSED)])
    if caller == "no card":
        assert text is None
        return
    assert text is not None and (TOOL in text) is has_it
    assert BLOCK in text and COMPLETE in text
    if not has_it:
        assert text == build_kanban_stop_nudge(messages=[])


@pytest.mark.parametrize("module", [
    pytest.param(None, id="the module is not loaded"),
    pytest.param(ModuleType("model_tools"), id="the module has only begun to load"),
    pytest.param(SimpleNamespace(_last_resolved_tool_names=[]), id="no tool is resolved"),
])
def test_without_the_resolved_tools_the_reminder_has_the_text_of_every_caller(worker, monkeypatch, module):
    rows = [{"role": "user", "content": "work"}, *_one(BLOCK, REFUSED)]
    assert TOOL in _resolved_names() and TOOL in build_kanban_stop_nudge(messages=rows)
    if module is None:
        monkeypatch.delitem(sys.modules, "model_tools")
    else:
        monkeypatch.setitem(sys.modules, "model_tools", module)
    assert build_kanban_stop_nudge(messages=rows) == build_kanban_stop_nudge(messages=[])


# ---------------------------------------------------------------------------
# The note of an ended run against the board, with the real tools
# ---------------------------------------------------------------------------

CHANGES, VERDICT = "kanban_request_changes", "kanban_review_findings"
DONE = {"summary": "The home page stands."}
NO_VIEWER = {"kind": "capability", "reason": "No picture viewer."}


def _is_reminded():
    """Whether this worker is reminded when its conversation shows no call at all, so only the note counts."""
    return build_kanban_stop_nudge(messages=[{"role": "user", "content": "work"}]) is not None


def _call(tool, args):
    """The answer of the real tool. After each call the guard and the board must agree on the end of the run."""
    answer = _dispatch(tool, args)
    ((ended_at,),) = _read(
        os.environ["HERMES_KANBAN_DB"], "SELECT ended_at FROM task_runs WHERE id = ?",
        int(os.environ["HERMES_KANBAN_RUN_ID"]))
    assert _is_reminded() is (ended_at is None), answer
    return answer


def _next_run(worker, monkeypatch, claim):
    """The dispatcher claims the card again, and this process becomes the worker of that run."""
    from hermes_cli import kanban_db as kb

    with kb.connect_closing(board="own-board") as conn:
        if kb.get_task(conn, worker.mine.id).status == "blocked":
            assert kb.unblock_task(conn, worker.mine.id)
        claimed = getattr(kb, claim)(conn, worker.mine.id)
    assert claimed is not None and claimed.current_run_id != worker.mine.current_run_id
    _become_the_worker_of(claimed, monkeypatch)
    assert _is_reminded(), "the note of the last run counts for this one"


@contextlib.contextmanager
def _no_write_to_a_run():
    """The board opens as always, and each write that would end a run fails."""
    with contextlib.closing(sqlite3.connect(os.environ["HERMES_KANBAN_DB"], isolation_level=None)) as conn:
        conn.execute(
            "CREATE TRIGGER full BEFORE UPDATE OF ended_at ON task_runs"
            " BEGIN SELECT RAISE(ABORT, 'database or disk is full'); END")
        try:
            yield
        finally:
            conn.execute("DROP TRIGGER full")


def _a_dependency_stop():
    parent = _call("kanban_create", {"title": "The menu page", "assignee": "builder"})["task_id"]
    assert _call("kanban_link", {"parent_id": parent, "child_id": os.environ["HERMES_KANBAN_TASK"]})["ok"] is True
    return {"kind": "dependency", "reason": "The menu page comes first."}


def _an_offer():
    pictures = _attach("calm.png", PNG, "image/png"), _attach("bold.jpg", JPEG, "image/jpeg")
    return {"question": DESIGN_QUESTION, "options": _options(*pictures)}


@pytest.mark.parametrize("tool, args, in_review", [
    pytest.param(COMPLETE, DONE, False, id="a completion"),
    pytest.param(BLOCK, NO_VIEWER, False, id="a capability stop"),
    pytest.param(BLOCK, {**NO_VIEWER, "kind": "transient"}, False, id="a transient stop"),
    pytest.param(BLOCK, _a_dependency_stop, False, id="a dependency stop"),
    pytest.param(REVIEW, DONE, False, id="a review request"),
    pytest.param(CHANGES, {"reason": "The menu is missing."}, True, id="a request for changes"),
    pytest.param(VERDICT, {"findings": []}, True, id="a verdict without findings"),
    pytest.param(TOOL, ASK, False, id="a question to the owner"),
    pytest.param(OFFER, _an_offer, False, id="design options"),
])
def test_a_run_has_its_note_exactly_when_the_board_accepted_its_end(worker, monkeypatch, tool, args, in_review):
    if in_review:
        assert _call(REVIEW, DONE)["ok"] is True
        _next_run(worker, monkeypatch, "claim_review_task")
    args = args() if callable(args) else args
    own = os.environ["HERMES_KANBAN_RUN_ID"]

    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(worker.sibling.current_run_id))
    assert "error" in _call(tool, args), "the board took the call of a run that is not the run of this card"
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", own)
    with _no_write_to_a_run():
        assert "error" in _call(tool, args)
    assert _is_reminded()

    assert _call(tool, args)["ok"] is True
    assert not _is_reminded()


def test_a_review_request_with_a_saved_patch_leaves_the_note(worker_build):
    _upload(worker_build, "change.patch", _patch("value = 2"))
    assert _call(REVIEW, DONE)["handed_over_patch_attachment_id"]
    assert not _is_reminded()


def test_a_verdict_with_findings_leaves_the_note(board, monkeypatch):
    kb, conn, card, head, _review = board
    findings = {"findings": [_finding(candidate_digest=head)]}
    assert "error" in _call(VERDICT, {"findings": [_finding(candidate_digest="0" * 40)]})
    assert _call(VERDICT, findings)["outcome"] == "handed_back"
    assert not _is_reminded()

    build = kb.claim_task(conn, card, claimer=f"{IMPLEMENTER}:2")
    assert kb.request_review(conn, card, summary="unchanged", reviewer=REVIEWER, expected_run_id=build.current_run_id)
    review = kb.claim_review_task(conn, card, claimer=f"{REVIEWER}:2")
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(review.current_run_id))
    assert _is_reminded()
    assert _call(VERDICT, findings)["outcome"] == "owner_decision_blocked"
    assert not _is_reminded()


def test_a_call_that_does_not_end_the_run_leaves_no_note(worker):
    from hermes_cli import kanban_db as kb

    # Only the worker of a project's card may recommend something.
    with kb.connect_closing(board="own-board") as conn, kb.write_txn(conn):
        conn.execute("UPDATE tasks SET project_id = 'prj_home' WHERE id = ?", (worker.mine.id,))

    def attach(name, data, content_type):
        content = base64.b64encode(data).decode("ascii")
        return _call("kanban_attach", {"filename": name, "content_base64": content, "content_type": content_type})

    note = attach("notes.txt", b"The menu is next.\n", "text/plain")
    drawing = attach("menu.svg", _svg("").encode(), "image/svg+xml")
    card = _call("kanban_create", {"title": "The menu page", "assignee": "builder"})
    answers = [note, drawing, card, *(_call(tool, args) for tool, args in (
        ("kanban_heartbeat", {"note": "The menu is next."}),
        ("kanban_comment", {"task_id": worker.mine.id, "body": "The menu is next."}),
        ("kanban_read", {"attachment_id": note["attachment_id"]}),
        ("kanban_render_drawing", {"attachment_id": drawing["attachment_id"]}),
        ("kanban_link", {"parent_id": worker.mine.id, "child_id": card["task_id"]}),
        ("kanban_recommend", _recommend_payload()),
    ))]
    assert all(answer["ok"] is True for answer in answers), answers
    assert "error" in _call("kanban_unblock", {"task_id": worker.sibling.id}), "a worker may not call it"
    for tool in ("kanban_show", "kanban_attachments"):
        assert "error" not in _call(tool, {})
    assert _is_reminded()
    assert _call(COMPLETE, DONE)["ok"] is True


def test_design_options_that_are_offered_again_in_the_next_run_leave_no_note(worker, monkeypatch):
    """The board has them already, so it writes nothing and the run goes on."""
    offer = _an_offer()
    assert _call(OFFER, offer)["declared"] is True
    _next_run(worker, monkeypatch, "claim_task")
    again = _call(OFFER, offer)
    assert (again["ok"], again["declared"]) == (True, False)
    assert _is_reminded()


def test_a_note_counts_for_no_other_run_and_for_no_other_card(worker, monkeypatch):
    assert _call(BLOCK, NO_VIEWER)["ok"] is True
    monkeypatch.setenv("HERMES_KANBAN_TASK", worker.sibling.id)
    assert _is_reminded(), "another card with the same number of the run"
    _next_run(worker, monkeypatch, "claim_task")
    _ok(task_id=worker.sibling.id, run_id=worker.sibling.current_run_id)
    assert _is_reminded(), "an answer about another card"


@pytest.mark.parametrize("run", [None, "", "one", "\u86cb\u7cd5"])
def test_a_worker_without_a_number_of_its_run_leaves_no_note(worker, monkeypatch, run):
    """The board takes its call. Nothing tells its run from the next one, so only its conversation counts."""
    if run is None:
        monkeypatch.delenv("HERMES_KANBAN_RUN_ID")
    else:
        monkeypatch.setenv("HERMES_KANBAN_RUN_ID", run)
    answer = _dispatch(COMPLETE, DONE)
    assert answer["ok"] is True and _is_reminded()
    assert build_kanban_stop_nudge(messages=_one(COMPLETE, json.dumps(answer))) is None


@pytest.mark.parametrize("run", ["0", "-1"])
def test_a_number_that_no_run_can_have_leaves_no_note(worker, monkeypatch, run):
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", run)
    assert "error" in _dispatch(COMPLETE, DONE) and _is_reminded()


# ---------------------------------------------------------------------------
# The scenario of the finding, with the real turn loop, tools, board and session store
# ---------------------------------------------------------------------------

STOP = (BLOCK, {"kind": "needs_input", "reason": "Which page first, the home page or the shop page?"})


def _work(worker, monkeypatch, *script):
    """One turn of a real worker agent. Only the model is scripted: a step is a call, a list of calls that it
    makes at once, or a closing text, and it says the last one again when it is asked for more. ``stops``
    holds what was sent to the model and what was saved each time it gave a closing text."""
    import run_agent
    from hermes_state import SessionDB

    monkeypatch.setattr("agent.process_bootstrap.OpenAI", lambda **_kwargs: SimpleNamespace(close=lambda: None))
    # The first heartbeat of the turn links the session to the run; another test may have sent one just now.
    monkeypatch.setattr("tools.kanban_tools._auto_heartbeat_last_attempt", float("-inf"))
    monkeypatch.setenv("HERMES_SESSION_ID", "sess-worker")
    steps, seen, stops = list(script), [], []

    def respond(api_kwargs, **_kwargs):
        seen.append(api_kwargs)
        step = steps.pop(0) if steps else script[-1]
        if isinstance(step, str):
            stops.append((copy.deepcopy(api_kwargs["messages"]), db.get_messages("sess-worker")))
        calls = None if isinstance(step, str) else [SimpleNamespace(
            id=f"call_{len(seen)}" + (f"_{place}" if place else ""), call_id=None, response_item_id=None,
            type="function",
            function=SimpleNamespace(name=tool, arguments=args if isinstance(args, str) else json.dumps(args)),
        ) for place, (tool, args) in enumerate(step if isinstance(step, list) else [step])]
        message = SimpleNamespace(
            content=step if calls is None else None, tool_calls=calls, reasoning=None, reasoning_content=None,
        )
        choice = SimpleNamespace(message=message, finish_reason="tool_calls" if calls else "stop")
        return SimpleNamespace(choices=[choice], model="test-model", usage=None)

    db = SessionDB(db_path=worker.profile_home / "state.db")
    try:
        agent = run_agent.AIAgent(
            api_key="test-key-1234567890", base_url="https://openrouter.ai/api/v1", provider="openrouter",
            api_mode="chat_completions", model="test-model", enabled_toolsets=["kanban", "file"],
            quiet_mode=True, skip_context_files=True, skip_memory=True, session_id="sess-worker", session_db=db,
        )
        agent._interruptible_api_call = agent._interruptible_streaming_api_call = respond
        final = agent.run_conversation(f"work kanban task {worker.mine.id}")["final_response"]
    finally:
        db.close()
    assert steps == [], "the turn ended before the script did"
    conversation = seen[-1]["messages"]
    return SimpleNamespace(
        final=final, stops=stops,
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


def _the_owner_can_answer(worker, monkeypatch):
    """The owner reads exactly the question of the worker, and the answer gives the card back."""
    from hermes_cli import kanban_db as kb
    from hermes_cli import owner_questions as oq
    from hermes_cli import owner_workspace as ow

    _leave_the_worker(worker, monkeypatch)
    owner = ow.resolve_owner_context()
    with kb.connect_closing(board="own-board") as conn:
        card = kb.get_task(conn, worker.mine.id)
        assert (card.status, card.block_kind) == ("blocked", "needs_input")
        question = oq.decision_questions(conn, [card.id], owner)[card.id]
        assert (question["stop"], question["text"], question["choices"]) == ("question", ASK["question"], ASK["choices"])
        assert oq.accept_answer(conn, card.id, question["stop_ref"], 2, None, owner=owner) == "resumed"
        assert kb.get_task(conn, card.id).status == "ready"


def _the_card_is_tried_again(worker, monkeypatch):
    """The process of the worker is gone, and the dispatcher finds no evidence in its session."""
    from hermes_cli import kanban_db as kb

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


def test_a_refused_worker_is_reminded_asks_the_owner_and_the_owner_can_answer(worker, monkeypatch):
    turn = _work(worker, monkeypatch, STOP, "I wait for the owner.", (TOOL, ASK), "The owner has the question.")

    assert {TOOL, BLOCK, COMPLETE} <= turn.tools
    refused, accepted = (json.loads(result) for result in turn.results)
    assert TOOL in refused["error"] and accepted["block_kind"] == "needs_input"
    (reminder,) = turn.reminders
    assert TOOL in reminder
    assert turn.final == "The owner has the question."
    _the_owner_can_answer(worker, monkeypatch)


def test_a_refused_worker_that_ignores_both_reminders_is_tried_again(worker, monkeypatch):
    """It makes the refused call two times, so that the executor adds its own notice to the second refusal."""
    turn = _work(worker, monkeypatch, STOP, STOP, "I wait.", "I still wait.", "I wait for the owner.")

    first, second = turn.results
    assert "error" in json.loads(first) and second.startswith(first) and second != first
    assert len(turn.reminders) == 2 and all(TOOL in reminder for reminder in turn.reminders)
    _the_card_is_tried_again(worker, monkeypatch)


# What the worker does after its refused stop, and how the text starts that the platform then puts there.
REWRITES = pytest.mark.parametrize("calls, start", [
    pytest.param([("kanban_show", {}), ("kanban_attachments", {})], "[kanban_block] ", id="shortened"),
    pytest.param(
        [(BLOCK, {"kind": "needs_input", "reason": "Which colour does the shop page get?"})],
        "[Duplicate tool output", id="a duplicate"),
])


def _configure(worker, **sections):
    (worker.profile_home / "config.yaml").write_text(json.dumps(sections), encoding="utf-8")


def _shorten_old_results(worker, **sections):
    """The profile of the worker asks the platform to rewrite each old result as soon as it can."""
    _configure(worker, compression={
        "proactive_prune_tokens": 1, "proactive_prune_min_result_chars": 200, "proactive_prune_min_reclaim_tokens": 0,
        "protect_first_n": 0, "protect_last_n": 1,
    }, **sections)


def _result(rows, call_id):
    (content,) = [row["content"] for row in rows if row.get("tool_call_id") == call_id]
    return content


def _was_rewritten_at_each_stop(turn, start):
    """The proof that the reminder had only the rewritten text, in the conversation and in the saved log."""
    for sent, saved in turn.stops:
        for rows in (sent, saved):
            content = _result(rows, "call_1")
            assert content.startswith(start) and "error" not in content


@REWRITES
def test_a_worker_whose_refusal_was_rewritten_is_reminded_and_the_owner_can_answer(worker, monkeypatch, calls, start):
    _shorten_old_results(worker)
    turn = _work(
        worker, monkeypatch, STOP, *calls, "I wait for the owner.", (TOOL, ASK), "The owner has the question.")

    _was_rewritten_at_each_stop(turn, start)
    (reminder,) = turn.reminders
    assert TOOL in reminder
    assert turn.final == "The owner has the question."
    _the_owner_can_answer(worker, monkeypatch)


@REWRITES
def test_a_worker_whose_refusal_was_rewritten_and_that_ignores_both_reminders_is_tried_again(
        worker, monkeypatch, calls, start):
    _shorten_old_results(worker)
    turn = _work(worker, monkeypatch, STOP, *calls, "I wait.", "I still wait.", "I wait for the owner.")

    _was_rewritten_at_each_stop(turn, start)
    assert len(turn.reminders) == 2 and all(TOOL in reminder for reminder in turn.reminders)
    _the_card_is_tried_again(worker, monkeypatch)


def test_a_worker_whose_stop_had_broken_arguments_in_three_tries_is_reminded(worker, monkeypatch):
    """The third try leaves an error in the conversation, and the repair then puts its marker in front of it."""
    tries = [(BLOCK, BROKEN)] * 3
    turn = _work(worker, monkeypatch, *tries, "I wait for the owner.", (TOOL, ASK), "The owner has the question.")

    sent, _saved = turn.stops[0]
    (refusal,) = [row["content"] for row in sent if row["role"] == "tool"]
    assert "Error: Invalid JSON arguments" in refusal and not refusal.startswith("Error")
    (reminder,) = turn.reminders
    assert TOOL in reminder
    _the_owner_can_answer(worker, monkeypatch)


SMALL_WINDOW = {"model": {"context_length": 64_000}}
# So short that the notice comes behind the first batch.
NO_TIME = {"agent": {"run_budget_seconds": 0.001}}
# The notice comes behind the first result that is saved, and the output budget comes after the whole batch. So the
# block holds the refusal and the notice, and nothing comes behind the block later.
WRAPPED_STOPS = pytest.mark.parametrize("place, out_of_time", [
    pytest.param(0, False, id="the first call of the batch"),
    pytest.param(0, True, id="the first call of the batch, with the budget notice behind its refusal"),
    pytest.param(48, False, id="the last call of the batch"),
])


def _stop_and_read(worker, reads, place=0):
    """One batch with the stop and ``reads`` files. A read is longer than the refusal and than a preview, so the
    output budget comes to the refusal only when it has wrapped every read and is still over."""
    calls = []
    for page in range(reads):
        file = worker.root / f"page_{page}.html"
        file.write_text(f"<p>This is one line of the page number {page}.</p>\n" * 40, encoding="utf-8")
        calls.append(("read_file", {"path": str(file)}))
    calls.insert(place, STOP)
    return calls


def _wrap_the_refusal(worker, monkeypatch, place, out_of_time, *script):
    """The turn, with the proof that the model and the reminder had the refusal only inside the block."""
    _configure(worker, **SMALL_WINDOW, **(NO_TIME if out_of_time else {}))
    turn = _work(worker, monkeypatch, _stop_and_read(worker, 48, place), *script)
    for sent, _saved in turn.stops:
        refusal = _result(sent, f"call_1_{place}" if place else "call_1")
        assert refusal.startswith(PERSISTED_OUTPUT_TAG) and refusal.endswith(PERSISTED_OUTPUT_CLOSING_TAG)
        assert '{"error": ' in refusal and (RUN_BUDGET_WRAPUP_NOTICE in refusal) is out_of_time
    return turn


@WRAPPED_STOPS
def test_a_worker_whose_refusal_was_wrapped_is_reminded_and_the_owner_can_answer(
        worker, monkeypatch, place, out_of_time):
    turn = _wrap_the_refusal(
        worker, monkeypatch, place, out_of_time, "I wait for the owner.", (TOOL, ASK), "The owner has the question.")

    (reminder,) = turn.reminders
    assert TOOL in reminder
    assert turn.final == "The owner has the question."
    _the_owner_can_answer(worker, monkeypatch)


@WRAPPED_STOPS
def test_a_worker_whose_refusal_was_wrapped_and_that_ignores_both_reminders_is_tried_again(
        worker, monkeypatch, place, out_of_time):
    turn = _wrap_the_refusal(
        worker, monkeypatch, place, out_of_time, "I wait.", "I still wait.", "I wait for the owner.")

    assert len(turn.reminders) == 2 and all(TOOL in reminder for reminder in turn.reminders)
    _the_card_is_tried_again(worker, monkeypatch)


def test_a_worker_whose_refusal_was_not_wrapped_is_reminded_in_the_same_window(worker, monkeypatch):
    _configure(worker, **SMALL_WINDOW)
    turn = _work(
        worker, monkeypatch, _stop_and_read(worker, 1), "I wait for the owner.", (TOOL, ASK), "The owner has the question.")

    assert "error" in json.loads(_result(turn.stops[0][0], "call_1"))
    (reminder,) = turn.reminders
    assert TOOL in reminder
    _the_owner_can_answer(worker, monkeypatch)


@pytest.mark.parametrize("ending, status, block_kind", [
    pytest.param((COMPLETE, {"summary": "The home page stands."}), "done", None, id="a completion"),
    pytest.param(
        (BLOCK, {"kind": "capability", "reason": "No picture viewer."}), "blocked", "capability", id="a capability stop"),
    pytest.param((TOOL, ASK), "blocked", "needs_input", id="a question"),
])
def test_a_worker_whose_accepted_answer_was_shortened_is_not_reminded(
        worker, monkeypatch, ending, status, block_kind):
    from hermes_cli import kanban_db as kb

    _shorten_old_results(worker, **NO_TIME)
    turn = _work(worker, monkeypatch, ending, ("kanban_show", {}), ("kanban_attachments", {}), "My work has ended.")

    _was_rewritten_at_each_stop(turn, f"[{ending[0]}] ")
    assert turn.reminders == [] and turn.final == "My work has ended."
    _leave_the_worker(worker, monkeypatch)
    with kb.connect_closing(board="own-board") as conn:
        card = kb.get_task(conn, worker.mine.id)
    assert (card.status, card.block_kind) == (status, block_kind)


def test_a_restricted_reviewer_is_reminded_without_the_question_tool_and_completes(worker, monkeypatch):
    from hermes_cli import kanban_db as kb

    review = _become_the_worker_of_a_restricted_review_task(monkeypatch)
    turn = _work(
        worker, monkeypatch, "I have read the project.", (COMPLETE, {"summary": "The project is in order."}),
        "The review is done.")

    assert turn.tools == set(kb.REVIEW_TASK_TOOLS)
    (reminder,) = turn.reminders
    assert COMPLETE in reminder and TOOL not in reminder
    assert turn.final == "The review is done."
    _leave_the_worker(worker, monkeypatch)
    with kb.connect_closing(board="own-board") as conn:
        assert kb.get_task(conn, review.id).status == "done"
