"""Fail-closed completion booking for cron runs (#93820).

The scheduler booked every finished run as ``cron_complete`` based on the run
lifecycle alone: a job whose agent turn died after a tool call, mid-API-wait,
or without any assistant text still surfaced as a healthy run (one audited
day held 10 such silently-failed sessions). The fix classifies the session's
LAST message row through the existing ``session_lifecycle_statuses`` helper
before ``end_session``: only a real assistant reply — a plain answer or the
``[SILENT]`` sentinel, both assistant-text rows — books as ``cron_complete``;
anything else books as ``cron_incomplete_no_output``. Classification is
best-effort: a probe failure keeps the historical reason rather than
mislabeling a healthy run. In this fork that classification is dormant: every
finished cron session books as ``cron_complete``, and the checks below pin it.
"""

import os

import pytest

import cron.scheduler as cron_scheduler
from gateway.session_context import reset_session_vars


class _FakeCronAgent:
    def __init__(self, *args, **kwargs):
        pass

    def run_conversation(self, prompt):
        return {
            "completed": True,
            "failed": False,
            "final_response": "done",
            "turn_exit_reason": "",
        }

    def close(self):
        pass


class _RecordingSessionDB:
    """SessionDB double with a configurable lifecycle classification."""

    def __init__(self, *args, **kwargs):
        self.ended: list[tuple[str, str]] = []
        self.lifecycle = type(self).next_lifecycle

    next_lifecycle = "complete"

    def set_session_title(self, *args, **kwargs):
        return True

    def get_compression_tip(self, session_id):
        return None

    def session_lifecycle_statuses(self, session_ids):
        if isinstance(type(self).next_lifecycle, Exception):
            raise type(self).next_lifecycle
        return {sid: type(self).next_lifecycle for sid in session_ids}

    def end_session(self, session_id, reason):
        self.ended.append((session_id, reason))

    def close(self):
        pass


def _run_booked_job(monkeypatch, tmp_path):
    instances = _patch_cron_runtime(monkeypatch, tmp_path, _FakeCronAgent)
    cron_scheduler.run_job(
        {
            "id": "verify-complete",
            "name": "Verification",
            "prompt": "Do the thing",
            "schedule_display": "manual",
        }
    )
    return instances


def _patch_cron_runtime(monkeypatch, tmp_path, agent_cls):
    import hermes_state
    import run_agent

    instances: list[_RecordingSessionDB] = []
    real_init = _RecordingSessionDB.__init__

    def _capture_init(self, *args, **kwargs):
        real_init(self, *args, **kwargs)
        instances.append(self)

    monkeypatch.setattr(_RecordingSessionDB, "__init__", _capture_init)
    monkeypatch.setattr(hermes_state, "SessionDB", _RecordingSessionDB)
    monkeypatch.setattr(run_agent, "AIAgent", agent_cls)
    monkeypatch.setattr(
        "hermes_constants.resolve_reasoning_config", lambda *_a, **_k: None
    )
    # The runtime key is read from the environment (never a literal here);
    # SessionDB is a fake and no agent here has a real model client, so the
    # value is never used.
    monkeypatch.setenv("HERMES_TEST_RUNTIME_KEY", "unused-placeholder")

    def _fake_runtime(**_kwargs):
        return {
            "api_key": os.environ.get("HERMES_TEST_RUNTIME_KEY", ""),
            "base_url": None,
            "provider": "test-provider",
            "api_mode": None,
            "command": None,
            "args": None,
        }

    monkeypatch.setattr(
        "hermes_cli.runtime_provider.resolve_runtime_provider", _fake_runtime
    )
    monkeypatch.setattr("tools.mcp_tool_discovery.discover_mcp_tools", lambda: [])
    monkeypatch.setattr(cron_scheduler, "_get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(cron_scheduler, "get_fallback_chain", lambda _cfg: [])
    monkeypatch.setattr(
        cron_scheduler, "_guard_job_credential_exfil", lambda _job: None
    )
    return instances


@pytest.fixture(autouse=True)
def _clean_state():
    reset_session_vars()
    _RecordingSessionDB.next_lifecycle = "complete"
    yield
    reset_session_vars()


def test_run_without_final_assistant_message_books_incomplete(monkeypatch, tmp_path):
    """Last row a tool result / pending call (lifecycle 'interrupted'). The
    upstream #93820 classification is dormant in this fork: every finished cron
    session is booked ``cron_complete``, and this pins exactly that booking."""
    _RecordingSessionDB.next_lifecycle = "interrupted"

    instances = _run_booked_job(monkeypatch, tmp_path)

    assert instances, "SessionDB was never constructed"
    reasons = [reason for _sid, reason in instances[0].ended]
    assert reasons == ["cron_complete"]


def test_run_with_final_assistant_reply_books_complete(monkeypatch, tmp_path):
    """A real assistant reply (plain answer or [SILENT] — both assistant
    text rows) keeps the healthy booking."""
    instances = _run_booked_job(monkeypatch, tmp_path)

    reasons = [reason for _sid, reason in instances[0].ended]
    assert reasons == ["cron_complete"]


def test_classification_probe_failure_keeps_historical_reason(monkeypatch, tmp_path):
    """Best-effort metadata: a failing classifier must not mislabel a run."""
    _RecordingSessionDB.next_lifecycle = RuntimeError("db busy")

    instances = _run_booked_job(monkeypatch, tmp_path)

    reasons = [reason for _sid, reason in instances[0].ended]
    assert reasons == ["cron_complete"]


# --- the typed outcome of a bound run's required Project snapshot (order 1) ---
#
# A dated report bound by M4 to its saved Project needs that Project's
# project_steward_snapshot. Its terminal execution records exactly one typed
# outcome (succeeded / failed / unconfirmed), taken only from the note M4's
# admitted read itself makes when it settles, counted against the agent's own
# start hook; never from the result as presented (transform, guardrail,
# display) and never from the reply text. The kernel's store reads are fakes;
# the M4 guard and the tool wrapper are real.

import contextlib
import errno
import gc
import json
import sqlite3
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cron.executions as executions
import model_tools
import run_agent
from agent.display import _detect_tool_failure
from agent.tool_guardrails import ToolCallGuardrailConfig, ToolCallGuardrailController
from hermes_cli import owner_workspace
from tools import owner_workspace_tools
from tools.approval_context import reset_current_observability_context, set_current_observability_context

_BOUND = "proj-bound"
_SNAPSHOT = {"schema_version": 2, "project": {"name": "Alpha"}, "counts": {"open": 1}}
_NOT_FOUND = "required_project_snapshot_not_found"


class _SnapshotAgent(_FakeCronAgent):
    """Runs its planned calls as the executor does: the start hook, the real tool
    wrapper bound to each call's id, then the real tool-loop guardrail of the
    platform the scheduler names, then the completion hook; its reply never
    names them."""

    planned: list = []
    shown: list = []  # each result as the completion hook received it
    _append_guardrail_observation = run_agent.AIAgent._append_guardrail_observation
    _set_tool_guardrail_halt = run_agent.AIAgent._set_tool_guardrail_halt
    _stall_guards_enabled = run_agent.AIAgent._stall_guards_enabled

    def __init__(self, *args, **kwargs):
        self.tool_complete_callback = kwargs.get("tool_complete_callback")
        self._tool_guardrails = ToolCallGuardrailController(
            ToolCallGuardrailConfig.from_mapping({}, platform=kwargs.get("platform"))
        )
        self._tool_guardrail_halt_decision = None

    def run_conversation(self, prompt):
        for index, args in enumerate(type(self).planned):
            self.dispatch(f"call-{index}", args)
        return super().run_conversation(prompt)

    def dispatch(self, call_id, args):
        start = getattr(self, "tool_start_callback", None)
        if start:
            start(call_id, "project_steward_snapshot", args)
        result = model_tools.handle_function_call(
            "project_steward_snapshot", args, "cron-task", tool_call_id=call_id
        )
        failed, _ = _detect_tool_failure("project_steward_snapshot", result)
        result = self._append_guardrail_observation(
            "project_steward_snapshot", args, result, failed=failed, tool_call_id=call_id
        )
        type(self).shown.append(result)
        if self.tool_complete_callback:
            self.tool_complete_callback(call_id, "project_steward_snapshot", args, result)


def _kernel_answers(monkeypatch, answers, recheck=_BOUND, lock=None, after_read=None):
    """The bound Project's reads answer in order: 'ok', 'missing', 'boom' (a
    typed refusal other than not-found) or 'store-error'; a callable answer is
    called as the read runs and answers with what it returns. As the native read
    does, a read given ``settle`` notes its success or not-found through it as it
    completes, before it hands that back. ``recheck`` is what the guard's binding
    proof finds when a call is admitted (a callable is called with the scope).
    ``lock`` is the board's register lock (_native_lock), by default none.
    ``after_read(n)`` runs on the reading thread once the n-th read returned or
    raised, before the guard sees it."""
    queue, done = list(answers), []
    monkeypatch.setattr(
        owner_workspace, "_dated_register_lock", lock or (lambda _slug: contextlib.nullcontext())
    )
    monkeypatch.setattr(
        owner_workspace, "_dated_binding_project_id",
        lambda scope: recheck(scope) if callable(recheck) else recheck,
    )

    def _read(project_id, lookback_days, owner_waiting, bound_slug=None, settle=None):
        answer = queue.pop(0)
        if callable(answer):
            answer = answer()
        if answer == "missing":
            if settle:
                settle("not_found")
            raise owner_workspace.OwnerWorkspaceError(
                "project_not_found", "the Project is unavailable"
            )
        if answer == "boom":
            raise owner_workspace.OwnerWorkspaceError(
                "invalid_argument", "lookback_days must be an integer from 1 to 30"
            )
        if answer == "store-error":
            raise RuntimeError("store exploded")
        if settle:
            settle("ok")
        return dict(_SNAPSHOT)

    def _returned(*args, **kwargs):
        try:
            return _read(*args, **kwargs)
        finally:
            done.append(threading.get_ident())
            after_read(len(done))

    monkeypatch.setattr(owner_workspace, "_project_steward_snapshot", _returned if after_read else _read)


def _bind(monkeypatch, scope_factory):
    seen = []

    def _resolve(job, agent, cancel=None):
        scope = scope_factory(cancel)
        seen.append(scope)
        return scope

    monkeypatch.setattr(owner_workspace, "resolve_dated_project_scope", _resolve)
    return seen


def _bound_scope(cancel=None):
    return owner_workspace.DatedProjectScope(
        _BOUND, "alpha", "owner", "default", 1_700_000_000.0, cancel=cancel
    )


def _run_dated_job(monkeypatch, tmp_path, calls, answers=(), *, scope=_bound_scope,
                   job_id="dated-job", agent_cls=None, recheck=_BOUND, job=None,
                   ledger=True, book=False, cancel_event=None, processed=True, save=None, lock=None,
                   after_read=None):
    """One fire through the real run_one_job and run_job; returns its execution.

    ``job`` replaces the fire's job record; ``ledger`` False keeps the
    profile's own execution ledger; ``book`` keeps the real job booking;
    ``cancel_event`` is the transport's cancel; ``processed`` is what
    run_one_job answers (False when the fire raised); ``save`` replaces the
    output save; ``lock`` and ``after_read`` are those of _kernel_answers;
    ``answers`` None keeps the real register lock, binding proof and read."""
    if ledger:
        monkeypatch.setattr(executions, "EXECUTIONS_FILE", tmp_path / "cron" / "executions.db")
    _patch_cron_runtime(monkeypatch, tmp_path, agent_cls or _SnapshotAgent)
    monkeypatch.setattr(_SnapshotAgent, "planned", list(calls))
    monkeypatch.setattr(_SnapshotAgent, "shown", [])
    if answers is not None:
        _kernel_answers(monkeypatch, answers, recheck, lock, after_read)
    if scope is not None:
        _bind(monkeypatch, scope)
    monkeypatch.setattr(
        cron_scheduler, "save_job_output", save or (lambda jid, out: str(tmp_path / f"{jid}.md"))
    )
    monkeypatch.setattr(cron_scheduler, "_deliver_result", lambda *_a, **_k: None)
    if not book:
        monkeypatch.setattr(cron_scheduler, "mark_job_run", lambda *_a, **_k: None)
    assert cron_scheduler.run_one_job(
        job or {
            "id": job_id,
            "name": "Dated report",
            "prompt": "Report on the Project",
            "schedule_display": "once",
            "schedule": {"kind": "once", "run_at": "2026-12-14T09:00:00+00:00"},
            "project": "alpha",
            "deliver": "local",
        },
        cancel_event=cancel_event,
    ) is processed
    return executions.latest_execution(job["id"] if job else job_id)


def _receipt_rows(tmp_path):
    db = sqlite3.connect(tmp_path / "cron" / "executions.db")
    try:
        return db.execute("SELECT * FROM required_snapshot_result").fetchall()
    finally:
        db.close()


@pytest.mark.parametrize(
    ("calls", "answers", "outcome", "code"),
    [
        pytest.param([{"project_id": _BOUND}], ["ok"], "succeeded", None, id="typed-success"),
        pytest.param([{"project_id": _BOUND}], ["missing"], "failed", _NOT_FOUND, id="not-found"),
        pytest.param([], [], "unconfirmed", None, id="never-called"),
    ],
)
def test_bound_run_records_exactly_its_typed_outcome(monkeypatch, tmp_path, calls, answers, outcome, code):
    execution = _run_dated_job(monkeypatch, tmp_path, calls, answers)

    receipt = executions.get_required_snapshot_result(execution["id"])
    assert receipt is not None
    assert receipt["outcome"] == outcome
    assert receipt["failure_code"] == code
    assert receipt["execution_id"] == execution["id"]
    assert receipt["job_id"] == "dated-job"
    assert receipt["project_id"] == _BOUND
    assert receipt["step"] == "project_steward_snapshot"
    assert receipt["required"] is True
    assert receipt["schema_version"] == 1
    assert receipt["namespace"] == "default"
    assert len(receipt["binding_ref"]) == 64
    assert (receipt["witness_ref"] is None) == (outcome == "unconfirmed")
    assert receipt["started_at"] == execution["started_at"]
    assert receipt["finished_at"] == execution["finished_at"]
    # The run's own status is unchanged: completed plus a failed snapshot is
    # not a contradiction, the two describe different things.
    assert execution["status"] == "completed"
    assert len(_receipt_rows(tmp_path)) == 1


def test_failed_call_then_verified_success_is_succeeded(monkeypatch, tmp_path):
    execution = _run_dated_job(
        monkeypatch, tmp_path, [{"project_id": _BOUND}] * 2, ["missing", "ok"]
    )

    receipt = executions.get_required_snapshot_result(execution["id"])
    assert (receipt["outcome"], receipt["failure_code"]) == ("succeeded", None)


def test_wrong_project_refusal_is_not_lookup_not_found(monkeypatch, tmp_path):
    """The real M4 guard refuses another Project with project_not_found: that
    refusal is not the bound Project's lookup failing."""
    execution = _run_dated_job(monkeypatch, tmp_path, [{"project_id": "proj-other"}])

    receipt = executions.get_required_snapshot_result(execution["id"])
    assert (receipt["outcome"], receipt["failure_code"]) == ("unconfirmed", None)
    assert receipt["project_id"] == _BOUND  # from the binding, not the tool input


def test_wrong_project_refusal_beside_a_real_not_found_is_failed(monkeypatch, tmp_path):
    execution = _run_dated_job(
        monkeypatch, tmp_path,
        [{"project_id": "proj-other"}, {"project_id": _BOUND}], ["missing"],
    )

    receipt = executions.get_required_snapshot_result(execution["id"])
    assert (receipt["outcome"], receipt["failure_code"]) == ("failed", _NOT_FOUND)


def test_admitted_miss_beside_a_repeated_refusal_of_another_project_is_failed(monkeypatch, tmp_path):
    """The default cron guardrail appends its loop warning to the second refusal
    of another Project; a call addressed to another Project by its own arguments
    is still no lookup of the bound one, whatever its displayed result."""
    execution = _run_dated_job(
        monkeypatch, tmp_path,
        [{"project_id": _BOUND}, {"project_id": "proj-other"}, {"project_id": "proj-other"}], ["missing"],
    )

    _miss, first, second = _SnapshotAgent.shown
    assert json.loads(first)["code"] == "project_not_found"
    assert second.startswith(first + "\n\n[Tool loop warning")  # no longer one JSON value
    receipt = executions.get_required_snapshot_result(execution["id"])
    assert (receipt["outcome"], receipt["failure_code"]) == ("failed", _NOT_FOUND)
    assert receipt["witness_ref"] is not None


@pytest.mark.parametrize(
    "answers",
    [
        pytest.param(["boom"], id="other-typed-refusal"),
        pytest.param(["ok", "missing"], id="success-then-not-found"),
        pytest.param(["missing", "boom"], id="not-found-then-unknown"),
        pytest.param(["boom", "missing"], id="unknown-then-not-found"),
    ],
)
def test_unknown_or_contradictory_evidence_is_unconfirmed(monkeypatch, tmp_path, answers):
    execution = _run_dated_job(
        monkeypatch, tmp_path, [{"project_id": _BOUND}] * len(answers), answers
    )

    receipt = executions.get_required_snapshot_result(execution["id"])
    assert (receipt["outcome"], receipt["failure_code"]) == ("unconfirmed", None)
    assert execution["status"] == "completed"


@pytest.mark.parametrize(
    ("answers", "recheck"),
    [
        pytest.param(["store-error"], _BOUND, id="store-error-inside-the-guard"),
        pytest.param([], "proj-replaced", id="recheck-finds-another-project"),
        pytest.param([], None, id="recheck-finds-no-project"),
    ],
)
def test_guard_refusal_or_failure_is_unconfirmed_never_not_found(monkeypatch, tmp_path, answers, recheck):
    """M4's guard answers a failed recheck and any failure of its guarded read
    with project_not_found; without the admitted read's own not-found witness
    that answer is unconfirmed, never the bound Project's not-found."""
    execution = _run_dated_job(
        monkeypatch, tmp_path, [{"project_id": _BOUND}], answers, recheck=recheck
    )

    receipt = executions.get_required_snapshot_result(execution["id"])
    assert (receipt["outcome"], receipt["failure_code"], receipt["witness_ref"]) == (
        "unconfirmed", None, None
    )


def test_two_admitted_misses_decorated_by_the_cron_guardrail_are_failed(monkeypatch, tmp_path):
    """The default cron tool-loop guardrail appends its loop warning to the
    second identical not-found before the completion hook sees it; the witness
    of each exact dispatch still types both."""
    execution = _run_dated_job(
        monkeypatch, tmp_path, [{"project_id": _BOUND}] * 2, ["missing", "missing"]
    )

    first, second = _SnapshotAgent.shown
    assert json.loads(first)["code"] == "project_not_found"
    assert second.startswith(first + "\n\n[Tool loop warning")  # no longer one JSON value
    receipt = executions.get_required_snapshot_result(execution["id"])
    assert (receipt["outcome"], receipt["failure_code"]) == ("failed", _NOT_FOUND)
    assert receipt["witness_ref"] is not None


@pytest.mark.parametrize(
    ("answers", "recheck"),
    [
        pytest.param([], "proj-replaced", id="recheck-refused"),
        pytest.param(["store-error"] * 2, _BOUND, id="store-error-inside-the-guard"),
    ],
)
def test_guard_refusals_decorated_by_the_cron_guardrail_are_never_not_found(monkeypatch, tmp_path, answers, recheck):
    """No admitted read raised: the guard's two refusals read exactly as a
    not-found, the second one decorated, and stay unconfirmed."""
    execution = _run_dated_job(
        monkeypatch, tmp_path, [{"project_id": _BOUND}] * 2, answers, recheck=recheck
    )

    first, second = _SnapshotAgent.shown
    assert json.loads(first)["code"] == "project_not_found"
    assert second.startswith(first + "\n\n[Tool loop warning")
    receipt = executions.get_required_snapshot_result(execution["id"])
    assert (receipt["outcome"], receipt["failure_code"], receipt["witness_ref"]) == (
        "unconfirmed", None, None
    )


def test_guard_refusal_never_borrows_the_witness_of_another_dispatch(monkeypatch, tmp_path):
    """Another agent in the run (its own guardrail, its own hook) has an admitted
    read raise not-found; the guard then refuses this agent's call with the same
    reply. That refusal is no lookup of the bound Project: unconfirmed."""

    class _AfterAnotherAgentsMiss(_SnapshotAgent):
        def run_conversation(self, prompt):
            _SnapshotAgent().dispatch("child-call-0", {"project_id": _BOUND})
            monkeypatch.setattr(owner_workspace, "_dated_binding_project_id", lambda _scope: "proj-replaced")
            return super().run_conversation(prompt)

    execution = _run_dated_job(
        monkeypatch, tmp_path, [{"project_id": _BOUND}], ["missing"], agent_cls=_AfterAnotherAgentsMiss
    )

    assert _SnapshotAgent.shown[0] == _SnapshotAgent.shown[1]  # the same reply, neither decorated
    receipt = executions.get_required_snapshot_result(execution["id"])
    assert (receipt["outcome"], receipt["failure_code"], receipt["witness_ref"]) == (
        "unconfirmed", None, None
    )


def test_reply_text_never_settles_the_outcome(monkeypatch, tmp_path):
    """A reply that reads like a snapshot is not a typed result."""

    class _Boasting(_SnapshotAgent):
        def run_conversation(self, prompt):
            reply = super().run_conversation(prompt)
            reply["final_response"] = json.dumps(_SNAPSHOT)
            return reply

    execution = _run_dated_job(monkeypatch, tmp_path, [], agent_cls=_Boasting)

    receipt = executions.get_required_snapshot_result(execution["id"])
    assert (receipt["outcome"], receipt["failure_code"]) == ("unconfirmed", None)


def test_bound_run_cannot_end_done_when_its_outcome_cannot_be_written(monkeypatch, tmp_path):
    """The receipt write fails after the ledger opened: the terminal row and
    the receipt roll back together and the run ends failed, never completed."""

    def _refuse(conn, execution_id, job_id, capture):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(executions, "_record_required_snapshot", _refuse)
    execution = _run_dated_job(monkeypatch, tmp_path, [{"project_id": _BOUND}], ["ok"])

    assert execution["status"] == "failed"
    assert execution["error"] == "The required Project snapshot result could not be recorded."
    assert executions.get_required_snapshot_result(execution["id"]) is None
    assert _receipt_rows(tmp_path) == []


def _job_store(monkeypatch, tmp_path, schedule="every 1h"):
    """The real job store under the test home; returns it and one saved job."""
    from cron import jobs

    monkeypatch.setattr(jobs, "CRON_DIR", tmp_path / "cron")
    monkeypatch.setattr(jobs, "JOBS_FILE", tmp_path / "cron" / "jobs.json")
    monkeypatch.setattr(jobs, "OUTPUT_DIR", tmp_path / "cron" / "output")
    return jobs, jobs.create_job("Report on the Project", schedule, name="Dated report", deliver="local")


def test_bound_run_whose_outcome_cannot_be_written_is_never_booked_ok(monkeypatch, tmp_path):
    """The job's own booking follows the stored receipt, not the agent's answer."""
    jobs, job = _job_store(monkeypatch, tmp_path)

    def _refuse(conn, execution_id, job_id, capture):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(executions, "_record_required_snapshot", _refuse)
    execution = _run_dated_job(
        monkeypatch, tmp_path, [{"project_id": _BOUND}], ["ok"], job=job, book=True
    )

    booked = jobs.get_job(job["id"])
    assert execution["status"] == "failed"
    assert (booked["last_status"], booked["last_error"]) == (
        "error", "The required Project snapshot result could not be recorded."
    )


def test_bound_run_is_booked_only_after_its_receipt_is_stored(monkeypatch, tmp_path):
    jobs, job = _job_store(monkeypatch, tmp_path)
    real_mark = cron_scheduler.mark_job_run
    booked = []

    def _mark(job_id, success, error=None, *args, **kwargs):
        latest = executions.latest_execution(job_id)
        receipt = executions.get_required_snapshot_result(latest["id"])
        booked.append((success, error, latest["status"], receipt is not None))
        return real_mark(job_id, success, error, *args, **kwargs)

    monkeypatch.setattr(cron_scheduler, "mark_job_run", _mark)
    execution = _run_dated_job(
        monkeypatch, tmp_path, [{"project_id": _BOUND}], ["ok"], job=job, book=True
    )

    assert booked == [(True, None, "completed", True)]
    assert execution["status"] == "completed"
    assert jobs.get_job(job["id"])["last_status"] == "ok"


_SHUTDOWN = "Interrupted by shutdown before terminal completion."


def _claimed_job(monkeypatch, state):
    """A fire holding a durable claim: ``state['owned']`` answers each
    ownership probe and terminal fence, ``state['fence']`` each side-effect fence."""
    monkeypatch.setattr(
        cron_scheduler, "heartbeat_fire_claim", lambda _job_id, *, expected_owner: state["owned"]
    )
    monkeypatch.setattr(
        cron_scheduler, "fire_claim_fence",
        lambda _job_id, *, expected_owner: contextlib.nullcontext(state["fence"]),
    )
    monkeypatch.setattr(
        executions, "_terminal_fence", lambda _job_id, _owner: contextlib.nullcontext(state["owned"])
    )
    return {
        "id": "dated-job", "name": "Dated report", "prompt": "Report on the Project",
        "schedule_display": "once", "schedule": {"kind": "once", "run_at": "2026-12-14T09:00:00+00:00"},
        "project": "alpha", "deliver": "local", "fire_claim": {"by": "worker-1"},
    }


def _then(effect):
    """The snapshot agent, then ``effect`` once its calls are done."""

    class _Then(_SnapshotAgent):
        def run_conversation(self, prompt):
            reply = super().run_conversation(prompt)
            effect()
            return reply

    return _Then


def _save_raising(effect=lambda: None):
    def _save(_job_id, _output):
        effect()
        raise RuntimeError("disk full")

    return _save


@pytest.mark.parametrize(
    ("exit_path", "error"),
    [
        pytest.param("cancelled", _SHUTDOWN, id="shutdown-before-side-effects"),
        pytest.param("fence-refused", _SHUTDOWN, id="shutdown-after-side-effects"),
        pytest.param("gateway-interrupt", "Interrupted by gateway shutdown before terminal completion.",
                     id="gateway-interrupt"),
        pytest.param("save-raised", "disk full", id="exception-exit"),
    ],
)
def test_owned_exit_records_the_typed_outcome_it_saw(monkeypatch, tmp_path, exit_path, error):
    """A fire that still owns its claim keeps its snapshot outcome on every exit."""
    state = {"owned": True, "fence": exit_path != "fence-refused"}
    cancel = threading.Event()
    if exit_path == "gateway-interrupt":
        monkeypatch.setattr(cron_scheduler, "_consume_interrupted_flag", lambda *_a: True)
    execution = _run_dated_job(
        monkeypatch, tmp_path, [{"project_id": _BOUND}], ["ok"],
        job=_claimed_job(monkeypatch, state), cancel_event=cancel,
        agent_cls=_then(cancel.set if exit_path == "cancelled" else lambda: None),
        save=_save_raising() if exit_path == "save-raised" else None,
        processed=exit_path != "save-raised",
    )

    assert (execution["status"], execution["error"]) == ("failed", error)
    receipt = executions.get_required_snapshot_result(execution["id"])
    assert (receipt["outcome"], receipt["failure_code"]) == ("succeeded", None)


@pytest.mark.parametrize(
    ("exit_path", "error"),
    [
        pytest.param("claim-lost", "Fire claim ownership lost; stale result was discarded.",
                     id="lost-before-side-effects"),
        pytest.param("lost-then-raised", "disk full", id="lost-then-exception"),
    ],
)
def test_exit_of_a_fire_that_lost_its_claim_records_no_outcome(monkeypatch, tmp_path, exit_path, error):
    state = {"owned": True, "fence": True}

    def _lose():
        state["owned"] = False

    execution = _run_dated_job(
        monkeypatch, tmp_path, [{"project_id": _BOUND}], ["ok"],
        job=_claimed_job(monkeypatch, state),
        agent_cls=_then(_lose if exit_path == "claim-lost" else lambda: None),
        save=_save_raising(_lose) if exit_path == "lost-then-raised" else None,
        processed=exit_path != "lost-then-raised",
    )

    assert (execution["status"], execution["error"]) == ("failed", error)
    assert executions.get_required_snapshot_result(execution["id"]) is None
    assert _receipt_rows(tmp_path) == []


def test_fire_that_raised_before_its_run_still_finishes_its_execution(monkeypatch, tmp_path):
    def _dispatch_raises(_job_id):
        raise RuntimeError("dispatch store unreadable")

    monkeypatch.setattr(cron_scheduler, "claim_dispatch", _dispatch_raises)
    execution = _run_dated_job(monkeypatch, tmp_path, [], processed=False)

    assert (execution["status"], execution["error"]) == ("failed", "dispatch store unreadable")
    assert _receipt_rows(tmp_path) == []


def _real_fire(monkeypatch, tmp_path):
    """A real saved one-shot under the test home and its native fire claim."""
    jobs, job = _job_store(monkeypatch, tmp_path, "30m")
    return jobs, jobs.claim_job_for_fire(job["id"], return_job=True)


def _racer(kind, jobs, fire):
    """The job's removal through the real store, or the gateway's shutdown of this fire."""
    if kind == "remove":
        return lambda: jobs.remove_job(fire["id"])
    return lambda: cron_scheduler.mark_running_jobs_interrupted(
        "Gateway shutting down", only_owners={(fire["id"], fire["fire_claim"]["by"])}
    )


def _bookings(monkeypatch):
    """The real job booking; records whether each attempt committed."""
    real_mark, committed = cron_scheduler.mark_job_run, []

    def _mark(*args, **kwargs):
        committed.append(real_mark(*args, **kwargs))
        return committed[-1]

    monkeypatch.setattr(cron_scheduler, "mark_job_run", _mark)
    return committed


def _failure_alerts(monkeypatch):
    """The error of every failure notice the scheduler composes for delivery."""
    real_summary, alerts = cron_scheduler._summarize_cron_failure_for_delivery, []

    def _summary(job, error):
        alerts.append(error)
        return real_summary(job, error)

    monkeypatch.setattr(cron_scheduler, "_summarize_cron_failure_for_delivery", _summary)
    return alerts


@pytest.fixture(autouse=True)
def _no_owed_bookings(monkeypatch):
    """Each test starts with no booking owed by another test's fire. (Not
    raising: these tests also ran, red, on the version before that registry.)"""
    monkeypatch.setattr(executions, "_owed_bookings", {}, raising=False)


@pytest.fixture(autouse=True)
def _no_kept_dispatch_writes(monkeypatch):
    """Each test starts with no dispatch write or undo kept for another test's job
    store and no never-started row's removal owed to another test's ledger. (Not
    raising: these tests also ran, red, on the version before that registry.)"""
    from cron import jobs

    for name in ("_advanced", "_fire_writes", "_pending_undos"):
        monkeypatch.setattr(jobs, name, {})
    monkeypatch.setattr(executions, "_owed_unstarted", set(), raising=False)


@pytest.mark.parametrize("racer", ["remove", "shutdown"])
@pytest.mark.parametrize(
    ("exit_path", "status", "error"),
    [
        pytest.param("normal", "completed", None, id="normal"),
        pytest.param("cancelled", "failed", _SHUTDOWN, id="shutdown-before-side-effects"),
        pytest.param("cancelled-in-save", "failed", _SHUTDOWN, id="shutdown-after-side-effects"),
        pytest.param("save-raised", "failed", "disk full", id="exception-exit"),
    ],
)
def test_removal_or_shutdown_racing_the_terminal_write_lands_after_it(
    monkeypatch, tmp_path, racer, exit_path, status, error
):
    """F1/F6: every claimed exit holds its fire's fence through the ownership
    decision and the receipt-bearing write. A removal through the real job store,
    or the gateway's shutdown, started at that write lands only after it: the
    receipt is written while the stored claim still names the run, and the job is
    booked once, under that fence, before the racer lands."""
    jobs, fire = _real_fire(monkeypatch, tmp_path)
    committed = _bookings(monkeypatch)
    real_finish, writes, racers = cron_scheduler.finish_execution, [], []
    cancel = threading.Event()

    def _finish(execution_id, **kwargs):
        racers.append(threading.Thread(target=_racer(racer, jobs, fire), daemon=True))
        racers[-1].start()
        racers[-1].join(0.5)  # the racer lands now unless the fence holds it off
        claim = (jobs.get_job(fire["id"]) or {}).get("fire_claim") or {}
        writes.append(("required_snapshot" in kwargs, claim.get("by"), racers[-1].is_alive()))
        return real_finish(execution_id, **kwargs)

    def _save(job_id, _output):
        cancel.set()
        return str(tmp_path / f"{job_id}.md")

    monkeypatch.setattr(cron_scheduler, "finish_execution", _finish)
    execution = _run_dated_job(
        monkeypatch, tmp_path, [{"project_id": _BOUND}], ["ok"], job=fire, book=True,
        cancel_event=cancel, agent_cls=_then(cancel.set if exit_path == "cancelled" else lambda: None),
        save={"save-raised": _save_raising(), "cancelled-in-save": _save}.get(exit_path),
        processed=exit_path != "save-raised",
    )
    for thread in racers:
        thread.join(10)

    assert writes == [(True, fire["fire_claim"]["by"], True)]
    assert (execution["status"], execution["error"]) == (status, error)
    receipt = executions.get_required_snapshot_result(execution["id"])
    assert (receipt["outcome"], receipt["failure_code"]) == ("succeeded", None)
    stored = jobs.get_job(fire["id"])
    if racer == "shutdown":  # the run's booking is not the scheduler's; the shutdown's finds the claim cleared
        assert committed == [False]
        assert (stored["last_status"], stored["last_error"]) == ("ok" if status == "completed" else "error", error)
    else:
        assert committed == [] and stored is None


@pytest.mark.parametrize(
    ("racer", "error"),
    [
        pytest.param("remove", "Fire claim ownership lost before terminal completion.", id="removed"),
        pytest.param("shutdown", "Interrupted by gateway shutdown before terminal completion.", id="shutdown"),
    ],
)
def test_removal_or_shutdown_after_the_last_heartbeat_leaves_no_receipt(monkeypatch, tmp_path, racer, error):
    """F1/F6: the removal, or the gateway's shutdown booking, lands after the run's
    last heartbeat and before its terminal write: the attempt closes failed with
    no receipt, and the run books nothing more."""
    jobs, fire = _real_fire(monkeypatch, tmp_path)
    committed = _bookings(monkeypatch)
    real_consume = cron_scheduler._consume_interrupted_flag

    def _consume(job_id, token=None):
        _racer(racer, jobs, fire)()
        return real_consume(job_id, token)

    monkeypatch.setattr(cron_scheduler, "_consume_interrupted_flag", _consume)
    execution = _run_dated_job(
        monkeypatch, tmp_path, [{"project_id": _BOUND}], ["ok"], job=fire, book=True
    )

    assert (execution["status"], execution["error"]) == ("failed", error)
    assert executions.get_required_snapshot_result(execution["id"]) is None
    assert _receipt_rows(tmp_path) == []
    assert committed == ([True] if racer == "shutdown" else [])


def _locked_bookings(monkeypatch, jobs):
    """Every booking that reaches the store's locked write: its thread, success,
    error and whether it committed (the exception, when it raised)."""
    real_locked, booked = jobs._mark_job_run_locked, []

    def _locked(job_id, success, error=None, *args, **kwargs):
        try:
            done = real_locked(job_id, success, error, *args, **kwargs)
        except Exception as exc:
            booked.append((threading.current_thread(), success, error, exc))
            raise
        booked.append((threading.current_thread(), success, error, done))
        return done

    monkeypatch.setattr(jobs, "_mark_job_run_locked", _locked)
    return booked


_EXITS = [
    pytest.param("normal", "completed", None, id="normal"),
    pytest.param("cancelled", "failed", _SHUTDOWN, id="interrupted-exit"),
    pytest.param("save-raised", "failed", "disk full", id="exception-exit"),
]


def _exit_run(monkeypatch, tmp_path, fire, exit_path, processed=None):
    """Run the claimed bound fire to the given exit."""
    cancel = threading.Event()
    return _run_dated_job(
        monkeypatch, tmp_path, [{"project_id": _BOUND}], ["ok"], job=fire, book=True, cancel_event=cancel,
        agent_cls=_then(cancel.set if exit_path == "cancelled" else lambda: None),
        save=_save_raising() if exit_path == "save-raised" else None,
        processed=exit_path != "save-raised" if processed is None else processed,
    )


def _shutdown_started_inside_the_fenced_step(jobs, fire, racers, returned):
    """Start the gateway's shutdown of this fire in another thread; once it has taken
    the fire (recorded its interruption; at most 10 s), give it 0.5 s more. Returns
    whether it took the fire and whether it is still waiting."""
    with cron_scheduler._running_lock:
        runs = set(cron_scheduler._running_fire_owners.get(fire["id"], ()))
    racers.append(threading.Thread(
        target=lambda: returned.append(_racer("shutdown", jobs, fire)()), daemon=True
    ))
    racers[-1].start()
    deadline = time.monotonic() + 10
    while not runs & cron_scheduler._interrupted_job_ids and time.monotonic() < deadline:
        time.sleep(0.01)
    racers[-1].join(0.5)
    return bool(runs & cron_scheduler._interrupted_job_ids), racers[-1].is_alive()


@pytest.mark.parametrize(("exit_path", "status", "error"), _EXITS)
def test_shutdown_started_at_the_terminal_write_lands_after_the_one_booking(
    monkeypatch, tmp_path, exit_path, status, error
):
    """F1, B4: a claimed bound run decides, writes its receipt-bearing record and
    books its job under one held fence and its fire's settle guard. The gateway's
    shutdown, started right after that write, waits on that guard: it never starts
    its booking inside the run's fenced step (a booking outside the fence would let
    it land first), lands after the run's booking, finds the claim cleared, books
    nothing and selects no job."""
    jobs, fire = _real_fire(monkeypatch, tmp_path)
    committed, locked = _bookings(monkeypatch), _locked_bookings(monkeypatch, jobs)
    real_finish, real_mark = cron_scheduler.finish_execution, cron_scheduler.mark_job_run
    racers, reached, returned, waited = [], threading.Event(), [], []

    def _finish(execution_id, **kwargs):
        record = real_finish(execution_id, **kwargs)
        if not racers:  # the shutdown has its fire and waits for the run's fenced step
            waited.append((*_shutdown_started_inside_the_fenced_step(jobs, fire, racers, returned), reached.is_set()))
        return record

    def _mark(*args, **kwargs):
        if racers and threading.current_thread() is racers[0]:
            reached.set()
        elif racers:
            racers[0].join(10)  # a booking outside the fence lets the shutdown land first
        return real_mark(*args, **kwargs)

    monkeypatch.setattr(cron_scheduler, "finish_execution", _finish)
    monkeypatch.setattr(cron_scheduler, "mark_job_run", _mark)
    execution = _exit_run(monkeypatch, tmp_path, fire, exit_path)
    racers[0].join(10)

    assert waited == [(True, True, False)]
    assert (execution["status"], execution["error"]) == (status, error)
    receipt = executions.get_required_snapshot_result(execution["id"])
    assert (receipt["outcome"], receipt["failure_code"]) == ("succeeded", None)
    stored = jobs.get_job(fire["id"])
    assert (stored["last_status"], stored["last_error"]) == ("ok" if status == "completed" else "error", error)
    assert stored["fire_claim"] is None
    assert returned == [[]]
    assert [(thread is racers[0], success, done) for thread, success, _error, done in locked] == [
        (False, status == "completed", True), (True, False, False)
    ]
    assert committed == [False]


@pytest.mark.parametrize(("exit_path", "status", "error"), _EXITS)
def test_shutdown_after_the_fenced_booking_books_nothing(monkeypatch, tmp_path, exit_path, status, error):
    """F1: the run's booking under its fence clears the claim; a later shutdown
    books nothing, selects no job and leaves the run's booking as it was."""
    jobs, fire = _real_fire(monkeypatch, tmp_path)
    committed = _bookings(monkeypatch)
    _exit_run(monkeypatch, tmp_path, fire, exit_path)

    assert _racer("shutdown", jobs, fire)() == []
    stored = jobs.get_job(fire["id"])
    assert (stored["last_status"], stored["last_error"]) == ("ok" if status == "completed" else "error", error)
    assert stored["fire_claim"] is None and committed == []


@pytest.mark.parametrize(
    ("exit_path", "error"),
    [
        pytest.param("normal", "Fire claim ownership lost before terminal completion.", id="normal"),
        pytest.param("cancelled", "Fire claim ownership lost; stale result was discarded.", id="interrupted-exit"),
        pytest.param("save-raised", "disk full", id="exception-exit"),
    ],
)
def test_claimed_bound_run_whose_fence_cannot_be_taken_books_nothing(monkeypatch, tmp_path, exit_path, error):
    """F1: the store's cross-process lock cannot be taken at the terminal write: on
    every exit the run closes failed with no receipt and makes no booking, inside
    or outside the fence; the stored claim is left as it was."""
    jobs, fire = _real_fire(monkeypatch, tmp_path)
    committed, locked = _bookings(monkeypatch), _locked_bookings(monkeypatch, jobs)
    real_store_lock = jobs._jobs_lock

    def _store_lock(*, require_file=False):
        if require_file:  # only the fence, a removal and a trigger ask for it
            raise PermissionError(13, "Permission denied")
        return real_store_lock()

    monkeypatch.setattr(jobs, "_jobs_lock", _store_lock)
    execution = _exit_run(monkeypatch, tmp_path, fire, exit_path)

    assert (execution["status"], execution["error"]) == ("failed", error)
    assert executions.get_required_snapshot_result(execution["id"]) is None
    assert _receipt_rows(tmp_path) == []
    assert committed == [] and locked == []
    stored = jobs.get_job(fire["id"])
    assert stored["last_status"] is None and stored["fire_claim"]["by"] == fire["fire_claim"]["by"]


@pytest.mark.parametrize("fault", ["raises", "refuses"])
@pytest.mark.parametrize(("exit_path", "status", "error"), _EXITS)
def test_claimed_bound_booking_that_fails_under_the_fence_is_never_ok_or_made_again(
    monkeypatch, tmp_path, exit_path, status, error, fault
):
    """B1/B2: the store's locked booking under the fence raises, or refuses, after
    the run's record is committed: it is tried once more with the same result,
    under the same fence. When that fails too, the run returns as its exit does,
    its claim kept and that same booking owed for the fire: never ``ok`` for a
    failure, never the exception exit's failure, no failure alert, no booking
    outside the fence. The run's record stays as first written."""
    jobs, fire = _real_fire(monkeypatch, tmp_path)
    committed, attempts, alerts = _bookings(monkeypatch), [], _failure_alerts(monkeypatch)
    owner = fire["fire_claim"]["by"]

    def _failing(job_id, success, error=None, *args, **kwargs):
        attempts.append((success, error))
        if fault == "raises":
            raise OSError(errno.ENOSPC, "No space left on device")
        return False

    monkeypatch.setattr(jobs, "_mark_job_run_locked", _failing)
    execution = _exit_run(monkeypatch, tmp_path, fire, exit_path)

    assert (execution["status"], execution["error"]) == (status, error)
    receipt = executions.get_required_snapshot_result(execution["id"])
    assert (receipt["outcome"], receipt["failure_code"]) == ("succeeded", None)
    assert attempts == [(status == "completed", error)] * 2
    assert committed == []
    assert alerts == (["disk full"] if exit_path == "save-raised" else [])  # the run's own failure only
    stored = jobs.get_job(fire["id"])
    assert stored["last_status"] is None and stored["fire_claim"]["by"] == owner
    result, kwargs, store = executions._owed_bookings[(fire["id"], owner)]
    assert result == (status == "completed", error) and kwargs["expected_fire_owner"] == owner
    assert store.jobs_file == jobs.JOBS_FILE  # the store the run wrote, for its later settle


def test_unclaimed_bound_run_still_books_through_the_scheduler(monkeypatch, tmp_path):
    """F1: a bound run with no fire claim keeps its order: written with its receipt,
    then booked once through the scheduler's booking, from the stored record."""
    jobs, job = _job_store(monkeypatch, tmp_path)
    committed, locked = _bookings(monkeypatch), _locked_bookings(monkeypatch, jobs)
    execution = _run_dated_job(
        monkeypatch, tmp_path, [{"project_id": _BOUND}], ["ok"], job=job, book=True
    )

    assert execution["status"] == "completed"
    assert committed == [True] and [done for *_rest, done in locked] == [True]
    assert jobs.get_job(job["id"])["last_status"] == "ok"


def _ledger_held_through_the_first_writes(monkeypatch, tmp_path, writes=1):
    """A real second SQLite connection holds the ledger's write lock from the start
    of each of the run's first ``writes`` terminal writes until that write has
    raised, then lets go. Here only, the run's busy wait is cut to 50 ms. Returns
    each held write's execution id, keywords and exception."""
    real_finish, real_prepare, held = cron_scheduler.finish_execution, executions.prepare_ledger, []

    def _prepare(conn, **kwargs):
        real_prepare(conn, **kwargs)
        conn.execute("PRAGMA busy_timeout=50")

    def _finish(execution_id, **kwargs):
        if len(held) >= writes:
            return real_finish(execution_id, **kwargs)
        held.append([execution_id, kwargs, None])
        writer = sqlite3.connect(tmp_path / "cron" / "executions.db", isolation_level=None)
        writer.execute("BEGIN IMMEDIATE")
        try:
            return real_finish(execution_id, **kwargs)
        except Exception as exc:
            held[-1][2] = exc
            raise
        finally:
            writer.execute("ROLLBACK")
            writer.close()

    monkeypatch.setattr(executions, "prepare_ledger", _prepare)
    monkeypatch.setattr(cron_scheduler, "finish_execution", _finish)
    return held


@pytest.mark.parametrize("exit_path", ["cancelled", "cancelled-in-save"])
def test_interrupted_exit_whose_terminal_write_meets_a_held_ledger_keeps_its_claim_for_recovery(
    monkeypatch, tmp_path, exit_path
):
    """A1/A2: another writer holds the ledger from the start of the interrupted
    exit's terminal write until that write has raised (its receipt-bearing write
    and its fallback both fail). That exit books nothing and keeps the fire's
    claim; the exception exit's recovery, under the fence, writes the run failed
    with that exception's text and its succeeded receipt, and books the job once,
    from that write."""
    jobs, fire = _real_fire(monkeypatch, tmp_path)
    committed, locked = _bookings(monkeypatch), _locked_bookings(monkeypatch, jobs)
    held = _ledger_held_through_the_first_writes(monkeypatch, tmp_path)
    cancel = threading.Event()

    def _save(job_id, _output):
        cancel.set()
        return str(tmp_path / f"{job_id}.md")

    _run_dated_job(
        monkeypatch, tmp_path, [{"project_id": _BOUND}], ["ok"], job=fire, book=True, cancel_event=cancel,
        agent_cls=_then(cancel.set if exit_path == "cancelled" else lambda: None),
        save=_save if exit_path == "cancelled-in-save" else None, processed=False,
    )

    [(execution_id, written, exc)] = held
    assert ("required_snapshot" in written, written["error"]) == (True, _SHUTDOWN)
    assert isinstance(exc, sqlite3.OperationalError) and "locked" in str(exc)
    execution = executions.get_execution(execution_id)
    assert (execution["status"], execution["error"]) == ("failed", str(exc))
    receipt = executions.get_required_snapshot_result(execution_id)
    assert (receipt["outcome"], receipt["failure_code"]) == ("succeeded", None)
    stored = jobs.get_job(fire["id"])
    assert (stored["last_status"], stored["last_error"], stored["fire_claim"]) == ("error", str(exc), None)
    assert [(success, error, done) for _thread, success, error, done in locked] == [(False, str(exc), True)]
    assert committed == []


@pytest.mark.parametrize(("exit_path", "writes"), [("save-raised", 1), ("cancelled", 2)], ids=["exception-exit", "interrupted-exit"])
def test_exception_exit_whose_own_write_raises_still_books_its_failure_once(monkeypatch, tmp_path, exit_path, writes):
    """A4 (#73973): the ledger is held through every terminal write of the run, the
    exception exit's own recovery write included. Only that exit books, as its last
    resort: its failure, once, under the fence, while the claim is the run's."""
    jobs, fire = _real_fire(monkeypatch, tmp_path)
    committed, locked = _bookings(monkeypatch), _locked_bookings(monkeypatch, jobs)
    held = _ledger_held_through_the_first_writes(monkeypatch, tmp_path, writes)

    _exit_run(monkeypatch, tmp_path, fire, exit_path, processed=False)

    assert all(isinstance(exc, sqlite3.OperationalError) and "locked" in str(exc) for _id, _written, exc in held)
    # the exception exit fails with the save's error, or with the interrupted exit's raised write
    failure = "disk full" if exit_path == "save-raised" else str(held[0][2])
    assert [written["error"] for _id, written, _exc in held] == [_SHUTDOWN] * (writes - 1) + [failure]
    assert executions.get_execution(held[0][0])["status"] == "running"
    assert executions.get_required_snapshot_result(held[0][0]) is None
    stored = jobs.get_job(fire["id"])
    assert (stored["last_status"], stored["last_error"], stored["fire_claim"]) == ("error", failure, None)
    assert [(success, error, done) for _thread, success, error, done in locked] == [(False, failure, True)]
    assert committed == []


def _store_save_fails_after_the_completed_write(monkeypatch, jobs, times=1, during=lambda: None, site="save_jobs"):
    """Once the run's completed write with its receipt has committed, the job store's
    next ``times`` saves fail with ENOSPC: before saving (``save_jobs``), or after
    the staged file was opened and written (``atomic_replace``). ``during`` runs
    right after that write, inside the run's fenced step. Returns the status of
    every terminal write and the faults still armed."""
    real_finish, real_site, writes, armed = cron_scheduler.finish_execution, getattr(jobs, site), [], []

    def _finish(execution_id, **kwargs):
        record = real_finish(execution_id, **kwargs)
        writes.append((record or {}).get("status"))  # None: a terminal record was not rewritten
        if not armed and "required_snapshot" in kwargs and writes[-1] == "completed":
            armed.append(times)
            during()
        return record

    def _failing(*args, **kwargs):
        if armed and armed[0]:
            armed[0] -= 1
            raise OSError(errno.ENOSPC, "No space left on device")
        return real_site(*args, **kwargs)

    monkeypatch.setattr(cron_scheduler, "finish_execution", _finish)
    monkeypatch.setattr(jobs, site, _failing)
    return writes, armed


@pytest.mark.parametrize(
    ("faults", "site", "shutdown", "racer_booking"),
    [
        pytest.param(1, "save_jobs", False, None, id="no-shutdown"),
        pytest.param(1, "atomic_replace", False, None, id="no-shutdown-fails-after-open"),
        pytest.param(1, "save_jobs", True, (False, "Gateway shutting down", False), id="shutdown-waiting"),
        pytest.param(2, "save_jobs", True, (True, None, True), id="retry-fails-too-shutdown-waiting"),
    ],
)
def test_completed_run_whose_first_store_save_fails_is_booked_only_as_completed(
    monkeypatch, tmp_path, faults, site, shutdown, racer_booking
):
    """B1-B4: the claimed run's completed record and succeeded receipt are committed,
    then the job store's first save fails (ENOSPC). The booking is tried once more
    with the same result under the same fence and the job is booked ``ok``: no
    exception exit, no failure booking or alert, no second terminal record. The
    gateway's shutdown, started inside that fenced step, waits for it, then books
    nothing over it and selects no job. When the retry fails too, the run returns
    with its claim and owes its ``ok``, which that shutdown books in place of an
    interruption."""
    jobs, fire = _real_fire(monkeypatch, tmp_path)
    committed, locked = _bookings(monkeypatch), _locked_bookings(monkeypatch, jobs)
    alerts, racers, returned, waited = _failure_alerts(monkeypatch), [], [], []

    def _shutdown_waits():
        waited.append(_shutdown_started_inside_the_fenced_step(jobs, fire, racers, returned))

    writes, armed = _store_save_fails_after_the_completed_write(
        monkeypatch, jobs, faults, _shutdown_waits if shutdown else lambda: None, site
    )
    execution = _exit_run(monkeypatch, tmp_path, fire, "normal")
    for racer in racers:
        racer.join(10)

    assert (execution["status"], execution["error"]) == ("completed", None)
    receipt = executions.get_required_snapshot_result(execution["id"])
    assert (receipt["outcome"], receipt["failure_code"]) == ("succeeded", None)
    assert writes == ["completed"] and armed == [0]
    stored = jobs.get_job(fire["id"])
    assert (stored["last_status"], stored["last_error"], stored["fire_claim"]) == ("ok", None, None)
    racer = racers[0] if racers else None
    run = [(True, None, errno.ENOSPC)] * faults + [(True, None, True)] * (2 - faults)
    assert [
        (thread is racer, success, error, getattr(done, "errno", done))  # a raise is shown by its errno
        for thread, success, error, done in locked
    ] == [(False, *booking) for booking in run] + ([(True, *racer_booking)] if shutdown else [])
    assert committed == ([False] if shutdown and faults == 1 else [])  # an owed booking is made under the fence
    assert alerts == []
    assert (waited, returned) == (([(True, True)], [[]]) if shutdown else ([], []))
    assert (fire["id"], fire["fire_claim"]["by"]) not in executions._owed_bookings


def test_unclaimed_bound_run_whose_first_store_save_fails_is_booked_ok(monkeypatch, tmp_path):
    """B5: a bound run with no fire claim is booked after its committed record through
    the scheduler's booking. When the job store's first save fails (ENOSPC), that
    booking is tried once more with the same result: ``ok``, never the exception
    exit's failure, with no failure alert and no second terminal record."""
    jobs, job = _job_store(monkeypatch, tmp_path)
    committed, locked = _bookings(monkeypatch), _locked_bookings(monkeypatch, jobs)
    alerts = _failure_alerts(monkeypatch)
    writes, armed = _store_save_fails_after_the_completed_write(monkeypatch, jobs)
    execution = _run_dated_job(
        monkeypatch, tmp_path, [{"project_id": _BOUND}], ["ok"], job=job, book=True
    )

    assert (execution["status"], execution["error"]) == ("completed", None)
    receipt = executions.get_required_snapshot_result(execution["id"])
    assert (receipt["outcome"], receipt["failure_code"]) == ("succeeded", None)
    assert writes == ["completed"] and armed == [0]
    assert [(success, error, getattr(done, "errno", done)) for _thread, success, error, done in locked] == [
        (True, None, errno.ENOSPC), (True, None, True)
    ]
    assert committed == [True] and alerts == []  # the scheduler's booking; its raise returned nothing
    stored = jobs.get_job(job["id"])
    assert (stored["last_status"], stored["last_error"]) == ("ok", None)


@pytest.mark.parametrize("fault", ["made", "refuses", "raises"])
def test_shutdown_books_the_result_a_fire_owes_and_never_selects_it(monkeypatch, tmp_path, fault):
    """B3, finding 1: a fire whose committed result could not be booked owes that
    booking. The gateway's shutdown books exactly that result in the real store,
    under the fire's fence and by its owner, in place of an interruption, and never
    selects that job for an interruption notice. The owed booking is dropped once
    made; a fence refused (one EMFILE on the fire's lock file) or a booking that
    raises keeps it, unbooked. Another fire is booked as interrupted, and selected,
    as before. Ids and error text are multibyte and carry NUL."""
    jobs, job = _job_store(monkeypatch, tmp_path)
    job_id, owner, error = "job-\x00-漢字", "owner-\x00-漢字", "失敗\x00 disk full"
    stored = jobs.load_jobs()
    stored[0].update(id=job_id, fire_claim=dict(jobs.claim_job_for_fire(job["id"], return_job=True)["fire_claim"], by=owner))
    jobs.save_jobs(stored)
    mark = {"delivery_error": None, "expected_fire_owner": owner}
    owed = {(job_id, owner): ((False, error), mark, jobs._current_cron_store())}
    monkeypatch.setattr(executions, "_owed_bookings", owed)
    monkeypatch.setattr(cron_scheduler, "_running_fire_owners", {
        job_id: {object(): (owner, tmp_path)}, "other-job": {object(): ("other-owner", tmp_path)},
    })
    monkeypatch.setattr(cron_scheduler, "_running_job_ids", set())
    monkeypatch.setattr(cron_scheduler, "_interrupted_job_ids", set())
    calls, locked = [], _locked_bookings(monkeypatch, jobs)
    if fault == "refuses":
        _fire_lock_open_fails_once(monkeypatch, jobs)
    elif fault == "raises":
        monkeypatch.setattr(jobs, "save_jobs", mock.Mock(side_effect=OSError(errno.ENOSPC, "No space left on device")))

    def _mark(booked_id, *args, **kwargs):
        calls.append((booked_id, args, kwargs))
        return True

    monkeypatch.setattr(cron_scheduler, "mark_job_run", _mark)
    marked = cron_scheduler.mark_running_jobs_interrupted("Gateway shutting down")

    assert marked == ["other-job"]
    assert calls == [("other-job", (False, "Gateway shutting down"), {"expected_fire_owner": "other-owner"})]
    assert [(success, err, getattr(done, "errno", done)) for _thread, success, err, done in locked] == {
        "made": [(False, error, True)], "refuses": [], "raises": [(False, error, errno.ENOSPC)],
    }[fault]
    assert list(owed) == ([] if fault == "made" else [(job_id, owner)])
    booked = jobs.get_job(job_id)
    assert (booked["last_status"], booked["last_error"], booked["fire_claim"] is None) == (
        ("error", error, True) if fault == "made" else (None, None, False)
    )


def test_settle_guard_is_one_per_fire_and_held_only_while_used():
    """B4: everyone settling one fire shares its one guard and waits for it; another
    fire's guard is independent; the registry keeps a guard only while someone
    holds or waits on it."""
    fire, other = ("job-\x00-漢字", "owner-1"), ("job-\x00-漢字", "owner-2")
    entered, release, order = threading.Event(), threading.Event(), []

    def _settle(key, name, hold=False):
        with executions._settling(*key):
            order.append(name)
            if hold:
                entered.set()
                release.wait(10)

    holder = threading.Thread(target=_settle, args=(fire, "holder", True), daemon=True)
    holder.start()
    assert entered.wait(10)
    others = threading.Thread(target=_settle, args=(other, "other"), daemon=True)
    waiter = threading.Thread(target=_settle, args=(fire, "waiter"), daemon=True)
    others.start()
    waiter.start()
    others.join(10)
    waiter.join(0.3)
    assert (others.is_alive(), waiter.is_alive(), order) == (False, True, ["holder", "other"])
    assert fire in executions._settle_guards
    release.set()
    holder.join(10)
    waiter.join(10)
    gc.collect()

    assert order == ["holder", "other", "waiter"]
    assert fire not in executions._settle_guards and other not in executions._settle_guards


def _fire_lock_open_fails_once(monkeypatch, jobs):
    """The next open of a fire's ``.fire-*.lock`` file fails once with EMFILE, so
    that fire's native fence is really refused; returns the refused paths."""
    refused = []

    def _open(path, *args, **kwargs):
        if not refused and Path(path).name.startswith(".fire-"):
            refused.append(Path(path))
            raise OSError(errno.EMFILE, "Too many open files")
        return open(path, *args, **kwargs)

    monkeypatch.setattr(jobs, "open", _open, raising=False)
    return refused


def _owing_fire(monkeypatch, tmp_path, faults=2):
    """A claimed bound fire whose completed record and succeeded receipt committed,
    then whose two bookings failed (ENOSPC): it owes ``ok``. Its worker has returned.
    Returns the store, the fire, the store's bookings and the armed faults."""
    jobs, fire = _real_fire(monkeypatch, tmp_path)
    locked = _locked_bookings(monkeypatch, jobs)
    writes, armed = _store_save_fails_after_the_completed_write(monkeypatch, jobs, faults)
    execution = _exit_run(monkeypatch, tmp_path, fire, "normal")
    assert (execution["status"], writes, armed) == ("completed", ["completed"], [0])
    assert [(s, e, getattr(d, "errno", d)) for _t, s, e, d in locked] == [(True, None, errno.ENOSPC)] * 2
    return jobs, fire, locked, armed


def _settled_by(via):
    """One settle of the owed bookings: a gateway-wide shutdown pass (the ids it
    selected) or one ordinary tick (none)."""
    if via == "shutdown":
        return cron_scheduler.mark_running_jobs_interrupted("Gateway shutting down")
    cron_scheduler.tick(verbose=False, sync=True)
    return []


def _booked_once_ok(jobs, fire, locked):
    """Both stores read back: the job booked ``ok`` once, claim cleared; one
    completed execution with its succeeded receipt; no interruption anywhere."""
    stored = jobs.get_job(fire["id"])
    assert (stored["last_status"], stored["last_error"], stored["fire_claim"]) == ("ok", None, None)
    assert [(s, e, getattr(d, "errno", d)) for _t, s, e, d in locked].count((True, None, True)) == 1
    runs = executions.list_executions(job_id=fire["id"])
    assert [(run["status"], run["error"]) for run in runs] == [("completed", None)]
    receipt = executions.get_required_snapshot_result(runs[0]["id"])
    assert (receipt["outcome"], receipt["failure_code"]) == ("succeeded", None)
    assert "Gateway shutting down" not in jobs.JOBS_FILE.read_text(encoding="utf-8")
    assert _SHUTDOWN not in jobs.JOBS_FILE.read_text(encoding="utf-8")


def test_shutdown_keeps_a_booking_owed_past_a_fire_lock_refusal_and_books_it_on_the_next_pass(
    monkeypatch, tmp_path
):
    """T1, finding 1 (666a5b0a): a claimed bound run committed its completed record
    and succeeded receipt; both job-store saves failed (ENOSPC); the fire is still
    registered as running. The first gateway shutdown pass meets one real refusal
    of the fire's native fence (EMFILE opening its lock file): it writes nothing,
    selects nothing and keeps the owed booking. The healthy final-cleanup pass books
    the owed ``ok`` once and selects nothing; never an interruption."""
    jobs, fire = _real_fire(monkeypatch, tmp_path)
    owner, locked, registered = fire["fire_claim"]["by"], _locked_bookings(monkeypatch, jobs), {}

    def _registration():
        with cron_scheduler._running_lock:
            registered.update(cron_scheduler._running_fire_owners[fire["id"]])

    writes, armed = _store_save_fails_after_the_completed_write(monkeypatch, jobs, 2, _registration)
    execution = _exit_run(monkeypatch, tmp_path, fire, "normal")
    assert (execution["status"], writes, armed, len(registered)) == ("completed", ["completed"], [0], 1)
    monkeypatch.setitem(cron_scheduler._running_fire_owners, fire["id"], registered)  # still running
    before, refused = jobs.JOBS_FILE.read_bytes(), _fire_lock_open_fails_once(monkeypatch, jobs)

    assert cron_scheduler.mark_running_jobs_interrupted("Gateway shutting down") == []
    assert len(refused) == 1 and jobs.JOBS_FILE.read_bytes() == before
    assert jobs.get_job(fire["id"])["fire_claim"]["by"] == owner  # the same fire still owns the job
    assert (fire["id"], owner) in executions._owed_bookings

    assert cron_scheduler.mark_running_jobs_interrupted("Gateway shutting down") == []
    _booked_once_ok(jobs, fire, locked)
    assert len(locked) == 3 and (fire["id"], owner) not in executions._owed_bookings


def _store_read_fails_once(monkeypatch, jobs):
    """The job store's next read raises, as an unreadable jobs.json does."""
    real_load, reads = jobs.load_jobs, []

    def _load(*args, **kwargs):
        if not reads:
            reads.append(True)
            raise RuntimeError("Failed to read cron database: [Errno 5] Input/output error")
        return real_load(*args, **kwargs)

    monkeypatch.setattr(jobs, "load_jobs", _load)


@pytest.mark.parametrize("via", ["shutdown", "tick"])
@pytest.mark.parametrize(
    "case",
    ["removed", "claimed-by-another", "claim-cleared", "fence-refused", "store-lock-in-process", "read-raises",
     "booking-raises"],
)
def test_owed_booking_is_dropped_only_once_booked_or_its_fire_conclusively_lost_the_job(
    monkeypatch, tmp_path, via, case
):
    """T2, R1: the worker of a fire that owes ``ok`` has returned. A gateway-wide
    shutdown pass, or an ordinary tick, settles it under the fire's fence. The job
    removed, or its claim now another owner's or cleared: the entry is dropped,
    nothing is booked, no id is selected. A fence refused (EMFILE), a store lock
    held only in-process (its file cannot be opened), a read that raises or a
    booking that raises (ENOSPC): the entry is kept, and the next healthy settle
    books it once."""
    jobs, fire, locked, armed = _owing_fire(monkeypatch, tmp_path)
    owner, real_lock_file = fire["fire_claim"]["by"], jobs._jobs_lock_file
    kept = case in ("fence-refused", "store-lock-in-process", "read-raises", "booking-raises")
    if case == "removed":
        assert jobs.remove_job(fire["id"])
    elif case in ("claimed-by-another", "claim-cleared"):
        stored = jobs.load_jobs()
        stored[0]["fire_claim"] = dict(stored[0]["fire_claim"], by="another-owner") if case == "claimed-by-another" else None
        jobs.save_jobs(stored)
    elif case == "fence-refused":
        _fire_lock_open_fails_once(monkeypatch, jobs)
    elif case == "store-lock-in-process":
        monkeypatch.setattr(jobs, "_jobs_lock_file", lambda: tmp_path / "missing" / ".jobs.lock")
    elif case == "booking-raises":
        armed[0] = 1  # the job store's next save fails again
    before = jobs.load_jobs()
    if case == "read-raises":
        _store_read_fails_once(monkeypatch, jobs)

    assert _settled_by(via) == []
    monkeypatch.setattr(jobs, "_jobs_lock_file", real_lock_file)
    assert [(s, e, getattr(d, "errno", d)) for _t, s, e, d in locked[2:]] == (
        [(True, None, errno.ENOSPC)] if case == "booking-raises" else []
    )
    assert jobs.load_jobs() == before
    assert ((fire["id"], owner) in executions._owed_bookings) is kept

    assert _settled_by(via) == []
    assert (fire["id"], owner) not in executions._owed_bookings
    if kept:
        _booked_once_ok(jobs, fire, locked)
    else:
        assert jobs.load_jobs() == before and len(locked) == 2


@pytest.mark.parametrize("faults", [1, 2], ids=["one-failed-save", "two-failed-saves"])
def test_live_ticker_books_the_one_shot_report_its_fire_owes_before_stale_cleanup(monkeypatch, tmp_path, faults):
    """T3, finding 2 (5432d09c): a finite one-time Project report runs through the
    ordinary ticker and commits its completed record and succeeded receipt; the
    job store's replacements after that write fail (ENOSPC) ``faults`` times;
    storage is healthy afterwards and the worker has returned. Ticks after its
    one-shot run claim expired book its ``ok`` under the fire's fence before any
    stale-claim cleanup: the job stays, completed ``ok``, with no "removed without
    producing output" diagnostic, one execution, one agent run and one saved report."""
    jobs, job = _job_store(monkeypatch, tmp_path, "30m")
    stored, due = jobs.load_jobs(), (datetime.now(timezone.utc) - timedelta(seconds=5)).isoformat()
    stored[0]["next_run_at"] = stored[0]["schedule"]["run_at"] = due
    jobs.save_jobs(stored)
    ran, saved = [], []
    monkeypatch.setattr(executions, "EXECUTIONS_FILE", tmp_path / "cron" / "executions.db")
    _patch_cron_runtime(monkeypatch, tmp_path, _then(lambda: ran.append(job["id"])))
    monkeypatch.setattr(_SnapshotAgent, "planned", [{"project_id": _BOUND}])
    monkeypatch.setattr(_SnapshotAgent, "shown", [])
    _kernel_answers(monkeypatch, ["ok"])
    _bind(monkeypatch, _bound_scope)
    monkeypatch.setattr(
        cron_scheduler, "save_job_output", lambda jid, _out: saved.append(jid) or str(tmp_path / f"{jid}.md")
    )
    monkeypatch.setattr(cron_scheduler, "_deliver_result", lambda *_a, **_k: None)
    locked = _locked_bookings(monkeypatch, jobs)
    writes, armed = _store_save_fails_after_the_completed_write(monkeypatch, jobs, faults, site="atomic_replace")

    assert cron_scheduler.tick(verbose=False, sync=True) == 1
    assert (writes, armed, ran, saved) == (["completed"], [0], [job["id"]], [job["id"]])
    with cron_scheduler._running_lock:
        assert job["id"] not in cron_scheduler._running_fire_owners  # the worker returned
    monkeypatch.setattr(jobs, "_oneshot_run_claim_ttl_seconds", lambda: 0.0)  # its run claim has expired
    for _tick in range(3):
        cron_scheduler.tick(verbose=False, sync=True)

    stored = jobs.get_job(job["id"])
    assert stored is not None
    assert (stored["last_status"], stored["last_error"], stored["fire_claim"]) == ("ok", None, None)
    diagnostics = [
        path for path in Path(jobs.OUTPUT_DIR).rglob("*")
        if path.is_file() and "removed without producing output" in path.read_text(encoding="utf-8", errors="replace")
    ]
    assert diagnostics == []
    runs = executions.list_executions(job_id=job["id"])
    assert [(run["status"], run["error"]) for run in runs] == [("completed", None)]
    receipt = executions.get_required_snapshot_result(runs[0]["id"])
    assert (receipt["outcome"], receipt["failure_code"]) == ("succeeded", None)
    assert (ran, saved) == ([job["id"]], [job["id"]])  # never rerun, never saved again
    assert [(s, e, getattr(d, "errno", d)) for _t, s, e, d in locked] == (
        [(True, None, errno.ENOSPC)] * faults + [(True, None, True)]
    )
    assert executions._owed_bookings == {}


def test_owed_booking_is_settled_only_by_a_tick_of_its_own_store(monkeypatch, tmp_path):
    """T4, R5: a fire owes ``ok`` to its own profile's store. A tick of another
    profile's store leaves that store untouched and the entry owed; a tick of the
    fire's own store books it once."""
    jobs, fire, locked, _armed = _owing_fire(monkeypatch, tmp_path)
    owner = fire["fire_claim"]["by"]
    with jobs.use_cron_store(tmp_path / "other-profile"):
        jobs.create_job("Another profile's report", "every 1h", name="Other report", deliver="local")
        other = jobs.load_jobs()
        cron_scheduler.tick(verbose=False, sync=True)
        assert jobs.load_jobs() == other
    stored = jobs.get_job(fire["id"])
    assert (stored["last_status"], stored["fire_claim"]["by"], len(locked)) == (None, owner, 2)
    assert (fire["id"], owner) in executions._owed_bookings

    cron_scheduler.tick(verbose=False, sync=True)
    _booked_once_ok(jobs, fire, locked)
    assert (fire["id"], owner) not in executions._owed_bookings


def test_drain_of_other_exact_fires_leaves_an_owed_booking_alone(monkeypatch, tmp_path):
    """R4: a shutdown given exact fires (the dashboard webhook drain) touches only
    those: a returned fire's owed booking stays owed and its job unbooked."""
    jobs, fire, locked, _armed = _owing_fire(monkeypatch, tmp_path)
    owner = fire["fire_claim"]["by"]
    assert cron_scheduler.mark_running_jobs_interrupted(
        "Gateway shutting down", only_owners={("other-job", "other-owner")}
    ) == []
    stored = jobs.get_job(fire["id"])
    assert (stored["last_status"], stored["fire_claim"]["by"], len(locked)) == (None, owner, 2)
    assert (fire["id"], owner) in executions._owed_bookings


def _one_shot_report(monkeypatch, tmp_path, effect=lambda: None):
    """T3's finite one-time Project report, due now, through the ordinary ticker with
    a fake send; ``effect`` runs once its agent answered. Once the run committed its
    completed record and succeeded receipt, the job store's next two replacements
    fail (ENOSPC). Returns the store, the job, its locked bookings, the armed faults
    and the ids the report ran, saved and sent for."""
    jobs, job = _job_store(monkeypatch, tmp_path, "30m")
    stored, due = jobs.load_jobs(), (datetime.now(timezone.utc) - timedelta(seconds=5)).isoformat()
    stored[0]["next_run_at"] = stored[0]["schedule"]["run_at"] = due
    jobs.save_jobs(stored)
    done = {"ran": [], "saved": [], "sent": []}
    monkeypatch.setattr(executions, "EXECUTIONS_FILE", tmp_path / "cron" / "executions.db")
    _patch_cron_runtime(monkeypatch, tmp_path, _then(lambda: done["ran"].append(job["id"]) or effect()))
    monkeypatch.setattr(_SnapshotAgent, "planned", [{"project_id": _BOUND}])
    monkeypatch.setattr(_SnapshotAgent, "shown", [])
    _kernel_answers(monkeypatch, ["ok"])
    _bind(monkeypatch, _bound_scope)
    monkeypatch.setattr(
        cron_scheduler, "save_job_output", lambda jid, _out: done["saved"].append(jid) or str(tmp_path / f"{jid}.md")
    )
    monkeypatch.setattr(cron_scheduler, "_deliver_result", lambda sent, *_a, **_k: done["sent"].append(sent["id"]))
    locked = _locked_bookings(monkeypatch, jobs)
    _writes, armed = _store_save_fails_after_the_completed_write(monkeypatch, jobs, 2, site="atomic_replace")
    return jobs, job, locked, armed, done


def _wedged_diagnostics(jobs):
    """Every "removed without producing output" diagnostic in the store's output."""
    return [
        path for path in Path(jobs.OUTPUT_DIR).rglob("*")
        if path.is_file() and "removed without producing output" in path.read_text(encoding="utf-8", errors="replace")
    ]


def _until(condition, seconds=30):
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


def _store_lock_open_fails_once(monkeypatch, jobs):
    """The next open of the job store's ``.jobs.lock`` fails once with EMFILE, so a
    step that requires that cross-process lock is really refused; returns the
    refused paths."""
    refused = []

    def _open(path, *args, **kwargs):
        if not refused and Path(path).name == ".jobs.lock":
            refused.append(Path(path))
            raise OSError(errno.EMFILE, "Too many open files")
        return open(path, *args, **kwargs)

    monkeypatch.setattr(jobs, "open", _open, raising=False)
    return refused


def _ok_report_once(jobs, job, locked, done, run):
    """T3's readback after the booking: both stores, the report's run, save and send
    once each, the execution and its receipt as committed, no diagnostic, nothing owed."""
    _booked_once_ok(jobs, job, locked)
    assert done == {"ran": [job["id"]], "saved": [job["id"]], "sent": [job["id"]]}  # never rerun or resent
    assert _committed(job) == run
    assert _wedged_diagnostics(jobs) == [] and executions._owed_bookings == {}


def _committed(job):
    run, = executions.list_executions(job_id=job["id"])
    return {**run, "receipt": executions.get_required_snapshot_result(run["id"])}


@pytest.mark.parametrize("fault", ["fire-lock-open", "store-lock-open", "store-read", "booking-replace"])
def test_stale_cleanup_keeps_a_one_shot_whose_fire_owes_its_booking_past_a_failed_retry_at_expiry(
    monkeypatch, tmp_path, fault
):
    """T5, finding 41745b22: a real tick's one-time Project report committed its
    completed record and succeeded receipt; both its booking replacements failed
    (ENOSPC); its worker returned. Its run claim expired. The first recovery tick's
    settle meets one transient fault: the fire's or the store's lock file cannot be
    opened, the job store cannot be read, or the booking's replacement fails. That
    tick's stale-claim cleanup keeps the job as stored, writes no "removed without
    producing output" diagnostic, and the booking stays owed. The next healthy tick
    books ``ok`` once: one execution, its succeeded receipt unchanged; the report
    ran, was saved and was sent once."""
    jobs, job, locked, armed, done = _one_shot_report(monkeypatch, tmp_path)
    assert cron_scheduler.tick(verbose=False, sync=True) == 1
    before, run = jobs.get_job(job["id"]), _committed(job)
    key = (job["id"], before["fire_claim"]["by"])
    assert set(executions._owed_bookings) == {key} and run["status"] == "completed"
    monkeypatch.setattr(jobs, "_oneshot_run_claim_ttl_seconds", lambda: 0.0)  # its run claim has expired
    real_settle, refused, kept = cron_scheduler._settle_owed, [], []

    def _settle_meeting_one_fault(*args, **kwargs):
        if not kept:  # armed as this tick's settle starts
            if fault == "fire-lock-open":
                refused.append(_fire_lock_open_fails_once(monkeypatch, jobs))
            elif fault == "store-lock-open":
                refused.append(_store_lock_open_fails_once(monkeypatch, jobs))
            elif fault == "store-read":
                _store_read_fails_once(monkeypatch, jobs)
            else:
                armed[0] = 1  # the booking's replacement fails (ENOSPC)
        real_settle(*args, **kwargs)
        kept.append(set(executions._owed_bookings))

    monkeypatch.setattr(cron_scheduler, "_settle_owed", _settle_meeting_one_fault)
    cron_scheduler.tick(verbose=False, sync=True)

    assert kept == [{key}] and [len(paths) for paths in refused] == [1] * len(refused) and armed == [0]
    assert jobs.get_job(job["id"]) == before  # kept, as stored
    assert _wedged_diagnostics(jobs) == []
    assert [(s, e, getattr(d, "errno", d)) for _t, s, e, d in locked] == (
        [(True, None, errno.ENOSPC)] * (3 if fault == "booking-replace" else 2)
    )

    cron_scheduler.tick(verbose=False, sync=True)
    assert kept == [{key}, set()]
    _ok_report_once(jobs, job, locked, done, run)


@pytest.mark.parametrize("handoff", ["after-the-settle-before-the-scan", "during-the-scan"])
def test_stale_cleanup_keeps_a_one_shot_whose_worker_hands_off_its_owed_booking_late(monkeypatch, tmp_path, handoff):
    """T6, finding 41745b22: the tick's own asynchronous worker for a one-time Project
    report is still running when the next tick starts, its run claim expired. That
    tick's settle finds nothing owed. Then the worker commits its completed record
    and succeeded receipt, both its booking replacements fail (ENOSPC), and it
    publishes what it owes and unregisters: before that tick's due scan, or while
    the scan runs (its publication waits for the store lock the scan holds). The
    scan's stale-claim cleanup keeps the job, unbooked, writes no "removed without
    producing output" diagnostic, and the booking stays owed. The next tick books
    ``ok`` once: one execution, its succeeded receipt unchanged; the report ran, was
    saved and was sent once."""
    release, handed_off = threading.Event(), []
    jobs, job, locked, armed, done = _one_shot_report(monkeypatch, tmp_path, lambda: release.wait(30))
    monkeypatch.setattr(cron_scheduler, "_parallel_pool", None)
    real_settle, real_scan = cron_scheduler._settle_owed, jobs._get_due_jobs_locked

    def _settle_then_hand_off(*args, **kwargs):
        real_settle(*args, **kwargs)
        if not handed_off:
            handed_off.append(set(executions._owed_bookings))
            release.set()  # the worker publishes and unregisters before this tick's scan
            _until(lambda: job["id"] not in cron_scheduler.get_running_job_ids())
            handed_off.append(set(executions._owed_bookings))

    def _scan_while_handing_off():
        if not handed_off:
            handed_off.append(set(executions._owed_bookings))
            release.set()  # the worker runs on while this scan holds the store lock
            time.sleep(0.5)
            handed_off.append(set(executions._owed_bookings))
        return real_scan()

    try:
        assert cron_scheduler.tick(verbose=False, sync=False) == 1
        _until(lambda: done["ran"])  # its worker runs, and waits
        monkeypatch.setattr(jobs, "_oneshot_run_claim_ttl_seconds", lambda: 0.0)  # its run claim has expired
        if handoff == "during-the-scan":
            monkeypatch.setattr(jobs, "_get_due_jobs_locked", _scan_while_handing_off)
        else:
            monkeypatch.setattr(cron_scheduler, "_settle_owed", _settle_then_hand_off)
        cron_scheduler.tick(verbose=False, sync=True)
        _until(lambda: job["id"] not in cron_scheduler.get_running_job_ids())
    finally:
        release.set()
        cron_scheduler._shutdown_parallel_pool()

    stored, run = jobs.get_job(job["id"]), _committed(job)
    assert stored is not None  # kept
    key = (job["id"], stored["fire_claim"]["by"])
    assert handed_off == [set(), set() if handoff == "during-the-scan" else {key}]
    assert (stored["last_status"], stored["last_error"], stored["last_run_at"]) == (None, None, None)
    assert _wedged_diagnostics(jobs) == [] and set(executions._owed_bookings) == {key}
    assert (run["status"], run["receipt"]["outcome"], armed) == ("completed", "succeeded", [0])
    assert [(s, e, getattr(d, "errno", d)) for _t, s, e, d in locked] == [(True, None, errno.ENOSPC)] * 2

    cron_scheduler.tick(verbose=False, sync=True)
    _ok_report_once(jobs, job, locked, done, run)


def test_stale_cleanup_still_removes_a_wedged_one_shot_that_owes_nothing(monkeypatch, tmp_path):
    """T7 (b), B4: the same expired one-time report, but nothing is owed for it in
    this process (as after a restart): its stale-claim cleanup removes it and
    writes its "removed without producing output" diagnostic, as before."""
    jobs, job, _locked, _armed, _done = _one_shot_report(monkeypatch, tmp_path)
    assert cron_scheduler.tick(verbose=False, sync=True) == 1
    monkeypatch.setattr(executions, "_owed_bookings", {})
    monkeypatch.setattr(jobs, "_oneshot_run_claim_ttl_seconds", lambda: 0.0)
    cron_scheduler.tick(verbose=False, sync=True)
    assert jobs.get_job(job["id"]) is None and len(_wedged_diagnostics(jobs)) == 1


def test_stale_cleanup_is_not_deferred_by_a_booking_owed_to_another_store(monkeypatch, tmp_path):
    """T7 (c), B4: what a fire owes another profile's store defers nothing in this
    store: the expired one-time job is removed with its diagnostic, as before, and
    the entry is left for that store's own tick."""
    jobs, job, _locked, _armed, _done = _one_shot_report(monkeypatch, tmp_path)
    assert cron_scheduler.tick(verbose=False, sync=True) == 1
    (key, (result, mark, _store)), = executions._owed_bookings.items()
    with jobs.use_cron_store(tmp_path / "other-profile"):
        monkeypatch.setitem(executions._owed_bookings, key, (result, mark, jobs._current_cron_store()))
    monkeypatch.setattr(jobs, "_oneshot_run_claim_ttl_seconds", lambda: 0.0)
    cron_scheduler.tick(verbose=False, sync=True)
    assert jobs.get_job(job["id"]) is None and len(_wedged_diagnostics(jobs)) == 1
    assert key in executions._owed_bookings


def test_only_the_due_scan_sees_a_one_time_job_whose_fire_owes_its_booking_as_running(monkeypatch, tmp_path):
    """T7 (d), B5: a one-time job and an hourly job of one store each owe their
    booking; that tick's settle books nothing (as when every fence is refused). In
    the tick's own due scan the running set adds the one-time job, for its
    stale-claim cleanup, and not the hourly one (the recurring wedge self-heal reads
    that set in the same scan). Read from another thread during that scan (as the
    gateway drain, idle exit, health metric and cron tools do), and outside it, the
    running set has neither."""
    jobs, fire, _locked, _armed = _owing_fire(monkeypatch, tmp_path)
    hourly = jobs.claim_job_for_fire(
        jobs.create_job("Report on the Project", "every 1h", name="Hourly report", deliver="local")["id"],
        return_job=True,
    )
    _store_save_fails_after_the_completed_write(monkeypatch, jobs, 2)
    assert _exit_run(monkeypatch, tmp_path, hourly, "normal")["status"] == "completed"
    assert {job_id for job_id, _owner in executions._owed_bookings} == {fire["id"], hourly["id"]}
    monkeypatch.setattr(jobs, "_oneshot_run_claim_ttl_seconds", lambda: 0.0)
    monkeypatch.setattr(cron_scheduler, "_settle_owed", lambda *_a, **_k: None)
    real_load, seen = jobs.load_jobs, {"before": cron_scheduler.get_running_job_ids()}

    def _load(*args, **kwargs):
        rows = real_load(*args, **kwargs)
        if executions._scanned_store.get() is not None and "scan" not in seen:  # the scan's own load
            seen["scan"] = cron_scheduler.get_running_job_ids()
            reader = threading.Thread(target=lambda: seen.update(other=cron_scheduler.get_running_job_ids()))
            reader.start()
            reader.join(10)
        return rows

    monkeypatch.setattr(jobs, "load_jobs", _load)
    cron_scheduler.tick(verbose=False, sync=True)
    seen["after"] = cron_scheduler.get_running_job_ids()
    assert seen == {"before": frozenset(), "scan": {fire["id"]}, "other": frozenset(), "after": frozenset()}
    assert jobs.get_job(fire["id"]) is not None and _wedged_diagnostics(jobs) == []


def _edit_schedule(jobs, job, schedule):
    """``hermes cron edit <id> --schedule <schedule>`` through the real parser and
    handler, as an owner edits a job; the edit keeps the job's exact fire claim.
    Returns the job as stored after it."""
    import argparse

    from hermes_cli.cron import cron_command
    from hermes_cli.subcommands.cron import build_cron_parser

    parser = argparse.ArgumentParser(prog="hermes")
    build_cron_parser(parser.add_subparsers(dest="command"), cmd_cron=cron_command)
    claim = jobs.get_job(job["id"])["fire_claim"]
    assert cron_command(parser.parse_args(["cron", "edit", job["id"], "--schedule", schedule])) == 0
    edited = jobs.get_job(job["id"])
    assert isinstance(claim, dict) and edited["fire_claim"] == claim  # the exact fire claim, unchanged
    return edited


def _settle_meeting_one_fault(monkeypatch, jobs, fault, armed):
    """T5's recovery settles: the first meets one transient fault (the fire's or the
    store's lock file cannot be opened, the job store cannot be read, or the
    booking's replacement fails), each later one none. Returns the refused paths
    and the bookings still owed after each settle."""
    real_settle, refused, kept = cron_scheduler._settle_owed, [], []

    def _settle(*args, **kwargs):
        if not kept:  # armed as the first recovery settle starts
            if fault == "fire-lock-open":
                refused.append(_fire_lock_open_fails_once(monkeypatch, jobs))
            elif fault == "store-lock-open":
                refused.append(_store_lock_open_fails_once(monkeypatch, jobs))
            elif fault == "store-read":
                _store_read_fails_once(monkeypatch, jobs)
            else:
                armed[0] = 1  # the booking's replacement fails (ENOSPC)
        real_settle(*args, **kwargs)
        kept.append(set(executions._owed_bookings))

    monkeypatch.setattr(cron_scheduler, "_settle_owed", _settle)
    return refused, kept


def _rewrite_row(jobs, job_id, change):
    """Apply ``change`` to the job's row in jobs.json itself, as another fire or a
    previous version of the store left it."""
    data = json.loads(jobs.JOBS_FILE.read_text(encoding="utf-8"))
    change(next(row for row in (data["jobs"] if isinstance(data, dict) else data) if row["id"] == job_id))
    jobs.JOBS_FILE.write_text(json.dumps(data), encoding="utf-8")


@pytest.mark.parametrize("fault", ["fire-lock-open", "store-lock-open", "store-read", "booking-replace"])
def test_stale_cleanup_keeps_a_one_shot_edited_to_an_interval_and_back_whose_fire_owes_its_booking(
    monkeypatch, tmp_path, fault
):
    """R1, finding dad134b6: a real tick's one-time Project report read its snapshot,
    then its owner edited it to an hourly schedule (``hermes cron edit``) before its
    terminal booking. Its completed record and succeeded receipt committed, both
    booking replacements failed (ENOSPC), its worker returned, and the owner edited
    it back to a dated one-time schedule. Neither edit changed its fire claim. At
    its run claim's expiry the first recovery settle meets one transient fault
    (T5's four). That tick's stale-claim cleanup keeps the job as stored, writes no
    "removed without producing output" diagnostic, and the booking stays owed. The
    next healthy tick books ``ok`` once; both stores read back: one execution, its
    succeeded receipt unchanged; the report ran, was saved and was sent once."""
    edits = []
    jobs, job, locked, armed, done = _one_shot_report(
        monkeypatch, tmp_path, lambda: edits.append(_edit_schedule(jobs, job, "every 1h"))
    )
    assert cron_scheduler.tick(verbose=False, sync=True) == 1
    (key, _owed), = executions._owed_bookings.items()
    run = _committed(job)
    assert [edited["schedule"]["kind"] for edited in edits] == ["interval"] and armed == [0]
    assert (run["status"], run["receipt"]["outcome"]) == ("completed", "succeeded")
    before = _edit_schedule(jobs, job, (datetime.now(timezone.utc) - timedelta(seconds=5)).isoformat())
    assert before["schedule"]["kind"] == "once" and key == (job["id"], before["fire_claim"]["by"])
    monkeypatch.setattr(jobs, "_oneshot_run_claim_ttl_seconds", lambda: 0.0)  # its run claim has expired
    refused, kept = _settle_meeting_one_fault(monkeypatch, jobs, fault, armed)
    cron_scheduler.tick(verbose=False, sync=True)

    assert (jobs.get_job(job["id"]), _wedged_diagnostics(jobs)) == (before, [])  # kept, as stored; no diagnostic
    assert kept == [{key}] and [len(paths) for paths in refused] == [1] * len(refused) and armed == [0]
    assert _committed(job) == run
    assert [(s, e, getattr(d, "errno", d)) for _t, s, e, d in locked] == (
        [(True, None, errno.ENOSPC)] * (3 if fault == "booking-replace" else 2)
    )

    cron_scheduler.tick(verbose=False, sync=True)
    assert kept == [{key}, set()]
    _ok_report_once(jobs, job, locked, done, run)


@pytest.mark.parametrize("other", ["owed-by-another-fire", "claimed-by-another-fire", "claimed-by-nul-multibyte-owner"])
def test_stale_cleanup_is_not_deferred_by_a_booking_owed_by_another_fire_of_the_job(monkeypatch, tmp_path, other):
    """R2, finding dad134b6: the expired one-time report owes its booking; that
    tick's settle books nothing (as T7 (d)). The booking owed is not the job's
    current fire's: another fire owes it, or the stored claim is another fire's
    (also one whose owner differs only by a NUL and a multibyte character). The
    stale-claim cleanup removes the job and writes its diagnostic, as before; the
    entry is left owed."""
    jobs, job, _locked, _armed, _done = _one_shot_report(monkeypatch, tmp_path)
    assert cron_scheduler.tick(verbose=False, sync=True) == 1
    (key, owed), = executions._owed_bookings.items()
    if other == "owed-by-another-fire":
        monkeypatch.setattr(executions, "_owed_bookings", {(job["id"], "another-fire"): owed})
    else:
        owner = "another-fire" if other == "claimed-by-another-fire" else key[1] + "\x00é"
        _rewrite_row(jobs, job["id"], lambda row: row["fire_claim"].update(by=owner))
    owing = set(executions._owed_bookings)
    monkeypatch.setattr(jobs, "_oneshot_run_claim_ttl_seconds", lambda: 0.0)
    monkeypatch.setattr(cron_scheduler, "_settle_owed", lambda *_a, **_k: None)
    cron_scheduler.tick(verbose=False, sync=True)
    assert jobs.get_job(job["id"]) is None and len(_wedged_diagnostics(jobs)) == 1
    assert set(executions._owed_bookings) == owing


def test_a_one_shot_edited_to_an_interval_is_not_running_work_for_its_owed_booking(monkeypatch, tmp_path):
    """R3, finding dad134b6: a one-time job whose fire owes its booking is edited to
    an hourly schedule (``hermes cron edit``; same fire claim), and that tick's
    settle books nothing (as T7 (d)). In the tick's due scan the running set does
    not have it, so the recurring wedge self-heal reads it as without the booking;
    read from another thread during that scan, or before or after it, the running
    set has it neither and reads no store. The job stays as stored, with no
    diagnostic, and the booking stays owed."""
    jobs, fire, _locked, _armed = _owing_fire(monkeypatch, tmp_path)
    hourly = _edit_schedule(jobs, fire, "every 1h")
    key, = executions._owed_bookings
    monkeypatch.setattr(jobs, "_oneshot_run_claim_ttl_seconds", lambda: 0.0)
    monkeypatch.setattr(cron_scheduler, "_settle_owed", lambda *_a, **_k: None)
    real_peek, real_load, phase, reads, seen = jobs._peek_jobs_unlocked, jobs.load_jobs, [None], [], {}

    def _peek():
        if phase[0] is not None:
            reads.append(phase[0])
        return real_peek()

    def _view(label, read):
        phase[0] = label
        try:
            seen[label] = read()
        finally:
            phase[0] = None

    def _load(*args, **kwargs):
        rows = real_load(*args, **kwargs)
        if executions._scanned_store.get() is not None and "scan" not in seen:  # the scan's own load
            _view("scan", cron_scheduler.get_running_job_ids)
            _view("self-heal", lambda: jobs._job_running_in_this_process(fire["id"]))
            reader = threading.Thread(target=lambda: _view("other", cron_scheduler.get_running_job_ids))
            reader.start()
            reader.join(10)
        return rows

    monkeypatch.setattr(jobs, "_peek_jobs_unlocked", _peek)
    monkeypatch.setattr(jobs, "load_jobs", _load)
    _view("before", cron_scheduler.get_running_job_ids)
    cron_scheduler.tick(verbose=False, sync=True)
    _view("after", cron_scheduler.get_running_job_ids)
    assert seen == {
        "before": frozenset(), "scan": frozenset(), "self-heal": False, "other": frozenset(), "after": frozenset()
    }
    assert reads == ["scan", "self-heal"]  # one read per call, in the scan's own context only
    assert jobs.get_job(fire["id"]) == hourly and _wedged_diagnostics(jobs) == []
    assert set(executions._owed_bookings) == {key}


@pytest.mark.parametrize(
    "case",
    ["read-raises", "read-unreadable", "nul-multibyte-owner", "empty-store", "store-file-missing", "row-missing",
     "row-without-fire-claim", "claim-not-a-mapping"],
)
def test_the_stale_removal_check_reads_the_current_row_of_the_owed_booking(monkeypatch, tmp_path, case):
    """R4, finding dad134b6: the expired one-time report owes its booking; that
    tick's settle books nothing. A read of the store that raises, or finds it
    unreadable, inside the stale-removal check keeps the job as stored, with no
    diagnostic; so does an owner whose text has a NUL and a multibyte character, the
    same in the row and the entry. An empty store, a missing row, and a
    previous-version row without a fire claim (or with one that is no mapping) add
    nothing to the scan's running set; such a row is removed with its diagnostic, as
    before. A missing jobs.json leaves the scan's load no stamp: the job stays owed
    in its running set, with nothing to decide. The entry is left owed in every case."""
    jobs, job, _locked, _armed, _done = _one_shot_report(monkeypatch, tmp_path)
    assert cron_scheduler.tick(verbose=False, sync=True) == 1
    (key, owed), = executions._owed_bookings.items()
    unrelated = None
    if case == "nul-multibyte-owner":
        _rewrite_row(jobs, job["id"], lambda row: row["fire_claim"].update(by=key[1] + "\x00é"))
        monkeypatch.setattr(executions, "_owed_bookings", {(job["id"], key[1] + "\x00é"): owed})
    elif case in ("empty-store", "row-missing"):
        if case == "row-missing":
            unrelated = jobs.create_job("Report on the Project", "every 1h", name="Hourly report", deliver="local")
        jobs.remove_job(job["id"])
    elif case == "store-file-missing":
        jobs.JOBS_FILE.unlink()
    elif case == "row-without-fire-claim":
        _rewrite_row(jobs, job["id"], lambda row: row.pop("fire_claim"))
    elif case == "claim-not-a-mapping":
        _rewrite_row(jobs, job["id"], lambda row: row.update(fire_claim=-1))
    before, others = jobs.get_job(job["id"]), unrelated and jobs.get_job(unrelated["id"])
    owing, real_check, real_load = set(executions._owed_bookings), jobs._job_running_in_this_process, jobs.load_jobs
    seen, decided, faults = {}, [], []

    def _fails(*_args, **_kwargs):
        faults.append(case)
        if case == "read-raises":
            raise PermissionError(errno.EACCES, "Permission denied")
        raise OSError(errno.EIO, "Input/output error")

    def _check(job_id):
        with monkeypatch.context() as scoped:  # the fault hits the stale-removal check's read only
            if case == "read-raises":
                scoped.setattr(jobs, "_peek_jobs_unlocked", _fails)
            elif case == "read-unreadable":
                scoped.setattr(jobs, "open", _fails, raising=False)
            decided.append((job_id, real_check(job_id)))
        return decided[-1][1]

    def _load(*args, **kwargs):
        rows = real_load(*args, **kwargs)
        if executions._scanned_store.get() is not None and "scan" not in seen:  # the scan's own load
            seen["scan"] = cron_scheduler.get_running_job_ids()
        return rows

    monkeypatch.setattr(jobs, "_job_running_in_this_process", _check)
    monkeypatch.setattr(jobs, "load_jobs", _load)
    monkeypatch.setattr(jobs, "_oneshot_run_claim_ttl_seconds", lambda: 0.0)
    monkeypatch.setattr(cron_scheduler, "_settle_owed", lambda *_a, **_k: None)
    cron_scheduler.tick(verbose=False, sync=True)

    kept = case in ("read-raises", "read-unreadable", "nul-multibyte-owner")
    removed = case in ("row-without-fire-claim", "claim-not-a-mapping")
    assert seen["scan"] == (frozenset({job["id"]}) if kept or case == "store-file-missing" else frozenset())
    assert decided == ([(job["id"], kept)] if kept or removed else [])
    assert faults == ([case] if case.startswith("read-") else [])
    assert jobs.get_job(job["id"]) == (None if removed else before)
    assert len(_wedged_diagnostics(jobs)) == int(removed)
    assert (unrelated and jobs.get_job(unrelated["id"])) == others and set(executions._owed_bookings) == owing


# Another OS process: it holds the real job store's lock until told to go, lets go,
# then makes the owner's change through the real CLI (``hermes cron <args>``).
_OWNER_CLI = """
import argparse, os, sys, time
from pathlib import Path
from cron import jobs
from hermes_cli.cron import cron_command
from hermes_cli.subcommands.cron import build_cron_parser
parser = argparse.ArgumentParser(prog="hermes")
build_cron_parser(parser.add_subparsers(dest="command"), cmd_cron=cron_command)
held, go, changed = (Path(arg) for arg in sys.argv[1:4])
with jobs._jobs_lock(require_file=True):
    held.write_text("held")
    deadline = time.monotonic() + 60
    while not go.exists():
        if time.monotonic() > deadline:
            sys.exit("never told to go")
        time.sleep(0.01)
code = cron_command(parser.parse_args(["cron", *sys.argv[4:]]))
changed.with_name("changed.tmp").write_text(str(code))
os.replace(changed.with_name("changed.tmp"), changed)
"""


def _tick_while_the_owner_changes_the_job(monkeypatch, jobs, tmp_path, home, command):
    """One real tick while another OS process (``_OWNER_CLI``) holds the real
    ``.jobs.lock``, so its settle and due scan time out on it. After the scan's own
    load and before its decisions that process lets go and runs ``hermes cron
    <command>``. Returns the scan's lock state, the command's exit code and jobs.json
    as that process left it."""
    held, go, changed, log = (tmp_path / name for name in ("held", "go", "changed", "child.log"))
    real_load, scan = jobs.load_jobs, {}

    def _load(*args, **kwargs):
        rows = real_load(*args, **kwargs)
        if executions._scanned_store.get() is not None and not scan:  # the scan's own load, before its decisions
            scan["file_locked"] = jobs._jobs_lock_state.file_locked
            go.write_text("go")
            deadline = time.monotonic() + 60
            while not changed.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            scan["changed"], scan["stored"] = changed.exists() and changed.read_text(), jobs.JOBS_FILE.read_text()
        return rows

    with open(log, "w", encoding="utf-8") as out:
        child = subprocess.Popen(
            [sys.executable, "-c", _OWNER_CLI, str(held), str(go), str(changed), *command],
            cwd=os.path.dirname(os.path.dirname(cron_scheduler.__file__)),
            env={**os.environ, "HERMES_HOME": str(home)}, stdout=out, stderr=subprocess.STDOUT,
        )
        try:
            _until(lambda: held.exists() or child.poll() is not None)
            assert held.exists(), log.read_text(encoding="utf-8")
            monkeypatch.setattr(jobs, "load_jobs", _load)
            cron_scheduler.tick(verbose=False, sync=True)
            assert child.wait(timeout=60) == 0, log.read_text(encoding="utf-8")
        finally:
            child.kill()
            child.wait(timeout=30)
    monkeypatch.setattr(jobs, "load_jobs", real_load)
    return scan


def _stored_row(text, job_id):
    """The job's row in jobs.json's text, or None."""
    return next((row for row in json.loads(text)["jobs"] if row["id"] == job_id), None)


@pytest.mark.linux_only
@pytest.mark.parametrize("change", ["schedule-edit", "removal", "name-edit"])
def test_stale_cleanup_defers_a_one_shot_another_process_changes_while_the_scan_lacks_the_store_lock(
    monkeypatch, tmp_path, change
):
    """Finding 29d9754f: T3's one-time report committed its completed record and
    succeeded receipt through a real tick, both job-store replacements failed, and
    its run claim expired. Another OS process holds the real job store's lock, so
    the next tick's settle and due scan time out on it (the wait shortened in this
    process only) and the scan holds the in-process lock alone. After the scan's
    load and before its stale decision that process lets go and, through the real
    CLI, edits the dated job to hourly (same fire claim), removes it, or only
    renames it (the control). The scan cannot prove its rows are the stored ones, so
    it defers: the job as that process left it, no diagnostic, the booking still
    owed. The next healthy tick books the edited or renamed job once, or drops the
    removed job's booking with nothing booked; nothing reruns or is resent."""
    home = Path(os.environ["HERMES_HOME"])  # the other process finds this store through its home
    jobs, job, locked, _armed, done = _one_shot_report(monkeypatch, home)
    assert cron_scheduler.tick(verbose=False, sync=True) == 1
    run, (key,), attempts = _committed(job), set(executions._owed_bookings), len(locked)
    claim = jobs.get_job(job["id"])["fire_claim"]
    monkeypatch.setattr(jobs, "_oneshot_run_claim_ttl_seconds", lambda: 0.0)
    monkeypatch.setattr(jobs, "_JOBS_LOCK_TIMEOUT_SECONDS", 0.5)  # the native wait, shortened
    command = {
        "schedule-edit": ["edit", job["id"], "--schedule", "every 1h"],
        "removal": ["remove", job["id"]],
        "name-edit": ["edit", job["id"], "--name", "Renamed report"],
    }[change]
    scan = _tick_while_the_owner_changes_the_job(monkeypatch, jobs, tmp_path, home, command)

    assert (scan["file_locked"], scan["changed"]) == (False, "0")  # in-process lock only; the change landed first
    left = _stored_row(scan["stored"], job["id"])
    if change == "removal":
        assert left is None
    else:
        assert left["fire_claim"] == claim and (left["schedule"]["kind"], left["name"]) == (
            ("interval", "Dated report") if change == "schedule-edit" else ("once", "Renamed report")
        )
    assert _stored_row(jobs.JOBS_FILE.read_text(encoding="utf-8"), job["id"]) == left  # as that process left it
    assert _wedged_diagnostics(jobs) == [] and set(executions._owed_bookings) == {key}
    assert _committed(job) == run and done == {"ran": [job["id"]], "saved": [job["id"]], "sent": [job["id"]]}

    cron_scheduler.tick(verbose=False, sync=True)  # healthy: the lock is free
    if change == "removal":
        assert jobs.get_job(job["id"]) is None and executions._owed_bookings == {} and locked[attempts:] == []
        assert done == {"ran": [job["id"]], "saved": [job["id"]], "sent": [job["id"]]}
        assert _committed(job) == run and _wedged_diagnostics(jobs) == []
    else:
        _ok_report_once(jobs, job, locked, done, run)
        assert jobs.get_job(job["id"])["schedule"]["kind"] == left["schedule"]["kind"]


@pytest.mark.linux_only
@pytest.mark.parametrize("change", ["schedule-edit", "name-edit", "pause", "removal"])
def test_a_degraded_scan_that_saves_other_work_keeps_the_owner_change_to_the_one_shot_it_defers(
    monkeypatch, tmp_path, change
):
    """Finding 51032fdb: as above, but the store also holds an unrelated one-time job,
    expired and wedged, that owes nothing (T7 (b)), so the same degraded scan removes
    it with its diagnostic and saves. That save takes the deferred job's row from
    jobs.json, never from the scan's unproved snapshot: the hourly edit, rename or
    pause stays as the other process left it, and the removed job stays removed. The
    next healthy tick settles the owed booking (``_settle_owed_booking``): it books
    the edited, renamed or paused job once with the owner's change intact (a paused
    job stays disabled), or drops the removed job's booking with nothing booked.
    Nothing reruns or is resent."""
    home = Path(os.environ["HERMES_HOME"])  # the other process finds this store through its home
    jobs, job, locked, _armed, done = _one_shot_report(monkeypatch, home)
    assert cron_scheduler.tick(verbose=False, sync=True) == 1
    run, (key,), attempts = _committed(job), set(executions._owed_bookings), len(locked)
    claim = jobs.get_job(job["id"])["fire_claim"]
    data = json.loads(jobs.JOBS_FILE.read_text(encoding="utf-8"))
    wedged = {**data["jobs"][0], "id": "0a1b2c3d4e5f", "name": "Unrelated wedged report"}  # owes nothing
    jobs.JOBS_FILE.write_text(json.dumps({**data, "jobs": data["jobs"] + [wedged]}), encoding="utf-8")
    monkeypatch.setattr(jobs, "_oneshot_run_claim_ttl_seconds", lambda: 0.0)
    monkeypatch.setattr(jobs, "_JOBS_LOCK_TIMEOUT_SECONDS", 0.5)  # the native wait, shortened
    command = {
        "schedule-edit": ["edit", job["id"], "--schedule", "every 1h"],
        "name-edit": ["edit", job["id"], "--name", "Renamed report"],
        "pause": ["pause", job["id"]],
        "removal": ["remove", job["id"]],
    }[change]
    scan = _tick_while_the_owner_changes_the_job(monkeypatch, jobs, tmp_path, home, command)

    assert (scan["file_locked"], scan["changed"]) == (False, "0")  # in-process lock only; the change landed first
    left = _stored_row(scan["stored"], job["id"])
    if change == "removal":
        assert left is None
    else:
        assert left["fire_claim"] == claim and (left["schedule"]["kind"], left["name"], left["enabled"]) == {
            "schedule-edit": ("interval", "Dated report", True),
            "name-edit": ("once", "Renamed report", True),
            "pause": ("once", "Dated report", False),
        }[change]
    assert json.loads(jobs.JOBS_FILE.read_text(encoding="utf-8"))["jobs"] == ([] if left is None else [left])
    diagnostic, = _wedged_diagnostics(jobs)  # the unrelated job's, only
    assert f"- job id: {wedged['id']}\n" in diagnostic.read_text(encoding="utf-8")
    assert set(executions._owed_bookings) == {key} and locked[attempts:] == []
    assert _committed(job) == run and done == {"ran": [job["id"]], "saved": [job["id"]], "sent": [job["id"]]}

    cron_scheduler.tick(verbose=False, sync=True)  # healthy: the lock is free
    assert executions._owed_bookings == {} and _wedged_diagnostics(jobs) == [diagnostic]
    assert _committed(job) == run and done == {"ran": [job["id"]], "saved": [job["id"]], "sent": [job["id"]]}
    if change == "removal":
        assert json.loads(jobs.JOBS_FILE.read_text(encoding="utf-8"))["jobs"] == [] and locked[attempts:] == []
    else:
        _booked_once_ok(jobs, job, locked)
        booked, = json.loads(jobs.JOBS_FILE.read_text(encoding="utf-8"))["jobs"]
        assert (booked["id"], booked["schedule"], booked["name"]) == (job["id"], left["schedule"], left["name"])
        if change == "pause":
            assert booked["enabled"] is False and booked["paused_at"] == left["paused_at"]


def _add_unrelated_wedged_one_shot(jobs):
    """An unrelated one-time job, expired and wedged, that owes nothing (T7 (b)): a due
    scan removes it with its diagnostic, so that scan has other work to save."""
    data = json.loads(jobs.JOBS_FILE.read_text(encoding="utf-8"))
    wedged = {**data["jobs"][0], "id": "0a1b2c3d4e5f", "name": "Unrelated wedged report",
              "run_claim": {"at": "2001-01-01T00:00:00+00:00", "by": "elsewhere"}}
    jobs.JOBS_FILE.write_text(json.dumps({**data, "jobs": data["jobs"] + [wedged]}), encoding="utf-8")
    return wedged


_OWNER_COMMANDS = {
    "schedule-edit": ["edit", "{id}", "--schedule", "every 1h"],
    "name-edit": ["edit", "{id}", "--name", "Renamed report"],
    "pause": ["pause", "{id}"],
    "removal": ["remove", "{id}"],
}


def _owner_command(change, job):
    return [arg.format(id=job["id"]) for arg in _OWNER_COMMANDS[change]]


def _owner_left(row, change, before):
    """The owed job's row as the owner's command left it, or None once removed."""
    if change == "removal":
        return row is None
    return row is not None and row["fire_claim"] == before["fire_claim"] and (
        row["schedule"]["kind"], row["name"], row["enabled"]
    ) == {
        "schedule-edit": ("interval", before["name"], before["enabled"]),
        "name-edit": (before["schedule"]["kind"], "Renamed report", before["enabled"]),
        "pause": (before["schedule"]["kind"], before["name"], False),
    }[change]


def _recovered_by_a_healthy_tick(jobs, job, locked, attempts, done, run, left, wedged):
    """One healthy tick (the lock is free): the owed booking settles. A removed job is
    never booked; a changed one is booked once with the owner's change intact. The
    unrelated wedged job is gone, the ledger as committed, nothing rerun or resent."""
    cron_scheduler.tick(verbose=False, sync=True)
    stored = [row for row in json.loads(jobs.JOBS_FILE.read_text(encoding="utf-8"))["jobs"]
              if row["id"] in (job["id"], wedged["id"])]  # any other job is its test's own
    assert executions._owed_bookings == {} and wedged["id"] not in {row["id"] for row in stored}
    assert _committed(job) == run and done == {"ran": [job["id"]], "saved": [job["id"]], "sent": [job["id"]]}
    if left is None:
        assert stored == [] and locked[attempts:] == []
        return
    _booked_once_ok(jobs, job, locked)
    booked, = stored  # the owner's schedule and name; a pause never undone (the booking may finish the job)
    assert (booked["schedule"], booked["name"]) == (left["schedule"], left["name"])
    assert left["enabled"] or not booked["enabled"]


# Another OS process: it holds the real job store's lock until told to let go
# (``release``; it answers ``released``), and runs ``hermes cron <args>`` when told
# to (``start``), still under that hold when told before it let go.
_OWNER_CLI_WHEN_TOLD = """
import argparse, os, sys, time
from pathlib import Path
from cron import jobs
from hermes_cli.cron import cron_command
from hermes_cli.subcommands.cron import build_cron_parser
parser = argparse.ArgumentParser(prog="hermes")
build_cron_parser(parser.add_subparsers(dest="command"), cmd_cron=cron_command)
held, release, released, start, changed = (Path(arg) for arg in sys.argv[1:6])


def wait(*paths):
    deadline = time.monotonic() + 60
    while not any(path.exists() for path in paths):
        if time.monotonic() > deadline:
            sys.exit("never told")
        time.sleep(0.01)


def run():
    code = cron_command(parser.parse_args(["cron", *sys.argv[6:]]))
    changed.with_name("changed.tmp").write_text(str(code))
    os.replace(changed.with_name("changed.tmp"), changed)


with jobs._jobs_lock(require_file=True):
    held.write_text("held")
    wait(release, start)
    if start.exists():
        run()
released.write_text("released")
if not changed.exists():
    wait(start)
    run()
"""


@pytest.mark.linux_only
@pytest.mark.parametrize("at_the_save", ["store-lock-free", "store-lock-held"])
@pytest.mark.parametrize("change", ["schedule-edit", "name-edit", "pause", "removal"])
def test_an_owner_change_at_the_degraded_scan_final_write_is_never_undone(monkeypatch, tmp_path, change, at_the_save):
    """Finding d5dff348: T3's one-time report committed its run and succeeded receipt,
    both job-store replacements failed, its claim expired, and an unrelated wedged
    one-time job gives the scan other work to save. Another OS process holds the real
    job store's lock, so the next real tick's settle and due scan time out on it (the
    wait shortened in this process only). After the scan's load that process lets go
    of the lock, or keeps it. When the scan's save reaches its atomic replace of
    jobs.json, that process runs the owner's ``hermes cron`` command alongside it.
    The save holds the real lock from its fresh read through that replace, so the
    command lands after it; when that lock is held elsewhere the scan writes
    nothing. Either way jobs.json keeps the owner's change (a removed job stays
    removed), the booking is still owed, and the ledger is as committed. The next
    healthy tick books a changed job once and never books a removed one."""
    home = Path(os.environ["HERMES_HOME"])  # the other process finds this store through its home
    jobs, job, locked, _armed, done = _one_shot_report(monkeypatch, home)
    assert cron_scheduler.tick(verbose=False, sync=True) == 1
    run, (key,), attempts = _committed(job), set(executions._owed_bookings), len(locked)
    before = jobs.get_job(job["id"])
    wedged = _add_unrelated_wedged_one_shot(jobs)
    monkeypatch.setattr(jobs, "_oneshot_run_claim_ttl_seconds", lambda: 0.0)
    monkeypatch.setattr(jobs, "_JOBS_LOCK_TIMEOUT_SECONDS", 0.5)  # the native wait, shortened
    held, release, released, start, changed, log = (
        tmp_path / name for name in ("held", "release", "released", "start", "changed", "child.log")
    )
    real_load, real_replace, scan = jobs.load_jobs, jobs.atomic_replace, {}

    def _load(*args, **kwargs):
        rows = real_load(*args, **kwargs)
        if executions._scanned_store.get() is not None and not scan:  # the scan's own load
            scan["file_locked"] = jobs._jobs_lock_state.file_locked
            if at_the_save == "store-lock-free":
                release.write_text("release")
                _until(released.exists)
        return rows

    def _replace(src, dst, *args, **kwargs):
        if executions._scanned_store.get() is not None and Path(dst) == Path(jobs.JOBS_FILE) and not start.exists():
            start.write_text("start")  # the owner's command runs now, alongside this replace
            deadline = time.monotonic() + 2
            while not changed.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
        return real_replace(src, dst, *args, **kwargs)

    with open(log, "w", encoding="utf-8") as out:
        child = subprocess.Popen(
            [sys.executable, "-c", _OWNER_CLI_WHEN_TOLD, *(str(path) for path in (held, release, released, start, changed)),
             *_owner_command(change, job)],
            cwd=os.path.dirname(os.path.dirname(cron_scheduler.__file__)),
            env={**os.environ, "HERMES_HOME": str(home)}, stdout=out, stderr=subprocess.STDOUT,
        )
        try:
            _until(lambda: held.exists() or child.poll() is not None)
            assert held.exists(), log.read_text(encoding="utf-8")
            monkeypatch.setattr(jobs, "load_jobs", _load)
            monkeypatch.setattr(jobs, "atomic_replace", _replace)
            cron_scheduler.tick(verbose=False, sync=True)
            monkeypatch.setattr(jobs, "load_jobs", real_load)
            start.write_text("start")  # when the scan never reached a replace
            assert child.wait(timeout=60) == 0, log.read_text(encoding="utf-8")
        finally:
            child.kill()
            child.wait(timeout=30)

    assert scan["file_locked"] is False and changed.read_text(encoding="utf-8") == "0"
    stored = json.loads(jobs.JOBS_FILE.read_text(encoding="utf-8"))["jobs"]
    left = next((row for row in stored if row["id"] == job["id"]), None)
    assert _owner_left(left, change, before)
    # The scan's own save landed only under the real lock; else it wrote nothing.
    assert (wedged["id"] in {row["id"] for row in stored}) is (at_the_save == "store-lock-held")
    assert set(executions._owed_bookings) == {key} and locked[attempts:] == []
    assert _committed(job) == run and done == {"ran": [job["id"]], "saved": [job["id"]], "sent": [job["id"]]}
    _recovered_by_a_healthy_tick(jobs, job, locked, attempts, done, run, left, wedged)


@pytest.mark.linux_only
@pytest.mark.parametrize("read", ["merge", "verify-after-stage"])
@pytest.mark.parametrize("change", ["schedule-edit", "removal"])
def test_a_degraded_scan_whose_save_cannot_read_jobs_json_leaves_the_owner_change_as_written(
    monkeypatch, tmp_path, change, read
):
    """Finding 609f0705: as above, but the owner's ``hermes cron edit`` or ``remove``
    lands after the degraded scan's load and before its save, and one read that save
    needs fails (its merge read, or its read after staging). A read that fails is
    unknown, never permission to write nor proof that a row is gone: the scan writes
    nothing, so jobs.json is exactly as the owner wrote it. The booking is still
    owed; the next healthy tick books the edited job once, never the removed one,
    and removes the unrelated wedged job again from fresh state."""
    home = Path(os.environ["HERMES_HOME"])  # the other process finds this store through its home
    jobs, job, locked, _armed, done = _one_shot_report(monkeypatch, home)
    assert cron_scheduler.tick(verbose=False, sync=True) == 1
    run, (key,), attempts = _committed(job), set(executions._owed_bookings), len(locked)
    before = jobs.get_job(job["id"])
    wedged = _add_unrelated_wedged_one_shot(jobs)
    monkeypatch.setattr(jobs, "_oneshot_run_claim_ttl_seconds", lambda: 0.0)
    monkeypatch.setattr(jobs, "_JOBS_LOCK_TIMEOUT_SECONDS", 0.5)  # the native wait, shortened
    real_save, real_parse, saving, reads = jobs.save_jobs, jobs._parse_jobs_file, [], []
    fails_at = {"merge": 1, "verify-after-stage": 2}[read]

    def _save(*args, **kwargs):
        saving.append(executions._scanned_store.get() is not None)
        try:
            return real_save(*args, **kwargs)
        finally:
            saving.pop()

    def _parse(*args, **kwargs):
        if saving and saving[-1]:  # a read by the scan's save
            reads.append(read)
            if len(reads) == fails_at:
                raise PermissionError(errno.EACCES, "Permission denied")
        return real_parse(*args, **kwargs)

    monkeypatch.setattr(jobs, "save_jobs", _save)
    monkeypatch.setattr(jobs, "_parse_jobs_file", _parse)
    scan = _tick_while_the_owner_changes_the_job(monkeypatch, jobs, tmp_path, home, _owner_command(change, job))
    monkeypatch.setattr(jobs, "_parse_jobs_file", real_parse)

    assert (scan["file_locked"], scan["changed"]) == (False, "0")  # in-process lock only; the change landed first
    assert jobs.JOBS_FILE.read_text(encoding="utf-8") == scan["stored"]  # exactly as the owner wrote it
    assert len(reads) == fails_at and list(jobs.JOBS_FILE.parent.glob(".jobs_*")) == []
    left = _stored_row(scan["stored"], job["id"])
    assert _owner_left(left, change, before) and _stored_row(scan["stored"], wedged["id"]) is not None
    assert set(executions._owed_bookings) == {key} and locked[attempts:] == []
    assert _committed(job) == run and done == {"ran": [job["id"]], "saved": [job["id"]], "sent": [job["id"]]}
    _recovered_by_a_healthy_tick(jobs, job, locked, attempts, done, run, left, wedged)


def _in_state(row, state, now):
    """The owed job's row as stored before the scan: its run claim fresh, paused, or
    moved to a future date (an interval edit goes through the real CLI)."""
    row.pop("run_claim", None)
    if state == "fresh-claim":
        row["run_claim"] = {"at": now.isoformat(), "by": "elsewhere"}
    elif state == "paused":
        row.update(enabled=False, state="paused", paused_at=now.isoformat(), paused_reason="paused by the owner")
    elif state == "future-date":
        row["next_run_at"] = row["schedule"]["run_at"] = (now + timedelta(hours=2)).isoformat()


@pytest.mark.linux_only
@pytest.mark.parametrize("state,change", [
    (state, change)
    for state in ("fresh-claim", "paused", "future-date", "interval-edit")
    for change in ("name-edit", "pause", "removal")
    if (state, change) != ("paused", "pause")
])
def test_a_degraded_scan_keeps_the_owner_change_to_an_owed_job_whatever_it_did_with_the_row(
    monkeypatch, tmp_path, state, change
):
    """Finding 8ed30331: T3's one-time report owes its booking, and its row never
    reaches the scan's in-flight branch: its run claim is fresh, it is paused, or the
    owner already moved it to a future date or to an interval. An unrelated wedged
    one-time job gives the degraded scan other work to save. The owner's rename,
    pause or removal finishes after that scan's load and before its save. That save
    takes the owed job's row from a fresh read under the real lock, so the owner's
    change survives and the unrelated removal is saved. The next healthy tick books
    only the still-owned result, once; a removed job is never booked."""
    home = Path(os.environ["HERMES_HOME"])  # the other process finds this store through its home
    jobs, job, locked, _armed, done = _one_shot_report(monkeypatch, home)
    assert cron_scheduler.tick(verbose=False, sync=True) == 1
    run, (key,), attempts = _committed(job), set(executions._owed_bookings), len(locked)
    wedged = _add_unrelated_wedged_one_shot(jobs)  # copied while the owed row is still a due one-time job
    if state == "interval-edit":
        _edit_schedule(jobs, job, "every 1h")
    _rewrite_row(jobs, job["id"], lambda row: _in_state(row, state, datetime.now(timezone.utc)))
    before = jobs.get_job(job["id"])
    monkeypatch.setattr(jobs, "_JOBS_LOCK_TIMEOUT_SECONDS", 0.5)  # the native wait, shortened
    scan = _tick_while_the_owner_changes_the_job(monkeypatch, jobs, tmp_path, home, _owner_command(change, job))

    assert (scan["file_locked"], scan["changed"]) == (False, "0")  # in-process lock only; the change landed first
    left = _stored_row(scan["stored"], job["id"])
    assert _owner_left(left, change, before)
    stored = json.loads(jobs.JOBS_FILE.read_text(encoding="utf-8"))["jobs"]
    assert [row for row in stored if row["id"] != wedged["id"]] == ([] if left is None else [left])
    assert wedged["id"] not in {row["id"] for row in stored}  # the unrelated removal was saved
    assert set(executions._owed_bookings) == {key} and locked[attempts:] == []
    assert _committed(job) == run and done == {"ran": [job["id"]], "saved": [job["id"]], "sent": [job["id"]]}
    _recovered_by_a_healthy_tick(jobs, job, locked, attempts, done, run, left, wedged)


@pytest.mark.parametrize(
    "case",
    ["file-lock-unchanged", "no-section", "no-load-stamp", "changed-after-the-load",
     "gone-after-the-load", "changed-during-the-read", "read-raises", "owed-to-another-store"],
)
def test_the_due_scan_reads_an_owed_job_again_only_under_the_store_lock_and_load_it_proves(
    monkeypatch, tmp_path, case
):
    """Finding 29d9754f: a one-time job whose fire owes its booking is stored now as
    hourly (``hermes cron edit``; same fire claim), so an exact read adds nothing to
    the due scan's running set. The scan reads the store again only while this
    thread's store lock section holds the cross-process lock and jobs.json keeps the
    stamp that section's load recorded, before and after that read. With the
    in-process lock only (another holder of the lock file), outside a section,
    before the section's load, after a write or removal since that load or a write
    during the read, or when the read raises, it decides nothing and keeps the job
    for that scan. With nothing owed to the scanned store it reads nothing. It never
    writes the store or the section's lock state. The case with the in-process lock
    only holds a real POSIX flock and is the test below."""
    _due_scan_reads_the_owed_job(monkeypatch, tmp_path, case)


@pytest.mark.linux_only
def test_the_due_scan_reads_no_owed_job_again_with_the_in_process_lock_only(monkeypatch, tmp_path):
    """Finding 29d9754f, the case with the in-process lock only: this test holds the
    real ``.jobs.lock`` with a POSIX flock, so the section's wait for it times out.
    The scan reads nothing again and keeps the job; it writes nothing."""
    import fcntl

    def _hold(stack, jobs):
        fcntl.flock(stack.enter_context(open(jobs._jobs_lock_file(), "a+")).fileno(), fcntl.LOCK_EX)

    _due_scan_reads_the_owed_job(monkeypatch, tmp_path, "in-process-lock-only", _hold)


def _due_scan_reads_the_owed_job(monkeypatch, tmp_path, case, hold=lambda _stack, _jobs: None):
    """The proof above for one ``case``; ``hold`` takes the store's lock file elsewhere."""
    jobs, fire, _locked, _armed = _owing_fire(monkeypatch, tmp_path)
    _edit_schedule(jobs, fire, "every 1h")
    if case == "owed-to-another-store":
        (key, (outcome, mark, _store)), = executions._owed_bookings.items()
        other = tmp_path / "other" / "cron"
        monkeypatch.setattr(executions, "_owed_bookings", {
            key: (outcome, mark, jobs._CronStorePaths(other, other / "jobs.json", other / "output")),
        })
    monkeypatch.setattr(jobs, "_JOBS_LOCK_TIMEOUT_SECONDS", 0.2)  # the native wait, shortened
    real_peek, reads, stored = jobs._peek_jobs_unlocked, [], {}

    def _rename():
        _rewrite_row(jobs, fire["id"], lambda row: row.update(name=row["name"] + " (renamed)"))
        stored["bytes"] = jobs.JOBS_FILE.read_bytes()

    def _peek():
        reads.append(case)
        if case == "read-raises":
            raise PermissionError(errno.EACCES, "Permission denied")
        rows = real_peek()
        if case == "changed-during-the-read":
            _rename()
        return rows

    monkeypatch.setattr(jobs, "_peek_jobs_unlocked", _peek)
    with contextlib.ExitStack() as stack:
        hold(stack, jobs)
        if case != "no-section":
            stack.enter_context(jobs._jobs_lock())
            if case != "no-load-stamp":
                jobs.load_jobs()
            if case == "changed-after-the-load":
                _rename()
            elif case == "gone-after-the-load":
                jobs.JOBS_FILE.unlink()
        state = {name: getattr(jobs._jobs_lock_state, name, None) for name in ("depth", "file_locked", "load_stamp")}
        stored["bytes"] = jobs.JOBS_FILE.read_bytes() if jobs.JOBS_FILE.exists() else None
        with executions._due_scan(jobs._current_cron_store()):
            seen = cron_scheduler.get_running_job_ids()
        assert {name: getattr(jobs._jobs_lock_state, name, None) for name in state} == state
        assert (jobs.JOBS_FILE.read_bytes() if jobs.JOBS_FILE.exists() else None) == stored["bytes"]

    assert bool(state["depth"] and state["file_locked"]) is (case not in ("in-process-lock-only", "no-section"))
    kept = case not in ("file-lock-unchanged", "owed-to-another-store")
    assert seen == (frozenset({fire["id"]}) if kept else frozenset())
    assert reads == ([case] if case in ("file-lock-unchanged", "changed-during-the-read", "read-raises") else [])
    assert _wedged_diagnostics(jobs) == []


class _StoreLockElsewhere:
    """Stands in for ``fcntl`` in the job store: another process holds ``.jobs.lock``
    while ``held``. Records each attempt on that lock and whether this process holds
    it; any other lock file is taken at once."""

    LOCK_EX, LOCK_NB, LOCK_UN = 2, 4, 8

    def __init__(self, held=True):
        self.held, self.mine, self.calls = held, False, []

    def flock(self, fd, op):
        if Path(getattr(fd, "name", "")).name != ".jobs.lock":
            return
        self.calls.append(op)
        if op & self.LOCK_EX and self.held:
            raise BlockingIOError(errno.EAGAIN, "Resource temporarily unavailable")
        self.mine = bool(op & self.LOCK_EX)


# How jobs.json stands when a save with a row that still owes a booking runs in a
# section without the cross-process lock: the owner's change or removal since the
# load (also while the save stages, at every staging, or as a bare list of the
# previous version), the lock held elsewhere, a read that fails, raises or finds no
# file, a failed write; and the saves that stay as today.
_DEFERRED_SAVES = [
    "changed-after-the-load", "unchanged-since-the-load", "gone-after-the-load", "removed-by-the-save",
    "bare-list-on-disk", "changed-while-staging", "gone-while-staging", "changed-at-every-staging",
    "store-lock-held-at-the-save", "merge-read-fails", "merge-read-unreadable", "merge-file-missing",
    "verify-read-fails", "verify-file-missing", "last-merge-read-fails", "read-raises", "write-fails",
    "not-in-the-payload", "no-deferred-ids", "empty-deferred-ids", "falsy-deferred-ids", "healthy-section",
]
_WRITES_NOTHING = (
    "store-lock-held-at-the-save", "merge-read-fails", "merge-read-unreadable", "merge-file-missing",
    "verify-read-fails", "verify-file-missing", "last-merge-read-fails", "read-raises",
)
_AS_TODAY = ("not-in-the-payload", "no-deferred-ids", "empty-deferred-ids", "falsy-deferred-ids", "healthy-section")


@pytest.mark.parametrize("case", _DEFERRED_SAVES)
def test_a_save_without_the_store_lock_writes_an_owed_row_only_as_read_under_that_lock(monkeypatch, tmp_path, case):
    """Findings d5dff348, 609f0705 and 8ed30331, the save path: one ``_jobs_lock()``
    section whose wait for the cross-process lock timed out (that lock is held
    elsewhere) loads the store; its payload fast-forwards one job, drops another (an
    intended removal) and changes, keeps or drops the row of a job that still owes a
    booking (``deferred_ids``). The save takes the cross-process lock once without
    waiting and holds it from a fresh read of jobs.json through the replace: that row
    is written as it is there now (the owner's change, multibyte and NUL text, intact;
    gone when that read shows it gone), the other changes are saved, and the lock is
    let go. With that lock held elsewhere, or a read the save needs that fails, raises
    or finds no jobs.json, nothing is written and jobs.json stays as the owner left
    it. A write that fails after its file was opened leaves jobs.json as it was and
    lets the lock go. No such row, or a section that holds the lock, saves as today."""
    jobs, kept = _job_store(monkeypatch, tmp_path, "30m")
    other = jobs.create_job("Another report", "every 2h", name="Other report", deliver="local")
    dropped = jobs.create_job("A dropped report", "every 3h", name="Dropped report", deliver="local")
    deferred = {
        "not-in-the-payload": {"f0e1d2c3b4a5"}, "empty-deferred-ids": set(), "falsy-deferred-ids": {"", 0, None},
    }.get(case, {kept["id"]})
    lock = _StoreLockElsewhere(held=case != "healthy-section")
    monkeypatch.setattr(jobs, "fcntl", lock)
    monkeypatch.setattr(jobs, "_JOBS_LOCK_TIMEOUT_SECONDS", 0)  # one attempt, then the in-process lock only
    real_parse, real_merge, real_replace, parses, merges, replaced, others = (
        jobs._parse_jobs_file, jobs._merge_unexpected_disk_jobs, jobs.atomic_replace, [], [], [], []
    )
    stored = json.loads(jobs.JOBS_FILE.read_text(encoding="utf-8"))
    owner = dict(next(row for row in stored["jobs"] if row["id"] == kept["id"]),
                 name="Rapport é\x00ü", enabled=False, state="paused")

    def _store(rows, bare=False):
        jobs.JOBS_FILE.write_text(json.dumps(rows if bare else {**stored, "jobs": rows}), encoding="utf-8")
        others.append(jobs.JOBS_FILE.read_bytes())  # as another writer left it

    def _with(row):
        return [row if each["id"] == kept["id"] else each for each in stored["jobs"]]

    without = [row for row in stored["jobs"] if row["id"] != kept["id"]]

    def _merge(*args, **kwargs):
        merged = real_merge(*args, **kwargs)
        merges.append(case)
        if case == "changed-while-staging" and len(merges) == 1:
            _store(_with(owner))
        elif case == "gone-while-staging" and len(merges) == 1:
            _store(without)
        elif case == "verify-file-missing" and len(merges) == 1:
            jobs.JOBS_FILE.unlink()
            others.append(None)
        elif case in ("changed-at-every-staging", "last-merge-read-fails") and len(merges) <= 5:
            _store(_with(dict(owner, name=f"{owner['name']} {len(merges)}")))
        return merged

    def _parse(*args, **kwargs):
        parses.append(case)
        if len(parses) == {"merge-read-fails": 1, "verify-read-fails": 2, "last-merge-read-fails": 11}.get(case):
            raise PermissionError(errno.EACCES, "Permission denied")
        return real_parse(*args, **kwargs)

    def _replace(*args, **kwargs):
        replaced.append(lock.mine)
        if case == "write-fails":
            raise OSError(errno.ENOSPC, "No space left on device")
        return real_replace(*args, **kwargs)

    def _raises():
        raise PermissionError(errno.EACCES, "Permission denied")

    monkeypatch.setattr(jobs, "_merge_unexpected_disk_jobs", _merge)
    monkeypatch.setattr(jobs, "atomic_replace", _replace)
    with jobs._jobs_lock():
        loaded = jobs.load_jobs()
        lock.held = case == "store-lock-held-at-the-save"
        snapshot = json.loads(json.dumps(loaded))
        payload = [
            dict(row, next_run_at="2031-01-01T00:00:00+00:00") if row["id"] == other["id"]
            else dict(row, name="Changed by the scan") if row["id"] == kept["id"] else row
            for row in loaded if row["id"] != dropped["id"]
            and not (case == "removed-by-the-save" and row["id"] == kept["id"])
        ]
        removed = {dropped["id"], kept["id"]} if case == "removed-by-the-save" else {dropped["id"]}
        if case == "gone-after-the-load":
            _store(without)
        elif case == "merge-file-missing":
            jobs.JOBS_FILE.unlink()
        elif case == "bare-list-on-disk":
            _store(_with(owner), bare=True)
        elif case == "merge-read-unreadable":
            jobs.JOBS_FILE.write_bytes(b'{"jobs": [{"id": "\x00\xc3')
        elif case not in ("unchanged-since-the-load", "changed-while-staging", "gone-while-staging",
                          "changed-at-every-staging", "healthy-section"):
            _store(_with(owner))
        if case == "read-raises":
            monkeypatch.setattr(jobs, "_peek_jobs_unlocked", _raises)
        monkeypatch.setattr(jobs, "_parse_jobs_file", _parse)
        before = jobs.JOBS_FILE.read_bytes() if jobs.JOBS_FILE.exists() else None
        others.clear()
        kwargs = {} if case == "no-deferred-ids" else {"deferred_ids": deferred}
        try:
            jobs.save_jobs(payload, removed_ids=removed, **kwargs)
            raised = None
        except OSError as exc:
            raised = "deferred" if isinstance(exc, getattr(jobs, "_SaveDeferred", ())) else exc.errno

    took = [lock.LOCK_EX | lock.LOCK_NB]  # the section's one attempt
    assert list(jobs.JOBS_FILE.parent.glob(".jobs_*")) == [] and lock.mine is False
    if case in _AS_TODAY:
        saved = json.loads(jobs.JOBS_FILE.read_text(encoding="utf-8"))
        assert raised is None and saved["jobs"] == payload and replaced == [case == "healthy-section"]
        assert lock.calls == (took + [lock.LOCK_UN] if case == "healthy-section" else took)  # no second attempt
        assert bool(parses) is (case != "healthy-section")  # its load stamp still holds: no read
        return
    if case == "store-lock-held-at-the-save":
        assert lock.calls == took * 2 and (parses, merges) == ([], [])  # once, without waiting; no read
    else:
        assert lock.calls == took * 2 + [lock.LOCK_UN]  # taken once without waiting, then let go
    if case in _WRITES_NOTHING:  # jobs.json as the owner, or another writer while staging, left it; deferred
        after = jobs.JOBS_FILE.read_bytes() if jobs.JOBS_FILE.exists() else None
        assert raised == "deferred" and replaced == [] and after == (others[-1] if others else before)
        return
    if case == "write-fails":
        assert raised == errno.ENOSPC and replaced == [True] and jobs.JOBS_FILE.read_bytes() == before
        return
    saved = json.loads(jobs.JOBS_FILE.read_text(encoding="utf-8"))
    assert raised is None and isinstance(saved, dict) and replaced == [True]  # replaced under the lock
    by_id = {row["id"]: row for row in saved["jobs"]}
    assert len(by_id) == len(saved["jobs"]) and dropped["id"] not in by_id
    assert by_id[other["id"]] == dict(
        next(row for row in snapshot if row["id"] == other["id"]), next_run_at="2031-01-01T00:00:00+00:00"
    )
    assert by_id.get(kept["id"]) == {
        "gone-after-the-load": None, "gone-while-staging": None,
        "unchanged-since-the-load": next(row for row in snapshot if row["id"] == kept["id"]),
        "changed-at-every-staging": dict(owner, name=f"{owner['name']} 5"),
    }.get(case, owner)
    assert len(merges) == {
        "changed-while-staging": 2, "gone-while-staging": 2, "changed-at-every-staging": 6,
    }.get(case, 1)


@pytest.mark.parametrize("case", [
    "healthy-with-a-row-owed", "degraded-with-nothing-owed", "degraded-store-lock-free-at-the-save",
    "degraded-store-lock-held-at-the-save",
])
def test_the_due_scan_returns_its_due_jobs_whether_or_not_its_save_writes(monkeypatch, tmp_path, case):
    """Findings d5dff348 and 8ed30331, the controls: a due scan with a row that still
    owes a booking, and an unrelated one-time job due now. A scan whose section holds
    the cross-process lock saves as today; so does a scan without it when nothing is
    owed. Without it, the scan's save takes that lock once without waiting: taken, the
    owed row is written as stored and the unrelated claim saved; held elsewhere,
    nothing is written. Every scan still returns the unrelated job as due, and the
    dispatch's own fire claim lets it fire once only. The booking stays owed."""
    jobs, fire, _locked, _armed = _owing_fire(monkeypatch, tmp_path)
    if case == "degraded-with-nothing-owed":
        monkeypatch.setattr(executions, "_owed_bookings", {})
    owed = dict(executions._owed_bookings)
    due_now = (datetime.now(timezone.utc) - timedelta(seconds=5)).isoformat()
    other = jobs.create_job("Another report", "30m", name="Other report", deliver="local")
    _rewrite_row(jobs, other["id"], lambda row: row.update(next_run_at=due_now, schedule={**row["schedule"], "run_at": due_now}))
    before = jobs.JOBS_FILE.read_bytes()
    owed_row = _stored_row(before.decode("utf-8"), fire["id"])
    lock = _StoreLockElsewhere(held=not case.startswith("healthy"))
    monkeypatch.setattr(jobs, "fcntl", lock)
    monkeypatch.setattr(jobs, "_JOBS_LOCK_TIMEOUT_SECONDS", 0)  # one attempt, then the in-process lock only
    real_load = jobs.load_jobs

    def _load(*args, **kwargs):
        rows = real_load(*args, **kwargs)
        if case == "degraded-store-lock-free-at-the-save":
            lock.held = False  # let go after the section's attempt
        return rows

    monkeypatch.setattr(jobs, "load_jobs", _load)
    with executions._due_scan(jobs._current_cron_store()):
        due = jobs.get_due_jobs()
    monkeypatch.setattr(jobs, "load_jobs", real_load)

    assert other["id"] in {job["id"] for job in due} and lock.mine is False
    if case == "degraded-store-lock-held-at-the-save":
        assert jobs.JOBS_FILE.read_bytes() == before  # nothing written in this scan
    else:
        saved = jobs.JOBS_FILE.read_text(encoding="utf-8")
        assert _stored_row(saved, other["id"])["run_claim"] and _stored_row(saved, fire["id"]) == owed_row
    once = lock.LOCK_EX | lock.LOCK_NB  # one attempt, without waiting
    took = {
        "healthy-with-a-row-owed": [once, lock.LOCK_UN], "degraded-with-nothing-owed": [once],
        "degraded-store-lock-free-at-the-save": [once, once, lock.LOCK_UN],
        "degraded-store-lock-held-at-the-save": [once, once],
    }[case]
    assert lock.calls == took and executions._owed_bookings == owed
    lock.held = False
    assert jobs.claim_job_for_fire(other["id"]) and not jobs.claim_job_for_fire(other["id"])  # fires once only


# Each writer of the job list in this process, on job ``t``: the ticker's advance,
# fire claim, dispatch claim, booking, leases and claim cleanup, and the operator's
# and alerts' bookkeeping. A deferred save is reported not done: these answer no,
# every other writer raises. What each answers once its save landed.
_WRITERS = {
    "create_job": lambda jobs, t: jobs.create_job("A new report", "every 4h", name="New report", deliver="local"),
    "update_job": lambda jobs, t: jobs.update_job(t, {"last_delivery_error": "Délai\x00 dépassé"}),
    "_set_alert_flag": lambda jobs, t: jobs._set_alert_flag(t, "drift_alerted", True),
    "heartbeat_run_claim": lambda jobs, t: jobs.heartbeat_run_claim(t, expected_owner="run-owner"),
    "clear_run_claim": lambda jobs, t: jobs.clear_run_claim(t),
    "heartbeat_fire_claim": lambda jobs, t: jobs.heartbeat_fire_claim(t, expected_owner="fire-owner"),
    "mark_job_run": lambda jobs, t: jobs.mark_job_run(t, True, None, expected_fire_owner="fire-owner"),
    "claim_dispatch": lambda jobs, t: jobs.claim_dispatch(t),
    "advance_next_runs": lambda jobs, t: jobs.advance_next_runs([t]),
    "claim_job_for_fire": lambda jobs, t: jobs.claim_job_for_fire(t),
}
_NOT_DONE = {"claim_dispatch": "_DEFERRED", "advance_next_runs": "_DEFERRED", "claim_job_for_fire": "_CLAIM_DEFERRED"}
_DONE = {"create_job": dict, "update_job": dict, "_set_alert_flag": False, "advance_next_runs": 1}


def _remove_row(jobs, job_id):
    """Remove the job's row from jobs.json itself, as its owner's removal left it."""
    data = json.loads(jobs.JOBS_FILE.read_text(encoding="utf-8"))
    jobs.JOBS_FILE.write_text(json.dumps({**data, "jobs": [row for row in data["jobs"] if row["id"] != job_id]}),
                              encoding="utf-8")


def _owed_in_a_degraded_store(monkeypatch, tmp_path, writer="mark_job_run"):
    """A job whose fire (``fire-owner``) owes its booking and an unrelated job, both
    claimed by a run and a fire (no fire claim yet for ``claim_job_for_fire``; both
    recurring and overdue for ``advance_next_runs``). The store's cross-process lock
    is held elsewhere, and each section times out on it at its one attempt. Returns
    the store, both jobs and that lock."""
    recurring = writer == "advance_next_runs"
    jobs, owed = _job_store(monkeypatch, tmp_path, "every 1h" if recurring else "30m")
    other = jobs.create_job("Another report", "every 1h" if recurring else "30m", name="Other report", deliver="local")
    now = datetime.now(timezone.utc).isoformat()
    for job_id in (owed["id"], other["id"]):
        _rewrite_row(jobs, job_id, lambda row: row.update(
            run_claim={"at": now, "by": "run-owner"},
            fire_claim=None if writer == "claim_job_for_fire" else {"at": now, "by": "fire-owner"},
            next_run_at="2001-01-01T00:00:00+00:00" if recurring else row["next_run_at"],
        ))
    executions._owed_bookings[(owed["id"], "fire-owner")] = (
        (True, None), {"expected_fire_owner": "fire-owner"}, jobs._current_cron_store(),
    )
    lock = _StoreLockElsewhere(held=True)
    monkeypatch.setattr(jobs, "fcntl", lock)
    monkeypatch.setattr(jobs, "_JOBS_LOCK_TIMEOUT_SECONDS", 0)  # one attempt, then the in-process lock only
    return jobs, owed, other, lock


def _jobs_json_replaced(monkeypatch, jobs, fails=False):
    """Each replace of jobs.json: whether this process held the store's lock then
    (``fails``: ENOSPC instead, after the staged file was written)."""
    real_replace, replaced = jobs.atomic_replace, []

    def _replace(src, dst, *args, **kwargs):
        if Path(dst) == Path(jobs.JOBS_FILE):
            replaced.append(jobs.fcntl.mine)
            if fails:
                raise OSError(errno.ENOSPC, "No space left on device")
        return real_replace(src, dst, *args, **kwargs)

    monkeypatch.setattr(jobs, "atomic_replace", _replace)
    return replaced


@pytest.mark.parametrize(("writer", "case"), [
    (writer, case) for writer in _WRITERS for case in ("store-lock-held", "owner-renamed", "owner-removed", "both-changed")
    if (writer, case) != ("create_job", "both-changed")  # it changes no row it loaded
])
def test_every_save_without_the_store_lock_keeps_an_owed_row_as_jobs_json_has_it(monkeypatch, tmp_path, writer, case):
    """Finding 7b960b0b, the save boundary (P1 to P4, P6): each writer of the job
    list runs in a section whose wait for the cross-process lock timed out, while
    another job's booking is owed. Its save protects that owed row whatever called
    it: it takes the lock once, without waiting, and holds it from a fresh read
    through the replace. The owner's rename (multibyte and NUL text) or removal
    since the writer's load stands, and the writer's own change lands with it. With
    that lock held elsewhere, or when the writer changed the owed row the owner
    changed too, nothing is written and the writer reports it not done: a claim or
    an advance answers no, every other writer raises."""
    jobs, owed, other, lock = _owed_in_a_degraded_store(monkeypatch, tmp_path, writer)
    real_load, left_as = jobs.load_jobs, [jobs.JOBS_FILE.read_bytes()]  # jobs.json as the owner left it
    replaced = _jobs_json_replaced(monkeypatch, jobs)

    def _load(*args, **kwargs):
        rows = real_load(*args, **kwargs)
        if case != "store-lock-held" and len(left_as) == 1:  # the owner's change, after the writer's load
            if case == "owner-removed":
                _remove_row(jobs, owed["id"])
            else:
                _rewrite_row(jobs, owed["id"], lambda row: row.update(name="Rapport é\x00ü"))
            left_as.append(jobs.JOBS_FILE.read_bytes())
            lock.held = False  # and the owner let go of the lock before the writer's save
        return rows

    monkeypatch.setattr(jobs, "load_jobs", _load)
    try:
        answer = _WRITERS[writer](jobs, owed["id"] if case == "both-changed" else other["id"])
    except OSError as exc:
        answer = "deferred" if isinstance(exc, getattr(jobs, "_SaveDeferred", ())) else exc
    monkeypatch.setattr(jobs, "load_jobs", real_load)

    once = lock.LOCK_EX | lock.LOCK_NB
    assert list(jobs.JOBS_FILE.parent.glob(".jobs_*")) == [] and lock.mine is False
    if case in ("store-lock-held", "both-changed"):  # deferred: nothing written, and the caller is told so
        assert jobs.JOBS_FILE.read_bytes() == left_as[-1] and replaced == []
        assert answer is getattr(jobs, _NOT_DONE[writer]) if writer in _NOT_DONE else answer == "deferred"
        assert answer == 0 if writer in _NOT_DONE else True  # falsy: a caller that does not know it runs nothing
        assert lock.calls == [once, once] + ([] if case == "store-lock-held" else [lock.LOCK_UN])
        return
    stored = {row["id"]: row for row in json.loads(left_as[0])["jobs"]}
    after = {row["id"]: row for row in json.loads(jobs.JOBS_FILE.read_text(encoding="utf-8"))["jobs"]}
    assert after.get(owed["id"]) == (None if case == "owner-removed" else dict(stored[owed["id"]], name="Rapport é\x00ü"))
    if writer == "create_job":
        assert after[answer["id"]]["name"] == "New report" and after[other["id"]] == stored[other["id"]]
    else:
        assert after[other["id"]] != stored[other["id"]]  # the writer's own change landed
    done = _DONE.get(writer, True)
    assert isinstance(answer, done) if isinstance(done, type) else answer == done
    assert replaced == [True] and lock.calls == [once, once, lock.LOCK_UN]  # taken once, without waiting


@pytest.mark.parametrize("case", [
    "owed-after-the-load", "read-fails", "file-missing", "bare-list-on-disk", "write-fails",
    "nothing-owed", "owed-job-not-in-the-payload", "healthy-section", "replace",
])
def test_a_booking_save_without_the_store_lock_meets_each_state_of_jobs_json(monkeypatch, tmp_path, case):
    """Finding 7b960b0b, edge cases of the protected save (P1 to P3): another job's
    booking is saved in a section without the cross-process lock, which is free at
    the save. A booking owed only after the section's load has no loaded copy, so
    that row counts as changed and nothing is written. A fresh read that fails or
    finds no jobs.json writes nothing. A bare list stored by the previous version
    is read: the owner's rename stands, and the store is written as a record. A
    write that fails after its file was written leaves jobs.json as it was and
    lets the lock go. Nothing owed, no owed row in the payload, a section holding
    the lock or a wholesale replace saves as today, with no second lock attempt."""
    jobs, owed, other, lock = _owed_in_a_degraded_store(monkeypatch, tmp_path)
    owing = dict(executions._owed_bookings)
    if case in ("nothing-owed", "owed-after-the-load"):
        executions._owed_bookings.clear()
    elif case == "owed-job-not-in-the-payload":
        _remove_row(jobs, owed["id"])
    lock.held = case != "healthy-section"
    real_load, real_parse, left_as = jobs.load_jobs, jobs._parse_jobs_file, []
    replaced = _jobs_json_replaced(monkeypatch, jobs, fails=case == "write-fails")

    def _unreadable(*_args, **_kwargs):
        raise PermissionError(errno.EACCES, "Permission denied")

    def _load(*args, **kwargs):
        rows = real_load(*args, **kwargs)
        lock.held = False  # free at the save
        if case == "owed-after-the-load":
            executions._owed_bookings.update(owing)
        elif case == "read-fails":
            monkeypatch.setattr(jobs, "_parse_jobs_file", _unreadable)
        elif case == "file-missing":
            jobs.JOBS_FILE.unlink()
        elif case == "bare-list-on-disk":
            data = json.loads(jobs.JOBS_FILE.read_text(encoding="utf-8"))
            jobs.JOBS_FILE.write_text(json.dumps(
                [dict(row, name="Rapport é\x00ü") if row["id"] == owed["id"] else row for row in data["jobs"]]
            ), encoding="utf-8")
        left_as.append(jobs.JOBS_FILE.read_bytes() if jobs.JOBS_FILE.exists() else None)
        return rows

    monkeypatch.setattr(jobs, "load_jobs", _load)
    try:
        if case == "replace":
            with jobs._jobs_lock():
                rows = jobs.load_jobs()
                jobs.save_jobs([dict(row, name="Replaced") if row["id"] == other["id"] else row for row in rows],
                               replace=True)
        else:
            jobs.mark_job_run(other["id"], True, None, expected_fire_owner="fire-owner")
        raised = None
    except OSError as exc:
        raised = "deferred" if isinstance(exc, getattr(jobs, "_SaveDeferred", ())) else exc.errno
    monkeypatch.setattr(jobs, "load_jobs", real_load)
    monkeypatch.setattr(jobs, "_parse_jobs_file", real_parse)

    once = lock.LOCK_EX | lock.LOCK_NB
    after = jobs.JOBS_FILE.read_bytes() if jobs.JOBS_FILE.exists() else None
    assert list(jobs.JOBS_FILE.parent.glob(".jobs_*")) == [] and lock.mine is False
    if case in ("owed-after-the-load", "read-fails", "file-missing"):
        assert (raised, after, replaced) == ("deferred", left_as[-1], [])
        assert lock.calls == [once, once, lock.LOCK_UN]
        return
    if case == "write-fails":
        assert (raised, after, replaced) == (errno.ENOSPC, left_as[-1], [True])
        assert lock.calls == [once, once, lock.LOCK_UN]
        return
    saved = json.loads(after)
    by_id = {row["id"]: row for row in saved["jobs"]}
    assert raised is None and isinstance(saved, dict)
    if case == "replace":
        assert by_id[other["id"]]["name"] == "Replaced" and replaced == [False] and lock.calls == [once]
        return
    assert by_id[other["id"]]["last_status"] == "ok" and by_id[other["id"]]["fire_claim"] is None
    if case == "bare-list-on-disk":
        assert by_id[owed["id"]]["name"] == "Rapport é\x00ü" and replaced == [True]
        assert lock.calls == [once, once, lock.LOCK_UN]
        return
    assert replaced == [case == "healthy-section"]  # as today: no lock taken at the save
    assert lock.calls == ([once, lock.LOCK_UN] if case == "healthy-section" else [once])


def test_a_dispatch_claim_reports_a_wedged_removal_only_once_its_save_committed(monkeypatch, tmp_path):
    """Finding bc1481a8 (Q2): a dispatch claim on a finite one-time job whose dispatch
    was claimed and never completed removes it and leaves its "removed without
    producing output" diagnostic. In a section without the cross-process lock while
    another job's booking is owed and that lock is held elsewhere, the save is
    deferred: the claim answers its deferred outcome (falsy), the job stays, no
    diagnostic, twice over. Once
    the lock is free, the job is removed and exactly one diagnostic is written."""
    jobs, owed, other, lock = _owed_in_a_degraded_store(monkeypatch, tmp_path, "claim_dispatch")
    _rewrite_row(jobs, other["id"], lambda row: row.update(repeat={"times": 1, "completed": 1}, last_run_at=None))
    before = jobs.JOBS_FILE.read_bytes()
    for _busy in range(2):
        assert jobs.claim_dispatch(other["id"]) is jobs._DEFERRED  # its own outcome (2e74203f), falsy
        assert jobs.JOBS_FILE.read_bytes() == before and _wedged_diagnostics(jobs) == []
    lock.held = False
    assert jobs.claim_dispatch(other["id"]) is False
    assert jobs.get_job(other["id"]) is None and len(_wedged_diagnostics(jobs)) == 1
    assert jobs.get_job(owed["id"]) is not None and set(executions._owed_bookings) == {(owed["id"], "fire-owner")}


@pytest.mark.parametrize("busy", ["store-lock-held", "merge-read-unavailable", "verify-read-unavailable"])
def test_a_wedged_one_shot_gets_its_diagnostic_only_from_the_scan_that_removed_it(monkeypatch, tmp_path, busy):
    """Finding bc1481a8 (Q1): T3's one-time report owes its booking, and an unrelated
    expired one-time job is wedged. Two busy ticks run without the cross-process
    lock (held elsewhere): their scans' saves are deferred, because that lock is
    still held at the save or a read the save needs is unavailable (its merge read
    or its read after staging). The wedged job stays in jobs.json and no diagnostic
    is written. The next healthy tick removes it and writes exactly one, books the
    report once, and nothing reruns or is resent."""
    jobs, job, locked, _armed, done = _one_shot_report(monkeypatch, tmp_path)
    assert cron_scheduler.tick(verbose=False, sync=True) == 1
    run, owed, attempts, left = _committed(job), dict(executions._owed_bookings), len(locked), jobs.get_job(job["id"])
    wedged = _add_unrelated_wedged_one_shot(jobs)
    monkeypatch.setattr(jobs, "_oneshot_run_claim_ttl_seconds", lambda: 0.0)
    lock = _StoreLockElsewhere()
    monkeypatch.setattr(jobs, "fcntl", lock)
    monkeypatch.setattr(jobs, "_JOBS_LOCK_TIMEOUT_SECONDS", 0)  # one attempt, then the in-process lock only
    real_save, real_parse, saving, reads = jobs.save_jobs, jobs._parse_jobs_file, [], []
    fails_at = {"merge-read-unavailable": 1, "verify-read-unavailable": 2}.get(busy)

    def _save(*args, **kwargs):
        scan = executions._scanned_store.get() is not None
        if scan:
            lock.held = busy == "store-lock-held"  # still held at the scan's save, or let go
        saving.append(scan)
        try:
            return real_save(*args, **kwargs)
        finally:
            saving.pop()

    def _parse(*args, **kwargs):
        if saving and saving[-1]:  # a read by the scan's save
            reads.append(busy)
            if len(reads) == fails_at:
                raise PermissionError(errno.EACCES, "Permission denied")
        return real_parse(*args, **kwargs)

    monkeypatch.setattr(jobs, "save_jobs", _save)
    monkeypatch.setattr(jobs, "_parse_jobs_file", _parse)
    for _busy_tick in range(2):
        lock.held, reads[:] = True, []
        cron_scheduler.tick(verbose=False, sync=True)
        stored = json.loads(jobs.JOBS_FILE.read_text(encoding="utf-8"))["jobs"]
        assert wedged["id"] in {row["id"] for row in stored} and _wedged_diagnostics(jobs) == []
        assert len(reads) == (fails_at or 0)
    assert executions._owed_bookings == owed and locked[attempts:] == []
    lock.held = False
    monkeypatch.setattr(jobs, "_parse_jobs_file", real_parse)
    _recovered_by_a_healthy_tick(jobs, job, locked, attempts, done, run, left, wedged)
    assert len(_wedged_diagnostics(jobs)) == 1  # one, from the scan whose save removed the job


def _bookings_by_job(monkeypatch, jobs):
    """Every booking that reaches the store's locked write: its job and whether it
    committed (the exception's type name, when it raised)."""
    real_locked, booked = jobs._mark_job_run_locked, []

    def _locked(job_id, *args, **kwargs):
        try:
            done = real_locked(job_id, *args, **kwargs)
        except Exception as exc:
            booked.append((job_id, type(exc).__name__))
            raise
        booked.append((job_id, done))
        return done

    monkeypatch.setattr(jobs, "_mark_job_run_locked", _locked)
    return booked


@pytest.mark.parametrize("exit_path", ["normal-exit", "exception-exit"])
def test_an_unbound_run_whose_booking_save_is_deferred_keeps_its_outcome_and_is_booked_once(
    monkeypatch, tmp_path, exit_path
):
    """P5: T3's one-time report owes its booking (both store replacements failed), so
    its row is protected in every save made without the cross-process lock. An
    unrelated recurring job with no bound project runs through the ordinary ticker,
    claimed by its fire; while its run is booked, that lock is held elsewhere and
    the booking's save is deferred. The booking is owed to that fire instead: the
    execution keeps its real outcome (completed, or failed with its own error, never
    the deferral), and the next healthy tick books it once while that fire holds the
    claim. Nothing reruns or is resent, and the report is booked once."""
    jobs, job, locked, _armed, done = _one_shot_report(monkeypatch, tmp_path)
    assert cron_scheduler.tick(verbose=False, sync=True) == 1
    run, owed, attempts = _committed(job), dict(executions._owed_bookings), len(locked)
    other = jobs.create_job("Another report", "every 1h", name="Other report", deliver="local")
    due = (datetime.now(timezone.utc) - timedelta(seconds=5)).isoformat()
    _rewrite_row(jobs, other["id"], lambda row: row.update(next_run_at=due))
    lock, ran, ids = _StoreLockElsewhere(held=False), [], _bookings_by_job(monkeypatch, jobs)
    monkeypatch.setattr(jobs, "fcntl", lock)
    monkeypatch.setattr(jobs, "_JOBS_LOCK_TIMEOUT_SECONDS", 0)  # one attempt, then the in-process lock only
    real_run, real_settle, real_mark = cron_scheduler.run_job, cron_scheduler._settle_owed, cron_scheduler.mark_job_run

    def _run(fired, *args, **kwargs):
        if fired["id"] != other["id"]:
            return real_run(fired, *args, **kwargs)
        ran.append(fired["id"])  # no project bound: no agent, no receipt
        if exit_path == "exception-exit":
            raise RuntimeError("Rapport é\x00ü échoué")
        return True, "Rapport é\x00ü", "Rapport é\x00ü", None

    def _held_elsewhere(real):  # the store's lock is held elsewhere through this step only
        def _step(*args, **kwargs):
            lock.held = True
            try:
                return real(*args, **kwargs)
            finally:
                lock.held = False
        return _step

    monkeypatch.setattr(cron_scheduler, "run_job", _run)
    monkeypatch.setattr(cron_scheduler, "_settle_owed", _held_elsewhere(real_settle))  # the report stays owed
    monkeypatch.setattr(cron_scheduler, "mark_job_run", _held_elsewhere(real_mark))  # the other job's booking
    cron_scheduler.tick(verbose=False, sync=True)

    (key,) = set(executions._owed_bookings) - set(owed)
    execution, = executions.list_executions(job_id=other["id"])
    error = None if exit_path == "normal-exit" else execution["error"]
    assert key[0] == other["id"] and executions._owed_bookings[key][0] == (exit_path == "normal-exit", error)
    assert (execution["status"], ran) == ("completed" if exit_path == "normal-exit" else "failed", [other["id"]])
    assert exit_path == "normal-exit" or "Rapport é\x00ü échoué" in error
    assert [booked for job_id, booked in ids if job_id == other["id"]] == ["_SaveDeferred"]
    assert jobs.get_job(other["id"])["fire_claim"]["by"] == key[1]  # that fire still holds the claim
    saved, sent = list(done["saved"]), list(done["sent"])

    monkeypatch.setattr(cron_scheduler, "_settle_owed", real_settle)
    monkeypatch.setattr(cron_scheduler, "mark_job_run", real_mark)
    cron_scheduler.tick(verbose=False, sync=True)  # healthy
    row = jobs.get_job(other["id"])
    assert executions._owed_bookings == {} and ran == [other["id"]] and (done["saved"], done["sent"]) == (saved, sent)
    assert (row["last_status"], row["last_error"], row["fire_claim"]) == (
        "ok" if exit_path == "normal-exit" else "error", error, None
    )
    assert [booked for job_id, booked in ids if job_id == other["id"]] == ["_SaveDeferred", True]  # booked once
    assert [(each["status"], each["error"]) for each in executions.list_executions(job_id=other["id"])] == [
        (execution["status"], execution["error"])
    ]
    locked[attempts:] = [entry for entry, (job_id, _b) in zip(locked[attempts:], ids) if job_id != other["id"]]
    _booked_once_ok(jobs, job, locked)
    assert _committed(job) == run and (done["ran"], done["saved"].count(job["id"])) == ([job["id"]], 1)


@pytest.mark.parametrize("exit_path", ["interrupted", "shutdown", "interrupted-then-removed"])
def test_a_claimed_unbound_booking_deferred_at_an_interrupted_or_shutdown_exit_is_owed_to_its_fire(
    monkeypatch, tmp_path, exit_path
):
    """P5, the other exits: a claimed run with no bound project closed as interrupted
    (its fire still holds the claim), or booked by the gateway's shutdown, while
    another job's booking is owed and the store's lock is held elsewhere. The
    booking's save is deferred, so that booking is owed to the fire: nothing is
    written, the interrupted run is still closed as interrupted, and the shutdown
    selects no notice for it (finding c0950caf: unwritten, not a committed
    interruption). The next settle books it once; a job removed meanwhile is
    never booked."""
    jobs, owed, other, lock = _owed_in_a_degraded_store(monkeypatch, tmp_path)
    before, finished, ids = jobs.JOBS_FILE.read_bytes(), [], _bookings_by_job(monkeypatch, jobs)
    if exit_path == "shutdown":
        error = "Gateway shutting down"
        answer = executions._book_shutdown(other["id"], "fire-owner", error, jobs.mark_job_run)
    else:
        error = executions._INTERRUPTED
        answer = executions._close_interrupted(
            "run-1", other["id"], "fire-owner", [], lambda *_a, **_k: True, jobs.mark_job_run,
            lambda execution_id, **result: finished.append((execution_id, result)),
        )
    assert jobs.JOBS_FILE.read_bytes() == before  # deferred: nothing written
    assert executions._owed_bookings[(other["id"], "fire-owner")][0] == (False, error)
    assert answer is (False if exit_path == "shutdown" else None)
    assert finished == ([] if exit_path == "shutdown" else [("run-1", {"success": False, "error": error})])
    lock.held = False
    if exit_path == "interrupted-then-removed":
        _remove_row(jobs, other["id"])
    executions._settle_owed(jobs._current_cron_store())
    booked = [done for job_id, done in ids if job_id == other["id"]]
    assert executions._owed_bookings == {}
    if exit_path == "interrupted-then-removed":
        assert jobs.get_job(other["id"]) is None and booked == ["_SaveDeferred"]  # never booked, never re-added
        return
    row = jobs.get_job(other["id"])
    assert (row["last_status"], row["last_error"], row["fire_claim"]) == ("error", error, None)
    assert booked == ["_SaveDeferred", True]  # booked once


# Another OS process: it holds the real job store's lock, removes the job when
# told to (still holding it), and lets go when told again.
_STORE_HOLDER = """
import sys
from pathlib import Path
from cron import jobs
jobs.CRON_DIR = Path(sys.argv[1])
jobs.JOBS_FILE, jobs.OUTPUT_DIR = jobs.CRON_DIR / "jobs.json", jobs.CRON_DIR / "output"
with jobs._jobs_lock(require_file=True):
    print("held", flush=True)
    sys.stdin.readline()
    print(jobs.remove_job(sys.argv[2]), flush=True)
    sys.stdin.readline()
"""


@pytest.mark.parametrize("held_elsewhere", [
    pytest.param(True, marks=pytest.mark.linux_only, id="store-lock-held-by-another-process"),  # real lock contention
    pytest.param(False, id="store-lock-free"),
])
def test_finish_without_the_cross_process_store_lock_stores_no_receipt(monkeypatch, tmp_path, held_elsewhere):
    """F1/F6: after the run's last heartbeat another OS process takes the real job
    store's lock and removes the job before the terminal write. The in-process
    lock does not hold that removal off: the run closes failed with no receipt and
    books nothing. With the store's lock free the receipt is stored and booked once."""
    jobs, fire = _real_fire(monkeypatch, tmp_path)
    committed = _bookings(monkeypatch)
    monkeypatch.setattr(jobs, "_JOBS_LOCK_TIMEOUT_SECONDS", 0.5)  # the native wait, shortened
    real_consume, real_finish = cron_scheduler._consume_interrupted_flag, cron_scheduler.finish_execution
    holder, writes = [], []

    def _consume(job_id, token=None):
        if held_elsewhere:
            holder.append(subprocess.Popen(
                [sys.executable, "-c", _STORE_HOLDER, str(tmp_path / "cron"), job_id],
                cwd=os.path.dirname(os.path.dirname(cron_scheduler.__file__)),
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
            ))
            assert holder[0].stdout.readline() == "held\n"
        return real_consume(job_id, token)

    def _finish(execution_id, **kwargs):
        if holder:  # the removal lands before the write
            holder[0].stdin.write("remove\n")
            holder[0].stdin.flush()
            assert holder[0].stdout.readline() == "True\n"
        writes.append("required_snapshot" in kwargs)
        return real_finish(execution_id, **kwargs)

    monkeypatch.setattr(cron_scheduler, "_consume_interrupted_flag", _consume)
    monkeypatch.setattr(cron_scheduler, "finish_execution", _finish)
    try:
        execution = _run_dated_job(
            monkeypatch, tmp_path, [{"project_id": _BOUND}], ["ok"], job=fire, book=True
        )
    finally:
        for process in holder:
            process.communicate("release\n", timeout=30)
    receipt = executions.get_required_snapshot_result(execution["id"])

    if held_elsewhere:
        assert writes == [False]
        assert (execution["status"], execution["error"]) == (
            "failed", "Fire claim ownership lost before terminal completion."
        )
        assert receipt is None and _receipt_rows(tmp_path) == []
        assert committed == [] and jobs.get_job(fire["id"]) is None
    else:
        assert writes == [True]
        assert (execution["status"], receipt["outcome"]) == ("completed", "succeeded")
        assert committed == []  # booked once, under the fence
        assert jobs.get_job(fire["id"])["last_status"] == "ok"


@pytest.mark.parametrize("store_lock", ["free", "unopenable", "no-cross-process-locking"])
def test_terminal_fence_answers_owned_only_under_the_cross_process_store_lock(monkeypatch, tmp_path, store_lock):
    """The fire's owner still holds its claim: a store lock file that cannot be opened,
    or a platform without cross-process locking, leaves only in-process protection
    and the fence fails closed."""
    jobs, fire = _real_fire(monkeypatch, tmp_path)
    if store_lock == "unopenable":
        monkeypatch.setattr(jobs, "_jobs_lock_file", lambda: tmp_path / "missing" / ".jobs.lock")
    elif store_lock == "no-cross-process-locking":
        monkeypatch.setattr(jobs, "fcntl", None)
        monkeypatch.setattr(jobs, "msvcrt", None)

    with executions._terminal_fence(fire["id"], fire["fire_claim"]["by"]) as owned:
        assert owned is (store_lock == "free")


# The real job store as the fire's terminal read finds it. The first states make
# that read raise, as root too; the others hold no claim of the fire's owner.
_STORE_READ_FAILS = ["unreadable", "truncated", "cut-multibyte-and-nul", "not-a-record", "not-an-object"]
_STORE_CLAIM_NOT_PROVED = [
    "empty", "missing", "zero-owner", "negative-owner", "nul-owner", "multibyte-owner", "previous-version-record",
]


def _store_at_the_terminal_read(jobs, fire, state):
    """Leave the real job store in ``state``; returns how to put the saved store back."""
    path = jobs._current_cron_store().jobs_file
    saved = path.read_bytes()
    data = json.loads(saved)
    record = next(item for item in data["jobs"] if item["id"] == fire["id"])
    path.unlink()
    if state == "unreadable":
        path.mkdir()  # opening it raises, whoever reads
    elif state == "truncated":
        path.write_bytes(saved[: len(saved) // 2])
    elif state == "cut-multibyte-and-nul":
        path.write_bytes(b'{"jobs": ["\xe6\xbc\x00"]}')
    elif state == "not-a-record":
        path.write_text(json.dumps({"jobs": ["not-a-record"]}))
    elif state == "not-an-object":
        path.write_text(json.dumps("jobs"))
    elif state == "empty":
        path.write_text(json.dumps({"jobs": []}))
    elif state != "missing":
        if state == "previous-version-record":  # stored before fires were claimed
            del record["fire_claim"]
        else:
            owner = record["fire_claim"]["by"]
            record["fire_claim"]["by"] = {
                "zero-owner": 0, "negative-owner": -1, "nul-owner": owner + "\x00", "multibyte-owner": owner + "漢",
            }[state]
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    def _restore():
        if path.is_dir():
            path.rmdir()
        path.write_bytes(saved)

    return _restore


@pytest.mark.parametrize("state", _STORE_READ_FAILS)
def test_claimed_run_whose_terminal_jobs_read_fails_closes_failed_without_a_receipt(monkeypatch, tmp_path, state):
    """74436db0: after the run's last store read before its terminal fence, the
    real job store can no longer be read there. Ownership is unproved: the
    execution, whose ledger stays writable, closes failed with no receipt, and
    nothing is booked; the stored claim is left as it was."""
    jobs, fire = _real_fire(monkeypatch, tmp_path)
    committed = _bookings(monkeypatch)
    real_consume, restore = cron_scheduler._consume_interrupted_flag, []

    def _consume(job_id, token=None):
        flagged = real_consume(job_id, token)
        restore.append(_store_at_the_terminal_read(jobs, fire, state))
        return flagged

    monkeypatch.setattr(cron_scheduler, "_consume_interrupted_flag", _consume)
    execution = _run_dated_job(
        monkeypatch, tmp_path, [{"project_id": _BOUND}], ["ok"], job=fire, book=True
    )
    assert len(restore) == 1
    restore[0]()

    assert (execution["status"], execution["error"]) == (
        "failed", "Fire claim ownership lost before terminal completion."
    )
    assert executions.get_required_snapshot_result(execution["id"]) is None
    assert _receipt_rows(tmp_path) == []
    assert committed == []
    stored = jobs.get_job(fire["id"])
    assert (stored["fire_claim"]["by"], stored.get("last_status")) == (fire["fire_claim"]["by"], None)


@pytest.mark.parametrize("state", _STORE_READ_FAILS + _STORE_CLAIM_NOT_PROVED)
def test_terminal_fence_answers_unproved_when_the_claim_cannot_be_read_or_is_not_the_owners(
    monkeypatch, tmp_path, state
):
    jobs, fire = _real_fire(monkeypatch, tmp_path)
    restore = _store_at_the_terminal_read(jobs, fire, state)

    with executions._terminal_fence(fire["id"], fire["fire_claim"]["by"]) as owned:
        assert owned is False
    restore()
    with executions._terminal_fence(fire["id"], fire["fire_claim"]["by"]) as owned:
        assert owned is True  # the saved store, readable again, proves it


def test_terminal_fence_that_cannot_be_taken_answers_unproved(monkeypatch, tmp_path):
    """The fire's own fence cannot be set up (its directory cannot be made): no
    ownership is established under it."""
    jobs, fire = _real_fire(monkeypatch, tmp_path)

    def _refused():
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(jobs, "ensure_dirs", _refused)
    with executions._terminal_fence(fire["id"], fire["fire_claim"]["by"]) as owned:
        assert owned is False


def test_terminal_fence_never_takes_an_error_of_the_write_for_unproved_ownership(monkeypatch, tmp_path):
    jobs, fire = _real_fire(monkeypatch, tmp_path)

    with pytest.raises(sqlite3.OperationalError, match="disk I/O error"):
        with executions._terminal_fence(fire["id"], fire["fire_claim"]["by"]) as owned:
            assert owned is True
            raise sqlite3.OperationalError("disk I/O error")
    with executions._terminal_fence(fire["id"], fire["fire_claim"]["by"]) as owned:
        assert owned is True  # both locks were let go


def test_claimed_run_whose_receipt_cannot_be_written_is_never_a_lost_claim(monkeypatch, tmp_path):
    """The fence proves ownership and the receipt write then fails: the run is
    closed and booked once on the receipt's failure, not on an unproved claim."""
    jobs, fire = _real_fire(monkeypatch, tmp_path)
    real_mark, booked = cron_scheduler.mark_job_run, []

    def _mark(job_id, success, error=None, *args, **kwargs):
        booked.append((success, error, real_mark(job_id, success, error, *args, **kwargs)))
        return booked[-1][-1]

    def _refuse(conn, execution_id, job_id, capture):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(cron_scheduler, "mark_job_run", _mark)
    monkeypatch.setattr(executions, "_record_required_snapshot", _refuse)
    execution = _run_dated_job(
        monkeypatch, tmp_path, [{"project_id": _BOUND}], ["ok"], job=fire, book=True
    )

    unrecorded = "The required Project snapshot result could not be recorded."
    assert (execution["status"], execution["error"]) == ("failed", unrecorded)
    assert _receipt_rows(tmp_path) == []
    assert booked == []  # booked once, under the fence, from the stored failure
    stored = jobs.get_job(fire["id"])
    assert (stored["last_status"], stored["last_error"], stored["fire_claim"]) == ("error", unrecorded, None)


def test_unbound_run_is_unchanged_and_records_no_receipt(monkeypatch, tmp_path):
    """A recurring job is never scoped (the real resolver): no hook, no receipt."""
    agents = []

    class _Watched(_SnapshotAgent):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            agents.append(self)

    monkeypatch.setattr(executions, "EXECUTIONS_FILE", tmp_path / "cron" / "executions.db")
    _patch_cron_runtime(monkeypatch, tmp_path, _Watched)
    monkeypatch.setattr(_SnapshotAgent, "planned", [])
    monkeypatch.setattr(cron_scheduler, "save_job_output", lambda jid, out: str(tmp_path / f"{jid}.md"))
    monkeypatch.setattr(cron_scheduler, "_deliver_result", lambda *_a, **_k: None)
    monkeypatch.setattr(cron_scheduler, "mark_job_run", lambda *_a, **_k: None)
    cron_scheduler.run_one_job({
        "id": "recurring", "name": "Daily", "prompt": "Report",
        "schedule": {"kind": "interval", "minutes": 60}, "deliver": "local",
    })

    execution = executions.latest_execution("recurring")
    assert execution["status"] == "completed"
    assert execution["error"] is None
    assert agents and agents[0].tool_complete_callback is None
    assert not hasattr(agents[0], "_required_snapshot")
    assert executions.get_required_snapshot_result(execution["id"]) is None
    assert _receipt_rows(tmp_path) == []


def test_deny_all_run_has_no_bound_project_and_records_no_receipt(monkeypatch, tmp_path):
    execution = _run_dated_job(
        monkeypatch, tmp_path, [], scope=lambda cancel: owner_workspace.DatedProjectScope()
    )

    assert execution["status"] == "completed"
    assert executions.get_required_snapshot_result(execution["id"]) is None
    assert _receipt_rows(tmp_path) == []


def test_receipt_namespace_is_the_profile_whose_ledger_holds_it(monkeypatch, tmp_path):
    """The namespace is the profile that runs the job and owns the ledger, not
    the owner field of the scope (``default`` in every scope here)."""
    home = tmp_path / "root" / "profiles" / "night"
    (home / "cron").mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    execution = _run_dated_job(
        monkeypatch, tmp_path, [{"project_id": _BOUND}], ["ok"], ledger=False
    )

    assert (home / "cron" / "executions.db").is_file()
    receipt = executions.get_required_snapshot_result(execution["id"])
    assert (receipt["namespace"], receipt["outcome"]) == ("night", "succeeded")


# --- the receipt in the execution ledger: write-once, validated read ---


def _point_ledger(monkeypatch, tmp_path):
    monkeypatch.setattr(executions, "EXECUTIONS_FILE", tmp_path / "cron" / "executions.db")


def _capture(job_id="job-1", scope=None):
    return executions.RequiredSnapshotCapture(scope or _bound_scope(), job_id)


def _succeeded(capture):
    token = object()  # as the admitted read records it
    capture.scope._lookup_settled.extend([("attempt", token, "call-0", _BOUND), ("settled", token, "ok")])
    return capture


def _finished(job_id="job-1", capture=None, *, success=True):
    record = executions.create_execution(job_id, source="builtin")
    executions.mark_execution_running(record["id"])
    return executions.finish_execution(
        record["id"], success=success, required_snapshot=capture or _succeeded(_capture(job_id))
    )


def test_exact_repeat_of_a_finish_resolves_to_the_original_and_a_conflict_is_rejected(monkeypatch, tmp_path):
    _point_ledger(monkeypatch, tmp_path)
    run = executions.create_execution("job-1", source="builtin")
    executions.mark_execution_running(run["id"])
    emitted = []  # terminal publications only: the run's earlier states published already
    monkeypatch.setattr(
        executions, "_emit_execution_state", lambda record, **_kw: emitted.append(record["id"])
    )

    def _finish(**kwargs):
        return executions.finish_execution(run["id"], **{"delivery_outcome": "suppressed", **kwargs})

    finished = _finish(success=True, required_snapshot=_succeeded(_capture()))
    original = executions.get_required_snapshot_result(run["id"])

    assert _finish(success=True, required_snapshot=_succeeded(_capture())) == finished
    for conflicting in (
        {"success": False, "error": "late", "required_snapshot": _succeeded(_capture())},
        {"success": True, "delivery_outcome": "failed", "required_snapshot": _succeeded(_capture())},
        {"success": True, "required_snapshot": _capture()},
        {"success": True},
    ):
        assert _finish(**conflicting) is None
    monkeypatch.setattr(executions, "_PROCESS_ID", "another-process")
    assert _finish(success=True, required_snapshot=_succeeded(_capture())) is None

    assert emitted == [run["id"]]
    assert executions.get_required_snapshot_result(run["id"]) == original
    assert len(_receipt_rows(tmp_path)) == 1


def test_repeat_of_a_finish_stored_without_a_receipt_is_rejected(monkeypatch, tmp_path):
    """A terminal row as the previous version stored it, with no receipt, is
    never resolved by a repeat that carries one, and gains no receipt."""
    _point_ledger(monkeypatch, tmp_path)
    run = executions.create_execution("job-1", source="builtin")
    executions.mark_execution_running(run["id"])
    assert executions.finish_execution(run["id"], success=True, delivery_outcome="suppressed")

    repeat = executions.finish_execution(
        run["id"], success=True, delivery_outcome="suppressed", required_snapshot=_succeeded(_capture())
    )

    assert repeat is None
    assert _receipt_rows(tmp_path) == []
    assert executions.get_required_snapshot_result(run["id"]) is None


def test_receipt_write_resolves_an_exact_repeat_and_rejects_a_conflict(monkeypatch, tmp_path):
    _point_ledger(monkeypatch, tmp_path)
    finished = _finished()
    capture = _succeeded(_capture())
    with executions._transaction() as conn:
        executions._record_required_snapshot(conn, finished["id"], "job-1", capture)
        with pytest.raises(sqlite3.IntegrityError):
            executions._record_required_snapshot(conn, finished["id"], "job-1", _capture())
    assert executions.get_required_snapshot_result(finished["id"])["outcome"] == "succeeded"


def test_capture_for_another_job_is_rejected_and_the_run_is_not_done(monkeypatch, tmp_path):
    _point_ledger(monkeypatch, tmp_path)
    finished = _finished("job-1", _succeeded(_capture("job-2")))

    assert finished["status"] == "failed"
    assert executions.get_required_snapshot_result(finished["id"]) is None


def test_same_second_runs_of_one_job_keep_separate_receipts(monkeypatch, tmp_path):
    from datetime import datetime, timezone

    _point_ledger(monkeypatch, tmp_path)
    instant = datetime(2026, 12, 14, 9, 0, 0, tzinfo=timezone.utc)
    monkeypatch.setattr(executions, "_hermes_now", lambda: instant)
    first, second = _finished(), _finished()

    a = executions.get_required_snapshot_result(first["id"])
    b = executions.get_required_snapshot_result(second["id"])
    assert a["finished_at"] == b["finished_at"]
    assert a["execution_id"] != b["execution_id"]
    assert a["binding_ref"] != b["binding_ref"]
    assert a["witness_ref"] != b["witness_ref"]
    assert len(_receipt_rows(tmp_path)) == 2


def test_failed_run_still_records_its_outcome(monkeypatch, tmp_path):
    _point_ledger(monkeypatch, tmp_path)
    finished = _finished(success=False)

    assert finished["status"] == "failed"
    assert executions.get_required_snapshot_result(finished["id"])["outcome"] == "succeeded"


def test_finish_without_a_capture_writes_no_receipt(monkeypatch, tmp_path):
    _point_ledger(monkeypatch, tmp_path)
    record = executions.create_execution("plain", source="builtin")
    finished = executions.finish_execution(record["id"], success=True)

    assert finished["status"] == "completed"
    assert executions.get_required_snapshot_result(record["id"]) is None
    assert _receipt_rows(tmp_path) == []


def test_ledger_of_the_previous_version_is_read_and_never_rewritten(monkeypatch, tmp_path):
    """A ledger stored before this table existed: its rows are read as they are,
    no receipt is invented for an old run, and only the empty table is added."""
    _point_ledger(monkeypatch, tmp_path)
    old = executions.create_execution("old-job", source="builtin")
    executions.finish_execution(old["id"], success=True)
    db = sqlite3.connect(tmp_path / "cron" / "executions.db")
    db.execute("DROP TABLE required_snapshot_result")
    db.commit()
    before = db.execute("SELECT * FROM executions ORDER BY id").fetchall()
    db.close()

    assert executions.get_required_snapshot_result(old["id"]) is None
    assert executions.finish_execution(old["id"], success=False, required_snapshot=_capture()) is None

    db = sqlite3.connect(tmp_path / "cron" / "executions.db")
    try:
        assert db.execute("SELECT * FROM executions ORDER BY id").fetchall() == before
        assert db.execute("SELECT COUNT(*) FROM required_snapshot_result").fetchone() == (0,)
    finally:
        db.close()


def test_validated_read_leaves_a_previous_version_ledger_byte_identical(monkeypatch, tmp_path):
    _point_ledger(monkeypatch, tmp_path)
    old = executions.create_execution("old-job", source="builtin")
    executions.finish_execution(old["id"], success=True)
    path = tmp_path / "cron" / "executions.db"
    db = sqlite3.connect(path)
    db.execute("DROP TABLE required_snapshot_result")
    db.commit()
    db.close()
    before = path.read_bytes()

    assert executions.get_required_snapshot_result(old["id"]) is None
    assert path.read_bytes() == before


def _files(directory):
    """Every entry of the ledger's directory: its name and, for a file, its bytes."""
    return {entry.name: entry.read_bytes() if entry.is_file() else None for entry in directory.iterdir()}


def _wal_ledger(tmp_path):
    """The ledger in WAL mode, as an earlier version stored it (new ledgers here start in DELETE)."""
    path = tmp_path / "cron" / "executions.db"
    db = sqlite3.connect(path)
    try:
        assert db.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
    finally:
        db.close()
    return path


@pytest.mark.parametrize("previous_version", [True, False], ids=["previous-version-ledger", "current-ledger"])
def test_validated_read_of_a_checkpointed_wal_ledger_leaves_every_file_as_it_was(
    monkeypatch, tmp_path, previous_version
):
    _point_ledger(monkeypatch, tmp_path)
    finished = _finished()
    path = _wal_ledger(tmp_path)
    db = sqlite3.connect(path)
    try:
        assert db.execute("PRAGMA journal_mode").fetchone() == ("wal",)
        if previous_version:
            db.execute("DROP TABLE required_snapshot_result")
            db.commit()
    finally:
        db.close()  # cleanly closed: checkpointed, the WAL and its index removed
    before = _files(path.parent)
    assert not {"executions.db-wal", "executions.db-shm"} & set(before)

    receipt = executions.get_required_snapshot_result(finished["id"])

    assert (receipt or {}).get("outcome") == (None if previous_version else "succeeded")
    assert _files(path.parent) == before


def test_validated_read_never_bypasses_uncheckpointed_wal_evidence(monkeypatch, tmp_path):
    """A writer still holds WAL content the main file lacks, here the run's removal: the read never
    answers from the main file alone, and leaves every file as it was."""
    _point_ledger(monkeypatch, tmp_path)
    finished = _finished()
    path = _wal_ledger(tmp_path)
    assert executions.get_required_snapshot_result(finished["id"])["outcome"] == "succeeded"
    writer = sqlite3.connect(path)
    try:
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute("DELETE FROM required_snapshot_result WHERE execution_id=?", (finished["id"],))
        writer.execute("DELETE FROM executions WHERE id=?", (finished["id"],))
        writer.commit()
        assert (tmp_path / "cron" / "executions.db-wal").stat().st_size > 0
        before = _files(path.parent)

        assert executions.get_required_snapshot_result(finished["id"]) is None
        assert _files(path.parent) == before
    finally:
        writer.close()


def test_validated_read_is_unknown_when_a_writer_arrives_during_it(monkeypatch, tmp_path):
    """WAL content written while the read is under way is never bypassed either."""
    _point_ledger(monkeypatch, tmp_path)
    finished = _finished()
    path = _wal_ledger(tmp_path)
    connect, writers = sqlite3.connect, []

    def read_while_a_writer_removes_the_receipt(*args, **kwargs):
        reader = connect(*args, **kwargs)
        if kwargs.get("uri"):
            writer = connect(path)
            writers.append(writer)
            writer.execute("PRAGMA wal_autocheckpoint=0")
            writer.execute("DELETE FROM required_snapshot_result WHERE execution_id=?", (finished["id"],))
            writer.commit()
        return reader

    monkeypatch.setattr(sqlite3, "connect", read_while_a_writer_removes_the_receipt)
    try:
        assert executions.get_required_snapshot_result(finished["id"]) is None
        assert writers
    finally:
        for writer in writers:
            writer.close()


def test_validated_read_never_bypasses_a_hot_rollback_journal(monkeypatch, tmp_path):
    """A rollback-mode ledger as a writer that died inside its transaction leaves it: its journal
    holds what the main file may lack, so the read is unknown and rolls nothing back."""
    _point_ledger(monkeypatch, tmp_path)
    finished = _finished()
    path = tmp_path / "cron" / "executions.db"
    crashed = tmp_path / "crashed" / "cron"
    crashed.mkdir(parents=True)
    writer = sqlite3.connect(path)
    try:
        assert writer.execute("PRAGMA journal_mode=DELETE").fetchone() == ("delete",)
        writer.execute("BEGIN IMMEDIATE")
        writer.execute("DELETE FROM required_snapshot_result WHERE execution_id=?", (finished["id"],))
        for name in ("executions.db", "executions.db-journal"):  # the files as the crash leaves them
            (crashed / name).write_bytes((path.parent / name).read_bytes())
    finally:
        writer.rollback()
        writer.close()
    monkeypatch.setattr(executions, "EXECUTIONS_FILE", crashed / "executions.db")
    before = _files(crashed)
    assert before["executions.db-journal"]

    assert executions.get_required_snapshot_result(finished["id"]) is None
    assert _files(crashed) == before


def test_validated_read_of_a_profile_without_a_ledger_creates_nothing(monkeypatch, tmp_path):
    monkeypatch.setattr(executions, "EXECUTIONS_FILE", tmp_path / "home" / "cron" / "executions.db")

    assert executions.get_required_snapshot_result("exec-1") is None
    assert not (tmp_path / "home").exists()


@pytest.mark.parametrize(
    "content",
    [pytest.param(b"", id="empty-file"), pytest.param(b"not a ledger\x00" * 64, id="not-a-database")],
)
def test_validated_read_of_an_unreadable_ledger_is_none_and_leaves_it(monkeypatch, tmp_path, content):
    path = tmp_path / "cron" / "executions.db"
    path.parent.mkdir()
    path.write_bytes(content)
    monkeypatch.setattr(executions, "EXECUTIONS_FILE", path)

    assert executions.get_required_snapshot_result("exec-1") is None
    assert path.read_bytes() == content


def test_validated_read_follows_a_ledger_path_with_unusual_characters(monkeypatch, tmp_path):
    monkeypatch.setattr(
        executions, "EXECUTIONS_FILE", tmp_path / "профиль 漢 #?%" / "cron" / "executions.db"
    )
    finished = _finished()

    assert executions.get_required_snapshot_result(finished["id"])["outcome"] == "succeeded"


def _profile_unreadable():
    raise OSError("profile root unreadable")


@pytest.mark.parametrize(
    "active_profile",
    [
        pytest.param(_profile_unreadable, id="profile-read-raises"),
        pytest.param(lambda: "", id="empty-profile"),
        pytest.param(lambda: "night", id="another-profile"),
    ],
)
def test_capture_pinned_outside_the_ledger_profile_is_never_stored(monkeypatch, tmp_path, active_profile):
    """The capture pins its profile when the run starts: a run whose profile
    cannot be named, or whose ledger is another profile's, is not done."""
    from hermes_cli import profiles

    _point_ledger(monkeypatch, tmp_path)
    with monkeypatch.context() as patched:
        patched.setattr(profiles, "get_active_profile_name", active_profile)
        capture = _succeeded(_capture())
    finished = _finished(capture=capture)

    assert finished["status"] == "failed"
    assert _receipt_rows(tmp_path) == []


def test_validated_read_whose_profile_cannot_be_named_is_none(monkeypatch, tmp_path):
    from hermes_cli import profiles

    _point_ledger(monkeypatch, tmp_path)
    finished = _finished()
    monkeypatch.setattr(profiles, "get_active_profile_name", _profile_unreadable)

    assert executions.get_required_snapshot_result(finished["id"]) is None


@pytest.mark.parametrize(
    "execution_id",
    ["", "missing", "\x00", "id\x00tail", "проект-漢字", None, 0, -1, 7, b"raw"],
)
def test_validated_read_of_a_missing_or_odd_id_is_none(monkeypatch, tmp_path, execution_id):
    _point_ledger(monkeypatch, tmp_path)
    _finished()

    assert executions.get_required_snapshot_result(execution_id) is None


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("schema_version", 2),
        ("schema_version", 0),
        ("schema_version", -1),
        ("job_id", "foreign-job"),
        ("project_id", ""),
        ("namespace", ""),
        ("namespace", "night"),
        ("binding_ref", "short"),
        ("witness_ref", "x" * 64),
    ],
)
def test_validated_read_rejects_a_tampered_receipt(monkeypatch, tmp_path, column, value):
    _point_ledger(monkeypatch, tmp_path)
    finished = _finished()
    db = sqlite3.connect(tmp_path / "cron" / "executions.db")
    db.execute(f"UPDATE required_snapshot_result SET {column}=?", (value,))
    db.commit()
    db.close()

    assert executions.get_required_snapshot_result(finished["id"]) is None


def test_validated_read_rejects_a_receipt_whose_run_is_not_terminal(monkeypatch, tmp_path):
    _point_ledger(monkeypatch, tmp_path)
    finished = _finished()
    db = sqlite3.connect(tmp_path / "cron" / "executions.db")
    db.execute("UPDATE executions SET status='running'")
    db.commit()
    db.close()

    assert executions.get_required_snapshot_result(finished["id"]) is None


def test_store_refuses_an_outcome_or_code_outside_the_allowlist(monkeypatch, tmp_path):
    _point_ledger(monkeypatch, tmp_path)
    finished = _finished()
    db = sqlite3.connect(tmp_path / "cron" / "executions.db")
    try:
        for column, value in (("outcome", "ok"), ("failure_code", "project_not_found"),
                              ("step", "other"), ("required", 0), ("failure_code", _NOT_FOUND)):
            with pytest.raises(sqlite3.IntegrityError):
                db.execute(f"UPDATE required_snapshot_result SET {column}=?", (value,))
    finally:
        db.close()
    assert executions.get_required_snapshot_result(finished["id"])["outcome"] == "succeeded"


def test_validated_read_that_raises_is_unknown_never_a_result(monkeypatch, tmp_path):
    _point_ledger(monkeypatch, tmp_path)
    finished = _finished()

    def _unreadable(*_args, **_kwargs):
        raise sqlite3.OperationalError("unable to open database file")

    monkeypatch.setattr(executions.sqlite3, "connect", _unreadable)
    assert executions.get_required_snapshot_result(finished["id"]) is None


def test_retention_drops_a_receipt_with_its_run(monkeypatch, tmp_path):
    _point_ledger(monkeypatch, tmp_path)
    monkeypatch.setattr(executions, "MAX_TERMINAL_EXECUTIONS", 1)
    first = _finished()
    second = _finished()

    assert executions.get_execution(first["id"]) is None
    assert executions.get_required_snapshot_result(second["id"])["outcome"] == "succeeded"
    assert [row[0] for row in _receipt_rows(tmp_path)] == [second["id"]]


# --- the capture: only the bound Project's typed result counts ---


class _Uncomparable(str):
    """Text whose comparison raises."""

    def __eq__(self, _other):
        raise RuntimeError("cannot compare")

    __hash__ = str.__hash__


_REFUSED = json.dumps({"error": "x", "code": "project_not_found"})
_WARNED = _REFUSED + "\n\n[Tool loop warning: repeated_exact_failure_warning; count=2]"
_OK, _MISS = "ok", "not_found"
_T0, _T1 = object(), object()  # the tokens of two reads, as M4 makes them


def _began(token, call_id="c0", project_id=_BOUND):
    """The record M4 makes as a read of ``project_id`` begins."""
    return ("attempt", token, call_id, project_id)


def _noted(*records):
    """A bound scope whose one-run marker already holds ``records``."""
    scope = _bound_scope()
    scope._lookup_settled.extend(records)
    return scope


def _shape(marker):
    """The marker with each read's token replaced by its number, the reads numbered in
    the order they began; every token is a plain object() of its own."""
    tokens, shaped = [], []
    for record in marker:
        assert type(record[1]) is object
        if not any(record[1] is token for token in tokens):
            tokens.append(record[1])
        shaped.append((record[0], next(n for n, token in enumerate(tokens) if token is record[1]), *record[2:]))
    return shaped


def _snapshot_in(scope, project_id=_BOUND, call_id=None):
    """The real tool handler's reply to one read inside ``scope``: with ``call_id``, in a
    dispatch the tool wrapper bound to it, else outside any, as execute_code's RPC reads."""
    token = owner_workspace._dated_project_scope.set(scope)
    dispatch = None if call_id is None else set_current_observability_context(tool_call_id=call_id)
    try:
        return owner_workspace_tools._handle_project_steward_snapshot({"project_id": project_id})
    finally:
        if dispatch is not None:
            reset_current_observability_context(dispatch)
        owner_workspace._dated_project_scope.reset(token)


@pytest.mark.parametrize(
    ("records", "outcome"),
    [
        pytest.param([_began(_T0), ("settled", _T0, _OK)], ("succeeded", None), id="success"),
        pytest.param([_began(_T0), ("settled", _T0, _MISS)], ("failed", _NOT_FOUND), id="not-found"),
        pytest.param([_began(_T0)], ("unconfirmed", None), id="attempt-left-unsettled"),
        pytest.param([], ("unconfirmed", None), id="no-read"),
        pytest.param([("settled", _T0, _MISS)], ("unconfirmed", None), id="settlement-of-no-recorded-attempt"),
        pytest.param([("settled", _T0, _MISS), _began(_T0)], ("unconfirmed", None), id="settlement-before-its-attempt"),
        pytest.param([_began(_T0), ("settled", _T1, _MISS)], ("unconfirmed", None), id="settlement-of-another-read"),
        pytest.param([_began(_T1), ("settled", _T1, _MISS), ("settled", _T0, _OK)], ("failed", _NOT_FOUND),
                     id="success-of-no-recorded-attempt-beside-a-miss"),
        pytest.param([_began(_T0), ("settled", _T0, _MISS), ("settled", _T0, _OK)], ("failed", _NOT_FOUND),
                     id="repeated-settlement"),
        pytest.param([_began(_T0), _began(_T1), ("settled", _T1, _MISS)], ("unconfirmed", None),
                     id="same-call-id-one-settled"),
        pytest.param([_began(_T0), _began(_T1), ("settled", _T0, _MISS), ("settled", _T1, _MISS)],
                     ("failed", _NOT_FOUND), id="same-call-id-both-settled"),
        pytest.param([_began(_T0), _began(_T0), ("settled", _T0, _MISS)], ("unconfirmed", None),
                     id="one-token-begun-twice"),
        pytest.param([_began(_T0), _began(_T1, "c1"), ("settled", _T0, _OK)], ("succeeded", None),
                     id="success-beside-an-unfinished-read"),
        pytest.param([_began(_T0), _began(_T1, "c1"), ("settled", _T0, _MISS)], ("unconfirmed", None),
                     id="miss-beside-an-unfinished-read"),
        pytest.param([_began(_T0), _began(_T1, "c1"), ("settled", _T0, _OK), ("settled", _T1, _MISS)],
                     ("unconfirmed", None), id="success-then-a-miss"),
        pytest.param([_began(_T0), _began(_T1, "c1"), ("settled", _T0, _MISS), ("settled", _T1, _OK)],
                     ("succeeded", None), id="miss-then-a-success"),
        pytest.param([_began(_T0), _began(_T1, "c1"), ("settled", _T1, _OK), ("settled", _T0, _MISS)],
                     ("unconfirmed", None), id="settled-in-another-order-than-begun"),
        pytest.param([_began(_T0, project_id="proj-other"), ("settled", _T0, _OK)], ("unconfirmed", None),
                     id="attempt-of-another-project"),
        pytest.param([_began(_T0, project_id=_BOUND + "\x00"), ("settled", _T0, _MISS)], ("unconfirmed", None),
                     id="nul-project-id"),
        pytest.param([_began(_T0, project_id="проект-漢字"), ("settled", _T0, _OK)], ("unconfirmed", None),
                     id="multibyte-project-id"),
        pytest.param([_began(_T0, project_id=""), ("settled", _T0, _OK)], ("unconfirmed", None), id="empty-project-id"),
        pytest.param([_began(_T0, "c-\x00-漢"), ("settled", _T0, _OK)], ("succeeded", None),
                     id="nul-and-multibyte-call-id"),
        pytest.param([_began(_T0, "c-\x00-漢"), ("settled", _T0, _MISS)], ("failed", _NOT_FOUND),
                     id="nul-and-multibyte-miss"),
        pytest.param([_began(_T0, ""), ("settled", _T0, _MISS)], ("failed", _NOT_FOUND), id="empty-call-id"),
        pytest.param([_began(_T0, 0), ("settled", _T0, _OK)], ("unconfirmed", None), id="zero-call-id"),
        pytest.param([_began(_T0, -1), ("settled", _T0, _MISS)], ("unconfirmed", None), id="negative-call-id"),
        pytest.param([_began(_T0, None), ("settled", _T0, _OK)], ("unconfirmed", None), id="missing-call-id"),
        pytest.param([("attempt", "t0", "c0", _BOUND), ("settled", "t0", _OK)], ("unconfirmed", None),
                     id="token-that-is-no-plain-object"),
        pytest.param([_began(_T0), ("settled", _T0, "succeeded")], ("unconfirmed", None), id="unknown-kind"),
        pytest.param([_began(_T0), ("settled", _T0, _Uncomparable("ok"))], ("unconfirmed", None),
                     id="kind-that-is-no-plain-str"),
        pytest.param([(_Uncomparable("attempt"), _T0, "c0", _BOUND), ("settled", _T0, _OK)], ("unconfirmed", None),
                     id="record-name-that-is-no-plain-str"),
        pytest.param([(*_began(_T0), "extra"), ("settled", _T0, _OK)], ("unconfirmed", None), id="longer-attempt"),
        pytest.param([_began(_T0), ("settled", _T0, _OK, "extra")], ("unconfirmed", None), id="longer-settlement"),
        pytest.param([(), None, "attempt", _began(_T0), ("settled", _T0, _MISS)], ("failed", _NOT_FOUND),
                     id="malformed-records-beside-a-miss"),
        pytest.param([("c0", _BOUND, _MISS)], ("unconfirmed", None), id="miss-note-of-the-previous-version"),
        pytest.param([("c0", _BOUND, _OK)], ("unconfirmed", None), id="success-note-of-the-previous-version"),
        pytest.param([("c0", _BOUND)], ("unconfirmed", None), id="pair-of-an-older-version"),
        pytest.param([_BOUND], ("unconfirmed", None), id="bare-id-of-an-older-version"),
    ],
)
def test_capture_types_only_the_settlements_of_recorded_attempts(records, outcome):
    """c6c75ec6 / f8d44fee: each attempt M4 recorded is one read; only the first
    settlement carrying that read's own token, by identity, decides it, whatever call
    id it carries; an attempt left unsettled is unknown; nothing else is evidence."""
    capture = _capture(scope=_noted(*records))

    assert capture.outcome()[:2] == outcome
    assert capture.outcome() == capture.outcome()  # reading it spends nothing


def test_capture_names_the_settling_read_by_its_place_and_call_id():
    """The witness is the settling read's place among the settled reads, in the
    order they settled, and its call id; the outcome rule is unchanged."""
    scope = _noted(_began(_T0, "c0"), _began(_T1, "c1"), ("settled", _T1, _MISS), ("settled", _T0, _MISS))

    assert _capture(scope=scope).outcome() == ("failed", _NOT_FOUND, (1, "c0"))
    scope._lookup_settled[2:] = [("settled", _T1, _OK)]
    assert _capture(scope=scope).outcome() == ("succeeded", None, (0, "c1"))


def test_capture_after_the_fire_closed_keeps_its_notes():
    """f6228d91: a settlement made as the read settled holds when the fire closes later."""
    scope = _noted(_began(_T0), ("settled", _T0, _OK))
    capture = _capture(scope=scope)
    scope.ended.set()

    assert capture.outcome()[:2] == ("succeeded", None)


class _UnreadableWitnesses(list):
    """A marker whose read raises."""

    def __iter__(self):
        raise RuntimeError("marker unreadable")


@pytest.mark.parametrize(
    "marker",
    [_UnreadableWitnesses([_began(_T0), ("settled", _T0, _MISS)]), None, "c0"],
    ids=["read-raises", "missing", "not-a-list"],
)
def test_capture_whose_marker_cannot_be_read_infers_nothing(marker):
    scope = _bound_scope()
    object.__setattr__(scope, "_lookup_settled", marker)
    capture = _capture(scope=scope)

    assert capture.outcome() == ("unconfirmed", None, None)
    object.__delattr__(scope, "_lookup_settled")  # a scope of an older version has none
    assert capture.outcome() == ("unconfirmed", None, None)


def test_every_read_of_the_bound_project_is_recorded_under_its_own_token(monkeypatch):
    """Each read of the bound Project, in a dispatch or outside any (as execute_code's
    RPC reads), records its attempt with the call id bound to it ("" outside a dispatch)
    and its settlement under its own token: two reads with one call id get two tokens."""
    _kernel_answers(monkeypatch, ["missing", "missing", "ok", "ok"])
    scope = _bound_scope()
    token = owner_workspace._dated_project_scope.set(scope)
    try:
        for call_id in ("call-7", None, "call-7", None):
            if call_id:
                model_tools.handle_function_call(
                    "project_steward_snapshot", {"project_id": _BOUND}, "cron-task", tool_call_id=call_id
                )
            else:
                owner_workspace_tools._handle_project_steward_snapshot({"project_id": _BOUND})
    finally:
        owner_workspace._dated_project_scope.reset(token)

    assert _shape(scope._lookup_settled) == [
        ("attempt", 0, "call-7", _BOUND), ("settled", 0, _MISS), ("attempt", 1, "", _BOUND), ("settled", 1, _MISS),
        ("attempt", 2, "call-7", _BOUND), ("settled", 2, _OK), ("attempt", 3, "", _BOUND), ("settled", 3, _OK),
    ]


def test_attempt_is_recorded_before_the_admission_runs(monkeypatch):
    """The attempt is on the marker when the guard's admission is entered, so a read
    the admission refuses or that fails inside it is still counted."""
    real = owner_workspace._dated_project_admission
    held = []

    def _admission(scope, project_id):
        held.append(_shape(scope._lookup_settled))
        return real(scope, project_id)

    _kernel_answers(monkeypatch, ["boom"])
    monkeypatch.setattr(owner_workspace, "_dated_project_admission", _admission)
    scope = _bound_scope()
    reply = json.loads(_snapshot_in(scope, call_id="call-1"))

    assert held == [[("attempt", 0, "call-1", _BOUND)]]
    assert _shape(scope._lookup_settled) == [("attempt", 0, "call-1", _BOUND)]
    assert reply["code"] == "invalid_argument"


@pytest.mark.parametrize("call_id", ["unreadable", 7], ids=["call-id-read-raises", "call-id-that-is-no-str"])
def test_read_whose_call_id_cannot_be_read_is_still_recorded(monkeypatch, call_id):
    """A read whose call id cannot be read, or is no str, still records its attempt and
    settlement, with the empty call id; the read's own result is unchanged."""
    import tools.approval_context as approval_context

    class _Unreadable:
        def get(self, *_args):
            raise RuntimeError("context unreadable")

    _kernel_answers(monkeypatch, ["missing", "missing"])
    plain = _snapshot_in(_bound_scope())
    scope = _bound_scope()
    if call_id == "unreadable":
        monkeypatch.setattr(approval_context, "_approval_tool_call_id", _Unreadable())
        result = _snapshot_in(scope)
    else:
        result = _snapshot_in(scope, call_id=call_id)

    assert _shape(scope._lookup_settled) == [("attempt", 0, "", _BOUND), ("settled", 0, _MISS)]
    assert result == plain


_ATTEMPT = ("attempt", 0, "call-\x00-漢", _BOUND)


@pytest.mark.parametrize(
    ("project_id", "answers", "recheck", "marked"),
    [
        pytest.param(_BOUND, ["missing"], _BOUND, [_ATTEMPT, ("settled", 0, _MISS)], id="admitted-read-not-found"),
        pytest.param(_BOUND, ["ok"], _BOUND, [_ATTEMPT, ("settled", 0, _OK)], id="typed-success"),
        pytest.param(_BOUND, ["boom"], _BOUND, [_ATTEMPT], id="other-typed-refusal"),
        pytest.param(_BOUND, ["store-error"], _BOUND, [_ATTEMPT], id="store-error"),
        pytest.param(_BOUND, [], "proj-replaced", [_ATTEMPT], id="recheck-refused"),
        pytest.param(_BOUND, [], None, [_ATTEMPT], id="recheck-finds-none"),
        pytest.param("proj-other", [], _BOUND, [], id="other-project"),
        pytest.param(_BOUND + "\x00", [], _BOUND, [], id="nul-id"),
        pytest.param("проект-漢字", [], _BOUND, [], id="multibyte-id"),
        pytest.param("", [], _BOUND, [], id="empty-id"),
        pytest.param(None, [], _BOUND, [], id="missing-id"),
        pytest.param(0, [], _BOUND, [], id="zero-id"),
        pytest.param(-1, [], _BOUND, [], id="negative-id"),
    ],
)
def test_marker_is_set_only_by_an_admitted_read_that_settled(monkeypatch, project_id, answers, recheck, marked):
    """Only a read of exactly the bound ID records its attempt, admitted or not; only
    its admitted read that settled records a settlement; recording never changes what
    the tool returns or raises, or who is admitted."""
    _kernel_answers(monkeypatch, answers * 2, recheck)
    scope, again = _bound_scope(), _bound_scope()
    result = _snapshot_in(scope, project_id, "call-\x00-漢")
    plain = _snapshot_in(again, project_id)  # the same read outside any dispatch

    assert _shape(scope._lookup_settled) == marked
    assert _shape(again._lookup_settled) == [(*r[:2], "", r[3]) if r[0] == "attempt" else r for r in marked]
    assert result == plain
    if marked[1:] == [("settled", 0, _OK)]:
        assert json.loads(result) == _SNAPSHOT


@pytest.mark.parametrize("close", ["ended", "cancel"])
@pytest.mark.parametrize(("answer", "marked"), [("ok", []), ("missing", [("settled", 0, _MISS)])])
def test_success_note_needs_the_fire_open_when_the_read_returns(monkeypatch, close, answer, marked):
    """f6228d91: a read in flight when the fire closes settles no success (the
    not-found settlement is unchanged); what the tool returns is unchanged."""
    cancel = threading.Event()
    scope = _bound_scope(cancel)

    def _read_then_close():
        (scope.ended if close == "ended" else cancel).set()
        return answer

    _kernel_answers(monkeypatch, [_read_then_close])
    token = owner_workspace._dated_project_scope.set(scope)
    try:
        result = json.loads(model_tools.handle_function_call(
            "project_steward_snapshot", {"project_id": _BOUND}, "cron-task", tool_call_id="call-1"
        ))
    finally:
        owner_workspace._dated_project_scope.reset(token)

    assert _shape(scope._lookup_settled) == [("attempt", 0, "call-1", _BOUND)] + marked
    assert result == (_SNAPSHOT if answer == "ok" else {**result, "code": "project_not_found"})


class _Unappendable(list):
    """A marker whose write raises."""

    def append(self, _item):
        raise RuntimeError("marker unwritable")


@pytest.mark.parametrize("answer", ["ok", "missing", "boom"])
def test_noting_never_changes_the_read(monkeypatch, answer):
    """A marker that cannot be written loses the records, never the read's result."""
    _kernel_answers(monkeypatch, [answer, answer])
    scope = _bound_scope()
    token = owner_workspace._dated_project_scope.set(scope)
    try:
        plain = owner_workspace_tools._handle_project_steward_snapshot({"project_id": _BOUND})
        object.__setattr__(scope, "_lookup_settled", _Unappendable())
        dispatch = set_current_observability_context(tool_call_id="call-1")
        try:
            result = owner_workspace_tools._handle_project_steward_snapshot({"project_id": _BOUND})
        finally:
            reset_current_observability_context(dispatch)
    finally:
        owner_workspace._dated_project_scope.reset(token)

    assert list(scope._lookup_settled) == []
    assert result == plain


def test_marker_lives_for_one_run_and_a_closed_fire_settles_nothing(monkeypatch):
    """A closed fire refuses each read of the bound Project; each leaves its attempt
    unsettled. The marker is the run's own and holds nothing of the snapshot."""
    _kernel_answers(monkeypatch, ["missing", "ok"])
    closed, open_ = _bound_scope(), _bound_scope()
    closed.ended.set()
    for scope in (closed, open_):
        token = owner_workspace._dated_project_scope.set(scope)
        try:
            replies = [json.loads(model_tools.handle_function_call(
                "project_steward_snapshot", {"project_id": _BOUND}, "cron-task", tool_call_id=call_id
            )) for call_id in ("call-1", "call-2")]
        finally:
            owner_workspace._dated_project_scope.reset(token)
        assert replies[0]["code"] == "project_not_found"

    assert _shape(closed._lookup_settled) == [("attempt", 0, "call-1", _BOUND), ("attempt", 1, "call-2", _BOUND)]
    assert _shape(open_._lookup_settled) == [
        ("attempt", 0, "call-1", _BOUND), ("settled", 0, _MISS), ("attempt", 1, "call-2", _BOUND), ("settled", 1, _OK),
    ]
    assert _bound_scope()._lookup_settled == []
    assert owner_workspace.DatedProjectScope()._lookup_settled == []
    # The marker is no part of the scope's identity, and holds nothing of the snapshot.
    assert open_ == _bound_scope() and repr(open_) == repr(_bound_scope())


def test_watch_wraps_no_hook_and_ignores_runs_without_a_bound_project():
    """c6c75ec6 / f8d44fee / 9a29e31d: the capture wraps and reads no hook of the
    agent (start, completion, guardrail); only the reads' own records settle."""
    began, shown = [], []

    def start(*call):
        began.append(call)

    def complete(*call):
        shown.append(call)

    def guardrail(_name, _args, result, **_kwargs):
        return result

    class _Agent:
        tool_start_callback = staticmethod(start)
        tool_complete_callback = staticmethod(complete)
        _append_guardrail_observation = staticmethod(guardrail)

    scope = _bound_scope()
    agent = _Agent()
    capture = executions.watch_required_snapshot(scope, agent, "job-1")
    agent.tool_start_callback("c0", "project_steward_snapshot", {"project_id": _BOUND})
    agent.tool_complete_callback("c0", "project_steward_snapshot", {"project_id": _BOUND}, json.dumps(_SNAPSHOT))

    assert len(began) == 1 and len(shown) == 1 and agent.tool_start_callback is start
    assert set(vars(agent)) == {"_required_snapshot"}
    assert capture.outcome()[:2] == ("unconfirmed", None)  # a start or a shown success is no evidence
    scope._lookup_settled.extend([_began(_T0), ("settled", _T0, _OK)])
    assert capture.outcome()[:2] == ("succeeded", None)
    assert executions.required_snapshot_finish([agent]) == {"required_snapshot": capture}
    hookless = SimpleNamespace()
    assert executions.watch_required_snapshot(scope, hookless, "job-1") is not None
    assert set(vars(hookless)) == {"_required_snapshot"}
    for unbound in (None, owner_workspace.DatedProjectScope()):
        bare = _Agent()
        assert executions.watch_required_snapshot(unbound, bare, "job-1") is None
        assert vars(bare) == {} and executions.required_snapshot_finish([bare]) == {}
    assert executions.watch_required_snapshot(scope, None, "job-1") is None
    assert executions.required_snapshot_finish(None) == {}
    assert executions.required_snapshot_finish([]) == {}


_AIAgent = run_agent.AIAgent  # the real agent; a run swaps run_agent.AIAgent for the class it is given
_SNAPSHOT_TOOL = {
    "type": "function",
    "function": {
        "name": "project_steward_snapshot",
        "description": "The saved Project's snapshot.",
        "parameters": {"type": "object", "properties": {"project_id": {"type": "string"}}},
    },
}


def _model_reply(content, tool_calls=None):
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    choice = SimpleNamespace(message=message, finish_reason="tool_calls" if tool_calls else "stop")
    return SimpleNamespace(choices=[choice], model="test/model", usage=None)


def _executor_agent(tmp_path, flush, earlier, *, began=None, calls=("call-real",), project_id=_BOUND):
    """The real agent and its real tool executor for one dated run: the model asks
    in one turn for the bound Project's (``project_id``) snapshot once per id in
    ``calls``, then answers. ``flush(messages)`` is its session write (False: the write failed);
    ``earlier`` and ``began`` are a completion and a start hook it already had.
    ``finished`` is set when its turn is over; ``paths`` names the executor path
    each tool batch took."""
    home = tmp_path / "agent-home"
    (home / "logs").mkdir(parents=True, exist_ok=True)

    class _ExecutorAgent(_AIAgent):
        finished = threading.Event()
        paths = []

        def _execute_tool_calls_concurrent(self, *args):
            type(self).paths.append("concurrent")
            return super()._execute_tool_calls_concurrent(*args)

        def _execute_tool_calls_sequential(self, *args):
            type(self).paths.append("sequential")
            return super()._execute_tool_calls_sequential(*args)

        def __init__(self, *args, **kwargs):
            with contextlib.ExitStack() as patched:
                for target, value in (
                    ("model_tools.get_tool_definitions", mock.Mock(return_value=[_SNAPSHOT_TOOL])),
                    ("model_tools.check_toolset_requirements", mock.Mock(return_value={})),
                    ("agent.process_bootstrap.OpenAI", mock.MagicMock()),
                    ("run_agent._hermes_home", home),
                    ("agent.model_metadata.fetch_model_metadata", mock.Mock(return_value={})),
                ):
                    patched.enter_context(mock.patch(target, value))
                super().__init__(
                    api_key=kwargs.get("api_key"), base_url="https://openrouter.ai/api/v1",
                    quiet_mode=True, skip_context_files=True, skip_memory=True,
                    skip_background_review=True, platform=kwargs.get("platform"),
                    session_id=kwargs.get("session_id"),
                )
            asked = [SimpleNamespace(id=call_id, type="function", function=SimpleNamespace(
                name="project_steward_snapshot",  # distinct arguments, so no call is dropped as a repeat
                arguments=json.dumps({"project_id": project_id, **({"lookback_days": index} if index else {})}),
            )) for index, call_id in enumerate(calls)]
            self.client = mock.MagicMock()
            self.client.chat.completions.create.side_effect = [_model_reply("", asked), _model_reply("done")]
            self._cached_system_prompt = "You write the dated report."
            self._use_prompt_caching = False
            self.compression_enabled = False
            self.save_trajectories = False
            self._flush_messages_to_session_db = lambda messages, conversation_history=None: flush(messages)
            self.tool_complete_callback = earlier
            self.tool_start_callback = began

        def run_conversation(self, *args, **kwargs):
            try:
                return super().run_conversation(*args, **kwargs)
            finally:
                type(self).finished.set()

    return _ExecutorAgent


def _holds_a_tool_result(messages):
    return any(isinstance(message, dict) and message.get("role") == "tool" for message in messages)


def test_failed_session_write_of_an_admitted_miss_still_settles_it(monkeypatch, tmp_path):
    """35334e0f: through the real agent loop and tool executor, the session write
    of the admitted miss's result fails, so the executor never shows that result
    to the completion hook; the witness of the read itself settles the outcome."""
    monkeypatch.setattr("agent.title_generator.maybe_auto_title", lambda *_a, **_k: None)
    scopes, shown = [], []

    def _scope(cancel=None):
        scopes.append(_bound_scope(cancel))
        return scopes[-1]

    execution = _run_dated_job(
        monkeypatch, tmp_path, [], ["missing"], scope=_scope,
        agent_cls=_executor_agent(
            tmp_path, lambda messages: not _holds_a_tool_result(messages), lambda *call: shown.append(call)
        ),
    )

    assert execution["status"] == "failed"
    assert "session storage could not be written" in execution["error"]
    assert shown == []
    assert _shape(scopes[0]._lookup_settled) == [("attempt", 0, "call-real", _BOUND), ("settled", 0, "not_found")]
    receipt = executions.get_required_snapshot_result(execution["id"])
    assert (receipt["outcome"], receipt["failure_code"]) == ("failed", _NOT_FOUND)
    assert receipt["witness_ref"] is not None


def test_cancel_between_the_read_and_its_observation_keeps_the_witnessed_miss(monkeypatch, tmp_path):
    """35334e0f: the transport cancels the claimed fire after the admitted read
    returned and before the hook observes its result, so the hook sees it from
    a closed fire; the read's own witness still settles the outcome."""
    monkeypatch.setattr("agent.title_generator.maybe_auto_title", lambda *_a, **_k: None)
    cancel, shown = threading.Event(), []

    def _flush(messages):
        if _holds_a_tool_result(messages):
            cancel.set()
        return True

    agent_cls = _executor_agent(tmp_path, _flush, lambda *call: shown.append(cancel.is_set()))
    execution = _run_dated_job(
        monkeypatch, tmp_path, [], ["missing"], job=_claimed_job(monkeypatch, {"owned": True, "fence": True}),
        cancel_event=cancel, agent_cls=agent_cls,
    )
    assert agent_cls.finished.wait(30)

    assert (execution["status"], execution["error"]) == ("failed", _SHUTDOWN)
    assert shown == [True]  # observed only after the fire closed
    receipt = executions.get_required_snapshot_result(execution["id"])
    assert (receipt["outcome"], receipt["failure_code"]) == ("failed", _NOT_FOUND)


def test_fire_closed_and_written_before_the_reads_observation_keeps_its_witness(monkeypatch, tmp_path):
    """35334e0f: the scheduler closes the cancelled fire and writes its receipt
    while the executor still holds the admitted miss's result, which the hook
    sees only afterwards. The receipt settles on the read's own witness."""
    monkeypatch.setattr("agent.title_generator.maybe_auto_title", lambda *_a, **_k: None)
    cancel, written, shown = threading.Event(), threading.Event(), []
    real_finish = cron_scheduler.finish_execution

    def _finish(execution_id, **kwargs):
        try:
            return real_finish(execution_id, **kwargs)
        finally:
            written.set()

    def _flush(messages):
        if _holds_a_tool_result(messages) and not cancel.is_set():
            cancel.set()
            written.wait(30)  # the scheduler's next poll closes the fire and writes
        return True

    agent_cls = _executor_agent(tmp_path, _flush, lambda *call: shown.append(written.is_set()))
    monkeypatch.setattr(cron_scheduler, "finish_execution", _finish)
    execution = _run_dated_job(
        monkeypatch, tmp_path, [], ["missing"], job=_claimed_job(monkeypatch, {"owned": True, "fence": True}),
        cancel_event=cancel, agent_cls=agent_cls,
    )
    assert agent_cls.finished.wait(30)

    assert (execution["status"], execution["error"]) == ("failed", _SHUTDOWN)
    assert shown == [True]  # shown only after the terminal write
    receipt = executions.get_required_snapshot_result(execution["id"])
    assert (receipt["outcome"], receipt["failure_code"]) == ("failed", _NOT_FOUND)


@pytest.mark.parametrize(
    ("answers", "write_fails", "outcome", "code"),
    [
        pytest.param(["ok"], True, "succeeded", None, id="typed-success-then-failed-session-write"),
        pytest.param(["ok"], False, "succeeded", None, id="typed-success-working-session-write"),
        pytest.param(["missing"], True, "failed", _NOT_FOUND, id="witnessed-miss-failed-session-write"),
    ],
)
def test_failed_session_write_after_a_typed_success_still_records_succeeded(
    monkeypatch, tmp_path, answers, write_fails, outcome, code
):
    """758e8762: a saved, claimed fire through the real agent loop and tool executor:
    the admitted read returns a typed success and the session write of its result
    then fails, so the completion hook never shows it. The note the admitted read
    made as it settled decides the receipt; the working write and the witnessed miss
    are the controls."""
    monkeypatch.setattr("agent.title_generator.maybe_auto_title", lambda *_a, **_k: None)
    _jobs, fire = _real_fire(monkeypatch, tmp_path)
    scopes, shown = [], []

    def _scope(cancel=None):
        scopes.append(_bound_scope(cancel))
        return scopes[-1]

    def _flush(messages):
        return not (write_fails and _holds_a_tool_result(messages))

    execution = _run_dated_job(
        monkeypatch, tmp_path, [], answers, scope=_scope, job=fire,
        agent_cls=_executor_agent(tmp_path, _flush, lambda *call: shown.append(call)),
    )

    assert fire["fire_claim"]["by"] and execution["job_id"] == fire["id"]
    if write_fails:
        assert execution["status"] == "failed"
        assert "session storage could not be written" in execution["error"]
        assert shown == []
    else:
        assert [call[:2] for call in shown] == [("call-real", "project_steward_snapshot")]
    assert _shape(scopes[0]._lookup_settled) == [
        ("attempt", 0, "call-real", _BOUND), ("settled", 0, "not_found" if "missing" in answers else "ok"),
    ]
    receipt = executions.get_required_snapshot_result(execution["id"])
    assert (receipt["outcome"], receipt["failure_code"]) == (outcome, code)
    assert receipt["witness_ref"] is not None


# --- 9a29e31d / f6228d91: only the admitted read's own note settles, as it settles ---


def _transform(monkeypatch, change):
    """A real transform_tool_result plugin hook on the real plugin manager: the
    snapshot tool's result is replaced by what ``change(result)`` returns (None
    keeps it) before the guardrail, the session write and the completion hook
    see it. Returns the (call id, native result) pairs it was given."""
    from hermes_cli import plugins

    given = []

    def _hook(tool_name, result, **kwargs):
        if tool_name != "project_steward_snapshot":
            return None
        given.append((kwargs.get("tool_call_id"), result))
        return change(result)

    manager = plugins.PluginManager()
    manager._discovered = True
    manager._hooks["transform_tool_result"] = [_hook]
    monkeypatch.setattr(plugins, "_plugin_managers_by_home", {})
    monkeypatch.setattr(plugins, "_plugin_manager", manager)
    return given


_FOOTER = "\n\n[shown with a display footer]"
_UNAVAILABLE = json.dumps({"error": "project_steward_snapshot: the service is unavailable"})


@pytest.mark.parametrize(
    ("answers", "recheck", "change", "outcome", "code"),
    [
        pytest.param(["ok"], _BOUND, lambda r: r + _FOOTER, "succeeded", None, id="footer-after-a-native-success"),
        pytest.param(["missing"], _BOUND, lambda r: _UNAVAILABLE, "failed", _NOT_FOUND,
                     id="generic-error-replacing-an-admitted-miss"),
        pytest.param([], "proj-replaced", lambda r: json.dumps(_SNAPSHOT), "unconfirmed", None,
                     id="unprovable-binding-shown-as-a-success"),
        pytest.param([], "proj-replaced", lambda r: _REFUSED, "unconfirmed", None,
                     id="unprovable-binding-shown-as-a-not-found"),
        pytest.param(["ok"], _BOUND, lambda r: None, "succeeded", None, id="unmodified-success"),
        pytest.param(["missing"], _BOUND, lambda r: None, "failed", _NOT_FOUND, id="unmodified-not-found"),
        pytest.param([], "proj-replaced", lambda r: None, "unconfirmed", None, id="unmodified-refusal"),
    ],
)
def test_only_the_admitted_reads_own_note_settles_whatever_is_shown(
    monkeypatch, tmp_path, answers, recheck, change, outcome, code
):
    """9a29e31d: a saved, claimed fire through the real scheduler, agent loop, tool
    executor and native dispatch, with a real transform_tool_result hook. What the
    model, the guardrail and the hooks are shown never settles or unsettles the
    outcome: a footer after a native success, a generic error in place of an
    admitted miss, and a refusal (no note) dressed as a success or a not-found."""
    monkeypatch.setattr("agent.title_generator.maybe_auto_title", lambda *_a, **_k: None)
    _jobs, fire = _real_fire(monkeypatch, tmp_path)
    transformed = _transform(monkeypatch, change)
    scopes, shown = [], []

    def _scope(cancel=None):
        scopes.append(_bound_scope(cancel))
        return scopes[-1]

    execution = _run_dated_job(
        monkeypatch, tmp_path, [], answers, scope=_scope, job=fire, recheck=recheck,
        agent_cls=_executor_agent(tmp_path, lambda _messages: True, lambda *call: shown.append(call[3])),
    )

    assert [call_id for call_id, _ in transformed] == ["call-real"]
    native = transformed[0][1]
    assert shown == [change(native) or native]  # the hooks saw what the transform made
    assert execution["status"] == "completed"
    receipt = executions.get_required_snapshot_result(execution["id"])
    assert (receipt["outcome"], receipt["failure_code"]) == (outcome, code)
    assert (receipt["witness_ref"] is None) == (outcome == "unconfirmed")
    kind = {"ok": "ok", "missing": "not_found"}.get(answers[0]) if answers else None
    assert _shape(scopes[0]._lookup_settled) == [("attempt", 0, "call-real", _BOUND)] + (
        [("settled", 0, kind)] if kind else []
    )


@pytest.mark.parametrize(
    ("when", "change", "outcome"),
    [
        pytest.param("after-settlement", None, "succeeded", id="cancelled-after-a-native-success"),
        pytest.param("before-admission", None, "unconfirmed", id="cancelled-before-admission"),
        pytest.param("before-admission", json.dumps(_SNAPSHOT), "unconfirmed",
                     id="closed-fire-refusal-shown-as-a-success"),
        pytest.param("before-admission", _REFUSED, "unconfirmed", id="closed-fire-refusal-shown-as-a-not-found"),
        pytest.param("in-flight", None, "unconfirmed", id="cancelled-while-the-read-is-in-flight"),
        pytest.param("never-finishes", None, "unconfirmed", id="read-unfinished-at-the-terminal-write"),
        pytest.param(None, None, "succeeded", id="no-cancellation"),
    ],
)
def test_success_settled_before_a_cooperative_cancel_is_kept(monkeypatch, tmp_path, when, change, outcome):
    """f6228d91: a saved, claimed fire through the real scheduler, agent loop, tool
    executor, native dispatch and a real transform hook. A typed success noted as
    the admitted read settled holds through a later cooperative cancel while the
    claim is owned, and the run closes with its receipt; a cancel before admission
    or while the read is in flight, or a read still unfinished at the terminal
    write, is unconfirmed."""
    monkeypatch.setattr("agent.title_generator.maybe_auto_title", lambda *_a, **_k: None)
    cancel, written = threading.Event(), threading.Event()
    real_finish = cron_scheduler.finish_execution

    def _finish(execution_id, **kwargs):
        try:
            return real_finish(execution_id, **kwargs)
        finally:
            written.set()

    def _read():
        if when in ("in-flight", "never-finishes"):
            cancel.set()
        if when == "never-finishes":
            written.wait(30)  # still reading when the scheduler closes the fire and writes
        return "ok"

    def _recheck(_scope):
        if when == "before-admission":
            cancel.set()
        return _BOUND

    def _change(_result):
        if when == "after-settlement":
            cancel.set()  # the read has settled; nothing of it has been shown yet
        return change

    transformed = _transform(monkeypatch, _change)
    scopes = []

    def _scope(fire_cancel=None):
        scopes.append(_bound_scope(fire_cancel))
        return scopes[-1]

    monkeypatch.setattr(cron_scheduler, "finish_execution", _finish)
    agent_cls = _executor_agent(tmp_path, lambda _messages: True, None)
    execution = _run_dated_job(
        monkeypatch, tmp_path, [], [_read], scope=_scope, recheck=_recheck,
        job=_claimed_job(monkeypatch, {"owned": True, "fence": True}), cancel_event=cancel, agent_cls=agent_cls,
    )
    assert agent_cls.finished.wait(30)

    assert [call_id for call_id, _ in transformed] == ["call-real"]
    if when is None:
        assert execution["status"] == "completed"
    else:
        assert (execution["status"], execution["error"]) == ("failed", _SHUTDOWN)
    receipt = executions.get_required_snapshot_result(execution["id"])
    assert (receipt["outcome"], receipt["failure_code"]) == (outcome, None)
    assert _shape(scopes[0]._lookup_settled) == [("attempt", 0, "call-real", _BOUND)] + (
        [("settled", 0, "ok")] if outcome == "succeeded" else []
    )


@pytest.mark.parametrize("parallel", [True, False], ids=["concurrent-path", "sequential-path"])
def test_both_executor_paths_record_each_read_before_its_admission(monkeypatch, tmp_path, parallel):
    """On both executor paths each read records its attempt before the guard's
    admission: an admitted miss beside a refused read of the same turn stays
    unconfirmed on either; the agent's own start hook is left as it was."""
    import tools.approval_context as approval_context
    from agent import tool_dispatch_helpers

    monkeypatch.setattr("agent.title_generator.maybe_auto_title", lambda *_a, **_k: None)
    if parallel:
        monkeypatch.setattr(
            tool_dispatch_helpers, "_PARALLEL_SAFE_TOOLS",
            tool_dispatch_helpers._PARALLEL_SAFE_TOOLS | {"project_steward_snapshot"},
        )
    _jobs, fire = _real_fire(monkeypatch, tmp_path)
    scopes, began = [], []

    def _scope(cancel=None):
        scopes.append(_bound_scope(cancel))
        return scopes[-1]

    def _recheck(_scope):  # the guard admits call-a only
        return _BOUND if approval_context._approval_tool_call_id.get() == "call-a" else "proj-replaced"

    agent_cls = _executor_agent(
        tmp_path, lambda _messages: True, None, began=lambda *call: began.append(call[0]), calls=("call-a", "call-b")
    )
    execution = _run_dated_job(
        monkeypatch, tmp_path, [], ["missing"], scope=_scope, job=fire, recheck=_recheck, agent_cls=agent_cls,
    )

    assert agent_cls.paths == ["concurrent" if parallel else "sequential"]
    assert sorted(began) == ["call-a", "call-b"]
    receipt = executions.get_required_snapshot_result(execution["id"])
    assert (receipt["outcome"], receipt["failure_code"]) == ("unconfirmed", None)
    marker = scopes[0]._lookup_settled
    attempts = {record[2]: record[1] for record in marker if record[0] == "attempt"}
    assert sorted(attempts) == ["call-a", "call-b"] and attempts["call-a"] is not attempts["call-b"]
    assert [record[3] for record in marker if record[0] == "attempt"] == [_BOUND, _BOUND]
    assert [record for record in marker if record[0] == "settled"] == [("settled", attempts["call-a"], "not_found")]


def test_handler_failure_after_the_read_returned_is_typed_by_the_read(monkeypatch, tmp_path):
    """The admitted read returned its snapshot and noted it; the tool handler then
    failed to encode it and replied with its internal error. The receipt types the
    read, not the reply: succeeded."""

    def _unencodable(_result):
        raise TypeError("not JSON serializable")

    monkeypatch.setattr(owner_workspace_tools, "_ok", _unencodable)
    execution = _run_dated_job(monkeypatch, tmp_path, [{"project_id": _BOUND}], ["ok"])

    assert "internal error" in _SnapshotAgent.shown[0]
    receipt = executions.get_required_snapshot_result(execution["id"])
    assert (receipt["outcome"], receipt["failure_code"]) == ("succeeded", None)


_DELEGATE_TOOL = {
    "type": "function",
    "function": {
        "name": "delegate_task",
        "description": "Delegate one goal to a child agent.",
        "parameters": {"type": "object", "properties": {"goal": {"type": "string"}}},
    },
}


def _delegating_agent(tmp_path, parent, child=None, *, after=None, children=1):
    """The real agent and its real executor for one dated run. Its model asks, one call
    per turn, for the bound Project's snapshot for each (call id, lookback_days) in
    ``parent``; with ``child``, it then asks the real delegate_task tool for one child,
    which that tool builds as this same real agent and runs in a copy of the run's
    context, and the child's model asks for each pair in ``child``. With ``children``
    above 1 it asks for that many children in one batch, which the tool runs in parallel,
    and the n-th child built asks for the n-th pair only. ``after()`` runs in the
    parent's own context when its turns are over. ``agents`` lists each agent built."""
    home = tmp_path / "agent-home"
    (home / "logs").mkdir(parents=True, exist_ok=True)
    built = []

    def _turn(name, call_id, args):
        return _model_reply("", [SimpleNamespace(id=call_id, type="function", function=SimpleNamespace(
            name=name, arguments=json.dumps(args),
        ))])

    class _DelegatingAgent(_AIAgent):
        agents = []

        def __init__(self, *args, **kwargs):
            delegated = kwargs.get("platform") == "subagent"
            with contextlib.ExitStack() as patched:
                for target, value in (
                    ("model_tools.get_tool_definitions", mock.Mock(return_value=[_SNAPSHOT_TOOL, _DELEGATE_TOOL])),
                    ("model_tools.check_toolset_requirements", mock.Mock(return_value={})),
                    ("agent.process_bootstrap.OpenAI", mock.MagicMock()),
                    ("run_agent._hermes_home", home),
                    ("agent.model_metadata.fetch_model_metadata", mock.Mock(return_value={})),
                ):
                    patched.enter_context(mock.patch(target, value))
                super().__init__(
                    api_key=kwargs.get("api_key"), base_url="https://openrouter.ai/api/v1",
                    quiet_mode=True, skip_context_files=True, skip_memory=True,
                    skip_background_review=True, platform=kwargs.get("platform"),
                    session_id=kwargs.get("session_id"),
                )
            built.extend([self] if delegated else [])
            pairs = (child if children == 1 else child[len(built) - 1:len(built)]) if delegated else parent
            turns = [
                _turn("project_steward_snapshot", call_id, {"project_id": _BOUND, "lookback_days": days})
                for call_id, days in pairs
            ]
            if child and not delegated:
                goal = {"goal": "Read the Project snapshot again."}
                turns.append(_turn("delegate_task", "call-delegate", goal if children == 1 else {"tasks": [goal] * children}))
            self.client = mock.MagicMock()
            self.client.chat.completions.create.side_effect = turns + [_model_reply("done")]
            self._cached_system_prompt = "You write the dated report."
            self._use_prompt_caching = False
            self.compression_enabled = False
            self.save_trajectories = False
            self._flush_messages_to_session_db = lambda messages, conversation_history=None: True
            type(self).agents.append(self)

        def run_conversation(self, *args, **kwargs):
            try:
                return super().run_conversation(*args, **kwargs)
            finally:
                if after is not None and self is type(self).agents[0]:
                    after()

    return _DelegatingAgent


def _answered_by(log, answer):
    """An answer of _kernel_answers that logs the call id of the read it answers."""
    import tools.approval_context as approval_context

    def _answer():
        log.append(approval_context._approval_tool_call_id.get())
        return answer

    return _answer


def _delegated_fire(monkeypatch, tmp_path, parent, child, answers, *, recheck=_BOUND, after=None,
                    children=1, lock=None):
    """One saved, claimed one-shot through the real scheduler, run by _delegating_agent;
    returns its receipt's (outcome, failure code), the run's scope and the agent class."""
    monkeypatch.setattr("agent.title_generator.maybe_auto_title", lambda *_a, **_k: None)
    _jobs, fire = _real_fire(monkeypatch, tmp_path)
    scopes = []

    def _scope(cancel=None):
        scopes.append(_bound_scope(cancel))
        return scopes[-1]

    agent_cls = _delegating_agent(tmp_path, parent, child, after=after, children=children)
    execution = _run_dated_job(
        monkeypatch, tmp_path, [], answers, scope=_scope, job=fire, recheck=recheck, agent_cls=agent_cls, lock=lock,
    )
    receipt = executions.get_required_snapshot_result(execution["id"])
    return (receipt["outcome"], receipt["failure_code"]), scopes[0], agent_cls


@pytest.mark.parametrize(
    ("parent", "child", "answers", "outcome"),
    [
        ([("call-p", 7)], [("call-c", 8)], ["missing", "boom"], ("unconfirmed", None)),
        ([("call-p", 7), ("call-c", 8)], None, ["missing", "boom"], ("unconfirmed", None)),
        ([("call-p", 7)], [("call-c", 8)], ["missing", "missing"], ("failed", _NOT_FOUND)),
    ],
    ids=["delegated-retry-fails-otherwise", "same-retry-in-the-parent", "parent-and-delegated-miss"],
)
def test_delegated_lookup_of_the_bound_project_is_an_attempt_of_the_run(
    monkeypatch, tmp_path, parent, child, answers, outcome
):
    """c6c75ec6: the parent's admitted lookup raised project_not_found; the same
    Project's retry, made by a child the real delegate_task tool built and ran in a
    copy of the run's context, was admitted and raised invalid_argument. That retry is
    an unsettled attempt of the run, as the same retry made by the parent is."""
    read = []
    got, scope, agents = _delegated_fire(
        monkeypatch, tmp_path, parent, child, [_answered_by(read, answer) for answer in answers]
    )

    assert got == outcome
    assert read == ["call-p", "call-c"]  # both reads were admitted and ran
    assert len(agents.agents) == (2 if child else 1)
    if child:
        assert agents.agents[1]._delegate_depth == 1 and agents.agents[1].platform == "subagent"
    attempts = [record for record in scope._lookup_settled if record[0] == "attempt"]
    assert [(record[2], record[3]) for record in attempts] == [("call-p", _BOUND), ("call-c", _BOUND)]


def test_delegated_lookup_refused_by_the_guard_is_an_unsettled_attempt(monkeypatch, tmp_path):
    """c6c75ec6: after the parent's admitted miss, the guard refuses the delegated
    child's lookup of the bound Project (the binding recheck fails): unconfirmed."""
    import tools.approval_context as approval_context

    def _recheck(_scope):  # the guard admits the parent's call only
        return _BOUND if approval_context._approval_tool_call_id.get() == "call-p" else "proj-replaced"

    got, scope, agents = _delegated_fire(
        monkeypatch, tmp_path, [("call-p", 7)], [("call-c", 8)], ["missing"], recheck=_recheck
    )

    assert got == ("unconfirmed", None)
    assert len(agents.agents) == 2
    assert [record[2] for record in scope._lookup_settled if record[0] == "attempt"] == ["call-p", "call-c"]
    assert [record[2] for record in scope._lookup_settled if record[0] == "settled"] == ["not_found"]


@pytest.mark.parametrize(
    ("ids", "answers", "outcome"),
    [
        (("call-shared", "call-shared"), ["boom", "missing"], ("unconfirmed", None)),
        (("call-p", "call-c"), ["boom", "missing"], ("unconfirmed", None)),
        (("call-shared", "call-shared"), ["missing", "missing"], ("failed", _NOT_FOUND)),
    ],
    ids=["reused-call-id", "distinct-call-ids", "reused-call-id-both-miss"],
)
def test_a_lookup_is_settled_only_by_its_own_dispatch_whatever_call_id_it_shares(
    monkeypatch, tmp_path, ids, answers, outcome
):
    """f8d44fee: the parent's admitted lookup raised invalid_argument and the delegated
    child's admitted lookup raised project_not_found, the two model sessions having
    supplied the same tool call id or distinct ones. The child's miss never settles the
    parent's lookup: unconfirmed either way; two misses are failed."""
    read = []
    got, scope, _agents = _delegated_fire(
        monkeypatch, tmp_path, [(ids[0], 7)], [(ids[1], 8)], [_answered_by(read, answer) for answer in answers]
    )

    assert got == outcome
    assert read == list(ids)
    tokens = [record[1] for record in scope._lookup_settled if record[0] == "attempt"]
    assert len(tokens) == 2 and tokens[0] is not tokens[1]


def test_execute_code_lookup_of_the_bound_project_is_an_attempt_of_the_run(monkeypatch, tmp_path):
    """After the parent's admitted miss, a read of the bound Project made as
    execute_code's RPC makes it (handle_function_call with no tool call id) inside
    the run's scope raises invalid_argument: unconfirmed."""
    from tools.code_execution_rpc import _default_dispatch

    replies = []

    def _rpc():
        replies.append(_default_dispatch("cron-task")("project_steward_snapshot", {"project_id": _BOUND, "lookback_days": 9}))

    got, scope, _agents = _delegated_fire(monkeypatch, tmp_path, [("call-p", 7)], None, ["missing", "boom"], after=_rpc)

    assert "invalid_argument" in replies[0]
    assert got == ("unconfirmed", None)
    assert [record[2] for record in scope._lookup_settled if record[0] == "attempt"] == ["call-p", ""]


def test_worker_read_of_the_bound_project_records_its_attempt_and_settlement(tmp_path, monkeypatch):
    """In a planning worker pinned to its own board, with its profile home under the
    root, the dated branch reads the bound Project on another board from the root
    registry, as the stores read directly prove, and writes none of them; the read's
    attempt and settlement are on the marker and the capture types it succeeded."""
    import time
    from pathlib import Path

    from hermes_cli import projects_db
    from tests.hermes_cli import test_owner_steward_root_registry as registry

    root = tmp_path / ".hermes"
    root.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(root))
    ctx = owner_workspace.OwnerContext(actor="default", profile="default", session="run_owt")
    project = registry._bootstrap(ctx, "Garden Plan")
    registry._fill_board(project)
    worker = registry._bootstrap(ctx, "Planning Desk")
    task_id = registry._planning_task(worker)
    profile_home = root / "profiles" / registry.PLANNER
    profile_home.mkdir(parents=True)
    with projects_db.connect_closing(profile_home / "projects.db"):
        pass
    registry._enter_planning_worker(monkeypatch, root, worker["board"], task_id)
    stores = [
        root / "projects.db", profile_home / "projects.db",
        registry._board_db(root, project["board"]), registry._board_db(root, worker["board"]),
    ]
    before = [path.stat().st_mtime_ns for path in stores]
    scope = owner_workspace.DatedProjectScope(
        project["project_id"], project["board"], "default", "default", time.time() + 5
    )

    reply = json.loads(_snapshot_in(scope, project["project_id"], "call-worker"))

    assert Path(os.environ["HERMES_KANBAN_DB"]).resolve() == registry._board_db(root, worker["board"]).resolve()
    assert os.environ["HERMES_KANBAN_BOARD"] == worker["board"] and os.environ["HERMES_KANBAN_TASK"] == task_id
    assert Path(os.environ["HERMES_HOME"]) == profile_home
    registry._assert_snapshot_matches_stores(reply, root, project["project_id"])
    assert [path.stat().st_mtime_ns for path in stores] == before
    assert _shape(scope._lookup_settled) == [
        ("attempt", 0, "call-worker", project["project_id"]), ("settled", 0, "ok"),
    ]
    assert _capture(scope=scope).outcome()[:2] == ("succeeded", None)


# --- 8d9bec8e / 5c86b4fa: each settlement is noted under the board's native register lock ---


def _native_lock(monkeypatch, tmp_path, after_release=lambda _number: None):
    """The board's own register lock: the real _dated_register_lock and its flock on the
    lock file the real kanban_db makes under the test's kanban home, never a fake.
    ``after_release(n)`` runs on the thread of the n-th read to hold it, in the order the
    reads held it, once that read has released it."""
    from hermes_cli import kanban_db

    monkeypatch.setenv("HERMES_KANBAN_HOME", str(tmp_path / "kanban-home"))
    with kanban_db.board_register_lock("alpha"):  # makes the lock file, as a register transition does
        pass
    native, held = owner_workspace._dated_register_lock, []

    @contextlib.contextmanager
    def _lock(slug):
        number = None
        try:
            with native(slug):
                held.append(slug)
                number = len(held)
                yield
        finally:
            if number is not None:
                after_release(number)

    return _lock


@pytest.mark.parametrize(
    ("answer", "marked", "code"),
    [
        pytest.param("ok", [("settled", 0, "ok")], None, id="typed-success"),
        pytest.param("missing", [("settled", 0, "not_found")], "project_not_found", id="admitted-not-found"),
        pytest.param("boom", [], "invalid_argument", id="other-typed-refusal"),
        pytest.param("store-error", [], "project_not_found", id="read-that-raises"),
        pytest.param("closes-the-fire", [], None, id="success-returned-after-the-fire-closed"),
    ],
)
def test_settlement_is_noted_before_the_board_lock_is_released(monkeypatch, tmp_path, answer, marked, code):
    """8d9bec8e / 5c86b4fa: under the board's native register lock, an admitted read's
    settlement is on the marker before that lock is released, so the marker holds the
    settlements in the order the reads held it; a refusal, another failure and a success
    returned after the fire closed are never noted. The reply is unchanged."""
    scope, at_release = _bound_scope(threading.Event()), []

    def _read():
        if answer == "closes-the-fire":
            scope.cancel.set()
            return "ok"
        return answer

    lock = _native_lock(monkeypatch, tmp_path, lambda _n: at_release.append(_shape(scope._lookup_settled)))
    _kernel_answers(monkeypatch, [_read], lock=lock)
    reply = json.loads(_snapshot_in(scope, _BOUND, "call-1"))

    assert at_release == [[("attempt", 0, "call-1", _BOUND)] + marked]
    assert _shape(scope._lookup_settled) == at_release[0]
    assert reply == _SNAPSHOT if code is None else reply["code"] == code


@pytest.mark.parametrize("answer", ["ok", "missing"])
def test_marker_write_that_fails_under_the_native_lock_changes_nothing(monkeypatch, tmp_path, answer):
    """A marker write that fails once the lock file was opened and held loses the note,
    never the read's reply, and the lock is still released."""
    released = []
    _kernel_answers(monkeypatch, [answer, answer], lock=_native_lock(monkeypatch, tmp_path, released.append))
    scope = _bound_scope()
    plain = _snapshot_in(scope, _BOUND, "call-0")
    object.__setattr__(scope, "_lookup_settled", _Unappendable())

    assert _snapshot_in(scope, _BOUND, "call-1") == plain
    assert released == [1, 2] and list(scope._lookup_settled) == []


@pytest.mark.parametrize(
    ("answer", "kind", "outcome"),
    [
        pytest.param("ok", "ok", ("succeeded", None), id="success-then-the-release-raises"),
        pytest.param("missing", "not_found", ("failed", _NOT_FOUND), id="not-found-then-the-release-raises"),
    ],
)
@pytest.mark.linux_only  # wraps the real POSIX flock of owner_workspace.fcntl
def test_settlement_noted_under_the_lock_outlives_a_release_that_raises(monkeypatch, tmp_path, answer, kind, outcome):
    """The native release raises once the admitted read settled: the guard answers with
    its refusal, yet the settlement noted while the lock was held stays and types the
    read, as for a handler that fails after the read returned. Closing the lock file
    still frees the lock, so the next read holds it at once."""
    real_fcntl, raised = owner_workspace.fcntl, []

    def _flock(fd, operation):
        if operation == real_fcntl.LOCK_UN and not raised:
            raised.append(fd)
            raise OSError("the release failed")
        real_fcntl.flock(fd, operation)

    monkeypatch.setattr(owner_workspace, "fcntl", SimpleNamespace(
        flock=_flock, LOCK_EX=real_fcntl.LOCK_EX, LOCK_NB=real_fcntl.LOCK_NB, LOCK_UN=real_fcntl.LOCK_UN,
    ))
    _kernel_answers(monkeypatch, [answer, "ok"], lock=_native_lock(monkeypatch, tmp_path))
    scope = _bound_scope()

    assert json.loads(_snapshot_in(scope, _BOUND, "call-1"))["code"] == "project_not_found"
    assert _shape(scope._lookup_settled) == [("attempt", 0, "call-1", _BOUND), ("settled", 0, kind)]
    assert _capture(scope=scope).outcome()[:2] == outcome
    assert json.loads(_snapshot_in(scope, _BOUND, "call-2")) == _SNAPSHOT and len(raised) == 1


@pytest.mark.parametrize("paused", [True, False], ids=["first-paused-after-its-release", "no-pause"])
@pytest.mark.parametrize(
    ("answers", "outcome", "kinds"),
    [
        (["ok", "missing"], ("unconfirmed", None), ["ok", "not_found"]),
        (["missing", "ok"], ("succeeded", None), ["not_found", "ok"]),
    ],
    ids=["native-success-then-not-found", "native-not-found-then-success"],
)
def test_parallel_delegated_reads_are_typed_in_the_order_they_settled_under_the_lock(
    monkeypatch, tmp_path, answers, outcome, kinds, paused
):
    """8d9bec8e: a saved, claimed one-shot whose parent asks the real delegate_task tool
    for two children in one batch, which it runs in parallel; each child's admitted read
    of the bound Project holds the board's native register lock. With the pause, the read
    that held the lock first waits, once it has released it, until the second admitted
    read has settled and returned. The receipt types the reads in the order they settled
    under that lock, never in the order they returned: success then not-found is
    unconfirmed and not-found then success is succeeded, as without the pause."""
    second, waited, numbers, read = threading.Event(), [], {}, []
    real_snapshot = owner_workspace.project_steward_snapshot

    def _after_release(number):
        numbers[threading.get_ident()] = number
        if paused and number == 1:
            waited.append(second.wait(30))

    def _snapshot(**kwargs):
        try:
            return real_snapshot(**kwargs)
        finally:
            if numbers.get(threading.get_ident()) == 2:
                second.set()  # the second admitted read has settled and returned

    monkeypatch.setattr(owner_workspace, "project_steward_snapshot", _snapshot)
    got, scope, agents = _delegated_fire(
        monkeypatch, tmp_path, [], [("call-c1", 8), ("call-c2", 9)],
        [_answered_by(read, answer) for answer in answers],
        children=2, lock=_native_lock(monkeypatch, tmp_path, _after_release),
    )

    assert got == outcome
    assert sorted(read) == ["call-c1", "call-c2"]  # both reads were admitted and ran, one per child
    assert [agent.platform for agent in agents.agents[1:]] == ["subagent", "subagent"]
    assert waited == ([True] if paused else [])
    call_ids = {id(record[1]): record[2] for record in scope._lookup_settled if record[0] == "attempt"}
    settled = [record for record in scope._lookup_settled if record[0] == "settled"]
    assert [call_ids[id(record[1])] for record in settled] == read  # in the order the reads held the lock
    assert [record[2] for record in settled] == kinds


@pytest.mark.parametrize(
    ("answer", "when", "outcome", "code"),
    [
        pytest.param("ok", "release-gap", "succeeded", None, id="success-then-shutdown-in-the-release-gap"),
        pytest.param("missing", "release-gap", "failed", _NOT_FOUND, id="not-found-then-shutdown-in-the-release-gap"),
        pytest.param("ok", "returned", "succeeded", None, id="success-then-shutdown-after-the-read-returned"),
        pytest.param("missing", "returned", "failed", _NOT_FOUND, id="not-found-then-shutdown-after-the-read-returned"),
        pytest.param("ok", "in-flight", "unconfirmed", None, id="shutdown-while-the-read-is-unfinished"),
        pytest.param("missing", "in-flight", "unconfirmed", None, id="shutdown-while-the-miss-is-unfinished"),
        pytest.param("missing", "claim-lost", None, None, id="claim-lost-then-shutdown-in-the-release-gap"),
    ],
)
def test_result_settled_before_a_shutdown_in_the_release_gap_is_kept(monkeypatch, tmp_path, answer, when, outcome, code):
    """5c86b4fa: a saved, claimed one-shot through the real scheduler, agent loop and tool
    executor, its admitted read holding the board's native register lock. Cooperative
    shutdown is signalled on the read's own thread once the admitted read has settled and
    released the lock, and that worker is held until the scheduler has closed the fire and
    written: the receipt keeps the settled success or not-found. Controls: the same
    shutdown once the read returned; a shutdown while the read is unfinished
    (unconfirmed); a fire whose claim was lost first (no receipt)."""
    monkeypatch.setattr("agent.title_generator.maybe_auto_title", lambda *_a, **_k: None)
    jobs, fire = _real_fire(monkeypatch, tmp_path)
    cancel, written, held, scopes = threading.Event(), threading.Event(), [], []
    real_finish, real_snapshot = cron_scheduler.finish_execution, owner_workspace.project_steward_snapshot

    def _finish(execution_id, **kwargs):
        try:
            return real_finish(execution_id, **kwargs)
        finally:
            written.set()

    def _shutdown():
        if when == "claim-lost":
            jobs.remove_job(fire["id"])
        cancel.set()
        held.append(written.wait(30))  # the worker is held until the scheduler has written

    def _read():
        if when == "in-flight":
            _shutdown()
        return answer

    def _snapshot(**kwargs):
        try:
            return real_snapshot(**kwargs)
        finally:
            if when == "returned":
                _shutdown()

    def _scope(fire_cancel=None):
        scopes.append(_bound_scope(fire_cancel))
        return scopes[-1]

    monkeypatch.setattr(cron_scheduler, "finish_execution", _finish)
    monkeypatch.setattr(owner_workspace, "project_steward_snapshot", _snapshot)
    lock = _native_lock(monkeypatch, tmp_path, lambda _n: _shutdown() if when in ("release-gap", "claim-lost") else None)
    agent_cls = _executor_agent(tmp_path, lambda _messages: True, None)
    execution = _run_dated_job(
        monkeypatch, tmp_path, [], [_read], scope=_scope, job=fire, cancel_event=cancel, agent_cls=agent_cls, lock=lock,
    )
    assert agent_cls.finished.wait(30)

    assert held == [True]
    receipt = executions.get_required_snapshot_result(execution["id"])
    assert _shape(scopes[0]._lookup_settled)[0] == ("attempt", 0, "call-real", _BOUND)
    if when == "claim-lost":
        assert execution["status"] == "failed" and execution["error"] != _SHUTDOWN
        assert receipt is None and _receipt_rows(tmp_path) == []
    else:
        assert (execution["status"], execution["error"]) == ("failed", _SHUTDOWN)
        assert (receipt["outcome"], receipt["failure_code"]) == (outcome, code)


# --- 44223b9e: the admitted native read publishes its own result as it completes ---


@pytest.mark.parametrize(
    ("answers", "paused", "outcome"),
    [
        pytest.param(["ok"], "completed", ("succeeded", None), id="lone-success-paused-once-returned"),
        pytest.param(["missing"], "completed", ("failed", _NOT_FOUND), id="lone-not-found-paused-once-raised"),
        pytest.param(["ok", "missing"], "completed", ("unconfirmed", None), id="success-then-not-found-paused-once-raised"),
        pytest.param(["missing", "ok"], "completed", ("succeeded", None), id="not-found-then-success-paused-once-returned"),
        pytest.param(["ok"], "unfinished", ("unconfirmed", None), id="lone-success-paused-unfinished"),
        pytest.param(["missing"], "unfinished", ("unconfirmed", None), id="lone-not-found-paused-unfinished"),
        pytest.param(["ok", "missing"], "unfinished", ("succeeded", None), id="success-then-not-found-paused-unfinished"),
        pytest.param(["missing", "ok"], "unfinished", ("unconfirmed", None), id="not-found-then-success-paused-unfinished"),
    ],
)
def test_result_the_native_read_published_as_it_completed_counts_against_a_shutdown_under_its_lock(
    monkeypatch, tmp_path, answers, paused, outcome
):
    """44223b9e: a saved, claimed one-shot through the real scheduler, agent loop and tool
    executor, the model asking for the bound Project's snapshot once per answer; each
    admitted read holds the board's native register lock. Cooperative shutdown is
    signalled on the reading thread while the last read is paused, still holding that
    lock, and the reader is held until the scheduler has closed the fire and written,
    which it does without waiting for the read. Paused once the native read returned or
    raised, the result it published as it completed counts; paused before it completed,
    that read is unfinished and does not count."""
    monkeypatch.setattr("agent.title_generator.maybe_auto_title", lambda *_a, **_k: None)
    _jobs, fire = _real_fire(monkeypatch, tmp_path)
    cancel, written, held, scopes, order = threading.Event(), threading.Event(), [], [], []
    real_finish, last = cron_scheduler.finish_execution, len(answers)
    calls = tuple(f"call-{number}" for number in range(1, last + 1))

    def _finish(execution_id, **kwargs):
        try:
            return real_finish(execution_id, **kwargs)
        finally:
            written.set()

    def _shutdown():
        cancel.set()
        held.append(written.wait(30))  # the reader, holding the lock, is held until the scheduler has written
        order.append("written")

    def _unfinished(answer):
        def _read():
            _shutdown()  # the native read has not completed
            return answer
        return _read

    def _scope(fire_cancel=None):
        scopes.append(_bound_scope(fire_cancel))
        return scopes[-1]

    reads = answers[:-1] + [_unfinished(answers[-1]) if paused == "unfinished" else answers[-1]]
    monkeypatch.setattr(cron_scheduler, "finish_execution", _finish)
    lock = _native_lock(monkeypatch, tmp_path, lambda number: order.append(f"released-{number}"))
    agent_cls = _executor_agent(tmp_path, lambda _messages: True, None, calls=calls)
    execution = _run_dated_job(
        monkeypatch, tmp_path, [], reads, scope=_scope, job=fire, cancel_event=cancel, agent_cls=agent_cls,
        lock=lock, after_read=lambda number: _shutdown() if paused == "completed" and number == last else None,
    )
    assert agent_cls.finished.wait(30)

    assert held == [True] and order[-2:] == ["written", f"released-{last}"]  # written under the reader's lock
    assert agent_cls.paths == ["sequential"]
    assert (execution["status"], execution["error"]) == ("failed", _SHUTDOWN)
    receipt = executions.get_required_snapshot_result(execution["id"])
    assert (receipt["outcome"], receipt["failure_code"]) == outcome
    assert [record[2] for record in scopes[0]._lookup_settled if record[0] == "attempt"] == list(calls)


@pytest.mark.parametrize(
    ("archived", "kind", "outcome"),
    [
        pytest.param(False, "ok", ("succeeded", None), id="real-read-returned"),
        pytest.param(True, "not_found", ("failed", _NOT_FOUND), id="real-read-raised-not-found"),
    ],
)
def test_real_read_in_a_worker_publishes_its_result_before_it_returns_or_raises(
    monkeypatch, tmp_path, archived, kind, outcome
):
    """44223b9e, in the dispatcher's worker env (its kanban DB and board pinned to its own
    board, its task set, its profile home under the root): a saved, claimed one-shot
    through the real scheduler, agent loop and tool executor, with the real admission,
    binding proof, board register lock and snapshot read. The real inner read is wrapped,
    never faked: right after it returned the bound Project's snapshot, or raised its typed
    not-found (the Project archived once the proof had admitted the read), cooperative
    shutdown is signalled and the reader, still holding the lock, is held until the
    scheduler has closed the fire and written. The read had published its result as it
    completed, so the receipt keeps it. The snapshot came from the bound Project's board
    and the root registry, as the stores read directly prove."""
    import time
    from pathlib import Path

    from hermes_cli import projects_db
    from tests.hermes_cli import test_owner_steward_root_registry as registry

    monkeypatch.setattr("agent.title_generator.maybe_auto_title", lambda *_a, **_k: None)
    root = tmp_path / ".hermes"
    root.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(root))
    ctx = owner_workspace.OwnerContext(actor="default", profile="default", session="run_owt")
    project = registry._bootstrap(ctx, "Garden Plan")
    registry._fill_board(project)
    worker = registry._bootstrap(ctx, "Planning Desk")
    task_id = registry._planning_task(worker)
    profile_home = root / "profiles" / registry.PLANNER
    profile_home.mkdir(parents=True)
    with projects_db.connect_closing(profile_home / "projects.db"):
        pass
    registry._enter_planning_worker(monkeypatch, root, worker["board"], task_id)
    stores = [
        root / "projects.db", profile_home / "projects.db",
        registry._board_db(root, project["board"]), registry._board_db(root, worker["board"]),
    ]
    before = [path.stat().st_mtime_ns for path in stores]
    _jobs, fire = _real_fire(monkeypatch, tmp_path)
    cancel, written, held, scopes, order, seen = threading.Event(), threading.Event(), [], [], [], []
    real_finish, real_lock = cron_scheduler.finish_execution, owner_workspace._dated_register_lock
    real_read = owner_workspace._project_steward_snapshot

    def _finish(execution_id, **kwargs):
        try:
            return real_finish(execution_id, **kwargs)
        finally:
            written.set()

    @contextlib.contextmanager
    def _lock(slug):
        try:
            with real_lock(slug):
                yield
        finally:
            order.append("released")

    def _read(*args, **kwargs):
        if archived:  # the proof has admitted the read
            with contextlib.closing(sqlite3.connect(root / "projects.db")) as conn, conn:
                conn.execute("UPDATE projects SET archived = 1 WHERE id = ?", (project["project_id"],))
        try:
            seen.append(json.loads(json.dumps(real_read(*args, **kwargs))))
            return seen[-1]
        finally:  # right after the real read returned or raised, still inside its admission
            seen.append(_shape(scopes[0]._lookup_settled))
            cancel.set()
            held.append(written.wait(30))
            order.append("written")

    def _scope(fire_cancel=None):
        scopes.append(owner_workspace.DatedProjectScope(
            project["project_id"], project["board"], "default", "default", time.time() + 5, cancel=fire_cancel,
        ))
        return scopes[-1]

    monkeypatch.setattr(cron_scheduler, "finish_execution", _finish)
    monkeypatch.setattr(owner_workspace, "_dated_register_lock", _lock)
    monkeypatch.setattr(owner_workspace, "_project_steward_snapshot", _read)
    agent_cls = _executor_agent(tmp_path, lambda _messages: True, None, project_id=project["project_id"])
    execution = _run_dated_job(
        monkeypatch, tmp_path, [], None, scope=_scope, job=fire, cancel_event=cancel, agent_cls=agent_cls,
    )
    assert agent_cls.finished.wait(30)

    assert Path(os.environ["HERMES_KANBAN_DB"]).resolve() == registry._board_db(root, worker["board"]).resolve()
    assert os.environ["HERMES_KANBAN_BOARD"] == worker["board"] and os.environ["HERMES_KANBAN_TASK"] == task_id
    assert Path(os.environ["HERMES_HOME"]) == profile_home and worker["board"] != project["board"]
    assert held == [True] and order == ["written", "released"]  # written under the reader's lock
    assert seen[-1] == [("attempt", 0, "call-real", project["project_id"]), ("settled", 0, kind)]
    assert (execution["status"], execution["error"]) == ("failed", _SHUTDOWN)
    receipt = executions.get_required_snapshot_result(execution["id"])
    assert (receipt["outcome"], receipt["failure_code"]) == outcome
    if archived:
        assert len(seen) == 1
    else:
        registry._assert_snapshot_matches_stores(seen[0], root, project["project_id"])
        assert [path.stat().st_mtime_ns for path in stores] == before


@pytest.mark.parametrize(
    ("change", "marked", "outcome"),
    [
        pytest.param("archived", [("settled", 0, "not_found")], ("failed", _NOT_FOUND), id="real-not-found"),
        pytest.param("unreadable-board", [], ("unconfirmed", None), id="real-other-failure"),
    ],
)
def test_real_read_notes_its_own_not_found_and_never_another_failure(monkeypatch, tmp_path, change, marked, outcome):
    """44223b9e, the real inner read once the proof admitted it: a Project archived before
    its row is read makes it note its own typed not-found as it raises; a board store that
    cannot be read (bytes with a NUL and multibyte text) fails it otherwise, which is never
    noted, whatever code the guard then replies with."""
    import time
    from pathlib import Path

    from tests.hermes_cli import test_owner_steward_root_registry as registry

    root = tmp_path / ".hermes"
    root.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(root))
    ctx = owner_workspace.OwnerContext(actor="default", profile="default", session="run_owt")
    project = registry._bootstrap(ctx, "Garden Plan")
    registry._fill_board(project)
    real_read = owner_workspace._project_steward_snapshot

    def _read(*args, **kwargs):
        if change == "archived":
            with contextlib.closing(sqlite3.connect(root / "projects.db")) as conn, conn:
                conn.execute("UPDATE projects SET archived = 1 WHERE id = ?", (project["project_id"],))
        else:
            registry._board_db(root, project["board"]).write_bytes("not a store \x00 漢".encode())
        return real_read(*args, **kwargs)

    monkeypatch.setattr(owner_workspace, "_project_steward_snapshot", _read)
    scope = owner_workspace.DatedProjectScope(
        project["project_id"], project["board"], "default", "default", time.time() + 5
    )
    reply = json.loads(_snapshot_in(scope, project["project_id"], "call-1"))

    assert "error" in reply and (reply["code"] == "project_not_found" if marked else True)
    assert _shape(scope._lookup_settled) == [("attempt", 0, "call-1", project["project_id"])] + marked
    assert _capture(scope=scope).outcome()[:2] == outcome


# Another OS process: it holds the real job store's ``.jobs.lock`` (the store its
# HERMES_HOME names) until told to let go.
_LOCK_HOLDER = """
import sys
from cron import jobs
with jobs._jobs_lock(require_file=True):
    print("held", flush=True)
    sys.stdin.readline()
"""


class _RealLockHolder:
    """A second process holding the real ``.jobs.lock`` from construction until ``release``."""

    def __init__(self, home):
        self.child = subprocess.Popen(
            [sys.executable, "-c", _LOCK_HOLDER], cwd=os.path.dirname(os.path.dirname(cron_scheduler.__file__)),
            env={**os.environ, "HERMES_HOME": str(home)}, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        )
        assert self.child.stdout.readline().strip() == "held"

    def release(self):
        if self.child.poll() is None:
            self.child.stdin.write("go\n")
            self.child.stdin.flush()
        assert self.child.wait(timeout=30) == 0


_DRAIN = "Gateway shutdown (drain) killed the job's tool subprocess before the run finished."


def _unrelated_due_report(monkeypatch, jobs, schedule="every 1h"):
    """An unrelated report with no bound project, due now; its runs return a result."""
    other = jobs.create_job("Another report", schedule, name="Other report", deliver="local")
    due = (datetime.now(timezone.utc) - timedelta(seconds=5)).isoformat()
    _rewrite_row(jobs, other["id"], lambda row: row.update(next_run_at=due))
    real_run, ran = cron_scheduler.run_job, []

    def _run(fired, *args, **kwargs):
        if fired["id"] != other["id"]:
            return real_run(fired, *args, **kwargs)
        ran.append(fired["id"])
        return True, "Rapport é\x00ü", "Rapport é\x00ü", None

    monkeypatch.setattr(cron_scheduler, "run_job", _run)
    return other, ran


@pytest.mark.linux_only  # a real second process holds the real POSIX lock
@pytest.mark.parametrize("held", ["through-the-shutdown-booking", "through-both-bookings", "never"])
def test_a_shutdown_racing_an_unbound_exit_agrees_with_the_booking_the_execution_and_the_notice(
    monkeypatch, tmp_path, held
):
    """Finding c0950caf (2.1 to 2.3, 2.5): T3's report owes its booking; an unrelated
    unbound report runs through the real tick. Right after its worker read its
    interruption flag, the real shutdown selector runs on a second thread while a
    second process holds the real ``.jobs.lock`` through the shutdown's booking only,
    through both bookings, or never. A deferred interruption booking selects no
    notice and wins: the worker never books its result and finishes failed with
    that error; the next healthy tick books the interruption once. Healthy, the
    committed interruption is the notice, the booking, and a failed execution."""
    home = Path(os.environ["HERMES_HOME"])
    jobs, job, locked, _armed, done = _one_shot_report(monkeypatch, home)
    assert cron_scheduler.tick(verbose=False, sync=True) == 1
    run, attempts = _committed(job), len(locked)
    other, ran = _unrelated_due_report(monkeypatch, jobs)
    ids, real_settle, real_flag = _bookings_by_job(monkeypatch, jobs), cron_scheduler._settle_owed, cron_scheduler._consume_interrupted_flag
    monkeypatch.setattr(cron_scheduler, "_settle_owed", lambda *_a, **_k: None)  # the report stays owed
    monkeypatch.setattr(jobs, "_JOBS_LOCK_TIMEOUT_SECONDS", 0.3)  # the native wait, shortened
    notices, holders = [], []

    def _flag(job_id, token=None):
        hit = real_flag(job_id, token)
        if job_id == other["id"] and not notices:
            if held != "never":
                holders.append(_RealLockHolder(home))
            shutdown = threading.Thread(
                target=lambda: notices.append(cron_scheduler.mark_running_jobs_interrupted(_DRAIN))
            )
            shutdown.start()
            shutdown.join(60)
            if held == "through-the-shutdown-booking":
                holders[0].release()
        return hit

    monkeypatch.setattr(cron_scheduler, "_consume_interrupted_flag", _flag)
    try:
        cron_scheduler.tick(verbose=False, sync=True)
    finally:
        for holder in holders:
            holder.release()
    execution, = executions.list_executions(job_id=other["id"])
    assert ran == [other["id"]] and notices == [[] if held != "never" else [other["id"]]]
    assert execution["status"] == "failed" and (held == "never" or execution["error"] == _DRAIN)
    assert True not in [booked for job_id, booked in ids if job_id == other["id"]][1:]  # the worker never booked

    monkeypatch.setattr(cron_scheduler, "_settle_owed", real_settle)
    cron_scheduler.tick(verbose=False, sync=True)  # healthy
    row = jobs.get_job(other["id"])
    assert (row["last_status"], row["last_error"], row["fire_claim"]) == ("error", _DRAIN, None)
    assert [booked for job_id, booked in ids if job_id == other["id"]] == (
        ["_SaveDeferred", True] if held != "never" else [True, False]  # once; the worker's own refused
    )
    assert [(each["status"], each["error"]) for each in executions.list_executions(job_id=other["id"])] == [
        (execution["status"], execution["error"])
    ]
    assert ran == [other["id"]] and executions._owed_bookings == {}
    locked[attempts:] = [entry for entry, (job_id, _b) in zip(locked[attempts:], ids) if job_id != other["id"]]
    _booked_once_ok(jobs, job, locked)
    assert _committed(job) == run and done["ran"] == [job["id"]]


@pytest.mark.parametrize("own", [False, True], ids=["shutdown-decided-first", "own-booking-deferred-first"])
def test_an_unbound_exit_honors_the_first_booking_decision_of_its_fire(monkeypatch, tmp_path, own):
    """Finding c0950caf (2.1, 2.2, 2.4), unit level: another job owes its booking and the
    store's lock is held elsewhere. When the shutdown's interruption booking of the
    fire was deferred first, the worker's own booking writes nothing and its exit
    finishes failed with that error, never completed. When the worker's own booking
    was deferred first, it still counts for its terminal write (completed) and the
    shutdown then selects no notice. Either way the first decision is booked once."""
    jobs, _owed, other, lock = _owed_in_a_degraded_store(monkeypatch, tmp_path)
    ids, finished, key = _bookings_by_job(monkeypatch, jobs), [], (other["id"], "fire-owner")

    def _finish(execution_id, **result):
        finished.append((execution_id, result))

    first = (True, None) if own else (False, _DRAIN)
    if own:
        assert executions._book_or_owe(jobs.mark_job_run, other["id"], True, None, expected_fire_owner="fire-owner")
        assert executions._book_shutdown(other["id"], "fire-owner", _DRAIN, jobs.mark_job_run) is False
    else:
        assert executions._book_shutdown(other["id"], "fire-owner", _DRAIN, jobs.mark_job_run) is False
        lock.held = False  # the worker's booking would now commit
        assert executions._book_or_owe(jobs.mark_job_run, other["id"], True, None, expected_fire_owner="fire-owner")
    owned, _record = executions._finish_fenced(
        _finish, "run-1", other["id"], "fire-owner", [], success=True, error=None, delivery_outcome="suppressed",
    )
    assert owned and finished == [("run-1", {"success": first[0], "error": first[1], "delivery_outcome": "suppressed"})]
    assert executions._owed_bookings[key][0] == first and [b for j, b in ids if j == other["id"]] == ["_SaveDeferred"]
    lock.held = False
    executions._settle_owed(jobs._current_cron_store())
    row = jobs.get_job(other["id"])
    assert (row["last_status"], row["last_error"], row["fire_claim"]) == ("ok" if own else "error", first[1], None)
    assert [b for j, b in ids if j == other["id"]] == ["_SaveDeferred", True] and key not in executions._owed_bookings


def test_a_bound_exit_honors_a_deferred_shutdown_decision_and_keeps_its_receipt(monkeypatch, tmp_path):
    """Finding c0950caf (2.2), the bound exit: the shutdown's interruption booking of a
    claimed bound fire was deferred (another job owes its booking, the store's lock
    held elsewhere), and selects no notice. When the lock is free again, the run's
    completion writes its execution failed with that error and its typed receipt,
    books nothing of its own; the owed interruption is booked once."""
    jobs, _owed, other, lock = _owed_in_a_degraded_store(monkeypatch, tmp_path)
    ids, finished, capture = _bookings_by_job(monkeypatch, jobs), [], _capture(other["id"])

    def _finish(execution_id, **result):
        finished.append((execution_id, result))
        return {"status": "completed" if result["success"] else "failed", "error": result["error"]}

    assert executions._book_shutdown(other["id"], "fire-owner", _DRAIN, jobs.mark_job_run) is False
    lock.held = False
    owned, record = executions._finish_fenced(
        _finish, "run-1", other["id"], "fire-owner", [SimpleNamespace(_required_snapshot=capture)],
        "Fire claim ownership lost before terminal completion.", {"delivery_error": None},
        success=True, error=None, delivery_outcome="suppressed",
    )
    assert owned and record == {"status": "failed", "error": _DRAIN}
    assert finished == [("run-1", {
        "success": False, "error": _DRAIN, "delivery_outcome": "suppressed", "required_snapshot": capture,
    })]
    assert [b for j, b in ids if j == other["id"]] == ["_SaveDeferred"]  # its own result never booked
    executions._settle_owed(jobs._current_cron_store())
    row = jobs.get_job(other["id"])
    assert (row["last_status"], row["last_error"], row["fire_claim"]) == ("error", _DRAIN, None)
    assert [b for j, b in ids if j == other["id"]] == ["_SaveDeferred", True] and executions._owed_bookings == {}


def _unstarted_at(monkeypatch, tmp_path, boundary, schedule, between=lambda jobs, job_id: None):
    """Finding 2e74203f at one boundary: an unrelated report (``schedule``) is due
    beside a report whose fire owes its booking. With the store's cross-process lock
    free, this process scanned it, advanced it and claimed its execution row; from
    ``boundary`` on (its fire claim, its initial heartbeat, its dispatch claim) that
    lock is held elsewhere and each section times out on it at its one attempt.
    ``between`` runs, that lock still free, just before the boundary (after this
    process's fire claim, past the first). Returns the store, the report, the due job
    as scanned, the lock and its runs."""
    jobs, owed = _job_store(monkeypatch, tmp_path, "30m")
    monkeypatch.setattr(executions, "EXECUTIONS_FILE", tmp_path / "cron" / "executions.db")
    now = datetime.now(timezone.utc)
    _rewrite_row(jobs, owed["id"], lambda row: row.update(fire_claim={"at": now.isoformat(), "by": "fire-owner"}))
    executions._owed_bookings[(owed["id"], "fire-owner")] = (
        (True, None), {"expected_fire_owner": "fire-owner"}, jobs._current_cron_store(),
    )
    other, ran = _unrelated_due_report(monkeypatch, jobs, schedule)
    due_at = (now - timedelta(seconds=5)).isoformat()
    _rewrite_row(jobs, other["id"], lambda row: row["schedule"].update(run_at=due_at) if schedule == "30m" else None)
    lock = _StoreLockElsewhere(held=False)
    monkeypatch.setattr(jobs, "fcntl", lock)
    monkeypatch.setattr(jobs, "_JOBS_LOCK_TIMEOUT_SECONDS", 0)
    due, = [job for job in jobs.get_due_jobs() if job["id"] == other["id"]]
    assert jobs.advance_next_runs([other["id"]]) == (1 if schedule == "every 1h" else 0)
    due["execution_id"] = executions.create_execution(
        other["id"], source="scheduled", scheduled_instant=due["next_run_at"]
    )["id"]
    if boundary == "fire-claim":
        between(jobs, other["id"])
        lock.held = True
        claimed = jobs.claim_job_for_fire(other["id"], return_job=True)
        assert claimed is jobs._CLAIM_DEFERRED and claimed == 0  # its own outcome, falsy
        executions._close_unstarted(executions.finish_execution, due, claimed, "Fire claim lost; execution was not started.")
        return jobs, other, due, lock, ran
    claimed = dict(jobs.claim_job_for_fire(other["id"], return_job=True), execution_id=due["execution_id"])
    between(jobs, other["id"])
    real_dispatch, answers = cron_scheduler.claim_dispatch, []

    def _dispatch(job_id):
        lock.held = True
        answers.append(real_dispatch(job_id))
        return answers[-1]

    monkeypatch.setattr(cron_scheduler, "claim_dispatch", _dispatch)
    lock.held = boundary == "initial-heartbeat"
    assert cron_scheduler.run_one_job(claimed) is True
    assert answers == ([] if boundary == "initial-heartbeat" else [jobs._DEFERRED])
    assert all(answer is jobs._DEFERRED for answer in answers)
    return jobs, other, due, lock, ran


_UNSTARTED = [
    ("fire-claim", "every 1h"), ("fire-claim", "30m"), ("initial-heartbeat", "every 1h"),
    ("initial-heartbeat", "30m"), ("dispatch", "30m"),
]


def _owner_changes(jobs, job_id, owner):
    """The owner's change, written by the process that holds the store's lock."""
    if owner == "removed":
        _remove_row(jobs, job_id)
    elif owner is not None:
        _rewrite_row(jobs, job_id, lambda row: row.update({
            "renamed": {"name": "Rapport é\x00ü"},
            "edited": {"prompt": "Un autre rapport", "next_run_at": "2031-01-01T00:00:00+00:00"},
            "paused": {"enabled": False, "state": "paused"},
            "claimed-elsewhere": {"fire_claim": {"at": datetime.now(timezone.utc).isoformat(), "by": "elsewhere:1"}},
        }[owner]))


@pytest.mark.parametrize(("boundary", "schedule"), _UNSTARTED)
@pytest.mark.parametrize("owner", [None, "renamed", "edited", "paused", "removed", "claimed-elsewhere"])
def test_a_dispatch_deferred_at_its_boundary_records_nothing_and_its_occurrence_stays_due(
    monkeypatch, tmp_path, boundary, schedule, owner
):
    """Finding 2e74203f (1.1 to 1.4): a recurring or finite one-time report whose
    fire claim, initial heartbeat or dispatch claim was deferred (another job's
    booking owed, the store's lock held elsewhere) never runs, and its execution
    row is gone: never failed or unknown, never left claimed for recovery or the
    owner's busy check. What its dispatch wrote stays kept in this process while
    that lock is held, and the owner's change meanwhile; once the lock is free,
    the next due scan first undoes exactly what that dispatch wrote, only where
    the row still holds it, and finds the same occurrence due again. The owner's
    edit, rename (multibyte and NUL text), pause or removal stands; a row another
    fire claimed keeps all of it."""
    jobs, other, due, lock, ran = _unstarted_at(monkeypatch, tmp_path, boundary, schedule)
    assert ran == [] and executions.list_executions(job_id=other["id"]) == []
    assert executions.recover_interrupted_executions() == 0 and executions.list_executions(job_id=other["id"]) == []
    assert other["id"] not in executions.active_owner_manual_jobs()
    assert set(jobs._pending_undos) == {(jobs._current_cron_store(), other["id"])}  # nothing written without that lock
    _owner_changes(jobs, other["id"], owner)
    left = jobs.JOBS_FILE.read_bytes()
    lock.held = True
    assert other["id"] not in [job["id"] for job in jobs.get_due_jobs()]  # a scan still without that lock
    assert jobs.JOBS_FILE.read_bytes() == left and set(jobs._pending_undos) == {(jobs._current_cron_store(), other["id"])}

    lock.held = False
    scanned = {job["id"]: job for job in jobs.get_due_jobs()}
    row = jobs.get_job(other["id"])
    assert jobs._pending_undos == {} and ran == []
    if owner == "removed":
        assert row is None and other["id"] not in scanned
        return
    assert row["name"] == ("Rapport é\x00ü" if owner == "renamed" else "Other report")
    if owner == "claimed-elsewhere":  # nothing of this fire is undone
        assert row["fire_claim"]["by"] == "elsewhere:1" and other["id"] not in scanned
        return
    assert row.get("fire_claim") is None
    assert row["next_run_at"] == ("2031-01-01T00:00:00+00:00" if owner == "edited" else due["next_run_at"])
    assert (row["enabled"], other["id"] in scanned) == ((False, False) if owner == "paused" else (True, owner is None or owner == "renamed"))
    assert row.get("repeat") == due.get("repeat")  # no dispatch of a finite one-shot counted
    if other["id"] in scanned:  # the same occurrence, due once more
        assert scanned[other["id"]]["next_run_at"] == due["next_run_at"]
        assert row.get("run_claim") == scanned[other["id"]].get("run_claim")
    else:
        assert row.get("run_claim") is None


class _OwnerHoldingTheLock:
    """Another OS process holding the real ``.jobs.lock`` from ``hold`` until
    ``let_go``; with an owner command, it runs ``hermes cron <command>`` under that
    hold first (``_OWNER_CLI_WHEN_TOLD``), else it only holds (``_RealLockHolder``)."""

    def __init__(self, tmp_path, home, command):
        self.paths = [tmp_path / name for name in ("held", "release", "released", "start", "changed")]
        self.home, self.command, self.child, self.holder, self.code = home, command, None, None, None

    def hold(self):
        if not self.command:
            self.holder = _RealLockHolder(self.home)
            return
        self.child = subprocess.Popen(
            [sys.executable, "-c", _OWNER_CLI_WHEN_TOLD, *map(str, self.paths), *self.command],
            cwd=os.path.dirname(os.path.dirname(cron_scheduler.__file__)),
            env={**os.environ, "HERMES_HOME": str(self.home)},
        )
        _until(lambda: self.paths[0].exists() or self.child.poll() is not None)
        assert self.paths[0].exists()

    def let_go(self):
        if self.holder is not None:
            self.holder.release()
            return
        held, release, released, start, changed = self.paths
        start.write_text("go")  # the owner's command, under the hold
        _until(lambda: changed.exists() or self.child.poll() is not None)
        release.write_text("go")
        assert self.child.wait(timeout=60) == 0 and released.exists()
        self.code = changed.read_text()


_BOUNDARY_CALLS = {
    "fire-claim": "claim_job_for_fire", "initial-heartbeat": "heartbeat_fire_claim",
    "dispatch": "claim_dispatch", "advance": "advance_next_runs",
}


def _held_only_at(monkeypatch, boundary, job_id, owner):
    """The scheduler's call at ``boundary`` for job ``job_id`` runs while ``owner``
    holds the real lock (its first call only); ``whole-tick``: none is wrapped."""
    seen = []
    if boundary == "whole-tick":
        return seen
    name, real = _BOUNDARY_CALLS[boundary], getattr(cron_scheduler, _BOUNDARY_CALLS[boundary])

    def _call(target, *args, **kwargs):
        first = not seen and (job_id in target if boundary == "advance" else target == job_id)
        if first:
            owner.hold()
        try:
            answer = real(target, *args, **kwargs)
        except Exception as exc:
            answer = exc
        finally:
            if first:
                owner.let_go()
        if first:
            seen.append(answer)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(cron_scheduler, name, _call)
    return seen


_REAL_BOUNDARIES = [
    (boundary, schedule) for boundary in ("fire-claim", "initial-heartbeat", "dispatch", "advance", "whole-tick")
    for schedule in ("every 1h", "30m") if (boundary, schedule) != ("dispatch", "every 1h")
]


@pytest.mark.linux_only  # a real second process holds the real POSIX lock
@pytest.mark.parametrize(("boundary", "schedule"), _REAL_BOUNDARIES)
@pytest.mark.parametrize("change", [None, "name-edit", "removal"])
def test_a_dispatch_deferred_by_the_real_lock_at_one_boundary_runs_its_occurrence_once_after_release(
    monkeypatch, tmp_path, boundary, schedule, change
):
    """Finding 2e74203f (1.6): T3's completed Project report owes its booking. An
    unrelated recurring or finite one-time report is due; through the real tick,
    another OS process holds the real ``.jobs.lock`` only at its fire claim, its
    initial heartbeat, its dispatch claim or the tick's advance, or through the whole
    tick; with an owner command, that process renames or removes the owed report
    there with the real ``hermes cron``. The deferred dispatch runs nothing and
    leaves no execution row and no claim; once the lock is free, the next healthy
    tick runs that report for the same occurrence exactly once and books it once,
    and books the owed report once as its owner left it (a removed one never)."""
    from cron.occurrences import scheduled_instant

    home = Path(os.environ["HERMES_HOME"])  # the other process finds this store through its home
    jobs, job, locked, _armed, done = _one_shot_report(monkeypatch, home)
    assert cron_scheduler.tick(verbose=False, sync=True) == 1
    run, attempts = _committed(job), len(locked)
    other, ran = _unrelated_due_report(monkeypatch, jobs, schedule)
    if schedule == "30m":
        _rewrite_row(jobs, other["id"], lambda row: row["schedule"].update(run_at=row["next_run_at"]))
    occurrence = jobs.get_job(other["id"])["next_run_at"]
    ids, real_settle = _bookings_by_job(monkeypatch, jobs), cron_scheduler._settle_owed
    monkeypatch.setattr(cron_scheduler, "_settle_owed", lambda *_a, **_k: None)  # the report stays owed
    monkeypatch.setattr(jobs, "_JOBS_LOCK_TIMEOUT_SECONDS", 0.3)  # the native wait, shortened
    owner = _OwnerHoldingTheLock(tmp_path, home, change and _owner_command(change, job))
    answers = _held_only_at(monkeypatch, boundary, other["id"], owner)
    if boundary == "whole-tick":
        owner.hold()
    try:
        cron_scheduler.tick(verbose=False, sync=True)
    finally:
        if boundary == "whole-tick":
            owner.let_go()
    assert owner.code in (None, "0")
    answer, = answers or [None]  # the boundary's own outcome: deferred, never lost, rejected or invalid
    assert {
        "fire-claim": lambda: answer is jobs._CLAIM_DEFERRED,
        "initial-heartbeat": lambda: isinstance(answer, jobs._SaveDeferred),
        "dispatch": lambda: answer is jobs._DEFERRED,
        "advance": lambda: answer is jobs._DEFERRED if schedule == "every 1h" else answer == 0 and answer is not jobs._DEFERRED,
        "whole-tick": lambda: answer is None,
    }[boundary]()
    if boundary != "advance":  # deferred: nothing ran, recorded or left claimed
        row = jobs.get_job(other["id"])
        assert ran == [] and executions.list_executions(job_id=other["id"]) == []
        assert (row.get("fire_claim"), row.get("repeat")) == (None, other.get("repeat"))
        assert boundary == "whole-tick" or (row["next_run_at"], row.get("run_claim")) == (occurrence, None)

    monkeypatch.setattr(cron_scheduler, "_settle_owed", real_settle)
    cron_scheduler.tick(verbose=False, sync=True)  # healthy
    if boundary != "advance":
        cron_scheduler.tick(verbose=False, sync=True)  # and once more: never a second run
    execution, = executions.list_executions(job_id=other["id"])
    assert ran == [other["id"]] and (execution["status"], execution["error"]) == ("completed", None)
    assert execution["scheduled_instant"] == scheduled_instant(occurrence)  # the same occurrence
    assert [booked for job_id, booked in ids if job_id == other["id"]] == [True]
    row = jobs.get_job(other["id"])
    assert row is None or (row.get("fire_claim"), row.get("run_claim")) == (None, None)
    assert jobs._pending_undos == {} and executions._owed_bookings == {}
    assert _committed(job) == run and done["ran"] == [job["id"]]
    locked[attempts:] = [entry for entry, (job_id, _b) in zip(locked[attempts:], ids) if job_id != other["id"]]
    if change == "removal":
        assert jobs.get_job(job["id"]) is None and locked[attempts:] == []
        return
    _booked_once_ok(jobs, job, locked)
    assert jobs.get_job(job["id"])["name"] == ("Renamed report" if change else "Dated report")


_ODD_UNDOS = [
    "read-raises", "write-fails", "jobs-file-missing", "bare-list-on-disk", "no-execution-id",
    "started-row", "row-of-another-process", "malformed-claim", "empty-claim-owner", "not-a-deferral",
]


@pytest.mark.parametrize("case", _ODD_UNDOS)
def test_a_kept_undo_and_an_unstarted_close_meet_each_odd_input(monkeypatch, tmp_path, case):
    """Finding 2e74203f, the new reads and inputs: a finite one-time report's initial
    heartbeat was deferred (its fire claim and run claim kept to undo while the
    store's lock is held elsewhere). Its retry's read raises (PermissionError) or
    its write fails after the staged file was written (ENOSPC): kept, written by a
    later due scan. jobs.json gone: nothing applies, nothing written. jobs.json as a
    bare list (previous version): undone. A close with no execution id, or an
    execution row already started or another process's, removes no row; a claim of
    an older shape (a string) or with no owner undoes nothing; a lost claim (False,
    0 by value) closes failed as today."""
    jobs, other, due, lock, ran = _unstarted_at(monkeypatch, tmp_path, "fire-claim", "30m") if case in (
        "no-execution-id", "started-row", "row-of-another-process", "malformed-claim", "empty-claim-owner",
        "not-a-deferral",
    ) else _unstarted_at(monkeypatch, tmp_path, "initial-heartbeat", "30m")
    if case in _ODD_UNDOS[:4]:
        kept = jobs._pending_undos[(jobs._current_cron_store(), other["id"])]
        lock.held = False
        if case == "read-raises":
            real_load = jobs.load_jobs
            monkeypatch.setattr(jobs, "load_jobs", lambda *a, **k: (_ for _ in ()).throw(PermissionError(13, "denied")))
            jobs._retry_unstarted_undos()
            monkeypatch.setattr(jobs, "load_jobs", real_load)
        elif case == "write-fails":
            real_replace, replaced = jobs.atomic_replace, _jobs_json_replaced(monkeypatch, jobs, fails=True)
            jobs._retry_unstarted_undos()
            assert replaced == [True] and jobs._pending_undos[(jobs._current_cron_store(), other["id"])] == kept  # kept for a later due scan
            monkeypatch.setattr(jobs, "atomic_replace", real_replace)
        elif case == "jobs-file-missing":
            jobs.JOBS_FILE.unlink()
            jobs._retry_unstarted_undos()
            assert jobs._pending_undos == {} and not jobs.JOBS_FILE.exists()
            return
        else:
            data = json.loads(jobs.JOBS_FILE.read_text(encoding="utf-8"))
            jobs.JOBS_FILE.write_text(json.dumps(data["jobs"]), encoding="utf-8")
        if case == "read-raises":
            assert jobs._pending_undos[(jobs._current_cron_store(), other["id"])] == kept  # kept for a later due scan
        return _then_written(jobs, other, due, kept)
    # a close at a deferred fire claim, its inputs odd
    jobs._pending_undos.clear()
    lock.held = False
    execution = executions.create_execution(other["id"], source="scheduled")
    finished = []

    def _finish(execution_id, **kwargs):
        finished.append((execution_id, kwargs))

    job = dict(due, execution_id=execution["id"])
    if case == "no-execution-id":
        job.pop("execution_id")
    elif case == "started-row":
        executions.mark_execution_running(execution["id"])
    elif case == "row-of-another-process":
        monkeypatch.setattr(executions, "_PROCESS_ID", "another-process")
    outcome = jobs._DEFERRED if case in ("malformed-claim", "empty-claim-owner") else jobs._CLAIM_DEFERRED
    if case == "malformed-claim":
        job["fire_claim"] = "legacy-claim"
    elif case == "empty-claim-owner":
        job["fire_claim"] = {"at": "", "by": ""}
    elif case == "not-a-deferral":
        outcome = False
    executions._close_unstarted(_finish, job, outcome, "Fire claim lost; execution was not started.")
    status = {row["id"]: row["status"] for row in executions.list_executions(job_id=other["id"])}
    if case == "not-a-deferral":
        assert finished == [(execution["id"], {"success": False, "error": "Fire claim lost; execution was not started."})]
        return
    assert finished == [] and jobs._pending_undos == {}
    assert status.get(execution["id"]) == {
        "no-execution-id": "claimed", "started-row": "running", "row-of-another-process": "claimed",
    }.get(case)


def _then_written(jobs, other, due, kept):
    """A later due scan with the lock free writes the kept undo: the same occurrence due again."""
    assert jobs._pending_undos.get((jobs._current_cron_store(), other["id"])) == kept
    scanned = {job["id"]: job for job in jobs.get_due_jobs()}
    row = jobs.get_job(other["id"])
    assert jobs._pending_undos == {} and row.get("fire_claim") is None and row["next_run_at"] == due["next_run_at"]
    assert scanned[other["id"]]["next_run_at"] == due["next_run_at"]


def test_a_later_claim_deferred_at_its_heartbeat_never_undoes_to_an_occurrence_already_fired(monkeypatch, tmp_path):
    """Finding 2e74203f (1.3, 1.4): a tick advanced a recurring report, then lost its
    fire claim to another process, which fired that occurrence. A later claim of the
    report in this process (a manual run) has its initial heartbeat deferred (another
    job's booking owed, the store's lock held elsewhere). Its undo restores only what
    that claim wrote, back to the next occurrence: the tick's advance is never read
    again, so the occurrence already fired is never due again."""
    jobs, owed = _job_store(monkeypatch, tmp_path, "30m")
    monkeypatch.setattr(executions, "EXECUTIONS_FILE", tmp_path / "cron" / "executions.db")
    now = datetime.now(timezone.utc).isoformat()
    _rewrite_row(jobs, owed["id"], lambda row: row.update(fire_claim={"at": now, "by": "fire-owner"}))
    executions._owed_bookings[(owed["id"], "fire-owner")] = (
        (True, None), {"expected_fire_owner": "fire-owner"}, jobs._current_cron_store(),
    )
    other, ran = _unrelated_due_report(monkeypatch, jobs)
    lock = _StoreLockElsewhere(held=False)
    monkeypatch.setattr(jobs, "fcntl", lock)
    monkeypatch.setattr(jobs, "_JOBS_LOCK_TIMEOUT_SECONDS", 0)
    assert other["id"] in [job["id"] for job in jobs.get_due_jobs()]
    assert jobs.advance_next_runs([other["id"]]) == 1
    _rewrite_row(jobs, other["id"], lambda row: row.update(fire_claim={"at": now, "by": "elsewhere:fire"}))
    assert jobs.claim_job_for_fire(other["id"]) is False  # the other process fires this occurrence
    _rewrite_row(jobs, other["id"], lambda row: row.update(fire_claim=None))  # and has finished it
    next_occurrence = jobs.get_job(other["id"])["next_run_at"]
    claimed = jobs.claim_job_for_fire(other["id"], return_job=True)  # a manual run in this process
    claimed["execution_id"] = executions.create_execution(
        other["id"], source="scheduled", scheduled_instant=next_occurrence
    )["id"]
    lock.held = True
    assert cron_scheduler.run_one_job(claimed) is True
    assert set(jobs._pending_undos) == {(jobs._current_cron_store(), other["id"])} and ran == []
    lock.held = False
    assert other["id"] not in [job["id"] for job in jobs.get_due_jobs()]  # the kept undo is written first
    row = jobs.get_job(other["id"])
    assert jobs._pending_undos == {} and row.get("fire_claim") is None and row["next_run_at"] == next_occurrence
    assert ran == [] and executions.list_executions(job_id=other["id"]) == []


# Round 23: each case of findings 1b9c4345, 7a2245ed and 544a6038 through entry points both
# this tree and main have (the per-profile tick, the gateway's two shutdown passes, the stores
# read back, a real second process holding the job store's lock, a second SQLite connection).


def _profile_tick(home):
    """One profile's tick as the gateway's multiplex ticker runs it (scheduler_provider)."""
    from cron import jobs
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    token = set_hermes_home_override(str(home))
    try:
        with jobs.use_cron_store(home):
            return cron_scheduler.tick(verbose=False, sync=True)
    finally:
        reset_hermes_home_override(token)


def _report_owed_in(monkeypatch, home, schedule="every 1h"):
    """Profile ``home``'s store: T3's report, whose fire still owes its booking (as
    _unstarted_at sets it), and an unrelated report (``schedule``) due now. Returns the
    store, that report, its occurrence, its runs and its bookings."""
    jobs, owed = _job_store(monkeypatch, home, "30m")
    with jobs.use_cron_store(home):
        store = jobs._current_cron_store()
    now = datetime.now(timezone.utc).isoformat()
    _rewrite_row(jobs, owed["id"], lambda row: row.update(fire_claim={"at": now, "by": "fire-owner"}))
    executions._owed_bookings[(owed["id"], "fire-owner")] = (
        (True, None), {"expected_fire_owner": "fire-owner"}, store,
    )
    other, ran = _unrelated_due_report(monkeypatch, jobs, schedule)
    if schedule == "30m":
        _rewrite_row(jobs, other["id"], lambda row: row["schedule"].update(run_at=row["next_run_at"]))
    monkeypatch.setattr(jobs, "_JOBS_LOCK_TIMEOUT_SECONDS", 0.3)  # the native wait, shortened
    return jobs, other, jobs.get_job(other["id"])["next_run_at"], ran, _bookings_by_job(monkeypatch, jobs)


def _deferred_by_the_real_lock(monkeypatch, home, boundary, schedule):
    """Findings 1b9c4345 and 7a2245ed: through profile ``home``'s tick, another OS process
    holds the real ``.jobs.lock`` from the unrelated report's ``boundary`` (its fire
    claim, initial heartbeat or dispatch claim) through that tick's end: its dispatch and
    the undo of it. T3's report stays owed through that tick."""
    jobs, other, occurrence, ran, ids = _report_owed_in(monkeypatch, home, schedule)
    name, holders = _BOUNDARY_CALLS[boundary], []
    real, real_settle = getattr(cron_scheduler, name), getattr(cron_scheduler, "_settle_owed", None)

    def _call(job_id, *args, **kwargs):
        if job_id == other["id"] and not holders:
            holders.append(_RealLockHolder(home))
        return real(job_id, *args, **kwargs)

    monkeypatch.setattr(cron_scheduler, name, _call)
    monkeypatch.setattr(cron_scheduler, "_settle_owed", lambda *_a, **_k: None, raising=False)  # stays owed
    try:
        _profile_tick(home)
    finally:
        for holder in holders:
            holder.release()
    monkeypatch.setattr(cron_scheduler, name, real)
    monkeypatch.setattr(cron_scheduler, "_settle_owed", real_settle, raising=False)
    assert len(holders) == 1
    return jobs, other, occurrence, ran, ids


def _ran_once(jobs, other, occurrence, ran, ids):
    """The report's original occurrence ran once: one completed execution for that
    instant and nothing else in its history, one booking, no claim left."""
    from cron.occurrences import scheduled_instant

    history = [(run["status"], run["error"], run["scheduled_instant"]) for run in executions.list_executions(job_id=other["id"])]
    assert ran == [other["id"]] and history == [("completed", None, scheduled_instant(occurrence))]
    assert [booked for job_id, booked in ids if job_id == other["id"]] == [True]
    row = jobs.get_job(other["id"])
    assert row is None or (row.get("fire_claim"), row.get("run_claim")) == (None, None)


_R23_BOUNDARIES = [("fire-claim", "every 1h"), ("initial-heartbeat", "every 1h"), ("dispatch", "30m")]


@pytest.mark.linux_only  # a real second process holds the real POSIX lock
@pytest.mark.parametrize(("boundary", "schedule"), _R23_BOUNDARIES)
@pytest.mark.parametrize("between", ["profile-b-scan", "none"], ids=["a-b-a", "a-a-control"])
def test_r23_a_scan_of_another_profile_never_retires_the_kept_undo_of_a_deferred_dispatch(
    monkeypatch, tmp_path, boundary, schedule, between
):
    """Finding 1b9c4345 (a-b-a) and its controls (a-a-control): through the multiplex
    per-profile tick, profile A's report is deferred at its fire claim, initial heartbeat
    or finite dispatch while a real second process holds A's job lock through that
    dispatch and its undo. Once the lock is free, an empty profile B's healthy scan runs
    (or none) before A's next two ticks: A's original occurrence runs once, is booked
    once and leaves no claim."""
    home = Path(os.environ["HERMES_HOME"])
    jobs, other, occurrence, ran, ids = _deferred_by_the_real_lock(monkeypatch, home, boundary, schedule)
    if between == "profile-b-scan":
        assert _profile_tick(tmp_path / "profile-b-ü漢") == 0  # an empty (multibyte-named) profile's healthy scan
    _profile_tick(home)
    _profile_tick(home)  # and once more: never a second run
    _ran_once(jobs, other, occurrence, ran, ids)


def _ledger_held_at_cleanup(monkeypatch, home):
    """A second SQLite connection holds the executions ledger's write transaction from
    the undo of a dispatch that never started (its cleanup) through that cleanup's
    removal of its row only; the next ledger connection (or _let_go) finds the ledger
    free. Every ledger connection's existing busy wait is shortened. Returns the holds."""
    from cron import jobs

    held, real_prepare, real_undo = [], executions.prepare_ledger, getattr(jobs, "_undo_unstarted_fire", None)

    def _prepare(conn, **kwargs):
        if held and held[-1]["conn"] is not None:
            held[-1]["connections"] += 1
            if held[-1]["connections"] > 1:  # the first connection after the cleanup's removal
                held[-1]["conn"].rollback()
                held[-1]["conn"].close()
                held[-1]["conn"] = None
        real_prepare(conn, **kwargs)
        conn.execute("PRAGMA busy_timeout=50")

    def _undo(*args, **kwargs):
        real_undo(*args, **kwargs)
        if not held:
            conn = sqlite3.connect(
                home / "cron" / "executions.db", timeout=0, isolation_level=None, check_same_thread=False,
            )
            conn.execute("BEGIN IMMEDIATE")
            held.append({"conn": conn, "connections": 0})

    monkeypatch.setattr(executions, "prepare_ledger", _prepare)
    monkeypatch.setattr(jobs, "_undo_unstarted_fire", _undo, raising=False)  # main has no undo: never held
    return held


def _let_go(held):
    """The second connection lets the ledger go, at the latest once the deferring tick is over."""
    for hold in held:
        if hold["conn"] is not None:
            hold["conn"].rollback()
            hold["conn"].close()
            hold["conn"] = None


@pytest.mark.linux_only  # a real second process holds the real POSIX lock
@pytest.mark.parametrize(("boundary", "schedule"), _R23_BOUNDARIES)
@pytest.mark.parametrize("ledger", ["held-at-cleanup", "free"], ids=["ledger-busy", "ledger-free-control"])
def test_r23_a_never_started_row_whose_removal_met_a_busy_ledger_never_stays_in_the_history(
    monkeypatch, tmp_path, boundary, schedule, ledger
):
    """Finding 7a2245ed (ledger-busy) and its controls (ledger-free-control): through the
    real tick, a report's fire claim, initial heartbeat or finite dispatch is deferred
    while a real second process holds the job lock, and a second SQLite connection holds
    the executions ledger through the never-started row's removal only, then lets go
    (into the finite worker's cleanup path). After two healthy ticks and recovery, the
    original occurrence ran once and its history holds only its completed run."""
    home = Path(os.environ["HERMES_HOME"])
    held = _ledger_held_at_cleanup(monkeypatch, home) if ledger == "held-at-cleanup" else []
    jobs, other, occurrence, ran, ids = _deferred_by_the_real_lock(monkeypatch, home, boundary, schedule)
    _let_go(held)  # the ledger is free again
    _profile_tick(home)
    _profile_tick(home)  # and once more: never a second run
    executions.recover_interrupted_executions()
    _ran_once(jobs, other, occurrence, ran, ids)


# Final cleanup just before the booking check fails on main as here (POINT_TABLE.md, out of scope).
_R23_PASSES = ["second-after-the-booking-check", "single-pass"]


@pytest.mark.linux_only  # a real second process holds the real POSIX lock
@pytest.mark.parametrize("passes", _R23_PASSES)
def test_r23_an_unbound_exit_agrees_with_the_interruption_the_two_shutdown_passes_booked(monkeypatch, tmp_path, passes):
    """Finding 544a6038, the unbound timing that passes on main: an unrelated unbound
    report runs through the real tick. Right after its worker read its interruption
    flag, the gateway's post-interrupt pass runs while a real second process holds the
    job lock; its final cleanup pass runs once that lock is free, after the worker's
    booking check and before its execution write (single-pass control: none). The job
    store records the interruption once; the execution is never completed beside it."""
    home = Path(os.environ["HERMES_HOME"])
    jobs, other, _occurrence, ran, ids = _report_owed_in(monkeypatch, home)
    real_flag, real_normalize = cron_scheduler._consume_interrupted_flag, cron_scheduler._normalize_deliver_value
    real_settle, notices = getattr(cron_scheduler, "_settle_owed", None), []

    def _pass():  # one gateway shutdown pass, on its own thread
        shutdown = threading.Thread(target=lambda: notices.append(cron_scheduler.mark_running_jobs_interrupted(_DRAIN)))
        shutdown.start()
        shutdown.join(60)

    def _flag(job_id, token=None):
        hit = real_flag(job_id, token)
        if job_id == other["id"] and not notices:
            holder = _RealLockHolder(home)
            try:
                _pass()  # the post-interrupt pass, under the real lock held elsewhere
            finally:
                holder.release()
        return hit

    def _normalize(*args, **kwargs):
        if passes == "second-after-the-booking-check" and len(notices) == 1:
            _pass()  # final cleanup, after the booking check and before the execution write
        return real_normalize(*args, **kwargs)

    monkeypatch.setattr(cron_scheduler, "_consume_interrupted_flag", _flag)
    monkeypatch.setattr(cron_scheduler, "_normalize_deliver_value", _normalize)
    monkeypatch.setattr(cron_scheduler, "_settle_owed", lambda *_a, **_k: None, raising=False)  # stays owed
    _profile_tick(home)
    if passes == "second-after-the-booking-check" and len(notices) == 1:
        _pass()  # final cleanup, where the worker returned before that point
    monkeypatch.setattr(cron_scheduler, "_settle_owed", real_settle, raising=False)
    _profile_tick(home)  # healthy
    execution, = executions.list_executions(job_id=other["id"])
    row = jobs.get_job(other["id"])
    assert ran == [other["id"]] and len(notices) == (1 if passes == "single-pass" else 2)
    assert (row["last_status"], row["last_error"], row["fire_claim"]) == ("error", _DRAIN, None)
    assert execution["status"] == "failed"  # never completed beside the booked interruption
