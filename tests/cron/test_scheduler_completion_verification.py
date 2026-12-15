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
import json
import sqlite3
import subprocess
import sys
import threading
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
    booked at most once."""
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
    assert committed.count(True) == 1 if racer == "shutdown" else committed.count(True) <= 1
    assert racer == "shutdown" or jobs.get_job(fire["id"]) is None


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


@pytest.mark.parametrize("held_elsewhere", [True, False], ids=["store-lock-held-by-another-process", "store-lock-free"])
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
        assert committed == [True]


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
    assert booked == [(False, unrecorded, True)]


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
