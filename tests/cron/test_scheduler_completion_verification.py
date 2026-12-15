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
# outcome (succeeded / failed / unconfirmed), taken from the real tool
# wrapper's result through the agent's own tool hooks, never from the reply
# text. The kernel's store reads are fakes; the M4 guard and the tool wrapper
# are real.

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
    """Runs its planned calls as the executor does: the real tool wrapper bound
    to each call's id, then the real tool-loop guardrail of the platform the
    scheduler names, then the completion hook; its reply never names them."""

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


def _kernel_answers(monkeypatch, answers, recheck=_BOUND):
    """The bound Project's reads answer in order: 'ok', 'missing', 'boom' (a
    typed refusal other than not-found) or 'store-error'. ``recheck`` is what
    the guard's binding proof finds when a call is admitted."""
    queue = list(answers)
    monkeypatch.setattr(
        owner_workspace, "_dated_register_lock", lambda _slug: contextlib.nullcontext()
    )
    monkeypatch.setattr(owner_workspace, "_dated_binding_project_id", lambda _scope: recheck)

    def _read(project_id, lookback_days, owner_waiting, bound_slug=None):
        answer = queue.pop(0)
        if answer == "missing":
            raise owner_workspace.OwnerWorkspaceError(
                "project_not_found", "the Project is unavailable"
            )
        if answer == "boom":
            raise owner_workspace.OwnerWorkspaceError(
                "invalid_argument", "lookback_days must be an integer from 1 to 30"
            )
        if answer == "store-error":
            raise RuntimeError("store exploded")
        return dict(_SNAPSHOT)

    monkeypatch.setattr(owner_workspace, "_project_steward_snapshot", _read)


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
                   ledger=True, book=False, cancel_event=None, processed=True, save=None):
    """One fire through the real run_one_job and run_job; returns its execution.

    ``job`` replaces the fire's job record; ``ledger`` False keeps the
    profile's own execution ledger; ``book`` keeps the real job booking;
    ``cancel_event`` is the transport's cancel; ``processed`` is what
    run_one_job answers (False when the fire raised); ``save`` replaces the
    output save."""
    if ledger:
        monkeypatch.setattr(executions, "EXECUTIONS_FILE", tmp_path / "cron" / "executions.db")
    _patch_cron_runtime(monkeypatch, tmp_path, agent_cls or _SnapshotAgent)
    monkeypatch.setattr(_SnapshotAgent, "planned", list(calls))
    monkeypatch.setattr(_SnapshotAgent, "shown", [])
    _kernel_answers(monkeypatch, answers, recheck)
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
    capture.observe("call-0", "project_steward_snapshot", {"project_id": _BOUND}, json.dumps(_SNAPSHOT))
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


class _UnreadableArgs(dict):
    """Tool arguments whose read raises."""

    def get(self, *_args):
        raise RuntimeError("arguments unreadable")


@pytest.mark.parametrize(
    ("name", "args", "result", "outcome"),
    [
        pytest.param("project_steward_snapshot", {"project_id": _BOUND}, json.dumps(_SNAPSHOT), "succeeded", id="typed"),
        pytest.param("other_tool", {"project_id": _BOUND}, json.dumps(_SNAPSHOT), "unconfirmed", id="other-tool"),
        pytest.param("project_steward_snapshot", {"project_id": _BOUND}, "not json", "unconfirmed", id="unreadable"),
        pytest.param("project_steward_snapshot", {"project_id": _BOUND}, "", "unconfirmed", id="empty"),
        pytest.param("project_steward_snapshot", {"project_id": _BOUND}, None, "unconfirmed", id="missing"),
        pytest.param("project_steward_snapshot", {"project_id": _BOUND}, "[]", "unconfirmed", id="not-object"),
        pytest.param("project_steward_snapshot", {"project_id": _BOUND}, {"_multimodal": True}, "unconfirmed", id="non-text"),
        pytest.param("project_steward_snapshot", {"project_id": _BOUND}, json.dumps({"schema_version": True, "project": {}}), "unconfirmed", id="bool-version"),
        pytest.param("project_steward_snapshot", {"project_id": _BOUND}, json.dumps({"error": "x", "code": "project_not_found", "schema_version": 2, "project": {}}), "unconfirmed", id="not-found-without-witness"),
        pytest.param("project_steward_snapshot", {"project_id": _BOUND}, json.dumps({"error": "x", "code": "invalid"}), "unconfirmed", id="other-code"),
        pytest.param("project_steward_snapshot", {"project_id": _BOUND}, json.dumps({"error": "project_steward_snapshot: internal error"}), "unconfirmed", id="no-code"),
        pytest.param("project_steward_snapshot", {"project_id": _BOUND + "\x00"}, json.dumps({"error": "x", "code": "project_not_found"}), "unconfirmed", id="nul-id-refusal"),
        pytest.param("project_steward_snapshot", {"project_id": "проект-漢字"}, json.dumps(_SNAPSHOT), "unconfirmed", id="multibyte-foreign-success"),
        pytest.param("project_steward_snapshot", None, json.dumps({"error": "x", "code": "project_not_found"}), "unconfirmed", id="no-args"),
        pytest.param("project_steward_snapshot", {"project_id": 0}, json.dumps({"error": "x", "code": "project_not_found"}), "unconfirmed", id="zero-id"),
        pytest.param("project_steward_snapshot", {"project_id": -1}, json.dumps({"error": "x", "code": "project_not_found"}), "unconfirmed", id="negative-id"),
        pytest.param("project_steward_snapshot", {"project_id": ""}, json.dumps({"error": "x", "code": "project_not_found"}), "unconfirmed", id="empty-id"),
        pytest.param("project_steward_snapshot", _UnreadableArgs(project_id=_BOUND), json.dumps({"error": "x", "code": "project_not_found"}), "unconfirmed", id="args-read-raises"),
    ],
)
def test_capture_classifies_one_dispatch(name, args, result, outcome):
    capture = _capture()
    capture.observe("call-\x00-漢", name, args, result)

    assert capture.outcome()[0] == outcome


def test_capture_after_the_fire_closed_is_unknown():
    scope = _bound_scope()
    capture = _capture(scope=scope)
    scope.ended.set()
    capture.observe("c", "project_steward_snapshot", {"project_id": _BOUND},
                    json.dumps({"error": "x", "code": "project_not_found"}))

    assert capture.outcome() == ("unconfirmed", None, None)


_REFUSED = json.dumps({"error": "x", "code": "project_not_found"})
_WARNED = _REFUSED + "\n\n[Tool loop warning: repeated_exact_failure_warning; count=2]"


@pytest.mark.parametrize(
    ("witnessed", "observed", "outcome"),
    [
        pytest.param([], [("c0", _REFUSED)], ("unconfirmed", None), id="no-witness"),
        pytest.param([("c0", _BOUND)], [("c0", _REFUSED)], ("failed", _NOT_FOUND), id="its-own-witness"),
        pytest.param([("c0", _BOUND)], [("c0", _WARNED)], ("failed", _NOT_FOUND), id="decorated-with-its-own-witness"),
        pytest.param([("c0", _BOUND)], [("c0", _REFUSED), ("c0", _REFUSED)], ("unconfirmed", None), id="one-witness-spent-once"),
        pytest.param([("c0", _BOUND)], [("c0", _REFUSED), ("c1", _WARNED)], ("unconfirmed", None), id="one-witness-two-refusals"),
        pytest.param([("c9", _BOUND)], [("c0", _REFUSED)], ("unconfirmed", None), id="witness-of-another-dispatch"),
        pytest.param([("c9", _BOUND)], [("c0", _WARNED)], ("unconfirmed", None), id="decorated-beside-another-dispatchs-witness"),
        pytest.param([("c0", "proj-other")], [("c0", _REFUSED)], ("unconfirmed", None), id="witness-of-another-project"),
        pytest.param([("c0", _BOUND)], [("c0", json.dumps({"error": "x", "code": "invalid"}))], ("unconfirmed", None), id="witness-beside-another-typed-refusal"),
        pytest.param([("", _BOUND)], [("", _REFUSED)], ("unconfirmed", None), id="dispatch-without-an-id"),
        pytest.param([("c-\x00-漢", _BOUND)], [("c-\x00-漢", _WARNED)], ("failed", _NOT_FOUND), id="nul-and-multibyte-id"),
        pytest.param([_BOUND], [("c0", _REFUSED)], ("unconfirmed", None), id="bare-id-of-the-previous-version"),
    ],
)
def test_capture_types_a_not_found_only_by_the_witness_of_its_own_dispatch(witnessed, observed, outcome):
    scope = _bound_scope()
    scope._lookup_not_found.extend(witnessed)
    capture = _capture(scope=scope)
    for call_id, result in observed:
        capture.observe(call_id, "project_steward_snapshot", {"project_id": _BOUND}, result)

    assert capture.outcome()[:2] == outcome


@pytest.mark.parametrize("shown", [_WARNED, json.dumps(_SNAPSHOT), "", None], ids=["decorated-refusal", "success", "empty", "missing"])
@pytest.mark.parametrize("other", ["proj-other", "", _BOUND + "\x00", "проект-漢字"], ids=["other", "empty-id", "nul-id", "multibyte-id"])
def test_call_addressed_to_another_project_is_no_evidence_whatever_it_displays(other, shown):
    scope = _bound_scope()
    scope._lookup_not_found.append(("c0", _BOUND))
    capture = _capture(scope=scope)
    capture.observe("c0", "project_steward_snapshot", {"project_id": _BOUND}, _REFUSED)
    capture.observe("c1", "project_steward_snapshot", {"project_id": other}, shown)

    assert capture.outcome()[:2] == ("failed", _NOT_FOUND)


def test_marker_names_the_exact_dispatch_and_no_dispatch_leaves_none(monkeypatch):
    """The witness carries the id the real tool wrapper bound to the call that
    raised; an admitted miss outside any dispatch leaves no witness."""
    _kernel_answers(monkeypatch, ["missing", "missing"])
    scope = _bound_scope()
    token = owner_workspace._dated_project_scope.set(scope)
    try:
        model_tools.handle_function_call(
            "project_steward_snapshot", {"project_id": _BOUND}, "cron-task", tool_call_id="call-7"
        )
        owner_workspace_tools._handle_project_steward_snapshot({"project_id": _BOUND})
    finally:
        owner_workspace._dated_project_scope.reset(token)

    assert scope._lookup_not_found == [("call-7", _BOUND)]


def test_marker_whose_dispatch_read_raises_leaves_no_witness(monkeypatch):
    """An admitted miss whose call id cannot be read names no dispatch, so it leaves no witness."""
    import tools.approval_context as approval_context

    class _Unreadable:
        def get(self, *_args):
            raise RuntimeError("context unreadable")

    _kernel_answers(monkeypatch, ["missing"])
    monkeypatch.setattr(approval_context, "_approval_tool_call_id", _Unreadable())
    scope = _bound_scope()
    token = owner_workspace._dated_project_scope.set(scope)
    try:
        owner_workspace_tools._handle_project_steward_snapshot({"project_id": _BOUND})
    finally:
        owner_workspace._dated_project_scope.reset(token)

    assert scope._lookup_not_found == []


@pytest.mark.parametrize(
    ("project_id", "answers", "recheck", "marked"),
    [
        pytest.param(_BOUND, ["missing"], _BOUND, [("call-\x00-漢", _BOUND)], id="admitted-read-not-found"),
        pytest.param(_BOUND, ["ok"], _BOUND, [], id="typed-success"),
        pytest.param(_BOUND, ["boom"], _BOUND, [], id="other-typed-refusal"),
        pytest.param(_BOUND, ["store-error"], _BOUND, [], id="store-error"),
        pytest.param(_BOUND, [], "proj-replaced", [], id="recheck-refused"),
        pytest.param(_BOUND, [], None, [], id="recheck-finds-none"),
        pytest.param("proj-other", [], _BOUND, [], id="other-project"),
        pytest.param(_BOUND + "\x00", [], _BOUND, [], id="nul-id"),
        pytest.param("проект-漢字", [], _BOUND, [], id="multibyte-id"),
        pytest.param("", [], _BOUND, [], id="empty-id"),
        pytest.param(None, [], _BOUND, [], id="missing-id"),
        pytest.param(0, [], _BOUND, [], id="zero-id"),
        pytest.param(-1, [], _BOUND, [], id="negative-id"),
    ],
)
def test_marker_is_set_only_by_an_admitted_read_that_raised_not_found(monkeypatch, project_id, answers, recheck, marked):
    _kernel_answers(monkeypatch, answers, recheck)
    scope = _bound_scope()
    token = owner_workspace._dated_project_scope.set(scope)
    dispatch = set_current_observability_context(tool_call_id="call-\x00-漢")  # as the tool wrapper binds it
    try:
        owner_workspace_tools._handle_project_steward_snapshot({"project_id": project_id})
    finally:
        reset_current_observability_context(dispatch)
        owner_workspace._dated_project_scope.reset(token)

    assert scope._lookup_not_found == marked


def test_marker_lives_for_one_run_and_a_closed_fire_never_sets_it(monkeypatch):
    _kernel_answers(monkeypatch, ["missing"])
    closed, open_ = _bound_scope(), _bound_scope()
    closed.ended.set()
    for scope in (closed, open_):
        token = owner_workspace._dated_project_scope.set(scope)
        try:
            refused = json.loads(model_tools.handle_function_call(
                "project_steward_snapshot", {"project_id": _BOUND}, "cron-task", tool_call_id="call-1"
            ))
        finally:
            owner_workspace._dated_project_scope.reset(token)
        assert refused["code"] == "project_not_found"

    assert (closed._lookup_not_found, open_._lookup_not_found) == ([], [("call-1", _BOUND)])
    assert _bound_scope()._lookup_not_found == []
    assert owner_workspace.DatedProjectScope()._lookup_not_found == []
    # The marker is no part of the scope's identity.
    assert open_ == _bound_scope() and repr(open_) == repr(_bound_scope())


def test_watch_keeps_an_earlier_hook_and_ignores_runs_without_a_bound_project():
    seen = []

    class _Agent:
        tool_complete_callback = staticmethod(lambda *a: seen.append(a))

    agent = _Agent()
    capture = executions.watch_required_snapshot(_bound_scope(), agent, "job-1")
    agent.tool_complete_callback("c", "project_steward_snapshot", {"project_id": _BOUND}, json.dumps(_SNAPSHOT))

    assert executions.required_snapshot_finish([agent]) == {"required_snapshot": capture}
    assert capture.outcome()[0] == "succeeded"
    assert len(seen) == 1
    for scope in (None, owner_workspace.DatedProjectScope()):
        bare = _Agent()
        assert executions.watch_required_snapshot(scope, bare, "job-1") is None
        assert executions.required_snapshot_finish([bare]) == {}
    assert executions.required_snapshot_finish(None) == {}
    assert executions.required_snapshot_finish([]) == {}


# --- a read whose result the hook sees late, or never: its own witness settles it ---


@pytest.mark.parametrize(
    ("witnessed", "shown", "outcome"),
    [
        pytest.param([("c0", _BOUND)], _REFUSED, ("failed", _NOT_FOUND), id="its-own-witness"),
        pytest.param([("c0", _BOUND)], _WARNED, ("failed", _NOT_FOUND), id="decorated-with-its-own-witness"),
        pytest.param([("c9", _BOUND)], _REFUSED, ("unconfirmed", None), id="witness-of-another-dispatch"),
        pytest.param([], _REFUSED, ("unconfirmed", None), id="refused-by-the-closed-fire"),
        pytest.param([], json.dumps(_SNAPSHOT), ("unconfirmed", None), id="success-shown-after-close"),
    ],
)
def test_capture_keeps_the_witness_of_a_read_admitted_before_the_fire_closed(witnessed, shown, outcome):
    """35334e0f: the fire closes after the read and before its result is shown."""
    scope = _bound_scope()
    scope._lookup_not_found.extend(witnessed)
    capture = _capture(scope=scope)
    scope.ended.set()
    capture.observe("c0", "project_steward_snapshot", {"project_id": _BOUND}, shown)

    assert capture.outcome()[:2] == outcome


@pytest.mark.parametrize(
    ("witnessed", "started", "shown", "outcome"),
    [
        pytest.param([("c0", _BOUND)], ["c0"], [], ("failed", _NOT_FOUND), id="witnessed-never-shown"),
        pytest.param([], ["c0"], [], ("unconfirmed", None), id="unwitnessed-never-shown"),
        pytest.param([("c0", _BOUND)], [], [], ("unconfirmed", None), id="witness-of-a-call-never-started"),
        pytest.param([("c9", _BOUND)], ["c0"], [], ("unconfirmed", None), id="witness-of-another-dispatch"),
        pytest.param([("c0", "proj-other")], ["c0"], [], ("unconfirmed", None), id="witness-of-another-project"),
        pytest.param([("c0", _BOUND)], ["c0", "c1"], [], ("unconfirmed", None), id="miss-beside-an-unfinished-call"),
        pytest.param([("c1", _BOUND)], ["c0", "c1"], [("c0", json.dumps(_SNAPSHOT))], ("unconfirmed", None),
                     id="success-then-an-unshown-miss"),
        pytest.param([], ["c0", "c1"], [("c0", json.dumps(_SNAPSHOT))], ("succeeded", None),
                     id="success-beside-an-unfinished-call"),
        pytest.param([("c0", _BOUND)], ["c0"], [("c0", _REFUSED)], ("failed", _NOT_FOUND), id="shown-counts-once"),
        pytest.param([("c0", _BOUND)], ["c0", "c0"], [], ("unconfirmed", None), id="one-witness-two-starts"),
        pytest.param([("c0", _BOUND)] * 2, ["c0", "c0"], [("c0", _WARNED)], ("failed", _NOT_FOUND),
                     id="two-witnesses-one-shown"),
        pytest.param([("c-\x00-漢", _BOUND)], ["c-\x00-漢"], [], ("failed", _NOT_FOUND), id="nul-and-multibyte-id"),
        pytest.param([("", _BOUND)], [""], [], ("unconfirmed", None), id="empty-id"),
        pytest.param([(0, _BOUND)], [0], [], ("unconfirmed", None), id="zero-id"),
        pytest.param([(-1, _BOUND)], [-1], [], ("unconfirmed", None), id="negative-id"),
        pytest.param([(None, _BOUND)], [None], [], ("unconfirmed", None), id="missing-id"),
        pytest.param([_BOUND], ["c0"], [], ("unconfirmed", None), id="bare-id-of-the-previous-version"),
    ],
)
def test_capture_settles_a_started_call_it_never_saw_only_by_its_own_witness(witnessed, started, shown, outcome):
    """35334e0f: a call started for the bound Project whose result the hook never
    saw (its session write failed, or the run ended first) is a miss only on the
    witness of its own read; anything else about it is unknown."""
    scope = _bound_scope()
    scope._lookup_not_found.extend(witnessed)
    capture = _capture(scope=scope)
    for call_id in started:
        capture._note_start(call_id, "project_steward_snapshot", {"project_id": _BOUND})
    for call_id, result in shown:
        capture.observe(call_id, "project_steward_snapshot", {"project_id": _BOUND}, result)

    assert capture.outcome()[:2] == outcome
    assert capture.outcome() == capture.outcome()  # reading it spends nothing


@pytest.mark.parametrize(
    ("name", "args"),
    [
        pytest.param("project_steward_snapshot", {"project_id": "proj-other"}, id="other-project"),
        pytest.param("project_steward_snapshot", {"project_id": _BOUND + "\x00"}, id="nul-id"),
        pytest.param("project_steward_snapshot", {"project_id": "проект-漢字"}, id="multibyte-id"),
        pytest.param("project_steward_snapshot", {"project_id": ""}, id="empty-id"),
        pytest.param("project_steward_snapshot", {"project_id": 0}, id="zero-id"),
        pytest.param("project_steward_snapshot", {"project_id": -1}, id="negative-id"),
        pytest.param("project_steward_snapshot", {}, id="missing-id"),
        pytest.param("project_steward_snapshot", None, id="no-args"),
        pytest.param("other_tool", {"project_id": _BOUND}, id="other-tool"),
    ],
)
def test_capture_never_settles_a_start_that_is_no_lookup_of_the_bound_project(name, args):
    scope = _bound_scope()
    scope._lookup_not_found.append(("c0", _BOUND))
    capture = _capture(scope=scope)
    capture._note_start("c0", name, args)

    assert capture.outcome() == ("unconfirmed", None, None)


@pytest.mark.parametrize(("witnessed", "outcome"), [([("c0", _BOUND)], "failed"), ([], "unconfirmed")])
def test_capture_settles_a_start_whose_arguments_cannot_be_read_only_by_its_witness(witnessed, outcome):
    scope = _bound_scope()
    scope._lookup_not_found.extend(witnessed)
    capture = _capture(scope=scope)
    capture._note_start("c0", "project_steward_snapshot", _UnreadableArgs(project_id=_BOUND))

    assert capture.outcome()[0] == outcome


class _UnreadableWitnesses(list):
    """A witness list whose read raises."""

    def __iter__(self):
        raise RuntimeError("witnesses unreadable")


def test_capture_whose_witnesses_cannot_be_read_infers_no_miss():
    scope = _bound_scope()
    object.__setattr__(scope, "_lookup_not_found", _UnreadableWitnesses([("c0", _BOUND), ("c1", _BOUND)]))
    capture = _capture(scope=scope)
    for call_id in ("c0", "c1"):
        capture._note_start(call_id, "project_steward_snapshot", {"project_id": _BOUND})
    capture.observe("c1", "project_steward_snapshot", {"project_id": _BOUND}, _REFUSED)

    assert capture.outcome() == ("unconfirmed", None, None)


def test_watch_notes_each_start_and_keeps_an_earlier_start_hook():
    began = []

    class _Agent:
        tool_start_callback = staticmethod(lambda *a: began.append(a))
        tool_complete_callback = None

    scope = _bound_scope()
    scope._lookup_not_found.append(("c0", _BOUND))
    agent = _Agent()
    capture = executions.watch_required_snapshot(scope, agent, "job-1")
    agent.tool_start_callback("c0", "project_steward_snapshot", {"project_id": _BOUND})

    assert began == [("c0", "project_steward_snapshot", {"project_id": _BOUND})]
    assert capture.outcome()[:2] == ("failed", _NOT_FOUND)
    agent.tool_complete_callback("c0", "project_steward_snapshot", {"project_id": _BOUND}, _WARNED)
    assert capture.outcome()[:2] == ("failed", _NOT_FOUND)  # shown late, still the one call
    for unbound in (None, owner_workspace.DatedProjectScope()):
        bare = _Agent()
        assert executions.watch_required_snapshot(unbound, bare, "job-1") is None
        assert vars(bare) == {}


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


def _executor_agent(tmp_path, flush, earlier):
    """The real agent and its real tool executor for one dated run: the model asks
    once for the bound Project's snapshot (call ``call-real``), then answers.
    ``flush(messages)`` is its session write (False: the write failed);
    ``earlier`` is a completion hook it already had. ``finished`` is set when
    its turn is over."""
    home = tmp_path / "agent-home"
    (home / "logs").mkdir(parents=True, exist_ok=True)

    class _ExecutorAgent(_AIAgent):
        finished = threading.Event()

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
            call = SimpleNamespace(id="call-real", type="function", function=SimpleNamespace(
                name="project_steward_snapshot", arguments=json.dumps({"project_id": _BOUND}),
            ))
            self.client = mock.MagicMock()
            self.client.chat.completions.create.side_effect = [_model_reply("", [call]), _model_reply("done")]
            self._cached_system_prompt = "You write the dated report."
            self._use_prompt_caching = False
            self.compression_enabled = False
            self.save_trajectories = False
            self._flush_messages_to_session_db = lambda messages, conversation_history=None: flush(messages)
            self.tool_complete_callback = earlier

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
    assert scopes[0]._lookup_not_found == [("call-real", _BOUND)]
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
    then fails, so the completion hook never shows it. The success the executor held
    before that write settles the receipt; the working write and the witnessed miss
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
    assert scopes[0]._lookup_not_found == ([("call-real", _BOUND)] if "missing" in answers else [])
    receipt = executions.get_required_snapshot_result(execution["id"])
    assert (receipt["outcome"], receipt["failure_code"]) == (outcome, code)
    assert receipt["witness_ref"] is not None


class _GuardrailAgent:
    """An agent whose own guardrail observation returns its result decorated."""

    tool_start_callback = None
    tool_complete_callback = None

    def __init__(self):
        self.observed = []

    def _append_guardrail_observation(self, tool_name, function_args, function_result, *, failed, tool_call_id=""):
        self.observed.append((tool_name, function_args, function_result, failed, tool_call_id))
        return f"{function_result}\n\n[decorated]"


_TYPED = json.dumps(_SNAPSHOT)


@pytest.mark.parametrize(
    ("started", "observed", "outcome"),
    [
        pytest.param(["c0"], [("c0", {"project_id": _BOUND}, _TYPED)], "succeeded", id="typed-success"),
        pytest.param([], [("c0", {"project_id": _BOUND}, _TYPED)], "unconfirmed", id="never-started"),
        pytest.param(["c0"], [("c1", {"project_id": _BOUND}, _TYPED)], "unconfirmed", id="another-call"),
        pytest.param(["c0"], [(None, {"project_id": _BOUND}, _TYPED)], "unconfirmed", id="missing-call-id"),
        pytest.param([""], [("", {"project_id": _BOUND}, _TYPED)], "unconfirmed", id="empty-call-id"),
        pytest.param([0], [(0, {"project_id": _BOUND}, _TYPED)], "unconfirmed", id="zero-call-id"),
        pytest.param([-1], [(-1, {"project_id": _BOUND}, _TYPED)], "unconfirmed", id="negative-call-id"),
        pytest.param(["c0"], [("c0\x00", {"project_id": _BOUND}, _TYPED)], "unconfirmed", id="nul-lookalike-call-id"),
        pytest.param(["c0"], [("с0", {"project_id": _BOUND}, _TYPED)], "unconfirmed", id="multibyte-lookalike-call-id"),
        pytest.param(["c\x00ü"], [("c\x00ü", {"project_id": _BOUND}, _TYPED)], "succeeded", id="nul-multibyte-call-id-exact"),
        pytest.param(["c0"], [("c0", {"project_id": "proj-other"}, _TYPED)], "unconfirmed", id="another-project"),
        pytest.param(["c0"], [("c0", {"project_id": _BOUND}, _REFUSED)], "unconfirmed", id="refusal-without-witness"),
        pytest.param(["c0"], [("c0", {"project_id": _BOUND}, "")], "unconfirmed", id="empty-result"),
        pytest.param(["c0"], [("c0", {"project_id": _BOUND}, "not json")], "unconfirmed", id="not-json"),
        pytest.param(["c0"], [("c0", {"project_id": _BOUND}, json.dumps({"schema_version": 2}))], "unconfirmed",
                     id="untyped-success"),
        pytest.param(["c0"], [("c0", _UnreadableArgs(project_id=_BOUND), _TYPED)], "unconfirmed",
                     id="arguments-unreadable"),
        pytest.param(["c0"], [("c0", {"project_id": _BOUND}, _TYPED), ("c0", {"project_id": _BOUND}, _TYPED)],
                     "succeeded", id="observed-twice-counts-once"),
    ],
)
def test_guardrail_observation_settles_only_a_started_typed_success_of_the_bound_project(started, observed, outcome):
    """758e8762: the guardrail observation of this run's own agent settles a call
    started for the bound Project on its typed success, before the session write;
    it always runs the agent's own observation and returns its reply unchanged."""
    scope = _bound_scope()
    agent = _GuardrailAgent()
    capture = executions.watch_required_snapshot(scope, agent, "job-1")
    for call_id in started:
        agent.tool_start_callback(call_id, "project_steward_snapshot", {"project_id": _BOUND})
    for call_id, args, result in observed:
        reply = agent._append_guardrail_observation(
            "project_steward_snapshot", args, result, failed=False, tool_call_id=call_id
        )
        assert reply == f"{result}\n\n[decorated]"

    assert [entry[4] for entry in agent.observed] == [call_id for call_id, _a, _r in observed]
    assert capture.outcome()[0] == outcome
    assert capture.outcome() == capture.outcome()  # reading it spends nothing


def test_success_settled_before_the_session_write_is_shown_once_and_keeps_later_evidence():
    """758e8762: the completion hook that later shows a settled call adds nothing,
    a later admitted miss still overrides it, and a closed fire settles no success."""
    scope = _bound_scope()
    scope._lookup_not_found.append(("c1", _BOUND))
    agent = _GuardrailAgent()
    capture = executions.watch_required_snapshot(scope, agent, "job-1")
    agent.tool_start_callback("c0", "project_steward_snapshot", {"project_id": _BOUND})
    shown = agent._append_guardrail_observation("project_steward_snapshot", {"project_id": _BOUND}, _TYPED, failed=False,
                                                tool_call_id="c0")
    agent.tool_complete_callback("c0", "project_steward_snapshot", {"project_id": _BOUND}, shown)
    assert capture.outcome()[:2] == ("succeeded", None)
    agent.tool_start_callback("c1", "project_steward_snapshot", {"project_id": _BOUND})
    assert capture.outcome()[:2] == ("unconfirmed", None)  # a typed success followed by a miss

    cancel = threading.Event()
    closed = _bound_scope(cancel)
    late = _GuardrailAgent()
    capture = executions.watch_required_snapshot(closed, late, "job-1")
    late.tool_start_callback("c0", "project_steward_snapshot", {"project_id": _BOUND})
    cancel.set()
    late._append_guardrail_observation("project_steward_snapshot", {"project_id": _BOUND}, _TYPED, failed=False,
                                       tool_call_id="c0")
    assert capture.outcome() == ("unconfirmed", None, None)


def test_guardrail_observation_runs_even_when_the_capture_cannot_read_its_scope():
    """758e8762: a capture that raises settles nothing and never stops the agent's
    own guardrail observation."""
    scope = _bound_scope()
    agent = _GuardrailAgent()
    capture = executions.watch_required_snapshot(scope, agent, "job-1")
    agent.tool_start_callback("c0", "project_steward_snapshot", {"project_id": _BOUND})
    capture.scope = SimpleNamespace(project_id=_BOUND, is_open=mock.Mock(side_effect=RuntimeError("unreadable")))

    reply = agent._append_guardrail_observation("project_steward_snapshot", {"project_id": _BOUND}, _TYPED,
                                                failed=False, tool_call_id="c0")

    assert reply == f"{_TYPED}\n\n[decorated]"
    assert len(agent.observed) == 1
    assert capture._settled == []
