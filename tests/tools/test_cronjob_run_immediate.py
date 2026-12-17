"""Tests for cronjob action='run' immediate execution (#41037).

Before this fix, `cronjob(action='run')` only set next_run_at=now and returned
success, relying on the scheduler ticker to actually run the job. With no
gateway/ticker active (e.g. a CLI-only Windows setup) the job never executed and
last_run_at stayed null forever. Now action='run' claims the job (at-most-once,
blocking a concurrent tick) and fires it inline via the shared run_one_job body.

#76502: the inline fire is synchronous, so while it runs it fires a heartbeat
into the calling agent's activity tracker — otherwise the gateway inactivity
watchdog kills the parent turn at ~1800s.
"""
import contextlib
import errno
import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from tools.cronjob_tools import cronjob, _execute_job_now
from tools.environments.base import set_activity_callback


_JOB = {"id": "job-run-1", "name": "manual run", "prompt": "hi",
        "schedule": {"kind": "cron", "expr": "0 9 * * *"}}


class TestCronjobRunExecutesImmediately:
    def test_run_action_claims_and_fires_via_run_one_job(self):
        """action='run' must claim the job then fire it through run_one_job."""
        ran = {"job": "after-run", "last_status": "ok", "last_error": None}
        claimed = {**_JOB, "fire_claim": {"by": "manual-owner"}}
        with patch("tools.cronjob_tools.resolve_job_ref", return_value=dict(_JOB)), \
             patch("tools.cronjob_tools.claim_job_for_fire", return_value=claimed) as m_claim, \
             patch("cron.scheduler.run_one_job", return_value=True) as m_run, \
             patch("tools.cronjob_tools.get_job", return_value=ran):
            out = json.loads(cronjob(action="run", job_id="job-run-1"))

        assert out["success"] is True
        assert out["job"]["executed"] is True
        assert out["job"]["execution_success"] is True
        m_claim.assert_called_once_with("job-run-1", return_job=True)
        m_run.assert_called_once_with(claimed, adapters=None, loop=None, extra_prompt=None)

    def test_run_reconciles_external_provider_after_claimed_execution(self):
        """A direct run must re-arm Chronos after it advances next_run_at.

        Otherwise a scheduled Chronos fire that loses its claim to this direct
        run is consumed without a successor one-shot, permanently stalling the
        recurring job.
        """
        order = []
        ran = {"id": "job-run-1", "last_status": "ok", "last_error": None}
        claimed = {**_JOB, "fire_claim": {"by": "manual-owner"}}
        with patch("tools.cronjob_tools.resolve_job_ref", return_value=dict(_JOB)), \
             patch("tools.cronjob_tools.claim_job_for_fire", return_value=claimed), \
             patch("cron.scheduler.run_one_job",
                   side_effect=lambda *a, **kw: order.append("run") or True), \
             patch("tools.cronjob_tools.get_job", return_value=ran), \
             patch("tools.cronjob_tools._notify_provider_jobs_changed_safe",
                   side_effect=lambda: order.append("notify")) as m_notify:
            out = json.loads(cronjob(action="run", job_id="job-run-1"))

        assert out["job"]["executed"] is True
        m_notify.assert_called_once_with()
        # Reconcile only AFTER the run persisted its final state (mark_job_run
        # inside run_one_job), so the provider arms the post-run next_run_at.
        assert order == ["run", "notify"]

    def test_run_reconciles_external_provider_even_when_claimed_run_fails(self):
        """A claimed direct run advances next_run_at at claim time, so the
        provider must be reconciled even when the execution itself fails."""
        failed = {"id": "job-run-1", "last_status": "error", "last_error": "provider 500"}
        claimed = {**_JOB, "fire_claim": {"by": "manual-owner"}}
        with patch("tools.cronjob_tools.resolve_job_ref", return_value=dict(_JOB)), \
             patch("tools.cronjob_tools.claim_job_for_fire", return_value=claimed), \
             patch("cron.scheduler.run_one_job", side_effect=RuntimeError("boom")), \
             patch("tools.cronjob_tools.mark_job_run"), \
             patch("tools.cronjob_tools.get_job", return_value=failed), \
             patch("tools.cronjob_tools._notify_provider_jobs_changed_safe") as m_notify:
            out = json.loads(cronjob(action="run", job_id="job-run-1"))

        assert out["job"]["executed"] is True
        assert out["job"]["execution_success"] is False
        m_notify.assert_called_once_with()

    def test_run_skips_when_claim_lost(self):
        """If the scheduler already holds the fire claim, do NOT double-run."""
        with patch("tools.cronjob_tools.resolve_job_ref", return_value=dict(_JOB)), \
             patch("tools.cronjob_tools.claim_job_for_fire", return_value=False), \
             patch("cron.scheduler.run_one_job") as m_run, \
             patch("tools.cronjob_tools.get_job", return_value=dict(_JOB)), \
             patch("tools.cronjob_tools._notify_provider_jobs_changed_safe") as m_notify:
            out = json.loads(cronjob(action="run", job_id="job-run-1"))

        assert out["success"] is True
        assert out["job"]["executed"] is False
        assert out["job"]["execution_success"] is False
        assert "execution_skipped" in out["job"]
        m_run.assert_not_called()  # claim lost -> never fired
        m_notify.assert_not_called()  # the winning scheduler owns the re-arm

    def test_run_reports_failure_from_last_status(self):
        """A failed run is reported via the re-read job's last_status/last_error."""
        failed = {"id": "job-run-1", "last_status": "error", "last_error": "provider 500"}
        claimed = {**_JOB, "fire_claim": {"by": "manual-owner"}}
        with patch("tools.cronjob_tools.resolve_job_ref", return_value=dict(_JOB)), \
             patch("tools.cronjob_tools.claim_job_for_fire", return_value=claimed), \
             patch("cron.scheduler.run_one_job", return_value=True), \
             patch("tools.cronjob_tools.get_job", return_value=failed):
            out = json.loads(cronjob(action="run", job_id="job-run-1"))

        assert out["job"]["executed"] is True
        assert out["job"]["execution_success"] is False
        assert out["job"]["execution_error"] == "provider 500"

    def test_execute_job_now_bails_without_claim(self):
        """_execute_job_now never calls run_one_job when the claim is lost."""
        with patch("tools.cronjob_tools.claim_job_for_fire", return_value=False), \
             patch("cron.scheduler.run_one_job") as m_run:
            res = _execute_job_now(dict(_JOB))
        assert res["claimed"] is False
        assert res["success"] is False
        m_run.assert_not_called()

    def test_execute_job_now_passes_live_gateway_context_to_delivery(self):
        """Manual runs must deliver on the live gateway adapter's owning loop."""
        adapters = {"matrix": object()}
        gateway_loop = object()
        runner = SimpleNamespace(adapters=adapters, _gateway_loop=gateway_loop)
        completed = {"id": "job-run-1", "last_status": "ok", "last_error": None}

        with patch("tools.cronjob_tools.claim_job_for_fire", return_value={**_JOB, "fire_claim": {"by": "manual-owner"}}), \
             patch("gateway.run._gateway_runner_ref", return_value=runner), \
             patch("cron.scheduler.run_one_job", return_value=True) as m_run, \
             patch("tools.cronjob_tools.get_job", return_value=completed):
            res = _execute_job_now(dict(_JOB))

        assert res["success"] is True
        m_run.assert_called_once_with(
            {**_JOB, "fire_claim": {"by": "manual-owner"}},
            adapters=adapters,
            loop=gateway_loop,
            extra_prompt=None,
        )

    def test_execute_job_now_remains_standalone_without_gateway(self):
        """CLI-only runs retain the standalone delivery path."""
        completed = {"id": "job-run-1", "last_status": "ok", "last_error": None}

        with patch("tools.cronjob_tools.claim_job_for_fire", return_value={**_JOB, "fire_claim": {"by": "manual-owner"}}), \
             patch.dict(sys.modules, {"gateway.run": None}), \
             patch("cron.scheduler.run_one_job", return_value=True) as m_run, \
             patch("tools.cronjob_tools.get_job", return_value=completed):
            res = _execute_job_now(dict(_JOB))

        assert res["success"] is True
        m_run.assert_called_once_with(
            {**_JOB, "fire_claim": {"by": "manual-owner"}},
            adapters=None,
            loop=None,
            extra_prompt=None,
        )

    def test_execute_job_now_marks_failure_on_exception(self):
        """An exception during fire is captured, marked failed, not propagated."""
        claimed = {**_JOB, "fire_claim": {"by": "manual-owner"}}
        with patch("tools.cronjob_tools.claim_job_for_fire", return_value=claimed), \
             patch("cron.scheduler.run_one_job", side_effect=RuntimeError("boom")), \
             patch("tools.cronjob_tools.mark_job_run") as m_mark, \
             patch("tools.cronjob_tools.get_job", return_value=dict(_JOB)):
            res = _execute_job_now(dict(_JOB))
        assert res["claimed"] is True
        assert res["success"] is False
        assert "boom" in res["error"]
        m_mark.assert_called_once_with(
            "job-run-1",
            False,
            "boom",
            expected_fire_owner="manual-owner",
        )

    def test_execute_job_now_heartbeats_while_job_runs(self):
        """A manual run ticks the caller's activity tracker while the job
        executes so the gateway inactivity watchdog doesn't kill the parent
        turn (#76502)."""
        touches = []
        heartbeat_seen = threading.Event()

        def record(desc):
            touches.append(desc)
            heartbeat_seen.set()

        set_activity_callback(record)
        try:
            def slow_run(job, **kw):
                # Deterministic: block until at least one heartbeat has fired
                # (bounded so a broken heartbeat can't hang the test).
                assert heartbeat_seen.wait(timeout=5.0), "no heartbeat within 5s"
                return True

            with patch("tools.cronjob_tools.claim_job_for_fire", return_value={**_JOB, "fire_claim": {"by": "manual-owner"}}), \
                 patch("tools.cronjob_tools._CRON_RUN_HEARTBEAT_INTERVAL", 0.05), \
                 patch("cron.scheduler.run_one_job", side_effect=slow_run) as m_run, \
                 patch("tools.cronjob_tools.get_job",
                       return_value={"last_status": "ok", "last_error": None}):
                res = _execute_job_now(dict(_JOB))

            m_run.assert_called_once()
            assert res["success"] is True, res
            assert any("cronjob: running job" in t for t in touches), touches
        finally:
            set_activity_callback(None)

    def test_execute_job_now_without_callback_does_not_heartbeat(self):
        """No activity callback registered (direct callers, tests) → the
        heartbeat thread is never started and behavior is unchanged."""
        set_activity_callback(None)
        try:
            with patch("tools.cronjob_tools.claim_job_for_fire", return_value={**_JOB, "fire_claim": {"by": "manual-owner"}}), \
                 patch("cron.scheduler.run_one_job", return_value=True) as m_run, \
                 patch("tools.cronjob_tools.get_job",
                       return_value={"last_status": "ok", "last_error": None}), \
                 patch("tools.cronjob_tools.threading.Thread") as m_thread:
                res = _execute_job_now(dict(_JOB))
            assert res["success"] is True
            m_run.assert_called_once()
            m_thread.assert_not_called()   # heartbeat thread truly never created
        finally:
            set_activity_callback(None)

    def test_heartbeat_stops_at_ceiling_but_job_completes(self):
        """Past _CRON_RUN_HEARTBEAT_CEILING the heartbeat stops (so the
        gateway watchdog regains authority over a wedged run) while the job
        itself keeps running to completion."""
        touches = []
        first_beat = threading.Event()

        def record(desc):
            touches.append(desc)
            first_beat.set()

        set_activity_callback(record)
        try:
            def slow_run(job, **kw):
                # Ceiling=0 → the very first wake stops the loop without
                # touching. Give it a couple of cycles to prove silence.
                time.sleep(0.2)
                return True

            with patch("tools.cronjob_tools.claim_job_for_fire", return_value={**_JOB, "fire_claim": {"by": "manual-owner"}}), \
                 patch("tools.cronjob_tools._CRON_RUN_HEARTBEAT_INTERVAL", 0.05), \
                 patch("tools.cronjob_tools._CRON_RUN_HEARTBEAT_CEILING", 0.0), \
                 patch("cron.scheduler.run_one_job", side_effect=slow_run), \
                 patch("tools.cronjob_tools.get_job",
                       return_value={"last_status": "ok", "last_error": None}):
                res = _execute_job_now(dict(_JOB))
            assert res["success"] is True, res
            assert not first_beat.is_set(), touches   # heartbeat never fired
        finally:
            set_activity_callback(None)

    def test_heartbeat_survives_callback_exception(self):
        """One raising callback must not silently kill watchdog protection
        for the rest of a long job — the loop continues heartbeating."""
        calls = []
        second_beat = threading.Event()

        def flaky(desc):
            calls.append(desc)
            if len(calls) >= 2:
                second_beat.set()
            if len(calls) == 1:
                raise RuntimeError("transient")

        set_activity_callback(flaky)
        try:
            def slow_run(job, **kw):
                # Block until a heartbeat AFTER the raising one has fired.
                assert second_beat.wait(timeout=5.0), \
                    "heartbeat stopped after one callback exception"
                return True

            with patch("tools.cronjob_tools.claim_job_for_fire", return_value={**_JOB, "fire_claim": {"by": "manual-owner"}}), \
                 patch("tools.cronjob_tools._CRON_RUN_HEARTBEAT_INTERVAL", 0.05), \
                 patch("cron.scheduler.run_one_job", side_effect=slow_run), \
                 patch("tools.cronjob_tools.get_job",
                       return_value={"last_status": "ok", "last_error": None}):
                res = _execute_job_now(dict(_JOB))
            assert res["success"] is True, res
            assert len(calls) >= 2, calls
        finally:
            set_activity_callback(None)


# ── #60703: a manual run whose claim the jobs lock held elsewhere defers ─────

_LOCK_HOLDER = """
import sys
from cron import jobs
with jobs._jobs_lock(require_file=True):
    print("held", flush=True)
    sys.stdin.readline()
"""

_NOT_RUN = {
    "fresh-claim": "Job is already being fired by the scheduler; not run again.",
    "paused": "Job is paused/disabled; resume it before running.",
    "removed": "Job no longer exists; nothing to run.",
}


@contextlib.contextmanager
def _jobs_lock_held_elsewhere(home):
    """Another OS process holds the real ``.jobs.lock`` of ``home``'s store throughout."""
    child = subprocess.Popen(
        [sys.executable, "-c", _LOCK_HOLDER], cwd=Path(__file__).resolve().parents[2],
        env={**os.environ, "HERMES_HOME": str(home)},
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    )
    try:
        assert child.stdout.readline().strip() == "held"
        yield
    finally:
        if child.poll() is None:
            child.stdin.write("go\n")
            child.stdin.flush()
        assert child.wait(timeout=30) == 0


def _rewrite_row(jobs, job_id, change):
    data = json.loads(jobs.JOBS_FILE.read_text(encoding="utf-8"))
    rows = data["jobs"] if isinstance(data, dict) else data
    change(next(row for row in rows if row["id"] == job_id))
    jobs.JOBS_FILE.write_text(json.dumps(data), encoding="utf-8")


@pytest.fixture
def owed_store(monkeypatch):
    """This test's job store and ledger in the temp HERMES_HOME, with another job still
    owing a booking (#60703): a save made without the cross-process lock is deferred."""
    from cron import executions, jobs

    home = Path(os.environ["HERMES_HOME"]).resolve()
    for name in ("_advanced", "_fire_writes", "_pending_undos"):
        monkeypatch.setattr(jobs, name, {})
    monkeypatch.setattr(executions, "_owed_bookings", {})
    monkeypatch.setattr(executions, "_owed_unstarted", set())
    monkeypatch.setattr(jobs, "CRON_DIR", home / "cron")
    monkeypatch.setattr(jobs, "JOBS_FILE", home / "cron" / "jobs.json")
    monkeypatch.setattr(jobs, "OUTPUT_DIR", home / "cron" / "output")
    owed = jobs.create_job("Report on the Project", "30m", name="Dated report", deliver="local")
    claimed_at = datetime.now(timezone.utc).isoformat()
    _rewrite_row(jobs, owed["id"], lambda row: row.update(fire_claim={"at": claimed_at, "by": "fire-owner"}))
    executions._owed_bookings[(owed["id"], "fire-owner")] = (
        (True, None), {"expected_fire_owner": "fire-owner"}, jobs._current_cron_store(),
    )
    monkeypatch.setattr(jobs, "_JOBS_LOCK_TIMEOUT_SECONDS", 0.3)
    return home


def _due_report(jobs, schedule):
    """A due job of this store: ``every 30m`` is recurring, ``30m`` one-time."""
    job = jobs.create_job("Another report", schedule, name="Other report", deliver="local")
    due = (datetime.now(timezone.utc) - timedelta(seconds=5)).isoformat()

    def make_due(row):
        row["next_run_at"] = due
        if row["schedule"]["kind"] == "once":
            row["schedule"]["run_at"] = due

    _rewrite_row(jobs, job["id"], make_due)
    return jobs.get_job(job["id"])


@pytest.mark.linux_only
@pytest.mark.parametrize("schedule", ["every 30m", "30m"], ids=["recurring", "one-time"])
def test_run_deferred_claim_is_retryable_not_started(owed_store, schedule):
    """#60703: another process holding the jobs lock defers the manual run's claim. The
    run reports an explicit retryable not-started result: nothing ran or was recorded
    and the occurrence is not consumed, so running it again once the lock is free runs it."""
    from cron import executions, jobs

    job = _due_report(jobs, schedule)
    store_before = jobs.JOBS_FILE.read_bytes()
    with patch("cron.scheduler.run_one_job", return_value=True) as m_run, \
         patch("tools.cronjob_tools.mark_job_run") as m_mark, \
         patch("tools.cronjob_tools._notify_provider_jobs_changed_safe") as m_notify:
        with _jobs_lock_held_elsewhere(owed_store):
            out = json.loads(cronjob(action="run", job_id=job["id"]))

        assert out["success"] is True
        assert (out["job"]["executed"], out["job"]["execution_success"]) == (False, False)
        assert out["job"]["execution_skipped"].startswith("Job was not started")
        assert "run it again" in out["job"]["execution_skipped"]
        m_run.assert_not_called()
        m_mark.assert_not_called()
        m_notify.assert_not_called()
        assert jobs.JOBS_FILE.read_bytes() == store_before
        assert executions.list_executions(job_id=job["id"], include_owner_manual=True) == []

        out = json.loads(cronjob(action="run", job_id=job["id"]))

    assert out["job"]["executed"] is True
    [claimed] = m_run.call_args.args
    assert (claimed["id"], claimed["fire_claim"]) == (job["id"], jobs.get_job(job["id"])["fire_claim"])


@pytest.mark.linux_only
@pytest.mark.parametrize("lost", ["fresh-claim", "paused", "removed"])
def test_execute_job_now_lost_claim_under_held_lock_unchanged(owed_store, lost):
    """A real duplicate (a fresh claim elsewhere), a paused and a removed job keep main's
    lost-claim results, even while the jobs lock is held elsewhere. Their real outcome,
    False, is zero and equal to _CLAIM_DEFERRED, yet not it."""
    from cron import jobs

    job = _due_report(jobs, "every 30m")
    {"fresh-claim": jobs.claim_job_for_fire, "paused": jobs.pause_job, "removed": jobs.remove_job}[lost](job["id"])
    store_before = jobs.JOBS_FILE.read_bytes()
    with patch("cron.scheduler.run_one_job") as m_run, patch("tools.cronjob_tools.mark_job_run") as m_mark:
        with _jobs_lock_held_elsewhere(owed_store):
            outcome = jobs.claim_job_for_fire(job["id"], return_job=True)
            assert outcome is False and outcome == jobs._CLAIM_DEFERRED == 0
            res = _execute_job_now(job)

    assert res == {"claimed": False, "success": False, "error": _NOT_RUN[lost]}
    m_run.assert_not_called()
    m_mark.assert_not_called()
    assert jobs.JOBS_FILE.read_bytes() == store_before


@pytest.mark.linux_only
def test_execute_job_now_claim_read_that_raises_unchanged(owed_store):
    """A store read that raises (EIO) is an error, not a deferral, even under the held
    lock: main's claimed failure, marked on the job."""
    from cron import jobs

    job = _due_report(jobs, "every 30m")
    with patch("cron.jobs.load_jobs", side_effect=OSError(errno.EIO, "Input/output error")), \
         patch("tools.cronjob_tools.mark_job_run") as m_mark, \
         patch("cron.scheduler.run_one_job") as m_run:
        with _jobs_lock_held_elsewhere(owed_store):
            res = _execute_job_now(job)

    assert res == {"claimed": True, "success": False, "error": "[Errno 5] Input/output error"}
    m_mark.assert_called_once_with(job["id"], False, "[Errno 5] Input/output error")
    m_run.assert_not_called()


@pytest.mark.linux_only
def test_execute_job_now_deferred_claim_keeps_the_ticks_recorded_advance(owed_store):
    """A deferred manual run undoes nothing it did not write: the tick's recorded
    advance of the job (_advanced, which _undo_unstarted_fire would pop and undo) stays
    for the tick's own dispatch, and the store keeps the tick's next_run_at."""
    from cron import executions, jobs
    from tools.cronjob_tools import _CLAIM_DEFERRED_RUN_ERROR

    job = _due_report(jobs, "every 30m")
    assert jobs.advance_next_runs([job["id"]]) == 1  # the in-process tick's advance
    recorded = dict(jobs._advanced)
    store_before = jobs.JOBS_FILE.read_bytes()
    with patch("cron.scheduler.run_one_job") as m_run, patch("tools.cronjob_tools.mark_job_run") as m_mark:
        with _jobs_lock_held_elsewhere(owed_store):
            res = _execute_job_now(job)

    assert res == {"claimed": False, "success": False, "error": _CLAIM_DEFERRED_RUN_ERROR}
    assert list(recorded) == [(jobs._current_cron_store(), job["id"])]
    assert jobs._advanced == recorded
    assert jobs.JOBS_FILE.read_bytes() == store_before
    assert executions.list_executions(job_id=job["id"], include_owner_manual=True) == []
    m_run.assert_not_called()
    m_mark.assert_not_called()
