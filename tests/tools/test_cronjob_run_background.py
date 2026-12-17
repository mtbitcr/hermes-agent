"""Tests for cronjob action='run' background dispatch.

A manual `cronjob(action='run')` used to execute the job synchronously on the
calling agent's tool thread — a full agent run (minutes to hours) inside ONE
tool call, uninterruptible and serial. It now dispatches through the async
delegation registry (same rail as delegate_task background mode): the tool
returns immediately with a handle and the run's outcome re-enters the
conversation as a type='async_delegation' completion event.

Sync fallbacks preserved:
  - no routable session (direct Python callers, `hermes cron run`)
  - async delivery unsupported (one-shot runners, cron child sessions)
  - dispatch pool at capacity (claim already taken — must not strand it)
"""
import contextlib
import errno
import json
import os
import subprocess
import sys
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import pytest

from tools.cronjob_tools import (
    _try_dispatch_background_run,
    cronjob,
)


_JOB = {"id": "job-bg-1", "name": "bg run", "prompt": "hi",
        "schedule": {"kind": "cron", "expr": "0 9 * * *"}}


def _job(job_id):
    """Per-test job dict with a UNIQUE id.

    Background workers outlive their test (daemon executor) and hold the id
    in the scheduler's shared running set until the run finishes; reusing one
    id across tests makes the in-flight dedupe guard see a phantom
    'already running' from a previous test's straggler worker.
    """
    return {"id": job_id, "name": f"bg run {job_id}", "prompt": "hi",
            "schedule": {"kind": "cron", "expr": "0 9 * * *"}}


def _bound_session_key(key="agent:main:telegram:dm:123"):
    """Context manager binding the approval session key contextvar."""
    import contextlib

    from tools.approval import _approval_session_key

    @contextlib.contextmanager
    def _cm():
        token = _approval_session_key.set(key)
        try:
            yield
        finally:
            _approval_session_key.reset(token)

    return _cm()


class TestBackgroundDispatch:
    def test_dispatches_and_returns_handle_immediately(self):
        """With a routable session, run claims sync then dispatches async."""
        run_started = threading.Event()
        run_release = threading.Event()

        def slow_run_one_job(job, **kw):
            run_started.set()
            assert run_release.wait(timeout=5.0)
            return True

        with _bound_session_key():
            with patch("tools.cronjob_tools.claim_job_for_fire", side_effect=lambda jid, **kw: {**_job(jid), "fire_claim": {"by": "bg-owner"}}) as m_claim, \
                 patch("cron.scheduler.run_one_job", side_effect=slow_run_one_job), \
                 patch("tools.cronjob_tools.get_job",
                       return_value={"last_status": "ok", "last_error": None}):
                res = _try_dispatch_background_run(_job('job-bg-01'))

        try:
            # Returned BEFORE the job finished — that's the whole point.
            assert res is not None
            assert res["claimed"] is True
            assert res["dispatched"] is True
            assert res["delegation_id"]
            m_claim.assert_called_once_with("job-bg-01", return_job=True)
            # The job actually starts on the daemon executor.
            assert run_started.wait(timeout=5.0), "job never started in background"
        finally:
            run_release.set()

    def test_completion_event_reaches_shared_queue(self):
        """The finished run pushes a type='async_delegation' event carrying
        the job outcome onto process_registry.completion_queue."""
        import time

        from tools.process_registry import process_registry

        # The runner executes on a daemon thread — the patches must stay
        # active until the completion event lands, so poll INSIDE the blocks.
        with _bound_session_key("agent:main:telegram:dm:777"):
            with patch("tools.cronjob_tools.claim_job_for_fire", side_effect=lambda jid, **kw: {**_job(jid), "fire_claim": {"by": "bg-owner"}}), \
                 patch("cron.scheduler.run_one_job", return_value=True), \
                 patch("tools.cronjob_tools.get_job",
                       return_value={"last_status": "ok", "last_error": None,
                                     "next_run_at": "2026-08-07T09:00:00"}):
                res = _try_dispatch_background_run(_job('job-bg-02'))
                assert res["dispatched"] is True

                found = None
                for _ in range(100):
                    try:
                        evt = process_registry.completion_queue.get_nowait()
                    except Exception:
                        time.sleep(0.05)
                        continue
                    if (evt.get("type") == "async_delegation"
                            and evt.get("delegation_id") == res["delegation_id"]):
                        found = evt
                        break
                    process_registry.completion_queue.put(evt)
                    time.sleep(0.05)
        assert found is not None, "completion event never reached the queue"
        assert found["session_key"] == "agent:main:telegram:dm:777"
        assert found["status"] == "completed"
        assert "bg run" in (found.get("summary") or "")
        assert "Next scheduled run" in found["summary"]

    def test_failed_run_reports_error_status_in_event(self):
        import time

        from tools.process_registry import process_registry

        with _bound_session_key("agent:main:telegram:dm:778"):
            with patch("tools.cronjob_tools.claim_job_for_fire", side_effect=lambda jid, **kw: {**_job(jid), "fire_claim": {"by": "bg-owner"}}), \
                 patch("cron.scheduler.run_one_job", return_value=True), \
                 patch("tools.cronjob_tools.get_job",
                       return_value={"last_status": "error",
                                     "last_error": "provider exploded"}):
                res = _try_dispatch_background_run(_job('job-bg-03'))
                assert res["dispatched"] is True

                found = None
                for _ in range(100):
                    try:
                        evt = process_registry.completion_queue.get_nowait()
                    except Exception:
                        time.sleep(0.05)
                        continue
                    if evt.get("delegation_id") == res["delegation_id"]:
                        found = evt
                        break
                    process_registry.completion_queue.put(evt)
                    time.sleep(0.05)
        assert found is not None
        assert found["status"] == "error"
        assert "provider exploded" in (found.get("error") or "")

    def test_claim_lost_reports_immediately_without_dispatch(self):
        """Paused/already-firing jobs report in the tool response, not as a
        delayed completion event."""
        with _bound_session_key():
            with patch("tools.cronjob_tools.claim_job_for_fire", return_value=False), \
                 patch("tools.cronjob_tools.get_job",
                       return_value={**_JOB, "enabled": False}), \
                 patch("tools.async_delegation.dispatch_async_delegation") as m_disp:
                res = _try_dispatch_background_run(_job('job-bg-04'))
        assert res["claimed"] is False
        assert "paused/disabled" in res["error"]
        m_disp.assert_not_called()


class TestSyncFallbacks:
    def test_no_session_key_falls_back_to_sync(self):
        """Direct Python callers (no agent session) keep the sync path."""
        res = _try_dispatch_background_run(_job('job-bg-05'))
        assert res is None

    def test_async_delivery_unsupported_falls_back_to_sync(self):
        """One-shot runtimes (hermes -z, cron child, Kanban) keep sync."""
        with _bound_session_key():
            with patch("gateway.session_context.async_delivery_supported",
                       return_value=False):
                res = _try_dispatch_background_run(_job('job-bg-06'))
        assert res is None

    def test_pool_at_capacity_runs_inline(self):
        """A rejected dispatch must not strand the already-taken claim."""
        with _bound_session_key():
            with patch("tools.cronjob_tools.claim_job_for_fire", side_effect=lambda jid, **kw: {**_job(jid), "fire_claim": {"by": "bg-owner"}}), \
                 patch("tools.async_delegation.dispatch_async_delegation",
                       return_value={"status": "rejected", "error": "capacity"}), \
                 patch("cron.scheduler.run_one_job", return_value=True) as m_run, \
                 patch("tools.cronjob_tools.get_job",
                       return_value={"last_status": "ok", "last_error": None}):
                res = _try_dispatch_background_run(_job('job-bg-07'))
        assert res["dispatched"] is False
        assert res["success"] is True
        m_run.assert_called_once()   # ran inline on this thread


class TestInFlightDedupe:
    """Manual runs must not double-fire a job that is already mid-run
    (salvaged from #53395 by @izumi0uu): the fire claim's 300s TTL is
    routinely outlived by real jobs, so the claim alone can't prevent it."""

    def test_run_claimed_job_skips_when_already_running(self):
        """The authoritative guard: _run_claimed_job refuses to fire a job
        whose id is already registered in the scheduler running set."""
        from cron import scheduler as sched
        from tools.cronjob_tools import _run_claimed_job

        assert sched.try_register_running_job("job-bg-08")   # simulate ticker mid-run
        try:
            with patch("cron.scheduler.run_one_job") as m_run:
                res = _run_claimed_job(_job('job-bg-08'))
            assert res["success"] is False
            assert "already running" in res["error"]
            m_run.assert_not_called()
        finally:
            sched.release_running_job("job-bg-08")

    def test_run_claimed_job_registers_and_releases(self):
        """A normal run holds the registration for run_one_job's duration and
        releases it after — visible to get_running_job_ids mid-run."""
        from cron import scheduler as sched
        from tools.cronjob_tools import _run_claimed_job

        seen_during_run = {}

        def probe_run(job, **kw):
            seen_during_run["registered"] = "job-bg-09" in sched.get_running_job_ids()
            return True

        with patch("cron.scheduler.run_one_job", side_effect=probe_run), \
             patch("tools.cronjob_tools.get_job",
                   return_value={"last_status": "ok", "last_error": None}):
            res = _run_claimed_job(_job('job-bg-09'))

        assert res["success"] is True
        assert seen_during_run["registered"] is True
        assert "job-bg-09" not in sched.get_running_job_ids()   # released after

    def test_background_dispatch_reports_running_job_immediately(self):
        """The dispatch path pre-checks the running set so a mid-run job
        reports in the tool response, not as a delayed completion event."""
        from cron import scheduler as sched

        assert sched.try_register_running_job("job-bg-10")
        try:
            with _bound_session_key():
                with patch("tools.cronjob_tools.claim_job_for_fire") as m_claim, \
                     patch("tools.async_delegation.dispatch_async_delegation") as m_disp:
                    res = _try_dispatch_background_run(_job('job-bg-10'))
            assert res["claimed"] is False
            assert "already running" in res["error"]
            m_claim.assert_not_called()   # no claim consumed for a skipped run
            m_disp.assert_not_called()
        finally:
            sched.release_running_job("job-bg-10")

    def test_ticker_guard_uses_shared_helpers(self):
        """The ticker's _submit_with_guard and manual runs share ONE dedupe
        owner: registration through either side blocks the other."""
        from cron import scheduler as sched

        # Manual-run registration…
        assert sched.try_register_running_job("job-shared-1")
        try:
            # …is exactly what the ticker-side helper consults.
            assert not sched.try_register_running_job("job-shared-1")
            assert "job-shared-1" in sched.get_running_job_ids()
        finally:
            sched.release_running_job("job-shared-1")
        assert "job-shared-1" not in sched.get_running_job_ids()
        # Idempotent release: never raises on a non-member.
        sched.release_running_job("job-shared-1")


class TestCronjobRunToolIntegration:
    def test_run_action_returns_background_note(self):
        """cronjob(action='run') surfaces the handle + do-not-wait note."""
        with _bound_session_key():
            with patch("tools.cronjob_tools.resolve_job_ref", return_value=_job('job-bg-12')), \
                 patch("tools.cronjob_tools.claim_job_for_fire", side_effect=lambda jid, **kw: {**_job(jid), "fire_claim": {"by": "bg-owner"}}), \
                 patch("cron.scheduler.run_one_job", return_value=True), \
                 patch("tools.cronjob_tools.get_job",
                       return_value={"id": "job-bg-12", "name": "bg run",
                                     "last_status": "ok", "last_error": None}):
                out = json.loads(cronjob(action="run", job_id="job-bg-12"))

        assert out["success"] is True
        assert out["job"]["executed"] is True
        assert out["job"]["execution_mode"] == "background"
        assert out["job"]["delegation_id"]
        assert "background" in out["note"]

    def test_run_action_sync_path_unchanged_without_session(self):
        """No session context → the legacy synchronous behavior (executed +
        execution_success populated from the completed run)."""
        ran = {"job": "after-run", "last_status": "ok", "last_error": None}
        with patch("tools.cronjob_tools.resolve_job_ref", return_value=_job('job-bg-13')), \
             patch("tools.cronjob_tools.claim_job_for_fire", side_effect=lambda jid, **kw: {**_job(jid), "fire_claim": {"by": "bg-owner"}}) as m_claim, \
             patch("cron.scheduler.run_one_job", return_value=True) as m_run, \
             patch("tools.cronjob_tools.get_job", return_value=ran):
            out = json.loads(cronjob(action="run", job_id="job-bg-13"))

        assert out["success"] is True
        assert out["job"]["executed"] is True
        assert out["job"]["execution_success"] is True
        m_claim.assert_called_once_with("job-bg-13", return_job=True)
        m_run.assert_called_once()


# ── #60703: a background run whose claim the jobs lock held elsewhere defers ──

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
def test_background_run_deferred_claim_is_retryable_not_started(owed_store, schedule):
    """#60703: another process holding the jobs lock defers the background run's claim.
    The run reports an explicit retryable not-started result: nothing was dispatched or
    recorded and the occurrence is not consumed, so running it again dispatches it."""
    from cron import executions, jobs

    job = _due_report(jobs, schedule)
    store_before = jobs.JOBS_FILE.read_bytes()
    with _bound_session_key(), \
         patch("tools.async_delegation.dispatch_async_delegation",
               return_value={"status": "dispatched", "delegation_id": "deleg-1"}) as m_disp, \
         patch("cron.scheduler.run_one_job") as m_run, \
         patch("tools.cronjob_tools.mark_job_run") as m_mark, \
         patch("tools.cronjob_tools._notify_provider_jobs_changed_safe") as m_notify:
        with _jobs_lock_held_elsewhere(owed_store):
            out = json.loads(cronjob(action="run", job_id=job["id"]))

        assert out["success"] is True
        assert (out["job"]["executed"], out["job"]["execution_success"]) == (False, False)
        assert out["job"]["execution_skipped"].startswith("Job was not started")
        assert "run it again" in out["job"]["execution_skipped"]
        m_disp.assert_not_called()
        m_run.assert_not_called()
        m_mark.assert_not_called()
        m_notify.assert_not_called()
        assert jobs.JOBS_FILE.read_bytes() == store_before
        assert executions.list_executions(job_id=job["id"], include_owner_manual=True) == []

        out = json.loads(cronjob(action="run", job_id=job["id"]))

    assert (out["job"]["executed"], out["job"]["execution_mode"]) == (True, "background")
    assert out["job"]["delegation_id"] == "deleg-1"
    m_disp.assert_called_once()
    assert jobs.get_job(job["id"])["fire_claim"]  # the retry's claim of the same occurrence


@pytest.mark.linux_only
@pytest.mark.parametrize("lost", ["fresh-claim", "paused", "removed"])
def test_background_lost_claim_under_held_lock_unchanged(owed_store, lost):
    """A real duplicate (a fresh claim elsewhere), a paused and a removed job keep main's
    lost-claim results, even while the jobs lock is held elsewhere. Their real outcome,
    False, is zero and equal to _CLAIM_DEFERRED, yet not it."""
    from cron import jobs

    job = _due_report(jobs, "every 30m")
    {"fresh-claim": jobs.claim_job_for_fire, "paused": jobs.pause_job, "removed": jobs.remove_job}[lost](job["id"])
    store_before = jobs.JOBS_FILE.read_bytes()
    with _bound_session_key(), \
         patch("tools.async_delegation.dispatch_async_delegation") as m_disp, \
         patch("tools.cronjob_tools.mark_job_run") as m_mark:
        with _jobs_lock_held_elsewhere(owed_store):
            outcome = jobs.claim_job_for_fire(job["id"], return_job=True)
            assert outcome is False and outcome == jobs._CLAIM_DEFERRED == 0
            res = _try_dispatch_background_run(job)

    assert res == {"claimed": False, "success": False, "error": _NOT_RUN[lost]}
    m_disp.assert_not_called()
    m_mark.assert_not_called()
    assert jobs.JOBS_FILE.read_bytes() == store_before


@pytest.mark.linux_only
def test_background_claim_read_that_raises_unchanged(owed_store):
    """A store read that raises (EIO) is an error, not a deferral, even under the held
    lock: main's claimed, not dispatched failure, marked on the job."""
    from cron import jobs

    job = _due_report(jobs, "every 30m")
    with _bound_session_key(), \
         patch("cron.jobs.load_jobs", side_effect=OSError(errno.EIO, "Input/output error")), \
         patch("tools.cronjob_tools.mark_job_run") as m_mark, \
         patch("tools.async_delegation.dispatch_async_delegation") as m_disp:
        with _jobs_lock_held_elsewhere(owed_store):
            res = _try_dispatch_background_run(job)

    assert res == {"claimed": True, "dispatched": False, "success": False,
                   "error": "[Errno 5] Input/output error"}
    m_mark.assert_called_once_with(job["id"], False, "[Errno 5] Input/output error")
    m_disp.assert_not_called()


@pytest.mark.linux_only
def test_background_deferred_claim_keeps_the_ticks_recorded_advance(owed_store):
    """A deferred background run undoes nothing it did not write: the tick's recorded
    advance of the job (_advanced, which _undo_unstarted_fire would pop and undo) stays
    for the tick's own dispatch, and the store keeps the tick's next_run_at."""
    from cron import executions, jobs
    from tools.cronjob_tools import _CLAIM_DEFERRED_RUN_ERROR

    job = _due_report(jobs, "every 30m")
    assert jobs.advance_next_runs([job["id"]]) == 1  # the in-process tick's advance
    recorded = dict(jobs._advanced)
    store_before = jobs.JOBS_FILE.read_bytes()
    with _bound_session_key(), \
         patch("tools.async_delegation.dispatch_async_delegation") as m_disp, \
         patch("tools.cronjob_tools.mark_job_run") as m_mark:
        with _jobs_lock_held_elsewhere(owed_store):
            res = _try_dispatch_background_run(job)

    assert res == {"claimed": False, "success": False, "error": _CLAIM_DEFERRED_RUN_ERROR}
    assert list(recorded) == [(jobs._current_cron_store(), job["id"])]
    assert jobs._advanced == recorded
    assert jobs.JOBS_FILE.read_bytes() == store_before
    assert executions.list_executions(job_id=job["id"], include_owner_manual=True) == []
    m_disp.assert_not_called()
    m_mark.assert_not_called()
