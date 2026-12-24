"""Owner manual runs against a disposable named profile and real cron stores."""

import asyncio
import contextlib
import errno
import json
import os
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from argparse import Namespace
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from uuid import NAMESPACE_URL, uuid4, uuid5

import pytest

from cron import executions, jobs, owner_manual, scheduler
from cron.jobs import fcntl  # None without POSIX locks; collection still imports this module
from cron.owner_manual import OwnerRunNowGrant, OwnerRunNowRefused, owner_run_now

pytestmark = pytest.mark.linux_only  # The pilot needs the POSIX flock script runner.

PROFILE = "planner"
JOB_ID = "c1329dce3901"
OWNER = "synthetic-owner"
BEFORE = datetime(2035, 1, 3, 10, tzinfo=timezone.utc)
SLOT = BEFORE + timedelta(hours=4)
KEY = "5f0c8d2e-3b7a-4c19-8e6d-2a4b6c8d0e1f"

_WORKER = """
import json
import os
import signal
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from cron import jobs, scheduler
from cron.owner_manual import OwnerRunNowGrant, OwnerRunNowRefused, owner_run_now

home = Path(os.environ["HERMES_HOME"]).resolve()
mode, key, job_id, owner, profile, when = sys.argv[1:]
jobs._hermes_now = scheduler._hermes_now = lambda: datetime.fromisoformat(when)

def wait_for(name):
    deadline = time.monotonic() + 30
    while not (home / name).exists():
        assert time.monotonic() < deadline, name
        time.sleep(0.02)

if mode == "tick":
    original = scheduler.advance_next_runs
    def advance(ids):
        result = original(ids)
        (home / "advanced").touch()
        wait_for("allow-scheduled-worker")
        return result
    scheduler.advance_next_runs = advance
    scheduler.tick(verbose=False, sync=False)
    (home / "tick-returned").touch()
else:
    if mode == "race":
        (home / ("ready-" + key)).touch()
        wait_for("allow-contenders")
    if mode == "crash":
        def crash_owner():
            wait_for("crash-owner")
            signal.raise_signal(signal.SIGKILL)
        threading.Thread(target=crash_owner, daemon=True).start()
    if mode == "lost":
        from cron import executions
        executions.mark_execution_running = lambda _: signal.raise_signal(signal.SIGKILL)
    if mode == "stall":
        from cron import executions
        mark_running = executions.mark_execution_running
        def stall(execution_id):
            (home / "admitted").touch()
            wait_for("allow-launch")
            return mark_running(execution_id)
        executions.mark_execution_running = stall
    if mode == "hold-read":
        import agent.estop
        from cron import owner_manual
        read_hold = agent.estop.is_engaged
        def slow_hold_read():
            # Only the spawn reads the hold under the jobs file lock while the run's limits are set.
            if owner_manual._script_limits.get() is not None and jobs._jobs_lock_state.file_locked:
                (home / "reading-hold").touch()
                wait_for("allow-launch")
            return read_hold()
        agent.estop.is_engaged = slow_hold_read
    if mode == "teardown":
        from cron import executions
        jobs._JOBS_LOCK_TIMEOUT_SECONDS = 1.0  # the teardown's fire fence wait times out sooner
        is_live = executions._owner_manual_worker_is_live
        def check_after_contender(job_id):
            (home / "released").touch()
            deadline = time.monotonic() + 10
            while not ((home / "contender-locked").exists() or (home / "contender-done").exists()):
                if time.monotonic() > deadline:
                    break
                time.sleep(0.02)
            try:
                return is_live(job_id)
            finally:
                (home / "checked").touch()
        executions._owner_manual_worker_is_live = check_after_contender
    if mode == "fence":
        from cron import executions
        create = executions.create_owner_manual_execution
        def create_after_check(*args, **kwargs):
            (home / "contender-locked").touch()
            wait_for("checked")
            return create(*args, **kwargs)
        executions.create_owner_manual_execution = create_after_check
        with jobs._fire_job_lock(job_id) as fenced:
            assert fenced
            (home / "fire-held").touch()
            wait_for("released")
    grant = OwnerRunNowGrant(owner, profile, home, job_id, enabled=True)
    try:
        result = owner_run_now(grant, owner_key=owner, profile=profile, job_id=job_id, request_id=key)
    except OwnerRunNowRefused as refused:
        result = {"refused": str(refused)}
    print(json.dumps(result), flush=True)
    if mode == "fence":
        (home / "contender-done").touch()
"""


def _wait_for(check, description, timeout=15):
    deadline = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < deadline, description
        time.sleep(0.02)


def _request(grant, key, *, mode="start", **overrides):
    args = {"owner_key": OWNER, "profile": PROFILE, "job_id": JOB_ID, "request_id": key}
    args.update(overrides)
    return owner_run_now(grant, mode=mode, **args)


def _finish_worker(process):
    out, err = process.communicate(timeout=15)
    assert process.returncode == 0, err
    return json.loads(out) if out else None


@pytest.fixture
def pilot(monkeypatch, tmp_path):
    home = (tmp_path / "profiles" / PROFILE).resolve()
    store = home / "cron" / "jobs.json"
    store.parent.mkdir(parents=True)
    scripts = home / "scripts"
    scripts.mkdir()
    (home / "config.yaml").write_text('{"cron":{"script_timeout_seconds":35}}')
    (scripts / "job.py").write_text(
        "from pathlib import Path\n"
        "import time\n"
        "home = Path(__file__).parent.parent\n"
        "with (home / 'effects').open('a') as f:\n"
        "    f.write('started\\n')\n"
        "if (home / 'hold-script').exists():\n"
        "    deadline = time.monotonic() + 25\n"
        "    while not (home / 'release-script').exists():\n"
        "        assert time.monotonic() < deadline\n"
        "        time.sleep(0.02)\n"
        "with (home / 'effects').open('a') as f:\n"
        "    f.write('finished\\n')\n"
        "print('synthetic job output')\n"
    )
    job = {
        "id": JOB_ID, "name": "Synthetic pilot", "enabled": True, "state": "scheduled",
        "schedule": {"kind": "interval", "minutes": 240}, "next_run_at": SLOT.isoformat(),
        "repeat": {"times": None, "completed": 7}, "no_agent": True,
        "script": "job.py", "deliver": "local",
    }
    store.write_text(json.dumps({"jobs": [job]}, indent=4) + "\n")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(jobs, "_hermes_now", lambda: BEFORE)
    monkeypatch.setattr(scheduler, "_hermes_now", lambda: BEFORE)
    grant = OwnerRunNowGrant(OWNER, PROFILE, home, JOB_ID, enabled=True)
    processes = []

    def start_worker(mode, key, when=BEFORE, *, drop_response=False):
        env = os.environ.copy()
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])
        proc = subprocess.Popen(
            [sys.executable, "-c", _WORKER, mode, key, JOB_ID, OWNER, PROFILE, when.isoformat()],
            env=env, stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL if drop_response else subprocess.PIPE,
            stderr=subprocess.PIPE, text=True,
        )
        processes.append(proc)
        return proc

    yield home, store, grant, start_worker

    for name in ("allow-contenders", "allow-scheduled-worker", "allow-launch", "release-script"):
        (home / name).touch()
    for proc in processes:
        try:
            proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate(timeout=5)


def _effects(home):
    path = home / "effects"
    return path.read_text().splitlines() if path.exists() else []


def _set_due_clock(monkeypatch):
    monkeypatch.setattr(jobs, "_hermes_now", lambda: SLOT)
    monkeypatch.setattr(scheduler, "_hermes_now", lambda: SLOT)


def _assert_slot_fired_once():
    rows = executions.list_executions(job_id=JOB_ID)
    assert [(row["scheduled_instant"], row["source"], row["status"]) for row in rows] == [
        (SLOT.isoformat(), "builtin", "completed"),
    ]
    assert jobs.get_job(JOB_ID)["next_run_at"] == (SLOT + timedelta(hours=4)).isoformat()


def test_one_start_keeps_schedule_and_existing_history(pilot):
    home, store, grant, _ = pilot
    prior = executions.create_execution(
        JOB_ID, source="builtin", scheduled_instant=(SLOT - timedelta(hours=4)).isoformat(),
    )
    prior = executions.finish_execution(prior["id"], success=True)
    prior_output = jobs.save_job_output(JOB_ID, "prior scheduled output")
    snapshot = json.loads(store.read_text())
    snapshot["jobs"][0].update(
        last_run_at=(SLOT - timedelta(hours=4)).isoformat(), last_status="ok", last_error=None,
    )
    store.write_text(json.dumps(snapshot, indent=4) + "\n")
    before = store.read_bytes()

    receipt = _request(grant, str(uuid4()))

    assert receipt["status"] == "completed"
    assert _effects(home) == ["started", "finished"]
    assert store.read_bytes() == before
    assert prior_output.read_text() == "prior scheduled output"
    assert executions.list_executions(job_id=JOB_ID) == [prior]
    assert executions.latest_executions([JOB_ID])[JOB_ID] == prior
    manual = executions.get_execution(receipt["id"])
    assert manual["source"] == "owner_manual"
    assert manual["scheduled_instant"] is None
    assert "owner_request_digest" not in manual
    artifact = home / "cron" / "owner-manual" / (receipt["id"] + ".md")
    assert "synthetic job output" in artifact.read_text()
    assert artifact.stat().st_mode & 0o777 == 0o600


def test_lost_response_and_replay_during_and_after_execution(pilot):
    home, store, grant, start_worker = pilot
    before = store.read_bytes()
    key = str(uuid4())
    (home / "hold-script").touch()
    child = start_worker("start", key, drop_response=True)
    _wait_for(lambda: _effects(home) == ["started"], "manual script did not start")

    running = _request(grant, key, mode="status")
    assert running["status"] == "running"
    assert _request(grant, key) == running
    with pytest.raises(OwnerRunNowRefused, match="^busy$"):
        _request(grant, str(uuid4()))

    (home / "release-script").touch()
    assert _finish_worker(child) is None
    terminal = _request(grant, key, mode="status")
    withdrawn = replace(grant, enabled=False)
    assert _request(withdrawn, key) == terminal
    assert terminal["id"] == running["id"] and terminal["status"] == "completed"
    assert len(executions.list_executions(include_owner_manual=True)) == 1
    assert _effects(home) == ["started", "finished"]
    assert store.read_bytes() == before


def test_distinct_cross_process_contenders_get_one_attempt(pilot):
    home, store, grant, start_worker = pilot
    before = store.read_bytes()
    (home / "hold-script").touch()
    keys = [str(uuid4()), str(uuid4())]
    contenders = [start_worker("race", key) for key in keys]
    _wait_for(lambda: all((home / ("ready-" + key)).exists() for key in keys), "contender readiness")
    (home / "allow-contenders").touch()
    _wait_for(lambda: _effects(home) == ["started"], "exactly one script start")
    _wait_for(lambda: any(p.poll() is not None for p in contenders), "contender refusal")

    loser = next(p for p in contenders if p.poll() is not None)
    assert _finish_worker(loser) == {"refused": "busy"}
    assert len(executions.list_executions(include_owner_manual=True)) == 1
    (home / "release-script").touch()
    winner = next(p for p in contenders if p is not loser)
    assert _finish_worker(winner)["status"] == "completed"
    assert _effects(home) == ["started", "finished"]
    assert store.read_bytes() == before
    assert _request(grant, str(uuid4()))["status"] == "completed"


def test_scheduled_first_refuses_before_claim_and_during_worker(pilot, monkeypatch):
    home, store, grant, start_worker = pilot
    _set_due_clock(monkeypatch)
    (home / "hold-script").touch()
    scheduled = start_worker("tick", "-", SLOT)
    _wait_for(lambda: (home / "advanced").exists(), "scheduled pre-advance")
    assert jobs.load_jobs()[0]["next_run_at"] != SLOT.isoformat()
    after_advance = store.read_bytes()
    with pytest.raises(OwnerRunNowRefused, match="^busy$"):
        _request(grant, str(uuid4()))
    assert not _effects(home) and store.read_bytes() == after_advance

    (home / "allow-scheduled-worker").touch()
    _wait_for(lambda: (home / "tick-returned").exists(), "async tick release")
    _wait_for(lambda: _effects(home) == ["started"], "scheduled worker entry")
    with pytest.raises(OwnerRunNowRefused, match="^busy$"):
        _request(grant, str(uuid4()))
    (home / "release-script").touch()
    _finish_worker(scheduled)

    rows = executions.list_executions(include_owner_manual=True)
    assert len(rows) == 1 and rows[0]["scheduled_instant"] == SLOT.isoformat()
    assert rows[0]["source"] == "builtin" and rows[0]["status"] == "completed"
    assert _effects(home) == ["started", "finished"]


def test_manual_first_defers_then_fires_the_same_scheduled_slot(pilot, monkeypatch):
    home, store, grant, start_worker = pilot
    before = store.read_bytes()
    (home / "hold-script").touch()
    manual = start_worker("start", str(uuid4()))
    _wait_for(lambda: _effects(home) == ["started"], "manual worker entry")
    _set_due_clock(monkeypatch)

    assert scheduler.tick(verbose=False) == 0
    assert not jobs.claim_job_for_fire(JOB_ID, force=True)
    assert jobs.advance_next_runs([JOB_ID]) == 0
    assert jobs.trigger_job(JOB_ID) is None
    assert _effects(home) == ["started"]
    assert store.read_bytes() == before

    (home / "release-script").touch()
    assert _finish_worker(manual)["status"] == "completed"
    assert store.read_bytes() == before
    assert scheduler.tick(verbose=False) == 1
    assert scheduler.tick(verbose=False) == 0
    _assert_slot_fired_once()
    assert _effects(home) == ["started", "finished", "started", "finished"]


def test_crashed_owner_cannot_release_a_live_script(pilot, monkeypatch):
    home, store, grant, start_worker = pilot
    key = str(uuid4())
    before = store.read_bytes()
    (home / "hold-script").touch()
    manual = start_worker("crash", key)
    _wait_for(lambda: _effects(home) == ["started"], "script launched")
    receipt = _request(grant, key, mode="status")
    (home / "crash-owner").touch()
    manual.communicate(timeout=10)
    assert manual.returncode == -signal.SIGKILL
    _set_due_clock(monkeypatch)

    assert executions.recover_interrupted_executions() == 0
    assert _request(grant, key, mode="status") == receipt
    assert scheduler.tick(verbose=False) == 0
    assert store.read_bytes() == before

    (home / "release-script").touch()
    _wait_for(lambda: not executions._owner_manual_worker_is_live(JOB_ID), "orphan script exit")
    assert executions.recover_interrupted_executions() == 1
    recovered = _request(grant, key)
    assert recovered["id"] == receipt["id"] and recovered["status"] == "unknown"
    assert _effects(home) == ["started", "finished"]
    assert scheduler.tick(verbose=False) == 1
    _assert_slot_fired_once()


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("enabled", False, "ineligible"),
        ("paused_at", BEFORE.isoformat(), "ineligible"),
        ("state", "completed", "ineligible"),
        ("no_agent", False, "ineligible"),
        ("repeat", {"times": 12, "completed": 7}, "ineligible"),
        ("schedule", {"kind": "once"}, "ineligible"),
        ("next_run_at", (BEFORE + timedelta(seconds=1)).isoformat(), "schedule_busy"),
        ("next_run_at", "invalid", "ineligible"),
    ],
)
def test_ineligible_job_leaves_no_receipt_or_effect(pilot, field, value, reason):
    home, store, grant, _ = pilot
    snapshot = json.loads(store.read_text())
    snapshot["jobs"][0][field] = value
    store.write_text(json.dumps(snapshot))
    before = store.read_bytes()
    key = str(uuid4())
    with pytest.raises(OwnerRunNowRefused, match=f"^{reason}$"):
        _request(grant, key)
    assert _request(grant, key, mode="status") is None
    assert _effects(home) == [] and store.read_bytes() == before
    assert not (home / "cron" / "executions.db").exists()


def test_refuses_wrong_binding_and_reports_existing_read_only(pilot, monkeypatch):
    home, store, grant, _ = pilot
    key = str(uuid4())
    before = store.read_bytes()
    with pytest.raises(OwnerRunNowRefused, match="^not_found$"):
        _request(grant, key, owner_key="somebody-else")
    with pytest.raises(OwnerRunNowRefused, match="^not_found$"):
        _request(grant, key, profile="all")
    with pytest.raises(OwnerRunNowRefused, match="^bad_request$"):
        _request(grant, str(uuid4()).upper())
    assert _request(grant, key, mode="status") is None
    with pytest.raises(OwnerRunNowRefused, match="^disabled$"):
        _request(replace(grant, enabled=False), key)
    (home / "ESTOP").touch()
    with pytest.raises(OwnerRunNowRefused, match="^held$"):
        _request(grant, key)
    assert _effects(home) == [] and store.read_bytes() == before
    assert not (home / "cron" / "executions.db").exists()

    (home / "ESTOP").unlink()
    receipt = _request(grant, key)
    other = home.parent / "other"
    (other / "cron").mkdir(parents=True)
    (other / "cron" / "jobs.json").write_bytes(before)
    with monkeypatch.context() as scoped:
        scoped.setenv("HERMES_HOME", str(other))
        with pytest.raises(OwnerRunNowRefused, match="^not_found$"):
            _request(grant, key, mode="status")
    assert _request(grant, key, mode="status") == receipt


def test_bad_script_failure_leaves_schedule_and_no_raw_error_in_receipt(pilot):
    home, store, grant, _ = pilot
    (home / "scripts" / "job.py").write_text("raise RuntimeError('private synthetic detail')\n")
    before = store.read_bytes()
    receipt = _request(grant, str(uuid4()))
    assert receipt["status"] == "failed"
    assert "private synthetic detail" not in repr(receipt)
    assert executions.get_execution(receipt["id"])["error"] == "The manual script failed."
    assert store.read_bytes() == before


def test_corrupt_store_is_refused_without_scheduler_repair(pilot):
    home, store, grant, _ = pilot
    before = json.dumps(json.loads(store.read_text())["jobs"]).encode()
    store.write_bytes(before)
    with pytest.raises(OwnerRunNowRefused, match="^unavailable$"):
        _request(grant, str(uuid4()))
    assert store.read_bytes() == before and not _effects(home)


def test_receipt_cap_and_scheduled_pruning_are_independent(pilot, monkeypatch):
    home, _, grant, _ = pilot
    key = str(uuid4())
    prior = executions.create_execution(JOB_ID, source="builtin")
    prior = executions.finish_execution(prior["id"], success=True)
    monkeypatch.setattr(executions, "_MAX_OWNER_MANUAL_EXECUTIONS", 1)
    monkeypatch.setattr(executions, "MAX_TERMINAL_EXECUTIONS", 0)

    receipt = _request(grant, key)
    assert executions.get_execution(prior["id"]) == prior
    with pytest.raises(OwnerRunNowRefused, match="^receipt_limit$"):
        _request(grant, str(uuid4()))
    other = executions.create_execution(JOB_ID, source="builtin")
    executions.finish_execution(other["id"], success=True)
    assert not executions.list_executions(job_id=JOB_ID)
    assert _request(grant, key) == receipt
    assert _effects(home) == ["started", "finished"]



def test_pause_after_admission_stays_in_effect(pilot):
    home, store, grant, start_worker = pilot
    key = str(uuid4())
    (home / "hold-script").touch()
    manual = start_worker("start", key)
    _wait_for(lambda: _effects(home) == ["started"], "manual worker entry")
    assert jobs.pause_job(JOB_ID, reason="Synthetic pause")
    # The pause returned while the script still runs: the spawn lock ends at the spawn.
    assert _effects(home) == ["started"]
    paused = store.read_bytes()
    (home / "release-script").touch()

    receipt = _finish_worker(manual)
    assert receipt["status"] == "completed"
    assert _request(grant, key) == receipt
    assert store.read_bytes() == paused
    refused = str(uuid4())
    with pytest.raises(OwnerRunNowRefused, match="^ineligible$"):
        _request(grant, refused)
    assert _request(grant, refused, mode="status") is None
    assert _effects(home) == ["started", "finished"] and store.read_bytes() == paused


@pytest.mark.parametrize("pause", ["job", "profile"])
def test_pause_before_spawn_settles_the_admitted_receipt_without_a_launch(pilot, pause):
    from agent import estop

    home, store, grant, start_worker = pilot
    key = str(uuid4())
    manual = start_worker("stall", key)
    _wait_for(lambda: (home / "admitted").exists(), "durable manual receipt")
    claimed = _request(grant, key, mode="status")
    assert claimed["status"] == "claimed"
    if pause == "job":
        assert jobs.pause_job(JOB_ID, reason="Synthetic pause ⏸ 停止\x00")  # `hermes cron pause`
    else:
        estop.engage(reason="Synthetic hold ⏸ 停止\x00")  # `hermes pause`
    paused = store.read_bytes()
    (home / "allow-launch").touch()

    settled = _finish_worker(manual)
    assert settled["id"] == claimed["id"] and settled["status"] == "failed"
    assert executions.get_execution(settled["id"])["error"] == (
        "The manual run was stopped before its script started."
    )
    assert _request(grant, key) == settled
    assert _effects(home) == []
    assert not list((home / "cron" / "owner-manual").glob("*.md"))
    assert store.read_bytes() == paused
    assert jobs.get_job(JOB_ID)["next_run_at"] == SLOT.isoformat()
    assert executions.list_executions(job_id=JOB_ID) == []
    assert len(executions.list_executions(include_owner_manual=True)) == 1


class _UnreadableHold:
    def exists(self):
        raise OSError(errno.EIO, "synthetic stat failure")


@pytest.mark.parametrize(
    "change",
    [
        "store_read_raises", "job_removed", "store_emptied", "store_deleted", "hold_read_raises",
        "hold_file_empty", "zero_lead", "negative_lead", "state_text",
    ],
)
def test_job_not_confirmed_at_spawn_is_settled_without_a_launch(pilot, monkeypatch, change):
    from agent import estop

    home, store, grant, _ = pilot
    mark_running = executions.mark_execution_running
    edits = {
        "zero_lead": ("next_run_at", BEFORE.isoformat()),
        "negative_lead": ("next_run_at", (BEFORE - timedelta(hours=1)).isoformat()),
        "state_text": ("state", "scheduled ⏸\x00"),
    }

    def broken_load(*_args, **_kwargs):
        raise ValueError("synthetic store read failure")

    def change_after_admission(execution_id):
        record = mark_running(execution_id)
        if change in edits:
            snapshot = json.loads(store.read_text())
            field, value = edits[change]
            snapshot["jobs"][0][field] = value
            store.write_text(json.dumps(snapshot))
        elif change == "store_read_raises":
            monkeypatch.setattr(jobs, "load_jobs", broken_load)
        elif change == "job_removed":
            store.write_text(json.dumps({"jobs": []}, indent=4) + "\n")
        elif change == "store_emptied":
            store.write_text("")
        elif change == "store_deleted":
            store.unlink()
        elif change == "hold_file_empty":
            estop.sentinel_path().write_text("")
        else:
            monkeypatch.setattr(estop, "_candidate_sentinel_paths", lambda: [_UnreadableHold()])
        return record

    monkeypatch.setattr(executions, "mark_execution_running", change_after_admission)
    key = str(uuid4())
    settled = _request(grant, key)

    assert settled["status"] == "failed" and _request(grant, key) == settled
    assert _effects(home) == []
    assert not list((home / "cron" / "owner-manual").glob("*.md"))
    assert executions.list_executions(job_id=JOB_ID) == []


def test_hold_acknowledged_during_the_spawn_job_check_prevents_the_launch(pilot, monkeypatch):
    from agent import estop

    home, store, grant, _ = pilot
    before = store.read_bytes()
    load_jobs = jobs.load_jobs
    acknowledged = []

    def hold_while_the_spawn_reads_the_store(*args, **kwargs):
        # Only the spawn's check reads the store while the admitted run's limits are set.
        if owner_manual._script_limits.get() is not None and not acknowledged:
            acknowledged.append(estop.engage(reason="Synthetic hold"))  # `hermes pause`
            assert estop.is_engaged()
        return load_jobs(*args, **kwargs)

    monkeypatch.setattr(jobs, "load_jobs", hold_while_the_spawn_reads_the_store)
    key = str(uuid4())
    settled = _request(grant, key)

    assert len(acknowledged) == 1
    assert settled["status"] == "failed" and _request(grant, key) == settled
    assert executions.get_execution(settled["id"])["error"] == (
        "The manual run was stopped before its script started."
    )
    assert _effects(home) == []
    assert not list((home / "cron" / "owner-manual").glob("*.md"))
    assert store.read_bytes() == before
    assert jobs.get_job(JOB_ID)["next_run_at"] == SLOT.isoformat()
    assert executions.list_executions(job_id=JOB_ID) == []
    monkeypatch.setattr(jobs, "load_jobs", load_jobs)
    _set_due_clock(monkeypatch)
    assert scheduler.tick(verbose=False) == 0  # the hold defers the slot too
    assert store.read_bytes() == before
    assert estop.disengage()  # `hermes resume`
    assert scheduler.tick(verbose=False) == 1
    _assert_slot_fired_once()
    assert _effects(home) == ["started", "finished"]
    assert _request(grant, key, mode="status") == settled


def _write_edited_script(home):
    (home / "scripts" / "edited.py").write_text(
        "from pathlib import Path\n"
        "with (Path(__file__).parent.parent / 'effects').open('a') as f:\n"
        "    f.write('edited\\n')\n"
        "print('edited job output')\n"
    )
    return "edited.py"


@pytest.mark.parametrize("field", ["script", "workdir"])
def test_edit_before_spawn_settles_the_admitted_receipt_without_a_launch(pilot, monkeypatch, field):
    from hermes_cli.cron import cron_edit

    home, store, grant, start_worker = pilot
    (home / "workdir").mkdir()
    value = {"script": _write_edited_script(home), "workdir": str(home / "workdir")}[field]
    key = str(uuid4())
    manual = start_worker("stall", key)
    _wait_for(lambda: (home / "admitted").exists(), "durable manual receipt")
    claimed = _request(grant, key, mode="status")
    assert claimed["status"] == "claimed"
    # `hermes cron edit <job> --script edited.py` or `--workdir <dir>`
    assert cron_edit(Namespace(job_id=JOB_ID, **{field: value})) == 0
    assert jobs.get_job(JOB_ID)[field] == value
    edited = store.read_bytes()
    (home / "allow-launch").touch()

    settled = _finish_worker(manual)
    assert settled["id"] == claimed["id"] and settled["status"] == "failed"
    assert executions.get_execution(settled["id"])["error"] == (
        "The manual run was stopped before its script started."
    )
    assert _request(grant, key) == settled
    assert _effects(home) == []
    assert not list((home / "cron" / "owner-manual").glob("*.md"))
    assert store.read_bytes() == edited
    assert jobs.get_job(JOB_ID)["next_run_at"] == SLOT.isoformat()
    assert executions.list_executions(job_id=JOB_ID) == []

    runs = []
    run_script = scheduler._run_job_script

    def record_run(script_path, workdir=None, **kwargs):
        runs.append((script_path, workdir))
        return run_script(script_path, workdir=workdir, **kwargs)

    monkeypatch.setattr(scheduler, "_run_job_script", record_run)
    _set_due_clock(monkeypatch)
    assert scheduler.tick(verbose=False) == 1
    _assert_slot_fired_once()
    assert runs == [{"script": ("edited.py", None), "workdir": ("job.py", value)}[field]]
    assert _effects(home) == {"script": ["edited"], "workdir": ["started", "finished"]}[field]
    assert _request(grant, key, mode="status") == settled


@pytest.mark.parametrize(
    ("change", "status"),
    [
        ("multibyte_script", "failed"),
        ("nul_script", "failed"),
        ("empty_script", "failed"),
        ("missing_script", "failed"),
        ("multibyte_workdir", "failed"),
        ("nul_workdir", "failed"),
        ("cleared_workdir", "failed"),
        ("missing_workdir", "failed"),
        ("empty_workdir", "failed"),
        ("previous_record_cleared_workdir", "completed"),
    ],
)
def test_execution_input_changed_at_spawn_is_settled_without_a_launch(
    pilot, monkeypatch, change, status,
):
    home, store, grant, _ = pilot
    snapshot = json.loads(store.read_text())
    if change in ("cleared_workdir", "missing_workdir"):
        snapshot["jobs"][0]["workdir"] = str(home)  # admitted with an existing directory
        store.write_text(json.dumps(snapshot))
    field, value = {
        "multibyte_script": ("script", "jöb ⏸ 停止.py"),
        "nul_script": ("script", "job\x00.py"),
        "empty_script": ("script", ""),
        "missing_script": ("script", None),
        "multibyte_workdir": ("workdir", str(home / "wörk ⏸ 停止")),
        "nul_workdir": ("workdir", str(home) + "\x00"),
        "cleared_workdir": ("workdir", None),  # `hermes cron edit --workdir ""` stores None
        "missing_workdir": ("workdir", None),
        "empty_workdir": ("workdir", ""),
        # The previous version stored no workdir key; None is the same input.
        "previous_record_cleared_workdir": ("workdir", None),
    }[change]
    mark_running = executions.mark_execution_running
    edited = []

    def change_after_admission(execution_id):
        record = mark_running(execution_id)
        if change.startswith("missing"):
            del snapshot["jobs"][0][field]
        else:
            snapshot["jobs"][0][field] = value
        store.write_text(json.dumps(snapshot))
        edited.append(store.read_bytes())
        return record

    monkeypatch.setattr(executions, "mark_execution_running", change_after_admission)
    key = str(uuid4())
    settled = _request(grant, key)

    assert settled["status"] == status and _request(grant, key) == settled
    artifacts = list((home / "cron" / "owner-manual").glob("*.md"))
    if status == "failed":
        assert executions.get_execution(settled["id"])["error"] == (
            "The manual run was stopped before its script started."
        )
        assert _effects(home) == [] and artifacts == []
    else:
        assert _effects(home) == ["started", "finished"] and len(artifacts) == 1
    assert store.read_bytes() == edited[0]
    assert jobs.get_job(JOB_ID)["next_run_at"] == SLOT.isoformat()
    assert executions.list_executions(job_id=JOB_ID) == []


def test_edit_waiting_for_the_spawn_lock_lands_after_the_launch(pilot, monkeypatch):
    from hermes_cli.cron import cron_edit

    home, store, grant, _ = pilot
    script = _write_edited_script(home)
    load_jobs = jobs.load_jobs
    editors, results = [], []

    def edit_while_the_spawn_holds_the_lock(*args, **kwargs):
        # Only the spawn's check reads the store while the admitted run's limits are set.
        if owner_manual._script_limits.get() is not None and not editors:
            editor = threading.Thread(
                target=lambda: results.append(cron_edit(Namespace(job_id=JOB_ID, script=script))),
            )
            editors.append(editor)
            editor.start()
            editor.join(timeout=0.5)
            assert editor.is_alive() and results == []  # the edit waits for the jobs lock
        return load_jobs(*args, **kwargs)

    monkeypatch.setattr(jobs, "load_jobs", edit_while_the_spawn_holds_the_lock)
    receipt = _request(grant, str(uuid4()))
    editors[0].join(timeout=15)

    assert results == [0] and receipt["status"] == "completed"
    assert _effects(home) == ["started", "finished"]  # launched with the inputs it was checked with
    monkeypatch.setattr(jobs, "load_jobs", load_jobs)
    assert jobs.get_job(JOB_ID)["script"] == script
    assert jobs.get_job(JOB_ID)["next_run_at"] == SLOT.isoformat()
    assert executions.list_executions(job_id=JOB_ID) == []
    _set_due_clock(monkeypatch)
    assert scheduler.tick(verbose=False) == 1
    _assert_slot_fired_once()
    assert _effects(home) == ["started", "finished", "edited"]


def _admit_where_script(home, store, workdir):
    """Admit a synthetic script that records the folder it runs in; also write the edit targets."""
    (home / "scripts" / "where.py").write_text(
        "import os\n"
        "from pathlib import Path\n"
        "with (Path(__file__).parent.parent / 'effects').open('a') as f:\n"
        "    f.write('where.py in ' + os.getcwd() + '\\n')\n"
        "print('where job output')\n"
    )
    snapshot = json.loads(store.read_text())
    snapshot["jobs"][0]["script"] = "where.py"
    if workdir is not None:
        workdir.mkdir()
        snapshot["jobs"][0]["workdir"] = str(workdir)
    store.write_text(json.dumps(snapshot))
    _write_edited_script(home)
    (home / "edited-dir").mkdir()


# `hermes cron <command>` for each writer: its arguments, its failure and success words.
_CLI_WRITERS = {
    "script": ({"cron_command": "edit", "script": "edited.py"}, "update", "Updated"),
    "workdir": ({"cron_command": "edit", "workdir": "edited-dir"}, "update", "Updated"),
    "pause": ({"cron_command": "pause"}, "pause", "Paused"),
    "remove": ({"cron_command": "remove"}, "remove", "Removed"),
}


def _cli_write(home, writer):
    from hermes_cli.cron import cron_command

    args = dict(_CLI_WRITERS[writer][0])
    if "workdir" in args:
        args["workdir"] = str(home / args["workdir"])
    return cron_command(Namespace(job_id=JOB_ID, **args))


def _writer_saved(home, writer):
    job = jobs.get_job(JOB_ID)
    if writer == "remove":
        return job is None
    return {
        "script": job["script"] == "edited.py",
        "workdir": job.get("workdir") == str(home / "edited-dir"),
        "pause": job["state"] == "paused" and job["enabled"] is False,
    }[writer]


def _jobs_file_lock_is_held(home):
    # A new open file description contends for the flock as another process would.
    with open(home / "cron" / ".jobs.lock", "a+") as probe:
        try:
            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


@pytest.mark.parametrize(
    ("writer", "admitted"),
    [
        ("script", "admitted-dir"),
        ("workdir", "admitted-dir"),
        ("pause", "admitted-dir"),
        ("remove", "admitted-dir"),
        # The previous version's record has no workdir key; its script runs in the scripts folder.
        ("workdir", None),
    ],
    ids=["script", "workdir", "pause", "remove", "workdir-previous-record"],
)
def test_writer_blocked_by_the_launch_saves_nothing_and_reports_failure(
    pilot, monkeypatch, capsys, writer, admitted,
):
    home, store, grant, start_worker = pilot
    _admit_where_script(home, store, home / admitted if admitted else None)
    key = str(uuid4())
    manual = start_worker("hold-read", key)
    # The launch has compared the job and reads the hold last, holding the jobs file lock.
    _wait_for(lambda: (home / "reading-hold").exists(), "the launch's last read before the spawn")
    running = _request(grant, key, mode="status")
    assert running["status"] == "running"
    before = store.read_bytes()
    _, action, verb = _CLI_WRITERS[writer]
    # Only this process, the CLI's, waits 1 s for the jobs lock; the launch keeps its 30 s.
    monkeypatch.setattr(jobs, "_JOBS_LOCK_TIMEOUT_SECONDS", 1.0)
    capsys.readouterr()

    assert _cli_write(home, writer) == 1
    out = capsys.readouterr().out
    assert f"Failed to {action} job: Cron jobs file lock is unavailable" in out
    assert f"{verb} job" not in out
    assert store.read_bytes() == before
    assert _jobs_file_lock_is_held(home) and manual.poll() is None
    assert _effects(home) == []

    (home / "allow-launch").touch()
    settled = _finish_worker(manual)
    assert settled["id"] == running["id"] and settled["status"] == "completed"
    assert _request(grant, key) == settled
    assert _effects(home) == [f"where.py in {home / admitted if admitted else home / 'scripts'}"]
    assert store.read_bytes() == before
    assert jobs.get_job(JOB_ID)["next_run_at"] == SLOT.isoformat()
    assert executions.list_executions(job_id=JOB_ID) == []

    assert _cli_write(home, writer) == 0  # the same command once the launch has released the lock
    assert f"{verb} job" in capsys.readouterr().out
    assert _writer_saved(home, writer)


@pytest.mark.parametrize("writer", ["script", "workdir", "pause", "remove"])
def test_writer_saved_before_the_final_check_settles_the_receipt_without_a_launch(
    pilot, monkeypatch, writer,
):
    home, store, grant, start_worker = pilot
    _admit_where_script(home, store, home / "admitted-dir")
    key = str(uuid4())
    manual = start_worker("stall", key)
    _wait_for(lambda: (home / "admitted").exists(), "durable manual receipt")
    claimed = _request(grant, key, mode="status")
    assert claimed["status"] == "claimed"
    monkeypatch.setattr(jobs, "_JOBS_LOCK_TIMEOUT_SECONDS", 1.0)  # as above; the lock is free here
    assert _cli_write(home, writer) == 0 and _writer_saved(home, writer)
    saved = store.read_bytes()
    (home / "allow-launch").touch()

    settled = _finish_worker(manual)
    assert settled["id"] == claimed["id"] and settled["status"] == "failed"
    assert executions.get_execution(settled["id"])["error"] == (
        "The manual run was stopped before its script started."
    )
    assert _request(grant, key) == settled
    assert _effects(home) == [] and not list((home / "cron" / "owner-manual").glob("*.md"))
    assert store.read_bytes() == saved
    if writer != "remove":
        assert jobs.get_job(JOB_ID)["next_run_at"] == SLOT.isoformat()
    assert executions.list_executions(job_id=JOB_ID) == []


_LOCKED_WRITERS = {
    "edit": lambda: jobs.update_job(JOB_ID, {"script": "edited.py"}),
    "empty_update": lambda: jobs.update_job(JOB_ID, {}),
    "bookkeeping_with_edit": lambda: jobs.update_job(
        JOB_ID, {"last_delivery_error": "x", "workdir": None},
    ),
    "missing_job": lambda: jobs.update_job("000000000000", {"script": "edited.py"}),
    "pause": lambda: jobs.pause_job(JOB_ID),
    "resume": lambda: jobs.resume_job(JOB_ID),
    "trigger": lambda: jobs.trigger_job(JOB_ID),  # refused before its read of the owner runs
    "remove": lambda: jobs.remove_job(JOB_ID),
}


@pytest.mark.parametrize(
    "failure", ["contended", "zero_wait", "negative_wait", "unopenable_lock_file", "flock_error"],
)
@pytest.mark.parametrize("writer", list(_LOCKED_WRITERS))
def test_job_definition_writer_saves_nothing_without_the_jobs_file_lock(
    pilot, monkeypatch, writer, failure,
):
    home, store, _, _ = pilot
    lock_path = home / "cron" / ".jobs.lock"
    wait = {"zero_wait": 0.0, "negative_wait": -1.0}.get(failure, 0.2)
    monkeypatch.setattr(jobs, "_JOBS_LOCK_TIMEOUT_SECONDS", wait)
    if failure == "unopenable_lock_file":
        lock_path.mkdir()
    if failure == "flock_error":
        def no_locks(_fd, _operation):
            raise OSError(errno.ENOLCK, "No locks available")

        monkeypatch.setattr(jobs, "fcntl", SimpleNamespace(
            flock=no_locks, LOCK_EX=fcntl.LOCK_EX, LOCK_NB=fcntl.LOCK_NB, LOCK_UN=fcntl.LOCK_UN,
        ))
    before = store.read_bytes()
    with contextlib.ExitStack() as stack:
        if failure in ("contended", "zero_wait", "negative_wait"):
            holder = stack.enter_context(open(lock_path, "a+"))
            fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(OSError, match="^Cron jobs file lock is unavailable$"):
            _LOCKED_WRITERS[writer]()
    assert store.read_bytes() == before


def test_writers_of_a_missing_job_save_nothing_while_the_lock_is_held(pilot, monkeypatch):
    home, store, _, _ = pilot
    monkeypatch.setattr(jobs, "_JOBS_LOCK_TIMEOUT_SECONDS", 0.2)
    before = store.read_bytes()
    with open(home / "cron" / ".jobs.lock", "a+") as holder:
        fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert jobs.pause_job("000000000000") is None
        assert jobs.remove_job("000000000000") is False
        assert jobs.update_job("000000000000", {"last_delivery_error": "x"}) is None
    assert store.read_bytes() == before


@pytest.mark.parametrize(
    ("field", "value", "saved"),
    [
        ("script", "jöb ⏸ 停止.py", True),
        ("workdir", "wörk ⏸ 停止", True),
        ("script", "job\x00.py", False),
        ("workdir", "wörk\x00", False),
    ],
    ids=["multibyte_script", "multibyte_workdir", "nul_script", "nul_workdir"],
)
def test_cli_edit_refused_for_the_lock_saves_no_multibyte_or_nul_text(
    pilot, monkeypatch, capsys, field, value, saved,
):
    from hermes_cli.cron import cron_command

    home, store, _, _ = pilot
    if field == "workdir":
        value = str(home / value)
    if saved:
        if field == "script":
            (home / "scripts" / value).write_text("print('multibyte')\n")
        else:
            Path(value).mkdir()
    args = Namespace(cron_command="edit", job_id=JOB_ID, **{field: value})
    before = store.read_bytes()
    monkeypatch.setattr(jobs, "_JOBS_LOCK_TIMEOUT_SECONDS", 0.2)
    with open(home / "cron" / ".jobs.lock", "a+") as holder:
        fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert cron_command(args) == 1
    out = capsys.readouterr().out
    assert "Updated job" not in out and store.read_bytes() == before
    if saved:
        assert "Failed to update job: Cron jobs file lock is unavailable" in out

    assert cron_command(args) == (0 if saved else 1)  # the lock is free
    assert (jobs.get_job(JOB_ID).get(field) == value) is saved


_BUSY = "The automation store is busy. Try again in a moment."


@pytest.mark.parametrize(
    ("case", "command", "outcome"),
    [
        ("zero_wait", f"cron pause {JOB_ID}", _BUSY),
        ("negative_wait", f"cron run {JOB_ID}", _BUSY),
        ("multibyte_name", "cron resume 'Synthetic ⏸ 停止'", _BUSY),
        ("missing_job", "cron pause 000000000000", "Job not found: 000000000000"),
        # Every other error keeps today's behavior: it leaves the console's execute.
        ("write_fails_after_open", f"cron pause {JOB_ID}", (OSError, "No space left on device")),
        ("empty_error", f"cron run {JOB_ID}", (OSError, "^$")),
        ("lock_text_with_nul", f"cron pause {JOB_ID}", (OSError, "unavailable\x00 ⏸$")),
        ("read_raises", f"cron run {JOB_ID}", (RuntimeError, "Failed to read cron database")),
    ],
    ids=[
        "zero_wait", "negative_wait", "multibyte_name", "missing_job", "write_fails",
        "empty_error", "lock_text_nul", "read_raises",
    ],
)
def test_console_reports_only_the_jobs_lock_error_as_busy(pilot, monkeypatch, case, command, outcome):
    from hermes_cli.console_engine import HermesConsoleEngine

    home, store, _, _ = pilot
    snapshot = json.loads(store.read_text())
    snapshot["jobs"][0]["name"] = "Synthetic ⏸ 停止"
    store.write_text(json.dumps(snapshot, ensure_ascii=False))
    before = store.read_bytes()
    monkeypatch.setattr(
        jobs, "_JOBS_LOCK_TIMEOUT_SECONDS", {"zero_wait": 0.0, "negative_wait": -1.0}.get(case, 0.2),
    )
    save_error = {
        "write_fails_after_open": OSError(errno.ENOSPC, "No space left on device"),
        "empty_error": OSError(),
        "lock_text_with_nul": OSError("Cron jobs file lock is unavailable\x00 ⏸"),
    }.get(case)
    if save_error is not None:
        def failed_replace(*_args):
            raise save_error

        monkeypatch.setattr(jobs, "atomic_replace", failed_replace)
    if case == "read_raises":
        def unreadable(_path):
            raise OSError(errno.EIO, "Input/output error")

        monkeypatch.setattr(jobs, "_parse_jobs_file", unreadable)
    engine = HermesConsoleEngine()
    with contextlib.ExitStack() as stack:
        if isinstance(outcome, str):
            holder = stack.enter_context(open(home / "cron" / ".jobs.lock", "a+"))
            fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)
            result = engine.execute(command, confirmed=True)
            assert (result.status, result.output) == ("error", outcome)
            assert engine.execute("history").status == "ok"
        else:
            with pytest.raises(outcome[0], match=outcome[1]):
                engine.execute(command, confirmed=True)
    assert store.read_bytes() == before


@contextlib.contextmanager
def _lock_held_by_another_process(home):
    holder = subprocess.Popen(
        [
            sys.executable, "-c",
            "import fcntl, sys\n"
            "lock = open(sys.argv[1], 'a+')\n"
            "fcntl.flock(lock, fcntl.LOCK_EX)\n"
            "print('held', flush=True)\n"
            "sys.stdin.read()\n",
            str(home / "cron" / ".jobs.lock"),
        ],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    )
    try:
        assert holder.stdout.readline() == "held\n"
        yield
    finally:
        holder.communicate(input="", timeout=10)


def _write_old_store(store, form, *, empty=False):
    """Save the pilot job as an earlier version could leave it; return the bytes."""
    job = json.loads(store.read_text())["jobs"][0]
    if form == "bare_array":
        job["name"] = "Synthetic ⏸ 停止"
        text = json.dumps([] if empty else [job], ensure_ascii=False)
    else:
        # Raw NUL and TAB inside strings: only json.loads(strict=False) reads them.
        job["name"] = "Synthetic\x00⏸\t停止"
        payload = {"jobs": [], "note": "\x00\t"} if empty else {"jobs": [job]}
        text = json.dumps(payload, ensure_ascii=False).replace("\\u0000", "\x00").replace("\\t", "\t")
    store.write_text(text, encoding="utf-8")
    data, used_strict_fallback = jobs._parse_jobs_file(store)
    assert (type(data), used_strict_fallback) == (
        (list, False) if form == "bare_array" else (dict, True)
    )
    return store.read_bytes()


@pytest.mark.parametrize(
    ("command", "form", "case"),
    [
        (f"cron pause {JOB_ID}", "bare_array", "timeout"),
        ("cron resume 'Synthetic ⏸ 停止'", "bare_array", "timeout"),
        (f"cron run {JOB_ID}", "bare_array", "timeout"),
        (f"cron pause {JOB_ID}", "control_char", "timeout"),
        (f"cron resume {JOB_ID}", "control_char", "timeout"),
        (f"cron run {JOB_ID}", "control_char", "timeout"),
        (f"cron run {JOB_ID}", "bare_array", "zero_wait"),
        (f"cron resume {JOB_ID}", "control_char", "negative_wait"),
        (f"cron pause {JOB_ID}", "bare_array", "write_fails_after_open"),
        (f"cron run {JOB_ID}", "control_char", "write_fails_after_open"),
    ],
    ids=[
        "pause_bare_array", "resume_by_name_bare_array", "run_bare_array",
        "pause_control_char", "resume_control_char", "run_control_char",
        "run_zero_wait", "resume_negative_wait", "pause_write_fails", "run_write_fails",
    ],
)
def test_console_busy_with_an_old_store_rewrites_nothing(pilot, monkeypatch, command, form, case):
    from hermes_cli.console_engine import HermesConsoleEngine

    home, store, _, _ = pilot
    before = _write_old_store(store, form)
    monkeypatch.setattr(
        jobs, "_JOBS_LOCK_TIMEOUT_SECONDS", {"zero_wait": 0.0, "negative_wait": -1.0}.get(case, 0.2),
    )
    if case == "write_fails_after_open":
        def failed_replace(*_args):
            raise OSError(errno.ENOSPC, "No space left on device")

        monkeypatch.setattr(jobs, "atomic_replace", failed_replace)
    engine = HermesConsoleEngine()
    with _lock_held_by_another_process(home):
        result = engine.execute(command, confirmed=True)
        assert (result.status, result.output) == ("error", _BUSY)
        assert store.read_bytes() == before
        assert engine.execute("history").status == "ok"
    assert store.read_bytes() == before


_OLD_STORE_WRITERS = {
    "remove": lambda: jobs.remove_job(JOB_ID),
    "edit": lambda: jobs.update_job(jobs.resolve_job_ref(JOB_ID)["id"], {"script": "edited.py"}),
}


@pytest.mark.parametrize("wait", [0.2, 0.0, -1.0], ids=["timeout", "zero_wait", "negative_wait"])
@pytest.mark.parametrize("form", ["bare_array", "control_char"])
@pytest.mark.parametrize("writer", list(_OLD_STORE_WRITERS))
def test_writer_of_an_old_store_rewrites_nothing_without_the_jobs_file_lock(
    pilot, monkeypatch, writer, form, wait,
):
    home, store, _, _ = pilot
    before = _write_old_store(store, form)
    monkeypatch.setattr(jobs, "_JOBS_LOCK_TIMEOUT_SECONDS", wait)
    with _lock_held_by_another_process(home):
        with pytest.raises(OSError, match="^Cron jobs file lock is unavailable$"):
            _OLD_STORE_WRITERS[writer]()
    assert store.read_bytes() == before


@pytest.mark.parametrize("form", ["bare_array", "control_char"])
def test_cli_edit_of_an_old_store_rewrites_nothing_while_the_lock_is_held(
    pilot, monkeypatch, capsys, form,
):
    home, store, _, _ = pilot
    _write_edited_script(home)
    before = _write_old_store(store, form)
    monkeypatch.setattr(jobs, "_JOBS_LOCK_TIMEOUT_SECONDS", 0.2)
    with _lock_held_by_another_process(home):
        assert _cli_write(home, "script") == 1
    assert "Failed to update job: Cron jobs file lock is unavailable" in capsys.readouterr().out
    assert store.read_bytes() == before


def test_console_run_during_an_owner_run_reports_busy_while_the_lock_is_held(pilot, monkeypatch):
    from hermes_cli.console_engine import HermesConsoleEngine

    home, store, _, start_worker = pilot
    (home / "hold-script").touch()
    child = start_worker("start", str(uuid4()), drop_response=True)
    _wait_for(lambda: _effects(home) == ["started"], "manual script did not start")
    before = store.read_bytes()
    monkeypatch.setattr(jobs, "_JOBS_LOCK_TIMEOUT_SECONDS", 0.2)
    engine = HermesConsoleEngine()
    with _lock_held_by_another_process(home):
        result = engine.execute(f"cron run {JOB_ID}", confirmed=True)
        assert (result.status, result.output) == ("error", _BUSY)
        assert engine.execute("history").status == "ok"
    # Without contention the active-run guard answers as before.
    result = engine.execute(f"cron run {JOB_ID}", confirmed=True)
    assert (result.status, result.output) == ("error", f"Job not found: {JOB_ID}")
    assert store.read_bytes() == before
    (home / "release-script").touch()
    assert _finish_worker(child) is None
    assert jobs.get_job(JOB_ID)["next_run_at"] == SLOT.isoformat()


def test_console_run_with_an_unreadable_ledger_reports_busy_while_the_lock_is_held(
    pilot, monkeypatch,
):
    from hermes_cli.console_engine import HermesConsoleEngine

    home, store, _, _ = pilot
    executions._owner_manual_dir().mkdir(parents=True, exist_ok=True)
    executions._ledger_path().write_bytes(b"not a ledger \x00 \xe2\x8f\xb8\n" * 64)  # its read raises
    before = store.read_bytes()
    monkeypatch.setattr(jobs, "_JOBS_LOCK_TIMEOUT_SECONDS", 0.2)
    engine = HermesConsoleEngine()
    with _lock_held_by_another_process(home):
        result = engine.execute(f"cron run {JOB_ID}", confirmed=True)
        assert (result.status, result.output) == ("error", _BUSY)
        assert engine.execute("history").status == "ok"
    assert store.read_bytes() == before


@pytest.mark.parametrize("section", ["load_under_the_lock", "pause"])
@pytest.mark.parametrize("form", ["bare_array", "control_char"])
def test_old_store_is_repaired_only_under_the_jobs_file_lock(pilot, form, section):
    _, store, _, _ = pilot
    before = _write_old_store(store, form)
    found = []
    reader = threading.Thread(target=lambda: found.append(jobs.resolve_job_ref(JOB_ID)))
    reader.start()  # a thread that never held the jobs lock
    reader.join()
    assert found[0]["id"] == JOB_ID == jobs.resolve_job_ref(JOB_ID)["id"]
    assert [job["id"] for job in jobs.load_jobs()] == [JOB_ID]
    assert store.read_bytes() == before  # a lookup outside a locked section writes nothing
    if section == "pause":
        assert jobs.pause_job(JOB_ID)["state"] == "paused"
    else:
        with jobs._jobs_lock(require_file=True):
            assert [job["id"] for job in jobs.load_jobs()] == [JOB_ID]
    data, used_strict_fallback = jobs._parse_jobs_file(store)
    assert isinstance(data, dict) and used_strict_fallback is False
    assert data["jobs"][0]["name"] == {
        "bare_array": "Synthetic ⏸ 停止", "control_char": "Synthetic\x00⏸\t停止",
    }[form]


@pytest.mark.parametrize("contended", [True, False], ids=["lock_held", "lock_free"])
@pytest.mark.parametrize(
    ("form", "empty", "command"),
    [
        ("bare_array", False, "cron pause 000000000000"),
        ("control_char", False, "cron run 000000000000"),
        ("bare_array", True, f"cron run {JOB_ID}"),
        ("control_char", True, f"cron resume {JOB_ID}"),
    ],
    ids=["missing_bare_array", "missing_control_char", "empty_bare_array", "empty_control_char"],
)
def test_console_reports_a_missing_job_in_an_old_store_and_rewrites_nothing(
    pilot, monkeypatch, form, empty, command, contended,
):
    from hermes_cli.console_engine import HermesConsoleEngine

    home, store, _, _ = pilot
    before = _write_old_store(store, form, empty=empty)
    monkeypatch.setattr(jobs, "_JOBS_LOCK_TIMEOUT_SECONDS", 0.2)
    engine = HermesConsoleEngine()
    with contextlib.ExitStack() as stack:
        if contended:
            stack.enter_context(_lock_held_by_another_process(home))
        result = engine.execute(command, confirmed=True)
    assert (result.status, result.output) == ("error", f"Job not found: {command.split()[-1]}")
    assert store.read_bytes() == before


@pytest.mark.parametrize("form", ["bare_array", "control_char"])
def test_degraded_bookkeeping_still_saves_an_old_store(pilot, monkeypatch, form):
    home, store, _, _ = pilot
    _write_old_store(store, form)
    monkeypatch.setattr(jobs, "_JOBS_LOCK_TIMEOUT_SECONDS", 0.2)
    with _lock_held_by_another_process(home):
        jobs.update_job(JOB_ID, {"last_delivery_error": "x ⏸"})
    data, used_strict_fallback = jobs._parse_jobs_file(store)
    assert isinstance(data, dict) and used_strict_fallback is False
    assert data["jobs"][0]["last_delivery_error"] == "x ⏸"


@pytest.mark.parametrize("wait", [0.2, 0.0, -1.0], ids=["timeout", "zero_wait", "negative_wait"])
def test_scheduler_sections_and_bookkeeping_keep_the_degraded_fallback(
    pilot, monkeypatch, caplog, wait,
):
    from cron.monitor import _persist_monitor_state
    from cron.scheduler_delivery import _record_delivery_verification

    home, store, _, _ = pilot
    monkeypatch.setattr(jobs, "_JOBS_LOCK_TIMEOUT_SECONDS", wait)
    _set_due_clock(monkeypatch)
    receipts = {"bot_chat:1": {"status": "queued"}}
    with open(home / "cron" / ".jobs.lock", "a+") as holder, caplog.at_level("ERROR", "cron.jobs"):
        fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)
        entered = False
        with jobs._jobs_lock():  # a scheduler section, as #60703 keeps it
            entered = True
        assert entered
        # The scheduler's bookkeeping callers, unchanged, still save without the file lock.
        _persist_monitor_state(JOB_ID, "hash ⏸ 停止", "output")
        _record_delivery_verification(
            {"id": JOB_ID, "_bot_chat_delivery_receipts": receipts}, ["telegram:1"],
        )
        assert jobs.update_job(JOB_ID, {"last_delivery_error": "délivery\x00"}) is not None
        job = jobs.get_job(JOB_ID)
        assert job["monitor_state"]["last_output_hash"] == "hash ⏸ 停止"
        assert job["last_delivery_unverified"] == ["telegram:1"]
        assert job["last_delivery_queued"] == receipts
        assert job["last_delivery_error"] == "délivery\x00"
        assert job["next_run_at"] == SLOT.isoformat() and job["script"] == "job.py"
        # The due tick still fires the slot with every jobs section degraded.
        assert scheduler.tick(verbose=False) == 1
        assert _effects(home) == ["started", "finished"]
    assert any("Timed out" in record.message for record in caplog.records)
    _assert_slot_fired_once()


def test_scheduler_auto_pause_is_saved_only_under_the_jobs_file_lock(pilot, monkeypatch):
    from cron.scheduler_prompt import _block_and_pause_job

    home, store, _, _ = pilot
    monkeypatch.setattr(jobs, "_JOBS_LOCK_TIMEOUT_SECONDS", 0.2)
    before = store.read_bytes()
    with open(home / "cron" / ".jobs.lock", "a+") as holder:
        fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # The run still fails closed; the pause waits for a tick that can take the lock.
        assert _block_and_pause_job(JOB_ID, "Synthetic pilot", "unrunnable")[0] is False
    assert store.read_bytes() == before
    assert _block_and_pause_job(JOB_ID, "Synthetic pilot", "unrunnable")[0] is False
    assert jobs.get_job(JOB_ID)["state"] == "paused"


def test_legacy_ledger_rows_keep_their_scheduled_history(pilot):
    home, _, grant, _ = pilot
    with sqlite3.connect(home / "cron" / "executions.db") as conn:
        conn.execute(
            """CREATE TABLE executions (
                id TEXT PRIMARY KEY, job_id TEXT NOT NULL, source TEXT NOT NULL,
                process_id TEXT NOT NULL, pid INTEGER NOT NULL, process_started_at INTEGER,
                status TEXT NOT NULL, claimed_at TEXT NOT NULL, started_at TEXT,
                finished_at TEXT, error TEXT
            )"""
        )
        conn.execute(
            """INSERT INTO executions (id, job_id, source, process_id, pid, status, claimed_at)
               VALUES ('prior', ?, 'builtin', 'old-owner', 1, 'completed', ?)""",
            (JOB_ID, BEFORE.isoformat()),
        )
    receipt = _request(grant, str(uuid4()))

    assert receipt["status"] == "completed"
    assert [row["id"] for row in executions.list_executions(job_id=JOB_ID)] == ["prior"]
    assert executions.get_execution("prior")["scheduled_instant"] is None
    assert "owner_request_digest" not in executions.get_execution("prior")


def test_unfinished_ledger_write_is_settled_without_blocking_the_slot(pilot, monkeypatch):
    home, store, grant, _ = pilot
    key = str(uuid4())
    before = store.read_bytes()

    def finish_fails(*_args, **_kwargs):
        raise sqlite3.OperationalError("disk I/O error")

    with monkeypatch.context() as scoped:
        scoped.setattr(executions, "finish_execution", finish_fails)
        with pytest.raises(OwnerRunNowRefused, match="^unavailable$"):
            _request(grant, key)
    running = _request(grant, key, mode="status")
    assert running["status"] == "running"
    assert _effects(home) == ["started", "finished"] and store.read_bytes() == before
    parent = os.getpid()
    with monkeypatch.context() as forked:
        # A forked child inherits the process token but never settles its parent's attempt.
        forked.setattr(os, "getpid", lambda: parent + 1)
        assert executions.recover_interrupted_executions() == 0

    _set_due_clock(monkeypatch)
    assert scheduler.tick(verbose=False) == 1
    settled = _request(grant, key)
    assert settled["id"] == running["id"] and settled["status"] == "unknown"
    _assert_slot_fired_once()
    assert _effects(home) == ["started", "finished"] * 2


@pytest.mark.parametrize("failure", ["raises", "not_claimed"])
def test_unstarted_manual_claim_is_settled_without_a_launch(pilot, monkeypatch, failure):
    home, store, grant, _ = pilot
    key = str(uuid4())
    before = store.read_bytes()

    def start_fails(_execution_id):
        if failure == "raises":
            raise sqlite3.OperationalError("database is locked")
        return None

    with monkeypatch.context() as scoped:
        scoped.setattr(executions, "mark_execution_running", start_fails)
        with pytest.raises(OwnerRunNowRefused, match="^unavailable$"):
            _request(grant, key)
    claimed = _request(grant, key, mode="status")
    assert claimed["status"] == "claimed"
    assert _effects(home) == [] and store.read_bytes() == before

    _set_due_clock(monkeypatch)
    assert scheduler.tick(verbose=False) == 1
    settled = _request(grant, key)
    assert settled["id"] == claimed["id"] and settled["status"] == "unknown"
    assert settled["started_at"] is None
    _assert_slot_fired_once()
    assert _effects(home) == ["started", "finished"]


@pytest.mark.parametrize("pid", [0, -1], ids=["zero-pid", "negative-pid"])
def test_manual_row_with_zero_or_negative_pid_waits_for_next_process(pilot, monkeypatch, pid):
    home, store, grant, _ = pilot
    key = str(uuid4())
    before = store.read_bytes()

    def start_fails(_execution_id):
        raise sqlite3.OperationalError("database is locked")

    with monkeypatch.context() as scoped:
        scoped.setattr(executions, "mark_execution_running", start_fails)
        with pytest.raises(OwnerRunNowRefused, match="^unavailable$"):
            _request(grant, key)
    claimed = _request(grant, key, mode="status")
    with sqlite3.connect(home / "cron" / "executions.db") as conn:
        conn.execute("UPDATE executions SET pid=? WHERE id=?", (pid, claimed["id"]))
    assert executions.recover_interrupted_executions() == 0
    other = str(uuid4())
    with pytest.raises(OwnerRunNowRefused, match="^busy$"):
        _request(grant, other)
    assert _request(grant, other, mode="status") is None
    _set_due_clock(monkeypatch)
    assert scheduler.tick(verbose=False) == 0
    assert _request(grant, key, mode="status") == claimed
    assert _effects(home) == [] and store.read_bytes() == before

    monkeypatch.setattr(executions, "_PROCESS_ID", uuid4().hex)  # the next scheduler process
    assert scheduler.tick(verbose=False) == 1
    settled = _request(grant, key)
    assert settled["id"] == claimed["id"] and settled["status"] == "unknown"
    _assert_slot_fired_once()
    assert _effects(home) == ["started", "finished"]


def test_killed_forked_worker_is_settled_by_the_surviving_scheduler(pilot, monkeypatch):
    home, store, grant, _ = pilot
    key = str(uuid4())
    before = store.read_bytes()
    child = os.fork()
    if child == 0:  # a tracked worker forked from the scheduler keeps its process token
        try:
            executions.mark_execution_running = lambda _: signal.raise_signal(signal.SIGKILL)
            _request(grant, key)
        finally:
            os._exit(1)
    _, status = os.waitpid(child, 0)
    assert os.WIFSIGNALED(status) and os.WTERMSIG(status) == signal.SIGKILL
    claimed = _request(grant, key, mode="status")
    assert claimed["status"] == "claimed" and claimed["started_at"] is None
    with sqlite3.connect(home / "cron" / "executions.db") as conn:
        owner = conn.execute(
            "SELECT process_id, pid FROM executions WHERE id=?", (claimed["id"],),
        ).fetchone()
    assert owner == (executions._PROCESS_ID, child)
    assert store.read_bytes() == before

    _set_due_clock(monkeypatch)
    assert scheduler.tick(verbose=False) == 1
    settled = _request(grant, key)
    assert settled["id"] == claimed["id"] and settled["status"] == "unknown"
    assert settled["started_at"] is None
    _assert_slot_fired_once()
    assert _effects(home) == ["started", "finished"]
    assert scheduler.tick(verbose=False) == 0 and _effects(home) == ["started", "finished"]


@pytest.mark.parametrize(
    "identity, settles",
    [
        ("live", False), ("unreadable_start", False), ("no_start", False), ("text_pid", False),
        ("empty_pid", False), ("reused_pid", True), ("child_lock_held", True),
    ],
)
def test_same_token_row_of_another_pid_needs_proof_of_death(pilot, monkeypatch, identity, settles):
    home, store, grant, _ = pilot
    key = str(uuid4())
    before = store.read_bytes()

    def start_fails(_execution_id):
        raise sqlite3.OperationalError("database is locked")

    with monkeypatch.context() as scoped:
        scoped.setattr(executions, "mark_execution_running", start_fails)
        with pytest.raises(OwnerRunNowRefused, match="^unavailable$"):
            _request(grant, key)
    claimed = _request(grant, key, mode="status")
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        started = executions._process_start_time(other.pid)
        assert started is not None
        if identity in ("reused_pid", "child_lock_held"):
            started += 1  # the recorded worker started at another time: that PID was reused
        elif identity == "no_start":
            started = None  # no start time was recorded for the worker
        pid = {"text_pid": "not a pid ⏸\x00", "empty_pid": ""}.get(identity, other.pid)
        with sqlite3.connect(home / "cron" / "executions.db") as conn:
            conn.execute(
                "UPDATE executions SET pid=?, process_started_at=? WHERE id=?",
                (pid, started, claimed["id"]),
            )
        if identity == "unreadable_start":
            monkeypatch.setattr(executions, "_process_start_time", lambda _pid: None)
        _set_due_clock(monkeypatch)
        with executions._try_exclusive_file(executions._owner_manual_lock_path(JOB_ID)) as held:
            assert held is not None
            if identity == "child_lock_held":
                assert executions.recover_interrupted_executions() == 0
                assert scheduler.tick(verbose=False) == 0
        assert executions.recover_interrupted_executions() == int(settles)
        assert scheduler.tick(verbose=False) == int(settles)
    finally:
        other.kill()
        other.wait()
    settled = _request(grant, key)
    assert settled["id"] == claimed["id"]
    if settles:
        assert settled["status"] == "unknown"
        _assert_slot_fired_once()
        assert _effects(home) == ["started", "finished"]
    else:
        assert settled == claimed
        assert _effects(home) == [] and store.read_bytes() == before


def test_surviving_descendant_defers_the_slot_until_it_exits(pilot, monkeypatch):
    home, store, grant, _ = pilot
    (home / "scripts" / "job.py").write_text(
        "import os\n"
        "import time\n"
        "from pathlib import Path\n"
        "home = Path(__file__).parent.parent\n"
        "with (home / 'effects').open('a') as f:\n"
        "    f.write('started\\n')\n"
        "if os.fork() == 0:\n"
        "    os.setsid()\n"
        "    null = os.open(os.devnull, os.O_RDWR)\n"
        "    for fd in (0, 1, 2):\n"
        "        os.dup2(null, fd)\n"
        "    deadline = time.monotonic() + 25\n"
        "    while not (home / 'release-script').exists() and time.monotonic() < deadline:\n"
        "        time.sleep(0.02)\n"
        "    os._exit(0)\n"
        "with (home / 'effects').open('a') as f:\n"
        "    f.write('finished\\n')\n"
        "print('synthetic job output')\n"
    )
    key = str(uuid4())
    before = store.read_bytes()

    receipt = _request(grant, key)
    assert receipt["status"] == "running"
    assert executions._owner_manual_worker_is_live(JOB_ID)
    _set_due_clock(monkeypatch)
    assert scheduler.tick(verbose=False) == 0
    assert store.read_bytes() == before and _effects(home) == ["started", "finished"]

    (home / "release-script").touch()
    _wait_for(lambda: not executions._owner_manual_worker_is_live(JOB_ID), "descendant exit")
    assert scheduler.tick(verbose=False) == 1
    settled = _request(grant, key)
    assert settled["id"] == receipt["id"] and settled["status"] == "unknown"
    _assert_slot_fired_once()
    assert _effects(home) == ["started", "finished"] * 2


def test_lost_owner_before_launch_is_settled_without_a_launch(pilot, monkeypatch):
    home, store, grant, start_worker = pilot
    key = str(uuid4())
    before = store.read_bytes()
    lost = start_worker("lost", key)
    lost.communicate(timeout=15)
    assert lost.returncode == -signal.SIGKILL
    claimed = _request(grant, key, mode="status")
    assert claimed["status"] == "claimed" and claimed["started_at"] is None

    # Without its lock file nothing proves that no descendant still holds the old lock.
    lock = home / "cron" / "owner-manual" / (JOB_ID + ".lock")
    lock.unlink()
    _set_due_clock(monkeypatch)
    assert executions.recover_interrupted_executions() == 0
    assert scheduler.tick(verbose=False) == 0
    assert store.read_bytes() == before

    lock.touch()
    assert scheduler.tick(verbose=False) == 1
    settled = _request(grant, key)
    assert settled["id"] == claimed["id"] and settled["status"] == "unknown"
    assert settled["started_at"] is None
    _assert_slot_fired_once()
    assert _effects(home) == ["started", "finished"]


def test_in_process_contenders_and_ticks_leave_a_live_run_alone(pilot, monkeypatch):
    home, store, grant, _ = pilot
    before = store.read_bytes()
    (home / "hold-script").touch()
    keys = [str(uuid4()), str(uuid4())]
    results = {}

    def contend(key):
        try:
            results[key] = _request(grant, key)
        except OwnerRunNowRefused as refused:
            results[key] = str(refused)

    first = threading.Thread(target=contend, args=(keys[0],))
    first.start()
    _wait_for(lambda: _effects(home) == ["started"], "manual script start")
    second = threading.Thread(target=contend, args=(keys[1],))
    second.start()
    second.join(15)
    assert results[keys[1]] == "busy"
    assert _request(grant, keys[1], mode="status") is None
    _set_due_clock(monkeypatch)
    assert executions.recover_interrupted_executions() == 0
    assert scheduler.tick(verbose=False) == 0
    assert _request(grant, keys[0], mode="status")["status"] == "running"
    assert store.read_bytes() == before

    (home / "release-script").touch()
    first.join(15)
    assert not first.is_alive() and results[keys[0]]["status"] == "completed"
    assert scheduler.tick(verbose=False) == 1
    _assert_slot_fired_once()
    assert _effects(home) == ["started", "finished"] * 2


def test_recovery_after_script_exit_leaves_the_result_to_its_worker(pilot, monkeypatch):
    _, _, grant, _ = pilot
    write = owner_manual.atomic_write_text
    settled = []

    def recover_then_write(path, content, **options):
        # The worker lock is released here, before the worker writes the result.
        settled.append(executions.recover_interrupted_executions())
        write(path, content, **options)

    monkeypatch.setattr(owner_manual, "atomic_write_text", recover_then_write)
    receipt = _request(grant, str(uuid4()))
    assert settled == [0] and receipt["status"] == "completed"
    assert executions.get_execution(receipt["id"])["status"] == "completed"


def test_contender_at_teardown_cannot_pass_for_a_surviving_child(pilot, monkeypatch):
    home, store, grant, _ = pilot
    first, second = str(uuid4()), str(uuid4())
    results, threads = {}, {}
    contender_admitting, first_checking, contender_locked, first_checked, contender_done = (
        threading.Event() for _ in range(5)
    )
    run_job = scheduler.run_job
    is_live = executions._owner_manual_worker_is_live

    def contend(key):
        try:
            results[key] = _request(grant, key)
        except OwnerRunNowRefused as refused:
            results[key] = str(refused)
        finally:
            if key == second:
                contender_done.set()

    def run_then_contend(job):
        result = run_job(job)  # the first script has exited successfully
        threads["second"] = threading.Thread(target=contend, args=(second,))
        threads["second"].start()
        contender_admitting.wait(5)
        return result

    def in_contender(original, entered, awaited, timeout):
        def wrapper(*args, **kwargs):
            if threading.current_thread() is threads.get("second"):
                entered.set()
                awaited.wait(timeout)
            return original(*args, **kwargs)
        return wrapper

    def check_with_contender(job_id):
        if threading.current_thread() is not threads["first"]:
            return is_live(job_id)
        first_checking.set()
        deadline = time.monotonic() + 3
        while not (contender_locked.is_set() or contender_done.is_set()):
            if time.monotonic() > deadline:
                break
            time.sleep(0.01)
        try:
            return is_live(job_id)
        finally:
            first_checked.set()

    with monkeypatch.context() as scoped:
        scoped.setattr(scheduler, "run_job", run_then_contend)
        scoped.setattr(executions, "recover_interrupted_executions", in_contender(
            executions.recover_interrupted_executions, contender_admitting, first_checking, 2,
        ))
        scoped.setattr(executions, "create_owner_manual_execution", in_contender(
            executions.create_owner_manual_execution, contender_locked, first_checked, 5,
        ))
        scoped.setattr(executions, "_owner_manual_worker_is_live", check_with_contender)
        threads["first"] = threading.Thread(target=contend, args=(first,))
        threads["first"].start()
        threads["first"].join(30)
        threads["second"].join(30)

    assert results[second] == "busy" and _request(grant, second, mode="status") is None
    receipt = results[first]
    assert receipt["status"] == "completed"
    artifact = home / "cron" / "owner-manual" / (receipt["id"] + ".md")
    assert "synthetic job output" in artifact.read_text()
    _set_due_clock(monkeypatch)
    assert scheduler.tick(verbose=False) == 1
    assert _request(grant, first, mode="status") == receipt
    _assert_slot_fired_once()
    assert _effects(home) == ["started", "finished"] * 2


def test_contender_after_a_teardown_fence_timeout_cannot_pass_for_a_surviving_child(
    pilot, monkeypatch,
):
    home, store, grant, start_worker = pilot
    before = store.read_bytes()
    first, second = str(uuid4()), str(uuid4())
    (home / "hold-script").touch()
    owner = start_worker("teardown", first)
    _wait_for(lambda: _effects(home) == ["started"], "first script running")
    # Another process holds the job's fire fence past the first teardown's wait, then
    # sends a distinct request as soon as the first worker releases its lock.
    contender = start_worker("fence", second)
    _wait_for(lambda: (home / "fire-held").exists(), "fire fence held by another process")
    (home / "release-script").touch()

    out, err = owner.communicate(timeout=30)
    assert owner.returncode == 0, err
    assert "Timed out waiting for fire fence" in err  # inside jobs._fire_job_lock
    assert _finish_worker(contender) == {"refused": "busy"}
    assert _request(grant, second, mode="status") is None
    receipt = json.loads(out)
    assert receipt["status"] == "completed"
    artifact = home / "cron" / "owner-manual" / (receipt["id"] + ".md")
    assert "synthetic job output" in artifact.read_text()
    assert _effects(home) == ["started", "finished"]
    assert store.read_bytes() == before
    assert jobs.get_job(JOB_ID)["next_run_at"] == SLOT.isoformat()
    assert executions.list_executions(job_id=JOB_ID) == []
    _set_due_clock(monkeypatch)
    assert scheduler.tick(verbose=False) == 1
    assert _request(grant, first, mode="status") == receipt
    _assert_slot_fired_once()
    assert _effects(home) == ["started", "finished"] * 2


def test_failed_live_receipt_read_refuses_before_the_worker_lock(pilot, monkeypatch):
    home, store, grant, _ = pilot
    before = store.read_bytes()
    active = executions.active_owner_manual_jobs

    def unreadable():
        raise sqlite3.DatabaseError("synthetic ledger read failure")

    monkeypatch.setattr(executions, "active_owner_manual_jobs", unreadable)
    key = str(uuid4())
    with pytest.raises(OwnerRunNowRefused, match="^unavailable$"):
        _request(grant, key)
    assert not (home / "cron" / "owner-manual" / f"{JOB_ID}.lock").exists()
    assert _request(grant, key, mode="status") is None
    assert _effects(home) == [] and store.read_bytes() == before

    monkeypatch.setattr(executions, "active_owner_manual_jobs", active)
    assert _request(grant, key)["status"] == "completed"
    assert _effects(home) == ["started", "finished"] and store.read_bytes() == before


@pytest.mark.parametrize("claim", ["fire_claim", "ledger_attempt"])
def test_active_claim_is_refused_without_a_receipt(pilot, claim):
    home, store, grant, _ = pilot
    if claim == "fire_claim":
        assert jobs.claim_job_for_fire(JOB_ID, force=True)
    else:
        attempt = executions.create_execution(
            JOB_ID, source="builtin", scheduled_instant=SLOT.isoformat(),
        )
        assert executions.mark_execution_running(attempt["id"])
    before = store.read_bytes()
    key = str(uuid4())
    with pytest.raises(OwnerRunNowRefused, match="^busy$"):
        _request(grant, key)
    assert _request(grant, key, mode="status") is None
    assert _effects(home) == [] and store.read_bytes() == before


@pytest.mark.parametrize(
    ("lock", "reason"),
    [("fire", "busy"), ("tick", "busy"), ("jobs", "unavailable"), ("worker", "busy")],
)
def test_held_lock_refuses_without_a_receipt(pilot, monkeypatch, lock, reason):
    home, store, grant, _ = pilot
    monkeypatch.setattr(jobs, "_JOBS_LOCK_TIMEOUT_SECONDS", 0.2)
    cron_dir = home / "cron"
    path = {
        "fire": cron_dir / f".fire-{uuid5(NAMESPACE_URL, f'{cron_dir}::{JOB_ID}').hex}.lock",
        "tick": scheduler._get_lock_paths()[1],
        "jobs": cron_dir / ".jobs.lock",
        "worker": cron_dir / "owner-manual" / f"{JOB_ID}.lock",
    }[lock]
    path.parent.mkdir(mode=0o700, exist_ok=True)
    before = store.read_bytes()
    key = str(uuid4())
    with open(path, "a+") as holder:
        fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(OwnerRunNowRefused, match=f"^{reason}$"):
            _request(grant, key)
    assert _request(grant, key, mode="status") is None
    assert _effects(home) == [] and store.read_bytes() == before
    assert _request(grant, key)["status"] == "completed"


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("job_id", None, "not_found"),
        ("job_id", "", "not_found"),
        ("job_id", 0, "not_found"),
        ("job_id", -1, "not_found"),
        ("job_id", JOB_ID.upper(), "not_found"),
        ("job_id", JOB_ID[:-1] + "é", "not_found"),
        ("job_id", JOB_ID + "\0", "not_found"),
        ("owner_key", None, "not_found"),
        ("owner_key", "", "not_found"),
        ("owner_key", 0, "not_found"),
        ("owner_key", -1, "not_found"),
        ("owner_key", "synthetic-öwner", "not_found"),
        ("owner_key", OWNER + "\0", "not_found"),
        ("profile", None, "not_found"),
        ("profile", "", "not_found"),
        ("profile", 0, "not_found"),
        ("profile", -1, "not_found"),
        ("profile", " " + PROFILE, "not_found"),
        ("profile", PROFILE + "\0", "not_found"),
        ("profile", "plänner", "not_found"),
        ("request_id", None, "bad_request"),
        ("request_id", "", "bad_request"),
        ("request_id", 0, "bad_request"),
        ("request_id", -1, "bad_request"),
        ("request_id", KEY + "\n", "bad_request"),
        ("request_id", KEY + "\0", "bad_request"),
        ("request_id", KEY[:-1] + "é", "bad_request"),
        ("request_id", KEY.replace("-4", "-1", 1), "bad_request"),
        ("mode", None, "bad_request"),
        ("mode", "", "bad_request"),
        ("mode", 0, "bad_request"),
        ("mode", -1, "bad_request"),
        ("mode", "run", "bad_request"),
        ("mode", "stätus\0", "bad_request"),
    ],
)
def test_missing_or_invalid_request_values_leave_no_trace(pilot, field, value, reason):
    home, store, grant, _ = pilot
    before = store.read_bytes()
    request = {"mode": value} if field == "mode" else {field: value}
    with pytest.raises(OwnerRunNowRefused, match=f"^{reason}$"):
        _request(grant, KEY, **request)
    assert _request(grant, KEY, mode="status") is None
    assert _effects(home) == [] and store.read_bytes() == before
    assert not (home / "cron" / "executions.db").exists()


def test_multibyte_owner_from_the_grant_is_admitted_and_replayed(pilot):
    home, _, grant, _ = pilot
    owner = "zoë ✓ 雪"
    trusted = replace(grant, owner_key=owner)
    key = str(uuid4())
    receipt = _request(trusted, key, owner_key=owner)
    assert receipt["status"] == "completed"
    assert _request(trusted, key, owner_key=owner) == receipt
    with pytest.raises(OwnerRunNowRefused, match="^not_found$"):
        _request(trusted, key, owner_key=owner + "\0")
    assert _request(grant, key, mode="status") is None
    assert _effects(home) == ["started", "finished"]


def _set(**fields):
    return lambda records: records[0].update(fields)


def _drop(*names):
    return lambda records: [records[0].pop(name) for name in names]


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (_drop("next_run_at"), "ineligible"),
        (_set(next_run_at=None), "ineligible"),
        (_set(next_run_at=SLOT.replace(tzinfo=None).isoformat()), "ineligible"),
        (_set(next_run_at=BEFORE.isoformat()), "schedule_busy"),
        (_set(next_run_at=(BEFORE - timedelta(hours=1)).isoformat()), "schedule_busy"),
        (_drop("script"), "ineligible"),
        (_set(script=""), "ineligible"),
        (_set(script=" \t"), "ineligible"),
        (_set(repeat={"times": 0, "completed": 7}), "ineligible"),
        (_set(repeat={"times": -1, "completed": 7}), "ineligible"),
        (_drop("enabled", "state", "repeat"), "ineligible"),
        (_set(id="0123456789ab"), "not_found"),
        (lambda records: records.append(dict(records[0])), "not_found"),
    ],
    ids=[
        "no-next-run", "null-next-run", "naive-next-run", "zero-lead", "negative-lead",
        "no-script", "empty-script", "blank-script", "zero-repeat-limit",
        "negative-repeat-limit", "record-without-enabled-state-repeat", "missing-job",
        "duplicate-job",
    ],
)
def test_stored_job_values_are_refused_before_admission(pilot, change, reason):
    home, store, grant, _ = pilot
    snapshot = json.loads(store.read_text())
    change(snapshot["jobs"])
    store.write_text(json.dumps(snapshot))
    before = store.read_bytes()
    key = str(uuid4())
    with pytest.raises(OwnerRunNowRefused, match=f"^{reason}$"):
        _request(grant, key)
    assert _request(grant, key, mode="status") is None
    assert _effects(home) == [] and store.read_bytes() == before
    assert not (home / "cron" / "executions.db").exists()


def test_job_saved_by_the_existing_writer_is_admitted(pilot):
    home, store, grant, _ = pilot
    store.write_text(json.dumps({"jobs": []}) + "\n")
    job = jobs.create_job(None, "every 4h", script="job.py", no_agent=True, deliver="local")
    before = store.read_bytes()

    receipt = _request(replace(grant, job_id=job["id"]), str(uuid4()), job_id=job["id"])

    assert receipt["status"] == "completed"
    assert _effects(home) == ["started", "finished"]
    assert store.read_bytes() == before


@pytest.mark.parametrize(
    ("configured", "lead", "outcome"),
    [(0, 60, "schedule_busy"), (-5, 60, "schedule_busy"), (0, 240, "completed"),
     (7200, 240, "schedule_busy")],
)
def test_script_timeout_reserves_time_before_the_slot(pilot, configured, lead, outcome):
    home, store, grant, _ = pilot
    (home / "config.yaml").write_text(json.dumps({"cron": {"script_timeout_seconds": configured}}))
    snapshot = json.loads(store.read_text())
    snapshot["jobs"][0]["next_run_at"] = (BEFORE + timedelta(minutes=lead)).isoformat()
    store.write_text(json.dumps(snapshot))
    key = str(uuid4())
    if outcome == "completed":
        assert _request(grant, key)["status"] == "completed"
        assert _effects(home) == ["started", "finished"]
    else:
        with pytest.raises(OwnerRunNowRefused, match=f"^{outcome}$"):
            _request(grant, key)
        assert _effects(home) == [] and _request(grant, key, mode="status") is None


@pytest.mark.parametrize(
    ("config", "outcome"),
    [
        (None, "completed"),
        ("cron: [unclosed\n", "completed"),
        ('{"cron":{"provider":""}}', "completed"),
        ('{"cron":{"provider":"builtin"}}', "completed"),
        ('{"cron":{"provider":"inprocess"}}', "completed"),
        ('{"cron":{"provider":0}}', "completed"),
        ('{"cron":{"provider":-1}}', "ineligible"),
        ('{"cron":{"provider":"systemd"}}', "ineligible"),
        ('{"cron":{"provider":" builtin"}}', "ineligible"),
        ('{"cron":{"provider":"bü\\u0000ltin"}}', "ineligible"),
    ],
    ids=[
        "missing-config", "unparseable-config", "empty", "builtin", "alias", "zero", "negative",
        "other-provider", "padded", "multibyte-and-nul",
    ],
)
def test_only_the_builtin_ticker_admits_a_manual_run(pilot, config, outcome):
    home, store, grant, _ = pilot
    (home / "config.yaml").unlink()
    if config is not None:
        (home / "config.yaml").write_text(config, encoding="utf-8")
    before = store.read_bytes()
    key = str(uuid4())
    if outcome == "completed":
        assert _request(grant, key)["status"] == "completed"
        assert _effects(home) == ["started", "finished"]
    else:
        with pytest.raises(OwnerRunNowRefused, match=f"^{outcome}$"):
            _request(grant, key)
        assert _effects(home) == [] and _request(grant, key, mode="status") is None
    assert store.read_bytes() == before


@pytest.mark.parametrize("failure", ["store_read", "ledger_read", "lock_symlink"])
def test_failed_read_is_refused_as_unavailable(pilot, monkeypatch, failure):
    home, store, grant, _ = pilot
    before = store.read_bytes()
    manual_dir = home / "cron" / "owner-manual"
    ledger = home / "cron" / "executions.db"
    outside = home / "elsewhere"
    outside.write_bytes("outside ✓\0".encode())
    if failure == "store_read":
        def unreadable(path):
            raise OSError(errno.EIO, "synthetic read failure")
        monkeypatch.setattr(jobs, "_parse_jobs_file", unreadable)
    else:
        manual_dir.mkdir(mode=0o700)
    if failure == "ledger_read":
        ledger.write_bytes(outside.read_bytes() * 512)
    if failure == "lock_symlink":
        (manual_dir / f"{JOB_ID}.lock").symlink_to(outside)
    key = str(uuid4())

    with pytest.raises(OwnerRunNowRefused, match="^unavailable$"):
        _request(grant, key)
    assert _effects(home) == [] and store.read_bytes() == before
    assert outside.read_bytes() == "outside ✓\0".encode()
    if failure == "ledger_read":
        assert ledger.read_bytes() == outside.read_bytes() * 512
        with pytest.raises(OwnerRunNowRefused, match="^unavailable$"):
            _request(grant, key, mode="status")
    else:
        assert _request(grant, key, mode="status") is None


@pytest.mark.parametrize(
    ("text", "reason"), [(None, "not_found"), ("", "unavailable")], ids=["missing", "empty"],
)
def test_missing_or_empty_store_is_refused_without_a_write(pilot, text, reason):
    home, store, grant, _ = pilot
    store.unlink()
    if text is not None:
        store.write_text(text)
    key = str(uuid4())
    with pytest.raises(OwnerRunNowRefused, match=f"^{reason}$"):
        _request(grant, key)
    assert _request(grant, key, mode="status") is None and _effects(home) == []
    assert (store.read_text() if store.exists() else None) == text
    assert not (home / "cron" / "executions.db").exists()


def test_empty_ledger_file_is_initialized_on_first_use(pilot):
    home, store, grant, _ = pilot
    (home / "cron" / "owner-manual").mkdir(mode=0o700)
    (home / "cron" / "executions.db").write_bytes(b"")
    before = store.read_bytes()
    key = str(uuid4())
    assert _request(grant, key, mode="status") is None
    assert executions.active_owner_manual_jobs() == set()
    receipt = _request(grant, key)
    assert receipt["status"] == "completed" and _request(grant, key) == receipt
    assert _effects(home) == ["started", "finished"] and store.read_bytes() == before


def test_redirected_run_directory_is_refused_without_a_write(pilot):
    home, store, grant, _ = pilot
    before = store.read_bytes()
    elsewhere = home / "elsewhere"
    elsewhere.mkdir()
    (home / "cron" / "owner-manual").symlink_to(elsewhere, target_is_directory=True)
    key = str(uuid4())
    with pytest.raises(OwnerRunNowRefused, match="^unavailable$"):
        _request(grant, key)
    assert _request(grant, key, mode="status") is None
    assert list(elsewhere.iterdir()) == [] and _effects(home) == []
    assert store.read_bytes() == before


def test_unreadable_ledger_moves_no_slot_until_it_can_be_read(pilot, monkeypatch):
    home, store, grant, _ = pilot
    assert _request(grant, str(uuid4()))["status"] == "completed"
    ledger = home / "cron" / "executions.db"
    readable = ledger.read_bytes()
    ledger.write_bytes("unreadable ✓\0".encode() * 512)
    before = store.read_bytes()
    _set_due_clock(monkeypatch)

    for scheduled_path in (
        lambda: scheduler.tick(verbose=False),
        lambda: jobs.advance_next_runs([JOB_ID]),
        lambda: jobs.claim_job_for_fire(JOB_ID),
        lambda: jobs.trigger_job(JOB_ID),
    ):
        with pytest.raises(sqlite3.DatabaseError):
            scheduled_path()
    assert store.read_bytes() == before and _effects(home) == ["started", "finished"]

    ledger.write_bytes(readable)
    assert scheduler.tick(verbose=False) == 1
    _assert_slot_fired_once()
    assert _effects(home) == ["started", "finished"] * 2


def test_failed_admission_write_is_rolled_back_and_the_key_stays_usable(pilot, monkeypatch):
    home, store, grant, _ = pilot
    key = str(uuid4())
    with monkeypatch.context() as scoped:
        def fail_after_insert(conn, execution_id):
            raise sqlite3.OperationalError("disk I/O error")
        scoped.setattr(executions, "_fetch", fail_after_insert)
        with pytest.raises(OwnerRunNowRefused, match="^unavailable$"):
            _request(grant, key)
    assert _request(grant, key, mode="status") is None and _effects(home) == []
    assert executions.list_executions(include_owner_manual=True) == []
    assert _request(grant, key)["status"] == "completed"
    assert _effects(home) == ["started", "finished"]


def test_output_write_failure_after_open_marks_the_run_failed(pilot, monkeypatch):
    home, store, grant, _ = pilot
    before = store.read_bytes()
    write = owner_manual.atomic_write_text

    def write_until_sync(path, content, **options):
        def fail_sync(fd):
            raise OSError(errno.ENOSPC, "synthetic full disk")
        with monkeypatch.context() as scoped:
            scoped.setattr(os, "fsync", fail_sync)
            write(path, content, **options)

    monkeypatch.setattr(owner_manual, "atomic_write_text", write_until_sync)
    receipt = _request(grant, str(uuid4()))
    assert receipt["status"] == "failed"
    error = executions.get_execution(receipt["id"])["error"]
    assert error == "The manual run output could not be saved."
    assert [path.name for path in (home / "cron" / "owner-manual").iterdir()] == [JOB_ID + ".lock"]
    assert _effects(home) == ["started", "finished"] and store.read_bytes() == before


@pytest.mark.parametrize(
    ("script", "body", "status", "effects", "kept"),
    [
        ("job.py", "print('grüße ✓ 雪 \\x00 end')", "completed", ["started"], "grüße ✓ 雪 \0 end"),
        ("job.py", "pass", "completed", ["started"], "silent (empty output)"),
        ("job.py", "import sys; sys.stdout.buffer.write(b'\\xff\\xfe')", "failed", ["started"], None),
        ("jöb\0.py", "print('never')", "failed", [], None),
    ],
    ids=["multibyte-and-nul-output", "empty-output", "invalid-utf8-output", "nul-in-script-name"],
)
def test_script_text_is_kept_or_the_run_fails(
    pilot, monkeypatch, script, body, status, effects, kept,
):
    home, store, grant, _ = pilot
    (home / "scripts" / "job.py").write_text(
        "from pathlib import Path\n"
        "with (Path(__file__).parent.parent / 'effects').open('a') as f:\n"
        "    f.write('started\\n')\n" + body + "\n",
        encoding="utf-8",
    )
    snapshot = json.loads(store.read_text())
    snapshot["jobs"][0]["script"] = script
    store.write_text(json.dumps(snapshot))
    before = store.read_bytes()
    calls = []
    run_job = scheduler.run_job
    monkeypatch.setattr(scheduler, "run_job", lambda job: calls.append(job["id"]) or run_job(job))

    receipt = _request(grant, str(uuid4()))

    assert receipt["status"] == status and calls == [JOB_ID]
    assert _effects(home) == effects and store.read_bytes() == before
    if kept is not None:
        artifact = home / "cron" / "owner-manual" / (receipt["id"] + ".md")
        assert kept in artifact.read_text(encoding="utf-8")


def test_runner_error_fails_the_run_and_frees_the_job(pilot, monkeypatch):
    home, store, grant, _ = pilot
    before = store.read_bytes()
    run_job = scheduler.run_job
    monkeypatch.setattr(scheduler, "run_job", lambda job: 1 / 0)

    receipt = _request(grant, str(uuid4()))

    assert receipt["status"] == "failed"
    assert executions.get_execution(receipt["id"])["error"] == "The manual script did not finish."
    assert _effects(home) == [] and store.read_bytes() == before
    assert [p.name for p in (home / "cron" / "owner-manual").iterdir()] == [JOB_ID + ".lock"]
    monkeypatch.setattr(scheduler, "run_job", run_job)
    assert _request(grant, str(uuid4()))["status"] == "completed"


def test_unfinished_earlier_ledger_row_blocks_until_recovered(pilot):
    home, store, grant, _ = pilot
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait()
    with sqlite3.connect(home / "cron" / "executions.db") as conn:
        conn.execute(
            """CREATE TABLE executions (
                id TEXT PRIMARY KEY, job_id TEXT NOT NULL, source TEXT NOT NULL,
                process_id TEXT NOT NULL, pid INTEGER NOT NULL, process_started_at INTEGER,
                status TEXT NOT NULL, handoff_pending INTEGER NOT NULL DEFAULT 0,
                handoff_started_at REAL, claimed_at TEXT NOT NULL, started_at TEXT,
                finished_at TEXT, error TEXT, delivery_outcome TEXT, scheduled_instant TEXT
            )"""
        )
        conn.execute(
            """INSERT INTO executions (id, job_id, source, process_id, pid, status,
                   claimed_at, started_at, scheduled_instant)
               VALUES ('earlier', ?, 'builtin', 'earlier-owner', ?, 'running', ?, ?, ?)""",
            (JOB_ID, gone.pid, BEFORE.isoformat(), BEFORE.isoformat(),
             (SLOT - timedelta(hours=4)).isoformat()),
        )
    before = store.read_bytes()
    key = str(uuid4())
    with pytest.raises(OwnerRunNowRefused, match="^busy$"):
        _request(grant, key)
    assert _request(grant, key, mode="status") is None and _effects(home) == []

    assert executions.recover_interrupted_executions() == 1
    assert _request(grant, key)["status"] == "completed"
    earlier = executions.get_execution("earlier")
    assert earlier["status"] == "unknown" and "owner_request_digest" not in earlier
    assert [row["id"] for row in executions.list_executions(job_id=JOB_ID)] == ["earlier"]
    assert store.read_bytes() == before


# --- the result reaches the owner through the scheduled run's own delivery, once ---

CHAT = "-1009876543210"


@pytest.fixture
def outbox(pilot, monkeypatch):
    """The pilot job with a Telegram receiver. The real delivery runs up to its last step, the send:
    ``sent`` keeps every hand-over, and ``during`` is called while one is in progress."""
    from gateway.config import GatewayConfig, Platform, PlatformConfig

    _home, store, _grant, _ = pilot
    box = SimpleNamespace(sent=[], during=lambda: None)

    async def send(platform, _config, chat_id, message, thread_id=None, **_kwargs):
        box.sent.append((platform.value, chat_id, thread_id, message))
        box.during()
        return {"success": True}

    config = GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="synthetic")})
    monkeypatch.setattr("gateway.config.load_gateway_config", lambda *a, **k: config)
    monkeypatch.setattr("tools.send_message_tool._send_to_platform", send)
    _edit(store, _set(deliver=f"telegram:{CHAT}"))
    return box


def _edit(store, change):
    snapshot = json.loads(store.read_text())
    change(snapshot["jobs"])
    store.write_text(json.dumps(snapshot, indent=4) + "\n")


def _script(home, body):
    (home / "scripts" / "job.py").write_text(body + "\n", encoding="utf-8")


def _outcome(receipt):
    return executions.get_execution(receipt["id"])["delivery_outcome"]


def _saved(home, receipt):
    return (home / "cron" / "owner-manual" / f"{receipt['id']}.md").read_text(encoding="utf-8")


def _planned_run_sends(outbox, monkeypatch):
    """What the job's next planned run hands to the sender."""
    earlier = len(outbox.sent)
    _set_due_clock(monkeypatch)
    scheduler.tick(verbose=False)
    assert [row["scheduled_instant"] for row in executions.list_executions(job_id=JOB_ID)] == [SLOT.isoformat()]
    return outbox.sent[earlier:]


@pytest.mark.parametrize(
    ("deliver", "text"),
    [
        (f"telegram:{CHAT}", "synthetic job output"),
        ([f"telegram:{CHAT}"], "synthetic job output"),
        (f"telegram:{CHAT}", "grüße ✓ 雪 \0 end"),
    ],
    ids=["plain", "receiver-list-of-an-older-version", "multibyte-and-nul"],
)
def test_result_reaches_the_scheduled_receiver_once(pilot, outbox, monkeypatch, deliver, text):
    home, store, grant, _ = pilot
    _edit(store, _set(deliver=deliver))
    _script(home, f"print({text!r})")
    key = str(uuid4())
    receipt = _request(grant, key)
    assert (receipt["status"], _outcome(receipt)) == ("completed", "delivered")
    [message] = outbox.sent
    assert message[:3] == ("telegram", CHAT, None) and text in message[3]
    assert _request(grant, key) == receipt and _request(grant, key, mode="status") == receipt
    assert outbox.sent == [message]

    assert _planned_run_sends(outbox, monkeypatch) == [message]
    _assert_slot_fired_once()


@pytest.mark.parametrize(
    "body",
    ["pass", "print('  ')", "print('[SILENT]')", "print('NO_REPLY')", "print('{\"wakeAgent\": false}')"],
    ids=["empty", "blank", "silent-marker", "no-reply", "wake-gate"],
)
def test_output_the_scheduled_run_keeps_silent_sends_nothing(pilot, outbox, monkeypatch, body):
    home, _store, grant, _ = pilot
    _script(home, body)
    receipt = _request(grant, str(uuid4()))
    assert (receipt["status"], _outcome(receipt)) == ("completed", "suppressed")
    assert _planned_run_sends(outbox, monkeypatch) == [] and outbox.sent == []


def test_blank_text_from_the_runner_sends_nothing(pilot, outbox, monkeypatch):
    # run_job marks an empty script output silent itself; the rule also holds for a text it leaves blank.
    _home, _store, grant, _ = pilot
    monkeypatch.setattr(scheduler, "run_job", lambda job, **_kwargs: (True, "doc", " \n", None))
    receipt = _request(grant, str(uuid4()))
    assert (receipt["status"], _outcome(receipt)) == ("completed", "suppressed")
    assert _planned_run_sends(outbox, monkeypatch) == [] and outbox.sent == []


@pytest.mark.parametrize(
    "body",
    [
        "import sys; print('disk is full'); sys.exit(3)",
        "import sys; print('voll ✗ 雪 \\x00'); sys.exit(3)",
        "import sys; print('x' * 5000); sys.exit(3)",
        None,
    ],
    ids=["short", "multibyte-and-nul", "long", "no-script-file"],
)
def test_script_error_sends_the_scheduled_failure_notice_once(pilot, outbox, monkeypatch, body):
    home, store, grant, _ = pilot
    if body is None:
        (home / "scripts" / "job.py").unlink()
    else:
        _script(home, body)
    before = store.read_bytes()
    receipt = _request(grant, str(uuid4()))
    assert (receipt["status"], _outcome(receipt)) == ("failed", "delivered")
    [message] = outbox.sent
    assert "failed" in message[3] and len(message[3]) < 500  # a long error text is cut
    assert store.read_bytes() == before  # no failure is counted against the job
    assert _planned_run_sends(outbox, monkeypatch) == [message]


@pytest.mark.parametrize("detail", [None, ""], ids=["missing", "empty"])
def test_failure_without_an_error_text_is_still_reported(pilot, outbox, monkeypatch, detail):
    _home, _store, grant, _ = pilot
    monkeypatch.setattr(scheduler, "run_job", lambda job, **_kwargs: (False, "doc", "", detail))
    receipt = _request(grant, str(uuid4()))
    assert (receipt["status"], _outcome(receipt)) == ("failed", "delivered")
    [message] = outbox.sent
    assert "unknown error" in message[3]
    assert _planned_run_sends(outbox, monkeypatch) == [message]


@pytest.mark.parametrize(
    ("error", "text"),
    [(RuntimeError("no free worker"), "no free worker"), (RuntimeError(), "RuntimeError")],
    ids=["with-text", "without-text"],
)
def test_runner_error_sends_one_failure_notice(pilot, outbox, monkeypatch, error, text):
    _home, _store, grant, _ = pilot

    def run_job(job, **_kwargs):
        raise error

    monkeypatch.setattr(scheduler, "run_job", run_job)
    receipt = _request(grant, str(uuid4()))
    assert (receipt["status"], _outcome(receipt)) == ("failed", "delivered")
    [message] = outbox.sent
    assert text in message[3]
    assert _planned_run_sends(outbox, monkeypatch) == [message]


@pytest.mark.parametrize(
    ("streak", "nudged"), [(2, True), (0, False), (-5, False)], ids=["third-failure", "zero", "negative"],
)
def test_failure_notice_reads_the_streak_and_never_counts_the_run(
    pilot, outbox, monkeypatch, streak, nudged,
):
    home, store, grant, _ = pilot
    _edit(store, _set(failure_streak=streak))
    _script(home, "raise SystemExit(3)")
    before = store.read_bytes()
    receipt = _request(grant, str(uuid4()))
    assert (receipt["status"], _outcome(receipt)) == ("failed", "delivered")
    [message] = outbox.sent
    assert ("3 runs in a row" in message[3]) is nudged
    assert store.read_bytes() == before
    assert _planned_run_sends(outbox, monkeypatch) == [message]


def test_unreadable_failure_streak_is_one_log_line_and_no_message(pilot, outbox, caplog):
    home, store, grant, _ = pilot
    _edit(store, _set(failure_streak="unreadable-streak"))
    _script(home, "raise SystemExit(3)")
    before = store.read_bytes()
    receipt = _request(grant, str(uuid4()))
    assert (receipt["status"], _outcome(receipt)) == ("failed", "failed")
    assert outbox.sent == [] and store.read_bytes() == before
    [line] = [record.getMessage() for record in caplog.records if record.name == "cron.owner_manual"]
    assert JOB_ID in line and "unreadable-streak" not in caplog.text


@pytest.mark.parametrize(
    ("change", "outcome"),
    [
        (_set(deliver="local"), "suppressed"),
        (_set(deliver="origin"), "not_configured"),
        (_set(deliver=""), "suppressed"),
        (_set(deliver=None), "suppressed"),
        (_drop("deliver"), "suppressed"),
    ],
    ids=["local", "origin-without-a-chat", "empty", "null", "missing"],
)
def test_job_without_a_receiver_completes_and_sends_nothing(pilot, outbox, change, outcome):
    home, store, grant, _ = pilot
    _edit(store, change)
    receipt = _request(grant, str(uuid4()))
    assert (receipt["status"], _outcome(receipt)) == ("completed", outcome)
    assert outbox.sent == [] and "synthetic job output" in _saved(home, receipt)


@pytest.mark.parametrize("why", ["unknown-platform", "telegram-not-set-up", "settings-unreadable"])
def test_receiver_the_delivery_cannot_reach_leaves_the_run_completed(pilot, outbox, monkeypatch, why):
    from gateway.config import GatewayConfig

    home, store, grant, _ = pilot

    def settings(*_args, **_kwargs):
        if why == "settings-unreadable":
            raise OSError("synthetic read error")
        return GatewayConfig()

    monkeypatch.setattr("gateway.config.load_gateway_config", settings)
    if why == "unknown-platform":
        _edit(store, _set(deliver="nirgendwo-雪\0:1"))
    receipt = _request(grant, str(uuid4()))
    assert (receipt["status"], _outcome(receipt)) == ("completed", "failed")
    assert "synthetic job output" in _saved(home, receipt)
    assert _planned_run_sends(outbox, monkeypatch) == [] and outbox.sent == []


def test_paused_owner_messages_hold_the_result_as_for_a_planned_run(pilot, outbox, monkeypatch):
    from gateway import owner_channel_pause

    home, _store, grant, _ = pilot
    (home.parents[1] / ".env").write_text(f"TELEGRAM_HOME_CHANNEL={CHAT}\n")
    owner_channel_pause.pause()
    receipt = _request(grant, str(uuid4()))
    assert (receipt["status"], _outcome(receipt)) == ("completed", "failed")
    assert "synthetic job output" in _saved(home, receipt)
    assert _planned_run_sends(outbox, monkeypatch) == [] and outbox.sent == []


def test_second_click_during_the_delivery_sends_nothing_more(pilot, outbox):
    _home, _store, grant, _ = pilot
    first, second, answers, locked = str(uuid4()), str(uuid4()), [], []

    def ask():
        answers.append(_request(grant, first)["status"])
        try:
            _request(grant, second)
        except OwnerRunNowRefused as refused:
            answers.append(str(refused))

    def click():
        locked.append(executions._owner_manual_worker_is_live(JOB_ID))
        thread = threading.Thread(target=ask)
        thread.start()
        thread.join(20)

    outbox.during = click
    receipt = _request(grant, first)
    assert receipt["status"] == "completed" and _request(grant, first) == receipt
    assert answers == ["running", "busy"] and len(outbox.sent) == 1
    # Only the worker's lock tells a process that cannot see this PID that the run is still live.
    assert locked == [True] and not executions._owner_manual_worker_is_live(JOB_ID)
    assert _request(grant, second, mode="status") is None


def test_slot_due_during_the_delivery_waits_and_then_sends_its_own_result(pilot, outbox, monkeypatch):
    _home, store, grant, _ = pilot
    before, ticks = store.read_bytes(), []

    def due():
        outbox.during = lambda: None
        _set_due_clock(monkeypatch)
        thread = threading.Thread(target=lambda: ticks.append(scheduler.tick(verbose=False)))
        thread.start()
        thread.join(20)

    outbox.during = due
    assert _request(grant, str(uuid4()))["status"] == "completed"
    assert ticks == [0] and len(outbox.sent) == 1 and store.read_bytes() == before
    assert scheduler.tick(verbose=False) == 1
    assert outbox.sent == [outbox.sent[0]] * 2
    _assert_slot_fired_once()


_CRASH = """
import os, signal, sys
from datetime import datetime
from pathlib import Path
import gateway.config
import tools.send_message_tool
from gateway.config import GatewayConfig, Platform, PlatformConfig
from cron import jobs, scheduler
from cron.owner_manual import OwnerRunNowGrant, owner_run_now

home = Path(os.environ["HERMES_HOME"]).resolve()
point, key, job_id, owner, profile, when = sys.argv[1:]
jobs._hermes_now = scheduler._hermes_now = lambda: datetime.fromisoformat(when)
config = GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="synthetic")})
gateway.config.load_gateway_config = lambda *a, **k: config

async def send(*args, **kwargs):
    with (home / "sent").open("a") as f:
        f.write("sent\\n")
    signal.raise_signal(signal.SIGKILL)

tools.send_message_tool._send_to_platform = send
if point == "before-delivery":
    run_job = scheduler.run_job
    def run_then_die(job):
        run_job(job)
        signal.raise_signal(signal.SIGKILL)
    scheduler.run_job = run_then_die
owner_run_now(
    OwnerRunNowGrant(owner, profile, home, job_id, enabled=True),
    owner_key=owner, profile=profile, job_id=job_id, request_id=key,
)
"""


@pytest.mark.parametrize(("point", "handed_over"), [("before-delivery", 0), ("during-delivery", 1)])
def test_restart_never_sends_the_result_again(pilot, outbox, monkeypatch, point, handed_over):
    home, store, grant, _ = pilot
    before, key = store.read_bytes(), str(uuid4())
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2])}
    died = subprocess.run(
        [sys.executable, "-c", _CRASH, point, key, JOB_ID, OWNER, PROFILE, BEFORE.isoformat()],
        env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60,
    )
    assert died.returncode == -signal.SIGKILL, died.stderr
    sent = (home / "sent").read_text().splitlines() if (home / "sent").exists() else []
    assert len(sent) == handed_over

    executions.recover_interrupted_executions()
    receipt = _request(grant, key)
    assert receipt["status"] == "unknown" and outbox.sent == []
    assert _effects(home) == ["started", "finished"] and store.read_bytes() == before
    # The output is saved after the delivery, so this run leaves only its lock file.
    assert [path.name for path in (home / "cron" / "owner-manual").iterdir()] == [JOB_ID + ".lock"]
    assert len(_planned_run_sends(outbox, monkeypatch)) == 1  # the slot's own result only
    _assert_slot_fired_once()


@pytest.mark.parametrize("how", ["error-answer", "raises", "cancelled"])
def test_failed_delivery_is_recorded_and_never_retried(pilot, outbox, monkeypatch, caplog, how):
    home, store, grant, _ = pilot
    before, key, calls = store.read_bytes(), str(uuid4()), []

    def deliver(*_args, **_kwargs):
        calls.append(1)
        if how == "error-answer":
            return f"no route to {CHAT}"
        raise (RuntimeError if how == "raises" else asyncio.CancelledError)(f"no route to {CHAT}")

    monkeypatch.setattr(scheduler, "_deliver_result", deliver)
    receipt = _request(grant, key)
    assert (receipt["status"], _outcome(receipt)) == ("completed", "failed")
    assert _request(grant, key) == receipt and calls == [1]
    [line] = [record.getMessage() for record in caplog.records if record.name == "cron.owner_manual"]
    assert JOB_ID in line
    kept = caplog.text + json.dumps(executions.get_execution(receipt["id"]))
    assert CHAT not in kept and "no route" not in kept
    assert store.read_bytes() == before and "synthetic job output" in _saved(home, receipt)


def test_send_that_fails_inside_the_delivery_is_not_tried_again(pilot, outbox, caplog):
    home, store, grant, _ = pilot
    before, key = store.read_bytes(), str(uuid4())

    def fail():
        raise OSError("synthetic wire detail")

    outbox.during = fail
    receipt = _request(grant, key)
    assert (receipt["status"], _outcome(receipt)) == ("completed", "failed")
    assert _request(grant, key) == receipt and len(outbox.sent) == 1
    # The delivery writes its own line first, as for a planned run. This is the line of the run by hand.
    [line] = [record.getMessage() for record in caplog.records if record.name == "cron.owner_manual"]
    assert JOB_ID in line and CHAT not in line and "wire detail" not in line
    assert store.read_bytes() == before and "synthetic job output" in _saved(home, receipt)


def test_run_refused_before_its_script_sends_nothing(pilot, outbox, monkeypatch):
    home, _store, grant, _ = pilot
    run_job = scheduler.run_job

    def pause_then_run(job):
        jobs.pause_job(JOB_ID)
        return run_job(job)

    monkeypatch.setattr(scheduler, "run_job", pause_then_run)
    receipt = _request(grant, str(uuid4()))
    assert (receipt["status"], _outcome(receipt)) == ("failed", "suppressed")
    assert _effects(home) == [] and outbox.sent == []


def test_delivery_keeps_the_timetable_the_pause_and_the_count(pilot, outbox):
    _home, store, grant, _ = pilot
    before = store.read_bytes()
    assert _request(grant, str(uuid4()))["status"] == "completed"
    assert len(outbox.sent) == 1 and store.read_bytes() == before

    outbox.during = lambda: jobs.pause_job(JOB_ID, reason="owner")
    assert _request(grant, str(uuid4()))["status"] == "completed"
    job = jobs.get_job(JOB_ID)
    assert (job["enabled"], job["state"], job["paused_reason"]) == (False, "paused", "owner")
    assert job["next_run_at"] == SLOT.isoformat() and job["repeat"] == {"times": None, "completed": 7}
    with pytest.raises(OwnerRunNowRefused, match="^ineligible$"):
        _request(grant, str(uuid4()))
    assert len(outbox.sent) == 2


def test_output_write_failure_after_the_delivery_keeps_its_outcome(pilot, outbox, monkeypatch):
    _home, store, grant, _ = pilot
    before, key = store.read_bytes(), str(uuid4())
    write = owner_manual.atomic_write_text

    def fail_sync(_fd):
        raise OSError(errno.ENOSPC, "synthetic full disk")

    def write_until_sync(path, content, **options):
        with monkeypatch.context() as scoped:
            scoped.setattr(os, "fsync", fail_sync)
            write(path, content, **options)

    monkeypatch.setattr(owner_manual, "atomic_write_text", write_until_sync)
    receipt = _request(grant, key)
    assert (receipt["status"], _outcome(receipt)) == ("failed", "delivered")
    assert _request(grant, key) == receipt and len(outbox.sent) == 1
    assert store.read_bytes() == before


def test_unfinished_ledger_write_after_the_delivery_never_sends_again(pilot, outbox, monkeypatch):
    _home, _store, grant, _ = pilot
    key = str(uuid4())

    def finish_fails(*_args, **_kwargs):
        raise sqlite3.OperationalError("disk I/O error")

    with monkeypatch.context() as scoped:
        scoped.setattr(executions, "finish_execution", finish_fails)
        with pytest.raises(OwnerRunNowRefused, match="^unavailable$"):
            _request(grant, key)
    assert _request(grant, key)["status"] == "running" and len(outbox.sent) == 1
    assert _planned_run_sends(outbox, monkeypatch) == [outbox.sent[0]]  # the slot's own result only
    assert _request(grant, key)["status"] == "unknown" and len(outbox.sent) == 2


def test_result_with_a_surviving_child_is_sent_once(pilot, outbox, monkeypatch):
    home, _store, grant, _ = pilot
    _script(home, (
        "import os, time\n"
        "from pathlib import Path\n"
        "print('synthetic job output', flush=True)\n"
        "if os.fork() == 0:\n"
        "    os.setsid()\n"
        "    null = os.open(os.devnull, os.O_RDWR)\n"
        "    for fd in (0, 1, 2):\n"
        "        os.dup2(null, fd)\n"
        "    deadline = time.monotonic() + 25\n"
        "    release = Path(__file__).parent.parent / 'release-script'\n"
        "    while not release.exists() and time.monotonic() < deadline:\n"
        "        time.sleep(0.02)\n"
        "    os._exit(0)"
    ))
    key = str(uuid4())
    receipt = _request(grant, key)
    assert receipt["status"] == "running" and len(outbox.sent) == 1
    assert _request(grant, key) == receipt and len(outbox.sent) == 1

    (home / "release-script").touch()
    _wait_for(lambda: not executions._owner_manual_worker_is_live(JOB_ID), "child exit")
    assert _planned_run_sends(outbox, monkeypatch) == [outbox.sent[0]]  # the slot's own result only
    assert _request(grant, key)["status"] == "unknown" and len(outbox.sent) == 2


def test_receipt_of_the_previous_version_is_replayed_without_a_message(pilot, outbox):
    home, _store, grant, _ = pilot
    key = str(uuid4())
    receipt = _request(grant, key)
    outbox.sent.clear()
    with sqlite3.connect(home / "cron" / "executions.db") as conn:
        # The previous version finished a run by hand without a delivery outcome.
        conn.execute("UPDATE executions SET delivery_outcome = NULL WHERE id = ?", (receipt["id"],))
    assert _request(grant, key) == receipt and _request(grant, key, mode="status") == receipt
    assert outbox.sent == []
    assert _outcome(_request(grant, str(uuid4()))) == "delivered" and len(outbox.sent) == 1
