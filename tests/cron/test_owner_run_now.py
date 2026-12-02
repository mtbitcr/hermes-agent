"""Owner manual runs against a disposable named profile and real cron stores."""

import errno
import json
import os
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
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
