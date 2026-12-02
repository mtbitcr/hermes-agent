"""Exercise the real periodic maintenance loop with isolated on-disk state."""
import asyncio
import json
import time
from contextlib import suppress

import pytest


async def _wait_until(predicate, timeout=15.0, interval=0.02):
    """Poll until predicate() is truthy or the deadline passes; return the last value."""
    deadline = time.monotonic() + timeout
    while True:
        value = predicate()
        if value or time.monotonic() >= deadline:
            return value
        await asyncio.sleep(interval)


class _SweepTracker:
    """Counts real maintenance sweeps; sweeps run one at a time, so completed <= started."""

    def __init__(self):
        self.started = 0
        self.completed = 0


def _track_sweeps(monkeypatch):
    import hermes_cli.web_server_sessions as sessions

    tracker = _SweepTracker()
    real_sweep = sessions._maybe_run_skill_maintenance

    def _tracked(*args, **kwargs):
        tracker.started += 1
        try:
            return real_sweep(*args, **kwargs)
        finally:
            tracker.completed += 1

    monkeypatch.setattr(sessions, "_maybe_run_skill_maintenance", _tracked)
    return tracker


async def _wait_for_fresh_sweep(tracker, started_before, situation, timeout=15.0):
    """Require a sweep that began after `started_before` was sampled to have completed."""
    target = started_before + 1
    assert await _wait_until(lambda: tracker.completed >= target, timeout=timeout), (
        f"no fresh maintenance sweep completed within {timeout}s {situation} "
        f"(started={tracker.started}, completed={tracker.completed}, needed completed>={target})")


@pytest.mark.asyncio
async def test_removed_sessions_keep_profile_idle_watermark(tmp_path, monkeypatch):
    import time
    from pathlib import Path

    import tui_gateway.server as gateway
    from agent.curator import load_state, save_state
    from hermes_cli.web_server_sessions import _auto_archive_ticker_loop, _skill_maintenance_idle_for

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    (tmp_path / "skills").mkdir()
    (tmp_path / "config.yaml").write_text(
        "curator:\n  enabled: true\n  interval_hours: 168\n"
        "  min_idle_hours: 0.002\n  prune_builtins: false\n", encoding="utf-8")
    save_state({"last_run_at": "2020-01-01T00:00:00+00:00", "run_count": 0})
    # Let the actual timer age past its idle threshold before recent activity.
    task = asyncio.create_task(_auto_archive_ticker_loop(interval_s=.05, initial_delay_s=8))
    try:
        await asyncio.sleep(7.5)
        for reason in ("tui_close", "ws_orphan_reap"):
            recent = time.time()
            with gateway._sessions_lock:
                gateway._sessions["watermark"] = {
                    "last_active": recent, "running": False, "profile_home": str(tmp_path)}
            assert gateway._close_session_by_id("watermark", end_reason=reason)
            idle = _skill_maintenance_idle_for(recent - 3600)
            assert idle is not None
            assert 0 <= idle <= time.time() - recent
        # An active sibling profile must not hold this profile's idle clock.
        with gateway._sessions_lock:
            gateway._sessions["other-profile"] = {
                "running": True, "profile_home": str(tmp_path / "other")}
        assert _skill_maintenance_idle_for(recent - 3600) is not None
        await asyncio.sleep(2)
        assert load_state()["run_count"] == 0
        async with asyncio.timeout(12):
            while "consolidation off" not in (load_state().get("last_run_summary") or ""):
                await asyncio.sleep(.05)
        assert "consolidation off" in load_state()["last_run_summary"]
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
        with gateway._sessions_lock:
            gateway._sessions.pop("other-profile", None)
            gateway._sessions.pop("watermark", None)


@pytest.mark.asyncio
async def test_serve_timer_runs_due_curator_once_and_honors_pause(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "skills").mkdir()
    (tmp_path / "config.yaml").write_text(
        "curator:\n  enabled: true\n  consolidate: false\n  interval_hours: 168\n"
        "  min_idle_hours: 0\n  prune_builtins: false\n", encoding="utf-8")
    from agent.curator import load_state, save_state, set_paused
    from hermes_cli.web_server_sessions import _auto_archive_ticker_loop

    save_state({"last_run_at": "2020-01-01T00:00:00+00:00", "run_count": 0, "paused": True})
    tracker = _track_sweeps(monkeypatch)
    task = asyncio.create_task(_auto_archive_ticker_loop(interval_s=.02, initial_delay_s=0))
    try:
        await _wait_for_fresh_sweep(tracker, 0, "while the curator was paused")
        assert load_state()["run_count"] == 0
        # Active turns must suppress maintenance even with a zero idle threshold.
        # Register the running session before unpausing so no tick can slip in between.
        import tui_gateway.server as gateway
        with gateway._sessions_lock:
            gateway._sessions['maintenance-test'] = {"running": True}
        try:
            set_paused(False)
            await _wait_for_fresh_sweep(
                tracker, tracker.started, "while a registered turn was running")
            assert load_state()["run_count"] == 0
        finally:
            with gateway._sessions_lock:
                gateway._sessions.pop('maintenance-test', None)
        assert await _wait_until(lambda: load_state()["run_count"] != 0), "timer never ran the curator"
        assert await _wait_until(
            lambda: "consolidation off" in (load_state().get("last_run_summary") or "")
        ), "curator never saved its final summary within 15s"
        await _wait_for_fresh_sweep(tracker, tracker.started, "after the first curator run finished")
        state = json.loads((tmp_path / "skills" / ".curator_state").read_text())
        assert state["run_count"] == 1
        assert "consolidation off" in state["last_run_summary"]
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
