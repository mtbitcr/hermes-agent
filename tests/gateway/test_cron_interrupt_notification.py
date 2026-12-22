"""Regression tests for #82232.

When the shutdown interrupts an in-flight cron job, the job's own worker
thread tries to deliver an "interrupted" notice — and loses, because
``_bounded_adapter_teardown`` has already closed the transport by the time it
gets there. The notice is dropped, and ``_consume_interrupted_flag`` discards
the resulting ``delivery_error`` with it, so the run's only trace is a line in
jobs.json.

The gateway now sends that notice itself in the post-interrupt phase, while
adapters are still connected — the same window
``_notify_active_sessions_of_shutdown`` uses for chat sessions, which never
saw cron work because cron runs outside ``_running_agents`` (#60432).
"""

import asyncio
import logging
import threading
from unittest.mock import patch

import pytest

from gateway.config import Platform
from tests.gateway.restart_test_helpers import make_restart_runner


@pytest.fixture(autouse=True)
def _reset_cron_running_set():
    import cron.scheduler as sched

    sched._running_job_ids.clear()
    sched._interrupted_job_ids.clear()
    sched._running_fire_owners.clear()
    yield
    sched._running_job_ids.clear()
    sched._interrupted_job_ids.clear()
    sched._running_fire_owners.clear()


def _telegram_job(job_id="be62d36a9914", name="daily-digest", chat_id="123456"):
    return {
        "id": job_id,
        "name": name,
        "deliver": f"telegram:{chat_id}",
    }


def _telegram_target(chat_id="123456"):
    return {"platform": "telegram", "chat_id": chat_id, "thread_id": None}


def _bind_notifier(runner):
    from gateway.run import GatewayRunner

    runner._notify_interrupted_cron_jobs = (
        GatewayRunner._notify_interrupted_cron_jobs.__get__(runner, GatewayRunner)
    )
    runner._thread_metadata_for_target = (
        GatewayRunner._thread_metadata_for_target.__get__(runner, GatewayRunner)
    )
    return runner


class TestNotifyInterruptedCronJobs:
    @pytest.mark.asyncio
    async def test_owner_is_told_the_run_was_killed(self):
        runner, adapter = make_restart_runner()
        _bind_notifier(runner)
        job = _telegram_job()

        with patch("cron.jobs.get_job", return_value=job):
            sent = await runner._notify_interrupted_cron_jobs([job["id"]])

        assert sent == 1
        assert len(adapter.sent) == 1
        body = adapter.sent[0]
        assert "daily-digest" in body
        assert "interrupted" in body.lower()
        assert adapter.sent_calls[0][0] == "123456"

    @pytest.mark.asyncio
    async def test_says_restarting_when_restart_was_requested(self):
        runner, adapter = make_restart_runner()
        _bind_notifier(runner)
        runner._restart_requested = True
        job = _telegram_job()

        with patch("cron.jobs.get_job", return_value=job):
            await runner._notify_interrupted_cron_jobs([job["id"]])

        assert "restarting" in adapter.sent[0]

    @pytest.mark.asyncio
    async def test_local_only_job_stays_silent(self):
        """deliver=local, and deliver=origin with no resolvable origin
        (#43014), resolve to zero targets and must not fall back to a home
        channel."""
        runner, adapter = make_restart_runner()
        _bind_notifier(runner)
        job = {"id": "j1", "name": "local-job", "deliver": "local"}

        with patch("cron.jobs.get_job", return_value=job):
            sent = await runner._notify_interrupted_cron_jobs(["j1"])

        assert sent == 0
        assert adapter.sent == []

    @pytest.mark.asyncio
    async def test_respects_platform_gateway_restart_notification_false(self):
        runner, adapter = make_restart_runner()
        _bind_notifier(runner)
        runner.config.platforms[Platform.TELEGRAM].gateway_restart_notification = False
        job = _telegram_job()

        with patch("cron.jobs.get_job", return_value=job):
            sent = await runner._notify_interrupted_cron_jobs([job["id"]])

        assert sent == 0
        assert adapter.sent == []

    @pytest.mark.asyncio
    async def test_empty_job_list_is_a_noop(self):
        runner, adapter = make_restart_runner()
        _bind_notifier(runner)

        assert await runner._notify_interrupted_cron_jobs([]) == 0
        assert adapter.sent == []

    @pytest.mark.asyncio
    async def test_a_raising_adapter_cannot_block_shutdown(self):
        """Best-effort by construction: a wedged adapter must not propagate."""
        runner, adapter = make_restart_runner()
        _bind_notifier(runner)
        job = _telegram_job()

        async def _boom(*_a, **_kw):
            raise RuntimeError("transport already closed")

        adapter.send = _boom

        with patch("cron.jobs.get_job", return_value=job):
            sent = await runner._notify_interrupted_cron_jobs([job["id"]])

        assert sent == 0

    @pytest.mark.asyncio
    async def test_duplicate_targets_send_once_per_job(self):
        runner, adapter = make_restart_runner()
        _bind_notifier(runner)
        job = _telegram_job()

        with patch("cron.jobs.get_job", return_value=job), \
             patch("cron.scheduler._resolve_delivery_targets", autospec=True,
                   return_value=[_telegram_target(), _telegram_target()]):
            sent = await runner._notify_interrupted_cron_jobs([job["id"]])

        assert sent == 1
        assert len(adapter.sent) == 1


class TestShutdownDeliversNoticeBeforeDisconnect:
    @pytest.mark.asyncio
    async def test_notice_is_sent_while_the_adapter_is_still_connected(self, monkeypatch):
        """The whole point is ordering: a notice sent after teardown is lost,
        which is the bug."""
        import cron.scheduler as sched
        import tools.browser_tool as _bt
        import tools.process_registry as _pr
        import tools.terminal_tool as _tt

        runner, adapter = make_restart_runner()
        runner._restart_drain_timeout = 0.01  # force the interrupt path
        sched._running_job_ids.add("be62d36a9914")

        monkeypatch.setattr(_pr.process_registry, "kill_all", lambda task_id=None: 1)
        monkeypatch.setattr(_tt, "cleanup_all_environments", lambda: None)
        monkeypatch.setattr(_bt, "cleanup_all_browsers", lambda: None)

        events: list[str] = []
        real_send = adapter.send

        async def _tracking_send(chat_id, content, reply_to=None, metadata=None):
            if "was interrupted" in content:
                events.append("cron_notice")
            return await real_send(chat_id, content, reply_to=reply_to, metadata=metadata)

        async def _tracking_disconnect():
            events.append("disconnect")

        adapter.send = _tracking_send
        adapter.disconnect = _tracking_disconnect

        with patch("gateway.status.remove_pid_file"), \
             patch("gateway.status.write_runtime_status"), \
             patch("cron.scheduler.mark_job_run"), \
             patch("cron.jobs.get_job", return_value=_telegram_job()):
            await runner.stop()

        assert "cron_notice" in events, "interrupted-cron notice was never sent"
        assert "disconnect" in events
        assert events.index("cron_notice") < events.index("disconnect"), (
            f"notice sent after adapter teardown — it would be lost: {events}"
        )


class TestDeliveryErrorIsRecordedWhenTheNoticeCannotBeSent:
    def test_interrupted_run_records_delivery_error_without_mark_job_run(self):
        """``_consume_interrupted_flag`` short-circuits ``mark_job_run``,
        which used to discard ``delivery_error`` along with it. The recovery
        path must use ``update_job`` so the repeat counter and next_run_at
        bookkeeping that ``mark_job_run`` owns is not run twice for one run.
        """
        import inspect

        import cron.scheduler as sched

        src = inspect.getsource(sched._run_one_job_body)
        assert 'update_job(job["id"], {"last_delivery_error": delivery_error})' in src, (
            "interrupted runs must still persist the delivery failure"
        )
        # The recovery branch hangs off the interrupted-flag short-circuit,
        # not off a second mark_job_run call.
        assert "if interrupted:" in src and "if delivery_error:" in src


# The tests below use a real job store and the real receiver function.


@pytest.fixture
def quiet_kill(monkeypatch):
    import tools.process_registry as pr
    import tools.terminal_tool_lifecycle as tl
    import tools.browser_tool_lifecycle as bl
    monkeypatch.setattr(pr.process_registry, "kill_all", lambda task_id=None: 0)
    monkeypatch.setattr(tl, "cleanup_all_environments", lambda: None)
    monkeypatch.setattr(bl, "cleanup_all_browsers", lambda: None)
    monkeypatch.setattr("gateway.status.remove_pid_file", lambda *a, **k: None)
    monkeypatch.setattr("gateway.status.write_runtime_status", lambda *a, **k: None)


def _job(**kw):
    from cron.jobs import create_job
    return create_job(prompt="x", schedule="every 1h", name="daily-digest", deliver=kw.pop("deliver", "telegram:123456"), **kw)


def _notices(adapter):
    return [m for m in adapter.sent if "was interrupted" in m]


@pytest.mark.asyncio
async def test_real_receivers(caplog):
    runner, adapter = make_restart_runner()
    job = _job()
    with caplog.at_level(logging.DEBUG, logger="gateway.run"):
        sent = await runner._notify_interrupted_cron_jobs([job["id"]])
    assert sent == 1 and len(_notices(adapter)) == 1


@pytest.mark.asyncio
async def test_receiver_error_is_a_warning(monkeypatch, caplog):
    runner, adapter = make_restart_runner()
    job = _job()

    def boom(job):
        raise TypeError("unexpected keyword")

    monkeypatch.setattr("cron.scheduler._resolve_delivery_targets", boom)
    with caplog.at_level(logging.DEBUG, logger="gateway.run"):
        assert await runner._notify_interrupted_cron_jobs([job["id"]]) == 0
    assert any(r.levelno >= logging.WARNING and job["id"] in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_paused_owner_chat_gets_none(monkeypatch):
    runner, adapter = make_restart_runner()
    job = _job()
    monkeypatch.setattr("gateway.owner_channel_pause.refuses_report", lambda p, c: str(c) == "123456")
    assert await runner._notify_interrupted_cron_jobs([job["id"]]) == 0
    assert adapter.sent == []


@pytest.mark.asyncio
async def test_one_stopped_job_one_message_whole_stop(monkeypatch, quiet_kill):
    import cron.scheduler as s
    from cron.jobs import claim_job_for_fire
    runner, adapter = make_restart_runner()
    runner._restart_drain_timeout = 0.01
    runner._cron_drain_timeout = 0.0
    job = _job()
    started, release = threading.Event(), threading.Event()
    standalone = []

    async def fake_standalone(*a, **k):
        standalone.append(a)
        return {"success": True}

    monkeypatch.setattr("tools.send_message_tool._send_to_platform", fake_standalone)

    def fake_run_job(j, **k):
        started.set()
        release.wait(30)
        return True, "out", "a plausible report", None

    monkeypatch.setattr(s, "run_job", fake_run_job)
    claimed = claim_job_for_fire(job["id"], return_job=True)
    assert claimed
    t = threading.Thread(target=s.run_one_job, args=(claimed,), kwargs={"adapters": runner.adapters, "loop": asyncio.get_running_loop()}, daemon=True)
    t.start()
    assert await asyncio.to_thread(started.wait, 20)
    order = []
    real = adapter.send

    async def send(chat_id, content, reply_to=None, metadata=None):
        order.append("send")
        return await real(chat_id, content, reply_to=reply_to, metadata=metadata)

    async def disc():
        order.append("disconnect")

    adapter.send, adapter.disconnect = send, disc
    await runner.stop(restart=True)
    release.set()
    await asyncio.to_thread(t.join, 30)
    assert not t.is_alive()
    from cron.executions import recover_interrupted_executions
    recover_interrupted_executions()
    assert standalone == []
    assert len(adapter.sent) == 1 and len(_notices(adapter)) == 1
    assert order.index("send") < order.index("disconnect")


@pytest.mark.asyncio
async def test_no_running_job_no_message(quiet_kill):
    runner, adapter = make_restart_runner()
    runner._restart_drain_timeout = 0.01
    _job()
    await runner.stop(restart=True)
    assert adapter.sent == []


@pytest.mark.asyncio
async def test_other_profile_job(tmp_path, caplog):
    from cron.jobs import use_cron_store
    runner, adapter = make_restart_runner()
    with use_cron_store(tmp_path / "other"):
        job = _job()
    with caplog.at_level(logging.DEBUG, logger="gateway.run"):
        sent = await runner._notify_interrupted_cron_jobs([job["id"]])
    assert sent == 0
    assert adapter.sent == []
    assert any(r.levelno >= logging.WARNING and job["id"] in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_missing_channel_is_a_warning(caplog):
    runner, adapter = make_restart_runner()
    runner.adapters = {}
    job = _job()
    with caplog.at_level(logging.DEBUG, logger="gateway.run"):
        assert await runner._notify_interrupted_cron_jobs([job["id"]]) == 0
    assert any(r.levelno >= logging.WARNING and job["id"] in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_unknown_channel_is_a_warning_without_chat_or_text(caplog):
    runner, adapter = make_restart_runner()
    job = _job(deliver="nosuchplat:123")
    with caplog.at_level(logging.DEBUG, logger="gateway.run"):
        assert await runner._notify_interrupted_cron_jobs([job["id"]]) == 0
    assert adapter.sent == []
    hits = [r for r in caplog.records if r.levelno >= logging.WARNING and job["id"] in r.getMessage()]
    assert hits
    assert all("123" not in r.getMessage().replace(job["id"], "") and "interrupted" not in r.getMessage() for r in hits)


@pytest.mark.asyncio
async def test_hanging_send_does_not_hold_the_stop(monkeypatch, quiet_kill, caplog):
    import cron.scheduler as s
    import gateway.run_shutdown as rs
    runner, adapter = make_restart_runner()
    runner._restart_drain_timeout = 0.01
    runner._cron_drain_timeout = 0.0
    job = _job()
    s._running_job_ids.add(job["id"])
    real_wait_for = asyncio.wait_for

    async def short(aw, timeout):
        return await real_wait_for(aw, 0.2 if timeout == 10.0 else timeout)

    monkeypatch.setattr(rs.asyncio, "wait_for", short)

    async def hang(*a, **k):
        await asyncio.Event().wait()

    adapter.send = hang
    with caplog.at_level(logging.DEBUG, logger="gateway.run"):
        await real_wait_for(runner.stop(restart=True), 30)
    assert any(r.levelno == logging.WARNING and "did not finish" in r.getMessage() for r in caplog.records)
    assert runner._shutdown_event.is_set()


def _setup(monkeypatch, outcome):
    import cron.scheduler as s
    from hermes_constants import get_hermes_home
    (get_hermes_home() / "config.yaml").write_text(
        "platforms:\n  telegram:\n    enabled: true\n    token: '123456:test-placeholder'\n")
    runner, adapter = make_restart_runner()
    runner._restart_drain_timeout = 0.01
    runner._cron_drain_timeout = 0.0
    started, release, done = threading.Event(), threading.Event(), threading.Event()
    standalone = []

    async def fake_standalone(*a, **k):
        standalone.append(str(a)[:80])
        return {"success": True}

    monkeypatch.setattr("tools.send_message_tool._send_to_platform", fake_standalone)

    def fake_run_job(j, **k):
        started.set()
        release.wait(30)
        if outcome == "raise":
            raise RuntimeError("tool was killed")
        return True, "out", "a plausible report", None

    monkeypatch.setattr(s, "run_job", fake_run_job)
    return s, runner, adapter, started, release, done, standalone


def _start(s, runner, record, done):
    loop = asyncio.get_running_loop()

    def work():
        try:
            s.run_one_job(record, adapters=runner.adapters, loop=loop)
        finally:
            done.set()

    threading.Thread(target=work, daemon=True).start()


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["report", "raise"])
async def test_control_worker_can_really_send(monkeypatch, quiet_kill, outcome):
    from cron.jobs import claim_job_for_fire
    s, runner, adapter, started, release, done, standalone = _setup(monkeypatch, outcome)
    _start(s, runner, claim_job_for_fire(_job()["id"], return_job=True), done)
    release.set()
    assert await asyncio.to_thread(done.wait, 20)
    assert len(adapter.sent) + len(standalone) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["report", "raise"])
async def test_worker_finishes_right_after_the_notice(monkeypatch, quiet_kill, outcome):
    from cron.jobs import claim_job_for_fire
    s, runner, adapter, started, release, done, standalone = _setup(monkeypatch, outcome)
    job = _job()
    record = claim_job_for_fire(job["id"], return_job=True)
    s._running_job_ids.add(job["id"])
    _start(s, runner, record, done)
    assert await asyncio.to_thread(started.wait, 20)
    real = adapter.send

    async def send(chat_id, content, reply_to=None, metadata=None):
        result = await real(chat_id, content, reply_to=reply_to, metadata=metadata)
        if not release.is_set():
            release.set()
            await asyncio.to_thread(done.wait, 15)
        return result

    adapter.send = send
    await runner.stop(restart=True)
    assert len(adapter.sent) + len(standalone) == 1


@pytest.mark.asyncio
async def test_job_that_finishes_during_the_wait_gives_no_stopped_message(monkeypatch, quiet_kill):
    from cron.jobs import claim_job_for_fire
    s, runner, adapter, started, release, done, standalone = _setup(monkeypatch, "report")
    runner._restart_drain_timeout = 20.0
    runner._cron_drain_timeout = 20.0
    job = _job()
    _start(s, runner, claim_job_for_fire(job["id"], return_job=True), done)
    assert await asyncio.to_thread(started.wait, 20)
    asyncio.get_running_loop().call_later(0.5, release.set)
    await runner.stop(restart=True)
    assert await asyncio.to_thread(done.wait, 20)
    assert _notices(adapter) == []
    assert len(adapter.sent) + len(standalone) == 1
    assert not any("was interrupted" in str(x) for x in standalone)


@pytest.mark.asyncio
async def test_undelivered_send_is_a_warning_without_chat_or_text(caplog):
    from gateway.platforms.base import SendResult
    runner, adapter = make_restart_runner()
    job = _job(deliver="telegram:987654321")

    async def refuse(chat_id, content, reply_to=None, metadata=None):
        return SendResult(success=False, error="chat not found")

    adapter.send = refuse
    with caplog.at_level(logging.DEBUG, logger="gateway.run"):
        assert await runner._notify_interrupted_cron_jobs([job["id"]]) == 0
    warned = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING and job["id"] in r.getMessage()]
    assert warned
    assert not any("987654321" in m or "was interrupted" in m for m in warned)


@pytest.mark.asyncio
async def test_raising_send_is_a_warning_without_chat_or_text(caplog):
    runner, adapter = make_restart_runner()
    job = _job(deliver="telegram:987654321")

    async def boom(*a, **k):
        raise RuntimeError("transport closed")

    adapter.send = boom
    with caplog.at_level(logging.DEBUG, logger="gateway.run"):
        assert await runner._notify_interrupted_cron_jobs([job["id"]]) == 0
    warned = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING and job["id"] in r.getMessage()]
    assert warned
    assert not any("987654321" in m or "was interrupted" in m for m in warned)


@pytest.mark.asyncio
async def test_muted_channel_gives_no_warning(caplog):
    runner, adapter = make_restart_runner()
    runner.adapters = {}
    runner.config.platforms[Platform.TELEGRAM].gateway_restart_notification = False
    job = _job()
    with caplog.at_level(logging.DEBUG, logger="gateway.run"):
        assert await runner._notify_interrupted_cron_jobs([job["id"]]) == 0
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


@pytest.mark.asyncio
async def test_paused_owner_chat_is_one_info_line_and_no_warning(monkeypatch, caplog):
    runner, adapter = make_restart_runner()
    job = _job()
    monkeypatch.setattr("gateway.owner_channel_pause.refuses_report", lambda p, c: True)
    with caplog.at_level(logging.DEBUG, logger="gateway.run"):
        assert await runner._notify_interrupted_cron_jobs([job["id"]]) == 0
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    info = [r for r in caplog.records if r.levelno == logging.INFO and job["id"] in r.getMessage()]
    assert len(info) == 1 and "123456" not in info[0].getMessage()


@pytest.mark.asyncio
async def test_pause_check_error_is_a_warning_naming_the_job(monkeypatch, caplog):
    runner, adapter = make_restart_runner()
    job = _job()

    def boom(p, c):
        raise OSError("pause record unreadable")

    monkeypatch.setattr("gateway.owner_channel_pause.refuses_report", boom)
    with caplog.at_level(logging.DEBUG, logger="gateway.run"):
        assert await runner._notify_interrupted_cron_jobs([job["id"]]) == 0
    assert adapter.sent == []
    assert any(r.levelno >= logging.WARNING and job["id"] in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_job_name_with_multibyte_and_nul_text_is_sent_intact():
    from cron.jobs import create_job
    runner, adapter = make_restart_runner()
    name = "täglich 日本語 🚀\x00end"
    job = create_job(prompt="x", schedule="every 1h", name=name, deliver="telegram:123456")
    assert await runner._notify_interrupted_cron_jobs([job["id"]]) == 1
    assert len(_notices(adapter)) == 1 and "日本語 🚀" in adapter.sent[0]


@pytest.mark.asyncio
async def test_job_record_without_name_uses_its_id():
    runner, adapter = make_restart_runner()
    job = _job()
    stored = dict(job)
    stored.pop("name", None)
    with patch("cron.jobs.get_job", return_value=stored):
        assert await runner._notify_interrupted_cron_jobs([job["id"]]) == 1
    assert job["id"] in adapter.sent[0]


@pytest.mark.asyncio
async def test_unknown_job_id_is_skipped_with_a_warning(caplog):
    runner, adapter = make_restart_runner()
    with caplog.at_level(logging.DEBUG, logger="gateway.run"):
        assert await runner._notify_interrupted_cron_jobs(["nosuchjob0001"]) == 0
    assert adapter.sent == []
    assert any(r.levelno >= logging.WARNING and "nosuchjob0001" in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_unavailable_scheduler_is_a_warning(monkeypatch, caplog):
    import sys
    runner, adapter = make_restart_runner()
    job = _job()
    monkeypatch.setitem(sys.modules, "cron.scheduler", None)
    with caplog.at_level(logging.DEBUG, logger="gateway.run"):
        assert await runner._notify_interrupted_cron_jobs([job["id"]]) == 0
    assert adapter.sent == []
    assert any(r.levelno == logging.WARNING and "unavailable" in r.getMessage() for r in caplog.records)
