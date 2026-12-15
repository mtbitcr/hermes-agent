"""Delivery records for scheduled report runs.

Each test drives the real ``cron.scheduler._deliver_result`` (or the real run
body) with fake platform adapters and a real event loop, then reads back what
the delivery record store says happened to each chat target.
"""

import asyncio
import contextlib
import importlib
import logging
import os
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import yaml

from cron import scheduler
from cron.scheduler_preflight import SharedRouteAdapters, _primary_profile_routes_for_current_home
from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult, utf16_len
from gateway.relay.adapter import RelayAdapter
from gateway.relay.descriptor import CONTRACT_VERSION, CapabilityDescriptor
from hermes_constants import get_hermes_home, reset_hermes_home_override, set_hermes_home_override

REPO_ROOT = Path(__file__).resolve().parents[2]
CHAT = "-1009876543210"
OTHER_CHAT = "-1001111111111"
ROUTED_CHAT = "-1005555555555"
BLOCKED = "Forbidden: bot was blocked by the user"
STANDALONE_BLOCKED = {"error": "Telegram send failed: " + BLOCKED}
DAY = 86400.0
NOW = 1_790_000_000.0


def _store():
    return importlib.import_module("cron.delivery_record")


class FakeTelegram:
    """Live Telegram adapter double that keeps what it was handed."""

    platform = Platform.TELEGRAM
    MAX_MESSAGE_LENGTH = 4096

    def __init__(self, reply=None, *, block=False, document_reply=None):
        self.reply = reply
        self.block = block
        self.document_reply = document_reply
        self.sent = []
        self.documents = []

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        self.sent.append(content)
        if self.block:
            await asyncio.sleep(3600)
        if isinstance(self.reply, BaseException):
            raise self.reply
        return self.reply if self.reply is not None else _acked("101")

    async def send_document(self, chat_id, file_path, metadata=None, **_kwargs):
        self.documents.append(file_path)
        if self.document_reply is not None:
            return self.document_reply
        return SendResult(success=True, message_id="d1")


def _acked(*ids):
    """The native Telegram sender's reply: the first message's id and the id of every chunk it sent."""
    return SendResult(success=True, message_id=ids[0], raw_response={"message_ids": list(ids)})


@pytest.fixture()
def live_loop():
    """A running gateway-style event loop on its own thread."""
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    ready = threading.Event()
    loop.call_soon_threadsafe(ready.set)
    assert ready.wait(10)
    yield loop

    async def cancel_pending():
        current = asyncio.current_task()
        pending = [task for task in asyncio.all_tasks() if task is not current]
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)

    asyncio.run_coroutine_threadsafe(cancel_pending(), loop).result(timeout=10)
    loop.call_soon_threadsafe(loop.stop)
    thread.join(timeout=10)
    loop.close()


@pytest.fixture()
def satellite(tmp_path, monkeypatch):
    """A profile home whose primary gateway routes exactly one Telegram chat to it."""
    root = tmp_path / "root"
    home = root / "profiles" / "reports"
    home.mkdir(parents=True)
    route = {"name": "Ops room", "platform": "telegram", "chat_id": ROUTED_CHAT, "profile": "reports"}
    (root / "config.yaml").write_text(
        yaml.safe_dump({"gateway": {"profile_routes": [route]}}), encoding="utf-8"
    )
    monkeypatch.setattr("hermes_constants.get_default_hermes_root", lambda: root)
    token = set_hermes_home_override(str(home))
    try:
        routes = _primary_profile_routes_for_current_home()
        assert [item.name for item in routes] == ["Ops room"]
        yield routes
    finally:
        reset_hermes_home_override(token)


def _config(*platforms):
    config = MagicMock()
    config.platforms = {platform: PlatformConfig(enabled=True) for platform in platforms}
    config.get_home_channel = lambda _platform: None
    return config


def _job(*chats):
    return {
        "id": "job-report",
        "name": "Daily report",
        "deliver": ",".join(f"telegram:{chat}" for chat in chats),
    }


def _sent_ok(chat_id):
    return {"success": True, "platform": "telegram", "chat_id": chat_id, "message_id": "201"}


def _deliver(job, content, *, adapters=None, loop=None, standalone_reply=None, config=None,
             execution_id="exec-1"):
    """Run the real _deliver_result inside a recording; return (error, record, standalone sends)."""
    store = _store()
    standalone = []

    async def fake_send(platform, pconfig, chat_id, message, thread_id=None, media_files=None, **_kwargs):
        standalone.append(message)
        return standalone_reply if standalone_reply is not None else _sent_ok(chat_id)

    settings = _config(Platform.TELEGRAM) if config is None else config
    load_settings = (
        {"side_effect": settings} if isinstance(settings, Exception) else {"return_value": settings}
    )
    with (
        patch("gateway.config.load_gateway_config", **load_settings),
        patch("cron.scheduler.load_config", return_value={"cron": {"wrap_response": False}}),
        patch("tools.send_message_tool._send_to_platform", new=fake_send),
        store.recording(execution_id, job["id"]),
    ):
        error = scheduler._deliver_result(job, content, adapters=adapters, loop=loop)
    return error, store.load(execution_id), standalone


def _outcome(record, index=0):
    target = record["targets"][index]
    return target["state"], target["reason"]


class _ShortWait:
    """Future proxy whose result() gives up after 0.2 s instead of the 60 s live budget."""

    def __init__(self, future):
        self._future = future

    def result(self, timeout=None):
        return self._future.result(timeout=0.2)

    def cancel(self):
        return self._future.cancel()


def _short_live_waits(monkeypatch):
    import agent.async_utils as async_utils

    real_schedule = async_utils.safe_schedule_threadsafe

    def schedule(coro, loop, **kwargs):
        future = real_schedule(coro, loop, **kwargs)
        return None if future is None else _ShortWait(future)

    monkeypatch.setattr(async_utils, "safe_schedule_threadsafe", schedule)


def test_live_delivery_reads_delivered_with_the_attachment_handed_over(tmp_path, live_loop):
    report = tmp_path / "report.txt"
    report.write_text("numbers", encoding="utf-8")
    fake = FakeTelegram()

    error, record, standalone = _deliver(
        _job(CHAT), f"Numbers are up.\nMEDIA:{report}",
        adapters={Platform.TELEGRAM: fake}, loop=live_loop,
    )

    assert error is None
    assert fake.sent == ["Numbers are up."]
    assert [Path(path).name for path in fake.documents] == ["report.txt"]
    assert standalone == []
    assert record["job_id"] == "job-report"
    assert _outcome(record) == ("delivered", None)
    assert record["attachments"] == [{"path": fake.documents[0], "is_voice": False}]
    target = record["targets"][0]
    assert (target["platform"], target["chat_id"], target["text"]) == ("telegram", CHAT, "Numbers are up.")


def test_saved_text_is_exactly_what_the_live_adapter_received(live_loop):
    fake = FakeTelegram()

    error, record, standalone = _deliver(
        _job(CHAT), "  Numbers are up.\n\n", adapters={Platform.TELEGRAM: fake}, loop=live_loop,
    )

    assert error is None
    assert standalone == []
    assert _outcome(record) == ("delivered", None)
    assert record["targets"][0]["text"] == fake.sent[0] == "Numbers are up."


def test_saved_text_is_exactly_what_the_standalone_sender_received():
    error, record, standalone = _deliver(_job(CHAT), "  Numbers are up.\n\n")

    assert error is None
    assert _outcome(record) == ("delivered", None)
    assert record["targets"][0]["text"] == standalone[0]
    assert standalone[0].strip() == "Numbers are up."


def test_platform_refusal_on_both_paths_reads_failed(live_loop):
    fake = FakeTelegram(SendResult(success=False, error=BLOCKED))

    error, record, standalone = _deliver(
        _job(CHAT), "Numbers are up.", adapters={Platform.TELEGRAM: fake}, loop=live_loop,
        standalone_reply=STANDALONE_BLOCKED,
    )

    assert error
    assert fake.sent == ["Numbers are up."]
    assert standalone == ["Numbers are up."]
    assert _outcome(record) == ("failed", "platform_refused")


def test_standalone_platform_refusal_without_message_id_reads_failed():
    error, record, standalone = _deliver(
        _job(CHAT), "Numbers are up.", standalone_reply=STANDALONE_BLOCKED,
    )

    assert error
    assert standalone == ["Numbers are up."]
    assert _outcome(record) == ("failed", "platform_refused")


def test_refusal_that_still_carries_a_message_id_reads_unknown():
    error, record, _standalone = _deliver(
        _job(CHAT), "Numbers are up.", standalone_reply=dict(STANDALONE_BLOCKED, message_id="m7"),
    )

    assert error
    assert _outcome(record) == ("unknown", "error_after_handover")


def test_route_refusal_reads_failed(satellite, live_loop):
    fake = FakeTelegram()

    error, record, standalone = _deliver(
        _job(CHAT), "Numbers are up.",
        adapters=SharedRouteAdapters({Platform.TELEGRAM: fake}, satellite), loop=live_loop,
    )

    assert error
    assert fake.sent == []
    assert standalone == []
    assert _outcome(record) == ("failed", "route_refused")


def test_routed_target_without_a_live_main_bot_reads_no_connection(satellite, live_loop):
    error, record, standalone = _deliver(
        _job(ROUTED_CHAT), "Numbers are up.", adapters=SharedRouteAdapters({}, satellite), loop=live_loop,
    )

    assert error
    assert standalone == []
    assert _outcome(record) == ("failed", "no_connection")


def test_platform_without_a_connection_reads_no_connection():
    error, record, standalone = _deliver(_job(CHAT), "Numbers are up.", config=_config())

    assert error
    assert standalone == []
    assert _outcome(record) == ("failed", "no_connection")


def test_unloadable_settings_mark_every_target_failed():
    error, record, standalone = _deliver(
        _job(CHAT, OTHER_CHAT), "Numbers are up.", config=RuntimeError("config.yaml is unreadable"),
    )

    assert error
    assert standalone == []
    assert [target["chat_id"] for target in record["targets"]] == [CHAT, OTHER_CHAT]
    assert [_outcome(record, index) for index in (0, 1)] == [("failed", "settings_not_loaded")] * 2


def test_live_send_that_times_out_reads_unknown(live_loop, monkeypatch):
    _short_live_waits(monkeypatch)
    fake = FakeTelegram(block=True)

    error, record, _standalone = _deliver(
        _job(CHAT), "Numbers are up.", adapters={Platform.TELEGRAM: fake}, loop=live_loop,
        standalone_reply=STANDALONE_BLOCKED,
    )

    assert error
    assert _outcome(record) == ("unknown", "timeout")


def test_error_after_hand_over_reads_unknown(live_loop):
    fake = FakeTelegram(ConnectionResetError("Connection reset by peer"))

    error, record, standalone = _deliver(
        _job(CHAT), "Numbers are up.", adapters={Platform.TELEGRAM: fake}, loop=live_loop,
        standalone_reply=STANDALONE_BLOCKED,
    )

    assert error
    assert fake.sent == ["Numbers are up."]
    assert standalone == ["Numbers are up."]
    assert _outcome(record) == ("unknown", "error_after_handover")


def test_text_sent_but_attachment_lost_reads_partly_sent(tmp_path, live_loop):
    report = tmp_path / "report.txt"
    report.write_text("numbers", encoding="utf-8")
    fake = FakeTelegram(document_reply=SendResult(success=False, error="upload failed"))

    error, record, standalone = _deliver(
        _job(CHAT), f"Numbers are up.\nMEDIA:{report}",
        adapters={Platform.TELEGRAM: fake}, loop=live_loop,
    )

    assert error is None
    assert fake.sent == ["Numbers are up."]
    assert len(fake.documents) == 1
    assert standalone == []
    assert _outcome(record) == ("unknown", "partly_sent")


def test_standalone_send_with_dropped_attachment_reads_partly_sent(tmp_path):
    report = tmp_path / "report.txt"
    report.write_text("numbers", encoding="utf-8")

    error, record, standalone = _deliver(
        _job(CHAT), f"Numbers are up.\nMEDIA:{report}",
        standalone_reply=dict(_sent_ok(CHAT), warnings=["Telegram media upload failed"]),
    )

    assert error is None
    assert len(standalone) == 1
    assert _outcome(record) == ("unknown", "partly_sent")


CHILD = """
import asyncio
import os
import sys
import threading
from unittest.mock import MagicMock, patch

from cron import delivery_record, scheduler
from gateway.config import Platform, PlatformConfig

marker, chat = sys.argv[1], sys.argv[2]


class BlockingTelegram:
    platform = Platform.TELEGRAM
    MAX_MESSAGE_LENGTH = 4096

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        with open(marker + ".tmp", "w", encoding="utf-8") as handle:
            handle.write(content)
        os.replace(marker + ".tmp", marker)
        await asyncio.sleep(3600)


async def no_standalone(*_args, **_kwargs):
    return {"error": "the standalone path must not run in this test"}


loop = asyncio.new_event_loop()
threading.Thread(target=loop.run_forever, daemon=True).start()
ready = threading.Event()
loop.call_soon_threadsafe(ready.set)
ready.wait(30)
config = MagicMock()
config.platforms = {Platform.TELEGRAM: PlatformConfig(enabled=True)}
job = {"id": "job-killed", "name": "Killed report", "deliver": "telegram:" + chat}
with (
    patch("gateway.config.load_gateway_config", return_value=config),
    patch("cron.scheduler.load_config", return_value={"cron": {"wrap_response": False}}),
    patch("tools.send_message_tool._send_to_platform", new=no_standalone),
    delivery_record.recording("exec-killed", job["id"]),
):
    scheduler._deliver_result(
        job, "Numbers are up.", adapters={Platform.TELEGRAM: BlockingTelegram()}, loop=loop
    )
"""


def test_run_killed_mid_send_reads_unknown(tmp_path):
    script = tmp_path / "killed_delivery.py"
    script.write_text(CHILD, encoding="utf-8")
    marker = tmp_path / "handed-over.txt"
    child_errors = tmp_path / "child-stderr.txt"
    with open(child_errors, "wb") as stderr:
        child = subprocess.Popen(
            [sys.executable, str(script), str(marker), CHAT],
            cwd=tmp_path,
            env=dict(os.environ, PYTHONPATH=str(REPO_ROOT)),
            stdout=subprocess.DEVNULL,
            stderr=stderr,
        )
    try:
        deadline = time.monotonic() + 60
        while not marker.exists():
            if child.poll() is not None:
                pytest.fail("child ended before the send: " + child_errors.read_text(errors="replace")[-3000:])
            if time.monotonic() > deadline:
                pytest.fail("child never reached the platform send")
            time.sleep(0.05)
    finally:
        child.kill()
        child.wait(timeout=30)

    record = _store().load("exec-killed")
    assert _outcome(record) == ("unknown", "interrupted")
    assert record["targets"][0]["text"] == marker.read_text(encoding="utf-8")


def _patch_report_run(monkeypatch, results):
    outcomes = iter(results)
    monkeypatch.setattr(scheduler, "run_job", lambda job, **_kwargs: next(outcomes))
    monkeypatch.setattr(scheduler, "save_job_output", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(scheduler, "mark_job_run", lambda *_args, **_kwargs: True)


@contextlib.contextmanager
def _standalone_telegram(sent):
    async def fake_send(platform, pconfig, chat_id, message, thread_id=None, media_files=None, **_kwargs):
        sent.append(message)
        return _sent_ok(chat_id)

    with (
        patch("gateway.config.load_gateway_config", return_value=_config(Platform.TELEGRAM)),
        patch("cron.scheduler.load_config", return_value={"cron": {"wrap_response": False}}),
        patch("tools.send_message_tool._send_to_platform", new=fake_send),
    ):
        yield


def test_two_runs_in_the_same_second_keep_separate_records(monkeypatch):
    from cron.executions import list_executions

    store = _store()
    monkeypatch.setattr(store, "_clock", lambda: NOW)
    _patch_report_run(monkeypatch, [
        (True, "output", "first report", None),
        (True, "output", "second report", None),
    ])
    job = {"id": "job-twice", "name": "Twice", "deliver": f"telegram:{CHAT}"}
    sent = []

    with _standalone_telegram(sent):
        assert scheduler.run_one_job(dict(job)) is True
        assert scheduler.run_one_job(dict(job)) is True

    rows = list_executions(job_id="job-twice")
    assert len(rows) == 2
    assert sent == ["first report", "second report"]
    saved = sorted(store.load(row["id"])["targets"][0]["text"] for row in rows)
    assert saved == sorted(sent)


def test_failure_notice_is_not_recorded(monkeypatch):
    from cron.executions import list_executions

    store = _store()
    _patch_report_run(monkeypatch, [(False, "output", "", "provider exploded")])
    sent = []

    with _standalone_telegram(sent):
        job = {"id": "job-broken", "name": "Broken", "deliver": f"telegram:{CHAT}"}
        assert scheduler.run_one_job(job) is True

    rows = list_executions(job_id="job-broken")
    assert len(rows) == 1
    assert len(sent) == 1
    assert store.load(rows[0]["id"]) is None


def test_nothing_is_recorded_without_an_active_recording():
    store = _store()
    sent = []

    with _standalone_telegram(sent):
        assert scheduler._deliver_result(_job(CHAT), "Numbers are up.") is None

    assert sent == ["Numbers are up."]
    assert store.load("exec-1") is None
    assert not (get_hermes_home() / "cron" / "delivery_records.db").exists()


def test_each_profile_home_keeps_its_own_store(tmp_path):
    store = _store()
    alpha = tmp_path / "profiles" / "alpha"
    beta = tmp_path / "profiles" / "beta"
    alpha.mkdir(parents=True)
    beta.mkdir(parents=True)

    token = set_hermes_home_override(str(alpha))
    try:
        _deliver(_job(CHAT), "Alpha report.", execution_id="exec-alpha")
    finally:
        reset_hermes_home_override(token)

    token = set_hermes_home_override(str(beta))
    try:
        assert store.load("exec-alpha") is None
        assert not (beta / "cron" / "delivery_records.db").exists()
        _deliver(_job(CHAT), "Beta report.", execution_id="exec-beta")
    finally:
        reset_hermes_home_override(token)

    token = set_hermes_home_override(str(alpha))
    try:
        assert store.load("exec-alpha")["targets"][0]["text"] == "Alpha report."
        assert store.load("exec-beta") is None
    finally:
        reset_hermes_home_override(token)
    assert (alpha / "cron" / "delivery_records.db").exists()
    assert (beta / "cron" / "delivery_records.db").exists()
    assert not (get_hermes_home() / "cron" / "delivery_records.db").exists()


def test_recording_error_never_changes_delivery(tmp_path, caplog):
    broken = tmp_path / "broken-home"
    broken.mkdir()
    (broken / "cron").write_text("a file where the cron directory belongs", encoding="utf-8")
    caplog.set_level(logging.WARNING)

    token = set_hermes_home_override(str(broken))
    try:
        error, record, standalone = _deliver(_job(CHAT), "Numbers are up.")
    finally:
        reset_hermes_home_override(token)

    assert error is None
    assert standalone == ["Numbers are up."]
    assert record is None
    assert any(
        entry.name == "cron.delivery_record" and entry.levelno >= logging.WARNING
        for entry in caplog.records
    )


def test_old_records_are_pruned_but_never_inside_seven_days(monkeypatch):
    store = _store()
    monkeypatch.setattr(store, "MAX_RECORDS", 2)

    def deliver_at(moment, execution_id):
        monkeypatch.setattr(store, "_clock", lambda: moment)
        _deliver(_job(CHAT), "Numbers are up.", execution_id=execution_id)

    for index in range(3):
        deliver_at(NOW - 8 * DAY + index, f"old-{index}")
    for index in range(3):
        deliver_at(NOW - 6 * DAY + index, f"recent-{index}")
    deliver_at(NOW, "today")

    assert [store.load(f"old-{index}") for index in range(3)] == [None, None, None]
    assert all(store.load(f"recent-{index}") is not None for index in range(3))
    assert store.load("today") is not None


def _history(store, *execution_ids):
    rows = [{"id": execution_id, "status": "completed"} for execution_id in execution_ids]
    return store.history_deliveries(rows, now=NOW)


def test_store_file_is_private_under_a_permissive_umask():
    store = _store()
    previous = os.umask(0o022)
    try:
        _deliver(_job(CHAT), "Numbers are up.", standalone_reply=STANDALONE_BLOCKED)
    finally:
        os.umask(previous)

    path = store._path()
    assert path.stat().st_mode & 0o777 == 0o600
    assert path.parent.stat().st_mode & 0o777 == 0o700


def test_text_over_the_size_cap_is_not_kept_and_reads_output_expired(monkeypatch):
    store = _store()
    monkeypatch.setattr(store, "MAX_SAVED_TEXT_BYTES", 64, raising=False)
    monkeypatch.setattr(store, "_clock", lambda: NOW)

    _deliver(_job(CHAT), "X" * 65, standalone_reply=STANDALONE_BLOCKED, execution_id="big")
    _deliver(_job(CHAT), "X" * 64, standalone_reply=STANDALONE_BLOCKED, execution_id="fits")

    assert store.load("big")["text"] is None
    assert store.load("fits")["text"] == "X" * 64
    big, fits = _history(store, "big", "fits")
    assert big["resend"] == {"eligible": False, "reason": "output_expired", "attempts": []}
    assert fits["resend"] == {"eligible": True, "reason": None, "attempts": []}


def test_an_unreadable_stored_state_or_time_never_breaks_the_history(monkeypatch):
    store = _store()
    monkeypatch.setattr(store, "_clock", lambda: NOW)
    for execution_id in ("odd-state", "odd-time", "plain"):
        _deliver(_job(CHAT), "Numbers are up.", standalone_reply=STANDALONE_BLOCKED,
                 execution_id=execution_id)
    conn = sqlite3.connect(store._path())
    try:
        conn.execute("PRAGMA ignore_check_constraints = ON")
        conn.execute("UPDATE targets SET state='bogus' WHERE execution_id='odd-state'")
        conn.execute("UPDATE records SET created_at='not a time' WHERE execution_id='odd-time'")
        conn.commit()
    finally:
        conn.close()

    odd_state, odd_time, plain = _history(store, "odd-state", "odd-time", "plain")

    assert odd_state["state"] == "unknown"
    assert odd_state["targets"][0]["state"] == "unknown"
    assert odd_state["resend"]["eligible"] is False
    assert odd_time["resend"] == {"eligible": False, "reason": "output_expired", "attempts": []}
    assert plain["resend"] == {"eligible": True, "reason": None, "attempts": []}


@pytest.fixture()
def digits_route(tmp_path, monkeypatch):
    """A satellite home whose one route is named with the routed chat id minus its sign."""
    root = tmp_path / "root"
    home = root / "profiles" / "reports"
    home.mkdir(parents=True)
    route = {"name": "Ops " + ROUTED_CHAT.lstrip("-"), "platform": "telegram",
             "chat_id": ROUTED_CHAT, "profile": "reports"}
    (root / "config.yaml").write_text(
        yaml.safe_dump({"gateway": {"profile_routes": [route]}}), encoding="utf-8"
    )
    monkeypatch.setattr("hermes_constants.get_default_hermes_root", lambda: root)
    token = set_hermes_home_override(str(home))
    try:
        yield _primary_profile_routes_for_current_home()
    finally:
        reset_hermes_home_override(token)


def test_a_route_name_holding_the_chat_digits_is_not_shown(digits_route, live_loop):
    store = _store()
    fake = FakeTelegram()
    _deliver(
        _job(ROUTED_CHAT), "Numbers are up.",
        adapters=SharedRouteAdapters({Platform.TELEGRAM: fake}, digits_route), loop=live_loop,
    )
    assert fake.sent == ["Numbers are up."]

    [delivery] = store.history_deliveries([{"id": "exec-1", "status": "completed"}], now=None)

    assert [target["label"] for target in delivery["targets"]] == ["Telegram"]
    assert ROUTED_CHAT.lstrip("-") not in str(delivery)


# --- the acceptance_verified marker: a delivered target whose platform reply named its message ----

def _acceptance(execution_id):
    """One run's stored targets as (position, state, acceptance verified), read straight from the
    store file rather than through the module under test."""
    with contextlib.closing(sqlite3.connect(_store()._path())) as conn:
        return conn.execute(
            "SELECT t.position, t.state, EXISTS (SELECT 1 FROM acceptance_verified a "
            "WHERE a.execution_id = t.execution_id AND a.position = t.position) "
            "FROM targets t WHERE t.execution_id=? ORDER BY t.position",
            (execution_id,),
        ).fetchall()


class _AcksOnly(FakeTelegram):
    """Live double whose reply names a message only for the ``acked`` chats; others get bare success."""

    def __init__(self, *acked):
        super().__init__()
        self.acked = acked

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        self.sent.append(content)
        return _acked("101") if chat_id in self.acked else SendResult(success=True)


@pytest.mark.parametrize("reply", [
    _acked("101"),
    _acked("101", "102"),
    SendResult(success=True, message_id=101, raw_response={"message_ids": [101]}),
], ids=["one-chunk", "every-chunk-positive", "integer-id"])
def test_live_reply_naming_its_message_is_delivered_but_never_verified(live_loop, reply):
    """The live adapter's reply names its message ids and the topic it asked for, never the chat and
    topic Telegram acknowledged for each part: it reads delivered and is never verified."""
    error, record, standalone = _deliver(
        _job(CHAT), "Numbers are up.", adapters={Platform.TELEGRAM: FakeTelegram(reply)}, loop=live_loop,
    )

    assert (error, standalone) == (None, [])
    assert _outcome(record) == ("delivered", None)
    assert _acceptance("exec-1") == [(0, "delivered", 0)]


@pytest.mark.parametrize("reply", [
    SendResult(success=True, message_id="0"),
    SendResult(success=True, message_id=0),
    _acked("0"),
    _acked("101", "0"),
    SendResult(success=True, message_id="101", raw_response={"message_ids": []}),
    SendResult(success=True, message_id="101", raw_response={"message_ids": "101"}),
    SendResult(success=True, message_id="101", continuation_message_ids=("0",)),
    SendResult(success=True, message_id="m1"),
    SendResult(success=True, message_id="-1"),
    SendResult(success=True, message_id=-1),
    SendResult(success=True, message_id="消息-7"),
    SendResult(success=True, message_id="\x00"),
    SendResult(success=True, message_id="１０１"),
    SendResult(success=True, message_id="0101"),
    SendResult(success=True, message_id=True),
], ids=[
    "zero-text-id", "zero-id", "queued-only-chunk", "queued-second-chunk", "empty-chunk-list",
    "unlisted-chunks", "queued-continuation", "not-a-native-id", "negative-text-id", "negative-id",
    "multibyte-id", "nul-id", "full-width-digits", "leading-zero", "boolean-id",
])
def test_live_reply_that_does_not_prove_every_part_accepted_is_never_verified(live_loop, reply):
    error, record, standalone = _deliver(
        _job(CHAT), "Numbers are up.", adapters={Platform.TELEGRAM: FakeTelegram(reply)}, loop=live_loop,
    )

    assert (error, standalone) == (None, [])
    assert _outcome(record) == ("delivered", None)
    assert _acceptance("exec-1") == [(0, "delivered", 0)]


@pytest.mark.parametrize("document_reply", [
    None, SendResult(success=True), SendResult(success=True, message_id="0"),
], ids=["acknowledged-attachment", "bare-success-attachment", "queued-attachment"])
def test_live_text_receipt_never_verifies_a_report_sent_with_attachments(tmp_path, live_loop, document_reply):
    report = tmp_path / "report.txt"
    report.write_text("numbers", encoding="utf-8")
    fake = FakeTelegram(document_reply=document_reply)

    error, record, standalone = _deliver(
        _job(CHAT), f"Numbers are up.\nMEDIA:{report}", adapters={Platform.TELEGRAM: fake}, loop=live_loop,
    )

    assert (error, standalone, len(fake.documents)) == (None, [], 1)
    assert _outcome(record) == ("delivered", None)
    assert _acceptance("exec-1") == [(0, "delivered", 0)]


@pytest.mark.parametrize("reply", [
    SendResult(success=True),
    SendResult(success=True, message_id=""),
], ids=["no-message-id", "empty-message-id"])
def test_live_bare_success_reads_delivered_but_never_verified(live_loop, reply):
    error, record, standalone = _deliver(
        _job(CHAT), "Numbers are up.", adapters={Platform.TELEGRAM: FakeTelegram(reply)}, loop=live_loop,
    )

    assert (error, standalone) == (None, [])
    assert _outcome(record) == ("delivered", None)
    assert _acceptance("exec-1") == [(0, "delivered", 0)]


class _UnreadableReceipt:
    """A successful live reply whose message id raises when read."""

    success = True
    error = None
    raw_response = None

    @property
    def message_id(self):
        raise RuntimeError("unreadable reply")


class _UnreadableIdsReply(dict):
    """A successful standalone reply whose message ids raise when read."""

    def get(self, key, default=None):
        if key in ("message_id", "message_ids"):
            raise RuntimeError("unreadable reply")
        return super().get(key, default)


def test_a_live_reply_that_cannot_be_read_stays_delivered_and_unverified(live_loop):
    error, record, standalone = _deliver(
        _job(CHAT), "Numbers are up.", adapters={Platform.TELEGRAM: FakeTelegram(_UnreadableReceipt())},
        loop=live_loop,
    )

    assert (error, standalone) == (None, [])
    assert _outcome(record) == ("delivered", None)
    assert _acceptance("exec-1") == [(0, "delivered", 0)]


def _standalone_ok(**fields):
    return {"success": True, "platform": "telegram", "chat_id": CHAT, **fields}


@pytest.fixture()
def telegram_constants(monkeypatch):
    """The standalone sender formats with python-telegram-bot's parse modes. Where the package is
    absent, a stub of them lets its real formatter run; the adapter is imported first, without it."""
    importlib.import_module("plugins.platforms.telegram.adapter")
    try:
        importlib.import_module("telegram.constants")
    except ImportError:
        constants = SimpleNamespace(ParseMode=SimpleNamespace(MARKDOWN_V2="MarkdownV2", HTML="HTML"))
        monkeypatch.setitem(sys.modules, "telegram", SimpleNamespace(constants=constants))
        monkeypatch.setitem(sys.modules, "telegram.constants", constants)


@pytest.mark.parametrize("reply, verified", [
    (_sent_ok(CHAT), 0),
    (_standalone_ok(message_id=201), 0),
    (_standalone_ok(message_id="201", message_ids=["201"]), 0),
    (_standalone_ok(message_ids=["201", "202"]), 0),
    (_standalone_ok(message_id="202", message_ids=["201", "0"]), 0),
    (_standalone_ok(message_id="s1"), 0),
    (_standalone_ok(message_id="0"), 0),
    (_standalone_ok(message_id="-1"), 0),
    (_standalone_ok(message_id=-1), 0),
    (_standalone_ok(message_id="消息-7"), 0),
    (_standalone_ok(message_id="\x00"), 0),
    (_standalone_ok(message_id="１０１"), 0),
    (_standalone_ok(message_id=True), 0),
    (_standalone_ok(), 0),
    (_standalone_ok(message_id=""), 0),
    (_standalone_ok(message_id=0), 0),
    (_standalone_ok(message_id=None, message_ids=[]), 0),
    (_UnreadableIdsReply(_sent_ok(CHAT)), 0),
], ids=[
    "message-id", "integer-id", "listed-id", "ids-without-message-id", "queued-listed-id", "not-a-native-id",
    "zero-text-id", "negative-text-id", "negative-id", "multibyte-id", "nul-id", "full-width-digits",
    "boolean-id", "no-message-id", "empty-message-id", "zero-id", "empty-message-ids", "unreadable-ids",
])
def test_standalone_reply_is_never_verified_whatever_message_it_names(reply, verified, telegram_constants):
    """The standalone sender's reply echoes the chat asked for and names no topic, whatever message
    it names: it cannot prove where Telegram put the message, so no reply is verified."""
    error, record, standalone = _deliver(_job(CHAT), "Numbers are up.", standalone_reply=reply)

    assert error is None
    assert standalone == ["Numbers are up."]
    assert _outcome(record) == ("delivered", None)
    assert _acceptance("exec-1") == [(0, "delivered", verified)]
    # No marker row is stored, and no message id the platform gave lands in the store.
    with contextlib.closing(sqlite3.connect(_store()._path())) as conn:
        assert [tuple(row) for row in conn.execute("SELECT * FROM acceptance_verified")] == []


@pytest.mark.parametrize("case", ["multipart-text", "attachment", "other-platform"])
def test_standalone_reply_that_names_only_one_part_is_never_verified(case, tmp_path, telegram_constants):
    """The standalone sender's reply names one message only: a report it sent in several parts or
    with an attachment, or a reply from another platform, is delivered but never verified."""
    job, content, config, reply = _job(CHAT), "Numbers are up.", None, _sent_ok(CHAT)
    if case == "multipart-text":
        content = "Numbers are up. " * 400
    elif case == "attachment":
        report = tmp_path / "report.txt"
        report.write_text("numbers", encoding="utf-8")
        content = f"Numbers are up.\nMEDIA:{report}"
    else:
        job = dict(job, deliver="discord:123456789012345678")
        config, reply = _config(Platform.DISCORD), dict(_sent_ok("123456789012345678"), platform="discord")

    error, record, standalone = _deliver(job, content, standalone_reply=reply, config=config)

    assert (error, len(standalone)) == (None, 1)
    assert _outcome(record) == ("delivered", None)
    assert _acceptance("exec-1") == [(0, "delivered", 0)]


TOPIC = "42"


def _topic_reply(fallback, *ids):
    """The native live sender's reply to a topic send: every chunk's id, the topic it asked for and
    whether, that topic not being found, it sent to the bare chat instead."""
    return SendResult(success=True, message_id=ids[0], raw_response={
        "message_ids": list(ids), "requested_thread_id": int(TOPIC), "thread_fallback": fallback})


@pytest.mark.parametrize("thread, reply, verified", [
    (TOPIC, _topic_reply(True, "101"), 0),
    (TOPIC, _topic_reply(True, "101", "102"), 0),
    (TOPIC, _topic_reply(1, "101"), 0),
    (None, _topic_reply(True, "101"), 0),
    (TOPIC, _acked("101"), 0),
    (TOPIC, SendResult(success=True, message_id="101"), 0),
    (TOPIC, _topic_reply(False, "101"), 0),
    (TOPIC, _topic_reply(False, "101", "102"), 0),
    (None, _topic_reply(False, "101"), 0),
], ids=[
    "fell-back", "fell-back-every-chunk", "fell-back-flag-not-a-bool", "fell-back-on-a-plain-chat",
    "reply-silent-on-the-topic", "rich-reply-names-no-topic", "exact-topic", "exact-topic-every-chunk",
    "plain-chat-reply-names-a-topic",
])
def test_live_send_is_never_verified_whatever_destination_its_reply_shows(live_loop, thread, reply, verified):
    """The live reply's topic is the one the send asked for, and its fallback flag is the adapter's
    own: neither is Telegram's acknowledgement, so even the exact topic without fallback proves nothing."""
    fake = FakeTelegram(reply)
    target = f"{CHAT}:{thread}" if thread else CHAT

    _error, record, standalone = _deliver(
        _job(target), "Numbers are up.", adapters={Platform.TELEGRAM: fake}, loop=live_loop,
    )

    assert (record["targets"][0]["thread_id"], fake.sent, standalone) == (thread, ["Numbers are up."], [])
    assert _outcome(record) == ("delivered", None)
    assert _acceptance("exec-1") == [(0, "delivered", verified)]


class _LiveBot:
    """python-telegram-bot's Bot as the live adapter drives it: it keeps the topic each message was
    sent to and hands out the given message ids in turn."""

    def __init__(self, *ids):
        self.ids, self.sent = list(ids), []

    async def send_message(self, chat_id, text, **kwargs):
        self.sent.append(kwargs.get("message_thread_id"))
        return SimpleNamespace(message_id=self.ids.pop(0))


def _live_telegram(bot, monkeypatch):
    """The real live Telegram adapter, its bot a double; where python-telegram-bot is absent, a stub
    of its parse modes."""
    module = importlib.import_module("plugins.platforms.telegram.adapter")
    if module.ParseMode is None:
        monkeypatch.setattr(module, "ParseMode", SimpleNamespace(MARKDOWN_V2="MarkdownV2", HTML="HTML"))
    adapter = object.__new__(module.TelegramAdapter)
    adapter.config = adapter._config = PlatformConfig(enabled=True, token="fake-token")
    adapter.platform = adapter._platform = Platform.TELEGRAM
    adapter._connected, adapter._bot, adapter._reply_to_mode = True, bot, "first"
    adapter._dm_topics, adapter._dm_topics_config = {}, []
    return adapter


@pytest.mark.parametrize("thread, sent_to, verified", [
    ("1", None, 0),
    (TOPIC, int(TOPIC), 0),
], ids=["general-topic-sent-to-the-bare-chat", "exact-topic"])
def test_live_topic_send_is_never_verified_even_when_its_reply_names_that_topic(
        live_loop, monkeypatch, thread, sent_to, verified):
    """The real live adapter sends the General topic (1) to the bare chat and reports no fallback:
    that reply does not show the chat has or took the topic. Nor does the exact topic's reply, which
    names the topic asked for, not the one Telegram acknowledged."""
    bot = _LiveBot(101)

    _error, record, standalone = _deliver(
        _job(f"{CHAT}:{thread}"), "Numbers are up.",
        adapters={Platform.TELEGRAM: _live_telegram(bot, monkeypatch)}, loop=live_loop,
    )

    assert (record["targets"][0]["thread_id"], bot.sent, standalone) == (thread, [sent_to], [])
    assert _outcome(record) == ("delivered", None)
    assert _acceptance("exec-1") == [(0, "delivered", verified)]


@pytest.mark.parametrize("thread, sent_to", [
    ("042", 42), ("４２", 42), ("0", 0),
], ids=["leading-zero-normalized", "multibyte-digits-normalized", "zero"])
def test_live_topic_route_that_is_not_the_saved_topic_is_never_verified(live_loop, monkeypatch, thread, sent_to):
    """The real live adapter normalizes the saved topic before it sends: a route that is not exactly
    the saved positive topic proves nothing about it."""
    bot = _LiveBot(101)

    _error, record, standalone = _deliver(
        _job(f"{CHAT}:{thread}"), "Numbers are up.",
        adapters={Platform.TELEGRAM: _live_telegram(bot, monkeypatch)}, loop=live_loop,
    )

    assert (record["targets"][0]["thread_id"], bot.sent, standalone) == (thread, [sent_to], [])
    assert _outcome(record) == ("delivered", None)
    assert _acceptance("exec-1") == [(0, "delivered", 0)]


class _UnreadableRoute(dict):
    """A raw response whose route cannot be read."""

    def get(self, key, default=None):
        if key == "requested_thread_id":
            raise RuntimeError("route unreadable")
        return super().get(key, default)


@pytest.mark.parametrize("raw", [
    {"message_ids": ["101"], "thread_fallback": False},
    {"message_ids": ["101"], "requested_thread_id": None, "thread_fallback": False},
    {"message_ids": ["101"], "requested_thread_id": "", "thread_fallback": False},
    {"message_ids": ["101"], "requested_thread_id": True, "thread_fallback": False},
    {"message_ids": ["101"], "requested_thread_id": 7, "thread_fallback": False},
    {"message_ids": ["101"], "requested_thread_id": -int(TOPIC), "thread_fallback": False},
    {"message_ids": ["101"], "requested_thread_id": TOPIC + "\x00", "thread_fallback": False},
    _UnreadableRoute({"message_ids": ["101"], "requested_thread_id": int(TOPIC), "thread_fallback": False}),
], ids=[
    "route-missing", "route-omitted", "route-empty", "route-a-bool", "another-topic", "route-negative",
    "route-with-nul", "route-read-raises",
])
def test_live_reply_that_does_not_name_the_saved_topic_is_never_verified(live_loop, raw):
    fake = FakeTelegram(SendResult(success=True, message_id="101", raw_response=raw))

    _error, record, standalone = _deliver(
        _job(f"{CHAT}:{TOPIC}"), "Numbers are up.", adapters={Platform.TELEGRAM: fake}, loop=live_loop,
    )

    assert (record["targets"][0]["thread_id"], fake.sent, standalone) == (TOPIC, ["Numbers are up."], [])
    assert _outcome(record) == ("delivered", None)
    assert _acceptance("exec-1") == [(0, "delivered", 0)]


class _FakeBot:
    """python-telegram-bot's Bot as the standalone sender drives it: it hands out the given message
    ids in turn and, as Telegram does, refuses a topic it does not know."""

    def __init__(self, *ids, topics=()):
        self.ids, self.topics, self.sent = list(ids), topics, []

    async def send_message(self, chat_id, text, **kwargs):
        thread = kwargs.get("message_thread_id")
        if thread is not None and str(thread) not in self.topics:
            raise RuntimeError("Bad Request: message thread not found")
        self.sent.append((thread, text))
        return SimpleNamespace(message_id=self.ids.pop(0))


def _deliver_natively(job, content, bot):
    """Run the real _deliver_result through the real standalone Telegram sender, its bot a double."""
    store = _store()
    with (
        patch("gateway.config.load_gateway_config", return_value=_config(Platform.TELEGRAM)),
        patch("cron.scheduler.load_config", return_value={"cron": {"wrap_response": False}}),
        patch("tools.send_message_senders._telegram_bot", return_value=bot),
        store.recording("exec-1", job["id"]),
    ):
        error = scheduler._deliver_result(job, content, adapters=None, loop=None)
    return error, store.load("exec-1")


@pytest.mark.parametrize("thread, topics, sent_to, verified", [
    (TOPIC, (), None, 0),
    (TOPIC, (TOPIC,), int(TOPIC), 0),
    (None, (), None, 0),
], ids=["topic-not-found-sent-to-the-chat", "topic-reached-but-not-named", "exact-plain-chat"])
def test_standalone_topic_send_is_never_verified(thread, topics, sent_to, verified, telegram_constants):
    """The standalone sender retries a topic it cannot find without it, and its reply names no topic;
    it echoes the chat asked for, so even the exact plain chat proves nothing."""
    bot = _FakeBot(201, topics=topics)
    target = f"{CHAT}:{thread}" if thread else CHAT

    error, record = _deliver_natively(_job(target), "Numbers are up.", bot)

    assert (error, [to for to, _text in bot.sent]) == (None, [sent_to])
    assert record["targets"][0]["thread_id"] == thread
    assert _outcome(record) == ("delivered", None)
    assert _acceptance("exec-1") == [(0, "delivered", verified)]


def _expanding_table():
    """About 805 bytes of Markdown table, which the Telegram formatter turns into a labelled block per
    row: past 4096 UTF-16 units and so two sends, though twice its UTF-8 length is under 4096."""
    labels = ["Day", "Orders shipped from the north warehouse (units)", "Orders shipped from the south warehouse (units)"]
    lines = ["| " + " | ".join(labels) + " |", "|---|---|---|"]
    lines += [f"| D{day + 1} | {(day * 7 + 1) % 10} | {(day * 7 + 2) % 10} |" for day in range(43)]
    return "\n".join(lines)


@pytest.mark.parametrize("content, ids, sends, verified", [
    (_expanding_table(), (0, 201), 2, 0),
    (_expanding_table(), (202, 201), 2, 0),
    ("😀" * 2100, (202, 201), 2, 0),
    ("数字" * 750, (201,), 1, 0),
    ("Numbers are up. " * 160, (201,), 1, 0),
], ids=[
    "table-queued-first-part", "table-two-accepted-parts", "astral-text-over-the-limit-in-utf16",
    "multibyte-single-part", "long-single-part",
])
def test_standalone_text_is_never_verified_in_one_part_or_several(
    content, ids, sends, verified, telegram_constants,
):
    """The standalone sender's result never proves the destination, so its text is never verified,
    whether the sender sends it as one part or several."""
    bot = _FakeBot(*ids)

    error, record = _deliver_natively(_job(CHAT), content, bot)

    assert (error, len(bot.sent)) == (None, sends)
    assert _outcome(record) == ("delivered", None)
    assert _acceptance("exec-1") == [(0, "delivered", verified)]


def test_the_expanding_table_fixture_is_the_reported_one():
    table = _expanding_table().encode("utf-8")
    assert 795 <= len(table) <= 815 and 2 * len(table) <= 4096


@pytest.mark.parametrize("case", [
    "refused", "refused-naming-a-message", "error-after-handover", "timeout",
    "live-attachment-lost", "standalone-attachment-lost",
])
def test_a_target_that_is_not_delivered_is_never_verified(case, tmp_path, live_loop, monkeypatch):
    content, adapters, reply = "Numbers are up.", None, None
    if case == "refused":
        adapters = {Platform.TELEGRAM: FakeTelegram(SendResult(success=False, error=BLOCKED))}
        reply = STANDALONE_BLOCKED
    elif case == "refused-naming-a-message":
        reply = dict(STANDALONE_BLOCKED, message_id="m7")
    elif case == "error-after-handover":
        adapters = {Platform.TELEGRAM: FakeTelegram(ConnectionResetError("Connection reset by peer"))}
        reply = STANDALONE_BLOCKED
    elif case == "timeout":
        _short_live_waits(monkeypatch)
        adapters, reply = {Platform.TELEGRAM: FakeTelegram(block=True)}, STANDALONE_BLOCKED
    else:
        report = tmp_path / "report.txt"
        report.write_text("numbers", encoding="utf-8")
        content = f"Numbers are up.\nMEDIA:{report}"
        if case == "live-attachment-lost":
            failed_upload = SendResult(success=False, error="upload failed")
            adapters = {Platform.TELEGRAM: FakeTelegram(document_reply=failed_upload)}
        else:
            reply = dict(_sent_ok(CHAT), warnings=["Telegram media upload failed"])

    _error, record, _standalone = _deliver(
        _job(CHAT), content, adapters=adapters, loop=live_loop, standalone_reply=reply,
    )

    [(position, state, verified)] = _acceptance("exec-1")
    assert state in ("failed", "unknown")
    assert _outcome(record)[0] == state
    assert (position, verified) == (0, 0)


@pytest.mark.parametrize("chats, expected", [
    ((CHAT, OTHER_CHAT), [(0, "delivered", 0), (1, "delivered", 0)]),
    ((OTHER_CHAT, CHAT), [(0, "delivered", 0), (1, "delivered", 0)]),
], ids=["acked-first", "acked-last"])
def test_no_target_gains_a_marker_whichever_reply_it_gets(live_loop, chats, expected):
    """One chat's reply names its message, the other's names none: neither proves the destination."""
    fake = _AcksOnly(CHAT)

    error, record, standalone = _deliver(
        _job(*chats), "Numbers are up.", adapters={Platform.TELEGRAM: fake}, loop=live_loop,
    )

    assert (error, standalone) == (None, [])
    assert [_outcome(record, index) for index in (0, 1)] == [("delivered", None)] * 2
    assert _acceptance("exec-1") == expected


def _store_marker(execution_id):
    """A marker for target 0 of ``execution_id``, as the previous version stored it."""
    with contextlib.closing(sqlite3.connect(_store()._path())) as conn, conn:
        conn.execute("INSERT INTO acceptance_verified VALUES (?, 0)", (execution_id,))


def test_same_second_runs_keep_separate_markers(live_loop, monkeypatch):
    """A marker the previous version stored for one run stays with it when another run is recorded
    in the same second, and that run gains none."""
    monkeypatch.setattr(_store(), "_clock", lambda: NOW)

    _deliver(_job(CHAT), "First.", adapters={Platform.TELEGRAM: FakeTelegram()}, loop=live_loop,
             execution_id="exec-a")
    _store_marker("exec-a")
    _deliver(_job(CHAT), "Second.", adapters={Platform.TELEGRAM: FakeTelegram()},
             loop=live_loop, execution_id="exec-b")

    assert _acceptance("exec-a") == [(0, "delivered", 1)]
    assert _acceptance("exec-b") == [(0, "delivered", 0)]


def test_a_new_recording_of_the_same_run_drops_its_earlier_marker(live_loop):
    """A marker the previous version stored for a run is dropped when the run is recorded again, and
    the new recording adds none, though its live reply names its message."""
    _deliver(_job(CHAT), "Numbers are up.", adapters={Platform.TELEGRAM: FakeTelegram()}, loop=live_loop)
    _store_marker("exec-1")
    assert _acceptance("exec-1") == [(0, "delivered", 1)]

    _deliver(_job(CHAT), "Numbers are up.", adapters={Platform.TELEGRAM: FakeTelegram()}, loop=live_loop)

    assert _acceptance("exec-1") == [(0, "delivered", 0)]


def test_a_resend_never_marks_the_original_run_verified(live_loop):
    job = _job(CHAT)
    _error, record, _standalone = _deliver(job, "Numbers are up.", standalone_reply=STANDALONE_BLOCKED)
    assert _acceptance("exec-1") == [(0, "failed", 0)]
    fake = FakeTelegram()  # its reply names the message it made

    with (
        patch("gateway.config.load_gateway_config", return_value=_config(Platform.TELEGRAM)),
        patch("cron.scheduler.load_config", return_value={"cron": {"wrap_response": False}}),
    ):
        resend = scheduler._ResendDelivery(job["id"], scheduler._resolve_delivery_targets(job), [])
        scheduler._deliver_result(
            job, "Sent again.\nNumbers are up.", adapters={Platform.TELEGRAM: fake}, loop=live_loop,
            resend=resend,
        )
        resend.finish()

    assert fake.sent == ["Sent again.\nNumbers are up."]
    assert resend.outcomes == {0: ("delivered", None)}
    assert _acceptance("exec-1") == [(0, "failed", 0)]


class _OutcomeWriteFails:
    """A store connection, already open, whose write of a target's outcome fails."""

    def __init__(self, conn):
        self._conn = conn

    def execute(self, sql, *params):
        if sql.startswith("UPDATE targets SET state="):
            raise sqlite3.OperationalError("disk I/O error")
        return self._conn.execute(sql, *params)

    def __getattr__(self, name):
        return getattr(self._conn, name)


def test_an_outcome_write_that_fails_after_open_leaves_no_marker(live_loop, monkeypatch, caplog):
    store = _store()
    opened = store._transaction

    @contextlib.contextmanager
    def failing(path):
        with opened(path) as conn:
            yield _OutcomeWriteFails(conn)

    monkeypatch.setattr(store, "_transaction", failing)
    caplog.set_level(logging.WARNING)
    fake = FakeTelegram()

    error, _record, standalone = _deliver(
        _job(CHAT), "Numbers are up.", adapters={Platform.TELEGRAM: fake}, loop=live_loop,
    )

    assert (error, standalone, fake.sent) == (None, [], ["Numbers are up."])
    assert _acceptance("exec-1") == [(0, "pending", 0)]
    assert any(entry.name == "cron.delivery_record" for entry in caplog.records)


def test_a_store_of_the_previous_version_gains_no_marker_and_keeps_what_it_holds(monkeypatch):
    store = _store()
    monkeypatch.setattr(store, "_clock", lambda: NOW)
    path = store._path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(
            "CREATE TABLE records (execution_id TEXT PRIMARY KEY, job_id TEXT NOT NULL, "
            "created_at REAL NOT NULL, text TEXT, attachments TEXT NOT NULL DEFAULT '[]')"
        )
        conn.execute("CREATE INDEX idx_records_created ON records(created_at DESC, execution_id DESC)")
        conn.execute(
            "CREATE TABLE targets (execution_id TEXT NOT NULL, position INTEGER NOT NULL, "
            "platform TEXT NOT NULL, chat_id TEXT NOT NULL, thread_id TEXT, state TEXT NOT NULL "
            "CHECK(state IN ('pending','delivered','failed','unknown')), reason TEXT, sent_text TEXT, "
            "updated_at REAL NOT NULL, PRIMARY KEY (execution_id, position))"
        )
        conn.execute("INSERT INTO records VALUES ('exec-old', 'job-report', ?, 'Numbers é上.', '[]')",
                     (NOW,))
        conn.execute("INSERT INTO targets VALUES ('exec-old', 0, 'telegram', ?, NULL, 'delivered', NULL, NULL, ?)",
                     (CHAT, NOW))

    def held():
        with contextlib.closing(sqlite3.connect(path)) as conn:
            return [
                conn.execute("SELECT type, name, sql FROM sqlite_master WHERE tbl_name IN ('records','targets') "
                             "ORDER BY name").fetchall(),
                conn.execute("SELECT * FROM records").fetchall(),
                conn.execute("SELECT * FROM targets").fetchall(),
            ]

    before = held()

    record = store.load("exec-old")

    assert _outcome(record) == ("delivered", None)
    assert held() == before
    assert _acceptance("exec-old") == [(0, "delivered", 0)]


# --- the route that carried the send: no reply proves acceptance, not even the native list of parts --

REPORT = ("📈 Numbers are up.\n" * 220).strip()  # one Relay frame, two Telegram parts on either route


class _UnreadableList(dict):
    """A raw response whose list of the parts sent raises when read."""

    def get(self, key, default=None):
        if key == "message_ids":
            raise RuntimeError("unreadable list")
        return super().get(key, default)


class _UnreadableRaw:
    """A successful live reply naming a positive message id whose raw response raises when read."""

    success = True
    error = None
    message_id = "101"

    @property
    def raw_response(self):
        raise RuntimeError("unreadable reply")


def _listing(*ids):
    """A live reply naming message 101 whose list of the parts sent holds ``ids``."""
    return SendResult(success=True, message_id="101", raw_response={"message_ids": list(ids)})


def _note_live_reply(reply):
    """The recorder as the scheduler drives it for one Telegram chat whose live send took the text
    and answered ``reply``; returns the stored targets."""
    store = _store()
    with store.recording("exec-1", "job-report"):
        recorder = store.active_recorder()
        recorder.begin("Numbers are up.", [], [{"platform": "telegram", "chat_id": CHAT}])
        recorder.next_target()
        recorder.handing_over("Numbers are up.")
        recorder.note_sent(True, reply, sent_to=(CHAT, None))
    return _acceptance("exec-1")


@pytest.mark.parametrize("reply, verified", [
    (_acked("101"), 0),
    (_acked("101", "102"), 0),
    (_acked(101, 102), 0),
    (SendResult(success=True, message_id="101"), 0),
    (SendResult(success=True, message_id=101), 0),
    (SendResult(success=True, message_id="101", raw_response={"requested_thread_id": None,
                                                               "thread_fallback": False}), 0),
    (SendResult(success=True, message_id="101", raw_response={"message_ids": None}), 0),
    (SendResult(success=True, message_id="101", raw_response=["101"]), 0),
    (SendResult(success=True, message_id="101", continuation_message_ids=("102",)), 0),
    (SendResult(success=True, message_id="201", raw_response={"success": True, "message_id": "201"}), 0),
    ({"success": True, "message_id": "101"}, 0),
    (SendResult(success=True, message_id="101", raw_response={"message_ids": ()}), 0),
    (_listing(), 0),
    (_listing("101", 0), 0),
    (_listing("101", "0"), 0),
    (_listing("101", "-102"), 0),
    (_listing("101", -102), 0),
    (_listing("101", "m2"), 0),
    (_listing("101", "１０２"), 0),
    (_listing("101", "消息-7"), 0),
    (_listing("101", "\x00"), 0),
    (_listing("101", "102\x00"), 0),
    (_listing("101", None), 0),
    (_listing("101", True), 0),
    (SendResult(success=True, message_id="101", raw_response=_UnreadableList(message_ids=["101"])), 0),
    (_UnreadableRaw(), 0),
], ids=[
    "every-part-listed", "every-part-listed-two", "every-part-listed-integers", "one-rich-message",
    "integer-id", "raw-without-a-list", "list-none", "raw-not-a-dict", "continuation-only",
    "relay-connector-reply", "dict-reply", "empty-tuple", "empty-list", "listed-zero", "listed-zero-text",
    "listed-negative-text", "listed-negative", "listed-not-numeric", "listed-multibyte-digits",
    "listed-multibyte-text", "listed-nul", "listed-nul-suffix", "listed-none", "listed-boolean",
    "list-unreadable", "reply-unreadable",
])
def test_recorder_never_verifies_a_live_reply_whatever_parts_it_lists(reply, verified):
    """A live reply never proves acceptance: a list of every part by a distinct positive id names no
    chat and topic Telegram acknowledged, and one that names a single id and lists nothing (a Relay
    connector's, a single rich message's), is empty, holds an id that is not positive, or cannot be
    read proves even less."""
    assert _note_live_reply(reply) == [(0, "delivered", verified)]


def test_a_live_send_whose_carrying_route_is_not_shown_is_never_verified(live_loop, monkeypatch):
    """A router that sends without showing the adapter it resolved for the send: its reply cannot be
    taken for the native sender's, so the chat reads delivered and is never verified."""
    import gateway.delivery as delivery

    class _Unshown(delivery.DeliveryRouter):
        async def _deliver_to_platform(self, target, content, metadata):
            return await self.adapters[target.platform].send(target.chat_id, content, metadata=metadata)

    monkeypatch.setattr(delivery, "DeliveryRouter", _Unshown)
    fake = FakeTelegram()  # its reply lists every part by a positive id

    error, record, standalone = _deliver(
        _job(CHAT), "Numbers are up.", adapters={Platform.TELEGRAM: fake}, loop=live_loop,
    )

    assert (error, standalone, fake.sent) == (None, [], ["Numbers are up."])
    assert _outcome(record) == ("delivered", None)
    assert _acceptance("exec-1") == [(0, "delivered", 0)]


class _TelegramEdge:
    """A Relay connector's transport fronting Telegram, as the gateway holds it: its Telegram edge
    sends each text in Telegram's parts, giving each the next of ``ids`` (0: queued, not accepted),
    and the connector answers with its documented send result, success and one message id.
    ``lists`` adds an id for every part, which that contract does not promise."""

    _identities = [("telegram", "hermes")]

    def __init__(self, *ids, lists=False):
        self.ids, self.lists, self.sent = list(ids), lists, []

    def descriptor_for_platform(self, _platform):
        return None

    async def send_outbound(self, frame, platform=None):
        parts = BasePlatformAdapter.truncate_message(frame["content"], 4096, len_fn=utf16_len)
        ids = [self.ids.pop(0) for _part in parts]
        self.sent.append((platform, frame["chat_id"], frame["content"], len(parts)))
        result = {"success": True, "message_id": str(max(ids))}
        return {**result, "message_ids": [str(part_id) for part_id in ids]} if self.lists else result


def _relay(edge):
    """The real Relay adapter the gateway runs over ``edge``."""
    descriptor = CapabilityDescriptor(
        contract_version=CONTRACT_VERSION, platform="telegram", label="Telegram", max_message_length=4096,
        supports_draft_streaming=False, supports_edit=True, supports_threads=True,
        markdown_dialect="markdown", len_unit="utf16",
    )
    return RelayAdapter(PlatformConfig(enabled=True), descriptor, transport=edge)


def _claimed_fire(monkeypatch, tmp_path, report, **settings):
    """A real job saved under the test home and claimed for one fire as the ticker claims it; its
    run answers ``report``, while its output save and booking stay real. ``settings`` are the job's
    own, as the cronjob tool saves them."""
    from cron import jobs

    monkeypatch.setattr(jobs, "CRON_DIR", tmp_path / "cron")
    monkeypatch.setattr(jobs, "JOBS_FILE", tmp_path / "cron" / "jobs.json")
    monkeypatch.setattr(jobs, "OUTPUT_DIR", tmp_path / "cron" / "output")
    saved = jobs.create_job(
        "Report on the numbers", "30m", name="Daily report", **{"deliver": f"telegram:{CHAT}", **settings},
    )
    fire = jobs.claim_job_for_fire(saved["id"], return_job=True)
    assert fire["fire_claim"]["by"]
    monkeypatch.setattr(scheduler, "run_job", lambda job, **_kwargs: (True, "output", report, None))
    return fire


def _fire_over(fire, adapters, loop, *platforms):
    """Run the claimed fire through the real run body and delivery path, the gateway's settings
    enabling ``platforms``; returns the fire's execution and what the standalone sender was handed."""
    from cron.executions import list_executions

    standalone = []

    async def fake_send(platform, pconfig, chat_id, message, thread_id=None, media_files=None, **_kwargs):
        standalone.append(message)
        return _sent_ok(chat_id)

    with (
        patch("gateway.config.load_gateway_config", return_value=_config(*platforms)),
        patch("cron.scheduler.load_config", return_value={"cron": {"wrap_response": False}}),
        patch("tools.send_message_tool._send_to_platform", new=fake_send),
    ):
        assert scheduler.run_one_job(fire, adapters=adapters, loop=loop) is True
    [execution] = list_executions(job_id=fire["id"])
    return execution, standalone


@pytest.mark.parametrize("ids, lists", [
    ((201, 0), False), ((201, 202), False), ((201, 202), True),
], ids=["one-part-queued", "every-part-accepted", "connector-lists-every-part"])
def test_claimed_fire_over_a_telegram_relay_is_delivered_but_never_verified(
        tmp_path, monkeypatch, live_loop, ids, lists):
    """Over a Relay fronting Telegram the report is delivered, but the connector's reply, success and
    one message id, cannot show that its edge accepted every part: the original target keeps its
    delivered state, the report goes out once, and no marker is stored."""
    fire = _claimed_fire(monkeypatch, tmp_path, REPORT)
    edge = _TelegramEdge(*ids, lists=lists)

    execution, standalone = _fire_over(fire, {Platform.RELAY: _relay(edge)}, live_loop, Platform.RELAY)

    assert (edge.sent, edge.ids, standalone) == ([("telegram", CHAT, REPORT, 2)], [], [])
    assert (execution["status"], execution["delivery_outcome"]) == ("completed", "delivered")
    assert _outcome(_store().load(execution["id"])) == ("delivered", None)
    assert _acceptance(execution["id"]) == [(0, "delivered", 0)]


@pytest.mark.parametrize("ids, verified", [
    ((101, 0), 0), ((101, 102), 0),
], ids=["one-part-queued", "every-part-accepted"])
def test_claimed_fire_over_direct_telegram_is_never_verified_even_when_every_part_is_accepted(
        tmp_path, monkeypatch, live_loop, ids, verified):
    """The native live sender lists every part it sent by its id, but not the chat and topic Telegram
    acknowledged for it, so the same two-part report is delivered and never verified."""
    fire = _claimed_fire(monkeypatch, tmp_path, REPORT)
    bot = _LiveBot(*ids)

    execution, standalone = _fire_over(
        fire, {Platform.TELEGRAM: _live_telegram(bot, monkeypatch)}, live_loop, Platform.TELEGRAM,
    )

    assert (bot.sent, bot.ids, standalone) == ([None, None], [], [])
    assert (execution["status"], execution["delivery_outcome"]) == ("completed", "delivered")
    assert _outcome(_store().load(execution["id"])) == ("delivered", None)
    assert _acceptance(execution["id"]) == [(0, "delivered", verified)]


@pytest.mark.parametrize("lists", [False, True], ids=["documented-reply", "connector-lists-every-part"])
def test_claimed_fire_the_relay_carries_after_the_native_adapter_is_dropped_is_never_verified(
        tmp_path, monkeypatch, live_loop, lists):
    """The scheduler resolves the native Telegram adapter, which the gateway then drops from its
    adapters (as after a fatal error) before the router resolves its own route: the Relay carries
    the send, and its reply proves nothing, whatever it lists."""
    import gateway.delivery as delivery

    fire = _claimed_fire(monkeypatch, tmp_path, REPORT)
    native, edge = FakeTelegram(), _TelegramEdge(201, 202, lists=lists)
    adapters = {Platform.TELEGRAM: native, Platform.RELAY: _relay(edge)}
    resolve = delivery.resolve_delivery_transport

    def resolve_then_drop(platform, config, live_adapters):
        transport = resolve(platform, config, live_adapters)
        if transport is not None and transport.adapter is native:
            live_adapters.pop(Platform.TELEGRAM)
        return transport

    monkeypatch.setattr(delivery, "resolve_delivery_transport", resolve_then_drop)

    execution, standalone = _fire_over(fire, adapters, live_loop, Platform.TELEGRAM, Platform.RELAY)

    assert (native.sent, edge.sent, standalone) == ([], [("telegram", CHAT, REPORT, 2)], [])
    assert (execution["status"], execution["delivery_outcome"]) == ("completed", "delivered")
    assert _outcome(_store().load(execution["id"])) == ("delivered", None)
    assert _acceptance(execution["id"]) == [(0, "delivered", 0)]


# --- the destination the send used: a topic opened for a report saved for the bare chat ---------

OPENED = 77  # the topic Telegram gives the one the scheduler opens for a continuable report
CONTINUED = {"deliver": "origin", "origin": {"platform": "telegram", "chat_id": CHAT}, "attach_to_session": True}


class _ForumBot(_LiveBot):
    """The live bot of a forum chat: it opens each topic asked for as ``topic`` (refusing, as a chat
    without topics does, when that is None) and, out of message ids, fails each send."""

    def __init__(self, *ids, topic=OPENED):
        super().__init__(*ids)
        self.topic, self.opened = topic, []

    async def create_forum_topic(self, chat_id, name, **_kwargs):
        self.opened.append(chat_id)
        if self.topic is None:
            raise RuntimeError("Bad Request: the chat is not a forum")
        return SimpleNamespace(message_thread_id=self.topic)

    async def send_message(self, chat_id, text, **kwargs):
        if self.ids:
            return await super().send_message(chat_id, text, **kwargs)
        self.sent.append(kwargs.get("message_thread_id"))
        raise RuntimeError("Internal Server Error")


@pytest.mark.parametrize("settings, topic, verified", [
    (CONTINUED, OPENED, 0), (CONTINUED, None, 0), ({}, None, 0),
], ids=["sent-into-the-topic-opened-for-it", "no-topic-opened", "continuation-off"])
def test_claimed_fire_sent_live_into_a_topic_opened_for_it_is_never_verified(
        tmp_path, monkeypatch, live_loop, settings, topic, verified):
    """A report saved for the bare chat of its Telegram origin, continuation on: the scheduler opens a
    topic for it and sends every part there, and the live sender's reply, each part accepted, names
    that topic. The saved bare chat did not take the report, so it is delivered as before but never
    verified; the same report sent to the bare chat (no topic opened, continuation off) is not either,
    its reply naming no chat and topic Telegram acknowledged."""
    fire = _claimed_fire(monkeypatch, tmp_path, REPORT, **settings)
    bot = _ForumBot(101, 102, topic=topic)

    execution, standalone = _fire_over(
        fire, {Platform.TELEGRAM: _live_telegram(bot, monkeypatch)}, live_loop, Platform.TELEGRAM,
    )

    record = _store().load(execution["id"])
    assert [(target["chat_id"], target["thread_id"]) for target in record["targets"]] == [(CHAT, None)]
    assert (bot.opened, bot.sent, bot.ids, standalone) == ([int(CHAT)] if settings else [], [topic, topic], [], [])
    assert (execution["status"], execution["delivery_outcome"]) == ("completed", "delivered")
    assert _outcome(record) == ("delivered", None)
    assert _acceptance(execution["id"]) == [(0, "delivered", verified)]


def _fire_natively(fire, adapters, loop, bot):
    """Run the claimed fire as ``_fire_over`` does, its standalone sends made by the real Telegram
    sender with ``bot`` as its bot; returns the fire's execution."""
    from cron.executions import list_executions

    with (
        patch("gateway.config.load_gateway_config", return_value=_config(Platform.TELEGRAM)),
        patch("cron.scheduler.load_config", return_value={"cron": {"wrap_response": False}}),
        patch("tools.send_message_senders._telegram_bot", return_value=bot),
    ):
        assert scheduler.run_one_job(fire, adapters=adapters, loop=loop) is True
    [execution] = list_executions(job_id=fire["id"])
    return execution


def _refuse_first_standalone_run(monkeypatch):
    """``asyncio.run`` refuses the first standalone send before starting it, as in a thread whose loop
    runs, so the scheduler sends it again on a fresh thread; returns the refused sends."""
    run, refused = asyncio.run, []

    def run_unless_first_send(coro, **kwargs):
        if getattr(coro, "__name__", None) == "_send_to_platform" and not refused:
            refused.append(coro)
            raise RuntimeError("asyncio.run() cannot be called from a running event loop")
        return run(coro, **kwargs)

    monkeypatch.setattr(scheduler.asyncio, "run", run_unless_first_send)
    return refused


@pytest.mark.parametrize("fresh_thread", [False, True], ids=["first-try", "fresh-thread-retry"])
@pytest.mark.parametrize("settings, topic, verified", [
    (CONTINUED, OPENED, 0), (CONTINUED, None, 0), ({}, None, 0),
], ids=["sent-into-the-topic-opened-for-it", "no-topic-opened", "continuation-off"])
def test_claimed_fire_sent_standalone_into_a_topic_opened_for_it_is_never_verified(
        tmp_path, monkeypatch, live_loop, telegram_constants, settings, topic, verified, fresh_thread):
    """The live send into the topic opened for the report fails, and the standalone sender, handed
    that topic, sends the report there, on its first try or its retry on a fresh thread. Its reply
    names no topic and echoes the chat asked for: the report is delivered as before but never
    verified, and neither is one sent to the saved bare chat."""
    fire = _claimed_fire(monkeypatch, tmp_path, "Numbers are up.", **settings)
    live, bot = _ForumBot(topic=topic), _FakeBot(201, topics=(str(OPENED),))
    refused = _refuse_first_standalone_run(monkeypatch) if fresh_thread else []

    execution = _fire_natively(fire, {Platform.TELEGRAM: _live_telegram(live, monkeypatch)}, live_loop, bot)

    record = _store().load(execution["id"])
    assert [(target["chat_id"], target["thread_id"]) for target in record["targets"]] == [(CHAT, None)]
    assert (live.opened, live.sent) == ([int(CHAT)] if settings else [], [topic])
    assert ([to for to, _text in bot.sent], bot.ids, len(refused)) == ([topic], [], int(fresh_thread))
    assert (execution["status"], execution["delivery_outcome"]) == ("completed", "delivered")
    assert _outcome(record) == ("delivered", None)
    assert _acceptance(execution["id"]) == [(0, "delivered", verified)]


def _routed(route, *ids):
    """The native live sender's reply to a send it routed to topic ``route`` (None: no topic), each
    chunk named by its id."""
    return SendResult(success=True, message_id=ids[0], raw_response={
        "message_ids": list(ids), "requested_thread_id": route, "thread_fallback": False})


class _UnreadableChat:
    """A route's chat that raises when read."""

    def __str__(self):
        raise RuntimeError("chat unreadable")


def _note_sent_to(thread, sent_to, reply):
    """The recorder as the scheduler drives it for one Telegram chat saved with topic ``thread`` (None:
    the bare chat) whose send used ``sent_to``, a chat and topic, and answered ``reply``: the standalone
    sender's when a dict, else the live sender's. Returns the stored targets."""
    store = _store()
    with store.recording("exec-1", "job-report"):
        recorder = store.active_recorder()
        recorder.begin("Numbers are up.", [], [{"platform": "telegram", "chat_id": CHAT, "thread_id": thread}])
        recorder.next_target()
        recorder.handing_over("Numbers are up.")
        if isinstance(reply, dict):
            recorder.standalone_result(reply, "Numbers are up.", Platform.TELEGRAM, [], sent_to=sent_to)
        else:
            recorder.note_sent(True, reply, sent_to=sent_to)
    return _acceptance("exec-1")


@pytest.mark.parametrize("thread, sent_to, reply, verified", [
    (None, (CHAT, None), _acked("101"), 0),
    (None, (CHAT, None), _routed(None, "101"), 0),
    (TOPIC, (CHAT, TOPIC), _routed(int(TOPIC), "101"), 0),
    (None, (CHAT, str(OPENED)), _routed(OPENED, "101"), 0),
    (None, (CHAT, str(OPENED)), _routed(None, "101"), 0),
    (None, (CHAT, None), _routed(OPENED, "101"), 0),
    (TOPIC, (CHAT, None), _routed(None, "101"), 0),
    (TOPIC, (CHAT, str(OPENED)), _routed(OPENED, "101"), 0),
    (TOPIC, (CHAT, str(OPENED)), _routed(int(TOPIC), "101"), 0),
    (None, (OTHER_CHAT, None), _routed(None, "101"), 0),
    (TOPIC, (OTHER_CHAT, TOPIC), _routed(int(TOPIC), "101"), 0),
    (None, None, _routed(None, "101"), 0),
    (None, (CHAT,), _routed(None, "101"), 0),
    (None, (CHAT, None, None), _routed(None, "101"), 0),
    (None, [CHAT, None], _routed(None, "101"), 0),
    (None, (None, None), _routed(None, "101"), 0),
    (None, ("", None), _routed(None, "101"), 0),
    (None, (_UnreadableChat(), None), _routed(None, "101"), 0),
    (None, (CHAT, None), SendResult(success=True, message_id="101", raw_response=_UnreadableRoute(
        {"message_ids": ["101"], "requested_thread_id": None, "thread_fallback": False})), 0),
    (None, (CHAT, None), _routed(0, "101"), 0),
    (None, (CHAT, None), _routed("", "101"), 0),
    (None, (CHAT, None), _routed(-OPENED, "101"), 0),
    (None, (CHAT, None), _routed("４２", "101"), 0),
    (None, (CHAT, None), _routed(TOPIC + "\x00", "101"), 0),
    (None, (CHAT, 0), _routed(None, "101"), 0),
    (None, (CHAT, ""), _routed(None, "101"), 0),
    (None, (CHAT, str(-OPENED)), _routed(-OPENED, "101"), 0),
    (TOPIC, (CHAT, "４２"), _routed(int(TOPIC), "101"), 0),
    (None, (CHAT + "\x00", None), _routed(None, "101"), 0),
    (TOPIC, (CHAT, TOPIC + "\x00"), _routed(int(TOPIC), "101"), 0),
    (None, (CHAT, None), SendResult(success=True, message_id="101", raw_response={
        "message_ids": ["101"], "requested_thread_id": None, "thread_fallback": True}), 0),
], ids=[
    "bare-chat-reply-names-no-route", "bare-chat", "exact-topic", "bare-chat-against-a-topic",
    "bare-chat-against-a-topic-the-reply-does-not-name", "bare-chat-reply-names-a-topic", "topic-against-bare-chat",
    "another-topic", "another-topic-reply-names-the-saved-one", "another-chat", "another-chat-same-topic",
    "route-missing", "route-too-short", "route-too-long", "route-not-a-pair", "route-chat-missing",
    "route-chat-empty", "route-chat-unreadable", "reply-route-unreadable", "reply-route-zero", "reply-route-empty",
    "reply-route-negative", "reply-route-multibyte-digits", "reply-route-with-nul", "route-topic-zero",
    "route-topic-empty", "route-topic-negative",
    "route-topic-multibyte-digits", "route-chat-with-nul", "route-topic-with-nul", "reply-fell-back",
])
def test_recorder_never_verifies_a_live_send_whatever_route_it_used(thread, sent_to, reply, verified):
    """The chat and topic the live send asked for, and the topic its reply names, are requests, not
    Telegram's acknowledgement: even the target's saved chat and topic proves nothing, and neither
    does a topic opened for a bare chat, the bare chat for a topic, another topic or chat, or a route
    that is not shown or cannot be read."""
    assert _note_sent_to(thread, sent_to, reply) == [(0, "delivered", verified)]


@pytest.mark.parametrize("thread, sent_to, verified", [
    (None, (CHAT, None), 0),
    (None, (CHAT, str(OPENED)), 0),
    (TOPIC, (CHAT, None), 0),
    (TOPIC, (CHAT, TOPIC), 0),
    (TOPIC, (CHAT, str(OPENED)), 0),
    (None, (OTHER_CHAT, None), 0),
    (None, None, 0),
    (None, (_UnreadableChat(), None), 0),
    (None, (CHAT + "\x00", None), 0),
], ids=[
    "bare-chat", "bare-chat-against-a-topic", "topic-against-bare-chat", "topic-reply-names-no-topic",
    "another-topic", "another-chat", "route-missing", "route-chat-unreadable", "route-chat-with-nul",
])
def test_recorder_never_verifies_a_standalone_send_whatever_route_it_used(
        thread, sent_to, verified, telegram_constants):
    """The standalone sender's reply echoes the chat asked for and names no topic: no send is
    verified, not even one that used the saved bare chat, and never one into a topic opened for it."""
    assert _note_sent_to(thread, sent_to, _sent_ok(CHAT)) == [(0, "delivered", verified)]


# --- Telegram's own acknowledgement: the chat, topic and message id of each part sent -----------

ACKED_TOPIC = 43  # a topic of the saved chat other than the saved one


class _AcknowledgingBot:
    """python-telegram-bot's Bot as both Telegram senders drive it: it keeps the topic each send
    asked for and answers each part with a Telegram-like Message naming the chat, topic and message
    id of ``acks`` in turn, as (chat, topic, id), whatever was asked; out of them, it fails the send."""

    def __init__(self, *acks):
        self.acks, self.sent = list(acks), []

    async def send_message(self, chat_id, text, **kwargs):
        self.sent.append(kwargs.get("message_thread_id"))
        if not self.acks:
            raise RuntimeError("Internal Server Error")
        chat, topic, message_id = self.acks.pop(0)
        return SimpleNamespace(
            message_id=message_id, chat_id=int(chat), chat=SimpleNamespace(id=int(chat), type="supergroup"),
            message_thread_id=topic, is_topic_message=topic is not None,
        )


ACKNOWLEDGED = pytest.mark.parametrize("saved, acks", [
    (None, [(CHAT, None, 101), (CHAT, None, 102)]),
    (None, [(OTHER_CHAT, None, 101), (OTHER_CHAT, None, 102)]),
    (None, [(CHAT, OPENED, 101), (CHAT, OPENED, 102)]),
    (None, [(CHAT, None, 101), (CHAT, None, 101)]),
    (TOPIC, [(CHAT, int(TOPIC), 101), (CHAT, int(TOPIC), 102)]),
    (TOPIC, [(CHAT, ACKED_TOPIC, 101), (CHAT, ACKED_TOPIC, 102)]),
    (TOPIC, [(OTHER_CHAT, int(TOPIC), 101), (OTHER_CHAT, int(TOPIC), 102)]),
    (TOPIC, [(CHAT, int(TOPIC), 101), (CHAT, int(TOPIC), 101)]),
], ids=[
    "control-bare-chat-each-part-acknowledged-there", "another-chat", "a-topic-instead-of-the-bare-chat",
    "the-same-id-for-two-parts", "control-topic-each-part-acknowledged-there", "another-topic",
    "another-chat-same-topic", "the-same-id-for-two-parts-in-the-topic",
])


def _saved_at(saved):
    """A claimed fire's settings for the saved chat with topic ``saved`` (None: the bare chat)."""
    return {} if saved is None else {"deliver": f"telegram:{CHAT}:{saved}"}


@ACKNOWLEDGED
def test_claimed_fire_sent_natively_is_never_verified_whatever_telegram_acknowledges(
        tmp_path, monkeypatch, live_loop, saved, acks):
    """The real live adapter sends the two-part report to the saved chat and topic, and Telegram
    acknowledges each part with a Message naming a chat, topic and id. The adapter's reply keeps only
    the ids and the topic asked for, and nothing scoped to this one send can read those Messages:
    another chat, another topic, a topic instead of the bare chat, or one id for two parts goes
    unmarked, and so does each control acknowledged at the saved destination with distinct ids. The
    report is sent once as before and reads delivered."""
    fire = _claimed_fire(monkeypatch, tmp_path, REPORT, **_saved_at(saved))
    bot = _AcknowledgingBot(*acks)

    execution, standalone = _fire_over(
        fire, {Platform.TELEGRAM: _live_telegram(bot, monkeypatch)}, live_loop, Platform.TELEGRAM,
    )

    record = _store().load(execution["id"])
    asked = None if saved is None else int(saved)
    assert [(target["chat_id"], target["thread_id"]) for target in record["targets"]] == [(CHAT, saved)]
    assert (bot.sent, bot.acks, standalone) == ([asked, asked], [], [])
    assert (execution["status"], execution["delivery_outcome"]) == ("completed", "delivered")
    assert _outcome(record) == ("delivered", None)
    assert _acceptance(execution["id"]) == [(0, "delivered", 0)]


ONE_PART = "Numbers are up."


@pytest.mark.parametrize("fresh_thread", [False, True], ids=["first-try", "fresh-thread-retry"])
@pytest.mark.parametrize("saved, report, acks", [
    (None, ONE_PART, [(CHAT, None, 201)]),
    (None, ONE_PART, [(OTHER_CHAT, None, 201)]),
    (None, ONE_PART, [(CHAT, OPENED, 201)]),
    (None, REPORT, [(CHAT, None, 201), (CHAT, None, 202)]),
    (None, REPORT, [(CHAT, None, 201), (CHAT, None, 201)]),
    (TOPIC, ONE_PART, [(CHAT, int(TOPIC), 201)]),
    (TOPIC, ONE_PART, [(CHAT, ACKED_TOPIC, 201)]),
    (TOPIC, ONE_PART, [(OTHER_CHAT, int(TOPIC), 201)]),
], ids=[
    "control-bare-chat-acknowledged-there", "another-chat", "a-topic-instead-of-the-bare-chat",
    "control-two-parts-distinct-ids", "the-same-id-for-two-parts", "control-topic-acknowledged-there",
    "another-topic", "another-chat-same-topic",
])
def test_claimed_fire_sent_by_the_standalone_sender_is_never_verified_whatever_telegram_acknowledges(
        tmp_path, monkeypatch, live_loop, telegram_constants, saved, report, acks, fresh_thread):
    """The live send fails, and the real standalone sender sends the report to the saved chat and
    topic, on its first try or its retry on a fresh thread; Telegram acknowledges each part with a
    Message. The sender's result echoes the chat asked for and the last id, naming no topic, so it
    cannot prove the destination: another chat, another topic, a topic instead of the bare chat, or
    one id for two parts goes unmarked, and so does each control acknowledged at the saved destination
    with distinct ids. The report is sent once by the sender and reads delivered as before."""
    fire = _claimed_fire(monkeypatch, tmp_path, report, **_saved_at(saved))
    live, bot = _AcknowledgingBot(), _AcknowledgingBot(*acks)
    refused = _refuse_first_standalone_run(monkeypatch) if fresh_thread else []

    execution = _fire_natively(fire, {Platform.TELEGRAM: _live_telegram(live, monkeypatch)}, live_loop, bot)

    record = _store().load(execution["id"])
    asked = None if saved is None else int(saved)
    assert [(target["chat_id"], target["thread_id"]) for target in record["targets"]] == [(CHAT, saved)]
    assert (live.sent, bot.sent, bot.acks, len(refused)) == ([asked], [asked] * len(acks), [], int(fresh_thread))
    assert (execution["status"], execution["delivery_outcome"]) == ("completed", "delivered")
    assert _outcome(record) == ("delivered", None)
    assert _acceptance(execution["id"]) == [(0, "delivered", 0)]
