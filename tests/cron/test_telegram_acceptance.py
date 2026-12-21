"""Telegram's acceptance of a scheduled report's first native send.

Each test saves due jobs under its own profile homes, runs the real ``cron.scheduler.tick`` at a
fixed clock with the real gateway router and Telegram adapter on a running event loop, and reads
the four delivery tables back through a fresh SQLite connection. A fake bot stands in for
Telegram (the simulated network boundary): nothing leaves the process.
"""

import asyncio
import contextlib
import contextvars
import importlib
import json
import logging
import os
import sqlite3
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import patch
from zoneinfo import ZoneInfo

import httpx
import pytest

from cron import scheduler
from gateway.config import Platform
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from tests.cron.test_delivery_record import (  # noqa: F401  (live_loop is the shared loop fixture)
    ACKED_TOPIC, BLOCKED, CHAT, CONTINUED, ONE_PART, OPENED, OTHER_CHAT, REPORT, STANDALONE_BLOCKED, TOPIC,
    _AcknowledgingBot, _TelegramEdge, _config, _live_telegram, _relay, _sent_ok, _short_live_waits, _store,
    live_loop,
)

TICK_AT = datetime(2026, 12, 17, 9, 0, tzinfo=timezone.utc)
NOW = TICK_AT.timestamp() + 1801
TABLE = "| metric | value |\n|---|---|\n| visits | 12 |"  # one part the adapter sends as rich text
DISTINCT = (918273601, 918273602)  # distinctive harmless message ids


class _BadRequest(OSError):
    """Telegram's BadRequest as the adapter classifies it (python-telegram-bot is not installed)."""


class _Bot(_AcknowledgingBot):
    """The fake bot in Telegram's place: ``_AcknowledgingBot``'s Messages, where a step may instead be
    any reply to return as it is or an exception to raise. ``during`` runs inside each send before it
    answers, and each send waits for ``hold`` when one is given."""

    def __init__(self, *acks, during=None, hold=None):
        super().__init__(*acks)
        self.during, self.hold = during, hold

    async def create_forum_topic(self, chat_id, name, **_kwargs):
        return SimpleNamespace(message_thread_id=OPENED)

    async def send_message(self, chat_id, text, **kwargs):
        if self.during is not None:
            self.during()
        if self.hold is not None:
            await asyncio.get_running_loop().run_in_executor(None, self.hold.wait, 10)
        if self.acks and not isinstance(self.acks[0], tuple):
            self.sent.append(kwargs.get("message_thread_id"))
            step = self.acks.pop(0)
            if isinstance(step, BaseException):
                raise step
            return step
        return await super().send_message(chat_id, text, **kwargs)


class _RichBot(_Bot):
    """The same bot able to send rich messages: each ``sendRichMessage`` answers with the raw Bot API
    Message of the next step, as Telegram returns it, or raises it."""

    async def do_api_request(self, method, api_kwargs=None, **_kwargs):
        self.sent.append(("rich", (api_kwargs or {}).get("message_thread_id")))
        step = self.acks.pop(0)
        if isinstance(step, BaseException):
            raise step
        if not isinstance(step, tuple):
            return step
        chat, topic, message_id = step
        reply = {"message_id": message_id, "chat": {"id": int(chat), "type": "supergroup"}}
        if topic is not None:
            reply.update(message_thread_id=topic, is_topic_message=True)
        return reply


class _LateBot(_Bot):
    """Telegram answering after the run stopped waiting: each send sets ``entered``, keeps waiting
    through any cancellation until ``released``, then returns its reply and sets ``returned``."""

    def __init__(self, *acks):
        super().__init__(*acks)
        self.entered, self.released, self.returned = threading.Event(), threading.Event(), threading.Event()
        self.cancelled = 0

    async def send_message(self, chat_id, text, **kwargs):
        self.entered.set()
        while not self.released.is_set():
            try:
                await asyncio.sleep(0.01)
            except asyncio.CancelledError:
                self.cancelled += 1
        reply = await super().send_message(chat_id, text, **kwargs)
        self.returned.set()
        return reply


class _NestingBot(_Bot):
    """Before it answers the report, awaits an unrelated send of other text on the same adapter."""

    adapter = nested = None

    async def send_message(self, chat_id, text, **kwargs):
        if self.adapter is not None:
            adapter, self.adapter = self.adapter, None
            self.nested = await adapter.send(CHAT, "An unrelated note.")
        return await super().send_message(chat_id, text, **kwargs)


class _Unreadable:
    """A Message whose chat cannot be read."""

    message_id = 101

    @property
    def chat(self):
        raise ValueError("unreadable")


@pytest.fixture()
def clock(monkeypatch):
    """A fixed clock for the jobs file and the delivery store."""
    from cron import jobs

    moment = {"now": TICK_AT}
    monkeypatch.setattr(jobs, "_hermes_now", lambda: moment["now"])
    monkeypatch.setattr(_store(), "_clock", lambda: NOW)
    return moment


@contextlib.contextmanager
def _profile(root):
    """``root`` as the current profile's home."""
    root.mkdir(parents=True, exist_ok=True)
    token = set_hermes_home_override(str(root))
    try:
        yield root
    finally:
        reset_hermes_home_override(token)


def _save(monkeypatch, root, clock, report, *, deliver=f"telegram:{CHAT}", count=1, success=True, schedule="30m",
          **settings):
    """``count`` jobs saved under ``root`` as the cronjob tool saves them, due at the fixed clock;
    each run answers ``report`` (or fails, when not ``success``)."""
    from cron import jobs

    monkeypatch.setattr(jobs, "CRON_DIR", root / "cron")
    monkeypatch.setattr(jobs, "JOBS_FILE", root / "cron" / "jobs.json")
    monkeypatch.setattr(jobs, "OUTPUT_DIR", root / "cron" / "output")
    clock["now"] = TICK_AT
    saved = [
        jobs.create_job("Report on the numbers", schedule, name=f"Daily report {n}", deliver=deliver, **settings)
        for n in range(count)
    ]
    clock["now"] = TICK_AT + timedelta(minutes=30, seconds=1)
    answer = (True, "output", report, None) if success else (False, "output", "", "The model was unavailable.")
    monkeypatch.setattr(scheduler, "run_job", lambda job, **_kwargs: answer)
    return saved


@contextlib.contextmanager
def _gateway(*platforms, config=None, standalone_reply=None):
    """The gateway's settings enabling ``platforms``; yields what the standalone sender is handed."""
    standalone = []

    async def fake_send(platform, pconfig, chat_id, message, thread_id=None, media_files=None, **_kwargs):
        standalone.append((chat_id, thread_id))
        return standalone_reply or _sent_ok(chat_id)

    with (
        patch("gateway.config.load_gateway_config", return_value=config or _config(*platforms)),
        patch("cron.scheduler.load_config", return_value={"cron": {"wrap_response": False}}),
        patch("tools.send_message_tool._send_to_platform", new=fake_send),
    ):
        yield standalone


def _tick(adapters, loop, *platforms, ran=1, **gateway):
    """One tick of the real scheduler; returns what the standalone sender was handed."""
    with _gateway(*platforms, **gateway) as standalone:
        assert scheduler.tick(verbose=False, adapters=adapters, loop=loop) == ran
    return standalone


def _executions(job):
    from cron.executions import list_executions

    return list_executions(job_id=job["id"], include_owner_manual=True)


def _tables(execution_id=None):
    """The four delivery tables as a fresh connection reads them, for one run or the whole store."""
    where, args = ("WHERE execution_id=?", (execution_id,)) if execution_id else ("", ())
    if not _store()._path().exists():  # no run was recorded
        return {"records": [], "targets": [], "markers": [], "attempts": 0}
    with contextlib.closing(sqlite3.connect(_store()._path())) as conn:
        return {
            "records": conn.execute(f"SELECT execution_id, job_id FROM records {where} ORDER BY 1", args).fetchall(),
            "targets": conn.execute(
                f"SELECT position, platform, chat_id, thread_id, state, reason FROM targets {where} "
                "ORDER BY execution_id, position", args,
            ).fetchall(),
            "markers": conn.execute(
                f"SELECT execution_id, position FROM acceptance_verified {where} ORDER BY 1, 2", args,
            ).fetchall(),
            "attempts": conn.execute(f"SELECT COUNT(*) FROM attempts {where}", args).fetchone()[0],
        }


def _telegram(bot, monkeypatch):
    return {Platform.TELEGRAM: _live_telegram(bot, monkeypatch)}


def _parts(saved, count, ids=(101, 102)):
    """Telegram's acknowledgement of ``count`` parts at the saved chat and topic, by ``ids``."""
    return [(CHAT, None if saved is None else int(saved), ids[n]) for n in range(count)]


def _wait_for(condition):
    deadline = time.monotonic() + 10
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.01)


# --- point 20: a genuine scheduled occurrence, every part acknowledged at the saved destination --

@pytest.mark.parametrize("saved, report, parts, rich, profiles", [
    (None, ONE_PART, 1, False, (1,)), (None, REPORT, 2, False, (1,)),
    (TOPIC, ONE_PART, 1, False, (1,)), (TOPIC, REPORT, 2, False, (1,)),
    (None, TABLE, 1, True, (1,)), (TOPIC, TABLE, 1, True, (1,)),
    (None, REPORT, 2, False, (2, 1)),
], ids=[
    "bare-chat-one-part", "bare-chat-two-parts", "topic-one-part", "topic-two-parts",
    "bare-chat-initial-rich-reply", "topic-initial-rich-reply", "two-runs-in-one-second-and-a-second-profile",
])
def test_scheduled_telegram_accepts_every_original_part(
        tmp_path, monkeypatch, live_loop, clock, saved, report, parts, rich, profiles):
    """The built-in tick runs each due job, and Telegram answers each part sent with its own positive
    id at the saved chat and topic: each run's one original target reads delivered with exactly one
    marker, at position 0, set beside it. Nothing else changes: one send per part, no standalone send
    and no attempt; runs in the same second and runs of another profile keep their own markers."""
    deliver = f"telegram:{CHAT}" if saved is None else f"telegram:{CHAT}:{saved}"
    stores = []
    for number, count in enumerate(profiles):
        with _profile(tmp_path / f"profile-{number}") as root:
            jobs = _save(monkeypatch, root, clock, report, deliver=deliver, count=count)
            bot = (_RichBot if rich else _Bot)(*_parts(saved, parts * count, ids=range(101, 101 + parts * count)))
            standalone = _tick(_telegram(bot, monkeypatch), live_loop, Platform.TELEGRAM, ran=count)
            executions = {job["id"]: _executions(job) for job in jobs}
            stores.append((jobs, bot, standalone, executions, _tables()))

    asked = None if saved is None else int(saved)
    for jobs, bot, standalone, executions, tables in stores:
        assert (bot.sent, bot.acks, standalone) == ([("rich", asked)] if rich else [asked] * parts * len(jobs), [], [])
        runs = [(job["id"], execution) for job in jobs for execution in executions[job["id"]]]
        assert len(runs) == len(jobs) == len({execution["id"] for _job, execution in runs})
        for job_id, execution in runs:
            assert len(execution["id"]) == 32 and execution["job_id"] == job_id
            assert (execution["source"], execution["status"], execution["delivery_outcome"]) == (
                "builtin", "completed", "delivered")
        assert tables == {
            "records": sorted((execution["id"], job_id) for job_id, execution in runs),
            "targets": [(0, "telegram", CHAT, saved, "delivered", None)] * len(runs),
            "markers": sorted((execution["id"], 0) for _job_id, execution in runs),
            "attempts": 0,
        }
    every = [marker for *_rest, tables in stores for marker in tables["markers"]]
    assert len(every) == len(set(every)) == sum(profiles)


# --- point 21: one condition changed from the positive control, no marker, delivery as before -----

def _scheduled(monkeypatch, root, clock, loop, steps, *, report=REPORT, rich=False, platforms=(Platform.TELEGRAM,),
               adapters=None, **settings):
    jobs = _save(monkeypatch, root, clock, report, **settings)
    bot = (_RichBot if rich else _Bot)(*steps)
    standalone = _tick(adapters or _telegram(bot, monkeypatch), loop, *platforms)
    return jobs, bot, standalone


def _claimed(monkeypatch, root, clock, report, execution=None):
    """A due job claimed for one fire as the ticker claims it, run straight through ``run_one_job``
    (with the given ledger ``execution``, else the one the body creates), not by the tick."""
    from cron import jobs as cron_jobs

    [job] = _save(monkeypatch, root, clock, report)
    fire = cron_jobs.claim_job_for_fire(job["id"], return_job=True)
    if execution is not None:
        fire["execution_id"] = execution(job)["id"]
    return job, fire


def _negative(case, monkeypatch, root, clock, loop):
    """Run ``case``; returns its jobs and what the bot and the standalone sender saw."""
    bare_two = _parts(None, 2)
    if case == "a-part-omitted":
        return _scheduled(monkeypatch, root, clock, loop, [bare_two[0], None])
    if case == "an-id-repeated":
        return _scheduled(monkeypatch, root, clock, loop, [(CHAT, None, 101), (CHAT, None, 101)])
    if case == "another-chat":
        return _scheduled(monkeypatch, root, clock, loop, [(OTHER_CHAT, None, 101), (OTHER_CHAT, None, 102)])
    if case == "a-topic-instead-of-the-bare-chat":
        return _scheduled(monkeypatch, root, clock, loop, [(CHAT, OPENED, 101), (CHAT, OPENED, 102)])
    if case == "another-topic":
        return _scheduled(monkeypatch, root, clock, loop, _parts(ACKED_TOPIC and str(ACKED_TOPIC), 2),
                          deliver=f"telegram:{CHAT}:{TOPIC}")
    if case == "the-bare-chat-instead-of-the-topic":
        return _scheduled(monkeypatch, root, clock, loop, bare_two, deliver=f"telegram:{CHAT}:{TOPIC}")
    if case == "a-bare-result":
        return _scheduled(monkeypatch, root, clock, loop, [SimpleNamespace(message_id=101),
                                                         SimpleNamespace(message_id=102)])
    if case == "the-requested-metadata-echoed":
        echo = [SimpleNamespace(message_id=n, chat_id=int(CHAT), message_thread_id=None) for n in (101, 102)]
        return _scheduled(monkeypatch, root, clock, loop, echo)
    if case == "conflicting-chat-fields":
        conflict = [SimpleNamespace(message_id=n, chat_id=int(OTHER_CHAT), chat=SimpleNamespace(id=int(CHAT)),
                                    message_thread_id=None, is_topic_message=False) for n in (101, 102)]
        return _scheduled(monkeypatch, root, clock, loop, conflict)
    if case == "a-zero-id":
        return _scheduled(monkeypatch, root, clock, loop, [(CHAT, None, 0), (CHAT, None, 102)])
    if case == "a-negative-id":
        return _scheduled(monkeypatch, root, clock, loop, [(CHAT, None, -101), (CHAT, None, 102)])
    if case in ("a-rich-envelope-not-ok", "a-rich-envelope-without-ok"):
        message = {"message_id": 101, "chat": {"id": int(CHAT), "type": "supergroup"}}
        envelope = {"ok": False, "result": message} if case == "a-rich-envelope-not-ok" else {"result": message}
        return _scheduled(monkeypatch, root, clock, loop, [envelope], report=TABLE, rich=True)
    if case == "a-boolean-id":
        return _scheduled(monkeypatch, root, clock, loop, [(CHAT, None, True), (CHAT, None, 102)])
    if case == "a-malformed-reply":
        return _scheduled(monkeypatch, root, clock, loop, [_Unreadable(), (CHAT, None, 102)])
    if case == "a-queued-part":
        edge = _TelegramEdge(201, 0)
        jobs, _bot, standalone = _scheduled(monkeypatch, root, clock, loop, [], platforms=(Platform.RELAY,),
                                            adapters={Platform.RELAY: _relay(edge)})
        return jobs, SimpleNamespace(sent=edge.sent, acks=edge.ids), standalone
    if case == "relay":
        edge = _TelegramEdge(201, 202)
        jobs, _bot, standalone = _scheduled(monkeypatch, root, clock, loop, [], platforms=(Platform.RELAY,),
                                            adapters={Platform.RELAY: _relay(edge)})
        return jobs, SimpleNamespace(sent=edge.sent, acks=edge.ids), standalone
    if case == "an-attachment":
        chart = root / "chart.png"
        chart.write_bytes(b"\x89PNG\r\n\x1a\n")
        return _scheduled(monkeypatch, root, clock, loop, _parts(None, 1), report=f"{ONE_PART}\nMEDIA:{chart}")
    if case == "an-extra-target":
        return _scheduled(monkeypatch, root, clock, loop, [(CHAT, None, 101), (OTHER_CHAT, None, 102)],
                          report=ONE_PART, deliver=f"telegram:{CHAT},telegram:{OTHER_CHAT}")
    if case == "position-one":
        return _scheduled(monkeypatch, root, clock, loop, _parts(None, 1), report=ONE_PART,
                          platforms=(Platform.TELEGRAM, Platform.DISCORD), deliver=f"discord:123456,telegram:{CHAT}")
    if case == "a-route-changed-to-the-general-topic":
        return _scheduled(monkeypatch, root, clock, loop, _parts(None, 1), report=ONE_PART, deliver=f"telegram:{CHAT}:1")
    if case == "an-opened-topic":
        return _scheduled(monkeypatch, root, clock, loop, [(CHAT, OPENED, 101)], report=ONE_PART, **CONTINUED)
    if case == "a-replacement-adapter":
        delivery = importlib.import_module("gateway.delivery")
        real, bot = delivery.resolve_delivery_transport, _Bot(*bare_two)
        replacement = _live_telegram(bot, monkeypatch)

        def resolve(platform, config, adapters):
            """The router, on the gateway loop, resolves another adapter than the scheduler saw."""
            transport = real(platform, config, adapters)
            with contextlib.suppress(RuntimeError):
                if transport is not None and asyncio.get_running_loop() is loop:
                    return type(transport)(**{**vars(transport), "adapter": replacement})
            return transport

        monkeypatch.setattr(delivery, "resolve_delivery_transport", resolve)
        jobs = _save(monkeypatch, root, clock, REPORT)
        return jobs, bot, _tick(_telegram(bot, monkeypatch), loop, Platform.TELEGRAM)
    if case == "a-plain-text-fallback":
        return _scheduled(monkeypatch, root, clock, loop, [_BadRequest("Bad Request: can't parse entities"),
                                                         (CHAT, None, 101)], report=ONE_PART)
    if case == "a-rich-to-standard-fallback":
        return _scheduled(monkeypatch, root, clock, loop, [_BadRequest("Bad Request: rich message unsupported"),
                                                         (CHAT, None, 101)], report=TABLE, rich=True)
    if case == "a-thread-removal-fallback":
        adapter_class = importlib.import_module("plugins.platforms.telegram.adapter").TelegramAdapter
        monkeypatch.setattr(adapter_class, "_telegram_error_types", staticmethod(lambda: (OSError, _BadRequest, None)))
        gone = _BadRequest("Bad Request: message thread not found")
        return _scheduled(monkeypatch, root, clock, loop, [gone, gone, (CHAT, None, 101)], report=ONE_PART,
                          deliver=f"telegram:{CHAT}:{TOPIC}")
    if case == "a-network-retry":  # the adapter's own network error type, with or without the SDK
        network_error = importlib.import_module("plugins.platforms.telegram.adapter").TelegramAdapter._telegram_error_types()[0]
        return _scheduled(monkeypatch, root, clock, loop, [network_error("Connection reset by peer"),
                                                         (CHAT, None, 101)], report=ONE_PART)
    if case == "the-owner-chat-paused":
        from gateway import owner_channel_pause

        monkeypatch.setattr(owner_channel_pause, "_owner_home_chat_id", lambda: CHAT)
        owner_channel_pause.pause()
        try:
            return _scheduled(monkeypatch, root, clock, loop, bare_two)
        finally:
            owner_channel_pause.resume()
    if case == "a-timeout-and-a-late-callback":
        _short_live_waits(monkeypatch)
        jobs = _save(monkeypatch, root, clock, ONE_PART)
        bot = _LateBot((CHAT, None, 101))
        standalone = _tick(_telegram(bot, monkeypatch), loop, Platform.TELEGRAM, standalone_reply=STANDALONE_BLOCKED)
        assert bot.entered.is_set() and not bot.returned.is_set()  # the run stopped waiting before any reply
        bot.released.set()  # Telegram answers after the run stopped waiting for it
        assert bot.returned.wait(10) and bot.cancelled >= 1  # the actual late reply, after the cancellation
        time.sleep(0.3)  # any late settlement would be written by now
        return jobs, bot, standalone
    if case in ("a-direct-run", "a-manual-run"):
        from cron.executions import create_owner_manual_execution

        manual = (lambda job: create_owner_manual_execution(job["id"], digest="owner-request")[0]) \
            if case == "a-manual-run" else None
        job, fire = _claimed(monkeypatch, root, clock, REPORT, manual)
        bot = _Bot(*bare_two)
        with _gateway(Platform.TELEGRAM) as standalone:
            assert scheduler.run_one_job(fire, adapters=_telegram(bot, monkeypatch), loop=loop) is True
        return [job], bot, standalone
    if case == "an-unclaimed-run":
        monkeypatch.setattr(scheduler, "claim_job_for_fire", lambda *_args, **_kwargs: True)
        return _scheduled(monkeypatch, root, clock, loop, bare_two)
    if case in ("an-absent-transition", "a-mismatched-job"):  # the body's own transition: not returned, or another job's
        from cron.executions import mark_execution_running

        changed = {"an-absent-transition": lambda row: None, "a-mismatched-job": lambda row: {**row, "job_id": "job-other"}}
        monkeypatch.setattr(scheduler, "mark_execution_running", lambda execution_id: changed[case](
            mark_execution_running(execution_id)))
        return _scheduled(monkeypatch, root, clock, loop, bare_two)
    if case == "an-unproved-provider-call":  # a provider's claim under the built-in's own name, not the tick's
        from cron.scheduler_provider import InProcessCronScheduler

        provider = InProcessCronScheduler()
        jobs = _save(monkeypatch, root, clock, REPORT)
        bot = _Bot(*bare_two)
        with _gateway(Platform.TELEGRAM) as standalone:
            assert provider.fire_claimed(provider.claim_fire(jobs[0]["id"]), adapters=_telegram(bot, monkeypatch), loop=loop)
        return jobs, bot, standalone
    if case == "a-failure-notice":
        return _scheduled(monkeypatch, root, clock, loop, bare_two, success=False)
    if case == "a-successful-resend-after-failure":
        jobs = _save(monkeypatch, root, clock, ONE_PART)
        bot = _Bot(RuntimeError(BLOCKED), (CHAT, None, 101))
        adapters = _telegram(bot, monkeypatch)
        standalone = _tick(adapters, loop, Platform.TELEGRAM, standalone_reply=STANDALONE_BLOCKED)
        [execution] = _executions(jobs[0])
        claim = _store().claim_resend({"id": execution["id"], "status": execution["status"]}, "send-again")
        assert claim["claimed"], claim
        with _gateway(Platform.TELEGRAM) as again:
            scheduler.resend_report(execution["id"], claim["attempt"], adapters=adapters, loop=loop)
        return jobs, bot, standalone + again
    raise AssertionError(case)


NEGATIVE = [
    "a-part-omitted", "an-id-repeated", "another-chat", "a-topic-instead-of-the-bare-chat", "another-topic",
    "the-bare-chat-instead-of-the-topic", "a-bare-result", "the-requested-metadata-echoed",
    "conflicting-chat-fields", "a-zero-id", "a-negative-id", "a-boolean-id", "a-malformed-reply",
    "a-rich-envelope-not-ok", "a-rich-envelope-without-ok", "a-queued-part", "relay",
    "an-attachment", "an-extra-target", "position-one", "a-route-changed-to-the-general-topic", "an-opened-topic",
    "a-replacement-adapter", "a-plain-text-fallback", "a-rich-to-standard-fallback", "a-thread-removal-fallback",
    "a-network-retry", "the-owner-chat-paused", "a-timeout-and-a-late-callback", "a-direct-run", "a-manual-run",
    "an-unclaimed-run", "an-absent-transition", "a-mismatched-job", "an-unproved-provider-call", "a-failure-notice",
    "a-successful-resend-after-failure",
]


def _attachments(execution_id):
    if not _store()._path().exists():
        return []
    with contextlib.closing(sqlite3.connect(_store()._path())) as conn:
        rows = conn.execute("SELECT attachments FROM records WHERE execution_id=?", (execution_id,)).fetchall()
    return [len(json.loads(attachments)) for (attachments,) in rows]


# What the bot was asked to send in the cases whose one change shows in it (the topic of each try).
EXERCISED = {
    "an-attachment": ([None, None], [[1]]),
    "a-route-changed-to-the-general-topic": ([None], [[0]]),
    "an-opened-topic": ([OPENED], [[0]]),
    "a-replacement-adapter": ([None, None], [[0]]),
    "a-plain-text-fallback": ([None, None], [[0]]),
    "a-thread-removal-fallback": ([int(TOPIC), int(TOPIC), None], [[0]]),
    "a-network-retry": ([None, None], [[0]]),
    "the-owner-chat-paused": ([], [[0]]),
}


def _seen(jobs, bot, standalone):
    """What a case did, apart from the run's own ids: the sends, the ledger and the four tables."""
    executions = [execution for job in jobs for execution in _executions(job)]
    tables = [_tables(execution["id"]) for execution in executions]
    return {
        "sends": (bot.sent, bot.acks, standalone),
        "runs": [(e["source"], e["status"], e["delivery_outcome"]) for e in executions],
        "records": [len(t["records"]) for t in tables],
        "targets": [t["targets"] for t in tables],
        "attempts": [t["attempts"] for t in tables],
        "attachments": [_attachments(execution["id"]) for execution in executions],
        "markers": [marker for t in tables for marker in t["markers"]] + _tables()["markers"],
    }


@pytest.mark.parametrize("case", NEGATIVE)
def test_only_the_first_native_send_can_prove_acceptance(tmp_path, monkeypatch, live_loop, clock, case):
    """One condition of the positive control changes, and the run stores no marker. Its delivery is
    exactly what it is with the new capture removed: the same sends on each path, the same execution
    and target outcomes, the same records and attempts."""
    with _profile(tmp_path / "as-built") as root:
        built = _seen(*_negative(case, monkeypatch, root, clock, live_loop))
    with monkeypatch.context() as rolled_back, _profile(tmp_path / "rolled-back") as root:
        rolled_back.setattr(_store()._Recorder, "first_live_send", lambda self, deliver, _adapter, *args: deliver(*args))
        before = _seen(*_negative(case, monkeypatch, root, clock, live_loop))

    assert built["markers"] == before["markers"] == []
    assert built == before
    if case == "a-successful-resend-after-failure":
        assert built["attempts"] == [1] and built["targets"][0][0][4] == "failed"
    if case in EXERCISED:
        assert (built["sends"][0], built["attachments"]) == EXERCISED[case]
    if case in ("a-direct-run", "a-manual-run", "a-failure-notice", "an-unclaimed-run", "an-unproved-provider-call"):
        # A source label alone grants nothing: the provider's run is labelled as the built-in's.
        assert built["runs"][0][0] == {"a-manual-run": "owner_manual", "an-unproved-provider-call": "builtin"}.get(
            case, built["runs"][0][0])


# --- point 22: settlement commits the marker with its outcome, once, and keeps nothing else ------

def _old_store(history):
    """The store as the version before the marker table wrote it, holding one delivered run; with
    ``history``, also as this version wrote it, with that run's marker and an unmarked run."""
    path = _store()._path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(
            "CREATE TABLE records (execution_id TEXT PRIMARY KEY, job_id TEXT NOT NULL, "
            "created_at REAL NOT NULL, text TEXT, attachments TEXT NOT NULL DEFAULT '[]')"
        )
        conn.execute(
            "CREATE TABLE targets (execution_id TEXT NOT NULL, position INTEGER NOT NULL, "
            "platform TEXT NOT NULL, chat_id TEXT NOT NULL, thread_id TEXT, state TEXT NOT NULL "
            "CHECK(state IN ('pending','delivered','failed','unknown')), reason TEXT, sent_text TEXT, "
            "updated_at REAL NOT NULL, PRIMARY KEY (execution_id, position))"
        )
        for run in ("exec-old", "exec-unmarked") if history else ("exec-old",):
            conn.execute("INSERT INTO records VALUES (?, 'job-old', ?, 'Numbers é上.', '[]')", (run, NOW))
            conn.execute("INSERT INTO targets VALUES (?, 0, 'telegram', ?, NULL, 'delivered', NULL, NULL, ?)",
                         (run, CHAT, NOW))
        if history:
            conn.execute("CREATE TABLE acceptance_verified (execution_id TEXT NOT NULL, position INTEGER NOT NULL, "
                         "PRIMARY KEY (execution_id, position))")
            conn.execute("INSERT INTO acceptance_verified VALUES ('exec-old', 0)")


def _sql(*statements):
    """Run ``statements`` on the store, as another writer would, between hand-over and settlement."""
    with contextlib.closing(sqlite3.connect(_store()._path())) as conn, conn:
        for statement, args in statements:
            conn.execute(statement, args)


def _running_run():
    [(execution_id, job_id)] = _tables()["records"]
    return execution_id, job_id


def _rerecord():
    """A new recording of the running run begins, in another thread, while its first send is out."""
    execution_id, job_id = _running_run()

    def record():
        with _store().recording(execution_id, job_id):
            _store().active_recorder().begin(ONE_PART, [], [{"platform": "telegram", "chat_id": CHAT}])

    worker = threading.Thread(target=contextvars.copy_context().run, args=(record,))
    worker.start()
    worker.join(10)


def _replace_target():
    execution_id, _job_id = _running_run()
    _sql(
        ("INSERT INTO records VALUES ('exec-other', 'job-other', ?, 'other', '[]')", (NOW,)),
        ("INSERT INTO targets (execution_id, position, platform, chat_id, state, updated_at) "
         "VALUES ('exec-other', 0, 'telegram', ?, 'pending', ?)", (CHAT, NOW)),
        ("CREATE TEMP TABLE kept AS SELECT * FROM targets WHERE execution_id=?", (execution_id,)),
        ("DELETE FROM targets WHERE execution_id=?", (execution_id,)),
        ("INSERT INTO targets SELECT * FROM kept", ()),
    )


def _reinsert_target():
    """Another writer deletes the run's sole pending target and inserts it again with the same values
    at the same time, letting SQLite choose its rowid (on the round 1 candidate: the same one)."""
    execution_id, _job_id = _running_run()
    _sql(
        ("CREATE TEMP TABLE kept AS SELECT * FROM targets WHERE execution_id=?", (execution_id,)),
        ("DELETE FROM targets WHERE execution_id=?", (execution_id,)),
        ("INSERT INTO targets SELECT * FROM kept", ()),
    )


def _remove_target():
    _sql(("DELETE FROM targets WHERE execution_id=?", (_running_run()[0],)))


def _fail(table, action):
    def install():
        _sql((f"CREATE TRIGGER fails BEFORE {action} ON {table} BEGIN SELECT RAISE(ABORT, 'disk I/O error'); END",
              ()))
    return install


ATOMIC = {
    # case: (during the first send, expected marker count, expected target state)
    "a-repeated-settlement": (None, 1, "delivered"),
    "simultaneous-sends-to-one-destination": (None, 2, "delivered"),
    "an-old-callback-after-a-new-recording": (_rerecord, 0, "delivered"),
    "the-target-replaced-before-settlement": (_replace_target, 0, "delivered"),
    "the-target-reinserted-with-its-rowid-by-another-writer": (_reinsert_target, 0, "delivered"),
    "the-target-removed-before-settlement": (_remove_target, 0, None),
    "the-target-update-fails": (_fail("targets", "UPDATE"), 0, "pending"),
    "the-marker-insert-fails": (_fail("acceptance_verified", "INSERT"), 0, "pending"),
    "a-store-without-the-marker-table": (None, 1, "delivered"),
    "a-store-with-historical-rows": (None, 1, "delivered"),
    "cleanup-of-expired-and-orphan-rows": (None, 1, "delivered"),
    "rolled-back": (None, 0, "delivered"),
    "private": (None, 1, "delivered"),
}


@pytest.mark.parametrize("case", list(ATOMIC))
def test_marker_settlement_is_atomic_and_private(tmp_path, monkeypatch, live_loop, clock, caplog, case):
    """The marker is written in the one transaction that settles the original target, once: a repeat
    is a no-op, simultaneous runs keep their own, a new recording or a replaced or removed target
    gets none, and a failed write leaves neither marker nor outcome and sends nothing again. Older
    stores keep what they hold, normal cleanup still removes an expired run's marker and an orphan
    one, removing the capture stops new markers, and nothing of Telegram's reply reaches the store,
    the history, the logs or the public results."""
    during, markers, state = ATOMIC[case]
    caplog.set_level(logging.DEBUG)
    store = _store()
    count, sent_once = (2, True) if case == "simultaneous-sends-to-one-destination" else (1, False)
    if case == "a-repeated-settlement":
        settle = store._Recorder._settle

        def twice(self):
            settle(self)
            self._written = None
            settle(self)

        monkeypatch.setattr(store._Recorder, "_settle", twice)
    if case == "rolled-back":
        monkeypatch.setattr(store._Recorder, "first_live_send", lambda self, deliver, _adapter, *args: deliver(*args))
    with _profile(tmp_path / "profile") as root:
        old_tables = {"a-store-without-the-marker-table": ("records", "targets"),
                      "a-store-with-historical-rows": ("records", "targets", "acceptance_verified"),
                      "cleanup-of-expired-and-orphan-rows": ("records", "targets", "acceptance_verified")}.get(case, ())
        if old_tables:
            _old_store(case.endswith("rows"))
        if case.startswith("cleanup"):  # the next recording's normal cleanup: past the window and the cap
            monkeypatch.setattr(store, "MAX_RECORDS", 1)
            expired = NOW - 8 * 86400
            _sql(("INSERT INTO records VALUES ('exec-expired', 'job-old', ?, 'old', '[]')", (expired,)),
                 ("INSERT INTO targets VALUES ('exec-expired', 0, 'telegram', ?, NULL, 'delivered', NULL, NULL, ?)",
                  (CHAT, expired)),
                 ("INSERT INTO acceptance_verified VALUES ('exec-expired', 0), ('exec-orphan', 0)", ()))
        old = _old_rows(*old_tables) if old_tables else []
        jobs = _save(monkeypatch, root, clock, ONE_PART, count=count)
        hold = threading.Event() if sent_once else None
        started = []

        def first_send():
            started.append(1)
            if hold is not None and len(started) == count:
                hold.set()  # both runs' sends are out before either is answered
            if during is not None and len(started) == 1:
                during()

        bot = _Bot(*[(CHAT, None, DISTINCT[n]) for n in range(count)], during=first_send, hold=hold)
        adapter = _live_telegram(bot, monkeypatch)
        results = []
        real_send = type(adapter).send

        async def send(self, *args, **kwargs):
            results.append(await real_send(self, *args, **kwargs))
            return results[-1]

        monkeypatch.setattr(type(adapter), "send", send)
        standalone = _tick({Platform.TELEGRAM: adapter}, live_loop, Platform.TELEGRAM, ran=count)
        executions = [execution for job in jobs for execution in _executions(job)]
        tables = [_tables(execution["id"]) for execution in executions]
        everything = _tables()
        history = store.history_deliveries(executions)
        after = _old_rows("records", "targets", "acceptance_verified")
        with contextlib.closing(sqlite3.connect(store._path())) as conn:
            dump = "\n".join(conn.iterdump())

    assert (len(bot.sent), bot.acks, standalone) == (count, [], [])
    assert [(e["status"], e["delivery_outcome"]) for e in executions] == [("completed", "delivered")] * count
    assert [len(t["markers"]) for t in tables] == [1 if markers else 0] * count
    assert sum(len(t["markers"]) for t in tables) == markers
    assert [t["targets"][0][4] if t["targets"] else None for t in tables] == [state] * count
    assert [t["attempts"] for t in tables] == [0] * count
    if old_tables:  # an older store keeps what it holds, and no older run gains a marker
        assert after[:len(old)] == old and after[2] == ([("exec-old", 0)] if case.endswith("rows") else [])
    assert {marker for marker in everything["markers"]} == {
        marker for t in tables for marker in t["markers"]} | ({("exec-old", 0)} if case.endswith("rows") else set())
    if case.startswith("cleanup"):  # the expired run went with its target and marker, the orphan marker too
        assert [row for row in everything["records"] if row[1] == "job-old"] == [
            ("exec-old", "job-old"), ("exec-unmarked", "job-old")]
        assert len(everything["targets"]) == len(everything["records"])
    # Nothing of Telegram's reply is kept or shown: not its ids, chat or topic, not a verdict.
    public = json.dumps([history, executions, [vars(result) for result in results]], default=str)
    for distinct in DISTINCT:
        assert str(distinct) not in dump
        assert str(distinct) not in caplog.text
    assert "acceptance" not in public and "verified" not in public
    assert all(
        result.success and set(result.raw_response) == {"message_ids", "requested_thread_id", "thread_fallback"}
        for result in results
    )


def _old_rows(*tables):
    """The older runs' rows in ``tables``, read straight from the store file."""
    with contextlib.closing(sqlite3.connect(_store()._path())) as conn:
        return [
            conn.execute(f"SELECT * FROM {table} WHERE execution_id IN ('exec-old', 'exec-unmarked') ORDER BY 1")
            .fetchall()
            for table in tables
        ]


# --- finding 1: a hand start writes no marker; a genuine scheduled occurrence still can ---------

@pytest.mark.parametrize("start", ["console-cron-run", "api-run-route-trigger"])
def test_a_hand_started_run_writes_no_marker(tmp_path, monkeypatch, live_loop, clock, start):
    """The job runs every 30 minutes, next at 09:30. At 09:05 the public console's ``cron run`` (or the API run route's
    same trigger) starts it by hand, and the real tick runs it with a valid native reply: it is
    delivered as before, but no marker is written. The schedule's next genuine occurrence, run by the
    same real tick, still earns its one marker."""
    from cron import jobs as cron_jobs

    with _profile(tmp_path / "profile") as root:
        [job] = _save(monkeypatch, root, clock, ONE_PART, schedule="every 30m")
        clock["now"] = TICK_AT + timedelta(minutes=5)
        if start == "console-cron-run":
            from hermes_cli.console_engine import _cron_run

            assert "Triggered" in _cron_run(None, [job["id"]])
        else:
            from gateway.platforms import api_server

            assert api_server._cron_trigger is cron_jobs.trigger_job  # the route's own trigger
            assert api_server._cron_trigger(job["id"])["id"] == job["id"]
        bot = _Bot((CHAT, None, 101), (CHAT, None, 102))
        adapters = _telegram(bot, monkeypatch)
        assert _tick(adapters, live_loop, Platform.TELEGRAM) == []
        [hand] = _executions(job)
        assert (hand["source"], hand["status"], hand["delivery_outcome"]) == ("builtin", "completed", "delivered")
        assert _tables(hand["id"])["targets"] == [(0, "telegram", CHAT, None, "delivered", None)]
        assert _tables()["markers"] == []

        due = datetime.fromisoformat(cron_jobs.get_job(job["id"])["next_run_at"])
        clock["now"] = due + timedelta(seconds=1)
        assert _tick(adapters, live_loop, Platform.TELEGRAM) == []
        [scheduled] = [execution for execution in _executions(job) if execution["id"] != hand["id"]]
        assert (bot.sent, bot.acks) == ([None, None], [])
        assert _tables()["markers"] == [(scheduled["id"], 0)]


def _one_marker(job, bot):
    """The job's one scheduled run, sent once natively, delivered, with its one marker at position 0."""
    [execution] = _executions(job)
    assert (execution["source"], execution["status"], execution["delivery_outcome"]) == (
        "builtin", "completed", "delivered")
    assert (bot.sent, bot.acks) == ([None], [])
    assert _tables() == {
        "records": [(execution["id"], job["id"])],
        "targets": [(0, "telegram", CHAT, None, "delivered", None)],
        "markers": [(execution["id"], 0)],
        "attempts": 0,
    }
    return execution


def _profile_clock(monkeypatch, root, clock, zone):
    """``zone`` in the profile's config.yaml, read by the real ``hermes_time.now``; only its
    ``datetime.now`` is frozen, at the test clock."""
    import hermes_time
    from cron import jobs as cron_jobs

    (root / "config.yaml").write_text(f"timezone: {zone}\n", encoding="utf-8")
    monkeypatch.delenv("HERMES_TIMEZONE", raising=False)
    monkeypatch.setattr(hermes_time, "_tz_cache", {})
    monkeypatch.setattr(hermes_time, "datetime", SimpleNamespace(now=lambda tz=None: clock["now"].astimezone(tz)))
    monkeypatch.setattr(cron_jobs, "_hermes_now", hermes_time.now)


CARRIED = {  # case: the offset of the due time jobs.json keeps
    "a-profile-timezone-europe-vienna": "+01:00", "a-test-clock-in-america-new-york": "-05:00",
    "a-catch-up-run-twenty-minutes-late": "+00:00",
}


@pytest.mark.parametrize("case, offset", list(CARRIED.items()), ids=list(CARRIED))
def test_the_claim_carries_the_ledger_instant_of_the_occurrence(tmp_path, monkeypatch, live_loop, clock, case, offset):
    """The job runs every 30 minutes, next at 09:30 UTC. The profile's clock reads another zone, so
    jobs.json keeps that due time with the zone's offset; or the tick runs the occurrence 20 minutes
    late and the due scan skips the schedule ahead. Either way the claim carries the canonical instant
    the tick wrote to the ledger, and the genuine scheduled send earns its one marker."""
    from cron import jobs as cron_jobs

    with _profile(tmp_path / "profile") as root:
        if case == "a-profile-timezone-europe-vienna":
            _profile_clock(monkeypatch, root, clock, "Europe/Vienna")
        if case == "a-test-clock-in-america-new-york":
            monkeypatch.setattr(cron_jobs, "_hermes_now", lambda: clock["now"].astimezone(ZoneInfo("America/New_York")))
        [job] = _save(monkeypatch, root, clock, ONE_PART, schedule="every 30m")
        stored = cron_jobs.get_job(job["id"])["next_run_at"]
        if case == "a-catch-up-run-twenty-minutes-late":
            clock["now"] = TICK_AT + timedelta(minutes=50, seconds=1)
        bot = _Bot((CHAT, None, 101))
        assert _tick(_telegram(bot, monkeypatch), live_loop, Platform.TELEGRAM) == []
        execution = _one_marker(job, bot)
        later = cron_jobs.get_job(job["id"])["next_run_at"]
    assert stored.endswith(offset) and datetime.fromisoformat(stored) == TICK_AT + timedelta(minutes=30)
    assert execution["scheduled_instant"] == "2026-12-17T09:30:00+00:00"
    assert datetime.fromisoformat(later) > clock["now"]


@pytest.mark.parametrize("sequence", ["run-then-pause-and-resume", "run-while-a-run-is-in-flight"])
def test_a_hand_mark_no_hand_run_took_leaves_the_next_occurrence_scheduled(
        tmp_path, monkeypatch, live_loop, clock, sequence):
    """At 09:05 the console's ``cron run`` marks a hand start that no hand run takes: the job is
    paused and resumed before any tick, or the tick skips it while an earlier run of the job is
    still in flight. The schedule's next genuine occurrence, at 09:35, is delivered and earns its
    one marker."""
    from cron import jobs as cron_jobs
    from hermes_cli.console_engine import _cron_pause, _cron_resume, _cron_run

    with _profile(tmp_path / "profile") as root:
        [job] = _save(monkeypatch, root, clock, ONE_PART, schedule="every 30m")
        clock["now"] = TICK_AT + timedelta(minutes=5)
        bot = _Bot((CHAT, None, 101))
        adapters = _telegram(bot, monkeypatch)
        assert "Triggered" in _cron_run(None, [job["id"]])
        if sequence == "run-then-pause-and-resume":
            assert "Paused" in _cron_pause(None, [job["id"]])
            assert "Resumed" in _cron_resume(None, [job["id"]])
        else:
            assert scheduler.try_register_running_job(job["id"])  # the earlier run, in flight in this process
            try:
                assert _tick(adapters, live_loop, Platform.TELEGRAM, ran=0) == []
            finally:
                scheduler.release_running_job(job["id"])
        assert (_executions(job), bot.sent) == ([], [])
        due = cron_jobs.get_job(job["id"])["next_run_at"]
        assert datetime.fromisoformat(due) == TICK_AT + timedelta(minutes=35)
        clock["now"] = datetime.fromisoformat(due) + timedelta(seconds=1)
        assert _tick(adapters, live_loop, Platform.TELEGRAM) == []
        execution = _one_marker(job, bot)
    assert execution["scheduled_instant"] == "2026-12-17T09:35:00+00:00"


MARKS = {  # case: (the mark jobs.json holds beside the due time 09:30 UTC, the markers the run earns)
    "an-earlier-hand-start": ("2026-12-17T09:05:00+00:00", 1), "an-empty-mark": ("", 1), "a-zero-mark": (0, 1),
    "a-negative-mark": (-1, 1), "a-multibyte-and-nul-mark": ("2026-12-17T09:30:00+00:00é\x00", 1),
    "the-due-instant-in-another-offset": ("2026-12-17T10:30:00+01:00", 0),
    "an-out-of-range-mark": ("0001-01-01T00:00:00+01:00", 1),  # its UTC conversion overflows
}


@pytest.mark.parametrize("mark, markers", list(MARKS.values()), ids=list(MARKS))
def test_only_a_mark_at_the_due_instant_makes_a_hand_start(tmp_path, monkeypatch, live_loop, clock, mark, markers):
    """A stored mark beside the scheduled due time, as a rewrite, a hand edit or a previous version
    may leave it: unless it names that same instant, the run stays scheduled and earns its marker.
    The run's claim takes the mark either way."""
    from cron import jobs as cron_jobs

    with _profile(tmp_path / "profile") as root:
        [job] = _save(monkeypatch, root, clock, ONE_PART, schedule="every 30m")
        cron_jobs.update_job(job["id"], {"hand_run_at": mark})
        [stored] = cron_jobs.load_jobs()
        bot = _Bot((CHAT, None, 101))
        assert _tick(_telegram(bot, monkeypatch), live_loop, Platform.TELEGRAM) == []
        [execution] = _executions(job)
        [after] = cron_jobs.load_jobs()
        tables = _tables()
    assert (stored["hand_run_at"], stored["next_run_at"]) == (mark, "2026-12-17T09:30:00+00:00")
    assert "hand_run_at" not in after
    assert (execution["delivery_outcome"], bot.sent, bot.acks) == ("delivered", [None], [])
    assert tables["markers"] == [(execution["id"], 0)] * markers


def test_a_due_time_an_older_version_stored_without_offset_proves_nothing(tmp_path, monkeypatch, live_loop, clock):
    """A due time stored without its offset, as older versions wrote it, names no exact instant: the
    tick runs and delivers the occurrence as before, and it earns no marker."""
    from cron import jobs as cron_jobs

    with _profile(tmp_path / "profile") as root:
        [job] = _save(monkeypatch, root, clock, ONE_PART, schedule="every 30m")
        cron_jobs.update_job(job["id"], {"next_run_at": "2026-12-17T09:30:00"})
        bot = _Bot((CHAT, None, 101))
        assert _tick(_telegram(bot, monkeypatch), live_loop, Platform.TELEGRAM) == []
        [execution] = _executions(job)
        tables = _tables()
    assert (execution["source"], execution["scheduled_instant"], execution["delivery_outcome"]) == (
        "builtin", None, "delivered")
    assert (bot.sent, bot.acks) == ([None], [])
    assert (tables["targets"], tables["markers"]) == ([(0, "telegram", CHAT, None, "delivered", None)], [])


def test_the_hand_mark_stays_internal(tmp_path, monkeypatch, clock):
    """jobs.json keeps the trigger's mark for the due scan and the claim only: the job read, the job
    list and the reference lookup (the API's read routes among them) return the job without it."""
    from cron import jobs as cron_jobs
    from gateway.platforms import api_server
    from hermes_cli.console_engine import _cron_run

    with _profile(tmp_path / "profile") as root:
        [job] = _save(monkeypatch, root, clock, ONE_PART, schedule="every 30m")
        assert "Triggered" in _cron_run(None, [job["id"]])
        [stored] = cron_jobs.load_jobs()
        assert (api_server._cron_get, api_server._cron_list) == (cron_jobs.get_job, cron_jobs.list_jobs)
        reads = [cron_jobs.get_job(job["id"]), cron_jobs.resolve_job_ref(job["id"]), *cron_jobs.list_jobs()]
    assert stored["hand_run_at"] == stored["next_run_at"]
    assert [read["next_run_at"] for read in reads] == [stored["next_run_at"]] * 3
    assert [read for read in reads if "hand_run_at" in read] == []


def test_owner_run_now_writes_no_marker(tmp_path, monkeypatch, live_loop, clock):
    """Owner Run now, through its real entry point with the server's grant, runs the eligible no_agent
    script job saved with a Telegram target at 09:05: nothing is sent and no marker is written. The
    real tick then runs the job's next scheduled occurrence, which earns its one marker at position 0."""
    from cron.owner_manual import OwnerRunNowGrant, owner_run_now

    home = (tmp_path / "profiles" / "planner").resolve()
    monkeypatch.setenv("HERMES_HOME", str(home))
    with _profile(home) as root:
        (root / "config.yaml").write_text('{"cron":{"script_timeout_seconds":35}}')
        [job] = _save(monkeypatch, root, clock, ONE_PART, schedule="every 30m", script="job.py", no_agent=True)
        clock["now"] = TICK_AT + timedelta(minutes=5)
        bot = _Bot((CHAT, None, 101))
        adapters = _telegram(bot, monkeypatch)
        grant = OwnerRunNowGrant("synthetic-owner", "planner", home, job["id"], enabled=True)
        receipt = owner_run_now(grant, owner_key="synthetic-owner", profile="planner", job_id=job["id"],
                                request_id="5f0c8d2e-3b7a-4c19-8e6d-2a4b6c8d0e1f")
        [manual] = _executions(job)
        assert (receipt["id"], receipt["status"], manual["source"]) == (manual["id"], "completed", "owner_manual")
        assert (bot.sent, _tables()["markers"]) == ([], [])
        clock["now"] = TICK_AT + timedelta(minutes=30, seconds=1)
        assert _tick(adapters, live_loop, Platform.TELEGRAM) == []
        [scheduled] = [execution for execution in _executions(job) if execution["id"] != manual["id"]]
        tables = _tables()
    assert (scheduled["source"], scheduled["status"], scheduled["delivery_outcome"]) == (
        "builtin", "completed", "delivered")
    assert (bot.sent, bot.acks) == ([None], [])
    assert tables == {
        "records": [(scheduled["id"], job["id"])],
        "targets": [(0, "telegram", CHAT, None, "delivered", None)],
        "markers": [(scheduled["id"], 0)],
        "attempts": 0,
    }


# --- finding 5: the channel direct-message topic route binds Telegram's returned topic -----------

DM_CHAT = "987654321"  # a channel's direct messages, saved as telegram:<chat>:<topic>


def _dm_reply(topic=int(TOPIC), thread=None):
    reply = {"message_id": 101, "chat": {"id": int(DM_CHAT), "type": "channel"}}
    if topic is not None:
        reply["direct_messages_topic"] = {"topic_id": topic}
    if thread is not None:
        reply.update(message_thread_id=thread, is_topic_message=True)
    return reply


def _namespace(value):
    """A dict reply as the SDK's Message object."""
    return SimpleNamespace(**{k: _namespace(v) for k, v in value.items()}) if isinstance(value, dict) else value


DM_CASES = {  # case: (rich, Telegram's reply, markers)
    "standard": (False, _dm_reply(), 1),
    "rich": (True, _dm_reply(), 1),
    "standard-another-topic": (False, _dm_reply(ACKED_TOPIC), 0),
    "rich-another-topic": (True, _dm_reply(ACKED_TOPIC), 0),
    "no-topic-returned": (False, _dm_reply(None), 0),
    "a-forum-topic-as-well": (False, _dm_reply(thread=int(TOPIC)), 0),
    "only-a-forum-topic": (False, _dm_reply(None, thread=int(TOPIC)), 0),
}


@pytest.mark.parametrize("case", list(DM_CASES))
def test_direct_message_topic_route_binds_the_returned_topic(tmp_path, monkeypatch, live_loop, clock, case):
    """A report saved to a channel's direct-message topic is sent there by the existing route; the
    marker needs Telegram's own returned ``direct_messages_topic`` to be the saved one, and refuses an
    absent, mixed or other topic. Delivery is the same either way."""
    rich, reply, markers = DM_CASES[case]

    async def channel(self, chat_id):
        return {"type": "channel"}

    monkeypatch.setattr(importlib.import_module("plugins.platforms.telegram.adapter").TelegramAdapter,
                        "get_chat_info", channel)
    with _profile(tmp_path / "profile") as root:
        jobs, bot, standalone = _scheduled(monkeypatch, root, clock, live_loop, [reply if rich else _namespace(reply)],
                                           report=TABLE if rich else ONE_PART, rich=rich,
                                           deliver=f"telegram:{DM_CHAT}:{TOPIC}")
        [execution] = _executions(jobs[0])
        tables = _tables(execution["id"])
    assert (bot.acks, standalone, execution["delivery_outcome"]) == ([], [], "delivered")
    assert [target[4] for target in tables["targets"]] == ["delivered"]
    assert tables["markers"] == [(execution["id"], 0)] * markers


# --- finding 6: an unrelated nested send on the same adapter is ignored --------------------------

def test_an_unrelated_nested_send_leaves_the_original_proof(tmp_path, monkeypatch, live_loop, clock):
    """While Telegram holds the report's one part, the same adapter sends other text and gets its own
    reply: that reply is not the report's evidence, and the original still gets its one marker."""
    with _profile(tmp_path / "profile") as root:
        [job] = _save(monkeypatch, root, clock, ONE_PART)
        bot = _NestingBot((CHAT, None, 901), (CHAT, None, 101))
        adapters = _telegram(bot, monkeypatch)
        bot.adapter = adapters[Platform.TELEGRAM]
        standalone = _tick(adapters, live_loop, Platform.TELEGRAM)
        [execution] = _executions(job)
        tables = _tables(execution["id"])
    assert (bot.sent, bot.acks, standalone) == ([None, None], [], [])
    assert bot.nested.success is True
    assert tables["targets"] == [(0, "telegram", CHAT, None, "delivered", None)]
    assert tables["markers"] == [(execution["id"], 0)]


# --- finding 4: a request the real fallback transport retried or rerouted proves nothing -------

class _Connection(httpx.AsyncBaseTransport):
    """A fake connection beneath the adapter's real fallback transport and the locked SDK: the first
    ``refused`` sends find no route, every later one gets Telegram's Message for the one part."""

    hosts, refused = [], 0

    def __init__(self, **_kwargs):
        pass

    async def handle_async_request(self, request):
        method = request.url.path.rsplit("/", 1)[-1]
        if method != "sendMessage":  # the typing indicator
            return httpx.Response(200, json={"ok": True, "result": True})
        _Connection.hosts.append(request.url.host)
        if len(_Connection.hosts) <= _Connection.refused:
            raise httpx.ConnectError("All connection attempts failed")
        message = {"message_id": 101, "date": int(NOW), "chat": {"id": int(CHAT), "type": "supergroup"}, "text": ONE_PART}
        return httpx.Response(200, json={"ok": True, "result": message})

    async def aclose(self):
        pass


@pytest.mark.parametrize("refused, markers", [(0, 1), (1, 0)], ids=["first-request-answered", "retried-on-the-fallback"])
def test_a_transport_retry_or_fallback_proves_nothing(tmp_path, monkeypatch, live_loop, clock, refused, markers):
    """The adapter's own request pair carries the real fallback transport. When its first connection
    fails, the transport retries on its next route and Telegram answers there: delivery is as before,
    but no marker is written. The same send answered on its first request still earns the marker."""
    telegram = pytest.importorskip("telegram")
    if not isinstance(getattr(telegram, "__version__", None), str):
        pytest.skip("needs the locked python-telegram-bot SDK (the messaging extra)")
    network = importlib.import_module("plugins.platforms.telegram.telegram_network")
    monkeypatch.setattr(httpx, "AsyncHTTPTransport", _Connection)
    monkeypatch.setattr(_Connection, "hosts", [])
    monkeypatch.setattr(_Connection, "refused", refused)
    ip = network.SEED_FALLBACK_IPS[0]
    with _profile(tmp_path / "profile") as root:
        [job] = _save(monkeypatch, root, clock, ONE_PART)
        adapters = _telegram(None, monkeypatch)
        adapter = adapters[Platform.TELEGRAM]
        adapter._fallback_ips = lambda: [ip]
        request, updates = asyncio.run_coroutine_threadsafe(adapter._build_ptb_requests(), live_loop).result(10)
        assert isinstance(request._client._transport, network.TelegramFallbackTransport)
        adapter._bot = telegram.Bot("123456:TEST-TOKEN", request=request, get_updates_request=updates)
        standalone = _tick(adapters, live_loop, Platform.TELEGRAM)
        [execution] = _executions(job)
        tables = _tables(execution["id"])
    assert (standalone, execution["delivery_outcome"]) == ([], "delivered")
    assert _Connection.hosts == [ip, "api.telegram.org"][:refused + 1]
    assert tables["targets"] == [(0, "telegram", CHAT, None, "delivered", None)]
    assert tables["markers"] == [(execution["id"], 0)] * markers


# --- round 3: only the scheduler's own stamp of the exact due instant proves an occurrence scheduled ---

STAMP = "scheduled_run_at"  # jobs.json's stamp of the due instant the scheduler wrote beside next_run_at

_LOCK_HOLDER = """
import sys
from cron import jobs
with jobs._jobs_lock(require_file=True):
    print("held", flush=True)
    sys.stdin.readline()
"""


class _RealLockHolder:
    """A second process holding the real ``.jobs.lock`` from construction until ``release`` (as
    tests/cron/test_scheduler_completion_verification.py holds it)."""

    def __init__(self, home):
        self.child = subprocess.Popen(
            [sys.executable, "-c", _LOCK_HOLDER], cwd=os.path.dirname(os.path.dirname(scheduler.__file__)),
            env={**os.environ, "HERMES_HOME": str(home)}, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        )
        assert self.child.stdout.readline().strip() == "held"

    def release(self):
        if self.child.poll() is None:
            self.child.stdin.write("go\n")
            self.child.stdin.flush()
        assert self.child.wait(timeout=30) == 0


def _hand_start(start, job):
    """The public console's ``cron run``, or the API run route's same trigger, starts ``job`` by hand."""
    from cron import jobs as cron_jobs

    if start == "console-cron-run":
        from hermes_cli.console_engine import _cron_run

        assert "Triggered" in _cron_run(None, [job["id"]])
    else:
        from gateway.platforms import api_server

        assert api_server._cron_trigger is cron_jobs.trigger_job  # the route's own trigger
        assert api_server._cron_trigger(job["id"])["id"] == job["id"]


def _rewrite(job_id, change):
    """``change`` applied to the job's row in jobs.json, as another writer of the store applies it."""
    from cron import jobs as cron_jobs

    with cron_jobs._jobs_lock(require_file=True):
        rows = cron_jobs.load_jobs()
        change(next(row for row in rows if row["id"] == job_id))
        cron_jobs.save_jobs(rows)


def _deferred_dispatch(monkeypatch, root, boundary):
    """Another job in the profile still owes a booking, and at ``boundary`` of the next dispatch a real
    second process takes the jobs lock: that save is deferred and the dispatch undone (#60703).
    Returns the release, after which the lock is free and nothing is owed."""
    from cron import executions, jobs as cron_jobs

    other = cron_jobs.create_job("Another report", "every 1h", name="Other report", deliver="local")
    owed = (other["id"], "another-process")
    monkeypatch.setitem(executions._owed_bookings, owed, ((True, None), {}, cron_jobs._current_cron_store()))
    monkeypatch.setattr(cron_jobs, "_JOBS_LOCK_TIMEOUT_SECONDS", 0.3)  # the native wait, shortened
    name = "heartbeat_fire_claim" if boundary == "first-claim-heartbeat" else "claim_dispatch"
    real, settle, holders = getattr(scheduler, name), scheduler._settle_owed, []

    def take_the_lock_first(*args, **kwargs):
        if not holders:
            holders.append(_RealLockHolder(root))
        return real(*args, **kwargs)

    monkeypatch.setattr(scheduler, name, take_the_lock_first)
    monkeypatch.setattr(scheduler, "_settle_owed", lambda *_a, **_k: None)  # the booking stays owed

    def release():
        for holder in holders:
            holder.release()
        monkeypatch.delitem(executions._owed_bookings, owed)
        monkeypatch.setattr(scheduler, name, real)
        monkeypatch.setattr(scheduler, "_settle_owed", settle)
        return len(holders)

    return release


BOUNDARIES = {"first-claim-heartbeat": "every 30m", "dispatch-claim": "30m"}  # boundary: the job it defers


@pytest.mark.linux_only  # a real second process holds the real POSIX lock
@pytest.mark.parametrize("boundary", list(BOUNDARIES))
@pytest.mark.parametrize("start", ["console-cron-run", "api-run-route-trigger"])
def test_an_undone_dispatch_of_a_hand_start_writes_no_marker(tmp_path, monkeypatch, live_loop, clock, start, boundary):
    """At 09:05 the console's ``cron run`` (or the API run route's same trigger) starts the job by hand.
    The tick claims it, but the save at the first claim heartbeat of the recurring job (or the dispatch
    claim of the one-time job) is deferred: a real second process holds the jobs lock while another
    job in the profile owes a booking, and the dispatch is undone. The next tick delivers the hand
    occurrence as before, one native send at the saved chat, and writes no marker."""
    with _profile(tmp_path / "profile") as root:
        [job] = _save(monkeypatch, root, clock, ONE_PART, schedule=BOUNDARIES[boundary])
        clock["now"] = TICK_AT + timedelta(minutes=5)
        _hand_start(start, job)
        release = _deferred_dispatch(monkeypatch, root, boundary)
        bot = _Bot((CHAT, None, 101))
        adapters = _telegram(bot, monkeypatch)
        try:
            _tick(adapters, live_loop, Platform.TELEGRAM)
        finally:
            assert release() == 1  # the boundary was reached, its save deferred
        assert (_executions(job), bot.sent, _tables()["markers"]) == ([], [], [])
        assert _tick(adapters, live_loop, Platform.TELEGRAM) == []
        [hand] = _executions(job)
        tables = _tables()
    assert (hand["source"], hand["status"], hand["delivery_outcome"]) == ("builtin", "completed", "delivered")
    assert hand["scheduled_instant"] == "2026-12-17T09:05:00+00:00"
    assert (bot.sent, bot.acks) == ([None], [])
    assert (tables["targets"], tables["markers"]) == ([(0, "telegram", CHAT, None, "delivered", None)], [])


@pytest.mark.linux_only  # a real second process holds the real POSIX lock
@pytest.mark.parametrize("boundary", list(BOUNDARIES))
def test_an_undone_dispatch_of_a_scheduled_occurrence_keeps_its_one_marker(
        tmp_path, monkeypatch, live_loop, clock, boundary):
    """The genuine 09:30 occurrence, its first dispatch undone the same way: the next tick delivers it
    and it earns exactly one marker at position 0."""
    with _profile(tmp_path / "profile") as root:
        [job] = _save(monkeypatch, root, clock, ONE_PART, schedule=BOUNDARIES[boundary])
        release = _deferred_dispatch(monkeypatch, root, boundary)
        bot = _Bot((CHAT, None, 101))
        adapters = _telegram(bot, monkeypatch)
        try:
            _tick(adapters, live_loop, Platform.TELEGRAM)
        finally:
            assert release() == 1
        assert (_executions(job), bot.sent, _tables()["markers"]) == ([], [], [])
        assert _tick(adapters, live_loop, Platform.TELEGRAM) == []
        execution = _one_marker(job, bot)
    assert execution["scheduled_instant"] == "2026-12-17T09:30:00+00:00"


def test_a_hand_start_the_previous_version_wrote_proves_nothing(tmp_path, monkeypatch, live_loop, clock):
    """At 09:05 a process still on the previous version (``hermes console``, the dashboard or the API
    server) starts the job by hand: its ``trigger_job`` sets the due time to now, enables the job and
    clears its pause, and writes no hand mark. The real tick delivers that run as before, with no
    marker; the schedule's next genuine occurrence earns exactly one."""
    from cron import jobs as cron_jobs

    with _profile(tmp_path / "profile") as root:
        [job] = _save(monkeypatch, root, clock, ONE_PART, schedule="every 30m")
        clock["now"] = TICK_AT + timedelta(minutes=5)
        [before] = cron_jobs.load_jobs()
        _rewrite(job["id"], lambda row: row.update(
            enabled=True, state="scheduled", paused_at=None, paused_reason=None,
            next_run_at=cron_jobs._hermes_now().isoformat(),
        ))
        [stored] = cron_jobs.load_jobs()
        bot = _Bot((CHAT, None, 101), (CHAT, None, 102))
        adapters = _telegram(bot, monkeypatch)
        assert _tick(adapters, live_loop, Platform.TELEGRAM) == []
        [hand] = _executions(job)
        assert (hand["delivery_outcome"], bot.sent) == ("delivered", [None])
        assert _tables()["markers"] == []
        due = datetime.fromisoformat(cron_jobs.get_job(job["id"])["next_run_at"])
        clock["now"] = due + timedelta(seconds=1)
        assert _tick(adapters, live_loop, Platform.TELEGRAM) == []
        [scheduled] = [execution for execution in _executions(job) if execution["id"] != hand["id"]]
        tables = _tables()
    assert {**before, "next_run_at": stored["next_run_at"]} == stored and "hand_run_at" not in stored
    assert (hand["source"], hand["scheduled_instant"]) == ("builtin", "2026-12-17T09:05:00+00:00")
    assert (bot.sent, bot.acks) == ([None, None], [])
    assert tables["targets"] == [(0, "telegram", CHAT, None, "delivered", None)] * 2
    assert tables["markers"] == [(scheduled["id"], 0)]


def test_a_due_time_an_older_scheduler_wrote_without_its_stamp_proves_nothing(tmp_path, monkeypatch, live_loop, clock):
    """The job's due time 09:30 as the previous version's scheduler wrote it, with no stamp: the tick
    delivers it as before and it earns no marker. Its completion stamps the next occurrence, which
    earns exactly one marker."""
    from cron import jobs as cron_jobs

    with _profile(tmp_path / "profile") as root:
        [job] = _save(monkeypatch, root, clock, ONE_PART, schedule="every 30m")
        _rewrite(job["id"], lambda row: row.pop(STAMP, None))
        bot = _Bot((CHAT, None, 101), (CHAT, None, 102))
        adapters = _telegram(bot, monkeypatch)
        assert _tick(adapters, live_loop, Platform.TELEGRAM) == []
        [older] = _executions(job)
        assert (older["delivery_outcome"], bot.sent, _tables()["markers"]) == ("delivered", [None], [])
        [stamped] = cron_jobs.load_jobs()
        clock["now"] = datetime.fromisoformat(stamped["next_run_at"]) + timedelta(seconds=1)
        assert _tick(adapters, live_loop, Platform.TELEGRAM) == []
        [scheduled] = [execution for execution in _executions(job) if execution["id"] != older["id"]]
        tables = _tables()
    assert older["scheduled_instant"] == "2026-12-17T09:30:00+00:00"
    assert stamped[STAMP] == stamped["next_run_at"]
    assert (bot.sent, bot.acks) == ([None, None], [])
    assert tables["targets"] == [(0, "telegram", CHAT, None, "delivered", None)] * 2
    assert tables["markers"] == [(scheduled["id"], 0)]


def test_the_schedule_stamp_stays_internal(tmp_path, monkeypatch, clock):
    """jobs.json keeps the scheduler's stamp for the due scan and the claim only, through the job
    store's save and its merge of a row another writer added: the job read, the job list and the
    reference lookup (the API's read routes among them) return the job without it."""
    from cron import jobs as cron_jobs
    from gateway.platforms import api_server

    with _profile(tmp_path / "profile") as root:
        [job] = _save(monkeypatch, root, clock, ONE_PART, schedule="every 30m")
        stale = cron_jobs.load_jobs()
        other = cron_jobs.create_job("Another report", "every 1h", name="Other report", deliver="local")
        cron_jobs.save_jobs(stale)  # a writer that never saw the other job: the store merges it back
        assert cron_jobs.update_job(job["id"], {"name": "Renamed report"})
        stored = {row["id"]: row for row in cron_jobs.load_jobs()}
        assert (api_server._cron_get, api_server._cron_list) == (cron_jobs.get_job, cron_jobs.list_jobs)
        reads = [cron_jobs.get_job(job["id"]), cron_jobs.resolve_job_ref(job["id"]), *cron_jobs.list_jobs()]
    assert [(row[STAMP], row["name"]) for row in stored.values()] == [
        (stored[job["id"]]["next_run_at"], "Renamed report"), (stored[other["id"]]["next_run_at"], "Other report")]
    assert [read["next_run_at"] for read in reads[:3]] == [stored[job["id"]]["next_run_at"]] * 3
    assert len(reads) == 4 and [read for read in reads if STAMP in read] == []


STAMPS = {  # case: (the stamp jobs.json holds beside the scheduled due time 09:30 UTC, the markers the run earns)
    "missing": (KeyError, 0), "none": (None, 0), "an-empty-string": ("", 0), "malformed-text": ("not a time", 0),
    "zero": (0, 0), "negative": (-1, 0), "a-number-for-the-instant": (1797499800, 0),
    "an-overflowing-utc-conversion": ("0001-01-01T00:00:00+01:00", 0),
    "an-overflowing-conversion-at-the-top": ("9999-12-31T23:59:59-01:00", 0),
    "multibyte-and-nul-text": ("2026-12-17T09:30:00+00:00é\x00", 0), "nul-text": ("\x00", 0),
    "an-earlier-instant": ("2026-12-17T09:00:00+00:00", 0), "a-naive-instant": ("2026-12-17T09:30:00", 0),
    "the-due-instant-in-another-offset": ("2026-12-17T10:30:00+01:00", 1),
    "the-due-instant": ("2026-12-17T09:30:00+00:00", 1),
}


@pytest.mark.parametrize("stamp, markers", list(STAMPS.values()), ids=list(STAMPS))
def test_only_a_stamp_naming_the_due_instant_proves_it_scheduled(tmp_path, monkeypatch, live_loop, clock, stamp, markers):
    """The stamp beside the scheduled due time, as a hand edit, a damaged store or a previous version
    may leave it: unless it names that same instant (in any offset), the run proves nothing. It is
    never skipped or failed for it: delivered as before, one native send at the saved chat."""
    from cron import jobs as cron_jobs

    with _profile(tmp_path / "profile") as root:
        [job] = _save(monkeypatch, root, clock, ONE_PART, schedule="every 30m")
        _rewrite(job["id"], lambda row: row.pop(STAMP, None) if stamp is KeyError else row.update({STAMP: stamp}))
        [stored] = cron_jobs.load_jobs()
        bot = _Bot((CHAT, None, 101))
        assert _tick(_telegram(bot, monkeypatch), live_loop, Platform.TELEGRAM) == []
        [execution] = _executions(job)
        tables = _tables()
    assert stored.get(STAMP, KeyError) == stamp and stored["next_run_at"] == "2026-12-17T09:30:00+00:00"
    assert (execution["source"], execution["scheduled_instant"]) == ("builtin", "2026-12-17T09:30:00+00:00")
    assert (execution["status"], execution["delivery_outcome"], bot.sent, bot.acks) == (
        "completed", "delivered", [None], [])
    assert tables["targets"] == [(0, "telegram", CHAT, None, "delivered", None)]
    assert tables["markers"] == [(execution["id"], 0)] * markers
