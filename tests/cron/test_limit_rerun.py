"""One extra run after a provider limit, through the real tick, claim, booking and job store.

Only the model call (``run_job``'s agent) and the platform send are stand-ins.
"""
import concurrent.futures
import json
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pytest

import cron.jobs as jobs
import cron.scheduler as scheduler
from cron import executions, limit_rerun
from hermes_constants import get_hermes_home

ROOT = Path(__file__).resolve().parents[2]
MONDAY = datetime(2026, 12, 21, 7, 0, 30, tzinfo=timezone.utc)
NEXT_MONDAY = datetime(2026, 12, 28, 7, 0, tzinfo=timezone.utc)
OK = {"final_response": "the weekly report", "completed": True, "messages": []}


def failed(reason, *tools, error="HTTP 429: rate limit", **more):
    """A failed answer as the agent gives it back. A tool is a name, or a name with its arguments."""
    pairs = [(tool, "{}") if isinstance(tool, str) else tool for tool in tools]
    calls = [{"function": {"name": name, "arguments": arguments}} for name, arguments in pairs]
    return {"failed": True, "completed": False, "error": error, "failure_reason": reason, "api_calls": 2 if calls else 1,
            "messages": [{"role": "assistant", "tool_calls": calls}], **more}


LIMIT = failed("rate_limit")


class World:
    def __init__(self, monkeypatch):
        self.start = self.now = MONDAY
        self.sent, self.handed, self.runs, self.prompts, self.results = [], [], [], [], {}
        self.reset = self.before_return = self.login_error = None
        self.sync, self.agent = True, {}
        for module in (jobs, scheduler, executions, limit_rerun):
            monkeypatch.setattr(module, "_hermes_now", lambda: self.now)
        monkeypatch.setattr(time, "time", lambda: self.now.timestamp())
        monkeypatch.setattr(scheduler, "_deliver_result", self.deliver)
        monkeypatch.setattr(scheduler, "_preflight_job_config", lambda *_a: None)  # no platform login here

    def deliver(self, job, content, **_kw):
        self.sent.append((job["name"], content))
        self.handed.append(json.dumps(job))  # the saved delivery queue keeps the whole job in this form

    def add(self, name="weekly", schedule="0 7 * * 1", **extra):
        self.now = self.start - timedelta(days=1)
        job = jobs.create_job(prompt="report", schedule=schedule, name=name, deliver="telegram:1", **extra)
        self.now = self.start
        self.results[name] = []
        return job["id"]

    def pool(self, *logins):
        reset = self.reset.timestamp() if isinstance(self.reset, datetime) else self.reset
        entries = [SimpleNamespace(last_status=status, failure_reason=reason, last_error_reset_at=reset)
                   for status, reason in logins or [("exhausted", "rate_limit")]]
        return SimpleNamespace(entries=lambda: entries)

    @contextmanager
    def model(self):
        def agent(*_a, **kw):
            name = next(j["name"] for j in jobs.load_jobs() if j["id"] in kw["session_id"])
            made = MagicMock(**{
                "_credential_pool": self.pool(), "context_compressor": SimpleNamespace(compression_count=0),
                "provider": "anthropic", "base_url": "https://example.invalid", "_primary_runtime": {}, "_fallback_chain": [],
                **self.agent})

            def converse(*args, **kwargs):
                self.runs.append((name, self.now))
                self.prompts.append(repr((args, kwargs)))
                result = self.results[name].pop(0)
                if self.before_return:
                    self.before_return()
                return result

            made.run_conversation.side_effect = converse
            return made

        runtime = {"api_key": "k", "base_url": "https://example.invalid", "provider": "anthropic", "api_mode": "x"}
        with patch("run_agent.AIAgent", side_effect=agent), patch("hermes_state.SessionDB", return_value=MagicMock()), \
                patch("hermes_cli.runtime_provider.resolve_runtime_provider", return_value=runtime, side_effect=self.login_error):
            yield

    def tick(self, at=None):
        self.now = at or self.now
        with self.model():
            scheduler.tick(verbose=False, sync=self.sync)
            concurrent.futures.wait(list(scheduler._running_futures.values()), timeout=60)

    def run_now(self, job_id):
        """A start by hand that runs at once, without the tick."""
        with self.model():
            scheduler.run_one_job(jobs.claim_job_for_fire(job_id, return_job=True))

    def restart(self):
        for memory in (jobs._due_kinds, jobs._advanced, jobs._fire_writes, scheduler._running_job_ids):
            memory.clear()

    def texts(self):
        return [text for _, text in self.sent]

    def row(self, job_id):
        return next(j for j in jobs.load_jobs() if j["id"] == job_id)

    def edit_row(self, job_id, **fields):
        rows = jobs.load_jobs()
        next(j for j in rows if j["id"] == job_id).update(fields)
        jobs.save_jobs(rows)

    def due(self, job_id):
        return datetime.fromisoformat(self.row(job_id)["next_run_at"])


@pytest.fixture()
def world(monkeypatch):
    return World(monkeypatch)


def limited(world, *results, **extra):
    job_id = world.add(**extra)
    world.results["weekly"] = [LIMIT, *results]
    world.reset = world.reset or MONDAY + timedelta(hours=3)
    world.tick()
    return job_id


def waits(world, job_id):
    return limit_rerun.FIELD in world.row(job_id)


def test_report_runs_again_once_after_the_limit_and_is_sent_once(world):
    job_id = limited(world, OK)
    assert world.due(job_id) == MONDAY + timedelta(hours=3, minutes=5)
    world.tick(MONDAY + timedelta(hours=3))
    assert len(world.runs) == 1
    world.tick(MONDAY + timedelta(hours=3, minutes=6))
    for later in (4, 10, 30, 100):
        world.tick(MONDAY + timedelta(hours=later))
    assert len(world.runs) == 2
    assert world.texts() == [
        "⚠️ 'weekly' did not finish: the AI provider's usage limit was reached. It runs again one time on Monday 21 December, "
        "10:05, or not at all if that is not possible by Tuesday 22 December, 07:00. The next regular run is on Monday 28 "
        "December, 07:00.", "the weekly report"]
    assert world.due(job_id) == NEXT_MONDAY and not waits(world, job_id)


@pytest.mark.parametrize("own_folder", [False, True])
def test_the_built_in_scheduler_starts_the_extra_run_from_its_worker_threads(world, tmp_path, own_folder):
    """In service the tick hands a job to a worker thread and goes on; a job with a folder of its own uses another pool."""
    world.sync = False
    job_id = limited(world, OK, **({"workdir": str(tmp_path)} if own_folder else {}))
    assert world.due(job_id) == MONDAY + timedelta(hours=3, minutes=5)
    for hour in (4, 5, 30):
        world.tick(MONDAY + timedelta(hours=hour))
    assert len(world.runs) == 2 and world.texts().count("the weekly report") == 1
    assert world.due(job_id) == NEXT_MONDAY and not waits(world, job_id)


def test_a_run_booked_from_its_receipt_gets_the_same_extra_run(world):
    """A report bound to a saved project is booked on a path of its own."""
    job_id = world.add()
    scope = SimpleNamespace(project_id="a-project", _lookup_settled=[])
    world.agent = {"_required_snapshot": executions.RequiredSnapshotCapture(scope, job_id)}
    world.results["weekly"], world.reset = [LIMIT, OK], MONDAY + timedelta(hours=3)
    world.tick()
    assert waits(world, job_id) and world.due(job_id) == MONDAY + timedelta(hours=3, minutes=5)
    for hour in (4, 5, 30):
        world.tick(MONDAY + timedelta(hours=hour))
    assert len(world.runs) == 2 and world.texts().count("the weekly report") == 1
    assert world.due(job_id) == NEXT_MONDAY and not waits(world, job_id)


def test_the_other_limit_reason_gets_the_same_extra_run(world):
    job_id = world.add()
    world.results["weekly"] = [failed("upstream_rate_limit"), OK]
    world.tick()
    assert waits(world, job_id)
    world.tick(MONDAY + timedelta(hours=7))
    assert len(world.runs) == 2 and world.texts()[1] == "the weekly report"


def test_unknown_end_waits_six_hours(world):
    job_id = world.add()
    world.results["weekly"] = [LIMIT]
    world.tick()
    assert world.due(job_id) == MONDAY + timedelta(hours=6)
    assert world.texts() == [
        "⚠️ 'weekly' did not finish: the AI provider's usage limit was reached. The provider did not say when the limit ends. "
        "It runs again one time on Monday 21 December, 13:00, or not at all if that is not possible by Tuesday 22 December, "
        "07:00. The next regular run is on Monday 28 December, 07:00."]


@pytest.mark.parametrize("reset", [-1, 0, "", float("nan"), "soon", "週\x00", MONDAY - timedelta(hours=1)])
def test_an_end_that_cannot_be_used_counts_as_unknown(world, reset):
    world.reset = reset
    job_id = world.add()
    world.results["weekly"] = [LIMIT]
    world.tick()
    assert world.due(job_id) == MONDAY + timedelta(hours=6)


@pytest.mark.parametrize("pool", [
    None, SimpleNamespace(entries=lambda: []), SimpleNamespace(entries=MagicMock(side_effect=OSError("cannot be read")))])
def test_logins_that_cannot_be_read_leave_the_end_unknown(world, pool):
    world.agent = {"_credential_pool": pool}
    assert world.due(limited(world)) == MONDAY + timedelta(hours=6)


def test_the_wait_is_counted_in_real_hours_when_the_clocks_change(world):
    world.start = datetime(2026, 10, 24, 22, 0, 30, tzinfo=ZoneInfo("Europe/Berlin"))  # that night the clocks go back
    job_id = world.add(schedule="0 22 * * 6")
    world.results["weekly"] = [LIMIT]
    world.tick()
    assert world.due(job_id) == datetime(2026, 10, 25, 2, 0, 30, tzinfo=timezone.utc)
    assert "runs again one time on Sunday 25 October, 03:00" in world.texts()[0]


def test_second_limit_ends_it(world):
    job_id = limited(world, LIMIT)
    world.reset = MONDAY + timedelta(hours=9)
    for hour in (4, 10, 20, 40):
        world.tick(MONDAY + timedelta(hours=hour))
    assert len(world.runs) == 2
    assert world.texts()[1:] == [
        "⚠️ 'weekly' did not finish: the second try also reached the AI provider's usage limit. There is no further try. "
        "The next regular run is on Monday 28 December, 07:00."]
    assert world.due(job_id) == NEXT_MONDAY and not waits(world, job_id)


def test_another_failure_of_the_extra_run_is_reported_as_today(world):
    job_id = limited(world, failed("timeout", error="connection lost"))
    for hour in (4, 10, 30):
        world.tick(MONDAY + timedelta(hours=hour))
    expected = scheduler._summarize_cron_failure_for_delivery(world.row(job_id), "RuntimeError: connection lost")
    assert len(world.runs) == 2 and world.texts()[1:] == [expected]
    assert world.due(job_id) == NEXT_MONDAY and not waits(world, job_id)


@pytest.mark.parametrize("reset", [MONDAY + timedelta(days=2), float("inf"), 1e300, datetime(9999, 12, 31, tzinfo=timezone.utc)])
def test_limit_longer_than_one_day_gives_no_extra_run(world, reset):
    world.reset = reset
    job_id = limited(world)
    assert world.due(job_id) == NEXT_MONDAY and not waits(world, job_id)
    assert "lasts longer than one day" in world.sent[0][1]


def test_next_regular_run_comes_first(world):
    job_id = limited(world, schedule="0 * * * *")
    assert world.due(job_id) == MONDAY.replace(hour=8, second=0) and not waits(world, job_id)
    assert "not tried again before the next regular run" in world.sent[0][1]


@pytest.mark.parametrize("schedule, start", [
    ("0 7 * * 1", MONDAY + timedelta(days=1)),  # one day later
    ("0 7 * * *", MONDAY.replace(day=22, hour=6, second=0)),  # one hour before the next regular run
])
@pytest.mark.parametrize("late, again", [(0, True), (1, False)])
def test_the_latest_moment_for_the_extra_run(world, schedule, start, late, again):
    world.reset = start - timedelta(minutes=5) + timedelta(seconds=late)
    job_id = limited(world, schedule=schedule)
    assert waits(world, job_id) is again
    assert not again or world.due(job_id) == start


READ, SEND = {"name": "web_search", "arguments": {"query": "x"}}, {"name": "send_message", "arguments": {}}


def wrapped(arguments):
    return (("tool_call", arguments if isinstance(arguments, str) else json.dumps(arguments)),)


@pytest.mark.parametrize("tools, again", [
    ((), True),
    (("web_search", "session_search", "skills_list", "tool_search", "tool_describe", "project_steward_snapshot"), True),
    (("kanban_show", "kanban_read", "kanban_attachments", "kanban_status_report", "kanban_receipts_summary"), True),
    (("send_message",), False), (("terminal",), False), (("web_search", "mcp__mail__send"), False), (("tool_call",), False),
    (("",), False), (("web_search\x00",), False), (("検索",), False), (((None, "{}"),), False), ((("web_search", "not json"),), False),
    # Each of these looks like a read, but can run code, start a program, fetch any address or change the board.
    *(((name,), False) for name in (
        "browser_console", "browser_snapshot", "browser_get_images", "kanban_list", "skill_view", "web_extract",
        "search_files", "read_file", "mcp_filesystem_read_file")),
    (wrapped(READ), True), (wrapped({"calls": [READ, READ]}), True),
    (wrapped(SEND), False), (wrapped({"calls": [READ, SEND]}), False), (wrapped({"calls": [READ, "text"]}), False),
    (wrapped({"calls": [READ, {"arguments": {}}]}), False), (wrapped({"calls": [READ, {"name": "tool_call", "arguments": READ}]}), False),
    (wrapped({"calls": []}), False), (wrapped({"calls": None}), False), (wrapped("not json"), False), (wrapped("5"), False),
])
def test_a_run_that_may_have_sent_something_is_not_repeated(world, tools, again):
    job_id = world.add()
    world.results["weekly"] = [failed("rate_limit", *tools)]
    world.tick()
    assert waits(world, job_id) is again
    assert ("already used a tool" in world.sent[0][1]) is not again


@pytest.mark.parametrize("agent, answer", [
    ({"context_compressor": SimpleNamespace(compression_count=1)}, {}), ({"context_compressor": SimpleNamespace()}, {}),
    ({"context_compressor": None}, {}),
    # An outside program that answers for the model runs its own tools and reports none of them.
    ({"provider": "copilot-acp"}, {}), ({"base_url": "ACP://local"}, {}), ({"_primary_runtime": {"provider": "copilot-acp"}}, {}),
    ({"_fallback_chain": [{"provider": "other", "base_url": "acp+tcp://127.0.0.1:1"}]}, {}),
    *(({}, {"api_calls": count}) for count in (3, 1, 0, -1, None, "")),
    *(({}, {"messages": messages}) for messages in (None, [], ["text"], [{"tool_calls": [{}]}])),
])
def test_a_tool_call_that_cannot_be_seen_counts_as_a_change(world, agent, answer):
    world.agent = agent
    job_id = world.add()
    world.results["weekly"] = [failed("rate_limit", "web_search", **answer)]
    world.tick()
    assert not waits(world, job_id) and "already used a tool" in world.sent[0][1]


@pytest.mark.parametrize("tool, empty_answer, only_read", [
    ("web_search", False, True), ("send_message", False, False), ("send_message", True, False)])
def test_the_real_agent_loop_hides_no_tool_call(monkeypatch, tool, empty_answer, only_read):
    """After an empty answer the agent takes the last tool call out of the conversation it gives back."""
    from run_agent import AIAgent
    from tests.run_agent.test_run_agent import _make_tool_defs, _mock_response, _mock_tool_call

    class RateLimitError(Exception):
        status_code = 429

    network = MagicMock(side_effect=OSError("no network in a test"))
    monkeypatch.setattr(socket.socket, "connect", network)
    monkeypatch.setattr(socket, "getaddrinfo", network)
    monkeypatch.setattr("agent.model_metadata.fetch_model_metadata", lambda *_a, **_kw: {})
    monkeypatch.setattr("agent.retry_utils.jittered_backoff", lambda *_a, **_kw: 0.0)
    with patch("model_tools.get_tool_definitions", return_value=_make_tool_defs(tool)), \
            patch("model_tools.check_toolset_requirements", return_value={}), patch("agent.process_bootstrap.OpenAI"), \
            patch("model_tools.handle_function_call", return_value="done") as used:
        agent = AIAgent(api_key="test-key-1234567890", base_url="https://openrouter.ai/api/v1", model="test/model",
                        quiet_mode=True, skip_context_files=True, skip_memory=True)
        agent.client = MagicMock()
        agent._cached_system_prompt, agent._use_prompt_caching, agent.tool_delay = "You are helpful.", False, 0
        agent.compression_enabled, agent.save_trajectories, agent._api_max_retries = False, False, 1
        agent.client.chat.completions.create.side_effect = [
            _mock_response(content="", finish_reason="tool_calls", tool_calls=[_mock_tool_call(name=tool)]),
            *([_mock_response(content="")] if empty_answer else []), *[RateLimitError("HTTP 429")] * 5]
        result = agent.run_conversation("report")
    assert used.called and result["failure_reason"] == "rate_limit" and not network.called
    assert any(message.get("tool_calls") for message in result["messages"]) is not empty_answer
    job = {"id": "a"}
    limit_rerun.note_result(job, agent, result)
    assert job[limit_rerun._SEEN]["only_read"] is only_read


@pytest.mark.parametrize("schedule, extra, reason", [
    ("every 7d", {}, "because it does not come back at a fixed clock time"),
    ("2026-12-21T07:00:00+00:00", {}, "because it does not come back at a fixed clock time"),
    ("0 7 * * 1", {"repeat": 5}, "because it has a fixed number of runs"),
])
def test_a_report_without_an_extra_run_says_why(world, schedule, extra, reason):
    job_id = world.add(schedule=schedule, **extra)
    world.results["weekly"] = [LIMIT]
    world.tick(world.due(job_id) + timedelta(seconds=30))
    assert limit_rerun.FIELD not in json.dumps(jobs.load_jobs())
    assert f"It is not tried again, {reason}." in world.sent[0][1]


@pytest.mark.parametrize("pause", [jobs.pause_job, lambda i: jobs.update_job(i, {"enabled": False})])
def test_pause_ends_the_wait(world, pause):
    job_id = limited(world)
    assert waits(world, job_id)
    pause(job_id)
    world.tick(MONDAY + timedelta(hours=4))
    jobs.resume_job(job_id)
    world.tick(MONDAY + timedelta(hours=5))
    assert len(world.runs) == 1 and world.due(job_id) == NEXT_MONDAY and not waits(world, job_id)


def test_new_timetable_ends_the_wait(world):
    job_id = limited(world)
    assert waits(world, job_id)
    jobs.update_job(job_id, {"schedule": "0 9 * * 3"})
    world.tick(MONDAY + timedelta(hours=4))
    assert len(world.runs) == 1 and not waits(world, job_id)
    assert world.due(job_id) == datetime(2026, 12, 23, 9, tzinfo=timezone.utc)


@pytest.mark.parametrize("change", [{}, {"schedule": "0 7 * * 1"}])  # an edit form sends the unchanged timetable again
@pytest.mark.parametrize("during_the_run", [False, True])
def test_other_change_keeps_the_wait(world, change, during_the_run):
    job_id = world.add()
    world.results["weekly"], world.reset = [LIMIT, OK], MONDAY + timedelta(hours=3)

    def edit():
        jobs.update_job(job_id, {"prompt": "a better report", **change})

    world.before_return = edit if during_the_run else None
    world.tick()
    world.before_return = None
    if not during_the_run:
        edit()
    assert waits(world, job_id) and world.due(job_id) == MONDAY + timedelta(hours=3, minutes=5)
    world.tick(MONDAY + timedelta(hours=4))
    assert len(world.runs) == 2 and "a better report" in world.prompts[1]
    assert world.due(job_id) == NEXT_MONDAY and not waits(world, job_id)


def test_delete_ends_the_wait(world):
    job_id = limited(world)
    assert waits(world, job_id)
    assert jobs.remove_job(job_id)
    world.tick(MONDAY + timedelta(hours=4))
    assert len(world.runs) == 1


@pytest.mark.parametrize("change, messages", [
    (jobs.pause_job, 1), (jobs.remove_job, 0),  # a deleted report sends nothing any more
    (lambda i: jobs.update_job(i, {"schedule": "0 9 * * 3"}), 1),
    (lambda i: jobs.update_job(i, {"schedule": "0 7 28 * *"}), 1),  # the 28th is a Monday: the same next start
])
def test_change_during_the_failing_run_wins(world, change, messages):
    job_id = world.add()
    world.results["weekly"], world.before_return = [LIMIT], lambda: change(job_id)
    world.tick()
    assert limit_rerun.FIELD not in json.dumps(jobs.load_jobs())
    assert world.texts() == [
        "⚠️ 'weekly' did not finish: the AI provider's usage limit was reached. It is not tried again, because it was "
        "paused or deleted, or its timetable was changed, while it ran."] * messages
    world.tick(MONDAY + timedelta(hours=7))
    assert len(world.runs) == 1


def test_a_job_list_that_cannot_be_read_at_that_moment_changes_nothing(world, monkeypatch):
    real = limit_rerun.decide

    def decide(job):
        with patch.object(jobs, "load_jobs", side_effect=OSError("cannot be read")):
            return real(job)

    monkeypatch.setattr(limit_rerun, "decide", decide)
    assert waits(world, limited(world))


@pytest.mark.parametrize("through_the_tick", [True, False])
@pytest.mark.parametrize("result", [OK, LIMIT])
def test_start_by_hand_takes_the_place_of_the_extra_run(world, result, through_the_tick):
    job_id = limited(world, result)
    assert waits(world, job_id)
    world.now = MONDAY + timedelta(hours=1)
    if through_the_tick:
        jobs.trigger_job(job_id)
        world.tick()
    else:
        world.run_now(job_id)
    for hour in (4, 8, 30):
        world.tick(MONDAY + timedelta(hours=hour))
    assert len(world.runs) == 2 and world.due(job_id) == NEXT_MONDAY and not waits(world, job_id)


@pytest.mark.parametrize("through_the_tick", [True, False])
def test_run_by_hand_gets_no_extra_run(world, through_the_tick):
    job_id = world.add()
    world.results["weekly"] = [LIMIT]
    world.now = MONDAY - timedelta(hours=20)
    if through_the_tick:
        jobs.trigger_job(job_id)
        world.tick()
    else:
        world.run_now(job_id)
    assert not waits(world, job_id) and world.due(job_id) == MONDAY.replace(second=0)
    assert "It is not tried again, because only a start by its own timetable gets a second try, not a start by hand." in world.texts()[0]


def test_a_start_saved_by_an_older_version_gets_no_extra_run(world):
    """Such a row does not say whether the timetable or a hand set the start."""
    job_id = world.add()
    world.edit_row(job_id, **{jobs._SCHEDULE_STAMP: None})
    world.results["weekly"] = [LIMIT]
    world.tick()
    assert not waits(world, job_id) and world.due(job_id) == NEXT_MONDAY
    assert "only a start by its own timetable gets a second try" in world.texts()[0]


def test_late_regular_start_gets_an_extra_run(world):
    job_id = world.add()
    world.results["weekly"], world.reset = [LIMIT, OK], MONDAY + timedelta(hours=3)
    world.tick(MONDAY - timedelta(hours=1))  # then the platform is off over the regular time
    world.restart()
    world.tick(MONDAY + timedelta(minutes=90))  # inside the two hours in which a weekly start is caught up
    assert world.runs == [("weekly", MONDAY + timedelta(minutes=90))]
    assert waits(world, job_id) and world.due(job_id) == MONDAY + timedelta(hours=3, minutes=5)
    for hour in (4, 5, 30):
        world.tick(MONDAY + timedelta(hours=hour))
    assert len(world.runs) == 2 and world.texts().count("the weekly report") == 1
    assert world.due(job_id) == NEXT_MONDAY and not waits(world, job_id)


def test_two_reports_wait_for_the_same_limit(world):
    first, second = world.add("weekly"), world.add("other")
    world.results.update(weekly=[LIMIT, OK], other=[LIMIT, OK])
    world.reset = MONDAY + timedelta(hours=3)
    world.tick()
    assert waits(world, first) and waits(world, second)
    world.tick(MONDAY + timedelta(hours=4))
    world.tick(MONDAY + timedelta(hours=5))
    assert sorted(name for name, _ in world.runs) == ["other", "other", "weekly", "weekly"]
    assert sorted(n for n, text in world.sent if text == "the weekly report") == ["other", "weekly"]


@pytest.mark.parametrize("reason, error", [
    ("auth", "HTTP 401: invalid key"), ("auth_permanent", "HTTP 403"), ("billing", "HTTP 402: usage limit, no credits"),
    ("timeout", "connection lost"), ("overloaded", "HTTP 529"), ("server_error", "HTTP 500"),
    ("unknown", "text that says 429 rate limit"), (None, "rate limit"), ("", "rate limit"),
])
def test_other_failures_behave_as_today(world, reason, error):
    job_id = world.add()
    world.results["weekly"] = [failed(reason, error=error)]
    world.tick()
    assert not waits(world, job_id) and world.due(job_id) == NEXT_MONDAY
    expected = scheduler._summarize_cron_failure_for_delivery(world.row(job_id), f"RuntimeError: {error}")
    assert world.sent == [("weekly", expected)]


def test_the_hint_about_repeated_failures_stays(world):
    job_id = world.add()
    world.edit_row(job_id, failure_streak=5)
    hint = scheduler._failure_streak_nudge(world.row(job_id))
    world.results["weekly"] = [LIMIT]
    world.tick()
    assert hint and "runs again one time" in world.texts()[0] and world.texts()[0].endswith(hint)


@pytest.mark.parametrize("name", ["Wochenübersicht 週報 📊", "weekly\x00report"])
def test_a_name_in_any_script_is_kept(world, name):
    job_id = world.add(name)
    world.results[name], world.reset = [LIMIT, OK], MONDAY + timedelta(hours=3)
    world.tick()
    assert waits(world, job_id) and world.texts()[0].startswith(f"⚠️ '{name}' did not finish")
    world.tick(MONDAY + timedelta(hours=4))
    assert world.sent[1:] == [(name, "the weekly report")]


def test_wait_survives_a_restart(world):
    job_id = limited(world, OK)
    code = "import json,sys,cron.jobs as j;r=[x for x in j.load_jobs() if x['id']==sys.argv[1]][0];print(json.dumps(r))"
    read = subprocess.run([sys.executable, "-c", code, job_id], cwd=ROOT, capture_output=True, text=True, check=True)
    assert json.loads(read.stdout.splitlines()[-1])[limit_rerun.FIELD] == world.row(job_id)[limit_rerun.FIELD]
    world.restart()
    world.tick(MONDAY + timedelta(hours=12))  # late, still before the deadline
    assert len(world.runs) == 2 and world.due(job_id) == NEXT_MONDAY


def test_platform_off_past_the_deadline(world, caplog):
    job_id = limited(world)
    world.tick(MONDAY + timedelta(days=2))
    assert len(world.runs) == 1 and world.due(job_id) == NEXT_MONDAY and not waits(world, job_id)
    assert any(r.levelname == "WARNING" and "extra run after a provider limit was missed" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("back_after", [timedelta(minutes=90), timedelta(hours=5)])  # a weekly start is caught up for two hours
def test_platform_off_past_the_next_regular_time(world, back_after):
    """From there the job is treated like one that never waited: one late start, with an extra run of its own."""
    job_id, plain = world.add(), world.add("plain")
    world.results.update(weekly=[LIMIT, LIMIT], plain=[OK, LIMIT])
    world.tick()
    assert waits(world, job_id) and not waits(world, plain)
    world.restart()
    world.tick(NEXT_MONDAY + back_after)
    assert sorted(name for name, at in world.runs if at > NEXT_MONDAY) == ["plain", "weekly"]
    assert world.due(job_id) == world.due(plain) == NEXT_MONDAY + back_after + timedelta(hours=6)
    assert world.row(job_id)[limit_rerun.FIELD] == world.row(plain)[limit_rerun.FIELD]


def test_restart_during_the_extra_run_starts_no_third_run(world):
    job_id = limited(world)
    world.now = MONDAY + timedelta(hours=4)
    assert [j["id"] for j in jobs.get_due_jobs()] == [job_id]
    assert jobs.claim_job_for_fire(job_id)  # claimed, then the platform stops
    world.restart()
    world.tick(MONDAY + timedelta(hours=8))
    assert len(world.runs) == 1 and world.due(job_id) == NEXT_MONDAY
    world.results["weekly"] = [LIMIT]
    world.reset = NEXT_MONDAY + timedelta(hours=2)
    world.tick(NEXT_MONDAY + timedelta(seconds=30))
    assert waits(world, job_id)  # the next regular run has an extra run of its own


@pytest.mark.parametrize("marker", [
    None, "", "text", 0, -1, [], {}, {"at": 5}, {"at": "soon", "deadline": "soon", "regular": "soon"},
    {"at": "2026-12-21T07:00:00+00:00", "deadline": "2026-12-21T06:00:00", "regular": "週\x00"}])
def test_a_damaged_marker_never_stops_the_scheduler(world, marker):
    job_id = world.add()
    world.edit_row(job_id, **{limit_rerun.FIELD: marker})
    world.results["weekly"] = [LIMIT, OK]
    world.tick()
    assert waits(world, job_id) and world.due(job_id) == MONDAY + timedelta(hours=6)
    world.tick(MONDAY + timedelta(hours=7))
    assert len(world.runs) == 2 and world.due(job_id) == NEXT_MONDAY and not waits(world, job_id)


def save_logins(*logins):
    from hermes_cli.auth import write_credential_pool

    write_credential_pool("anthropic", [
        {"id": f"login{n}", "label": f"login{n}", "auth_type": "api_key", "priority": n, "source": "manual",
         "access_token": f"sk-ant-api03-test{n}", "last_status": status, "last_status_at": MONDAY.timestamp(),
         "last_error_code": 429, "last_error_reset_at": (MONDAY + timedelta(hours=3)).timestamp(), "failure_reason": reason}
        for n, (status, reason) in enumerate(logins)])


@pytest.mark.parametrize("logins", [
    [("exhausted", "rate_limit")], [("exhausted", "upstream_rate_limit"), ("exhausted", "rate_limit")],
    [("exhausted", "rate_limit"), ("dead", "auth")],
])
def test_no_login_left_because_of_the_limit(world, logins):
    from hermes_cli.auth import AuthError

    save_logins(*logins)
    world.login_error = AuthError("No Anthropic credentials found")
    job_id = world.add(provider="anthropic", model="test-model")
    world.results["weekly"] = [OK]
    world.tick()
    assert not world.runs and world.due(job_id) == MONDAY + timedelta(hours=3, minutes=4, seconds=30 + 30)
    assert "usage limit was reached. It runs again one time on Monday 21 December, 10:05" in world.texts()[0]
    world.login_error = None
    world.tick(MONDAY + timedelta(hours=4))
    assert len(world.runs) == 1 and world.texts()[1] == "the weekly report"
    assert world.due(job_id) == NEXT_MONDAY and not waits(world, job_id)


def test_the_real_login_search_finds_none_while_all_wait_for_the_limit(world):
    """The error that ``note_no_login`` looks for is the one the real search raises for such saved logins."""
    from hermes_cli.auth import AuthError
    from hermes_cli.runtime_provider import resolve_runtime_provider

    save_logins(("exhausted", "rate_limit"))
    with pytest.raises(AuthError) as no_login:
        resolve_runtime_provider(requested="anthropic")
    job = {"id": "a"}
    limit_rerun.note_no_login(job, no_login.value, "anthropic")
    assert job[limit_rerun._SEEN] == {"reset": (MONDAY + timedelta(hours=3)).timestamp(), "only_read": True}


@pytest.mark.parametrize("logins", [
    [], [(None, None)], [("dead", "auth")], [("exhausted", "billing")], [("exhausted", None)], [("exhausted", "")],
    [("exhausted", "rate_limit"), (None, None)], [("exhausted", "rate_limit"), ("exhausted", "auth")], "cannot be read",
])
def test_a_missing_or_wrong_login_behaves_as_today(world, monkeypatch, logins):
    from hermes_cli.auth import AuthError

    if isinstance(logins, str):
        monkeypatch.setattr("agent.credential_pool.load_pool", MagicMock(side_effect=OSError(logins)))
    else:
        save_logins(*logins)
    world.login_error = AuthError("No Anthropic credentials found, rate limit 429")
    job_id = world.add(provider="anthropic", model="test-model")
    world.tick()
    assert not waits(world, job_id) and world.due(job_id) == NEXT_MONDAY
    assert len(world.sent) == 1 and "usage limit was reached" not in world.texts()[0]


def test_another_error_before_the_first_call_behaves_as_today(world):
    save_logins(("exhausted", "rate_limit"))
    world.login_error = OSError("no network")
    job_id = world.add(provider="anthropic", model="test-model")
    world.tick()
    assert not waits(world, job_id) and world.due(job_id) == NEXT_MONDAY
    assert "usage limit was reached" not in world.texts()[0]


def test_failed_delivery_of_a_finished_report_runs_nothing_again(world, monkeypatch):
    job_id = world.add()
    world.results["weekly"] = [OK]
    monkeypatch.setattr(scheduler, "_deliver_result", lambda *_a, **_kw: "the platform cut the message")
    world.tick()
    world.tick(MONDAY + timedelta(hours=7))
    assert len(world.runs) == 1 and world.due(job_id) == NEXT_MONDAY


@pytest.mark.parametrize("stopped", [False, True])
def test_what_the_run_saw_is_never_saved_or_handed_on(world, stopped):
    job_id = world.add()
    world.results["weekly"] = [LIMIT]
    if stopped:  # a shutdown of the platform in the middle of the run
        world.before_return = lambda: scheduler.mark_running_jobs_interrupted("shutdown")
    world.tick()
    assert waits(world, job_id) is not stopped
    readers = json.dumps([jobs.get_job(job_id), *jobs.list_jobs(include_disabled=True)])
    saved = [path.read_bytes() for path in get_hermes_home().rglob("*") if path.is_file()]
    assert saved and not any(limit_rerun._SEEN.encode() in content for content in saved)
    assert bool(world.handed) is not stopped  # a stopped run sends nothing, as today
    assert not any(limit_rerun._SEEN in text for text in (readers, *world.handed, *world.texts()))
    assert limit_rerun.FIELD not in readers


def test_marker_and_moved_start_are_saved_with_the_booking(world, monkeypatch):
    real, states = jobs.atomic_replace, []

    def seen(temp, target, *args, **kwargs):
        if Path(target).name == "jobs.json":
            states.extend((row.get("last_status"), row["next_run_at"], row.get(limit_rerun.FIELD))
                          for row in json.loads(Path(temp).read_text(encoding="utf-8"))["jobs"])
        return real(temp, target, *args, **kwargs)

    monkeypatch.setattr(jobs, "atomic_replace", seen)
    job_id = limited(world)
    booked = [state for state in states if state[0] == "error"]
    assert booked and all(marker and start == marker["at"] for _, start, marker in booked)
    assert not any(marker for status, _, marker in states if status != "error")
    assert booked[-1][1:] == (world.row(job_id)["next_run_at"], world.row(job_id)[limit_rerun.FIELD])


def test_a_write_that_fails_leaves_no_half_state(world, monkeypatch):
    real, broken = jobs.atomic_replace, []

    def full_disk(temp, target, *args, **kwargs):
        if limit_rerun.FIELD in Path(temp).read_text(encoding="utf-8"):
            broken.append(1)
            raise OSError("no space left on device")
        return real(temp, target, *args, **kwargs)

    monkeypatch.setattr(jobs, "atomic_replace", full_disk)
    job_id = limited(world, OK)
    assert broken and not waits(world, job_id) and world.due(job_id) == NEXT_MONDAY
    world.tick(MONDAY + timedelta(hours=4))
    assert len(world.runs) == 1


def test_booking_written_later_still_keeps_the_extra_run(world, monkeypatch):
    real, calls = jobs.save_jobs, []

    def busy_once(rows, *args, **kwargs):
        if any(limit_rerun.FIELD in row for row in rows) and not calls:
            calls.append(1)
            raise jobs._SaveDeferred("the job store is busy")
        return real(rows, *args, **kwargs)

    monkeypatch.setattr(jobs, "save_jobs", busy_once)
    job_id = limited(world, OK)
    assert calls and not waits(world, job_id)
    world.tick(MONDAY + timedelta(minutes=1))
    assert waits(world, job_id)
    world.tick(MONDAY + timedelta(hours=4))
    assert len(world.runs) == 2 and [t for _, t in world.sent].count("the weekly report") == 1
