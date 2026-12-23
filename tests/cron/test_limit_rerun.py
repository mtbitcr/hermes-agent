"""One extra run after a provider limit, through the real tick, claim, booking and job store.

Only the model call (``run_job``'s agent) and the platform send are stand-ins.
"""
import concurrent.futures
import json
import socket
import subprocess
import sys
import threading
import time
from contextlib import contextmanager, nullcontext
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pytest

import cron.jobs as jobs
import cron.scheduler as scheduler
from agent.codex_runtime import run_codex_app_server_turn
from agent.conversation_compression import _begin_compression_attempt
from agent.tool_executor import _safe_callback
from agent.transports.codex_app_server_session import TurnResult
from cron import executions, limit_rerun
from hermes_cli.plugins import get_plugin_manager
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
        self.starts = []  # each tool that starts while the agent answers: its id, name and arguments
        self.reset = self.before_return = self.login_error = None
        self.sync, self.agent, self.real_search = True, {}, False
        for module in (jobs, scheduler, executions, limit_rerun):
            monkeypatch.setattr(module, "_hermes_now", lambda: self.now)
        monkeypatch.setattr(time, "time", lambda: self.now.timestamp())
        monkeypatch.setattr(scheduler, "_deliver_result", self.deliver)
        # No platform login here. The rest of the check before the run, with its search for a login, is the real one.
        monkeypatch.setattr(scheduler, "_preflight_check_delivery", lambda *_a: None)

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
                "provider": kw["provider"], "base_url": kw["base_url"], "model": kw["model"], "_primary_runtime": {},
                "_fallback_chain": kw["fallback_model"] or [], "_tool_worker_threads": set(), **self.agent})

            def converse(*args, **kwargs):
                self.runs.append((name, self.now))
                self.prompts.append(repr((args, kwargs)))
                result = self.results[name].pop(0)
                for start in self.starts:
                    _safe_callback(made.tool_start_callback, "Tool start", *start)
                if self.before_return:
                    self.before_return()
                return result

            made.run_conversation.side_effect = converse
            return made

        runtime = {"api_key": "k", "base_url": "https://example.invalid", "provider": "anthropic", "api_mode": "x"}
        search = patch("hermes_cli.runtime_provider.resolve_runtime_provider", return_value=runtime, side_effect=self.login_error)
        with patch("run_agent.AIAgent", side_effect=agent), patch("hermes_state.SessionDB", return_value=MagicMock()), \
                nullcontext() if self.real_search else search:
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


def settings(**config):
    (get_hermes_home() / "config.yaml").write_text(json.dumps(config), encoding="utf-8")


def mixture(*references, aggregator="anthropic", **preset):
    """A mixture as the settings store it: its reference models and the model that puts their answers together."""
    return {"reference_models": [{"provider": name, "model": "m"} if isinstance(name, str) else name for name in references],
            "aggregator": {"provider": aggregator, "model": "m"}, **preset}


def waits(world, job_id):
    return limit_rerun.FIELD in world.row(job_id)


def switch(on):
    return lambda job_id: jobs.update_job(job_id, {"enabled": on})


def timetable(expr):
    return lambda job_id: jobs.update_job(job_id, {"schedule": expr})


def then(*changes):
    """One change of the owner after the other."""
    return lambda job_id: [change(job_id) for change in changes]


def next_run_gets_its_own(world, job_id):
    """The next regular run counts as a start by the timetable: when it meets a limit, it has an extra run of its own."""
    start, before = world.due(job_id), len(world.runs)
    world.results["weekly"], world.before_return, world.reset = [LIMIT, OK], None, start + timedelta(hours=2)
    world.tick(start + timedelta(seconds=30))
    assert waits(world, job_id) and world.due(job_id) == start + timedelta(hours=2, minutes=5)
    world.tick(start + timedelta(hours=3))
    assert len(world.runs) == before + 2 and world.texts()[-1] == "the weekly report" and not waits(world, job_id)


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


@pytest.mark.parametrize("start, again", [
    (("call_1", "web_search", {"query": "x"}), True), (("", "terminal", {"command": "x"}), False), ((None, "terminal", {}), False),
    (("", "tool_call", READ), True), (("", "tool_call", SEND), False), (("", "tool_call", {"calls": [READ, SEND]}), False),
    *((("", name, {}), False) for name in (None, "", "web_search\x00", "検索", ["web_search"])),
    *((("", "web_search", arguments), True) for arguments in (None, {}, "", "{}")),
    *((("", "web_search", arguments), False) for arguments in ("not json", "5", 5, ["x"])),
    *((("", "tool_call", arguments), False) for arguments in (None, {}, "", "not json", ["x"])),
])
def test_a_tool_that_started_counts_even_when_its_call_is_gone(world, start, again):
    """The conversation that comes back shows one search and nothing else."""
    world.starts = [start]
    job_id = world.add()
    world.results["weekly"] = [failed("rate_limit", "web_search")]
    world.tick()
    assert waits(world, job_id) is again
    assert ("already used a tool" in world.sent[0][1]) is not again


@pytest.mark.parametrize("error", [None, RuntimeError("no screen")])
def test_an_earlier_callback_still_hears_of_each_start_and_cannot_lose_the_note(world, error):
    earlier = MagicMock(side_effect=error)
    world.agent = {"tool_start_callback": earlier}
    world.starts = [("call_1", "web_search", {"query": "x"}), ("", "terminal", {"command": "x"})]
    job_id = world.add()
    world.results["weekly"] = [failed("rate_limit", "web_search")]
    world.tick()
    assert [call.args for call in earlier.call_args_list] == world.starts
    assert not waits(world, job_id) and "already used a tool" in world.sent[0][1]


@pytest.mark.parametrize("agent, answer", [
    ({"context_compressor": SimpleNamespace(compression_count=1)}, {}), ({"context_compressor": SimpleNamespace()}, {}),
    ({"context_compressor": None}, {}),
    # An outside program that answers for the model runs its own tools and reports none of them.
    ({"provider": "copilot-acp"}, {}), ({"base_url": "ACP://local"}, {}), ({"_primary_runtime": {"provider": "copilot-acp"}}, {}),
    ({"_fallback_chain": [{"provider": "other", "base_url": "acp+tcp://127.0.0.1:1"}]}, {}),
    ({"provider": "github-copilot-acp"}, {}), ({"_fallback_chain": [{"provider": " Copilot-ACP ", "model": "m"}]}, {}),
    ({"_primary_runtime": {"provider": "moa", "model": "mix"}}, {}),
    ({"_tool_worker_threads": {7}}, {}),  # the agent gave up on a call that is still under way
    *(({}, {"api_calls": count}) for count in (3, 1, 0, -1, None, "")),
    *(({}, {"messages": messages}) for messages in (None, [], ["text"], [{"tool_calls": [{}]}])),
])
def test_a_tool_call_that_cannot_be_seen_counts_as_a_change(world, agent, answer):
    settings(moa={"presets": {"mix": mixture("copilot-acp-agent")}})
    world.agent = agent
    job_id = world.add()
    world.results["weekly"] = [failed("rate_limit", "web_search", **answer)]
    world.tick()
    assert not waits(world, job_id) and "already used a tool" in world.sent[0][1]


def only_read(tried_compaction=False, without=None, **agent):
    """Whether a run with these routes, that met the limit after one search, counts as one that changed nothing."""
    job = {"id": "a"}
    agent = SimpleNamespace(**{
        "provider": "anthropic", "base_url": "https://example.invalid", "model": "m", "_primary_runtime": {}, "_fallback_chain": [],
        "context_compressor": SimpleNamespace(compression_count=0), "_credential_pool": SimpleNamespace(entries=lambda: []),
        "_started_tools": [], "_tool_worker_threads": set(), **agent})
    vars(agent).pop(without, None)
    if tried_compaction:  # and dropped, so the count is put back
        attempt = _begin_compression_attempt(agent, force=False, defer_notification=False)
        agent.context_compressor.compression_count += 1
        attempt.restore_compressor(agent.context_compressor)
    limit_rerun.note_result(job, agent, failed("rate_limit", "web_search"))
    return job[limit_rerun._SEEN]["only_read"]


def test_a_run_without_a_note_of_its_tools_is_not_certain():
    assert only_read() and not only_read(without="_started_tools") and not only_read(_started_tools=None)
    assert not only_read(without="_tool_worker_threads")


@pytest.mark.parametrize("agent", [SimpleNamespace(), SimpleNamespace(tool_start_callback=None)])
def test_a_start_that_nobody_else_listens_to_is_no_error(agent):
    limit_rerun.watch(agent)
    agent.tool_start_callback("call_1", "web_search", {"query": "x"})
    assert only_read(_started_tools=agent._started_tools)


# Each place from which another provider could have answered in a run: the agent's part and the mixtures in the settings.
MIX = {"provider": "moa", "model": "mix"}
ROUTES = {
    "own": lambda name: ({"provider": name}, {}),
    "first": lambda name: ({"_primary_runtime": {"provider": name, "model": "m"}}, {}),
    "fallback": lambda name: ({"_fallback_chain": [{"provider": "openrouter", "model": "m"}, {"provider": name, "model": "m"}]}, {}),
    "reference": lambda name: (MIX, {"presets": {"mix": mixture("openrouter", name)}}),
    "aggregator": lambda name: (MIX, {"presets": {"mix": mixture("openrouter", aggregator=name)}}),
    "aggregator-alone": lambda name: (MIX, {"presets": {"mix": mixture("openrouter", aggregator=name, enabled=False)}}),
    "first-is-a-mixture": lambda name: ({"_primary_runtime": MIX}, {"presets": {"mix": mixture(name)}}),
    "fallback-is-a-mixture": lambda name: ({"_fallback_chain": [{**MIX, "provider": " MoA"}]}, {"presets": {"mix": mixture(name)}}),
    "default-mixture": lambda name: ({**MIX, "model": "gone"}, {"default_preset": "mix", "presets": {
        "other": mixture("openrouter"), "mix": mixture(name)}}),
}


@pytest.fixture()
def outside_plugin(monkeypatch):
    """A plugin's provider that is an outside program; the provider list is put back afterwards."""
    import hermes_cli.auth  # noqa: F401  (takes its own copy of the real list when it is first loaded)
    import providers
    from providers.base import ProviderProfile

    providers.list_providers()
    for table in ("_REGISTRY", "_ALIASES"):
        monkeypatch.setattr(providers, table, dict(getattr(providers, table)))
    monkeypatch.setattr(providers, "_PROVIDER_LIST_CACHE", None)
    providers.register_provider(ProviderProfile(
        name="plugin-program", aliases=("plugin-other-name",), auth_type="external_process", base_url="stdio://local"))
    # Under the names of built-in providers, so that only the plugin's own address or kind tells.
    providers.register_provider(ProviderProfile(name="zai", base_url="acp://local"))
    providers.register_provider(ProviderProfile(name="deepseek", auth_type="external_process", base_url="stdio://local"))


@pytest.mark.parametrize("name", [
    "copilot-acp", "github-copilot-acp", "copilot-acp-agent", "Copilot-ACP", " copilot-acp ", "custom:copilot-acp",
    "mine", "custom:mine", " Mine ", "Older One", "custom:older-one", "日本", "custom:日本",
    "claude",  # the settings may use another provider's second name for their own
    "plugin-program", "Plugin-Other-Name", "zai", "deepseek",
])
@pytest.mark.parametrize("route", ROUTES)
def test_an_outside_program_is_found_under_each_name_and_on_each_route(world, outside_plugin, route, name):
    agent, moa = ROUTES[route](name)
    settings(moa=moa, providers={name: {"base_url": "ACP://copilot", "api_key": "k"} for name in ("mine", "日本", "claude")},
             custom_providers=[{"name": "Older One", "base_url": "Acp+Tcp://127.0.0.1:1", "api_key": "k"}])
    assert only_read(**agent) is False


def test_an_outside_program_stays_one_when_a_plugin_takes_over_its_name(world, outside_plugin):
    import providers
    from providers.base import ProviderProfile

    providers.register_provider(ProviderProfile(name="copilot-acp", base_url="https://example.invalid"))
    assert only_read(_fallback_chain=[{"provider": "copilot-acp", "model": "m"}]) is False  # a fallback asks the built-in list


def test_each_real_provider_counts_as_what_its_profile_says(world):
    from hermes_cli.auth import PROVIDER_REGISTRY
    from providers import list_providers

    kinds = {name: profile.auth_type for profile in list_providers() for name in (profile.name, *profile.aliases)}
    kinds.update((name, provider.auth_type) for name, provider in PROVIDER_REGISTRY.items())
    assert "external_process" in kinds.values()
    for name, kind in kinds.items():
        assert only_read(_fallback_chain=[{"provider": name, "model": "m"}]) is (kind != "external_process"), name


@pytest.mark.parametrize("name", [
    "good", "custom:good", "Older One", "custom:older-one", "日本", "openrouter", "Claude", " custom ", "OpenAI", "main"])
@pytest.mark.parametrize("route", ROUTES)
def test_an_ordinary_provider_keeps_the_extra_run_on_each_route(world, route, name):
    agent, moa = ROUTES[route](name)
    settings(moa=moa, model={"provider": "good", "default": "m"},
             providers={name: {"base_url": "https://example.invalid/v1", "api_key": "k"} for name in ("good", "日本")},
             custom_providers=[{"name": "Older One", "base_url": "https://acp.example.invalid/acp://", "api_key": "k"}])
    assert only_read(**agent) is True


@pytest.mark.parametrize("agent, config", [
    ({}, {"model": {"provider": "copilot-acp", "default": "m"}}),
    ({}, {"fallback_providers": [{"provider": "copilot-acp", "model": "m"}]}),  # added while the report ran
    ({}, {"providers": {"mine": {"base_url": "acp://copilot"}}}),
    ({}, {"moa": {"presets": {"mix": mixture("copilot-acp")}}}),
    (MIX, {"moa": {"default_preset": "other", "presets": {"mix": mixture("openrouter"), "other": mixture("copilot-acp")}}}),
    (MIX, {"moa": {"presets": {"mix": mixture("openrouter", {"provider": "copilot-acp", "model": "m", "enabled": False})}}}),
    (MIX, {"moa": {"presets": {"mix": mixture("copilot-acp", enabled=False)}}}),
    ({}, {"auxiliary": {"moa_reference": {"fallback_chain": [{"provider": "copilot-acp", "model": "m"}]}}}),
    (MIX, {"moa": {"presets": {"mix": mixture("openrouter")}},
           "auxiliary": {"vision": {"fallback_chain": [{"provider": "copilot-acp", "model": "m"}]}}}),
    ({}, {"auxiliary": {"compression": {"provider": "copilot-acp", "model": "m"}}}),  # no compaction was tried
])
def test_an_outside_program_that_the_run_cannot_reach_does_not_count(world, agent, config):
    settings(**config)
    assert only_read(**agent) is True


@pytest.mark.parametrize("place", ["moa_reference", "moa_aggregator", "the settings"])
@pytest.mark.parametrize("name, model, again", [
    ("github-copilot-acp", "m", False), ("custom:mine", "m", False), ("main", "m", False), ("openrouter", "m", True),
    # Inside the call of a member a mixture answers through its aggregator only.
    ("moa", "mix", True), ("moa", "outside aggregator", False), ("moa", "outside reference", True), ("moa", "gone", True),
])
def test_the_own_fallbacks_of_a_mixture_member_count_too(world, place, name, model, again):
    chain = [{"provider": name, "model": model}]
    settings(model={"provider": "copilot-acp", "default": "m"}, providers={"mine": {"base_url": "acp://copilot"}},
             moa={"presets": {"mix": mixture("openrouter"), "outside aggregator": mixture("openrouter", aggregator="copilot-acp"),
                              "outside reference": mixture("copilot-acp")}},
             **({"fallback_providers": chain} if place == "the settings" else {"auxiliary": {place: {"fallback_chain": chain}}}))
    assert only_read(**MIX) is again


def test_an_ordinary_mixture_among_the_fallbacks_keeps_the_extra_run(world):
    settings(moa={"presets": {"mix": mixture("openrouter")}}, fallback_providers=[MIX])
    assert only_read(_fallback_chain=[MIX]) is True


@pytest.mark.parametrize("config, again", [
    ({}, True), ({"auxiliary": {"compression": {"provider": " Auto"}}}, True), ({"auxiliary": {"compression": {"provider": None}}}, True),
    ({"auxiliary": {"compression": {"provider": "openrouter", "model": "m"}}}, True),
    ({"auxiliary": {"compression": {"provider": "github-copilot-acp", "model": "m"}}}, False),
    ({"auxiliary": {"compression": {"fallback_chain": [{"provider": "Copilot-ACP", "model": "m"}]}}}, False),
    ({"fallback_providers": [{"provider": "copilot-acp", "model": "m"}]}, False),
])
def test_a_compaction_that_was_tried_and_dropped_counts_by_who_wrote_its_summary(world, config, again):
    settings(**config)
    assert only_read(tried_compaction=True) is again


@pytest.mark.parametrize("agent, again", [
    ({"provider": ""}, True), ({"provider": None, "base_url": None}, True), ({"_primary_runtime": None}, True),
    ({"_fallback_chain": None}, True), ({"_fallback_chain": [{"provider": "openrouter"}]}, True),
    ({"_fallback_chain": [{"model": "m"}]}, True), ({"provider": "", "base_url": " ACP://copilot"}, False),
    # A name that is unknown now may have been known when the run started, so it is not certain.
    ({"_fallback_chain": [{"provider": "auto", "model": "m"}]}, False),  # whatever has a login at that moment
    ({"provider": "nobody"}, False), ({"_fallback_chain": [{"provider": "nobody", "model": "m"}]}, False),
    ({"_fallback_chain": [{"provider": "custom:nobody", "model": "m"}]}, False), ({"provider": "日本語"}, False),
    ({"provider": "copilot\0acp"}, False), ({"provider": 0}, True), ({"provider": -1}, False), ({"_fallback_chain": ["text"]}, False),
])
def test_a_missing_or_unknown_provider_name(world, agent, again):
    settings(model={"provider": "anthropic", "default": "m"})
    assert only_read(**agent) is again


@pytest.mark.parametrize("broken", ["moa: [", "moa: \0", "folder", "settings", "profiles"])
def test_settings_or_profiles_that_cannot_be_read_count_as_a_change(world, monkeypatch, broken):
    file = get_hermes_home() / "config.yaml"
    for text in ("", "{}"):
        file.write_text(text, encoding="utf-8")
        assert only_read() is True
    if broken.startswith("moa"):
        file.write_text(broken, encoding="utf-8")
    elif broken == "folder":
        file.unlink()
        file.mkdir()
    elif broken == "settings":
        monkeypatch.setattr("hermes_cli.config.load_config_readonly", MagicMock(side_effect=OSError("cannot be read")))
        monkeypatch.setattr("hermes_cli.config.load_config", MagicMock(side_effect=OSError("cannot be read")))
        monkeypatch.setattr("hermes_cli.runtime_provider.load_config", MagicMock(side_effect=OSError("cannot be read")))
    else:
        monkeypatch.setattr("providers.get_provider_profile", MagicMock(side_effect=OSError("cannot be read")))
    assert only_read() is False


@pytest.mark.parametrize("turn", [
    {"side_effect": RuntimeError("HTTP 429: rate limit")}, {"return_value": TurnResult(error="HTTP 429: rate limit")}])
def test_a_turn_handed_to_a_codex_program_gets_no_extra_run(world, turn):
    agent = MagicMock(compression_checkpoint_required=False, _interrupt_requested=False, _iters_since_skill=0,
                      _skill_nudge_interval=0, valid_tool_names=[], **{"_codex_session.run_turn": MagicMock(**turn)})
    result = run_codex_app_server_turn(agent, user_message="report", original_user_message="report",
                                       messages=[{"role": "user", "content": "report"}], effective_task_id="a")
    job_id = world.add()
    world.results["weekly"] = [result]
    world.tick()
    assert "429" in result["error"] and not waits(world, job_id) and world.due(job_id) == NEXT_MONDAY


@pytest.mark.parametrize("name, again", [("openrouter", True), ("custom:good", True), ("copilot-acp-agent", False), ("custom:mine", False)])
@pytest.mark.parametrize("place", ["fallback", "mixture"])
def test_a_report_with_a_fallback_or_a_mixture_runs_again_once_or_not_at_all(world, place, name, again):
    providers = {"good": {"base_url": "https://example.invalid/v1", "api_key": "k"}, "mine": {"base_url": "acp://copilot", "api_key": "k"}}
    if place == "fallback":
        settings(providers=providers, fallback_providers=[{"provider": name, "model": "m"}])
        job_id = limited(world, OK)
    else:
        settings(providers=providers, moa={"presets": {"mix": mixture("anthropic", name)}})
        world.real_search = True
        job_id = limited(world, OK, **MIX)
    assert waits(world, job_id) is again and len(world.runs) == 1
    for hour in (3, 4, 5):
        world.tick(MONDAY + timedelta(hours=hour))
    assert [start for _, start in world.runs] == [MONDAY] + [MONDAY + timedelta(hours=4)] * again
    assert world.texts()[1:] == ["the weekly report"] * again and world.due(job_id) == NEXT_MONDAY


@pytest.fixture()
def real_run(monkeypatch):
    """Let the real agent answer once with these tool calls and then meet the limit. Only the model and the tools are stand-ins."""
    from run_agent import AIAgent
    from tests.run_agent.test_run_agent import _make_tool_defs, _mock_response, _mock_tool_call

    class RateLimitError(Exception):
        status_code = 429

    network, used = MagicMock(side_effect=OSError("no network in a test")), MagicMock(return_value="done")
    monkeypatch.setattr(socket.socket, "connect", network)
    monkeypatch.setattr(socket, "getaddrinfo", network)
    monkeypatch.setattr("agent.model_metadata.fetch_model_metadata", lambda *_a, **_kw: {})
    monkeypatch.setattr("agent.retry_utils.jittered_backoff", lambda *_a, **_kw: 0.0)
    monkeypatch.setattr("model_tools.check_toolset_requirements", lambda *_a, **_kw: {})
    monkeypatch.setattr("model_tools.handle_function_call", used)
    monkeypatch.setattr("agent.process_bootstrap.OpenAI", MagicMock())

    def run(tools, empty_answer=False):
        monkeypatch.setattr("model_tools.get_tool_definitions", lambda *_a, **_kw: _make_tool_defs("tool_call", *(name for name, *_ in tools)))
        calls = []
        for name, call_id, *inner in tools:
            calls.append(_mock_tool_call("tool_call", json.dumps({"name": name, "arguments": inner[0]})) if inner else _mock_tool_call(name))
            calls[-1].id = call_id  # the helper fills in a missing one
        agent = AIAgent(api_key="test-key-1234567890", base_url="https://openrouter.ai/api/v1", model="test/model",
                        quiet_mode=True, skip_context_files=True, skip_memory=True)
        limit_rerun.watch(agent)
        agent.client = MagicMock()
        agent._cached_system_prompt, agent._use_prompt_caching, agent.tool_delay = "You are helpful.", False, 0
        agent.compression_enabled, agent.save_trajectories, agent._api_max_retries = False, False, 1
        agent.client.chat.completions.create.side_effect = [
            _mock_response(content="", finish_reason="tool_calls", tool_calls=calls),
            *([_mock_response(content="")] if empty_answer else []), *[RateLimitError("HTTP 429")] * 5]
        result = agent.run_conversation("report")
        assert result["failure_reason"] == "rate_limit" and not network.called
        job = {"id": "a"}
        limit_rerun.note_result(job, agent, result)
        return job[limit_rerun._SEEN]["only_read"], result["messages"], used

    return run


@pytest.mark.parametrize("tools, empty_answer, only_read", [
    ([("web_search", "call_1")], False, True), ([("send_message", "call_1")], False, False), ([("send_message", "call_1")], True, False),
    # A call without an id, or with one half of another call's id: its answer is not found, so the call is taken out.
    ([("skills_list", "call_1"), ("terminal", None)], False, False), ([("terminal", None), ("skills_list", "call_1")], False, False),
    ([("skills_list", "call_1|fc_2"), ("terminal", "fc_2")], False, False),
    ([("web_search", "call_1"), ("web_extract", None)], False, False),  # these two run at the same time
    ([("skills_list", "call_1"), ("web_search", "call_2")], False, True), ([("skills_list", "call_1"), ("web_search", None)], False, True),
    # Through the bridge, where the real name and its arguments are inside the arguments.
    ([("kanban_read", "call_1", {})], False, True), ([("skills_list", "call_1"), ("kanban_read", None, {})], False, True),
    ([("process_manage", "call_1", {"action": "kill"})], False, False),
    ([("skills_list", "call_1"), ("process_manage", None, {"action": "kill"})], False, False),
])
def test_the_real_agent_loop_hides_no_tool_call(real_run, tools, empty_answer, only_read):
    """The agent takes a call out of the conversation it gives back after an empty answer, or when it finds no answer to the call."""
    seen, messages, used = real_run(tools, empty_answer)
    ran = {call.args[0]: bool(call.kwargs["tool_call_id"]) for call in used.call_args_list}
    assert ran == {name: bool(call_id) for name, call_id, *_ in tools}  # each tool ran, and without an id where none was sent
    assert any(message.get("tool_calls") for message in messages) is not empty_answer
    assert seen is only_read


def test_a_call_that_the_agent_gave_up_on_can_still_start_so_nothing_is_certain(monkeypatch, real_run):
    """A plugin holds the call for longer than the agent waits. Without an id the call is gone from the conversation too."""
    released, ran_late = threading.Event(), threading.Event()
    settings(timeouts={"tools": {"sequential_call": 2}})

    def slow_plugin(tool_name, args, next_call, **_kw):
        if tool_name != "terminal":
            return next_call(args)
        released.wait(60)
        answer = next_call(args)
        ran_late.set()
        return answer

    monkeypatch.setitem(get_plugin_manager()._middleware, "tool_execution", [slow_plugin])
    only_read, _, used = real_run([("skills_list", "call_1"), ("terminal", None)])
    ran_before = [call.args[0] for call in used.call_args_list]
    released.set()
    assert ran_late.wait(30) and [call.args[0] for call in used.call_args_list] == [*ran_before, "terminal"] == ["skills_list", "terminal"]
    assert not only_read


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


@pytest.mark.parametrize("pause, resume", [
    (jobs.pause_job, jobs.resume_job), (switch(False), jobs.resume_job), (switch(False), switch(True))])
@pytest.mark.parametrize("back_after", [1, 4])  # hours: before and after the time of the extra run
def test_pause_ends_the_wait(world, pause, resume, back_after):
    job_id = limited(world)
    assert waits(world, job_id)
    pause(job_id)
    assert world.due(job_id) == NEXT_MONDAY and not waits(world, job_id)
    world.tick(MONDAY + timedelta(hours=back_after))
    resume(job_id)
    assert world.due(job_id) == NEXT_MONDAY
    for hour in (4, 5):
        world.tick(MONDAY + timedelta(hours=hour))
    assert len(world.runs) == 1 and world.due(job_id) == NEXT_MONDAY and not waits(world, job_id)
    next_run_gets_its_own(world, job_id)


def test_a_report_switched_off_and_on_does_not_run_early(world):
    job_id = limited(world, OK)
    then(switch(False), switch(True))(job_id)
    world.tick(MONDAY + timedelta(hours=4))
    assert len(world.runs) == 1


@pytest.mark.parametrize("change, start", [
    ({"enabled": False, "next_run_at": "2026-12-24T07:00:00+00:00"}, datetime(2026, 12, 24, 7, tzinfo=timezone.utc)),
    ({"enabled": False, "schedule": "0 9 * * 3"}, datetime(2026, 12, 23, 9, tzinfo=timezone.utc)),
])
def test_an_edit_that_ends_the_wait_keeps_the_start_it_sets(world, change, start):
    job_id = limited(world)
    jobs.update_job(job_id, change)
    assert world.due(job_id) == start and not waits(world, job_id)


@pytest.mark.parametrize("schedule", ["5 10 * * *", "2026-12-21T10:05:00+00:00"])
def test_a_new_timetable_may_start_exactly_when_the_extra_run_would_have(world, schedule):
    world.reset = datetime(2026, 12, 21, 10, tzinfo=timezone.utc)
    job_id = limited(world, OK)
    extra = world.row(job_id)["next_run_at"]
    timetable(schedule)(job_id)
    assert world.row(job_id)["next_run_at"] == extra and not waits(world, job_id)
    world.tick(MONDAY + timedelta(hours=3, minutes=5))
    assert len(world.runs) == 2 and world.texts()[-1] == "the weekly report"


@pytest.mark.parametrize("regular", [{}, *({"regular": value} for value in (
    None, "", 0, -1, [], "soon", "週\x00", "2026-12-28T07:00:00"))])  # the last one has no time zone
def test_a_damaged_regular_time_is_never_made_the_next_start(world, regular):
    job_id = world.add()
    extra = (MONDAY + timedelta(hours=3)).isoformat()
    world.edit_row(job_id, next_run_at=extra, **{jobs._SCHEDULE_STAMP: None, limit_rerun.FIELD: {
        "at": extra, "deadline": (MONDAY + timedelta(days=1)).isoformat(), **regular}})
    switch(False)(job_id)
    assert world.row(job_id)["next_run_at"] == extra and not waits(world, job_id)


@pytest.mark.parametrize("stamp", [{}, *({jobs._SCHEDULE_STAMP: value} for value in (
    None, "", 0, -1, [], "soon", "週\x00"))])
def test_a_damaged_stamp_does_not_keep_the_extra_time(world, stamp):
    job_id = limited(world)
    row = world.row(job_id)
    row.pop(jobs._SCHEDULE_STAMP)
    jobs.save_jobs([{**row, **stamp}])
    switch(False)(job_id)
    row = world.row(job_id)
    assert world.due(job_id) == NEXT_MONDAY and row[jobs._SCHEDULE_STAMP] == row["next_run_at"] and not waits(world, job_id)


@pytest.mark.parametrize("during_the_run", [False, True])
def test_a_pause_that_cannot_be_saved_changes_nothing(world, during_the_run):
    job_id = world.add()
    world.results["weekly"], world.reset = [LIMIT, OK], MONDAY + timedelta(hours=3)

    def pause():
        with patch.object(jobs, "atomic_replace", side_effect=OSError("no space left on device")) as full_disk, \
                pytest.raises(OSError):
            jobs.pause_job(job_id)
        assert full_disk.called

    world.before_return = pause if during_the_run else None
    world.tick()
    world.before_return = None
    if not during_the_run:
        pause()
    assert waits(world, job_id) and world.due(job_id) == MONDAY + timedelta(hours=3, minutes=5)
    world.tick(MONDAY + timedelta(hours=4))
    assert len(world.runs) == 2 and world.texts()[1] == "the weekly report"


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
    # Each of these leaves the job as it was before the run.
    (then(jobs.pause_job, jobs.resume_job), 1), (then(switch(False), switch(True)), 1),
    (then(timetable("0 9 * * 3"), timetable("0 7 * * 1")), 1),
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
    if messages:
        if not jobs.is_job_runnable(world.row(job_id)):
            jobs.resume_job(job_id)
        next_run_gets_its_own(world, job_id)


@pytest.mark.parametrize("later", [
    jobs.resume_job, jobs.trigger_job, lambda i: jobs.update_job(i, {"prompt": "a better report"}), timetable("0 7 * * 1")])
@pytest.mark.parametrize("paused_before", [True, False])
def test_only_a_pause_or_a_new_timetable_refuses_the_extra_run(world, later, paused_before):
    """A later change of another kind does not take the refusal back, and alone it refuses nothing."""
    job_id = world.add()
    world.results["weekly"], world.reset = [LIMIT], MONDAY + timedelta(hours=3)
    change = then(jobs.pause_job, jobs.resume_job, later) if paused_before else later
    world.before_return = lambda: change(job_id)
    world.tick()
    assert ("because it was paused or deleted" in world.texts()[0]) is paused_before
    assert waits(world, job_id) is not paused_before


def test_a_pause_while_the_message_goes_out_wins_too(world, monkeypatch):
    job_id = world.add()

    def deliver(*args, **kwargs):
        then(jobs.pause_job, jobs.resume_job)(job_id)
        world.deliver(*args, **kwargs)

    monkeypatch.setattr(scheduler, "_deliver_result", deliver)
    world.results["weekly"] = [LIMIT]
    world.tick()
    assert len(world.sent) == 1 and world.due(job_id) == NEXT_MONDAY and not waits(world, job_id)


def test_a_change_during_the_extra_run_starts_no_third_run(world):
    job_id = limited(world, LIMIT)
    world.before_return = lambda: then(jobs.pause_job, jobs.resume_job)(job_id)
    for hour in (4, 8, 30):
        world.tick(MONDAY + timedelta(hours=hour))
    assert len(world.runs) == 2 and world.due(job_id) == NEXT_MONDAY and not waits(world, job_id)
    next_run_gets_its_own(world, job_id)


def test_a_refusal_ends_with_its_own_run(world):
    job_id = world.add()
    assert [j["id"] for j in jobs.get_due_jobs()] == [job_id]
    assert jobs.claim_job_for_fire(job_id)
    then(jobs.pause_job, jobs.resume_job)(job_id)
    world.restart()  # the platform stops in the middle of that run, so nothing books it
    next_run_gets_its_own(world, job_id)


@pytest.mark.parametrize("owner", ["機械\x00:1", "-1", "0"])
def test_a_refusal_names_the_claim_of_its_run(world, owner):
    job_id = world.add()
    world.edit_row(job_id, fire_claim={"at": MONDAY.isoformat(), "by": owner})
    then(jobs.pause_job, jobs.resume_job)(job_id)
    for run, again in ((owner, False), ("another run", True)):
        row = world.row(job_id)
        limit_rerun.arm(row, planned(row, owner=run), jobs._SCHEDULE_STAMP)
        assert (limit_rerun.FIELD in row) is again and (row["next_run_at"] == planned(row)["at"]) is again


@pytest.mark.parametrize("claim", [None, "text", 0, -1, [], {}, {"by": None}, {"by": ""}])
def test_a_pause_without_a_run_leaves_no_refusal(world, claim):
    job_id = world.add()
    world.edit_row(job_id, fire_claim=claim)
    then(jobs.pause_job, jobs.resume_job)(job_id)
    assert not waits(world, job_id) and world.due(job_id) == NEXT_MONDAY


def planned(row, **more):
    """What a failed run hands to its booking; the reviewed version did so without an owner."""
    return {"at": (MONDAY + timedelta(hours=3)).isoformat(), "deadline": (MONDAY + timedelta(days=1)).isoformat(),
            "regular": NEXT_MONDAY.isoformat(), "schedule": row["schedule"], **more}


@pytest.mark.parametrize("handed_over", [{}, {"owner": None}])
@pytest.mark.parametrize("note", [{}, *({limit_rerun.FIELD: value} for value in (
    None, {}, {"refused": None}, {"refused": ""}, {"refused": 0}, {"refused": "another run"}))])
def test_a_run_without_a_claim_matches_no_refusal(world, handed_over, note):
    job_id = world.add()
    world.edit_row(job_id, next_run_at=NEXT_MONDAY.isoformat(), **note)
    row = world.row(job_id)
    limit_rerun.arm(row, planned(row, **handed_over), jobs._SCHEDULE_STAMP)
    assert row["next_run_at"] == planned(row)["at"]
    assert row[limit_rerun.FIELD] == {key: planned(row)[key] for key in ("at", "deadline", "regular")}


def test_a_run_that_does_not_know_its_claim_still_gets_its_extra_run(world, monkeypatch):
    real = limit_rerun.decide
    monkeypatch.setattr(limit_rerun, "decide", lambda job: real({k: v for k, v in job.items() if k != "fire_claim"}))
    assert waits(world, limited(world))


def test_a_refusal_alone_has_no_other_effect(world):
    job_id = world.add()
    world.edit_row(job_id, next_run_at=None, **{limit_rerun.FIELD: {"refused": "another run"}})
    row = world.row(job_id)
    assert limit_rerun.missed(row, MONDAY) is None and not limit_rerun.is_extra_run(row)
    assert limit_rerun.FIELD not in json.dumps([jobs.get_job(job_id), *jobs.list_jobs(include_disabled=True)])
    timetable("0 7 * * 1")(job_id)  # an edit form sends the unchanged timetable: the job gets the start it did not have
    assert world.row(job_id)["next_run_at"] == NEXT_MONDAY.isoformat()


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


@pytest.mark.parametrize("no_login_left", [False, True])
def test_two_reports_wait_for_the_same_limit(world, no_login_left):
    """Both meet the limit themselves, or the second starts later and finds no login, because the first one used it up."""
    login = {"provider": "anthropic", "model": "test-model"} if no_login_left else {}
    first = world.add("weekly", **login)
    second = world.add("other", "1 7 * * 1" if no_login_left else "0 7 * * 1", **login)
    world.results.update(weekly=[LIMIT, OK], other=[OK] if no_login_left else [LIMIT, OK])
    world.reset = MONDAY + timedelta(hours=3)
    if no_login_left:
        world.real_search = True
        save_logins((None, None))
        world.before_return = lambda: save_logins(("exhausted", "rate_limit"))
    world.tick()
    world.before_return = None
    world.tick(MONDAY + timedelta(minutes=1))
    assert waits(world, first) and waits(world, second)
    assert sum("It runs again one time on Monday 21 December, 10:05" in text for text in world.texts()) == 2
    world.tick(MONDAY + timedelta(hours=4))
    world.tick(MONDAY + timedelta(hours=5))
    assert sorted(name for name, _ in world.runs) == ["other"] * (1 if no_login_left else 2) + ["weekly", "weekly"]
    assert sorted(n for n, text in world.sent if text == "the weekly report") == ["other", "weekly"]
    assert len(world.sent) == 4 and not waits(world, first) and not waits(world, second)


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
    {"refused": None}, {"refused": -1}, {"refused": ["text"]}, {"refused": "週\x00"},
    {"at": "2026-12-21T07:00:00+00:00", "deadline": "2026-12-21T06:00:00", "regular": "週\x00"}])
def test_a_damaged_marker_never_stops_the_scheduler(world, marker):
    job_id = world.add()
    world.edit_row(job_id, **{limit_rerun.FIELD: marker})
    world.results["weekly"] = [LIMIT, OK]
    world.tick()
    assert waits(world, job_id) and world.due(job_id) == MONDAY + timedelta(hours=6)
    world.tick(MONDAY + timedelta(hours=7))
    assert len(world.runs) == 2 and world.due(job_id) == NEXT_MONDAY and not waits(world, job_id)


def save_logins(*logins, reset=MONDAY + timedelta(hours=3), provider="anthropic"):
    from hermes_cli.auth import write_credential_pool

    write_credential_pool(provider, [
        {"id": f"login{n}", "label": f"login{n}", "auth_type": "api_key", "priority": n, "source": "manual",
         "access_token": f"sk-ant-api03-test{n}", "last_status": status, "last_status_at": MONDAY.timestamp(),
         "last_error_code": 429, "last_error_reset_at": reset.timestamp(), "failure_reason": reason}
        for n, (status, reason) in enumerate(logins)])


@pytest.mark.parametrize("logins", [
    [("exhausted", "rate_limit")], [("exhausted", "upstream_rate_limit"), ("exhausted", "rate_limit")],
    [("exhausted", "rate_limit"), ("dead", "auth")],
])
@pytest.mark.parametrize("real_search", [False, True])
@pytest.mark.parametrize("provider", ["anthropic", "claude", "claude-code", " Claude-Code "])
def test_no_login_left_because_of_the_limit(world, logins, real_search, provider):
    from hermes_cli.auth import AuthError

    save_logins(*logins)
    world.login_error, world.real_search = AuthError("No Anthropic credentials found"), real_search
    job_id = world.add(provider=provider, model="test-model")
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


@pytest.mark.parametrize("name, provider", [
    ("codex", "openai-codex"), ("nous-portal", "nous"), ("grok-oauth", "xai-oauth"), ("qwen-portal", "qwen-oauth"),
    ("minimax-portal", "minimax-oauth"), (" Nous-Portal ", "nous"), ("claude", "anthropic"),
])
def test_the_saved_logins_are_found_under_the_other_names_too(world, name, provider):
    from hermes_cli.auth import AuthError, resolve_provider

    assert resolve_provider(name) == provider
    save_logins(("exhausted", "rate_limit"), provider=provider)
    job, error = world.row(world.add()), AuthError("no login")
    assert limit_rerun.login_only_waits(job, error, name) is True
    limit_rerun.note_no_login(job, error, name)
    assert job[limit_rerun._SEEN] == {"reset": (MONDAY + timedelta(hours=3)).timestamp(), "only_read": True}


@pytest.mark.parametrize("name", ["claud", "custom:claude", "nobody", "日本語", "claude\0", "-1", "0"])
def test_a_wrong_provider_name_is_not_taken_for_a_limit(world, name):
    from hermes_cli.auth import AuthError

    save_logins(("exhausted", "rate_limit"))
    save_logins(("exhausted", "rate_limit"), provider=name)  # left from a provider that is no longer in the settings
    job, error = world.row(world.add()), AuthError("Unknown provider")
    assert limit_rerun.login_only_waits(job, error, name) is False
    limit_rerun.note_no_login(job, error, name)
    assert limit_rerun._SEEN not in job


@pytest.mark.parametrize("provider", ["anthropic", "claude", "claude-code", " Claude "])
@pytest.mark.parametrize("place", ["model.provider", "cron.model_provider", "environment", "active sign-in"])
def test_the_provider_from_the_configuration_gets_the_same_extra_run(world, monkeypatch, place, provider):
    from hermes_cli.auth import mark_provider_active_if_unset, resolve_provider

    if place == "environment":
        monkeypatch.setenv("HERMES_INFERENCE_PROVIDER", provider)
    if place == "active sign-in":  # no provider in the settings at all: `hermes auth add` leaves this
        mark_provider_active_if_unset(resolve_provider(provider))
    settings(model={"default": "test-model", **({"provider": provider} if place == "model.provider" else {})},
             cron={"model_provider": provider} if place == "cron.model_provider" else {})
    save_logins(("exhausted", "rate_limit"))
    world.real_search = True
    job_id = world.add()
    world.results["weekly"] = [OK]
    world.tick()
    assert not world.runs and waits(world, job_id) and world.due(job_id) == MONDAY + timedelta(hours=3, minutes=5)
    world.tick(MONDAY + timedelta(hours=4))
    assert len(world.runs) == 1 and world.texts()[1:] == ["the weekly report"]


def test_an_extra_run_that_finds_no_login_is_the_last_one(world):
    save_logins((None, None))
    world.real_search = True
    job_id = limited(world, provider="anthropic", model="test-model")
    assert waits(world, job_id)
    save_logins(("exhausted", "rate_limit"), reset=MONDAY + timedelta(hours=9))
    for hour in (4, 10, 20, 40):
        world.tick(MONDAY + timedelta(hours=hour))
    assert len(world.runs) == 1 and world.texts()[1:] == [
        "⚠️ 'weekly' did not finish: the second try also reached the AI provider's usage limit. There is no further try. "
        "The next regular run is on Monday 28 December, 07:00."]
    assert world.due(job_id) == NEXT_MONDAY and not waits(world, job_id)


def test_a_job_that_starts_often_is_blocked_and_reported_once(world):
    """No second try fits before its next regular start, so a long limit must not bring one message for each start."""
    save_logins(("exhausted", "rate_limit"))
    world.real_search = True
    job_id = world.add(schedule="*/10 * * * *", provider="anthropic", model="test-model")
    for start in range(3):
        world.tick(MONDAY + timedelta(minutes=10 * start))
        assert world.row(job_id)["last_status"] == "blocked_config" and not waits(world, job_id)
    assert len(world.sent) == 1 and "blocked by configuration validation" in world.texts()[0]
    world.results["weekly"] = [OK]
    world.tick(MONDAY + timedelta(hours=3, minutes=10))
    assert world.texts()[1:] == ["the weekly report"]


@pytest.mark.parametrize("before_the_next_start, blocked", [(3601, False), (3600, True), (1, True)])
def test_the_check_before_the_run_steps_aside_only_where_a_second_try_could_fit(world, before_the_next_start, blocked):
    save_logins(("exhausted", "rate_limit"), reset=NEXT_MONDAY + timedelta(hours=3))
    world.real_search = True
    job_id = world.add(provider="anthropic", model="test-model")
    world.now = NEXT_MONDAY - timedelta(seconds=before_the_next_start)
    world.run_now(job_id)
    assert (world.row(job_id)["last_status"] == "blocked_config") is blocked
    assert ("usage limit was reached" in world.texts()[0]) is not blocked


def test_the_check_before_the_run_steps_aside_for_a_job_without_a_next_start(world):
    save_logins(("exhausted", "rate_limit"))
    world.real_search = True
    job_id = world.add(schedule="2026-12-21T07:00:00+00:00", provider="anthropic", model="test-model")
    world.tick()
    assert world.row(job_id)["last_status"] == "error" and not waits(world, job_id)
    assert "usage limit was reached. It is not tried again, because it does not come back at a fixed clock time." in world.texts()[0]


@pytest.mark.parametrize("schedule, blocked", [
    ({"kind": "cron", "expr": "0 7 * * 1"}, False), ({"kind": "interval", "minutes": 10080}, False),
    (None, False), ({}, False), ("text", False), ({"kind": "cron", "expr": ""}, False),  # no next start at all
    *(({"kind": "interval", "minutes": minutes}, True) for minutes in (60, 0, -1, "", 10 ** 12)),
    ({"kind": "cron", "expr": "週\x00"}, True),
])
def test_the_check_before_the_run_only_asks(world, schedule, blocked):
    save_logins(("exhausted", "rate_limit"))
    job = {"id": "a", "provider": "anthropic", "schedule": schedule}
    assert (scheduler._preflight_check_provider_key(job, {}) is not None) is blocked
    assert job == {"id": "a", "provider": "anthropic", "schedule": schedule}


@pytest.mark.parametrize("logins", [
    [], [(None, None)], [("dead", "auth")], [("exhausted", "billing")], [("exhausted", None)], [("exhausted", "")],
    [("exhausted", "rate_limit"), (None, None)], [("exhausted", "rate_limit"), ("exhausted", "auth")], "cannot be read",
])
@pytest.mark.parametrize("provider", ["anthropic", "claude"])
def test_a_missing_or_wrong_login_behaves_as_today(world, monkeypatch, logins, provider):
    from hermes_cli.auth import AuthError

    if isinstance(logins, str):
        monkeypatch.setattr("agent.credential_pool.load_pool", MagicMock(side_effect=OSError(logins)))
    else:
        save_logins(*logins)
    world.login_error = AuthError("No Anthropic credentials found, rate limit 429")
    job_id = world.add(provider=provider, model="test-model")
    world.tick()
    assert not waits(world, job_id) and world.due(job_id) == NEXT_MONDAY
    assert len(world.sent) == 1 and "usage limit was reached" not in world.texts()[0]
    for start in (MONDAY, NEXT_MONDAY):  # the second blocked start stays silent
        world.tick(start)
        assert not world.runs and world.row(job_id)["last_status"] == "blocked_config"
        assert world.texts() == [
            "⛔ Cron 'weekly' blocked by configuration validation (no LLM call was made): provider credential missing: No "
            "Anthropic credentials found, rate limit 429. Set the provider API key in .env (or `hermes setup`), or pin a "
            f"working provider via `hermes cron edit {job_id} --provider <p>`. This alert is sent once; the job stays blocked "
            "until the configuration is fixed."]
    assert world.due(job_id) == NEXT_MONDAY + timedelta(days=7)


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


def test_a_pause_before_the_later_booking_wins_too(world, monkeypatch):
    real, calls = jobs.save_jobs, []

    def busy_once(rows, *args, **kwargs):
        if any(row.get("last_status") for row in rows) and not calls:
            calls.append(1)
            raise jobs._SaveDeferred("the job store is busy")
        return real(rows, *args, **kwargs)

    monkeypatch.setattr(jobs, "save_jobs", busy_once)
    job_id = limited(world)
    assert calls and world.row(job_id).get("last_status") is None
    then(jobs.pause_job, jobs.resume_job)(job_id)
    world.tick(MONDAY + timedelta(minutes=1))
    assert world.row(job_id)["last_status"] == "error" and not waits(world, job_id)
    world.tick(MONDAY + timedelta(hours=4))
    assert len(world.runs) == 1 and world.due(job_id) == NEXT_MONDAY
