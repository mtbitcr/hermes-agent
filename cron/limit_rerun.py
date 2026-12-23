"""One extra run for a scheduled report that ended only because of the AI provider's limit.

The extra run is not a queue: it is the job's own ``next_run_at``, moved forward once, plus one marker
(``limit_rerun``) in the same saved row, so it survives a restart and every existing guard of a due
run (claim, pause, removal, catch-up) also guards it. Only a clock-time schedule without a repeat
limit gets one: there the next regular time never depends on when the last run ended.
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime
from typing import Any, Dict, Optional

from hermes_time import now as _hermes_now

logger = logging.getLogger(__name__)

FIELD = "limit_rerun"  # in the saved row: the waiting extra run {"at", "deadline", "regular"}, or {_REFUSED}
_REFUSED = "refused"  # the claim whose run may not plan an extra run
_SEEN = "_provider_limit"  # what run_job saw, on the run's own copy of the job; ``decide`` takes it off again
_REASONS = frozenset({"rate_limit", "upstream_rate_limit"})
# Real seconds, so a change of the clocks during the wait moves nothing.
_MAX_WAIT = 24 * 3600
_UNKNOWN_WAIT = 6 * 3600  # no end time given: longer than the common five-hour window
_AFTER_RESET = 5 * 60
_BEFORE_REGULAR = 3600  # an extra run still going would make the regular one be skipped
# Tools that only read, whatever their arguments, each checked at its definition. Left out on purpose,
# although they look like reads: the browser console runs code, the board list moves ready tasks, a page
# fetch can carry a message in its address, a skill can run shell text when it is opened, and file
# reading and searching can install or start a helper program.
_READ_TOOLS = frozenset({
    "web_search", "session_search", "skills_list", "tool_search", "tool_describe", "project_steward_snapshot",
    "kanban_show", "kanban_read", "kanban_attachments", "kanban_status_report", "kanban_receipts_summary",
})


def _read_rounds(messages: Any) -> Optional[int]:
    """How many answers called tools, or None when one of the calls is not a known read."""
    from tools.tool_search_catalog import TOOL_CALL_NAME
    from tools.tool_search_validation import normalize_tool_call_entries

    rounds = 0
    for message in messages:
        calls = message.get("tool_calls") or ()
        rounds += bool(calls)
        for call in calls:
            name, args = call["function"]["name"], call["function"].get("arguments") or "{}"
            args, names = json.loads(args) if isinstance(args, str) else args, [name]
            if name == TOOL_CALL_NAME:  # one bad entry empties the whole list
                names = [entry["name"] for entry in normalize_tool_call_entries(args)[0]]
            if not isinstance(args, dict) or not names or not _READ_TOOLS.issuperset(names):
                return None
    return rounds


def _call_fallbacks(task: str, config: Dict[str, Any]) -> list:
    """The fallbacks of a model call that does not go through the run's own client: those of its task, and the
    main ones as they are in the settings now."""
    from agent.auxiliary_client import _get_auxiliary_task_config
    from hermes_cli.fallback_config import get_fallback_chain

    return [*get_fallback_chain(config), *(_get_auxiliary_task_config(task).get("fallback_chain") or ())]


def _asked(route: Dict[str, Any], config: Dict[str, Any]) -> list:
    """The routes that can answer for this one: itself, or for a mixture its members and, because each member
    is called on its own, the fallbacks of that call. An unknown mixture means the default one, as in the run."""
    from agent.auxiliary_client import _normalize_aux_provider
    from hermes_cli.moa_config import normalize_moa_config

    if _normalize_aux_provider(str(route.get("provider") or "")) != "moa":
        return [route]
    moa = normalize_moa_config(config.get("moa"))
    mixture = moa["presets"].get(route.get("model")) or moa["presets"][moa["default_preset"]]
    references = [slot for slot in mixture["reference_models"] if mixture["enabled"] and slot.get("enabled", True)]
    tasks = ["moa_aggregator", "moa_reference"] if references else ["moa_aggregator"]
    return [mixture["aggregator"], *references, *(entry for task in tasks for entry in _call_fallbacks(task, config))]


def _outside_program(route: Dict[str, Any]) -> bool:
    """Whether the provider of a route is an outside program, by everything that its name leads to: the login
    search, a fallback and the run's own client each look it up in another way. A name that nothing knows
    raises: it may have been in the settings when the run started."""
    from agent.auxiliary_client import _AUX_DIRECT_API_BASE_URLS, _normalize_aux_provider, _resolve_moa_aggregator
    from hermes_cli.auth import resolve_provider
    from hermes_cli.runtime_provider_backends import _is_external_process_provider
    from hermes_cli.runtime_provider_custom import _get_named_custom_provider
    from providers import get_provider_profile

    name = str(route.get("provider") or "").strip().lower()
    if name and _normalize_aux_provider(name) == "moa":  # the fallback of a member: only its aggregator is asked
        name = str(_resolve_moa_aggregator(route.get("model"))[0] or "").strip().lower()
    names = {name, _normalize_aux_provider(name)} if name else set()
    if "auto" in names:  # whatever has a login at that moment
        return True
    found = [entry for entry in map(_get_named_custom_provider, names) if entry]
    if names and not found and name not in _AUX_DIRECT_API_BASE_URLS:
        names.add(resolve_provider(_normalize_aux_provider(name)))
    profiles = [profile for profile in map(get_provider_profile, names) if profile]
    addresses = [route.get("base_url"), *(entry.get("base_url") for entry in found),
                 *(profile.base_url for profile in profiles)]
    return (any(map(_is_external_process_provider, names))
            or any(profile.auth_type == "external_process" for profile in profiles)
            or any(str(address or "").strip().lower().startswith(("acp://", "acp+tcp://")) for address in addresses))


def watch(agent: Any) -> None:
    """Note every tool of this run when it starts: a repair of the conversation can take its call out again."""
    earlier, started = getattr(agent, "tool_start_callback", None), []

    def start(call_id: str, name: str, args: Any) -> None:
        started.append({"tool_calls": [{"function": {"name": name, "arguments": args}}]})
        if earlier:
            earlier(call_id, name, args)

    agent._started_tools, agent.tool_start_callback = started, start


def _only_read(agent: Any, result: Dict[str, Any]) -> bool:
    """Whether the run surely used nothing but known read tools. Some calls never reach the messages (an
    outside program answers for the model) or leave them again (a shortened or repaired conversation)."""
    try:
        from agent.auxiliary_client import _get_auxiliary_task_config, _normalize_aux_provider
        from hermes_cli.config import get_active_config_parse_failure, load_config

        config = load_config()
        routes = [{part: getattr(agent, part, None) for part in ("provider", "base_url", "model")},
                  getattr(agent, "_primary_runtime", None) or {}, *(getattr(agent, "_fallback_chain", None) or ())]
        asked = [part for route in routes for part in _asked(route, config)]
        if getattr(agent, "_last_compression_attempt_recorded", False):  # one that was dropped is not in the count
            asked += _call_fallbacks("compression", config)
            summary = _get_auxiliary_task_config("compression")
            if _normalize_aux_provider(summary.get("provider")) != "auto":  # that is the run's own provider
                asked.append(summary)
        # A settings file that is broken is read as the defaults, so it does not raise.
        if any(map(_outside_program, asked)) or get_active_config_parse_failure():
            return False
        # A call without an id leaves the messages again, and one that the agent gave up on can still start.
        if agent._tool_worker_threads or _read_rounds(agent._started_tools) is None:
            return False
        rounds = _read_rounds(result["messages"])
        # Every answer before the one that met the limit was one API call, so a removed one leaves a gap.
        return (rounds is not None and agent.context_compressor.compression_count == 0
                and result.get("api_calls", rounds + 1) == rounds + 1)
    except Exception:  # a missing or unreadable part is not certain
        return False


def _pool_reset(pool: Any) -> tuple:
    """``(limited, reset)``: whether every live login of the pool is stopped by a limit, and the
    earliest known end (epoch seconds) when each of them has one."""
    from agent.credential_pool import STATUS_DEAD, STATUS_EXHAUSTED, _parse_absolute_timestamp

    entries = [entry for entry in pool.entries() if entry.last_status != STATUS_DEAD]
    if not entries or any(
        entry.last_status != STATUS_EXHAUSTED or entry.failure_reason not in _REASONS for entry in entries
    ):
        return False, None
    resets = [_parse_absolute_timestamp(entry.last_error_reset_at) for entry in entries]
    return True, min(resets) if all(reset and reset > time.time() for reset in resets) else None


def note_result(job: Dict[str, Any], agent: Any, result: Dict[str, Any]) -> None:
    """Keep a failed turn's provider limit, from the classifier's verdict and never from error text."""
    if result.get("failed") is not True or result.get("failure_reason") not in _REASONS:
        return
    reset = None
    try:
        reset = _pool_reset(agent._credential_pool)[1]
    except Exception:  # no pool, or one that cannot be read: the end is unknown
        pass
    job[_SEEN] = {"reset": reset, "only_read": _only_read(agent, result)}


def _login_wait(error: BaseException, requested: Optional[str]) -> tuple:
    """``_pool_reset`` for a search that found no usable login. When all of them wait for a limit already
    met, that surfaces as a missing or rate-limited login, not as a limit."""
    from hermes_cli.auth import AuthError, resolve_provider

    if not isinstance(error, AuthError):
        return False, None
    try:
        from agent.credential_pool import load_pool
        from hermes_cli.runtime_provider import resolve_requested_provider

        return _pool_reset(load_pool(resolve_provider(resolve_requested_provider(requested))))
    except Exception:  # logins that cannot be read are not surely waiting
        return False, None


def note_no_login(job: Dict[str, Any], error: BaseException, requested: Optional[str]) -> None:
    """The same as ``note_result`` for a run that found no usable login before its first call."""
    limited, reset = _login_wait(error, requested)
    if limited:
        job[_SEEN] = {"reset": reset, "only_read": True}


def login_only_waits(job: Dict[str, Any], error: BaseException, requested: Optional[str]) -> bool:
    """For the check before a run, which only asks: whether to leave this error to the run itself, whose
    own search then reports the limit. Only where a second try could fit before the next regular start:
    any other job stays blocked, with one message and not one for each start while the limit lasts."""
    from cron.jobs import compute_next_run

    now = _hermes_now()
    try:
        regular_at = compute_next_run(job.get("schedule"), now.isoformat())
        if regular_at and _moment(regular_at).timestamp() - now.timestamp() <= _BEFORE_REGULAR:
            return False
    except Exception:  # a timetable that cannot be read
        return False
    return _login_wait(error, requested)[0]


def _moment(value: Any) -> Optional[datetime]:
    try:
        moment = datetime.fromisoformat(value)
        return moment if moment.tzinfo else None
    except (TypeError, ValueError):
        return None


def _marker(job: Dict[str, Any]) -> Dict[str, Any]:
    marker = job.get(FIELD)
    return marker if isinstance(marker, dict) else {}  # a damaged row must not stop the due scan


def _refuses(row: Dict[str, Any], owner: Optional[str]) -> bool:
    """Whether the job was paused or its timetable changed during this claim's run, even if that was taken
    back since. A run without a claim has no name, and that must not match a missing note."""
    return owner is not None and _marker(row).get(_REFUSED) == owner


def is_extra_run(job: Dict[str, Any]) -> bool:
    """Whether this claimed run took the place of the waiting extra run: any start before the next
    regular time does, by the timetable or by hand."""
    regular = _moment(_marker(job).get("regular"))
    claimed = _moment((job.get("fire_claim") or {}).get("at")) or _hermes_now()
    return regular is not None and claimed < regular


def decide(job: Dict[str, Any]) -> tuple:
    """``(rerun, message)`` for a failed run: what ``arm`` needs to plan the extra run, or None, and the
    owner's message, or None when no provider limit ended the run and its failure stays as it is."""
    from cron.jobs import _fire_claim_owner, claimed_occurrence, compute_next_run, is_job_runnable, load_jobs

    seen = job.pop(_SEEN, None)  # before the message goes out: a delivery that waits saves the whole job
    if not seen:
        return None, None
    now, name = _hermes_now(), job.get("name") or job.get("id")
    schedule = job.get("schedule") or {}
    regular_at = compute_next_run(schedule, now.isoformat()) if schedule.get("kind") == "cron" else None
    regular = _moment(regular_at)

    def says(when: datetime) -> str:
        return when.astimezone(now.tzinfo).strftime("%A %d %B, %H:%M")

    head = f"⚠️ '{name}' did not finish: the AI provider's usage limit was reached."
    tail = f" The next regular run is on {says(regular)}." if regular else ""
    try:
        row = next((row for row in load_jobs() if row.get("id") == job.get("id")), None)
    except Exception:  # cannot be read now; ``arm`` looks at the saved row again
        row = job
    owner = _fire_claim_owner(job.get("fire_claim"))
    if row is None or not is_job_runnable(row) or row.get("schedule") != schedule or _refuses(row, owner):
        return None, f"{head} It is not tried again, because it was paused or deleted, or its timetable was changed, while it ran."
    if is_extra_run(job):
        return None, f"⚠️ '{name}' did not finish: the second try also reached the AI provider's usage limit. There is no further try.{tail}"
    start = claimed_occurrence.get()  # what this run's own claim took: a timetable start, or one by hand
    by_timetable = bool(start) and start[1] == job.get("id") and start[3] == "scheduled"
    times = (job.get("repeat") or {}).get("times")
    reason = next((text for applies, text in (
        (regular is None, "it does not come back at a fixed clock time"),
        (not seen["only_read"], "it may have already used a tool that can change or send something"),
        (not by_timetable, "only a start by its own timetable gets a second try, not a start by hand"),
        (times is not None and times > 0, "it has a fixed number of runs"),
    ) if applies), None)
    if reason:
        return None, f"{head} It is not tried again, because {reason}.{tail}"
    now_s, reset = now.timestamp(), seen["reset"]
    at = reset + _AFTER_RESET if reset else now_s + _UNKNOWN_WAIT
    if at - now_s > _MAX_WAIT:
        return None, f"{head} The limit lasts longer than one day, so it is not tried again.{tail}"
    deadline = min(now_s + _MAX_WAIT, regular.timestamp() - _BEFORE_REGULAR)
    if at > deadline:
        return None, f"{head} It is not tried again before the next regular run.{tail}"
    at, deadline = (datetime.fromtimestamp(seconds, now.tzinfo) for seconds in (at, deadline))
    rerun = {"at": at.isoformat(), "deadline": deadline.isoformat(), "regular": regular_at, "schedule": schedule,
             "owner": owner}
    why = "" if reset else " The provider did not say when the limit ends."
    return rerun, f"{head}{why} It runs again one time on {says(at)}, or not at all if that is not possible by {says(deadline)}.{tail}"


def arm(job: Dict[str, Any], rerun: Optional[Dict[str, Any]], stamp: str) -> None:
    """Under the job store's lock, after a run's booking: drop the old marker, then move the next start
    to the extra run, unless the owner paused the job or changed its timetable during the run. Another
    timetable can have the same next start, so the timetable itself is compared too. ``rerun`` names the
    run's claim, because the booking has already cleared it in the row."""
    from cron.jobs import is_job_runnable

    refused = _refuses(job, (rerun or {}).get("owner"))
    job.pop(FIELD, None)
    if (rerun and not refused and is_job_runnable(job) and job.get("schedule") == rerun["schedule"]
            and job.get("next_run_at") == rerun["regular"]):
        job[FIELD] = {key: rerun[key] for key in ("at", "deadline", "regular")}
        job["next_run_at"], job[stamp] = rerun["at"], None  # not a timetable start


def edited(before: Dict[str, Any], after: Dict[str, Any], updates: Dict[str, Any], stamp: str) -> None:
    """In the save of an owner's edit: a new timetable, a pause or a resume ends the wait, and the next
    start goes back to the regular one, unless the edit set a start itself. A new timetable or a pause
    during a run also leaves a note for that run, which a later resume keeps. An edit form also sends the
    timetable that did not change; that alone must not move the start."""
    from cron.jobs import _fire_claim_owner, _schedule_next_run, is_job_runnable

    marker = _marker(before)
    at = marker.get("at")
    stopped = after.get("schedule") != before.get("schedule") or not is_job_runnable(after)
    if stopped or updates.get(stamp):
        refused = (_fire_claim_owner(before.get("fire_claim")) if stopped else None) or marker.get(_REFUSED)
        after.pop(FIELD, None)
        if refused:
            after[FIELD] = {_REFUSED: refused}
        # A start that the edit set has another stamp, even at the very moment of the extra run.
        if at and after.get("next_run_at") == at and after.get(stamp) == before.get(stamp) and _moment(marker.get("regular")):
            _schedule_next_run(after, marker["regular"])
    elif "schedule" in updates and at and before.get("next_run_at") == at:
        after["next_run_at"], after[stamp] = at, before.get(stamp)


def missed(job: Dict[str, Any], now: datetime) -> Optional[str]:
    """The regular start to go back to when a due extra run is too late (the platform was off), else
    None. That start may have passed as well; the due scan then treats it like any late start."""
    marker = _marker(job)
    deadline = _moment(marker.get("deadline"))
    if job.get("next_run_at") != marker.get("at") or not deadline or now <= deadline or not _moment(marker.get("regular")):
        return None
    logger.warning("Job '%s': the extra run after a provider limit was missed; next regular run %s",
                   job.get("name") or job.get("id"), marker["regular"])
    return marker["regular"]
