"""Private admission for an owner run of one approved script-only cron job."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import sqlite3
from contextlib import ExitStack
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

from cron import executions, jobs
from hermes_constants import get_hermes_home
from utils import atomic_write_text

logger = logging.getLogger(__name__)

_JOB_ID = re.compile(r"[0-9a-f]{12}")
_REQUEST_ID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}")
# Reserve one built-in ticker interval (60 s) and the script runner's bounded teardown.
_SCHEDULE_RESERVE_SECONDS = 75
_NOT_LAUNCHED = "The manual run was stopped before its script started."
# The stored fields that run_job reads to build a script-only job's command and working directory.
_EXECUTION_INPUTS = ("script", "workdir")


@dataclass
class _Launch:
    """One admitted run's script limits and the result of its last check before the spawn."""

    job_id: str
    timeout: int
    fence_fd: int
    inputs: tuple[Any, ...]  # the admitted job's values of _EXECUTION_INPUTS
    refused: Optional[bool] = None


_script_limits: ContextVar[Optional[_Launch]] = ContextVar(
    "owner_manual_script_limits", default=None,
)


@dataclass(frozen=True)
class OwnerRunNowGrant:
    """Trusted configuration for one served profile and one reviewed job."""

    owner_key: str
    profile: str
    home: Path
    job_id: str
    enabled: bool = False


class OwnerRunNowRefused(Exception):
    """The operation refused admission or could not confirm the result."""


def owner_manual_script_limits(
    default_timeout: int, popen: Callable[..., Any],
) -> tuple[int, Callable[..., Any]]:
    launch = _script_limits.get()
    if launch is None:
        return default_timeout, popen

    def spawn(*args: Any, **kwargs: Any) -> Any:
        from agent.estop import is_engaged

        launch.refused = True
        # A pause or an edit holds this lock while it writes; hold it only until the spawn.
        with jobs._jobs_lock(require_file=True):
            job = _eligible_job(launch.job_id, launch.timeout)
            # run_job built this command from the admitted job; refuse it if an edit changed that.
            if tuple(map(job.get, _EXECUTION_INPUTS)) != launch.inputs:
                raise OwnerRunNowRefused("changed")
            # The hold writer takes no lock, so read the hold last, right before the spawn.
            if is_engaged():
                raise OwnerRunNowRefused("held")
            launch.refused = False
            return popen(*args, pass_fds=(launch.fence_fd,), **kwargs)

    return min(launch.timeout, default_timeout), spawn


def _request_digest(
    grant: OwnerRunNowGrant, *, owner_key: str, profile: str, job_id: str, request_id: str,
) -> str:
    from hermes_cli.profiles import profile_exists, profile_matches_home, validate_profile_name

    if (
        not isinstance(grant, OwnerRunNowGrant)
        or not isinstance(owner_key, str)
        or not owner_key
        or owner_key != grant.owner_key
        or profile != grant.profile
        or job_id != grant.job_id
        or not isinstance(profile, str)
        or profile != profile.strip()
        or profile == "all"
        or not isinstance(job_id, str)
        or not _JOB_ID.fullmatch(job_id)
    ):
        raise OwnerRunNowRefused("not_found")
    home = get_hermes_home().resolve()
    try:
        validate_profile_name(profile)
    except ValueError:
        raise OwnerRunNowRefused("not_found") from None
    if (
        home != grant.home
        or not profile_matches_home(profile, home)
        or not profile_exists(profile)
        or jobs._current_cron_store().cron_dir != home / "cron"
        or executions._ledger_path() != home / "cron" / "executions.db"
    ):
        raise OwnerRunNowRefused("not_found")
    if not isinstance(request_id, str) or not _REQUEST_ID.fullmatch(request_id):
        raise OwnerRunNowRefused("bad_request")
    key = json.dumps([owner_key, profile, job_id, request_id], separators=(",", ":"))
    return hashlib.sha256(key.encode()).hexdigest()


def _eligible_job(job_id: str, timeout: int) -> dict:
    try:
        matching = [job for job in jobs.load_jobs(repair=False) if job.get("id") == job_id]
    except (AttributeError, TypeError, ValueError, RuntimeError):
        raise OwnerRunNowRefused("unavailable") from None
    if len(matching) != 1:
        raise OwnerRunNowRefused("not_found")
    job = matching[0]
    schedule = job.get("schedule")
    repeat = job.get("repeat")
    script = job.get("script")
    if (
        job.get("enabled") is not True
        or not jobs.is_job_runnable(job)
        or job.get("state") != "scheduled"
        or job.get("no_agent") is not True
        or not isinstance(script, str)
        or not script.strip()
        or job.get("context_from")
        or job.get("attach_to_session")
        or not isinstance(schedule, dict)
        or schedule.get("kind") not in ("cron", "interval")
        or not isinstance(repeat, dict)
        or "times" not in repeat
        or repeat["times"] is not None
    ):
        raise OwnerRunNowRefused("ineligible")
    if any(job.get(key) for key in ("fire_claim", "run_claim", "manual_run_at")):
        raise OwnerRunNowRefused("busy")
    now = jobs._hermes_now()
    try:
        next_run = datetime.fromisoformat(job["next_run_at"])
        if next_run.tzinfo is None or not jobs.compute_next_run(schedule, now.isoformat()):
            raise ValueError
    except (KeyError, TypeError, ValueError, OverflowError):
        raise OwnerRunNowRefused("ineligible") from None

    budget = timeout + _SCHEDULE_RESERVE_SECONDS
    if (
        timeout <= 0
        or budget > jobs._compute_grace_seconds(schedule)
        or (next_run - now).total_seconds() <= budget
        or jobs._job_is_stale_error_recurring(job, schedule, now)
    ):
        raise OwnerRunNowRefused("schedule_busy")
    return job


def _receipt(record: dict) -> dict:
    return {key: record[key] for key in ("id", "status", "claimed_at", "started_at", "finished_at")}


def _replay(digest: str) -> Optional[dict]:
    record = executions.get_owner_manual_execution(digest)
    return _receipt(record) if record is not None else None


def _deliver(
    job: dict, success: bool, response: str, detail: Optional[str], adapters: Any, loop: Any,
) -> str:
    """Hand the result to the scheduled run's own delivery, once; return its delivery outcome.

    The content and silence rules are those of ``scheduler._run_one_job_body``. A delivery
    problem never changes the run's result and is never tried again; its text can name the
    chat, so only the outcome is kept.
    """
    from cron import scheduler

    try:
        content = response if success else (
            scheduler._summarize_cron_failure_for_delivery(job, detail)
            + scheduler._failure_streak_nudge(job)
        )
        if not content.strip() or (success and scheduler._is_cron_silence_response(content)):
            return "suppressed"
        # Read the receiver first: after the hand-over nothing may mark a sent result as failed.
        receiver = scheduler._normalize_deliver_value(job.get("deliver", "local"))
        unresolved = receiver == "origin" and not scheduler._resolve_delivery_targets(job)
        error = scheduler._deliver_result(job, content, adapters=adapters, loop=loop)
    except (Exception, asyncio.CancelledError) as exc:  # a standalone send can raise the latter
        logger.error(
            "Job '%s': delivery of the manual run failed (%s)", job["id"], type(exc).__name__,
        )
        return "failed"
    if error:
        logger.error("Job '%s': the result of the manual run was not delivered", job["id"])
        return "failed"
    if unresolved:
        return "not_configured"
    return "suppressed" if receiver == "local" else "delivered"


def owner_run_now(
    grant: OwnerRunNowGrant, *, owner_key: str, profile: str, job_id: str,
    request_id: str, mode: str = "start", adapters: Any = None, loop: Any = None,
) -> Optional[dict]:
    """Run synchronously in the owning profile or read that exact request's receipt.

    The caller must pass the authenticated owner and the server's grant. Call this
    function from a worker that the gateway can track from admission to completion.
    ``adapters`` and ``loop`` are the gateway's live connections for the delivery.
    """
    from agent.estop import is_engaged
    from agent.secret_scope import build_profile_secret_scope, reset_secret_scope, set_secret_scope
    from cron import scheduler
    from hermes_cli.config import cfg_get, load_config

    if mode not in ("start", "status"):
        raise OwnerRunNowRefused("bad_request")
    execution_id = None
    try:
        digest = _request_digest(
            grant, owner_key=owner_key, profile=profile, job_id=job_id, request_id=request_id,
        )
        prior = _replay(digest)
        if prior is not None or mode == "status":
            return prior
        if grant.enabled is not True:
            raise OwnerRunNowRefused("disabled")

        with ExitStack() as worker:
            with jobs._fire_job_lock(job_id) as fire_locked:
                if not fire_locked:
                    raise OwnerRunNowRefused("busy")
                prior = _replay(digest)
                if prior is not None:
                    return prior
                # A tick can advance the timetable before it records a fire claim.
                # Take its lock briefly so that gap cannot admit a manual execution.
                _, tick_path = scheduler._get_lock_paths()
                with executions._try_exclusive_file(tick_path, create=True) as tick_fd:
                    if tick_fd is None:
                        raise OwnerRunNowRefused("busy")
                    with jobs._jobs_lock(require_file=True):
                        if is_engaged():
                            raise OwnerRunNowRefused("held")
                        provider = cfg_get(load_config(), "cron", "provider", default="") or ""
                        if provider not in ("", "builtin", "in-process", "inprocess"):
                            raise OwnerRunNowRefused("ineligible")
                        timeout = scheduler._get_script_timeout()
                        job = _eligible_job(job_id, timeout)
                        manual_dir = executions._owner_manual_dir()
                        manual_dir.mkdir(mode=0o700, exist_ok=True)
                        if manual_dir.resolve() != manual_dir:
                            raise OwnerRunNowRefused("unavailable")
                        # Settle an abandoned receipt, then refuse a live one before taking
                        # the worker's lock, so only a surviving child can hold it at teardown.
                        if job_id in executions.active_owner_manual_jobs():
                            raise OwnerRunNowRefused("busy")
                        fd = worker.enter_context(executions._try_exclusive_file(
                            executions._owner_manual_lock_path(job_id), create=True,
                        ))
                        if fd is None:
                            raise OwnerRunNowRefused("busy")
                        record, decision = executions.create_owner_manual_execution(
                            job_id, digest=digest,
                        )
                        if record is None:
                            raise OwnerRunNowRefused(decision)
                        if decision == "replay":
                            return _receipt(record)
                        execution_id = record["id"]
            running = executions.mark_execution_running(execution_id)
            if running is None:
                raise OwnerRunNowRefused("unavailable")
            launch = _Launch(job_id, timeout, fd, tuple(map(job.get, _EXECUTION_INPUTS)))
            token = _script_limits.set(launch)
            try:
                scope = set_secret_scope(build_profile_secret_scope(grant.home))
                try:
                    success, output, response, detail = scheduler.run_job(job)
                finally:
                    reset_secret_scope(scope)
                error = None if success else "The manual script failed."
            except Exception as exc:
                success, output, error = False, "", "The manual script did not finish."
                response, detail = "", str(exc) or type(exc).__name__
            finally:
                _script_limits.reset(token)
            if launch.refused:
                success, output, error = False, "", _NOT_LAUNCHED
                delivery = "suppressed"  # nothing ran, so there is nothing to report
            else:
                # Still under the worker's lock with a live receipt: a second start is busy and a
                # due slot waits. A crash from here on leaves the receipt unknown, never a resend.
                delivery = _deliver(job, success, response, detail, adapters, loop)

            # Admission refuses this live receipt before it takes the worker's lock, so this
            # check finds only a surviving child, even if this fence is unavailable.
            with jobs._fire_job_lock(job_id):
                worker.close()
                if executions._owner_manual_worker_is_live(job_id):
                    # Keep the attempt visible until a surviving worker can no longer act.
                    return _receipt(running)
                if output:
                    try:
                        artifact = executions._owner_manual_dir() / f"{execution_id}.md"
                        atomic_write_text(artifact, output, create_mode=0o600)
                    except OSError:
                        success, error = False, "The manual run output could not be saved."
                finished = executions.finish_execution(
                    execution_id, success=success, error=error, delivery_outcome=delivery,
                )
                return _receipt(finished or running)
    except (OSError, sqlite3.Error):
        # The caller can recover from an ambiguous failure by checking the same key.
        raise OwnerRunNowRefused("unavailable") from None
    finally:
        if execution_id is not None:
            # Recovery settles an attempt this worker did not finish.
            executions.release_owner_manual_execution(execution_id)
