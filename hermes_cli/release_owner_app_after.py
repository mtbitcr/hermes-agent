"""The hourly page check once after a released owner app part, and its one owner line (card 12).

After a release whose owner app part was released, the hourly page check script of the root home
already names the new revision (card 7 moved it). ``check_pages`` runs that script once, through
the hourly watch's own runner and line filter, under one absolute deadline of 600 seconds, and
returns the owner's one line. It never retries and never takes the release back (decision Q6).
The line shows only the lines the filter kept: never other output, a path or an error's text.

The script gets only the allowlisted names of this process's environment, never the release's
credentials. It runs under the hourly runner's supervisor while the journeys run lock (the lock of
scripts/journeys/start.sh and run_once.sh) is held, so a journeys run and the check never overlap.
The supervisor holds the lock too, until it has confirmed the end of the script's whole process
tree, even when this process has ended first; this process lets its copy go only after that proof.
"""

from __future__ import annotations

import fcntl
import os
import stat
import time

from hermes_cli import owner_write_watch, release_owner_app_page_check
from hermes_constants import get_default_hermes_root

__all__ = ("check_pages",)

_DEADLINE_SECONDS = 600  # one absolute limit, taken before the launch; the line says 10 minutes
_LOCK_RETRY_SECONDS = 1  # a journeys run holds the lock for minutes
# Everything the script needs, nothing else: PATH finds sh and node; HOME is the home of the script's paths and of
# Playwright's default browser cache; LANG and LC_ALL keep the hourly run's text handling; TMPDIR holds the browser's
# temporary profile; XDG_CACHE_HOME and PLAYWRIGHT_BROWSERS_PATH say where Playwright's browser is when not in place.
_ENV_NAMES = ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "XDG_CACHE_HOME", "PLAYWRIGHT_BROWSERS_PATH")
# The journeys run lock of a check whose end was not confirmed: held, like run_once.sh's, to the end of this process
# (and by the supervisor, through the same open file, until its tree has ended).
_LOCKS_KEPT_TO_THE_END: list[int] = []

_PASSED = "Page check after release {}: every owner page passed at 1280 and 375 pixels."
_FAILED = "Page check after release {} did not pass: {}"
_NO_PAGE = "Page check after release {} did not pass, and it named no page."
_NOT_FINISHED = "Page check after release {} could not finish: {}."
_TOO_LONG = "it did not finish in 10 minutes"


def check_pages(batch_id: int) -> str:
    """Run the hourly page check script once and return the owner's one line about it."""
    try:
        return _check(batch_id)
    except Exception as error:  # its text could name a path or a value: its type only
        if isinstance(error, owner_write_watch.PageCheckTreeRunning) and error.deadline_passed:
            return _NOT_FINISHED.format(batch_id, _TOO_LONG)  # stopped at the deadline, its end not yet confirmed
        return _NOT_FINISHED.format(batch_id, f"an error of type {type(error).__name__}")


def _check(batch_id: int) -> str:
    script = get_default_hermes_root() / "scripts" / release_owner_app_page_check.HOURLY
    if not script.is_file():
        return _NOT_FINISHED.format(batch_id, "the hourly page check script is missing")
    deadline = time.monotonic() + _DEADLINE_SECONDS
    env = {name: os.environ[name] for name in _ENV_NAMES if name in os.environ}
    lock = _journeys_lock(deadline)
    if lock is None:
        return _NOT_FINISHED.format(batch_id, _TOO_LONG)
    try:
        outcome, page_lines = owner_write_watch._run_page_check(
            str(script), deadline, env=env, whole_tree=True, hold_fd=lock)
    except BaseException:  # the supervisor, when it still runs, holds the lock until its tree has ended
        _LOCKS_KEPT_TO_THE_END.append(lock)  # O_CLOEXEC: it stays out of the script, the send and start.sh
        raise
    os.close(lock)  # the supervisor exited with the confirmed end of the whole tree
    if outcome == owner_write_watch.PASS:
        return _PASSED.format(batch_id)
    if outcome == owner_write_watch.UNKNOWN:
        return _NOT_FINISHED.format(batch_id, _TOO_LONG)
    if page_lines is None:  # the runner's answer when neither launch started the script
        return _NOT_FINISHED.format(batch_id, "the script could not start")
    if page_lines["lines"]:
        return _FAILED.format(batch_id, "; ".join(page_lines["lines"]))
    return _NO_PAGE.format(batch_id)


def _journeys_lock(deadline: float) -> int | None:
    """The journeys run lock, held, as start.sh, run_once.sh and the rehearsal take it: its descriptor, or None when
    another holder kept it to the deadline. A lock that cannot be used raises its OSError. No link is followed."""
    folder = get_default_hermes_root() / "journeys"
    folder.mkdir(mode=0o700, exist_ok=True)
    fd = os.open(folder / "run.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, 0o600)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError("the journeys run lock is not a plain file")
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return fd
            except BlockingIOError:  # a journeys run is at work
                left = deadline - time.monotonic()
                if left <= 0:
                    os.close(fd)
                    return None
                time.sleep(min(_LOCK_RETRY_SECONDS, left))
    except BaseException:
        os.close(fd)
        raise
