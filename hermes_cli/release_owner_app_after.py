"""The hourly page check once after a released owner app part, and its one owner line (card 12).

After a release whose owner app part was released, the hourly page check script of the root home
already names the new revision (card 7 moved it). ``check_pages`` runs that script once, through
the hourly watch's own runner and line filter, under one absolute deadline of 600 seconds, and
returns the owner's one line. It never retries and never takes the release back (decision Q6).
The line shows only the lines the filter kept: never other output, a path or an error's text.
"""

from __future__ import annotations

import time

from hermes_cli import owner_write_watch, release_owner_app_page_check
from hermes_constants import get_default_hermes_root

__all__ = ("check_pages",)

_DEADLINE_SECONDS = 600  # one absolute limit, taken before the launch; the line says 10 minutes

_PASSED = "Page check after release {}: every owner page passed at 1280 and 375 pixels."
_FAILED = "Page check after release {} did not pass: {}"
_NO_PAGE = "Page check after release {} did not pass, and it named no page."
_NOT_FINISHED = "Page check after release {} could not finish: {}."


def check_pages(batch_id: int) -> str:
    """Run the hourly page check script once and return the owner's one line about it."""
    try:
        return _check(batch_id)
    except Exception as error:  # its text could name a path or a value: its type only
        return _NOT_FINISHED.format(batch_id, f"an error of type {type(error).__name__}")


def _check(batch_id: int) -> str:
    script = get_default_hermes_root() / "scripts" / release_owner_app_page_check.HOURLY
    if not script.is_file():
        return _NOT_FINISHED.format(batch_id, "the hourly page check script is missing")
    deadline = time.monotonic() + _DEADLINE_SECONDS
    outcome, page_lines = owner_write_watch._run_page_check(str(script), deadline)
    if outcome == owner_write_watch.PASS:
        return _PASSED.format(batch_id)
    if outcome == owner_write_watch.UNKNOWN:
        return _NOT_FINISHED.format(batch_id, "it did not finish in 10 minutes")
    if page_lines is None:  # the runner's answer when neither launch started the script
        return _NOT_FINISHED.format(batch_id, "the script could not start")
    if page_lines["lines"]:
        return _FAILED.format(batch_id, "; ".join(page_lines["lines"]))
    return _NO_PAGE.format(batch_id)
