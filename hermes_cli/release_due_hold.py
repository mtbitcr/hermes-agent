"""Whether new kanban work waits for a release that is due or was just accepted.

Read-only, with no wait, from the root release record; the first rule that fits answers:
a. no record file: no hold;
b. an ``accepted`` or ``releasing`` batch decided a whole number of seconds ago, under
   ``ACCEPT_GRACE``: held, reason ``accepted``, until the decision plus ``ACCEPT_GRACE``;
c. an ``open`` batch with a change, and now from ``DUE_LEAD`` before the Vienna due hour
   to ``DUE_WINDOW`` after it: held, reason ``due``, until then;
d. anything else, and every error: no hold.
A clock passed as now is called once inside the record's read transaction: one observation.
"""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Callable
from contextlib import closing
from datetime import datetime
from typing import Any

from hermes_cli import release_ledger

ACCEPT_GRACE = 20 * 60
DUE_LEAD = 40 * 60
DUE_WINDOW = 60 * 60


def state(now: float | Callable[[], float]) -> dict[str, Any]:
    """The hold at ``now``, a time or a clock: ``{"active", "reason", "latest_end"}``; writes nothing, never raises."""
    try:
        path = release_ledger.ledger_path()
        if not os.path.lexists(path):
            return {"active": False, "reason": None, "latest_end": None}
        uri = f"{path.absolute().as_uri()}?mode=ro"
        with closing(sqlite3.connect(uri, uri=True, isolation_level=None, timeout=0.0)) as conn:
            conn.execute("BEGIN")
            rows = conn.execute(
                "SELECT state, decided_at, EXISTS (SELECT 1 FROM release_members WHERE batch_id = release_batches.id) "
                "FROM release_batches WHERE state IN ('open', 'accepted', 'releasing')"
            ).fetchall()
            now = now() if callable(now) else now  # while this read's shared lock keeps any writer from committing
        today = datetime.fromtimestamp(now, release_ledger.VIENNA)
        due = int(today.replace(hour=release_ledger.REMINDER_HOUR, minute=0, second=0, microsecond=0).timestamp())
        decisions = [at for batch_state, at, _ in rows
                     if batch_state != "open" and type(at) is int and 0 <= now - at < ACCEPT_GRACE]
        if decisions:
            return {"active": True, "reason": "accepted", "latest_end": max(decisions) + ACCEPT_GRACE}
        if any(batch_state == "open" and changes for batch_state, _, changes in rows) and (
                due - DUE_LEAD <= now < due + DUE_WINDOW):
            return {"active": True, "reason": "due", "latest_end": due + DUE_WINDOW}
    except Exception:
        pass
    return {"active": False, "reason": None, "latest_end": None}
