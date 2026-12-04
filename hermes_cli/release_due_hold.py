"""Whether new kanban work waits for a release that is due or was just accepted.

A release starts only once the work already running has ended, so a card claimed
shortly before the owner's Accept keeps it waiting. The gateway dispatcher asks
:func:`state` after the owner's pause, beside the journeys hold
(``_kanban_dispatch_allowed`` in ``gateway/kanban_watchers.py``), and starts no
new work while the hold is active; work that already runs is never touched.

The rule reads only the release record (``release_ledger.ledger_path()``, in the
root home also when a worker's environment pins a board store or a profile
home), read-only and with no wait. The first line that fits gives the answer:

a. the record file is not there: no hold;
b. a batch is ``accepted`` or ``releasing`` and its decision time is a whole
   number less than ``ACCEPT_GRACE`` before now and not later than now: held,
   reason ``accepted``, at the latest until that decision plus ``ACCEPT_GRACE``;
c. a batch waits ``open``, not put off, with at least one change, and now is
   from ``DUE_LEAD`` before the due hour of its Vienna day (the reminder hour,
   ``release_ledger.REMINDER_HOUR`` in ``release_ledger.VIENNA``) until
   ``DUE_WINDOW`` after it: held, reason ``due``, at the latest until then;
d. anything else: no hold.

Nothing is stored, so each answer is worked out afresh and the due hold lasts at
most 100 minutes a Vienna day. Every error gives no hold, so the hold can never
stop the dispatcher for good.
"""

from __future__ import annotations

import os
import sqlite3
from datetime import datetime
from typing import Any

from hermes_cli import release_ledger

ACCEPT_GRACE = 20 * 60  # seconds new work waits after Accept, until the release's own pause holds it
DUE_LEAD = 40 * 60  # seconds before the due hour that new work starts to wait, so runs claimed before can end
DUE_WINDOW = 60 * 60  # seconds after the due hour that new work still waits: to the end of that hour


def state(now: float) -> dict[str, Any]:
    """The hold at ``now``, in seconds since the epoch: ``active``, its ``reason``
    (``accepted`` or ``due``, else ``None``) and its ``latest_end`` in seconds
    since the epoch (``None`` with no hold). Writes nothing and never raises."""
    no_hold: dict[str, Any] = {"active": False, "reason": None, "latest_end": None}
    try:
        path = release_ledger.ledger_path()
        if not os.path.lexists(path):
            return no_hold
        today = datetime.fromtimestamp(now, release_ledger.VIENNA)
        due = int(today.replace(hour=release_ledger.REMINDER_HOUR, minute=0, second=0, microsecond=0).timestamp())

        conn = sqlite3.connect(
            f"{path.absolute().as_uri()}?mode=ro",
            uri=True,
            isolation_level=None,
            timeout=0.0,  # asked on the gateway event loop: a busy record gives no hold at once, never a wait
        )
        try:
            rows = conn.execute(
                "SELECT state, decided_at, EXISTS (SELECT 1 FROM release_members WHERE batch_id = release_batches.id) "
                "FROM release_batches WHERE state IN ('open', 'accepted', 'releasing')"
            ).fetchall()
        finally:
            conn.close()
        decisions = [
            decided_at
            for batch_state, decided_at, _ in rows
            if batch_state != "open" and type(decided_at) is int and 0 <= now - decided_at < ACCEPT_GRACE
        ]
        if decisions:
            return {"active": True, "reason": "accepted", "latest_end": max(decisions) + ACCEPT_GRACE}
        waiting = any(batch_state == "open" and changes for batch_state, _, changes in rows)
        if waiting and due - DUE_LEAD <= now < due + DUE_WINDOW:
            return {"active": True, "reason": "due", "latest_end": due + DUE_WINDOW}
        return no_hold
    except Exception:
        return no_hold
