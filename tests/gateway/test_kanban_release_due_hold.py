"""The gateway dispatcher holds new work before a due release and right after Accept.

``_kanban_dispatch_allowed()`` keeps the owner's pause check first, then asks
the journeys hold and ``release_due_hold.state(now)``, each on its own, so an
error in one rule keeps the other. A hold stops what the pause stops and
touches no worker that runs. The real dispatcher loop runs on a moved clock,
which the release record's own writers stamp too.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

from agent import estop
from gateway import kanban_watchers
from hermes_cli import kanban_db as kb
from hermes_cli import release_due_hold, release_ledger
from tests.gateway.test_kanban_journeys_hold import (  # noqa: F401
    MINUTE, PROJECT, STOPPED_WORK, _Clock, _card, _ran, _result, _run, _started, _task, journeys, served,
)
from tests.hermes_cli.test_release_due_hold import _utc, _write
from tests.hermes_cli.test_release_ledger import _commit, _decide, _merge

DUE = _utc(2026, 12, 4, 17, 0)  # 18:00 Vienna time on a winter day
WINDOW_END = DUE + 60 * MINUTE  # 19:00 Vienna time


@pytest.fixture
def clock(monkeypatch):
    """One clock for the dispatcher and the release record's writers, first at 17:30 Vienna time."""
    at = _Clock(DUE - 30 * MINUTE)
    monkeypatch.setattr(kanban_watchers, "time", at)
    monkeypatch.setattr(release_ledger, "time", at)
    return at


def _reason(clock):
    return release_due_hold.state(clock.now)["reason"]


def _break(monkeypatch, rule, error):
    if error == "the rule raises":
        def _broken(now):
            raise RuntimeError("the hold rule broke")

        monkeypatch.setattr(sys.modules[f"hermes_cli.{rule}"], "state", _broken)
    else:
        import hermes_cli

        monkeypatch.delattr(hermes_cli, rule)
        monkeypatch.setitem(sys.modules, f"hermes_cli.{rule}", None)


def test_dispatch_is_held_inside_the_due_window(served, clock, monkeypatch):
    _write(_merge, "a")
    task = _card()
    assert _reason(clock) == "due"
    assert kanban_watchers._kanban_dispatch_allowed() is False

    _run(monkeypatch, served, ticks=3, auto_decompose=True)
    assert _started(served) == []
    assert _task(task).status == "ready"
    assert "reap_worker_zombies" in _ran(served, range(3))
    assert not _ran(served, range(3)) & STOPPED_WORK


def test_dispatch_starts_again_at_the_window_end(served, clock, monkeypatch):
    _write(_merge, "a")
    clock.now = WINDOW_END - 2
    task = _card()

    def _clock_moves(tick):
        clock.now += 1

    _run(monkeypatch, served, ticks=4, between_ticks=_clock_moves, auto_decompose=True)
    assert _started(served) == [(2, task)]
    assert not _ran(served, range(2)) & STOPPED_WORK
    assert STOPPED_WORK <= _ran(served, range(2, 4))


def test_dispatch_is_held_for_twenty_minutes_after_accept(served, clock, monkeypatch):
    clock.now = DUE - 3 * 60 * MINUTE  # 15:00 Vienna time, far from the due window
    _write(_decide, _write(_merge, "a")["batch"], "accepted")
    assert _reason(clock) == "accepted"
    assert kanban_watchers._kanban_dispatch_allowed() is False
    clock.now += 20 * MINUTE - 2
    task = _card()

    def _clock_moves(tick):
        clock.now += 1

    _run(monkeypatch, served, ticks=4, between_ticks=_clock_moves)
    assert _started(served) == [(2, task)]


@pytest.mark.parametrize("error", ["the rule raises", "the rule cannot be imported"])
def test_an_error_in_the_due_hold_never_stops_dispatch(served, clock, monkeypatch, error):
    _write(_merge, "a")
    assert kanban_watchers._kanban_dispatch_allowed() is False
    _break(monkeypatch, "release_due_hold", error)
    assert kanban_watchers._kanban_dispatch_allowed() is True

    task = _card()
    _run(monkeypatch, served, ticks=2)
    assert _started(served) == [(0, task)]


@pytest.mark.parametrize("error", ["the rule raises", "the rule cannot be imported"])
@pytest.mark.parametrize("broken, other", [
    ("release_due_hold", "the journeys hold"), ("release_due_hold", "the owner pause"), ("journeys_hold", "the due hold"),
])
def test_an_error_in_one_hold_keeps_the_other(served, journeys, clock, monkeypatch, broken, other, error):
    if other == "the journeys hold":
        _result(journeys, "started", clock.now - 5 * MINUTE)
    elif other == "the owner pause":
        estop.engage("owner pause")
    else:
        _write(_merge, "a")
    _break(monkeypatch, broken, error)
    task = _card()

    _run(monkeypatch, served, ticks=3)
    assert _started(served) == []
    assert _task(task).status == "ready"


def test_a_merge_inside_the_window_keeps_the_hold(served, clock, monkeypatch):
    first = _write(_merge, "a")["batch"]
    task = _card()
    later = {}

    def _a_change_merges(tick):
        if tick == 1:
            later.update(_write(_merge, "b")["batch"])
        clock.now += 10 * MINUTE

    _run(monkeypatch, served, ticks=4, between_ticks=_a_change_merges)
    assert (later["batch_id"], later["version"]) == (first["batch_id"], first["version"] + 1)
    assert _started(served) == []
    assert _task(task).status == "ready"


def test_put_off_ends_the_due_hold(served, clock, monkeypatch):
    batch = _write(_merge, "a")["batch"]
    task = _card()

    def _owner_puts_off(tick):
        if tick == 2:
            _write(_decide, batch, "deferred")

    _run(monkeypatch, served, ticks=4, between_ticks=_owner_puts_off)
    assert _started(served) == [(2, task)]


def test_accept_inside_the_window_hands_over_without_a_gap(served, clock, monkeypatch):
    clock.now = WINDOW_END - 2 * MINUTE
    batch = _write(_merge, "a")["batch"]
    task = _card()
    reasons = [_reason(clock)]
    moves = {2: 2 * MINUTE, 3: 18 * MINUTE - 1, 4: 1}  # to the window end, then to the last second of the Accept hold

    def _owner_accepts(tick):
        if tick == 1:
            _write(_decide, batch, "accepted")
        clock.now += moves.get(tick, 0)
        reasons.append(_reason(clock))

    _run(monkeypatch, served, ticks=6, between_ticks=_owner_accepts)
    assert reasons[:5] == ["due", "accepted", "accepted", "accepted", None]
    assert _started(served) == [(4, task)]


@pytest.mark.parametrize("refused_at, reasons, start", [
    (DUE - 30 * MINUTE, ["accepted", "due", None], 2), (DUE - 2 * 60 * MINUTE, ["accepted", None, None], 1),
], ids=["inside the window", "outside the window"])
def test_a_refused_release_inside_the_window_holds_again(served, clock, monkeypatch, refused_at, reasons, start):
    clock.now = refused_at - 5 * MINUTE
    batch = _write(_decide, _write(_merge, "a")["batch"], "accepted")
    clock.now = refused_at
    task = _card()
    seen = [_reason(clock)]

    def _release_refused_then_window_ends(tick):
        if tick == 1:
            _write(release_ledger.begin_release, batch["batch_id"], prev=_commit("live"), new=_commit("a"))
            _write(release_ledger.finish_release, batch["batch_id"], outcome="refused")
        elif tick == 2:
            clock.now = WINDOW_END
        seen.append(_reason(clock))

    _run(monkeypatch, served, ticks=4, between_ticks=_release_refused_then_window_ends)
    assert [listed["state"] for listed in _write(release_ledger.list_batches)] == ["folded", "open"]
    assert seen[:3] == reasons
    assert _started(served) == [(start, task)]


@pytest.mark.parametrize("first", ["the due hold", "the journeys hold"])
def test_both_holds_must_end(served, journeys, clock, monkeypatch, first):
    clock.now = WINDOW_END - 5 * MINUTE
    _write(_merge, "a")
    _result(journeys, "started", clock.now - 5 * MINUTE)
    task = _card()
    ends = {
        "the due hold": lambda: setattr(clock, "now", WINDOW_END),
        "the journeys hold": lambda: _result(journeys, "passed", clock.now - 5 * MINUTE),
    }
    when = {2: first, 4: next(hold for hold in ends if hold != first)}

    def _holds_end(tick):
        if tick in when:
            ends[when[tick]]()

    _run(monkeypatch, served, ticks=6, between_ticks=_holds_end)
    assert _started(served) == [(4, task)]


def test_owner_pause_outlives_the_due_hold(served, clock, monkeypatch):
    _write(_merge, "a")
    task = _card()
    seen = {}

    def _owner_pauses_then_hold_ends_then_owner_resumes(tick):
        if tick == 1:
            estop.engage("owner pause")
            seen["engaged"] = estop.sentinel_path().read_bytes()
        elif tick == 2:
            clock.now = WINDOW_END
        elif tick == 4:
            seen["hold"] = _reason(clock)
            seen["pause"] = estop.sentinel_path().read_bytes()
            estop.disengage()

    _run(monkeypatch, served, ticks=6, between_ticks=_owner_pauses_then_hold_ends_then_owner_resumes)
    assert seen["hold"] is None and seen["pause"] == seen["engaged"]
    assert _started(served) == [(4, task)]


def test_a_paused_project_stays_paused(served, clock, monkeypatch):
    kb.create_board(slug=PROJECT, name="Project")
    _card(PROJECT)
    kb.write_board_metadata(PROJECT, dispatch_enabled=True)
    task = _card()
    kb.write_board_metadata(kb.DEFAULT_BOARD, dispatch_enabled=True)
    _write(_merge, "a")
    board_file = {}

    def _owner_pauses_the_project_then_hold_ends(tick):
        if tick == 1:
            kb.write_board_metadata(PROJECT, dispatch_enabled=True, dispatch_paused_by_owner=True)
            board_file["paused"] = kb.board_metadata_path(PROJECT).read_bytes()
        elif tick == 2:
            clock.now = WINDOW_END

    _run(monkeypatch, served, ticks=4, between_ticks=_owner_pauses_the_project_then_hold_ends,
         dispatch_require_board_activation=True)
    assert _started(served) == [(2, task)]
    assert kb.board_metadata_path(PROJECT).read_bytes() == board_file["paused"]
    assert kb.read_board_metadata(PROJECT)["dispatch_paused_by_owner"] is True


@pytest.mark.parametrize("hold", ["accepted", "due"])
def test_running_workers_are_not_touched_by_the_due_hold(served, clock, monkeypatch, hold):
    clock.now = DUE - (3 * 60 * MINUTE if hold == "accepted" else 40 * MINUTE + 1)
    batch = _write(_merge, "a")["batch"]
    worker = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    try:
        served.pid = worker.pid
        task = _card()
        seen = {}

        def _hold_starts_after_the_claim(tick):
            if tick == 1:
                if hold == "accepted":
                    _write(_decide, batch, "accepted")
                else:
                    clock.now += 1  # 17:20 Vienna time
                seen["reason"], seen["task"] = _reason(clock), _task(task)

        _run(monkeypatch, served, ticks=4, between_ticks=_hold_starts_after_the_claim)
        assert _started(served) == [(0, task)]
        assert seen["reason"] == hold
        assert seen["task"].status == "running"
        assert _task(task) == seen["task"]
        assert worker.poll() is None
    finally:
        worker.kill()
        worker.wait()
