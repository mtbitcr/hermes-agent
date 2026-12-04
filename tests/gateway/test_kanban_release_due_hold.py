"""The real gateway dispatcher loop, on a moved clock, holds new work before a due release and after Accept."""

from __future__ import annotations

import subprocess
import sys
from datetime import tzinfo
from types import SimpleNamespace

import pytest

from agent import estop
from gateway import kanban_watchers
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_decompose, release_due_hold, release_ledger
from tests.gateway.test_kanban_journeys_hold import (  # noqa: F401
    MINUTE, PROJECT, STOPPED_WORK, _Clock, _card, _ran, _result, _run, _started, _task, journeys, served,
)
from tests.hermes_cli.test_release_due_hold import _utc, _write
from tests.hermes_cli.test_release_ledger import _commit, _decide, _merge

DUE = _utc(2026, 12, 4, 17, 0)  # 18:00 Vienna time on a winter day
WINDOW_END = DUE + 60 * MINUTE
ACCEPTED = DUE - 3 * 60 * MINUTE  # 15:00 Vienna time, far from the due window


@pytest.fixture
def clock(monkeypatch):
    """One clock for the dispatcher and the release record's writers, first at 17:30 Vienna time."""
    clock = _Clock(DUE - 30 * MINUTE)
    monkeypatch.setattr(kanban_watchers, "time", clock)
    monkeypatch.setattr(release_ledger, "time", clock)
    return clock


def _reason(clock):
    return release_due_hold.state(clock.now)["reason"]


def _starts(monkeypatch, served, clock, steps=None, ticks=4, seen=None, **kanban):
    """Start ticks and card status of a run; before tick n `steps[n]` runs or sets the clock, `seen` gets the reason."""
    task, steps = _card(), steps or {}
    def _between(tick):
        if callable(steps.get(tick)):
            steps[tick]()
        elif tick in steps:
            clock.now = steps[tick]
        if seen is not None:
            seen.append(_reason(clock))
    _between(0)
    _run(monkeypatch, served, ticks=ticks, between_ticks=_between, **kanban)
    return [tick for tick, _ in _started(served)], _task(task).status


def _break(monkeypatch, rule, error):
    if error == "the rule raises":
        monkeypatch.setattr(sys.modules[f"hermes_cli.{rule}"], "state", lambda now: 1 / 0)
    elif error == "the zone data cannot be loaded":
        monkeypatch.setattr(release_ledger, "VIENNA", tzinfo())  # a zone without its data
    else:
        monkeypatch.delattr(sys.modules["hermes_cli"], rule)
        monkeypatch.setitem(sys.modules, f"hermes_cli.{rule}", None)


def test_dispatch_is_held_inside_the_due_window(served, clock, monkeypatch):
    _write(_merge, "a")
    assert _reason(clock) == "due" and kanban_watchers._kanban_dispatch_allowed() is False
    assert _starts(monkeypatch, served, clock, ticks=3, auto_decompose=True) == ([], "ready")
    assert "reap_worker_zombies" in _ran(served, range(3)) and not _ran(served, range(3)) & STOPPED_WORK


def test_dispatch_starts_again_at_the_window_end(served, clock, monkeypatch):
    _write(_merge, "a")
    clock.now = WINDOW_END - 1
    assert _starts(monkeypatch, served, clock, {2: WINDOW_END}, auto_decompose=True) == ([2], "running")
    assert not _ran(served, range(2)) & STOPPED_WORK and STOPPED_WORK <= _ran(served, range(2, 4))


def test_dispatch_is_held_for_twenty_minutes_after_accept(served, clock, monkeypatch):
    clock.now = ACCEPTED
    _write(_decide, _write(_merge, "a")["batch"], "accepted")
    assert _reason(clock) == "accepted" and kanban_watchers._kanban_dispatch_allowed() is False
    clock.now = ACCEPTED + 20 * MINUTE - 1
    assert _starts(monkeypatch, served, clock, {2: ACCEPTED + 20 * MINUTE}) == ([2], "running")


@pytest.mark.parametrize("error", ["the rule raises", "the rule cannot be imported", "the zone data cannot be loaded"])
def test_an_error_in_the_due_hold_never_stops_dispatch(served, clock, monkeypatch, error):
    _write(_merge, "a")
    assert kanban_watchers._kanban_dispatch_allowed() is False
    _break(monkeypatch, "release_due_hold", error)
    assert kanban_watchers._kanban_dispatch_allowed() is True
    assert _starts(monkeypatch, served, clock, ticks=2) == ([0], "running")


@pytest.mark.parametrize("error", ["the rule raises", "the rule cannot be imported"])
@pytest.mark.parametrize("broken, other", [
    ("release_due_hold", "the journeys hold"), ("release_due_hold", "the owner pause"), ("journeys_hold", "the due hold"),
])
def test_an_error_in_one_hold_keeps_the_other(served, journeys, clock, monkeypatch, broken, other, error):
    {"the journeys hold": lambda: _result(journeys, "started", clock.now - 5 * MINUTE),
     "the owner pause": lambda: estop.engage("owner pause"), "the due hold": lambda: _write(_merge, "a")}[other]()
    _break(monkeypatch, broken, error)
    assert _starts(monkeypatch, served, clock, ticks=3) == ([], "ready")


def test_a_merge_inside_the_window_keeps_the_hold(served, clock, monkeypatch):
    first, later = _write(_merge, "a")["batch"], []
    steps = {1: lambda: later.append(_write(_merge, "b")["batch"]), 3: WINDOW_END - 1}
    assert _starts(monkeypatch, served, clock, steps) == ([], "ready")
    assert (later[0]["batch_id"], later[0]["version"]) == (first["batch_id"], first["version"] + 1)


def test_put_off_ends_the_due_hold(served, clock, monkeypatch):
    batch = _write(_merge, "a")["batch"]
    assert _starts(monkeypatch, served, clock, {2: lambda: _write(_decide, batch, "deferred")}) == ([2], "running")


def test_accept_inside_the_window_hands_over_without_a_gap(served, clock, monkeypatch):
    clock.now = accepted = WINDOW_END - 2 * MINUTE
    batch, seen = _write(_merge, "a")["batch"], []
    steps = {1: lambda: _write(_decide, batch, "accepted"), 2: WINDOW_END, 3: accepted + 20 * MINUTE - 1,
             4: accepted + 20 * MINUTE}
    assert _starts(monkeypatch, served, clock, steps, ticks=6, seen=seen) == ([4], "running")
    assert seen[:5] == ["due", "accepted", "accepted", "accepted", None]


@pytest.mark.parametrize("refused_at, reasons, start", [
    (DUE - 30 * MINUTE, ["accepted", "due", None], 2), (DUE - 2 * 60 * MINUTE, ["accepted", None, None], 1),
], ids=["inside the window", "outside the window"])
def test_a_refused_release_inside_the_window_holds_again(served, clock, monkeypatch, refused_at, reasons, start):
    clock.now = refused_at - 5 * MINUTE
    batch_id, seen = _write(_decide, _write(_merge, "a")["batch"], "accepted")["batch_id"], []
    def _refused():
        _write(release_ledger.begin_release, batch_id, prev=_commit("live"), new=_commit("a"))
        _write(release_ledger.finish_release, batch_id, outcome="refused")
    clock.now = refused_at
    assert _starts(monkeypatch, served, clock, {1: _refused, 2: WINDOW_END}, seen=seen) == ([start], "running")
    assert seen[:3] == reasons and [batch["state"] for batch in _write(release_ledger.list_batches)] == ["folded", "open"]


@pytest.mark.parametrize("first", ["the due hold", "the journeys hold"])
def test_both_holds_must_end(served, journeys, clock, monkeypatch, first):
    clock.now = WINDOW_END - 5 * MINUTE
    _write(_merge, "a")
    _result(journeys, "started", clock.now - 5 * MINUTE)
    ends = [WINDOW_END, lambda: _result(journeys, "passed", clock.now - 5 * MINUTE)]
    steps = {2: ends[0], 4: ends[1]} if first == "the due hold" else {2: ends[1], 4: ends[0]}
    assert _starts(monkeypatch, served, clock, steps, ticks=6) == ([4], "running")


def test_owner_pause_outlives_the_due_hold(served, clock, monkeypatch):
    _write(_merge, "a")
    seen, steps = [], {1: lambda: estop.engage("owner pause"), 2: WINDOW_END, 4: estop.disengage}
    assert _starts(monkeypatch, served, clock, steps, ticks=6, seen=seen) == ([4], "running")
    assert seen[1:3] == ["due", None]


def test_a_paused_project_stays_paused(served, clock, monkeypatch):
    kb.create_board(slug=PROJECT, name="Project")
    _card(PROJECT)
    for board in (PROJECT, kb.DEFAULT_BOARD):
        kb.write_board_metadata(board, dispatch_enabled=True)
    _write(_merge, "a")
    steps = {1: lambda: kb.write_board_metadata(PROJECT, dispatch_enabled=True, dispatch_paused_by_owner=True),
             2: WINDOW_END}
    assert _starts(monkeypatch, served, clock, steps, dispatch_require_board_activation=True) == ([2], "running")
    assert kb.read_board_metadata(PROJECT)["dispatch_paused_by_owner"] is True


@pytest.mark.parametrize("hold", ["accepted", "due"])
def test_running_workers_are_not_touched_by_the_due_hold(served, clock, monkeypatch, request, hold):
    clock.now = ACCEPTED if hold == "accepted" else DUE - 40 * MINUTE - 1  # 17:19:59 Vienna time
    batch = _write(_merge, "a")["batch"]
    worker = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    request.addfinalizer(lambda: worker.kill() or worker.wait())
    served.pid, task, seen = worker.pid, _card(), []
    def _hold_starts_after_the_claim(tick):
        if tick == 1:
            if hold == "accepted":
                _write(_decide, batch, "accepted")
            else:
                clock.now += 1  # 17:20 Vienna time
            seen.extend([_reason(clock), _task(task)])
    _run(monkeypatch, served, ticks=4, between_ticks=_hold_starts_after_the_claim)
    assert _started(served) == [(0, task)] and seen == [hold, _task(task)] and seen[1].status == "running"
    assert worker.poll() is None


MID_TICK = {"between two decompose jobs": 1, "before the first board": 2, "between two boards": 3}


@pytest.mark.parametrize("trigger, place", [*((t, p) for t in ("Accept", "17:20") for p in MID_TICK), (None, None)])
def test_a_hold_that_starts_mid_tick_starts_nothing_more(served, clock, monkeypatch, trigger, place):
    clock.now = DUE - 40 * MINUTE - 1  # 17:19:59 Vienna time
    batch = _write(_merge, "a")["batch"]
    kb.create_board(slug=PROJECT, name="Project")
    cards, steps, spawn = [_card(), _card(PROJECT)], [], kb._default_spawn
    def _step(done):  # the hold starts as a side effect of the step at `place`
        steps.append(done)
        if len(steps) == MID_TICK.get(place) and trigger == "Accept":
            _write(_decide, batch, "accepted")
        elif len(steps) == MID_TICK.get(place):
            clock.now += 1
    def _spawn(task, workspace, board=None):
        pid = spawn(task, workspace, board)
        _step(task.id)
        return pid
    monkeypatch.setattr(kb, "_default_spawn", _spawn)
    monkeypatch.setattr(kanban_decompose, "list_triage_ids", lambda *, tenant=None: ["t_one", "t_two"])
    monkeypatch.setattr(kanban_decompose, "decompose_task", lambda tid, author: _step(tid) or SimpleNamespace(ok=False, reason=""))
    _run(monkeypatch, served, ticks=1, auto_decompose=True, auto_decompose_per_tick=2)
    assert steps == ["t_one", "t_two", *cards][:MID_TICK.get(place)]
    assert _task(cards[0]).status == ("running" if cards[0] in steps else "ready")
