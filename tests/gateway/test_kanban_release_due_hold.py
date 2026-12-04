import subprocess
import sys
from datetime import tzinfo
from types import SimpleNamespace

import pytest

from agent import estop
from gateway import kanban_watchers
from hermes_cli import kanban_db as kb, kanban_decompose, release_due_hold, release_ledger
from tests.gateway.test_kanban_journeys_hold import MINUTE, PROJECT, STOPPED_WORK, _card, _ran, _result, _run, _started
from tests.gateway.test_kanban_journeys_hold import _task, journeys, served  # noqa: F401 (fixtures)
from tests.hermes_cli.test_release_due_hold import WINTER, _utc, _write, batch, clock  # noqa: F401 (fixtures)
from tests.hermes_cli.test_release_ledger import _begin, _decide, _finish, _merge

DUE, END = _utc(*WINTER[0], WINTER[1]), _utc(*WINTER[0], WINTER[1] + 1)  # 18:00 and 19:00 Vienna time
MID_TICK = {"between two decompose jobs": 1, "before the first board": 2, "between two boards": 3}

@pytest.fixture
def starts(served, clock, monkeypatch):  # gives a new card's start ticks and status, and the due reason per tick
    rule = release_due_hold.state  # kept before a test breaks it
    def _starts(steps=None, ticks=4, **kanban):  # before tick n, steps[n] is called or is the new time
        task, steps, reasons = _card(), steps or {}, []
        def _between(tick):
            if callable(steps.get(tick)):
                steps[tick]()
            elif tick in steps:
                clock.now = steps[tick]
            reasons.append(rule(clock.now)["reason"])
        _between(0)
        _run(monkeypatch, served, ticks=ticks, between_ticks=_between, **kanban)
        return [tick for tick, _ in _started(served)], _task(task).status, reasons[:ticks]
    return _starts
def _break(monkeypatch, rule, error):
    if error == "the rule raises":
        monkeypatch.setattr(f"hermes_cli.{rule}.state", lambda now: 1 / 0)
    elif error == "the zone data cannot be loaded":
        monkeypatch.setattr(release_ledger, "VIENNA", tzinfo())  # a zone without its data
    else:
        monkeypatch.delattr(f"hermes_cli.{rule}")
        monkeypatch.setitem(sys.modules, f"hermes_cli.{rule}", None)
def _hold(clock, batch, trigger):  # at 17:19:59 Vienna time
    if trigger == "Accept":
        _write(_decide, batch, "accepted")
    else:
        clock.now += 1

def test_dispatch_is_held_inside_the_due_window(starts, served, batch):
    assert starts(ticks=3, auto_decompose=True) == ([], "ready", ["due"] * 3)
    assert "reap_worker_zombies" in _ran(served, range(3)) and not _ran(served, range(3)) & STOPPED_WORK
def test_dispatch_starts_again_at_the_window_end(starts, served, batch):
    assert starts({2: END}, auto_decompose=True) == ([2], "running", ["due", "due", None, None])
    assert not _ran(served, range(2)) & STOPPED_WORK and STOPPED_WORK <= _ran(served, range(2, 4))
def test_dispatch_is_held_for_twenty_minutes_after_accept(starts, clock, batch):
    _write(_decide, batch, "accepted")
    assert starts({2: clock.now + 20 * MINUTE}) == ([2], "running", ["accepted", "accepted", None, None])
@pytest.mark.parametrize("error", ["the rule raises", "the rule cannot be imported", "the zone data cannot be loaded"])
def test_an_error_in_the_due_hold_never_stops_dispatch(starts, monkeypatch, batch, error):
    _break(monkeypatch, "release_due_hold", error)
    assert starts(ticks=2)[:2] == ([0], "running")
@pytest.mark.parametrize("error", ["the rule raises", "the rule cannot be imported"])
@pytest.mark.parametrize("broken, other", [("release_due_hold", "the journeys hold"),
                                           ("release_due_hold", "the owner pause"), ("journeys_hold", "the due hold")])
def test_an_error_in_one_hold_keeps_the_other(starts, journeys, clock, monkeypatch, broken, other, error):
    {"the journeys hold": lambda: _result(journeys, "started", clock.now - 5 * MINUTE),
     "the owner pause": lambda: estop.engage("owner pause"), "the due hold": lambda: _write(_merge, "a")}[other]()
    _break(monkeypatch, broken, error)
    assert starts(ticks=3)[:2] == ([], "ready")
def test_a_merge_inside_the_window_keeps_the_hold(starts, batch):
    assert starts({1: lambda: _write(_merge, "b"), 3: END}) == ([3], "running", ["due", "due", "due", None])
    assert [each["version"] for each in _write(release_ledger.list_batches)] == [batch["version"] + 1]
def test_put_off_ends_the_due_hold(starts, batch):
    assert starts({2: lambda: _write(_decide, batch, "deferred")}) == ([2], "running", ["due", "due", None, None])
def test_accept_inside_the_window_hands_over_without_a_gap(starts, batch):
    steps = {0: END - 2 * MINUTE, 1: lambda: _write(_decide, batch, "accepted"), 2: END, 3: END + 18 * MINUTE}
    assert starts(steps) == ([3], "running", ["due", "accepted", "accepted", None])
@pytest.mark.parametrize("refused_at, start, reasons", [(DUE - 30 * MINUTE, [2], ["accepted", "due", None, None]),
                                                        (DUE - 2 * 60 * MINUTE, [1], ["accepted", None, None, None])],
                         ids=["inside the window", "outside the window"])
def test_a_refused_release_inside_the_window_holds_again(starts, clock, batch, refused_at, start, reasons):
    clock.now = refused_at
    _write(_begin, accepted := _write(_decide, batch, "accepted"))
    assert starts({1: lambda: _write(_finish, accepted, "refused"), 2: END}) == (start, "running", reasons)
    assert [each["state"] for each in _write(release_ledger.list_batches)] == ["folded", "open"]
@pytest.mark.parametrize("first", [0, 1], ids=["the due hold", "the journeys hold"])
def test_both_holds_must_end(starts, journeys, clock, batch, first):
    clock.now = END - 5 * MINUTE
    _result(journeys, "started", clock.now - 5 * MINUTE)
    ends = [END, lambda: _result(journeys, "passed", clock.now - 5 * MINUTE)]
    assert starts({1: ends[first], 2: ends[1 - first]})[:2] == ([2], "running")
def test_owner_pause_outlives_the_due_hold(starts, batch):
    steps = {1: lambda: estop.engage("owner pause"), 2: END, 3: estop.disengage}
    assert starts(steps) == ([3], "running", ["due", "due", None, None])
def test_a_paused_project_stays_paused(starts, batch):
    kb.create_board(slug=PROJECT, name="Project")
    _card(PROJECT)
    kb.write_board_metadata(kb.DEFAULT_BOARD, dispatch_enabled=True)
    pause = lambda: kb.write_board_metadata(PROJECT, dispatch_enabled=True, dispatch_paused_by_owner=True)
    assert starts({1: pause, 2: END}, dispatch_require_board_activation=True)[:2] == ([2], "running")
    assert kb.read_board_metadata(PROJECT)["dispatch_paused_by_owner"] is True
@pytest.mark.parametrize("trigger, reason", [("Accept", "accepted"), ("17:20", "due")])
def test_running_workers_are_not_touched_by_the_due_hold(starts, served, clock, batch, request, trigger, reason):
    served.pid = (worker := subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])).pid
    request.addfinalizer(lambda: worker.kill() or worker.wait())
    steps = {0: DUE - 40 * MINUTE - 1, 1: lambda: _hold(clock, batch, trigger)}
    assert starts(steps) == ([0], "running", [None, reason, reason, reason]) and worker.poll() is None
@pytest.mark.parametrize("trigger, place", [*((t, p) for t in ("Accept", "17:20") for p in MID_TICK), (None, None)])
def test_a_hold_that_starts_mid_tick_starts_nothing_more(served, clock, batch, monkeypatch, trigger, place):
    clock.now = DUE - 40 * MINUTE - 1  # 17:19:59 Vienna time
    kb.create_board(slug=PROJECT, name="Project")
    cards, steps, spawn = [_card(), _card(PROJECT)], [], kb._default_spawn
    def _step(done):  # the hold starts as a side effect of the step at `place`
        steps.append(done)
        if len(steps) == MID_TICK.get(place):
            _hold(clock, batch, trigger)
    monkeypatch.setattr(kb, "_default_spawn", lambda task, *rest, **kw: _step(task.id) or spawn(task, *rest, **kw))
    monkeypatch.setattr(kanban_decompose, "list_triage_ids", lambda *, tenant=None: ["t_one", "t_two"])
    monkeypatch.setattr(kanban_decompose, "decompose_task",
                        lambda tid, author: _step(tid) or SimpleNamespace(ok=False, reason=""))
    _run(monkeypatch, served, ticks=1, auto_decompose=True, auto_decompose_per_tick=2)
    assert steps == ["t_one", "t_two", *cards][:MID_TICK.get(place)]
    assert _task(cards[0]).status == ("running" if cards[0] in steps else "ready")
def test_an_accept_that_commits_during_the_admission_check_keeps_the_hold(clock, batch, monkeypatch):
    decided, connect = [], release_due_hold.sqlite3.connect
    def _connect(*args, **kwargs):  # as the rule first opens the record, the owner's Accept commits a second later
        if not decided:
            clock.now += 1
            decided.append(_write(_decide, batch, "accepted")["decided_at"])
        return connect(*args, **kwargs)
    monkeypatch.setattr(release_due_hold, "sqlite3", SimpleNamespace(connect=_connect))
    assert kanban_watchers._kanban_dispatch_allowed() is False
    assert release_due_hold.state(clock.time) == {"active": True, "reason": "accepted",
                                                  "latest_end": decided[0] + 20 * MINUTE}
