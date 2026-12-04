import sqlite3
import time
from contextlib import closing
from datetime import datetime, timezone

import pytest

from hermes_cli import kanban_db as kb, release_due_hold, release_ledger
from hermes_constants import get_default_hermes_root
from tests.gateway.test_kanban_journeys_hold import _Clock
from tests.hermes_cli.test_release_ledger import _decide, _first_schema_store, _merge

MINUTE, NO_HOLD, DUE_EDGES = 60, {"active": False, "reason": None, "latest_end": None}, [None, "due", "due", None]
WINTER, SUMMER = ((2026, 12, 4), 17), ((2026, 7, 15), 16)  # a day and the UTC hour of its 18:00 Vienna time
TO_SUMMER_TIME, TO_WINTER_TIME = ((2026, 3, 29), 16), ((2026, 10, 25), 17)

def _utc(*moment):
    return int(datetime(*moment, tzinfo=timezone.utc).timestamp())
def _held(reason, latest_end):
    return {"active": True, "reason": reason, "latest_end": latest_end}
def _edges(day):  # the reasons at 17:19:59, 17:20, 18:59:59 and 19:00 Vienna time on that day
    end = _utc(*day[0], day[1] + 1)
    answers = [release_due_hold.state(moment) for moment in (end - 100 * MINUTE - 1, end - 100 * MINUTE, end - 1, end)]
    assert all(answer in (NO_HOLD, _held("due", end)) for answer in answers)
    return [answer["reason"] for answer in answers]
def _asked(now):  # the rule's answer, the same from a clock, at once, leaving each file under the root as it was
    root = get_default_hermes_root()
    files = lambda: {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in root.rglob("*") if path.is_file()}
    before, started, answer = files(), time.monotonic(), release_due_hold.state(now)
    assert release_due_hold.state(lambda: now) == answer and time.monotonic() - started < 2 and files() == before
    return answer
@pytest.fixture
def clock(monkeypatch):
    clock = _Clock(_utc(*WINTER[0], 16, 30))  # 17:30 Vienna time, inside the due window
    for module in ("hermes_cli.release_ledger", "gateway.kanban_watchers"):  # the gateway tests share it
        monkeypatch.setattr(f"{module}.time", clock)
    return clock
@pytest.fixture
def batch(clock):
    return _write(_merge, "a")["batch"]
def _write(step, *args, **kwargs):
    with closing(release_ledger.connect()) as conn:
        return step(conn, *args, **kwargs)
def _change(sql):
    _write(lambda conn: conn.executescript(f"PRAGMA ignore_check_constraints = ON; {sql}"))

def test_no_record_never_holds(clock):
    assert _asked(clock.now) == NO_HOLD and _edges(WINTER) == [None] * 4
@pytest.mark.parametrize("day", [WINTER, SUMMER], ids=["winter", "summer"])
def test_open_batch_holds_inside_the_due_window_only(batch, day):
    assert _edges(day) == DUE_EDGES
def test_deferred_or_empty_batch_never_holds(batch):
    _write(_decide, batch, "deferred")
    assert _edges(WINTER) == [None] * 4
    _change("UPDATE release_batches SET state = 'open'; DELETE FROM release_members")
    assert _edges(WINTER) == [None] * 4
@pytest.mark.parametrize("state, held", [("accepted", 2), ("releasing", 2),
                                         ("failed", 0), ("released", 0), ("folded", 0)])
def test_accept_holds_for_twenty_minutes_from_the_decision(clock, batch, state, held):
    _write(_decide, batch, "accepted")
    _change(f"UPDATE release_batches SET state = '{state}'")
    answers = [release_due_hold.state(clock.now + offset) for offset in (0, 20 * MINUTE - 1, 20 * MINUTE)]
    assert answers == [_held("accepted", clock.now + 20 * MINUTE)] * held + [NO_HOLD] * (3 - held)
@pytest.mark.parametrize("decided_at", ["decided_at + 120", "NULL", "decided_at + 0.5", "''", "-decided_at", "0",
                                        "'１７９６４０１８００'", "decided_at || char(0)"])  # 17:30, full-width digits
def test_a_future_or_missing_decision_time_never_holds(clock, batch, decided_at):
    _write(_decide, batch, "accepted")
    _change(f"UPDATE release_batches SET decided_at = {decided_at}")
    assert _asked(clock.now + MINUTE) == NO_HOLD
@pytest.mark.parametrize("day", [TO_SUMMER_TIME, TO_WINTER_TIME], ids=["to summer time", "to winter time"])
def test_daylight_saving_days_use_vienna_time(batch, day):
    assert _edges(day) == DUE_EDGES
def test_the_hold_never_exceeds_its_bounds(batch):
    for day, hour in (WINTER, SUMMER, TO_SUMMER_TIME, TO_WINTER_TIME):
        moments = range(_utc(*day), _utc(*day) + 24 * 60 * MINUTE, MINUTE)
        for order in (moments, reversed(moments)):  # the second sweep is a clock that jumps back
            held = {now: answer for now in order if (answer := release_due_hold.state(now))["active"]}
            assert len(held) == 100 and {answer["latest_end"] for answer in held.values()} == {_utc(*day, hour + 1)}
DAMAGES = {  # each gets the record's path and an idle writer on it
    "not a database": lambda path, writer: path.write_bytes(b"not a database " * 100),
    "damaged pages": lambda path, writer: path.write_bytes(path.read_bytes()[:100].ljust(path.stat().st_size, b"\0")),
    "an empty file": lambda path, writer: path.write_bytes(b""),
    "busy": lambda path, writer: writer.execute("BEGIN EXCLUSIVE"),
}
@pytest.mark.parametrize("damage", DAMAGES)
def test_an_unreadable_or_busy_record_gives_no_hold_without_waiting(clock, batch, monkeypatch, damage):
    path, timeouts, connect = release_ledger.ledger_path(), [], sqlite3.connect
    def _connect(*args, **kwargs):  # the rule's connection, with the busy timeout it reads
        timeouts.append((conn := connect(*args, **kwargs)).execute("PRAGMA busy_timeout").fetchone()[0])
        return conn
    with closing(connect(path, isolation_level=None)) as writer:
        DAMAGES[damage](path, writer)
        monkeypatch.setattr(release_due_hold.sqlite3, "connect", _connect)
        assert _asked(clock.now) == NO_HOLD and timeouts == [0, 0]  # one connection for the number, one for the clock
def test_the_rule_writes_nothing(clock, batch):
    assert _asked(clock.now) == _held("due", _utc(*WINTER[0], 18))
    for now in (-1, 0, lambda: 1 / 0, lambda: None, lambda: "", lambda: "１７９６４０１８００", lambda: f"{clock.now}\0"):
        assert _asked(now) == NO_HOLD  # a time before the record, or a clock that raises or gives no usable time
    release_ledger.ledger_path().unlink()
    _first_schema_store(release_ledger.ledger_path())  # the first build's record: batch 1 accepted at 1759500100
    assert _asked(1759500100 + MINUTE) == _held("accepted", 1759500100 + 20 * MINUTE)
@pytest.mark.parametrize("sql", ["DROP TABLE release_members", "ALTER TABLE release_batches DROP COLUMN decided_at"] + [
    f"UPDATE release_batches SET state = {state}" for state in ("'waiting'", "''", "'open' || char(0)", "'öpen'")])
def test_an_unknown_record_never_holds(clock, batch, sql):
    _change(sql)
    assert _asked(clock.now) == NO_HOLD
def test_a_worker_environment_still_reads_the_root_record(batch, monkeypatch):
    root = get_default_hermes_root()
    env = {"HERMES_KANBAN_DB": kb.kanban_db_path("proj"), "HERMES_KANBAN_BOARD": "proj", "HERMES_KANBAN_TASK": "t_1"}
    for name, value in {**env, "HERMES_HOME": root / "profiles" / "worker"}.items():
        monkeypatch.setenv(name, str(value))
    assert get_default_hermes_root() == root and _edges(WINTER) == DUE_EDGES
