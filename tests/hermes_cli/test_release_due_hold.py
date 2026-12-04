"""The release due hold rule, ``release_due_hold.state(now)``: it reads the root release record and writes nothing."""
import shutil
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from datetime import datetime, timezone

import pytest

from hermes_cli import kanban_db as kb, release_due_hold, release_ledger
from hermes_constants import get_default_hermes_root
from tests.gateway.test_kanban_journeys_hold import _Clock
from tests.hermes_cli.test_release_ledger import _decide, _first_schema_store, _merge

MINUTE, NO_HOLD, DUE_EDGES = 60, {"active": False, "reason": None, "latest_end": None}, [None, "due", "due", None]
WINTER, SUMMER = ((2026, 12, 4), 17), ((2026, 7, 15), 16)  # each day with the UTC hour of 18:00 Vienna time on it
TO_SUMMER_TIME, TO_WINTER_TIME = ((2026, 3, 29), 16), ((2026, 10, 25), 17)
DECIDED = 1796378400  # 11:00 Vienna time on the winter day, far from the due window


def _utc(*moment):
    return int(datetime(*moment, tzinfo=timezone.utc).timestamp())


def _held(reason, latest_end):
    return {"active": True, "reason": reason, "latest_end": latest_end}


def _edges(day):
    """The reasons at 17:19:59, 17:20:00, 18:59:59 and 19:00:00 Vienna time on ``day``; a due hold ends at 19:00."""
    start, end = _utc(*day[0], day[1] - 1, 20), _utc(*day[0], day[1] + 1, 0)
    answers = [release_due_hold.state(moment) for moment in (start - 1, start, end - 1, end)]
    assert all(answer in (NO_HOLD, _held("due", end)) for answer in answers)
    return [answer["reason"] for answer in answers]


def _tree(folder):
    return {str(path.relative_to(folder)): path.is_file() and (path.read_bytes(), path.stat().st_mtime_ns)
            for path in sorted(folder.rglob("*"))}


def _asked(now):
    """The rule's answer at ``now``, given at once and with nothing written."""
    root, asked = get_default_hermes_root(), time.monotonic()
    before, answer = _tree(root), release_due_hold.state(now)
    assert time.monotonic() - asked < 2 and _tree(root) == before
    return answer


@pytest.fixture
def clock(monkeypatch):
    """The release record's writers stamp this clock's time, first 17:30 Vienna time on the winter day."""
    clock = _Clock(_utc(*WINTER[0], 16, 30))
    monkeypatch.setattr(release_ledger, "time", clock)
    return clock


def _write(step, *args, **kwargs):
    with closing(release_ledger.connect()) as conn:
        return step(conn, *args, **kwargs)


def _change(sql, path=None):
    """Change the record as none of its writers would."""
    with closing(sqlite3.connect(path or release_ledger.ledger_path(), isolation_level=None)) as conn:
        conn.executescript(f"PRAGMA ignore_check_constraints = ON; {sql}")


def test_no_record_never_holds(clock):
    assert _asked(clock.now) == NO_HOLD and _edges(WINTER) == [None] * 4


@pytest.mark.parametrize("day", [WINTER, SUMMER], ids=["winter", "summer"])
def test_open_batch_holds_inside_the_due_window_only(clock, day):
    _write(_merge, "a")
    assert _edges(day) == DUE_EDGES


def test_deferred_or_empty_batch_never_holds(clock):
    _write(_decide, _write(_merge, "a")["batch"], "deferred")
    _write(_merge, "b")  # a put-off batch keeps growing and stays put off
    assert _edges(WINTER) == [None] * 4
    _change("UPDATE release_batches SET state = 'open'")
    assert _edges(WINTER) == DUE_EDGES
    _change("DELETE FROM release_members")
    assert _edges(WINTER) == [None] * 4


@pytest.mark.parametrize("state, held", [
    ("accepted", True), ("releasing", True), ("failed", False), ("released", False), ("folded", False)])
def test_accept_holds_for_twenty_minutes_from_the_decision(clock, state, held):
    clock.now, end = DECIDED, DECIDED + 20 * MINUTE
    _write(_decide, _write(_merge, "a")["batch"], "accepted")
    _change(f"UPDATE release_batches SET state = '{state}'")
    answers = [release_due_hold.state(moment) for moment in (DECIDED - 1, DECIDED, end - 1, end)]
    assert answers == [NO_HOLD, *[_held("accepted", end) if held else NO_HOLD] * 2, NO_HOLD]


@pytest.mark.parametrize("decided_at, now", [
    *((sql, DECIDED + MINUTE) for sql in ("decided_at + 120", "NULL", "decided_at + 0.5", "'yesterday'", "''",
                                          "'１７９６３７８４００'", "CAST(decided_at AS TEXT) || char(0)",
                                          "CAST(decided_at AS BLOB)", "-decided_at", "0")),
    *(("decided_at", now) for now in (None, "17:30", float("nan"), float("inf"), -1, 0))])
def test_a_future_or_missing_decision_time_never_holds(clock, decided_at, now):
    clock.now = DECIDED
    _write(_decide, _write(_merge, "a")["batch"], "accepted")
    assert release_due_hold.state(DECIDED + MINUTE) == _held("accepted", DECIDED + 20 * MINUTE)
    _change(f"UPDATE release_batches SET decided_at = {decided_at}")
    assert _asked(now) == NO_HOLD


@pytest.mark.parametrize("day", [TO_SUMMER_TIME, TO_WINTER_TIME], ids=["to summer time", "to winter time"])
def test_daylight_saving_days_use_vienna_time(clock, day):
    _write(_merge, "a")
    assert _edges(day) == DUE_EDGES


def test_the_hold_never_exceeds_its_bounds(clock):
    _write(_merge, "a")
    for date, hour in (WINTER, SUMMER, TO_SUMMER_TIME, TO_WINTER_TIME):
        minutes, end = range(_utc(*date, 0, 0), _utc(*date, 23, 59) + 1, MINUTE), _utc(*date, hour + 1, 0)
        for order in (minutes, reversed(minutes)):  # and backwards, as after a clock jump: nothing is stored
            answers = {moment: release_due_hold.state(moment) for moment in order}
            assert {moment: answer for moment, answer in answers.items() if answer["active"]} == {
                moment: _held("due", end) for moment in range(end - 100 * MINUTE, end, MINUTE)}


CRASHING_WRITER = (  # writes after its open and dies before its commit: its journal stays behind, hot
    "import os, sqlite3, sys; conn = sqlite3.connect(sys.argv[1]); conn.executescript('PRAGMA cache_size = 1; BEGIN; "
    "UPDATE release_batches SET decided_at = 0; CREATE TABLE filler AS SELECT randomblob(2000000)'); os._exit(1)")
DAMAGES = {  # each gets the record's path and an idle writer on it
    "not a database": lambda path, _: path.write_bytes(b"this is no SQLite database\n" * 64),
    "damaged pages": lambda path, _: path.write_bytes(path.read_bytes()[:100].ljust(path.stat().st_size, b"\xff")),
    "an empty file": lambda path, _: path.write_bytes(b""),
    "a dangling link": lambda path, _: path.unlink() or path.symlink_to(path.parent / "gone.db"),
    "busy": lambda _, writer: writer.execute("BEGIN EXCLUSIVE"),  # a rollback journal: no reader gets in
    "a write that fails after its open": lambda path, _: subprocess.run([sys.executable, "-c", CRASHING_WRITER, path]),
}


@pytest.mark.parametrize("damage", DAMAGES)
def test_an_unreadable_or_busy_record_gives_no_hold_without_waiting(clock, monkeypatch, damage):
    _write(_merge, "a")
    path, timeouts, connect = release_ledger.ledger_path(), [], sqlite3.connect
    writer = connect(path, isolation_level=None)
    DAMAGES[damage](path, writer)
    def _spy(*args, **kwargs):
        conn = connect(*args, **kwargs)
        timeouts.append(conn.execute("PRAGMA busy_timeout").fetchone()[0])
        return conn
    monkeypatch.setattr(release_due_hold.sqlite3, "connect", _spy)
    assert _asked(clock.now) == NO_HOLD and set(timeouts) <= {0} and (damage != "busy" or timeouts == [0])
    assert path.with_name(f"{path.name}-journal").exists() == (damage == "a write that fails after its open")
    writer.close()


@pytest.mark.parametrize("decision, reason", [
    (None, "due"), ("accepted", "accepted"), ("deferred", None), ("the first build's record", "accepted")])
def test_the_rule_writes_nothing(clock, decision, reason):
    if decision == "the first build's record":  # batch 1 accepted at 1759500100, batch 2 put off
        clock.now = 1759500100 + MINUTE
        _first_schema_store(release_ledger.ledger_path())
    elif decision:
        _write(_decide, _write(_merge, "a")["batch"], decision)
    else:
        _write(_merge, "a")
    assert _asked(clock.now)["reason"] == reason
    assert list(_tree(release_ledger.ledger_path().parent)) == [release_ledger.STORE_NAME]  # no -wal or -journal file


@pytest.mark.parametrize("sql", [
    "DROP TABLE release_batches", "DROP TABLE release_members", "ALTER TABLE release_batches DROP COLUMN decided_at",
    *(f"UPDATE release_batches SET state = {state}" for state in ("'waiting'", "''", "'open' || char(0)", "'öpen'")),
    "UPDATE release_members SET batch_id = batch_id + 1"])
def test_an_unknown_record_never_holds(clock, sql):
    _write(_merge, "a")
    assert release_due_hold.state(clock.now)["reason"] == "due"
    _change(sql)
    assert _asked(clock.now) == NO_HOLD


@pytest.mark.parametrize("home", [None, "Wörk ?#% 家"], ids=["root home", "multibyte root home"])
def test_a_worker_environment_still_reads_the_root_record(clock, monkeypatch, tmp_path, home):
    if home:
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / home))
    root = get_default_hermes_root()
    _write(_merge, "a")  # at the root, through the record's own writers
    kb.create_board(slug="proj", name="Proj")
    board_db, profile = kb.kanban_db_path("proj"), root / "profiles" / "worker"
    for decoy in (profile / "kanban" / release_ledger.STORE_NAME, board_db.parent / release_ledger.STORE_NAME):
        decoy.parent.mkdir(parents=True, exist_ok=True)  # a record without changes: read, it would give no hold
        shutil.copyfile(release_ledger.ledger_path(), decoy)
        _change("DELETE FROM release_members", decoy)
    worker = {"HERMES_HOME": profile, "HERMES_KANBAN_DB": board_db, "HERMES_KANBAN_BOARD": "proj", "HERMES_KANBAN_TASK": "t"}
    for name, value in worker.items():
        monkeypatch.setenv(name, str(value))
    assert get_default_hermes_root() == root and _edges(WINTER) == DUE_EDGES
