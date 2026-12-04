"""The release due hold rule: ``hermes_cli.release_due_hold.state(now)``.

While a batch waits and is not put off, new work waits from 17:20 Vienna time
until the end of the 18:00 due hour, and for 20 minutes after the owner's
Accept. The rule reads only the release record at the kanban root, writes
nothing and never raises: any error gives no hold.
"""

from __future__ import annotations

import os
import shutil
import sqlite3
import subprocess
import sys
import time
import zoneinfo
from datetime import datetime, timezone, tzinfo

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import release_due_hold, release_ledger
from hermes_constants import get_default_hermes_root
from tests.gateway.test_kanban_journeys_hold import _Clock
from tests.hermes_cli.test_release_ledger import _commit, _decide, _first_schema_store, _merge

MINUTE = 60
NO_HOLD = {"active": False, "reason": None, "latest_end": None}
# Days, each with the UTC hour of 18:00 Vienna time: winter, summer, and the two days the clocks change.
WINTER, SUMMER = ((2026, 12, 4), 17), ((2026, 7, 15), 16)
TO_SUMMER_TIME, TO_WINTER_TIME = ((2026, 3, 29), 16), ((2026, 10, 25), 17)


def _utc(*moment):
    return int(datetime(*moment, tzinfo=timezone.utc).timestamp())


def _window(day):
    """17:20 and 19:00 Vienna time on ``day``, worked out in UTC alone."""
    date, due_hour = day
    return _utc(*date, due_hour - 1, 20), _utc(*date, due_hour + 1, 0)


def _held(reason, latest_end):
    return {"active": True, "reason": reason, "latest_end": latest_end}


def _edges(day):
    """The answers at 17:19:59, 17:20:00, 18:59:59 and 19:00:00 Vienna time on ``day``."""
    start, end = _window(day)
    return [release_due_hold.state(moment) for moment in (start - 1, start, end - 1, end)]


def _due_edges(day):
    end = _window(day)[1]
    return [NO_HOLD, _held("due", end), _held("due", end), NO_HOLD]


@pytest.fixture
def clock(monkeypatch):
    """The release record's own writers stamp this clock's time, first 17:30 Vienna time on the winter day."""
    at = _Clock(_window(WINTER)[0] + 10 * MINUTE)
    monkeypatch.setattr(release_ledger, "time", at)
    return at


def _write(step, *args, **kwargs):
    """One step of the release record's own writers."""
    conn = release_ledger.connect()
    try:
        return step(conn, *args, **kwargs)
    finally:
        conn.close()


def _change(sql):
    """Change the record as none of its writers would."""
    conn = sqlite3.connect(release_ledger.ledger_path())
    try:
        conn.execute("PRAGMA ignore_check_constraints = ON")
        with conn:
            conn.execute(sql)
    finally:
        conn.close()


def _tree(root):
    """Every path under ``root``, with the bytes and the modification time of each file."""
    return {
        str(path.relative_to(root)): (path.read_bytes(), path.stat().st_mtime_ns) if path.is_file() else None
        for path in sorted(root.rglob("*"))
    }


def test_no_record_never_holds(clock):
    before = _tree(get_default_hermes_root())
    assert not os.path.lexists(release_ledger.ledger_path())
    assert release_due_hold.state(clock.now) == NO_HOLD
    assert _tree(get_default_hermes_root()) == before


@pytest.mark.parametrize("day", [WINTER, SUMMER], ids=["winter", "summer"])
def test_open_batch_holds_inside_the_due_window_only(clock, day):
    _write(_merge, "a")
    assert _edges(day) == _due_edges(day)


def test_deferred_or_empty_batch_never_holds(clock):
    _write(_decide, _write(_merge, "a")["batch"], "deferred")
    assert release_due_hold.state(clock.now) == NO_HOLD
    _write(_merge, "b")  # a put-off batch keeps growing and stays put off
    assert release_due_hold.state(clock.now) == NO_HOLD

    _change("UPDATE release_batches SET state = 'open'")
    assert release_due_hold.state(clock.now) == _held("due", _window(WINTER)[1])
    _change("DELETE FROM release_members")
    assert release_due_hold.state(clock.now) == NO_HOLD


@pytest.mark.parametrize("releasing", [False, True], ids=["accepted", "releasing"])
def test_accept_holds_for_twenty_minutes_from_the_decision(clock, releasing):
    clock.now = _utc(2026, 12, 4, 10, 0)  # 11:00 Vienna time, far from the due window
    batch = _write(_decide, _write(_merge, "a")["batch"], "accepted")
    if releasing:
        _write(release_ledger.begin_release, batch["batch_id"], prev=_commit("live"), new=_commit("a"))
    end = clock.now + 20 * MINUTE
    assert batch["decided_at"] == clock.now
    moments = (clock.now - 1, clock.now, end - 1, end)
    assert [release_due_hold.state(moment) for moment in moments] == [
        NO_HOLD, _held("accepted", end), _held("accepted", end), NO_HOLD
    ]


@pytest.mark.parametrize("batch_state, reason", [
    ("open", "due"), ("deferred", None), ("accepted", "accepted"), ("releasing", "accepted"),
    ("failed", None), ("released", None), ("folded", None),
])
def test_each_batch_state_gives_its_answer(clock, batch_state, reason):
    _write(_decide, _write(_merge, "a")["batch"], "accepted")  # at 17:30, inside the due window
    _change(f"UPDATE release_batches SET state = '{batch_state}'")
    end = {"due": _window(WINTER)[1], "accepted": clock.now + 20 * MINUTE, None: None}[reason]
    assert release_due_hold.state(clock.now + MINUTE) == {"active": bool(reason), "reason": reason, "latest_end": end}


UNUSABLE_DECISION_TIMES = {
    "later than now": "decided_at + 120",
    "missing": "NULL",
    "not whole": "decided_at + 0.5",
    "text": "'yesterday'",
    "empty text": "''",
    "multibyte digits": "'１７６４８４８６００'",
    "a NUL after the number": "CAST(decided_at AS TEXT) || char(0)",
    "a blob": "CAST(decided_at AS BLOB)",
    "negative": "-decided_at",
    "zero": "0",
}


@pytest.mark.parametrize("decided_at", UNUSABLE_DECISION_TIMES)
def test_a_future_or_missing_decision_time_never_holds(clock, decided_at):
    clock.now = _utc(2026, 12, 4, 10, 0)
    _write(_decide, _write(_merge, "a")["batch"], "accepted")
    assert release_due_hold.state(clock.now + MINUTE) == _held("accepted", clock.now + 20 * MINUTE)
    _change(f"UPDATE release_batches SET decided_at = {UNUSABLE_DECISION_TIMES[decided_at]}")
    assert release_due_hold.state(clock.now + MINUTE) == NO_HOLD


@pytest.mark.parametrize("day", [TO_SUMMER_TIME, TO_WINTER_TIME], ids=["to summer time", "to winter time"])
def test_daylight_saving_days_use_vienna_time(clock, day):
    _write(_merge, "a")
    assert _edges(day) == _due_edges(day)


def _sweep(date, order=1):
    """The answer at each minute of the UTC day ``date``, asked in time order or backwards."""
    minutes = range(_utc(*date, 0, 0), _utc(*date, 0, 0) + 24 * 60 * MINUTE, MINUTE)
    return {moment: release_due_hold.state(moment) for moment in minutes[::order]}


def test_the_hold_never_exceeds_its_bounds(clock):
    _write(_merge, "a")
    for day in (WINTER, SUMMER, TO_SUMMER_TIME, TO_WINTER_TIME):
        held = {moment: answer for moment, answer in _sweep(day[0]).items() if answer["active"]}
        assert len(held) == 100
        assert {answer["reason"] for answer in held.values()} == {"due"}
        assert all(moment < answer["latest_end"] == _window(day)[1] for moment, answer in held.items())
    # Nothing is stored between two answers: a clock that runs backwards gets the same answers.
    assert _sweep(WINTER[0], -1) == _sweep(WINTER[0])

    _write(_decide, _write(_merge, "b")["batch"], "accepted")  # at 17:30, with no batch waiting after it
    held = {moment: answer for moment, answer in _sweep(WINTER[0]).items() if answer["active"]}
    assert len(held) == 20
    assert all(answer == _held("accepted", clock.now + 20 * MINUTE) for answer in held.values())


@pytest.mark.parametrize("damage", ["a folder", "not a database", "damaged pages", "an empty file", "a dangling link", "busy"])
def test_an_unreadable_or_busy_record_gives_no_hold_without_waiting(clock, monkeypatch, damage):
    # The dispatcher asks the rule on the gateway event loop: a record that a
    # writer holds gives no hold at once and is never waited for.
    _write(_merge, "a")
    assert release_due_hold.state(clock.now)["active"]
    path = release_ledger.ledger_path()
    writer = sqlite3.connect(path, isolation_level=None)
    if damage == "busy":
        writer.execute("BEGIN EXCLUSIVE")  # the record keeps a rollback journal: no reader gets in
    elif damage == "damaged pages":
        path.write_bytes(path.read_bytes()[:100] + b"\xff" * (path.stat().st_size - 100))
    else:
        path.unlink()
        if damage == "a folder":
            path.mkdir()
        elif damage == "not a database":
            path.write_bytes(b"this is no SQLite database\n" * 64)
        elif damage == "an empty file":
            path.write_bytes(b"")
        else:
            path.symlink_to(path.parent / "gone.db")
    real_connect, busy_timeouts = sqlite3.connect, []

    def _spy(*args, **kwargs):
        conn = real_connect(*args, **kwargs)
        busy_timeouts.append(conn.execute("PRAGMA busy_timeout").fetchone()[0])
        return conn

    before = _tree(path.parent)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(release_due_hold.sqlite3, "connect", _spy)
            asked = time.monotonic()
            assert release_due_hold.state(clock.now) == NO_HOLD
            assert time.monotonic() - asked < 2
    finally:
        writer.close()
    assert set(busy_timeouts) <= {0} and (damage != "busy" or busy_timeouts == [0])
    assert _tree(path.parent) == before


# A writer that opened the record and dies before its commit: its journal stays behind, hot.
_CRASHING_WRITER = """
import os, sqlite3, sys
conn = sqlite3.connect(sys.argv[1], isolation_level=None)
conn.execute("PRAGMA cache_size = 1")
conn.execute("BEGIN IMMEDIATE")
conn.execute("UPDATE release_batches SET state = 'accepted', decided_at = 0")
conn.execute("CREATE TABLE filler (text)")
conn.executemany("INSERT INTO filler VALUES (?)", [("x" * 1000,)] * 2000)
os._exit(1)
"""


def test_a_write_that_fails_after_its_open_gives_no_hold_until_a_writer_rolls_it_back(clock):
    _write(_merge, "a")
    path = release_ledger.ledger_path()
    subprocess.run([sys.executable, "-c", _CRASHING_WRITER, str(path)], check=False)
    assert path.with_name(f"{path.name}-journal").exists()

    before = _tree(path.parent)
    assert release_due_hold.state(clock.now) == NO_HOLD
    assert _tree(path.parent) == before  # the rule never rolls the journal back itself
    _write(release_ledger.list_batches)
    assert release_due_hold.state(clock.now) == _held("due", _window(WINTER)[1])


@pytest.mark.parametrize("decision, reason", [(None, "due"), ("accepted", "accepted"), ("deferred", None)])
def test_the_rule_writes_nothing(clock, decision, reason):
    batch = _write(_merge, "a")["batch"]
    if decision:
        _write(_decide, batch, decision)
    folder = release_ledger.ledger_path().parent
    before = _tree(folder)
    assert release_due_hold.state(clock.now)["reason"] == reason
    assert _tree(folder) == before  # the same bytes and modification time,
    assert list(before) == [release_ledger.STORE_NAME]  # and no -wal or -journal file


UNKNOWN_RECORDS = {
    "no batches table": "DROP TABLE release_batches",
    "no changes table": "DROP TABLE release_members",
    "no decision times": "ALTER TABLE release_batches DROP COLUMN decided_at",
    "an unknown state": "UPDATE release_batches SET state = 'waiting'",
    "an empty state": "UPDATE release_batches SET state = ''",
    "a state with a NUL": "UPDATE release_batches SET state = 'open' || char(0)",
    "a state in other letters": "UPDATE release_batches SET state = 'öpen'",
    "a change of no batch": "UPDATE release_members SET batch_id = batch_id + 1",
}


@pytest.mark.parametrize("damage", UNKNOWN_RECORDS)
def test_an_unknown_record_never_holds(clock, damage):
    _write(_merge, "a")
    assert release_due_hold.state(clock.now) == _held("due", _window(WINTER)[1])
    _change(UNKNOWN_RECORDS[damage])
    before = _tree(release_ledger.ledger_path().parent)
    assert release_due_hold.state(clock.now) == NO_HOLD
    assert _tree(release_ledger.ledger_path().parent) == before


def test_a_record_stored_by_the_first_build_is_read_as_it_is():
    path = release_ledger.ledger_path()
    _first_schema_store(path)  # batch 1 accepted at 1759500100, batch 2 put off with one change
    start, end = _window(((2025, 10, 3), 16))
    before = _tree(path.parent)
    assert release_due_hold.state(1759500100) == _held("accepted", 1759500100 + 20 * MINUTE)
    assert release_due_hold.state(start) == NO_HOLD
    assert _tree(path.parent) == before  # read as it is, never upgraded
    _change("UPDATE release_batches SET state = 'open' WHERE id = 2")
    assert release_due_hold.state(start) == _held("due", end)


class _NoZoneData(tzinfo):
    """Europe/Vienna on a host without time zone data."""

    def utcoffset(self, moment):
        raise zoneinfo.ZoneInfoNotFoundError("No time zone found with key Europe/Vienna")


def _broken(*args, **kwargs):
    raise RuntimeError("the record cannot be reached")


@pytest.mark.parametrize("decision", [None, "accepted"], ids=["due", "accepted"])
def test_an_error_inside_the_rule_gives_no_hold_and_raises_nothing(clock, monkeypatch, decision):
    batch = _write(_merge, "a")["batch"]
    if decision:
        _write(_decide, batch, decision)
    assert release_due_hold.state(clock.now)["active"]
    for module, name, value in (
        (release_ledger, "ledger_path", _broken),
        (release_due_hold.sqlite3, "connect", _broken),
        (release_ledger, "VIENNA", _NoZoneData()),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(module, name, value)
            assert release_due_hold.state(clock.now) == NO_HOLD
    for now in (None, "17:30", float("nan"), float("inf"), -1, 0):
        assert release_due_hold.state(now) == NO_HOLD


def test_a_multibyte_root_home_is_read(clock, tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "Wörk ?#% 家"))
    _write(_merge, "a")
    assert release_due_hold.state(clock.now) == _held("due", _window(WINTER)[1])


def test_a_worker_environment_still_reads_the_root_record(clock, monkeypatch):
    root = get_default_hermes_root()
    batch = _write(_merge, "a")["batch"]  # at the root, through the record's own writers
    kb.create_board(slug="proj", name="Proj")
    board_db, profile = kb.kanban_db_path("proj"), root / "profiles" / "worker"
    # A record of its own in the profile home and beside the worker's board, both
    # without changes: a rule that read either would give no hold.
    for decoy in (profile / "kanban" / release_ledger.STORE_NAME, board_db.parent / release_ledger.STORE_NAME):
        decoy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(release_ledger.ledger_path(), decoy)
        with sqlite3.connect(decoy) as conn:
            conn.execute("DELETE FROM release_members")

    monkeypatch.setenv("HERMES_HOME", str(profile))
    monkeypatch.setenv("HERMES_KANBAN_DB", str(board_db))
    monkeypatch.setenv("HERMES_KANBAN_BOARD", "proj")
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_worker")
    assert get_default_hermes_root() == root

    # The independent count: the root's own file holds the open batch the writer returned, with its one change.
    conn = sqlite3.connect(root / "kanban" / release_ledger.STORE_NAME)
    try:
        counted = conn.execute(
            "SELECT batch_id, COUNT(*) FROM release_members JOIN release_batches ON id = batch_id "
            "WHERE state = 'open' GROUP BY batch_id"
        ).fetchall()
    finally:
        conn.close()
    assert counted == [(batch["batch_id"], len(batch["members"]))] == [(1, 1)]
    assert _edges(WINTER) == _due_edges(WINTER)
