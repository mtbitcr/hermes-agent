"""The release card says that Raphael is holding new work, read from the real hold rule.

Every route test runs the real ``hermes_cli.release_due_hold`` against a real release record written
through ``release_ledger``'s own writers, on a moved clock. The rule is never replaced: its errors
come from the record, the clock and the zone, and the one test of an unimportable rule makes only that
module name unavailable. The card's reading of an answer is tested apart, on plain data.
"""

from __future__ import annotations

import os
import sqlite3
import sys
from datetime import datetime, tzinfo
from pathlib import Path

import pytest

import hermes_cli
from gateway import platforms
from gateway.platforms import api_server_release
from hermes_cli import release_due_hold, release_ledger as ledger, release_unit
from tests.gateway.test_api_server_release import (  # noqa: F401 (fixtures and helpers)
    VIEW,
    _accepted,
    _begin,
    _client,
    _ledger,
    _merge,
    _shown,
    root,
    units,
)

MINUTE = 60
WAITING = "Waiting for your decision."
DUE_NOTICE = "Waiting for your decision. Raphael is starting no new work for now, so the release can start soon after you accept."
NO_OUTCOME = "No outcome yet."
ACCEPT_NOTICE = (
    "No outcome yet. The release starts once the work that was already running has ended."
    " No new work starts meanwhile."
)
TITLE = "Show the release decision"


def _at(hour: int, minute: int = 0, second: int = 0, day=(2026, 12, 4)) -> int:
    """A moment in Vienna time; the default day is a winter day, where 18:00 Vienna is 17:00 UTC."""
    return int(datetime(*day, hour, minute, second, tzinfo=ledger.VIENNA).timestamp())


SUMMER_DAY = (2026, 7, 15)


class _Clock:
    """``time`` for the release record and the card, moved by the test."""

    def __init__(self, now: int) -> None:
        self.now, self.step, self.fails = now, 0, False

    def time(self) -> float:
        if self.fails:
            raise RuntimeError("the clock cannot be read")
        value = self.now
        self.now += self.step
        return value


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    moved = _Clock(_at(17, 30))  # inside the due window
    monkeypatch.setattr(ledger, "time", moved)
    monkeypatch.setattr(api_server_release, "time", moved, raising=False)
    return moved


async def _get() -> dict:
    async with _client() as client:
        response = await client.get(VIEW)
        assert response.status == 200
        return await response.json()


def _between_reads(monkeypatch, units, action) -> None:
    """Run ``action`` after the card reads the record and before it reads the hold."""

    def busy():
        action()
        return list(units.busy)

    monkeypatch.setattr(release_unit, "busy_units", busy)


def _record_path(root: Path) -> Path:
    return root / "kanban" / "release_ledger.db"


@pytest.mark.asyncio
@pytest.mark.parametrize("moment", [(17, 20, 0), (17, 30, 0), (18, 0, 0), (18, 59, 59)])
async def test_waiting_status_names_the_due_hold(root, clock, moment):
    _merge("a", TITLE)
    clock.now = _at(12)
    quiet = await _get()
    before = {str(path): path.read_bytes() for path in root.rglob("*") if path.is_file()}
    clock.now = _at(*moment)
    held = await _get()

    assert held["waiting"]["status"] == DUE_NOTICE
    assert quiet["waiting"]["status"] == WAITING
    # Only the status words differ; every other key and value of the card is as it was.
    assert {k: v for k, v in held["waiting"].items() if k != "status"} == {
        k: v for k, v in quiet["waiting"].items() if k != "status"
    }
    assert held["release"] is None
    assert {str(path): path.read_bytes() for path in root.rglob("*") if path.is_file()} == before


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "moment",
    [
        _at(17, 19, 59),
        _at(19, 0, 0),
        _at(12),
        _at(0),
        _at(15, 19, 59, SUMMER_DAY),  # 17:19:59 Vienna in summer time, though 16:19:59 in winter
        _at(19, 0, 0, SUMMER_DAY),
    ],
)
async def test_waiting_status_unchanged_without_hold(root, clock, moment):
    _merge("a", TITLE)
    clock.now = moment
    body = await _get()

    assert body["waiting"]["status"] == WAITING
    assert body["release"] is None
    assert "Raphael is starting" not in str(body)


@pytest.mark.asyncio
async def test_the_window_follows_vienna_time_in_summer(root, clock):
    _merge("a", TITLE)
    clock.now = _at(17, 20, 0, SUMMER_DAY)
    assert (await _get())["waiting"]["status"] == DUE_NOTICE
    clock.now = _at(18, 59, 59, SUMMER_DAY)
    assert (await _get())["waiting"]["status"] == DUE_NOTICE


@pytest.mark.asyncio
async def test_no_record_and_no_batch_show_no_hold_words(root, clock):
    assert await _get() == {
        "object": "hermes.owner_workspace.release_decision",
        "waiting": None,
        "release": None,
    }
    assert not _record_path(root).exists()


@pytest.mark.asyncio
async def test_deferred_batch_has_no_hold_words(root, clock):
    batch = _merge("a", TITLE)
    _ledger(
        ledger.decide_release,
        batch["batch_id"],
        decision="deferred",
        shown_digest=batch["digest"],
        expected_version=batch["version"],
        decision_ref="decisions-page:release",
    )
    clock.now += 21 * MINUTE  # still inside the due window, and no accept hold is left either
    body = await _get()

    assert body["waiting"]["status"] == "Put off by you. New changes still join it."
    assert body["release"] is None
    assert "Raphael is starting" not in str(body)


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["accepted", "releasing"])
@pytest.mark.parametrize("decided", [_at(12), _at(17, 30)])
async def test_accepted_release_says_it_waits_for_running_work(root, clock, state, decided):
    clock.now = decided
    batch = _accepted(_merge("a", TITLE))
    if state == "releasing":
        _begin(batch)
    clock.now = decided  # zero seconds after the decision: the hold has just begun
    release = (await _get())["release"]

    assert release["state"] == state
    assert release["status"] == {"accepted": "Accepted. Its release has not begun.", "releasing": "Releasing."}[state]
    assert release["unit"] == "Its release unit is not running."
    assert release["outcome"] is None
    assert release["outcome_text"] == ACCEPT_NOTICE
    assert release["outcome_text"].startswith(NO_OUTCOME)  # a check that looks for the old words still passes


@pytest.mark.asyncio
async def test_the_accept_notice_ends_twenty_minutes_after_the_decision(root, clock):
    clock.now = _at(12)
    _accepted(_merge("a", TITLE))
    words = {}
    for label, offset in (("just before", 20 * MINUTE - 1), ("at", 20 * MINUTE), ("long after", 3 * 60 * MINUTE)):
        clock.now = _at(12) + offset
        words[label] = (await _get())["release"]["outcome_text"]

    assert words == {"just before": ACCEPT_NOTICE, "at": NO_OUTCOME, "long after": NO_OUTCOME}


@pytest.mark.asyncio
async def test_a_decision_in_the_future_gives_no_accept_notice(root, clock):
    clock.now = _at(12)
    _accepted(_merge("a", TITLE))
    clock.now = _at(12) - 1  # the clock went back: a negative age is no hold
    assert (await _get())["release"]["outcome_text"] == NO_OUTCOME


@pytest.mark.asyncio
async def test_accept_through_the_route_shows_the_notice_in_the_answer(root, clock, units):
    _merge("a", TITLE)
    async with _client() as client:
        shown = (await (await client.get(VIEW)).json())["waiting"]
        assert shown["status"] == DUE_NOTICE  # 17:30: held before the accept
        response = await client.post(f"{VIEW}/{shown['batch_id']}/accept", json=_shown(shown))
        body = await response.json()

    assert response.status == 200
    assert (body["answer"], body["message"]) == ("releasing", "The release is running.")
    assert body["decision"]["waiting"] is None
    assert body["decision"]["release"]["outcome_text"] == ACCEPT_NOTICE


@pytest.mark.asyncio
async def test_accept_outside_the_window_shows_the_notice_and_then_drops_it(root, clock, units):
    clock.now = _at(12)
    _merge("a", TITLE)
    units.exits = [1]  # the start child fails: the batch stays accepted
    async with _client() as client:
        shown = (await (await client.get(VIEW)).json())["waiting"]
        assert shown["status"] == WAITING
        response = await client.post(f"{VIEW}/{shown['batch_id']}/accept", json=_shown(shown))
        body = await response.json()
        clock.now += 20 * MINUTE
        later = await (await client.get(VIEW)).json()

    assert (body["answer"], body["message"]) == ("could_not_start", "The release could not start.")
    assert body["decision"]["release"]["outcome_text"] == ACCEPT_NOTICE
    assert later["release"]["outcome_text"] == NO_OUTCOME


@pytest.mark.asyncio
async def test_accept_answer_words_come_from_the_final_read(root, clock, monkeypatch):
    _merge("a", TITLE)
    decide = api_server_release._decide

    def put_off_then_another_accept(*args):
        decide(*args)
        _accepted(_ledger(ledger.list_batches)[0])  # an accept lands before the final read
        # The next reads of the clock come 10, then 22 minutes after that accept: one read of the hold
        # keeps the message and the decision together, two reads would split them.
        clock.now, clock.step = clock.now + 10 * MINUTE, 12 * MINUTE

    monkeypatch.setattr(api_server_release, "_decide", put_off_then_another_accept)
    async with _client() as client:
        shown = (await (await client.get(VIEW)).json())["waiting"]
        response = await client.post(f"{VIEW}/{shown['batch_id']}/defer", json=_shown(shown))
        body = await response.json()

    words = f"Accepted. Its release has not begun. Its release unit is not running. {NO_OUTCOME}"
    assert (body["answer"], body["message"]) == ("accepted", words)  # the message never carries the notice
    assert body["decision"]["release"]["outcome_text"] == ACCEPT_NOTICE


@pytest.mark.asyncio
async def test_an_unreadable_unit_answer_message_stays_todays_while_the_card_has_the_notice(root, clock, monkeypatch):
    def unreadable():
        raise release_unit.UnitError("the user manager cannot be read")

    _merge("a", TITLE)
    monkeypatch.setattr(release_unit, "busy_units", unreadable)
    async with _client() as client:
        shown = (await (await client.get(VIEW)).json())["waiting"]
        assert shown["status"] == DUE_NOTICE
        response = await client.post(f"{VIEW}/{shown['batch_id']}/accept", json=_shown(shown))
        body = await response.json()

    assert response.status == 200
    assert release_due_hold.state(clock.time) == {
        "active": True, "reason": "accepted", "latest_end": _at(17, 30) + 20 * MINUTE,
    }  # the Accept hold is really active
    assert body["answer"] == "unreadable"
    assert body["message"] == (
        "Accepted. Its release has not begun. Whether its release unit is running could not be read. No outcome yet."
    )
    assert body["decision"]["release"]["unit_running"] is None
    assert body["decision"]["release"]["outcome_text"] == ACCEPT_NOTICE


@pytest.mark.asyncio
async def test_a_stopped_answer_message_stays_todays_while_the_card_has_the_notice(root, clock, units):
    batch = _accepted(_merge("a", TITLE))
    _begin(batch)  # releasing, decided a moment ago, and no release unit is at work
    units.exits = [1]
    async with _client() as client:
        response = await client.post(f"{VIEW}/{batch['batch_id']}/start")
        body = await response.json()

    assert response.status == 200
    assert body["answer"] == "stopped"
    assert body["message"] == "Releasing. Its release unit is not running. No outcome yet."
    assert body["decision"]["release"]["outcome_text"] == ACCEPT_NOTICE


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("outcome", "state", "text"),
    [
        ("released", "released", "It was released."),
        ("restored", "folded", "It was rolled back. Its changes went back to the waiting batch."),
        ("refused", "folded", "It was refused before anything changed. Its changes went back to the waiting batch."),
    ],
)
async def test_released_and_folded_words_unchanged(root, clock, outcome, state, text):
    batch = _accepted(_merge("a", TITLE))
    _begin(batch)
    _ledger(ledger.finish_release, batch["batch_id"], outcome=outcome)
    release = (await _get())["release"]  # at 17:30, straight after the accept: both holds could apply

    assert release["state"] == state
    assert release["outcome_text"] == text
    assert "No new work" not in str(release) and "Raphael is starting" not in str(release)


@pytest.mark.asyncio
async def test_a_failed_release_keeps_todays_words(root, clock):
    batch = _accepted(_merge("a", TITLE))
    _begin(batch)
    _ledger(ledger.finish_release, batch["batch_id"], outcome="failed")
    release = (await _get())["release"]

    assert (release["state"], release["status"]) == ("failed", "Stopped midway.")
    assert release["outcome_text"] == "It failed midway and is kept for recovery."


def _break_the_clock(monkeypatch, clock, units, root):
    _between_reads(monkeypatch, units, lambda: setattr(clock, "fails", True))


def _break_the_zone(monkeypatch, clock, units, root):
    monkeypatch.setattr(ledger, "VIENNA", tzinfo())  # a zone without its data


def _delete_the_record(monkeypatch, clock, units, root):
    _between_reads(monkeypatch, units, lambda: [p.unlink() for p in sorted((root / "kanban").glob("release_ledger.db*"))])


def _damage_the_record(monkeypatch, clock, units, root):
    _between_reads(monkeypatch, units, lambda: _record_path(root).write_bytes(b"this is not a database\x00" * 40))


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["waiting", "accepted"])
@pytest.mark.parametrize(
    "breakage",
    [_break_the_clock, _break_the_zone, _delete_the_record, _damage_the_record],
    ids=["clock raises", "zone cannot be loaded", "record deleted", "record damaged"],
)
async def test_a_hold_rule_error_keeps_todays_words(root, clock, units, monkeypatch, kind, breakage):
    batch = _merge("a", TITLE)
    if kind == "accepted":
        _accepted(batch)
    breakage(monkeypatch, clock, units, root)
    body = await _get()  # the card still loads, with status 200

    if kind == "waiting":
        assert body["waiting"]["status"] == WAITING and body["release"] is None
    else:
        assert body["waiting"] is None
        assert body["release"]["outcome_text"] == NO_OUTCOME
        assert body["release"]["status"] == "Accepted. Its release has not begun."
    assert "Raphael is starting" not in str(body) and "No new work" not in str(body)


@pytest.mark.asyncio
async def test_a_locked_record_is_never_waited_for_and_gives_no_hold(root, clock, units, monkeypatch):
    _merge("a", TITLE)
    held_open: list[sqlite3.Connection] = []

    def lock_the_record():
        if not held_open:
            writer = sqlite3.connect(_record_path(root), isolation_level=None, timeout=0, check_same_thread=False)
            writer.execute("BEGIN EXCLUSIVE")
            held_open.append(writer)

    _between_reads(monkeypatch, units, lock_the_record)
    try:
        body = await _get()
    finally:
        for writer in held_open:
            writer.close()

    assert held_open
    assert body["waiting"]["status"] == WAITING


@pytest.mark.parametrize(
    "answer",
    [
        None,
        {},
        [],
        "due",
        {"active": True},
        {"active": True, "reason": None},
        {"active": True, "reason": "mystery"},
        {"active": True, "reason": ["due"]},
        {"active": "yes", "reason": "due"},
        {"active": 1, "reason": "due"},
        {"active": False, "reason": "due"},
        {"reason": "accepted"},
        {"active": True, "reason": ""},
        {"active": True, "reason": "fällig"},
        {"active": True, "reason": "due\x00"},
        {"active": True, "reason": " due"},
        {"active": True, "reason": "ACCEPTED"},
    ],
    ids=repr,
)
def test_unknown_hold_answer_keeps_todays_words(answer):
    # Plain data, as the card reads it: any form the real rule never gives is no hold, and never raises.
    assert api_server_release._hold_reason(answer) is None


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        ({"active": True, "reason": "due", "latest_end": 1}, "due"),
        ({"active": True, "reason": "accepted", "latest_end": None}, "accepted"),
        ({"active": True, "reason": "due"}, "due"),
    ],
)
def test_a_known_hold_answer_gives_its_reason(answer, reason):
    assert api_server_release._hold_reason(answer) == reason


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["waiting", "accepted"])
async def test_an_unimportable_hold_rule_keeps_todays_words(root, clock, monkeypatch, kind):
    batch = _merge("a", TITLE)
    if kind == "accepted":
        _accepted(batch)
    # Precondition: the real rule does hold at this moment, so the original words below mean it was not read.
    assert release_due_hold.state(clock.time)["active"] is True

    # Only the import of the one module name fails, and the route module is imported anew with it, as at start.
    monkeypatch.setitem(sys.modules, "hermes_cli.release_due_hold", None)
    monkeypatch.delattr(hermes_cli, "release_due_hold")  # a from-import would read the package's own name first
    monkeypatch.delitem(sys.modules, "gateway.platforms.api_server_release")
    monkeypatch.setattr(platforms, "api_server_release", api_server_release)  # undone after the fresh import
    client = _client()  # registers the routes, which imports the route module again
    fresh = sys.modules["gateway.platforms.api_server_release"]
    assert fresh is not api_server_release
    monkeypatch.setattr(fresh, "time", clock, raising=False)
    async with client:
        response = await client.get(VIEW)
        body = await response.json()

    assert response.status == 200
    if kind == "waiting":
        assert body["waiting"]["status"] == WAITING and body["release"] is None
    else:
        assert body["waiting"] is None
        assert body["release"]["outcome_text"] == NO_OUTCOME
        assert body["release"]["status"] == "Accepted. Its release has not begun."
    assert "Raphael is starting" not in str(body) and "No new work" not in str(body)


@pytest.mark.asyncio
async def test_words_follow_the_hold_read(root, clock, units, monkeypatch):
    _merge("a", TITLE)
    # The hold ends after the record was read and before the hold is read: today's words.
    _between_reads(monkeypatch, units, lambda: setattr(clock, "now", _at(19)))
    assert (await _get())["waiting"]["status"] == WAITING
    # And the other way round: the hold begins in that gap, and the words follow the hold read.
    clock.now = _at(17, 19, 59)
    _between_reads(monkeypatch, units, lambda: setattr(clock, "now", _at(17, 20)))
    assert (await _get())["waiting"]["status"] == DUE_NOTICE


@pytest.mark.asyncio
async def test_a_batch_accepted_in_the_gap_between_the_reads_keeps_the_waiting_words(root, clock, units, monkeypatch):
    _merge("a", TITLE)
    _between_reads(monkeypatch, units, lambda: _accepted(_ledger(ledger.list_batches)[0]))
    body = await _get()

    # The hold read sees the accept (reason: accepted), but the card read a waiting batch: the due words
    # belong to reason "due" only.
    assert body["waiting"]["status"] == WAITING


@pytest.mark.asyncio
async def test_the_new_words_are_plain_and_add_no_key(root, clock):
    _merge("a", "Zürich 東京 – Übersicht")
    held = await _get()
    batch = _accepted(_merge("b", TITLE))
    _begin(batch)
    clock.now = _at(12)
    quiet = await _get()
    clock.now = _at(17, 30)
    held_release = await _get()

    sentences = [held["waiting"]["status"], held_release["release"]["outcome_text"]]
    assert sentences == [DUE_NOTICE, ACCEPT_NOTICE]
    for sentence in sentences:  # the owner app's checks: at most 2,000 characters and no control character
        assert len(sentence) <= 2000
        assert not any(ord(char) < 32 or ord(char) == 127 for char in sentence)
    assert held["waiting"]["titles"][0] == "Zürich 東京 – Übersicht"
    text = str(held) + str(held_release)
    for hidden in (str(root), "/", ".db", "sqlite", "release_due_hold", "latest_end", "ACCEPT_GRACE", "Traceback"):
        assert hidden not in text
    assert set(held["waiting"]) == set(quiet["waiting"] or held["waiting"])
    assert set(held_release["release"]) == set(quiet["release"])


@pytest.mark.asyncio
async def test_a_title_with_a_nul_character_still_shows_the_due_words(root, clock):
    _merge("a", "Fix the page\x00 header")
    body = await _get()

    assert body["waiting"]["status"] == DUE_NOTICE
    assert "\x00" not in body["waiting"]["status"]


@pytest.mark.asyncio
@pytest.mark.parametrize("decided_at", [None, "soon", 1.5])
async def test_an_accepted_record_without_a_whole_decision_time_gives_no_notice(root, clock, decided_at):
    _accepted(_merge("a", TITLE))
    store = sqlite3.connect(_record_path(root))
    try:
        store.executescript("PRAGMA ignore_check_constraints = ON;")
        store.execute("UPDATE release_batches SET decided_at = ?", (decided_at,))
        store.commit()
    finally:
        store.close()
    release = (await _get())["release"]

    assert release["outcome_text"] == NO_OUTCOME


@pytest.mark.asyncio
async def test_a_worker_environment_still_reads_the_root_record_for_the_notice(root, clock, monkeypatch):
    _merge("a", TITLE)
    profile = root / "profiles" / "work"
    profile.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(profile))
    monkeypatch.setenv("HERMES_KANBAN_DB", str(profile / "kanban.db"))
    monkeypatch.setenv("HERMES_KANBAN_BOARD", "work")
    assert os.environ["HERMES_HOME"] != str(root)
    release_view = api_server_release._view(*api_server_release._read())

    assert release_view["waiting"]["status"] == DUE_NOTICE


@pytest.mark.asyncio
async def test_a_waiting_batch_gets_the_due_words_only_for_the_due_reason(root, clock):
    _accepted(_merge("a", TITLE))
    _merge("b", "Keep the owner page fast")  # a new batch waits while the first one is accepted
    quiet_waiting = {}
    for label, offset in (("accept hold", 0), ("due hold", 21 * MINUTE)):
        clock.now = _at(17, 30) + offset
        body = await _get()
        quiet_waiting[label] = (body["waiting"]["status"], body["release"]["outcome_text"])

    # The accept hold's reason is "accepted": the waiting words stay as today's. After it, in the window,
    # the reason is "due": the waiting batch says it, and the release still waits with no new work.
    assert quiet_waiting == {
        "accept hold": (WAITING, ACCEPT_NOTICE),
        "due hold": (DUE_NOTICE, ACCEPT_NOTICE),
    }


@pytest.mark.asyncio
async def test_outside_the_hold_the_whole_card_is_todays_card(root, clock):
    clock.now = _at(12)
    waiting_batch = _merge("a", TITLE)
    waiting_only = await _get()
    accepted = _accepted(waiting_batch)
    clock.now = _at(12) + 20 * MINUTE  # the accept hold has ended, and no batch waits
    release_only = await _get()

    assert waiting_only == {
        "object": "hermes.owner_workspace.release_decision",
        "waiting": {
            "batch_id": waiting_batch["batch_id"],
            "status": WAITING,
            "titles": [TITLE],
            "count": 1,
            "tier": waiting_batch["tier"],
            "tier_sentence": "Tier 1, medium risk: the release goes forward once.",
            "version": waiting_batch["version"],
            "digest": waiting_batch["digest"],
            "actions": ["accept", "defer"],
            "parts": {"platform": [TITLE], "owner_app": []},
            "parts_sentence": "These changes update Raphael's platform.",
        },
        "release": None,
    }
    assert release_only == {
        "object": "hermes.owner_workspace.release_decision",
        "waiting": None,
        "release": {
            "batch_id": accepted["batch_id"],
            "state": "accepted",
            "status": "Accepted. Its release has not begun.",
            "unit_running": False,
            "unit": "Its release unit is not running.",
            "outcome": None,
            "outcome_text": NO_OUTCOME,
            "titles": [TITLE],
            "count": 1,
            "outcome_at": None,
            "actions": ["start"],
            "parts": {"platform": [TITLE], "owner_app": []},
            "parts_sentence": "These changes update Raphael's platform.",
            "released_parts_sentence": "",
        },
    }
