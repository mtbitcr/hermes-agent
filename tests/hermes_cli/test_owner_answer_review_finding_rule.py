"""The owner's answer to a review finding stores one rule and moves the card, in one write (card 3b)."""

from __future__ import annotations

import asyncio
import hashlib
import io
import itertools
import sqlite3
import time
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer

from hermes_cli import kanban_db as kb
from hermes_cli import owner_rules
from hermes_cli import owner_workspace as ow
from tests.gateway.test_api_server_owner_answers import (
    _API_KEY, _IDEMPOTENCY_KEY, _NOT_WAITING, _STORED_FAILURE, _answer, _answered, _app,
)
from tests.gateway.test_api_server_owner_choices import _assert_refused
from tests.hermes_cli.test_owner_questions_feed import _ANSWERING, _NOT_ANSWERING, _ranked
from tests.hermes_cli.test_owner_questions_review_finding import (  # noqa: F401  (fired_hooks, scene, served: fixtures)
    _ANOTHER_FINDING, _ANOTHER_REPAIR, _COMBINATIONS, _EITHER_CALLER, _FINDING, _PARTS, _SENTENCES, _WORDS, _asked,
    _found, _served, _served_item, _shift, _stopped, fired_hooks, scene, served,
)

_NOW = 1_900_000_000
_NUMBERS = {"limit": 1, "repair": 2, "stop": 3, "scope": 4}


def _held(scene, caller: str = "review", kinds=_NUMBERS, title: str = "Sign up form") -> str:  # noqa: F811
    """A card that the run of *caller* holds with one finding that offers *kinds*."""
    card, run = getattr(scene, caller)(title)
    scene.declare(card, run, parts={kind: _PARTS[kind] for kind in kinds if kind in _PARTS})
    return card


def _rule(kind: str, words: str | None = None, number: int = 1, finding: str = _FINDING, now: int = 0) -> bytes:
    now = now or int(time.time())
    return owner_rules.compose_owner_rule(number, kind, finding, _SENTENCES[kind], words, added_at=now).encode()


def _rules(scene, card: str) -> list[bytes]:  # noqa: F811
    """The bytes of each owner rule of *card*, which holds as many rule events, answers and owner comments."""
    files = [Path(file.stored_path) for file in kb.list_attachments(scene.conn, card) if file.uploaded_by == "raphael"]
    kinds = [event.kind for event in kb.list_events(scene.conn, card)]
    owners = [comment for comment in kb.list_comments(scene.conn, card) if comment.author == "owner"]
    assert kinds.count("owner_rule_added") == kinds.count("owner_answer_recorded") == len(owners) == len(files)
    return [file.read_bytes() for file in files]


@_EITHER_CALLER
@pytest.mark.parametrize("kinds", _COMBINATIONS.values(), ids=_COMBINATIONS)
def test_each_choice_stores_one_rule_and_moves_the_card_as_it_says(scene, monkeypatch, caller, kinds):  # noqa: F811
    """The environment names another board, so each record is on the board of the connection."""
    kb.create_board("other-board")
    monkeypatch.setenv("HERMES_KANBAN_BOARD", "other-board")
    monkeypatch.setenv("HERMES_KANBAN_DB", str(kb.board_dir("other-board") / "kanban.db"))
    status = [column[1] for column in scene.conn.execute("PRAGMA table_info(tasks)")].index("status")
    for number, (kind, words) in enumerate(zip(kinds, (None, "x", '  "最後の項目" 🙂 ', "é" * 1000)), start=1):
        card = _held(scene, caller, kinds, f"Card {number}")
        ref, known, before = scene.ref(card), len(kb.list_events(scene.conn, card)), scene.observed()[0]
        lands, moved = ("blocked", []) if kind in ("stop", "scope") else {
            "review": ("review", [("unblocked", {"status": "review", "resume_status": "review"})]),
            "repair": ("ready", [("unblocked", None)]),
        }[caller]
        clock = itertools.count(_NOW)  # each read of the clock is one second later, so one read serves the whole answer
        with monkeypatch.context() as patch:
            patch.setattr(time, "time", lambda: next(clock))
            assert scene.answer(card, number, words) == ("resumed" if moved else "recorded")

        rule = _rule(kind, words, now=_NOW)
        assert _rules(scene, card) == [rule]
        file = max(kb.list_attachments(scene.conn, card), key=lambda file: file.id)
        stored = (file.filename, file.content_type, file.size, file.created_at)
        assert stored == ("owner-rule-1.md", "text/markdown", len(rule), _NOW)
        folder = kb.task_attachments_dir(card, board=scene.project["board"]).resolve()
        assert [*folder.iterdir()] == [Path(file.stored_path).resolve()] == [folder / "owner-rule-1.md"]
        lines = [f"The owner answered: {_FINDING}", f"Choice {number}: {_SENTENCES[kind]}", *([words] if words else [])]
        comment = "\n".join([*lines, "Raphael added owner rule 1 to this work."])
        assert [(event.kind, event.payload) for event in kb.list_events(scene.conn, card)[known:]] == [
            ("owner_rule_added", {
                "number": 1, "stop_ref": ref, "kind": kind, "attachment_id": file.id,
                "fingerprint": hashlib.sha256(rule).hexdigest(),
            }),
            ("owner_answer_recorded", {
                "stop_ref": ref, "choice": number, "words_length": len(words or ""), "actor": scene.owner.actor,
                "answered_at": "2030-03-17T17:46:40Z",
            }),
            ("commented", {"author": "owner", "len": len(comment)}), *moved,
        ]
        by_owner = "SELECT body, operation_key FROM task_comments WHERE task_id = ? AND author = 'owner'"
        assert [tuple(row) for row in scene.conn.execute(by_owner, (card,))] == [(comment, f"owner_answer:{ref}")]
        # Every other row of every table is as it was: of the card, only where it stands changed.
        before["tasks"] = [
            (*row[:status], lands.encode(), *row[status + 1:]) if row[0] == card.encode() else row
            for row in before["tasks"]
        ]
        grown = {"task_events": 3 + len(moved), "task_comments": 1, "task_attachments": 1}
        for table, rows in scene.observed()[0].items():
            old = before[table]
            assert (rows[:len(old)], len(rows)) == (old, len(old) + grown.get(table, 0)), table


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["scope", "repair"])
async def test_the_route_takes_one_click_once_and_a_failed_step_saves_nothing(scene, monkeypatch, kind):  # noqa: F811
    """One step fails at a time, from the begin of the write over each statement, row and file write to its commit."""
    card, raced, owner = _held(scene), _held(scene, title="Raced"), {"Authorization": f"Bearer {_API_KEY}"}
    before, store, feed = scene.observed(), owner_rules.record_owner_rule, await _served("owner_answer_v1")
    item, other = _served_item(feed, scene.owner, card), _served_item(feed, scene.owner, raced)
    ref, stop, write, resumes = item["decision_ref"], item["question"]["stop_ref"], kb.os.write, kind == "repair"
    click = {"stop_ref": stop, "choice": _NUMBERS[kind], "words": _WORDS}
    keyed = {**owner, "Idempotency-Key": f"{_IDEMPOTENCY_KEY}-{kind}"}  # the route remembers a key beyond one test
    left = kb.task_attachments_dir(card, board=scene.project["board"]) / "owner-rule-1.md"
    left.parent.mkdir(parents=True)
    # An OSError and a ValueError too: neither may pass for words that are not allowed.
    failure, failed = type("Failure", (sqlite3.OperationalError, io.UnsupportedOperation), {}), []

    def step(name, close=lambda: None):
        if next(steps) == nth:
            failed.append(name)
            close()  # a read that stays open would block the commit of the next click
            raise failure("disk I/O error")

    def execute(conn, sql, *given):
        cursor = conn.cursor()
        # The kernel goes on without its setting of the timeout, which is no step of the write.
        if (conn.in_transaction or sql == "BEGIN IMMEDIATE") and "busy_timeout" not in sql:
            cursor.row_factory = lambda *row: step(f"a row of {sql}", cursor.close) or sqlite3.Row(*row)
            step(sql)
        return cursor.execute(sql, *given)

    async with TestClient(TestServer(_app(_API_KEY))) as client:
        assert (await _answer(client, ref, click))[0] == 401
        for nth in itertools.count(1):
            steps = itertools.count(1)
            left.write_bytes(b"left by a failed commit")  # with a file to replace, each click takes the same steps
            with monkeypatch.context() as patch:
                patch.setattr(type(scene.conn), "execute", execute)
                patch.setattr(kb.os, "write", lambda *given: step("write") or write(*given))
                first, taken = await _answer(client, ref, click, keyed), scene.observed()
            if len(failed) < nth:
                break
            assert (first[0], taken) == (503, before), failed[-1]
            _assert_refused(first, 503, _STORED_FAILURE, "owner_workspace_unavailable")
            assert owner_rules.owner_rules_section(scene.conn, card) == "", failed[-1]
            assert _served_item(await _served("owner_answer_v1"), scene.owner, card) == item, failed[-1]
            kept = [file.read_bytes() for file in left.parent.iterdir()]
        assert (failed[0], failed[-1], "write" in failed) == ("BEGIN IMMEDIATE", "COMMIT", True)
        assert kept == [_rule(kind, _WORDS)]  # the file that the failed commit left, which was served to nobody
        # The lookup of the waiting cards runs more than once, and more than one run failed in each of the two ways.
        for lookup in ("SELECT id, status, block_kind FROM tasks", "a row of SELECT id, status, block_kind FROM tasks"):
            assert sum(name.startswith(lookup) for name in failed) > 1

        assert first == await _answer(client, ref, click, keyed) == _answered(ref, stop, _NUMBERS[kind], resumes)
        changed = await _answer(client, ref, {**click, "choice": 1}, keyed)
        assert (changed[0], changed[1]["error"]["code"]) == (409, "idempotency_conflict")
        _assert_refused(await _answer(client, ref, click, owner), 404, _NOT_WAITING, "decision_not_found")
        assert scene.observed() == taken

        # Two clicks at the same time: the first holds the write while the second waits for it.
        monkeypatch.setattr(owner_rules, "record_owner_rule", lambda *args, **kw: time.sleep(0.3) or store(*args, **kw))
        ref, click = other["decision_ref"], {"stop_ref": other["question"]["stop_ref"], "choice": 3, "words": None}
        both = await asyncio.gather(*(_answer(client, ref, click, owner) for _ in range(2)))
        one, two = sorted(both, key=lambda got: got[0])
    assert one == _answered(ref, click["stop_ref"], 3, False)
    _assert_refused(two, 404, _NOT_WAITING, "decision_not_found")
    assert (_rules(scene, card), _rules(scene, raced)) == ([_rule(kind, _WORDS)], [_rule("stop")])
    assert [kb.get_task(scene.conn, c).status for c in (card, raced)] == ["review" if resumes else "blocked", "blocked"]


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["question", "finding"])
async def test_one_rule_for_every_kind_of_stop_when_its_first_read_fails(scene, monkeypatch, stop):  # noqa: F811
    """One rule for every kind of stop: the reply is unavailable, nothing is saved, and the question keeps waiting."""
    card = _asked(scene.conn, scene.project, "Sign up form") if stop == "question" else _held(scene)
    item, before = _served_item(await _served("owner_answer_v1"), scene.owner, card), scene.observed()
    ref, owner, failed = item["decision_ref"], {"Authorization": f"Bearer {_API_KEY}"}, []
    click = {"stop_ref": item["question"]["stop_ref"], "choice": 1, "words": None}

    def execute(conn, sql, *given):
        # The first lookup of the waiting cards inside the write, not the route's own read of the list before it.
        if conn.in_transaction and not failed and sql.startswith("SELECT id, status, block_kind FROM tasks"):
            failed.append(sql)
            raise sqlite3.OperationalError("disk I/O error")
        return conn.cursor().execute(sql, *given)

    async with TestClient(TestServer(_app(_API_KEY))) as client:
        with monkeypatch.context() as patch:
            patch.setattr(type(scene.conn), "execute", execute)
            refused = await _answer(client, ref, click, owner)
        assert (refused[0], len(failed), scene.observed()) == (503, 1, before)
        _assert_refused(refused, 503, _STORED_FAILURE, "owner_workspace_unavailable")
        assert await _answer(client, ref, click, owner) == _answered(ref, click["stop_ref"], 1, True)


def test_a_card_that_moved_on_takes_no_answer_and_a_rule_lasts_for_who_comes_after_it(scene):  # noqa: F811
    card, moved = _held(scene, title="Answered"), _held(scene, title="Moved on")
    ref = scene.ref(moved)
    for move in (lambda: kb.unblock_task(scene.conn, moved), lambda: scene.claim(moved, "review")):
        assert move()
        before = scene.observed()
        assert [scene.answer(moved, number, ref=ref) for number in (1, 2, 3, 4)] == ["not_waiting"] * 4
        assert scene.observed() == before

    assert scene.answer(card, 2) == "resumed"
    run = scene.claim(card, "review")
    assert _rule("repair").decode() in kb.build_worker_context(scene.conn, card)
    # A later finding is a stop of its own, and its answer the next rule.
    scene.declare(card, run, _ANOTHER_FINDING, _ANOTHER_REPAIR)
    assert _found(scene.owner, card, owner_answer=True)["question"]["text"] == _ANOTHER_FINDING
    assert scene.answer(card, 2) == "recorded"  # without a limit, the stop is choice 2
    assert _rules(scene, card) == [_rule("repair"), _rule("stop", number=2, finding=_ANOTHER_FINDING)]
    assert kb.list_comments(scene.conn, card)[-1].body.endswith("\nRaphael added owner rule 2 to this work.")

    rules = owner_rules.owner_rules_section(scene.conn, card)
    _shift(scene.conn, "UPDATE task_events SET created_at = 1 WHERE task_id = ?", card)
    for ended in ("done", "archived"):
        _shift(scene.conn, "UPDATE tasks SET status = ? WHERE id = ?", ended, card)
        kb.gc_events(scene.conn)
        assert [event.kind for event in kb.list_events(scene.conn, card)] == ["owner_rule_added"] * 2
        assert owner_rules.owner_rules_section(scene.conn, card) == rules


@_EITHER_CALLER
@pytest.mark.parametrize("kind", ["limit", "repair"])
def test_a_resume_goes_through_the_guards_of_the_route_and_of_the_parents(scene, caller, kind):  # noqa: F811
    parked, waiting = _held(scene, caller, title="Parked"), _held(scene, caller, title="Waiting")
    _shift(scene.conn, "UPDATE tasks SET model_policy_lock = 'not-a-real-lock' WHERE id = ?", parked)
    kb.link_tasks(scene.conn, scene.build("Parent")[0], waiting)

    assert [scene.answer(card, _NUMBERS[kind]) for card in (parked, waiting)] == ["recorded", "resumed"]
    assert [kb.get_task(scene.conn, card).status for card in (parked, waiting)] == ["blocked", "todo"]
    assert _rules(scene, parked) == _rules(scene, waiting) == [_rule(kind)]
    # The parked card still asks for its new approval, without the question.
    item = _found(scene.owner, parked, owner_answer=True)
    assert item == _found(scene.owner, parked) and "question" not in item


@pytest.mark.parametrize("kind", ["stop", "scope"])
def test_a_card_that_a_choice_keeps_blocked_leaves_decisions_until_it_moves(scene, monkeypatch, kind):  # noqa: F811
    monkeypatch.setattr(ow, "_OWNER_DECISIONS_LIMIT", 3)
    kept, asked = [_held(scene, title=f"Kept {n}") for n in range(4)], _held(scene, title="Asked")
    _ranked(scene.conn, [*kept, asked, _stopped(scene.conn, scene.project, "Plain")])
    other = "INSERT INTO task_events (task_id, kind, payload, created_at) VALUES (?, 'edited', ?, 1)"
    _shift(scene.conn, other, asked, f'{{"kind": "{kind}"}}')  # a record of another kind is no rule and hides nothing

    def listed(**flags) -> tuple[list[str], bool]:
        feed = ow.list_owner_decisions(scene.owner, **flags)
        return sorted(item["title"] for item in feed["data"]), feed["truncated"]

    assert [scene.answer(card, _NUMBERS[kind]) for card in kept] == ["recorded"] * 4
    assert [listed(**flags) for flags in (*_ANSWERING, *_NOT_ANSWERING)] == [(["Asked", "Plain"], False)] * 6
    assert {task.id for task in kb.list_tasks(scene.conn, status="blocked")} > set(kept)  # their board shows them
    # A next run holds the card again: the later stop shows.
    assert kb.unblock_task(scene.conn, kept[0]) is True and scene.claim(kept[0], "review")
    assert kb.block_task(scene.conn, kept[0], reason="Which colour?", kind="needs_input") is True
    assert listed() == (["Asked", "Kept 0", "Plain"], False)
    _shift(scene.conn, "UPDATE tasks SET status = 'archived' WHERE id = ?", kept[0])
    # So does each other stop, resume or move that the kernel records, and an answer that is no such record.
    for event in "archived blocked gave_up owner_move owner_project_plan_change owner_work_activated unblocked".split():
        _shift(scene.conn, "INSERT INTO task_events (task_id, kind, created_at) VALUES (?, ?, 1)", kept[1], event)
        assert listed() == (["Asked", "Kept 1", "Plain"], False), event
        _shift(scene.conn, "DELETE FROM task_events WHERE id = (SELECT MAX(id) FROM task_events)")
    for stored in ('{"kind": "limit"}', '{"kind": "repair"}', '{"kind": 0}', "{}", "[]", "0", "{", "", None):
        assert listed() == (["Asked", "Plain"], False)
        rule = "UPDATE task_events SET payload = ? WHERE kind = 'owner_rule_added' AND task_id = ?"
        _shift(scene.conn, rule, stored, kept[1])
        assert listed() == (["Asked", "Kept 1", "Plain"], False), stored
        _shift(scene.conn, rule, f'{{"kind": "{kind}"}}', kept[1])
