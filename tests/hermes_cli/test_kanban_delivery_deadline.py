"""A change the merge queue parked only because its time ran out: one return by itself, then one owner question.

Real boards, real git and the stateful code host of the queue's own tests; the time runs out by moving the entry's
stored deadline into the past, as those tests do. What the tests compare with is read on connections of their own."""

from __future__ import annotations

import importlib
import json
import os
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.hermes_cli.test_kanban_delivery_admission import (  # noqa: F401  (fixtures)
    IMPLEMENTER, REPO, _admission, _approve, _approved, _become, _events, _finish_reviews, _git, _launch_reviews,
    _ledger, _merged_through, _move_main, _outside, _paused_config, _project_delivery, _pull_of, _raw, _registered,
    _review_cards, _reviewer_launch, _rows_of, _set_ledger, _solo, _spawned_worker_env, _tick, _two_deliveries,
    _until_updated, armed, board, exact, host, world,
)

OWNER = SimpleNamespace(profile="default", actor="owner")
QUESTION = (
    "This approved change did not reach the main version in time. A turn in the queue lasts at most three hours, and "
    "its turn ran out more than once. The approval and the files are still valid. What should happen now?")
MORE_TURN = "Put it at the end of the queue for one more turn. All checks and reviews still apply."
LEAVE_OUT = "Leave it out of the queue. It does not reach the main version until a new version is approved."
PARKED = [("default", "parked", "progress_deadline")]
GRANTED = [("default", "active", "granted")]


# --- a change, its time and its question ---------------------------------------------------------------------------

@pytest.fixture
def change(exact, host):
    """One approved change of the default board, published and holding the place."""
    kb, root, repo, gh = exact
    db, tid, head, _entry = _solo(kb, host, root, repo)
    return SimpleNamespace(kb=kb, root=root, repo=repo, bare=gh["bare"], host=host, db=db, tid=tid, head=head)


def _pass(change) -> None:
    _tick(change.kb, change.host, change.db, "default")


def _expire(name: str = "default") -> dict:
    """The holder's time runs out, and the queue settles it: parked, nothing else done yet. Returns the entry."""
    from hermes_cli import kanban_delivery_admission as admission

    _set_ledger("UPDATE admission SET progress_until = 1 WHERE board = ? AND state = 'active'", name)
    admission.settle(REPO.lower())
    [entry] = [e for e in admission.slots(REPO.lower()) if e["board"] == name and e["state"] != "done"]
    assert (entry["state"], entry["reason"]) == ("parked", "progress_deadline")
    return entry


def _slim(root) -> list:
    return [(e["board"], e["state"], e["reason"]) for e in _ledger(root)]


def _returns(root) -> list:
    """The records of the returns, from the ledger's own file."""
    ledger = root / "kanban" / "delivery-admission.db"
    if not _raw(ledger, "SELECT name FROM sqlite_master WHERE name = 'admission_deadline_returns'"):
        return []
    return _raw(ledger, "SELECT * FROM admission_deadline_returns ORDER BY generation, board")


def _questions(db) -> list:
    return _raw(db, "SELECT * FROM tasks WHERE substr(idempotency_key, 1, 9) = 'deadline:' ORDER BY created_at, rowid")


def _served(kb, db) -> dict:
    """Every question the Decisions list would serve of this board, whatever card carries it."""
    from hermes_cli.owner_questions import decision_questions

    ids = [row["id"] for row in _raw(db, "SELECT id FROM tasks")]
    conn = kb.connect(db_path=db)
    try:
        return decision_questions(conn, ids, OWNER)
    finally:
        conn.close()


def _answer(kb, db, choice, words=None) -> str:
    from hermes_cli.owner_questions import accept_answer

    [(card, question)] = _served(kb, db).items()
    conn = kb.connect(db_path=db)
    try:
        return accept_answer(conn, card, question["stop_ref"], choice, words, owner=OWNER)
    finally:
        conn.close()


def _twice(kb, host, db, name="default") -> dict:
    """The time runs out, the change returns by itself and is granted, and the time runs out again."""
    _expire(name)
    _tick(kb, host, db, name)
    return _expire(name)


def _asked(change) -> dict:
    """The time ran out a second time and the owner has the question. Returns its card."""
    _twice(change.kb, change.host, change.db)
    _pass(change)
    [card] = _questions(change.db)
    assert list(_served(change.kb, change.db)) == [card["id"]]
    return card


def _approve_again(change, *, version: bool) -> None:
    """The owner sends the change back, and it is approved again: a new ``version`` of it, or the same one."""
    kb, tid = change.kb, change.tid
    conn = kb.connect(db_path=change.db)
    try:
        assert kb.cas_transition_task(
            conn, tid, expected_status="done", expected_revision=kb.task_event_revision(conn, tid),
            to_status="ready", event_kind="owner_move", event_payload={"to": "ready"})["moved"] is True
        assert kb.assign_task(conn, tid, IMPLEMENTER)
        run = kb.claim_task(conn, tid, claimer=f"{IMPLEMENTER}:1")
        if version:
            folder = Path(kb.get_task(conn, tid).workspace_path)
            (folder / "src" / "impl" / "more.py").write_text("ok = 2\n", encoding="utf-8")
            _git(folder, "add", "src/impl/more.py")
            _git(folder, "commit", "-m", "feat: more")
        assert kb.complete_task(conn, tid, summary="reworked", expected_run_id=run.current_run_id)
        assert _approve(kb, conn, tid) is True
    finally:
        conn.close()


# What makes the approval, the commit or the pull request of the parked change no longer valid.
def _withdraw(change) -> None:
    conn = change.kb.connect(db_path=change.db)
    try:
        with change.kb.write_txn(conn):
            change.kb._append_event(conn, change.tid, "review_reopened", {})
    finally:
        conn.close()


FAULTS = {
    "approval_withdrawn": _withdraw,
    "other_approval": lambda change: _raw(
        change.db, "UPDATE kanban_deliveries SET approval_run_id = approval_run_id + 1 WHERE source_task_id = ?",
        change.tid),
    "changed_commit": lambda change: _raw(
        change.db, "UPDATE tasks SET head_commit = ? WHERE id = ?", "a" * 40, change.tid),
    "branch_at_another_commit": lambda change: _git(
        change.bare, "update-ref", f"refs/heads/delivery/{change.tid}", _git(change.bare, "rev-parse", "main")),
    "pull_request_closed": lambda change: change.host.pulls[_pull_of(change.host, change.tid)].update(state="closed"),
}


def _raises(error):
    def fail(*_args, **_kwargs):
        raise error
    return fail


def _meanwhile(patched, name: str, step, *, first: bool = False) -> None:
    """Something happens inside the next call of the rule's function ``name``: ``step`` runs one time and completely,
    when that call has its answer, or ``first``, before it reads anything. Then the call goes on."""
    from hermes_cli import kanban_delivery_deadline as deadline

    real, steps = getattr(deadline, name), [step]

    def overlapped(*args, **kwargs):
        if first and steps:
            steps.pop()()
        answer = real(*args, **kwargs)
        if steps:
            steps.pop()()
        return answer
    patched.setattr(deadline, name, overlapped)


def _failing_reads(change) -> dict:
    """Each read the rule stands on, failing or answering something that proves nothing: ``name: (target, what is
    there instead)``."""
    from hermes_cli.kanban_delivery_github import GitHubTransportError

    number, real = _pull_of(change.host, change.tid), change.host.exchange

    def answering(status, body):
        def exchange(method, target, authorization, payload=None):
            if (method, target.partition("?")[0]) == ("GET", f"/repos/{REPO}/pulls/{number}"):
                return status, body
            return real(method, target, authorization, payload)
        return exchange
    github = "hermes_cli.kanban_delivery_github._exchange"
    return {
        "the board does not answer": ("hermes_cli.kanban_delivery_admission._row", lambda *a, **k: None),
        "the approval is not read": (
            "hermes_cli.kanban_delivery.approval_facts", _raises(sqlite3.OperationalError("database is locked"))),
        "git proves nothing": ("hermes_cli.kanban_delivery._git_proof", lambda *a, **k: (None, None)),
        "the ledger's record is not read": (
            "hermes_cli.kanban_delivery_deadline.returned", _raises(sqlite3.OperationalError("disk I/O error"))),
        "GitHub does not answer": (github, _raises(GitHubTransportError("network_error"))),
        "GitHub answers with an error": (github, answering(500, None)),
        "GitHub knows no such pull request": (github, answering(404, None)),
        "GitHub answers with a list": (github, answering(200, [])),
        "GitHub answers with an empty object": (github, answering(200, {})),
        "GitHub shows no commit": (github, answering(
            200, {"number": number, "state": "open", "head": {"sha": None}})),
        "GitHub shows another pull request": (github, answering(
            200, {"number": 999, "state": "closed", "merged": False, "head": {"sha": "a" * 40}})),
    }


# --- the first time ------------------------------------------------------------------------------------------------

def test_first_time_returns_once_behind_every_waiting_change(exact, host, monkeypatch, tmp_path):
    """Steps 1 to 3: the change goes to the end of the queue by itself, never straight to the place, and once."""
    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, dbs, root = facts["kb"], facts["dbs"], facts["root"]
    _tick(kb, host, dbs["alpha"], "alpha")
    _expire("alpha")
    _tick(kb, host, dbs["alpha"], "alpha")  # its own board's pass, with no row of that board left to publish
    assert _slim(root) == [("beta", "active", "granted"), ("alpha", "queued", "deadline_returned")]
    assert _served(kb, dbs["alpha"]) == {} and _questions(dbs["alpha"]) == []
    for _ in range(3):
        _tick(kb, host, dbs["alpha"], "alpha")
        _tick(kb, host, dbs["beta"], "beta")
    assert _slim(root) == [("beta", "active", "granted"), ("alpha", "queued", "deadline_returned")]


def test_change_approved_meanwhile_goes_before_the_returned_one(change):
    """Step 2: the end of the queue is behind a change that the same pass registers for the first time."""
    _expire()
    later, _head = _approved(change.kb, change.repo, "later")
    _registered(change.db, later, change.repo)
    _pass(change)
    assert [(e["source_task_id"], e["state"], e["reason"]) for e in _ledger(change.root)] == [
        (later, "active", "granted"), (change.tid, "queued", "deadline_returned")]


def test_return_is_recorded_for_its_approval_in_the_ledger_of_the_same_version(change):
    """Step 3: board, source card, approval, generation and time. The version before this one still reads the ledger:
    its version number and its own table are as they were."""
    from hermes_cli import kanban_delivery_admission as admission
    from hermes_cli import kanban_delivery_deadline as deadline

    ledger = change.root / "kanban" / "delivery-admission.db"
    before = [_raw(ledger, f"PRAGMA {name}") for name in ("user_version", "table_info(admission)")]
    parked, started = _expire(), int(time.time())
    assert _returns(change.root) == []
    _pass(change)
    [kept] = _returns(change.root)
    assert 0 <= kept.pop("returned_at") - started <= 60
    assert kept == {"board": "default", "source_task_id": change.tid, "generation": parked["generation"],
                    "approval_run_id": _rows_of(change.db, change.tid)[0]["approval_run_id"]}
    assert [_raw(ledger, f"PRAGMA {name}") for name in ("user_version", "table_info(admission)")] == before
    number = kept["approval_run_id"]
    with admission._ledger() as conn:
        assert [deadline.returned(conn, parked, since) for since in (-1, 0, number, number + 1, None)] == [
            True, True, True, False, False]


def test_returned_change_still_needs_its_checks_and_review_and_then_merges(change):
    kb, host, db, head = change.kb, change.host, change.db, change.head
    _expire()
    _pass(change)
    assert _slim(change.root) == GRANTED
    _pass(change)
    assert _review_cards(kb, db, head) == [] and host.of("merge_request") == []  # its checks are not green yet
    number = _merged_through(kb, host, db, "default", change.tid, head)
    assert [e["head"] for e in host.of("merged", number)] == [head]
    assert len(host.of("review_start", number)) == 1 and _served(kb, db) == {}


def test_returned_change_merges_only_as_an_update_after_another_change_merged(exact, host, monkeypatch, tmp_path):
    """The usual case: A's time runs out, B merges, and A merges later only at an update on the new main version that
    has its own checks and its own review."""
    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, dbs, root = facts["kb"], facts["dbs"], facts["root"]
    (a_tid, a_head), (b_tid, b_head) = facts["a"], facts["b"]
    _tick(kb, host, dbs["alpha"], "alpha")
    _expire("alpha")
    _tick(kb, host, dbs["beta"], "beta")
    b_number = _merged_through(kb, host, dbs["beta"], "beta", b_tid, b_head)
    assert len(host.of("merged", b_number)) == 1 and host.of("merge_request", _pull_of(host, a_tid)) == []
    host.pass_ci(a_head)
    for _ in range(6):
        _tick(kb, host, dbs["alpha"], "alpha")
    a_number = _pull_of(host, a_tid)
    update = host.of("ci_start", a_number)[-1]["head"]
    assert update != a_head and _slim(root)[-1] == ("alpha", "active", "clean_update")
    _merged_through(kb, host, dbs["alpha"], "alpha", a_tid, update)
    assert [e["head"] for e in host.of("merged", a_number)] == [update]
    assert [e["head"] for e in host.of("review_start", a_number)] == [update]
    assert _served(kb, dbs["alpha"]) == {}


def test_change_prepared_but_not_published_returns_and_is_published_once(exact, host, tmp_path):
    """Step 1: a change with no pull request yet has none to be open."""
    kb, root, repo, gh = exact
    _admission(root, REPO)
    db = root / "kanban.db"
    tid, head = _approved(kb, repo, "solo")
    _registered(db, tid, repo)
    _move_main(_outside(tmp_path, gh["bare"]))
    _tick(kb, host, db, "default")
    assert _pull_of(host, tid) is None and len(_rows_of(db, tid)) == 2  # its update is prepared, nothing is published
    _expire()
    for _ in range(4):
        _tick(kb, host, db, "default")
    [start] = host.of("ci_start", _pull_of(host, tid))
    assert start["head"] != head and _ledger(root)[0]["state"] == "active" and _questions(db) == []


def test_pass_cut_off_after_the_return_is_continued_by_the_next_pass(change, monkeypatch):
    """Step 11: queued again but not granted, and nothing else of the repository waits: the next pass grants it."""
    from hermes_cli import kanban_delivery_admission as admission

    _expire()
    with monkeypatch.context() as patched:
        patched.setattr(admission, "_grant", _raises(admission.Waiting("admission_wait", "cut off")))
        _pass(change)
    assert _slim(change.root) == [("default", "queued", "deadline_returned")]
    _pass(change)
    assert _slim(change.root) == GRANTED and len(_returns(change.root)) == 1 and _questions(change.db) == []


# --- the second time and the answers -------------------------------------------------------------------------------

def test_second_time_asks_one_question_and_more_passes_add_none(change):
    """Step 4: one card with one question, held for the owner; no worker runs it."""
    kb, db = change.kb, change.db
    _twice(kb, change.host, db)
    _pass(change)
    assert len(_questions(db)) == 1, "the owner was not asked"
    for _ in range(4):
        _pass(change)
    [card] = _questions(db)
    [(asked, question)] = _served(kb, db).items()
    assert (asked, card["title"], card["status"], card["assignee"]) == (card["id"], "build solo", "blocked", None)
    assert (question["stop"], question["text"]) == ("question", QUESTION)
    assert [choice["sentence"] for choice in question["choices"]] == [MORE_TURN, LEAVE_OUT]
    assert _raw(db, "SELECT COUNT(*) AS n FROM task_runs WHERE task_id = ?", card["id"]) == [{"n": 0}]
    assert _slim(change.root) == PARKED and len(_returns(change.root)) == 1
    assert _raw(db, "SELECT status FROM tasks WHERE id = ?", change.tid) == [{"status": "done"}]


def test_question_and_choices_pass_the_owner_text_rules():
    from hermes_cli import owner_questions as oq

    built = oq._declaration("question", QUESTION, [
        {"n": n, "sentence": sentence} for n, sentence in enumerate((MORE_TURN, LEAVE_OUT), start=1)], "optional")
    assert {**built, "stop": oq.DEADLINE_STOP} == oq._deadline_declaration()
    assert oq.DEADLINE_STOP not in oq.STOPS  # no worker declares it


def test_the_owner_reads_one_question_of_the_project_on_decisions(exact, host, monkeypatch):
    """Step 4 through the list the owner opens: a Project made by the owner's own entry point, whose board is not the
    one this process is pinned to."""
    from hermes_cli import owner_workspace as ow

    facts = _project_delivery(exact, monkeypatch)
    kb, name, ctx = facts["kb"], facts["board"], facts["ctx"]
    db = facts["dbs"][name]
    _tick(kb, host, db, name)
    _raw(db, "UPDATE tasks SET project_id = ? WHERE id = ?", facts["project_id"], _ledger(facts["root"])[0][
        "source_task_id"])
    _expire(name)
    _tick(kb, host, db, name)  # behind the other board's change now
    assert ow.list_owner_decisions(ctx, owner_answer=True)["data"] == []
    _expire("zulu")
    _tick(kb, host, db, name)
    _expire(name)
    for _ in range(3):
        _tick(kb, host, db, name)
    [asked] = ow.list_owner_decisions(ctx, owner_answer=True)["data"]
    assert (asked["title"], asked["question"]["text"]) == ("build alpha", QUESTION)
    assert _answer(kb, db, 2) == "recorded"
    _tick(kb, host, db, name)
    assert ow.list_owner_decisions(ctx, owner_answer=True)["data"] == []


def test_answer_one_returns_the_change_once_and_a_later_time_out_asks_again(change):
    """Step 5: one more turn; when that one runs out as well, one new question."""
    kb, db = change.kb, change.db
    _asked(change)
    assert _answer(kb, db, 1) == "recorded"
    assert [card["status"] for card in _questions(db)] == ["archived"] and _served(kb, db) == {}
    _pass(change)
    assert _slim(change.root) == GRANTED and len(_returns(change.root)) == 2
    _expire()
    for _ in range(3):
        _pass(change)
    assert _slim(change.root) == PARKED and len(_returns(change.root)) == 2
    assert [card["status"] for card in _questions(db)] == ["archived", "blocked"] and len(_served(kb, db)) == 1


def test_answer_two_leaves_it_out_with_no_more_questions(change):
    """Step 5: also when the same version is approved again, since the answer names a new version."""
    kb, db = change.kb, change.db
    card = _asked(change)
    assert _answer(kb, db, 2) == "recorded"
    for _ in range(3):
        _pass(change)
    _approve_again(change, version=False)
    for _ in range(2):
        _pass(change)
    assert _slim(change.root) == PARKED and len(_returns(change.root)) == 1
    assert [(asked["id"], asked["status"]) for asked in _questions(db)] == [(card["id"], "archived")]
    assert _served(kb, db) == {} and change.host.of("merge_request") == []


def test_answer_that_is_none_of_the_two_changes_nothing(change):
    kb, db = change.kb, change.db
    _asked(change)
    before = _raw(db, "SELECT COUNT(*) AS n FROM task_events")
    for choice, words in ((0, None), (-1, None), (3, None), (None, None), (None, ""), (None, "Zusammenführen 合并")):
        assert _answer(kb, db, choice, words) not in ("recorded", "resumed"), (choice, words)
    assert _raw(db, "SELECT COUNT(*) AS n FROM task_events") == before
    assert [card["status"] for card in _questions(db)] == ["blocked"] and len(_served(kb, db)) == 1
    assert _answer(kb, db, 1, "Noch einmal, bitte 再来一次") == "recorded"
    _pass(change)
    assert _slim(change.root) == GRANTED


# --- what is no longer valid ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("times", ["first", "second"])
@pytest.mark.parametrize("fault", FAULTS)
def test_change_no_longer_valid_neither_returns_nor_asks(change, fault, times):
    """Step 1: today's behavior stays. A pull request closed by hand is shown as closed."""
    from hermes_cli import kanban_delivery_admission as admission

    _expire() if times == "first" else _twice(change.kb, change.host, change.db)
    returns = _returns(change.root)
    FAULTS[fault](change)
    admission._register(REPO.lower(), "default", [], [])
    for _ in range(3):
        _pass(change)
    assert _slim(change.root) == PARKED and _returns(change.root) == returns
    assert _questions(change.db) == [] and _served(change.kb, change.db) == {}
    assert change.host.of("merge_request") == []
    assert [row["pull_request_state"] for row in _rows_of(change.db, change.tid)] == [
        "closed_outside" if fault == "pull_request_closed" else "open"]


# Two more ways to lose its validity while the owner is asked: someone merged the pull request by hand, and the source
# card was archived.
LATER_FAULTS = {
    **FAULTS,
    "merged_by_hand": lambda change: change.host.pulls[_pull_of(change.host, change.tid)].update(
        state="closed", merged=True, merge_commit="b" * 40),
    "source_card_archived": lambda change: _raw(
        change.db, "UPDATE tasks SET status = 'archived' WHERE id = ?", change.tid),
}


@pytest.mark.parametrize("fault", LATER_FAULTS)
def test_open_question_closes_when_the_change_is_no_longer_valid(change, fault):
    """Step 7: closed without a return, and asked no more; an answer that comes later finds nothing to answer."""
    from hermes_cli import kanban_delivery_admission as admission
    from hermes_cli.owner_questions import accept_answer

    kb, db, card = change.kb, change.db, _asked(change)
    [question] = _served(kb, db).values()
    returns = _returns(change.root)
    LATER_FAULTS[fault](change)
    admission._register(REPO.lower(), "default", [], [])
    assert [(asked["id"], asked["status"]) for asked in _questions(db)] == [(card["id"], "archived")]
    assert _served(kb, db) == {} and _slim(change.root) == PARKED and _returns(change.root) == returns
    conn = kb.connect(db_path=db)
    try:
        assert accept_answer(conn, card["id"], question["stop_ref"], 1, None, owner=OWNER) == "not_waiting"
    finally:
        conn.close()
    for _ in range(2):
        _pass(change)
    assert _slim(change.root) == PARKED and _returns(change.root) == returns and len(_questions(db)) == 1
    assert change.host.of("merge_request") == []


def test_question_that_could_not_be_closed_is_closed_by_the_next_pass(change, monkeypatch):
    """Steps 7 and 8: the write fails after the board was opened."""
    _asked(change)
    FAULTS["changed_commit"](change)
    with monkeypatch.context() as patched:
        patched.setattr(change.kb, "archive_task", _raises(sqlite3.OperationalError("database is locked")))
        _pass(change)
    assert [card["status"] for card in _questions(change.db)] == ["blocked"]
    _pass(change)
    assert [card["status"] for card in _questions(change.db)] == ["archived"] and _slim(change.root) == PARKED


# --- pauses and reads that fail ------------------------------------------------------------------------------------

def test_paused_board_returns_only_after_the_pause(change):
    """The pause uses up nothing: the one return comes when it ends."""
    from hermes_cli import kanban_delivery_admission as admission

    _expire()
    change.kb.write_board_metadata("default", dispatch_paused_by_owner=True)
    for _ in range(2):
        admission._register(REPO.lower(), "default", [], [])
    assert _slim(change.root) == PARKED and _returns(change.root) == []
    change.kb.write_board_metadata("default", dispatch_paused_by_owner=False)
    _pass(change)
    assert _slim(change.root) == GRANTED and len(_returns(change.root)) == 1


def test_pause_neither_closes_the_open_question_nor_uses_the_answer(change):
    """Step 7: the board paused by its owner, delivery switched off, the source card held; then the answer counts."""
    from hermes_cli import kanban_delivery_admission as admission

    kb, db, root = change.kb, change.db, change.root
    card = _asked(change)

    def still_open(why):
        admission._register(REPO.lower(), "default", [], [])
        assert [(asked["id"], asked["status"]) for asked in _questions(db)] == [(card["id"], "blocked")], why
        assert list(_served(kb, db)) == [card["id"]] and _slim(root) == PARKED, why
    kb.write_board_metadata("default", dispatch_paused_by_owner=True)
    still_open("the board is paused")
    kb.write_board_metadata("default", dispatch_paused_by_owner=False)
    _paused_config(root, "delivery_off")
    still_open("delivery is off")
    _paused_config(root, "none")
    _raw(db, "UPDATE tasks SET status = 'blocked', block_kind = 'capability' WHERE id = ?", change.tid)
    still_open("the source card is held")
    assert _answer(kb, db, 1) == "recorded"
    admission._register(REPO.lower(), "default", [], [])
    assert _slim(root) == PARKED and len(_returns(root)) == 1  # the answer waits for the hold to end
    _raw(db, "UPDATE tasks SET status = 'done', block_kind = NULL WHERE id = ?", change.tid)
    _pass(change)
    assert _slim(root) == GRANTED and len(_returns(root)) == 2


def test_failed_read_decides_nothing_the_first_time(change, monkeypatch):
    """Step 8: no return, no record and no question from a read that failed; the next pass reads again."""
    _expire()
    for name, (target, instead) in _failing_reads(change).items():
        with monkeypatch.context() as patched:
            patched.setattr(target, instead)
            _pass(change)
        assert _slim(change.root) == PARKED and _returns(change.root) == [] and _questions(change.db) == [], name
    _pass(change)
    assert _slim(change.root) == GRANTED and len(_returns(change.root)) == 1


def test_failed_read_neither_closes_nor_repeats_the_open_question(change, monkeypatch):
    """Steps 7 and 8, and an answer given meanwhile is kept until the reads answer."""
    from hermes_cli import kanban_delivery_deadline as deadline

    card = _asked(change)
    for name, (target, instead) in _failing_reads(change).items():
        with monkeypatch.context() as patched:
            patched.setattr(target, instead)
            assert deadline.released(REPO.lower()) == [], name
            _pass(change)
        assert [(asked["id"], asked["status"]) for asked in _questions(change.db)] == [(card["id"], "blocked")], name
    assert _answer(change.kb, change.db, 1) == "recorded"
    with monkeypatch.context() as patched:
        patched.setattr("hermes_cli.kanban_delivery_github._exchange", _raises(OSError("no route")))
        _pass(change)
    assert _slim(change.root) == PARKED
    _pass(change)
    assert _slim(change.root) == GRANTED and len(_returns(change.root)) == 2


def test_stored_answer_that_cannot_be_read_neither_returns_nor_asks(change):
    """Step 8: whatever stands where the choice should be is no answer 1 and no reason to ask again."""
    from hermes_cli import kanban_delivery_deadline as deadline
    from hermes_cli.owner_questions import ANSWERED_EVENT

    card = _asked(change)
    _raw(change.db, "INSERT INTO task_events (task_id, kind, payload, created_at) VALUES (?, ?, '{}', 1)", card["id"],
         ANSWERED_EVENT)
    for stored in (None, "", "{", "[]", "{}", '{"choice": 0}', '{"choice": -1}', '{"choice": "1"}', '{"choice": "\\u0000"}'):
        _raw(change.db, "UPDATE task_events SET payload = ? WHERE kind = ?", stored, ANSWERED_EVENT)
        assert deadline.released(REPO.lower()) == [], stored
    assert len(_questions(change.db)) == 1 and _slim(change.root) == PARKED


def test_release_hold_starts_no_pass_that_could_return_a_change(monkeypatch):
    from gateway import kanban_watchers

    for rule in ("journeys_hold", "release_due_hold"):
        with monkeypatch.context() as patched:
            patched.setattr(importlib.import_module(f"hermes_cli.{rule}"), "state", lambda now: {"active": True})
            assert kanban_watchers._kanban_dispatch_allowed() is False, rule


# --- other rules ---------------------------------------------------------------------------------------------------

def test_every_other_parking_reason_is_left_to_its_own_rule(change):
    """The rule does nothing for each of the other 14, though nothing but the stored reason differs."""
    from hermes_cli import kanban_delivery_deadline as deadline

    _expire()
    for reason in ("returned_for_changes", "closed_outside", "replaced", "auto_merge_refused", "close_refused",
                   "superseded", "builder_continuation", "red_check_returned", "review_returned", "publish_refused",
                   "delivery_disabled", "board_paused", "board_inactive", "delivery_paused"):
        _set_ledger("UPDATE admission SET reason = ?", reason)
        assert deadline.released(REPO.lower()) == [], reason
    assert _questions(change.db) == [] and _returns(change.root) == []
    _set_ledger("UPDATE admission SET reason = 'progress_deadline'")
    assert len(deadline.released(REPO.lower())) == 1


def test_change_that_another_rule_holds_too_does_not_return(change, monkeypatch):
    """Step 1: parked for the time, and now something else would park it, or keep it, as well."""
    from hermes_cli import kanban_delivery_admission as admission
    from hermes_cli import kanban_delivery_deadline as deadline

    _expire()
    real = admission._row
    for other in ({"pull_request_state": "returned_for_changes"}, {"pull_request_state": "replaced"},
                  {"pull_request_state": "auto_merge_unknown"}, {"pull_request_state": "merged"},
                  {"red_check_returned": True}, {"review_returned": True},
                  {"pull_request_state": "updated", "builder_continuation": True},
                  {"pull_request_number": None, "publish_refusal": "head_moved"}):
        with monkeypatch.context() as patched:
            patched.setattr(admission, "_row", lambda *a, **k: {**real(*a, **k), **other})
            assert deadline.released(REPO.lower()) == [], other
    assert len(deadline.released(REPO.lower())) == 1


# --- restarts and two passes at once -------------------------------------------------------------------------------

def test_restart_leaves_no_half_return_and_no_half_question(change, monkeypatch):
    _expire()
    with monkeypatch.context() as patched:  # queued again, and cut off before the record of it
        patched.setattr("hermes_cli.kanban_delivery_deadline.record", _raises(OSError("cut off")))
        _pass(change)
    assert _slim(change.root) == PARKED and _returns(change.root) == []
    _pass(change)
    assert _slim(change.root) == GRANTED and len(_returns(change.root)) == 1
    _expire()
    with monkeypatch.context() as patched:  # the card is made, and cut off before its question
        patched.setattr("hermes_cli.owner_questions.hold_for_deadline", _raises(OSError("cut off")))
        _pass(change)
    assert _questions(change.db) == [] and _slim(change.root) == PARKED
    _pass(change)
    assert len(_questions(change.db)) == 1 and len(_served(change.kb, change.db)) == 1


def test_two_passes_with_one_view_return_once_and_ask_once(change, monkeypatch):
    from hermes_cli import kanban_delivery_admission as admission
    from hermes_cli import kanban_delivery_deadline as deadline

    _expire()
    view = deadline.released(REPO.lower())
    admission._register(REPO.lower(), "default", [], [])
    [queued] = _ledger(change.root)
    with monkeypatch.context() as patched:  # the slower pass, on the view it read before
        patched.setattr(deadline, "released", lambda repository: view)
        admission._register(REPO.lower(), "default", [], [])
    assert _ledger(change.root) == [queued] and len(_returns(change.root)) == 1
    _pass(change)
    parked = _expire()
    deadline._ask(parked)
    deadline._ask(parked)
    assert len(_questions(change.db)) == 1 and len(_served(change.kb, change.db)) == 1


@pytest.mark.parametrize("inside, first", [("_open", False), ("returned", True)])
def test_first_return_by_another_pass_meanwhile_asks_nothing(change, monkeypatch, inside, first):
    """Steps 2 and 4: another pass returns the change while this one waits for GitHub, or right before it reads the
    ledger's record. The record it then finds is the one of this same turn, not of an earlier one."""
    _expire()
    with monkeypatch.context() as patched:
        _meanwhile(patched, inside, lambda: _pass(change), first=first)
        _pass(change)
    assert _slim(change.root) == GRANTED and len(_returns(change.root)) == 1
    assert _questions(change.db) == []  # not even a card that the same pass closed again


def test_new_version_registered_by_another_pass_meanwhile_asks_nothing(change, monkeypatch):
    """Steps 4 and 6: the time ran out again and nobody was asked yet. This pass has GitHub's answer when a new version
    is approved and another pass registers it: the turn that the answer is about is gone."""
    _twice(change.kb, change.host, change.db)

    def registered():
        _approve_again(change, version=True)
        _pass(change)
    with monkeypatch.context() as patched:
        _meanwhile(patched, "_open", registered)
        _pass(change)
    assert _questions(change.db) == [] and _slim(change.root) != PARKED
    _pass(change)
    assert _questions(change.db) == [] and _ledger(change.root)[0]["state"] == "active"


def test_question_asked_by_another_pass_while_old_ones_are_closed_stays_open(change, monkeypatch):
    """Steps 4 and 6: this pass read the ledger while the change held the place. Then the time runs out again, and
    another pass parks the turn and asks. Closed as an old one, this question would never be asked again."""
    _expire()
    _pass(change)  # returned once, and it holds the place again

    def asked():
        _expire()
        _pass(change)
    with monkeypatch.context() as patched:  # no turn is parked, so close_stale is the first to look for a board
        _meanwhile(patched, "_store", asked, first=True)
        _pass(change)
    [card] = _questions(change.db)
    assert card["status"] == "blocked" and list(_served(change.kb, change.db)) == [card["id"]]
    for _ in range(4):
        _pass(change)
    assert _questions(change.db) == [card] and list(_served(change.kb, change.db)) == [card["id"]]


def test_turn_that_is_not_found_again_as_it_was_read_asks_nothing(change, monkeypatch):
    """Steps 4 and 8: the entry is read again before the question. That read raises, or finds nothing, or another state,
    reason, row or generation: no question, and exactly one from the next pass that finds the turn as it was."""
    from hermes_cli import kanban_delivery_deadline as deadline

    _twice(change.kb, change.host, change.db)
    ledger = change.root / "kanban" / "delivery-admission.db"
    stored = ledger.read_bytes()
    for found in ("ALTER TABLE admission RENAME TO elsewhere", "DELETE FROM admission", *(
            f"UPDATE admission SET {other}" for other in (
                "state = 'queued'", "state = ''", "reason = 'review_returned'", "reason = NULL", "reason = ''",
                "reason = reason || char(0)", "reason = 'Zeit läuft ab ⏱'", "delivery_id = delivery_id + 1",
                "delivery_id = 0", "delivery_id = -1", "generation = generation + 1", "generation = 0",
                "generation = -1"))):
        with monkeypatch.context() as patched:
            _meanwhile(patched, "returned", lambda sql=found: _set_ledger(sql))
            assert deadline.released(REPO.lower()) == [], found
        assert _questions(change.db) == [], found
        ledger.write_bytes(stored)
    _pass(change)
    assert len(_questions(change.db)) == 1 and len(_served(change.kb, change.db)) == 1


def test_questions_stay_open_when_the_ledger_is_not_read_after_them(change, monkeypatch, caplog):
    """Steps 6 to 8: close_stale reads the open questions, then the ledger. When that read raises or finds an entry that
    this version did not write, or the write after it fails, each question stays; the next pass closes the one whose
    turn is no longer parked, and only that one."""
    from hermes_cli import kanban_delivery_deadline as deadline

    gone = _expire()
    _pass(change)
    parked = _expire()
    for turn in (gone, parked):  # the first as a pass that stopped before its close_stale could leave it
        deadline._ask(turn)
    asked = _questions(change.db)
    assert [card["status"] for card in asked] == ["blocked", "blocked"]
    ledger = change.root / "kanban" / "delivery-admission.db"
    stored = ledger.read_bytes()

    def close_when_the_ledger_is(sql):
        caplog.clear()
        with monkeypatch.context() as patched:  # after its first ledger read, before it opens the board
            _meanwhile(patched, "_store", lambda: _set_ledger(sql), first=True)
            deadline.close_stale(REPO.lower())
        ledger.write_bytes(stored)
    for found in ("ALTER TABLE admission RENAME TO elsewhere", *(
            f"UPDATE admission SET {other}" for other in (
                "state = ''", "reason = ''", "reason = reason || char(0)", "reason = 'Zeit läuft ab ⏱'",
                "delivery_id = 0", "generation = -1"))):
        close_when_the_ledger_is(found)
        assert _questions(change.db) == asked and "stays open this pass" in caplog.text, found
    with monkeypatch.context() as patched:
        patched.setattr(change.kb, "archive_task", _raises(sqlite3.OperationalError("database is locked")))
        deadline.close_stale(REPO.lower())
    assert _questions(change.db) == asked
    _pass(change)
    assert [card["status"] for card in _questions(change.db)] == ["archived", "blocked"]
    assert list(_served(change.kb, change.db)) == [asked[1]["id"]]
    close_when_the_ledger_is("DELETE FROM admission")  # an entry that is gone is no parked turn
    assert [card["status"] for card in _questions(change.db)] == ["archived", "archived"]
    close_when_the_ledger_is("ALTER TABLE admission RENAME TO elsewhere")
    assert "stays open this pass" not in caplog.text  # with no open question the ledger is not read again


# --- the count belongs to the approval -----------------------------------------------------------------------------

def test_new_version_closes_the_question_and_starts_the_count_again(change):
    """Step 6: the change goes back to its builder, a new version is approved, and it enters as a new turn."""
    _asked(change)
    _approve_again(change, version=True)
    for _ in range(2):
        _pass(change)
    assert _ledger(change.root)[0]["state"] == "active" and _served(change.kb, change.db) == {}
    assert [card["status"] for card in _questions(change.db)] == ["archived"]
    _expire()
    _pass(change)  # the first time of this approval: by itself again
    assert _ledger(change.root)[0]["state"] == "active" and len(_questions(change.db)) == 1
    _expire()
    _pass(change)
    assert [card["status"] for card in _questions(change.db)] == ["archived", "blocked"]


def test_same_version_approved_again_starts_the_count_again(change):
    """Step 6 and the reason of the card: the row of a published version keeps its first approval's number."""
    _asked(change)
    _approve_again(change, version=False)
    _pass(change)
    [row] = _rows_of(change.db, change.tid)
    assert _slim(change.root) == GRANTED and _served(change.kb, change.db) == {}
    assert [card["status"] for card in _questions(change.db)] == ["archived"]
    first, second = (kept["approval_run_id"] for kept in _returns(change.root))
    assert first == row["approval_run_id"] < second
    _expire()
    _pass(change)
    assert _slim(change.root) == PARKED and len(_served(change.kb, change.db)) == 1


def test_clean_update_keeps_the_count_of_its_approval(change, tmp_path):
    """Step 6: returned once, then brought up to date in its new turn: the next time is the second."""
    _expire()
    _pass(change)
    _move_main(_outside(tmp_path, change.bare))
    change.host.pass_ci(change.head)
    for _ in range(4):
        _pass(change)
    [update] = [payload["update_head"] for kind, payload in _events(change.kb, change.tid, change.db)
                if kind == "delivery_updated"]
    assert _slim(change.root) == [("default", "active", "clean_update")]
    assert [e["head"] for e in change.host.of("ci_start")] == [change.head, update]
    _expire()
    _pass(change)
    assert _slim(change.root) == PARKED and len(_served(change.kb, change.db)) == 1
    assert _answer(change.kb, change.db, 1) == "recorded"
    _pass(change)
    assert _slim(change.root) == GRANTED


# --- the turn of a published clean update --------------------------------------------------------------------------

def test_change_published_as_a_clean_update_gets_its_turn_only_after_this_return(exact, host, monkeypatch, tmp_path):
    """Step 10: returned for its time it is granted again and merges at the update. Parked by a pause it is queued and
    not granted, as before this rule."""
    facts = _two_deliveries(exact, monkeypatch, tmp_path)
    kb, dbs, root, tid = facts["kb"], facts["dbs"], facts["root"], facts["b"][0]
    _tick(kb, host, dbs["alpha"], "alpha")
    _merged_through(kb, host, dbs["alpha"], "alpha", *facts["a"])
    update = _until_updated(kb, host, facts, tid)
    [holder] = [e for e in _ledger(root) if e["board"] == "beta"]
    _set_ledger("UPDATE admission SET state = 'parked', reason = 'board_paused' WHERE id = ?", holder["id"])
    for _ in range(2):
        _tick(kb, host, dbs["beta"], "beta")
    assert _slim(root)[-1] == ("beta", "queued", "resumed")
    _set_ledger(f"UPDATE admission SET {', '.join(f'{name} = ?' for name in holder)} WHERE id = ?", *holder.values(),
                holder["id"])  # its turn as it was before the pause
    _expire("beta")
    _tick(kb, host, dbs["beta"], "beta")
    assert _slim(root)[-1] == ("beta", "active", "granted")
    number = _merged_through(kb, host, dbs["beta"], "beta", tid, update)
    assert [e["head"] for e in host.of("merged", number)] == [update]


# --- the reviews the queue holds -----------------------------------------------------------------------------------

def _waiting_review(change) -> str:
    """The change's checks are green and its one review card is ready, not started."""
    from hermes_cli import kanban_delivery as kd

    change.host.pass_ci(change.head)
    kd.publish_step(change.db)
    [card] = _review_cards(change.kb, change.db, change.head)
    assert card["status"] == "ready"
    return card["id"]


def _held(change, card) -> tuple:
    [row] = _raw(change.db, "SELECT status, block_recurrences FROM tasks WHERE id = ?", card)
    return row["status"], row["block_recurrences"]


def test_review_held_for_the_time_is_no_question_and_starts_after_each_return(change):
    """Step 9: held at each of three time-outs, never sent to triage, never shown to the owner; it runs in the last
    turn."""
    from hermes_cli import kanban_delivery as kd

    kb, host, db, head = change.kb, change.host, change.db, change.head
    card = _waiting_review(change)
    for turn in (1, 2, 3):
        _expire()
        assert _held(change, card) == ("blocked", 0), turn
        assert card not in _served(kb, db), turn
        kd.publish_step(db)
        if turn > 1:
            assert list(_served(kb, db)) == [_questions(db)[-1]["id"]], turn
            _answer(kb, db, 1)
            kd.publish_step(db)
        assert _held(change, card) == ("ready", 0), turn
    number = _pull_of(host, change.tid)
    _finish_reviews(kb, host, db, number, head, _launch_reviews(kb, host, db, "default", number, head))
    _pass(change)
    _pass(change)
    assert [e["head"] for e in host.of("merged", number)] == [head]


def test_review_held_by_the_version_before_is_not_sent_to_triage(change):
    """Step 9: that version counted the hold for the time as the card's first."""
    from hermes_cli import kanban_delivery as kd

    card = _waiting_review(change)
    _expire()
    _raw(change.db, "UPDATE tasks SET block_recurrences = 1 WHERE id = ?", card)
    assert card not in _served(change.kb, change.db)
    kd.publish_step(change.db)
    _expire()
    assert _held(change, card) == ("blocked", 1)


def test_review_held_for_a_pause_is_asked_and_counted_as_today(change):
    """Step 9 leaves the other holds as they are: with a hold for the time between them, the second hold for a pause
    is still the card's second."""
    from hermes_cli import kanban_delivery as kd
    from hermes_cli import kanban_delivery_admission as admission

    card = _waiting_review(change)

    def pause(on):
        change.kb.write_board_metadata("default", dispatch_paused_by_owner=on)
        admission.settle(REPO.lower()) if on else kd.publish_step(change.db)
    pause(True)
    assert _held(change, card) == ("blocked", 1)
    assert _served(change.kb, change.db)[card]["stop"] == "stopped_briefly"
    pause(False)
    assert _held(change, card) == ("ready", 1)
    _expire()
    assert _held(change, card) == ("blocked", 1) and _served(change.kb, change.db) == {}
    kd.publish_step(change.db)
    assert _held(change, card) == ("ready", 1)
    pause(True)
    assert _held(change, card) == ("triage", 2)


def test_only_the_queues_own_hold_for_the_time_is_hidden_from_the_owner():
    from hermes_cli import kanban_delivery as kd
    from hermes_cli import kanban_delivery_admission as admission
    from hermes_cli.kanban_delivery_deadline import held_for_time

    queue, held = kd._REVIEW_CREATOR, json.dumps({"reason": f"{admission._HELD} (progress_deadline)"})
    assert held_for_time(queue, held) is True
    for creator, payload in ((None, held), ("", held), ("raphael", held), (queue, None), (queue, ""), (queue, "{"),
                             (queue, "[]"), (queue, "7"), (queue, "{}"), (queue, '{"reason": null}'),
                             (queue, json.dumps({"reason": f"{admission._HELD} (board_paused)"})),
                             (queue, json.dumps({"reason": f"{admission._HELD} (progress_deadline)\0"})),
                             (queue, json.dumps({"reason": "Die Zeit ist abgelaufen 时间到了"}))):
        assert held_for_time(creator, payload) is False, (creator, payload)


# --- the question card ---------------------------------------------------------------------------------------------

def test_question_card_takes_the_title_and_the_project_of_the_change(change):
    """The title is the change's own, also with characters of many bytes; one that shows nothing gets the words the
    list has for it. The project is copied also when this process's profile does not know it."""
    from hermes_cli import kanban_delivery_deadline as deadline
    from hermes_cli.owner_workspace import owner_title

    parked = _twice(change.kb, change.host, change.db)
    for turn, (title, project) in enumerate((
            ("Änderung für 数据 🚀", "delivery-project"), ("one\0two", "project-of-another-profile"),
            ("", "delivery-project"), (" \t ", "delivery-project")), start=100):
        _raw(change.db, "UPDATE tasks SET title = ?, project_id = ? WHERE id = ?", title, project, change.tid)
        deadline._ask(dict(parked, generation=turn))
        card = _questions(change.db)[-1]
        assert (card["title"], card["project_id"]) == (title.strip() or owner_title(""), project), title
        assert _served(change.kb, change.db)[card["id"]]["text"] == QUESTION, title


def test_no_worker_runs_the_question_card(change):
    """Step 4: open or answered, no dispatcher pass starts it, also with a default assignee, which the same pass gives
    to an ordinary card that has none."""
    kb, db, host = change.kb, change.db, change.host
    (change.root / "profiles" / IMPLEMENTER).mkdir(parents=True, exist_ok=True)
    card = _asked(change)

    def dispatched(name) -> str:
        conn = kb.connect(db_path=db)
        try:
            plain = kb.create_task(conn, title=name)
            kb.dispatch_once(conn, board="default", spawn_fn=_reviewer_launch(host), default_assignee=IMPLEMENTER)
        finally:
            conn.close()
        return plain
    plain = dispatched("while it is open")
    assert host.unhandled == [("launch", plain)]
    assert _answer(kb, db, 2) == "recorded"
    assert host.unhandled == [("launch", plain), ("launch", dispatched("after the answer"))]
    [row] = _raw(db, "SELECT status, assignee, claim_lock FROM tasks WHERE id = ?", card["id"])
    assert row == {"status": "archived", "assignee": None, "claim_lock": None}
    assert _raw(db, "SELECT id FROM task_runs WHERE task_id = ?", card["id"]) == []


# --- a worker's card with the key of the question ------------------------------------------------------------------

BUILDER = "raphael-claude-worker"  # a governed Project board takes cards only for profiles the model policy knows


def _tool(name: str, args: dict) -> dict:
    """What a worker's own tool answers, called through the registry as the worker calls it."""
    from tools import kanban_ask_owner, kanban_tools  # noqa: F401  (each registers its tools)
    from tools.registry import registry

    answer = json.loads(registry.dispatch(name, args))
    assert "error" not in answer, answer
    return answer


def _planted(db, entry) -> str:
    """A worker of the change's board makes a card of its own with the real key of the turn ``entry``. The tool takes
    the key from the worker, and the creator from the worker's environment."""
    from hermes_cli import kanban_delivery_deadline as deadline

    made = _tool("kanban_create", {
        "title": "the pages of the shop", "assignee": BUILDER, "idempotency_key": deadline._key(entry)})
    assert _raw(db, "SELECT title, created_by, idempotency_key AS key FROM tasks WHERE id = ?", made["task_id"]) == [
        {"title": "the pages of the shop", "created_by": os.environ["HERMES_PROFILE"], "key": deadline._key(entry)}]
    return made["task_id"]


def _started(kb, root, db, name, card, monkeypatch) -> dict:
    """The dispatcher claims ``card`` of the board ``name``. Returns the environment it gives the card's worker."""
    (root / "profiles" / BUILDER).mkdir(parents=True, exist_ok=True)
    conn = kb.connect(db_path=db)
    try:
        claimed = kb.claim_task(conn, card, claimer=f"{BUILDER}:1")
    finally:
        conn.close()
    return _spawned_worker_env(kb, claimed, root / "work", name, monkeypatch)


def _answered_there(kb, root, db, name, card, choice, monkeypatch) -> None:
    """The worker of ``card`` asks the owner another question on it, and the owner answers ``choice``."""
    with monkeypatch.context() as patched:
        _become(_started(kb, root, db, name, card, monkeypatch), patched)
        asked = _tool("kanban_ask_owner", {
            "question": "Which page should I build first, the home page or the shop page?", "words": "optional",
            "choices": [{"n": 1, "sentence": "Build the home page first."},
                        {"n": 2, "sentence": "Build the shop page first."}]})
    assert (asked["task_id"], asked["status"]) == (card, "blocked")
    assert _answer(kb, db, choice) == "resumed"


def _own(db) -> list:
    """The cards of ``_questions`` that the queue made itself."""
    from hermes_cli.kanban_delivery import _REVIEW_CREATOR

    return [card for card in _questions(db) if card["created_by"] == _REVIEW_CREATOR]


def _stored(db, card) -> list:
    """All the board holds of ``card`` itself: its row and its events."""
    return [_raw(db, "SELECT * FROM tasks WHERE id = ?", card),
            _raw(db, "SELECT * FROM task_events WHERE task_id = ? ORDER BY id", card)]


def test_workers_card_with_the_key_does_not_stand_for_the_question(change):
    """The key can be worked out, so an open card that has it proves nothing: the owner is asked all the same, once, on
    the queue's own card and under the title of the change. The worker's card stays what it was."""
    kb, db = change.kb, change.db
    planted = _planted(db, _twice(kb, change.host, db))
    before = _stored(db, planted)
    for _ in range(4):
        _pass(change)
    assert len(_own(db)) == 1, "the owner was not asked on a card of the queue"
    [card] = _own(db)
    assert (card["title"], card["status"], card["assignee"]) == ("build solo", "blocked", None)
    assert {asked: question["text"] for asked, question in _served(kb, db).items()} == {card["id"]: QUESTION}
    assert _stored(db, planted) == before
    assert _slim(change.root) == PARKED and len(_returns(change.root)) == 1


@pytest.mark.parametrize("theirs, ours", [(1, 2), (2, 1)])
def test_answer_on_a_workers_card_with_the_key_decides_nothing(change, monkeypatch, theirs, ours):
    """The owner's choice ``theirs`` was about something else. The change waits for the answer to the queue's own
    question, and that one, the other choice here, decides."""
    kb, db = change.kb, change.db
    planted = _planted(db, _twice(kb, change.host, db))
    _answered_there(kb, change.root, db, "default", planted, theirs, monkeypatch)
    for _ in range(3):
        _pass(change)
    assert _slim(change.root) == PARKED and len(_returns(change.root)) == 1
    assert len(_own(db)) == 1, "the owner was not asked on a card of the queue"
    [card] = _own(db)
    assert {asked: question["text"] for asked, question in _served(kb, db).items()} == {card["id"]: QUESTION}
    assert _answer(kb, db, ours) == "recorded"
    for _ in range(3):
        _pass(change)
    assert (_slim(change.root), len(_returns(change.root))) == ((GRANTED, 2) if ours == 1 else (PARKED, 1))
    assert [(asked["id"], asked["status"]) for asked in _own(db)] == [(card["id"], "archived")]
    assert _raw(db, "SELECT id FROM tasks WHERE id = ? AND status = 'archived'", planted) == []


@pytest.mark.parametrize("theirs", [1, 2])
def test_answer_on_a_workers_card_does_not_touch_the_first_return(change, monkeypatch, theirs):
    """Planted before the time runs out the first time, when the key of that turn can already be worked out: the change
    goes back by itself all the same, once, and nobody is asked."""
    from hermes_cli import kanban_delivery_deadline as deadline

    kb, db = change.kb, change.db
    [holder] = _ledger(change.root)
    late = dict(holder, generation=holder["generation"] + 1)  # what the queue counts when the time runs out
    _answered_there(kb, change.root, db, "default", _planted(db, late), theirs, monkeypatch)
    assert deadline._key(_expire()) == deadline._key(late)
    for _ in range(3):
        _pass(change)
    assert _slim(change.root) == GRANTED and len(_returns(change.root)) == 1
    assert _own(db) == [] and _served(kb, db) == {}


@pytest.mark.parametrize("asked", [False, True])
def test_workers_card_with_the_key_does_not_close_with_the_change(change, asked):
    """The change is no longer valid: the queue closes its own question, if it has one, and no card of a worker."""
    kb, db = change.kb, change.db
    planted = _planted(db, _twice(kb, change.host, db))
    before = _stored(db, planted)
    if asked:
        _pass(change)
        assert [card["status"] for card in _own(db)] == ["blocked"]
    FAULTS["changed_commit"](change)
    for _ in range(2):
        _pass(change)
    assert _stored(db, planted) == before
    assert [card["status"] for card in _own(db)] == (["archived"] if asked else []) and _served(kb, db) == {}
    assert _slim(change.root) == PARKED and len(_returns(change.root)) == 1


@pytest.mark.parametrize("theirs, ours", [(1, 2), (2, 1)])
def test_workers_card_made_after_the_question_changes_nothing(change, monkeypatch, theirs, ours):
    """The tool makes no second card for a key that an open card has, so a worker's card follows the question only when
    the tool looked right before the queue asked. The queue keeps to its own card and its answer, and asks no more."""
    kb, db = change.kb, change.db
    parked = _twice(kb, change.host, db)
    new_id, first = kb._new_task_id, [lambda: _pass(change)]

    def overtaken():  # between the tool's look for the key and its write
        if first:
            first.pop()()
        return new_id()
    with monkeypatch.context() as patched:
        patched.setattr(kb, "_new_task_id", overtaken)
        planted = _planted(db, parked)
    [card] = _own(db)
    assert {asked["id"] for asked in _questions(db)} == {card["id"], planted}
    for _ in range(3):
        _pass(change)
    assert _own(db) == [card] and list(_served(kb, db)) == [card["id"]]
    assert _answer(kb, db, ours) == "recorded"
    _answered_there(kb, change.root, db, "default", planted, theirs, monkeypatch)
    for _ in range(3):
        _pass(change)
    assert (_slim(change.root), len(_returns(change.root))) == ((GRANTED, 2) if ours == 1 else (PARKED, 1))
    assert [(asked["id"], asked["status"]) for asked in _own(db)] == [(card["id"], "archived")]


def test_only_a_card_of_the_queue_itself_is_its_question(change):
    """Whatever stands as the creator of another card with the key, none at all included: its answer is not read, and
    the queue makes a card of its own for the turn, once."""
    from hermes_cli import kanban_delivery_deadline as deadline
    from hermes_cli.owner_questions import ANSWERED_EVENT

    db, parked = change.db, _twice(change.kb, change.host, change.db)
    for turn, creator in enumerate((
            None, "", "0", "-1", "Kanban-Delivery", "kanban-delivery ", "kanban-delivery\0", "kanban-delivery\0x",
            "看板-delivery"), start=-1):
        entry = dict(parked, generation=turn)
        planted = _planted(db, entry)
        _raw(db, "UPDATE tasks SET created_by = ? WHERE id = ?", creator, planted)
        _raw(db, "INSERT INTO task_events (task_id, kind, payload, created_at) VALUES (?, ?, ?, 1)", planted,
             ANSWERED_EVENT, '{"choice": 1}')
        assert deadline._question(entry) == (None, None), repr(creator)
        for _ in range(2):
            deadline._ask(entry)
        [card] = [own for own in _own(db) if own["idempotency_key"] == deadline._key(entry)]
        found, choice = deadline._question(entry)
        assert (found["id"], found["status"], choice) == (card["id"], "blocked", None), repr(creator)


def test_read_or_write_that_fails_asks_nothing_and_the_next_pass_asks_once(change, monkeypatch, caplog):
    """The board does not say who made a card, first when the queue looks for its own, then when it looks again before
    it asks; and it refuses the key of the card the queue made. That card would never be found again: none stays."""
    from hermes_cli import kanban_delivery_deadline as deadline

    db = change.db
    planted = _planted(db, _twice(change.kb, change.host, db))
    before = _raw(db, "SELECT * FROM tasks ORDER BY id")

    def unreadable():
        _raw(db, "ALTER TABLE tasks RENAME COLUMN created_by TO unreadable")

    def readable():
        _raw(db, "ALTER TABLE tasks RENAME COLUMN unreadable TO created_by")
    unreadable()
    assert deadline.released(REPO.lower()) == []
    readable()
    with monkeypatch.context() as patched:
        _meanwhile(patched, "returned", unreadable)  # the last read before the queue asks
        assert deadline.released(REPO.lower()) == []
    readable()
    for write in ("INSERT", "UPDATE"):  # however the key is written
        _raw(db, f"CREATE TRIGGER refused_{write} BEFORE {write} ON tasks WHEN NEW.idempotency_key IS NOT NULL "
                 "BEGIN SELECT RAISE(ABORT, 'disk I/O error'); END")
    assert deadline.released(REPO.lower()) == []
    for write in ("INSERT", "UPDATE"):
        _raw(db, f"DROP TRIGGER refused_{write}")
    assert _raw(db, "SELECT * FROM tasks ORDER BY id") == before and _slim(change.root) == PARKED
    for _ in range(2):
        _pass(change)
    [card] = _own(db)
    assert list(_served(change.kb, db)) == [card["id"]] and card["id"] != planted
    assert caplog.text.count("stays parked this pass") == 3  # each fault struck, and only the faults


def test_question_of_the_version_before_is_found_and_its_answer_counts(change):
    """That version gave ``create_task`` the key, with the same creator: open or answered, it is the question of its
    turn, and no second one is asked."""
    from hermes_cli import kanban_delivery as kd
    from hermes_cli import kanban_delivery_deadline as deadline
    from hermes_cli.owner_questions import hold_for_deadline

    kb, db = change.kb, change.db

    def asked_before(entry) -> str:
        with kb.connect_closing(db_path=db) as conn, kb.write_txn(conn):
            card = kb.create_task(conn, title="build solo", created_by=kd._REVIEW_CREATOR,
                                  idempotency_key=deadline._key(entry), board="default", owned_paths=[])
            hold_for_deadline(conn, card)
        return card
    first = asked_before(_twice(kb, change.host, db))
    for _ in range(2):
        _pass(change)
    assert [(asked["id"], asked["status"]) for asked in _questions(db)] == [(first, "blocked")]
    assert _answer(kb, db, 1) == "recorded"
    _pass(change)
    assert _slim(change.root) == GRANTED and len(_returns(change.root)) == 2
    second = asked_before(_expire())
    assert _answer(kb, db, 2) == "recorded"
    for _ in range(2):
        _pass(change)
    assert _slim(change.root) == PARKED and len(_returns(change.root)) == 2 and _served(kb, db) == {}
    assert [(asked["id"], asked["status"]) for asked in _questions(db)] == [
        (first, "archived"), (second, "archived")]


@pytest.mark.parametrize("theirs", [None, 1, 2])
def test_owner_of_a_project_is_asked_whatever_a_worker_of_its_board_planted(exact, host, monkeypatch, theirs):
    """On a governed Project board, through the list the owner opens. The card is made, and the queue runs, in the
    environment the dispatcher gives a worker of that board: its board, file and card pinned, a profile home."""
    from hermes_cli import owner_workspace as ow
    from plugins.dashboard_auth.raphael_workspace import model_policy

    facts = _project_delivery(exact, monkeypatch)
    kb, root, name, ctx = facts["kb"], facts["root"], facts["board"], facts["ctx"]
    db, home = facts["dbs"][name], root / "profiles" / BUILDER
    # The fixtures give every profile the reviewer's model, which such a board refuses for a builder's card.
    monkeypatch.setattr(ow, "resolve_task_assignment",
                        lambda profile, tier: model_policy.task_assignment_for(profile, "anthropic", tier))
    for pin in ("HERMES_KANBAN_DB", "HERMES_KANBAN_BOARD"):
        monkeypatch.delenv(pin)  # the dispatcher that starts a worker is pinned to no board itself
    _tick(kb, host, db, name)
    source = _ledger(root)[0]["source_task_id"]
    conn = kb.connect(db_path=db)
    try:
        work = kb.create_task(conn, title="other work", assignee=BUILDER, board=name)
    finally:
        conn.close()
    env = _started(kb, root, db, name, work, monkeypatch)
    assert (env["HERMES_KANBAN_DB"], env["HERMES_KANBAN_BOARD"], env["HERMES_KANBAN_TASK"], env["HERMES_HOME"]) == (
        str(db), name, work, str(home))
    _admission(home, REPO)
    _registered(db, source, exact[2], home=home)
    _raw(db, "UPDATE tasks SET project_id = ? WHERE id = ?", facts["project_id"], source)
    _expire(name)
    _tick(kb, host, db, name)  # behind the other board's change now
    _expire("zulu")
    _tick(kb, host, db, name)
    parked = _expire(name)
    with monkeypatch.context() as worker:
        _become(env, worker)
        planted = _planted(db, parked)
    if theirs is not None:
        _answered_there(kb, root, db, name, planted, theirs, monkeypatch)
    with monkeypatch.context() as worker:
        _become(env, worker)
        for _ in range(3):
            _tick(kb, host, db, name)
    assert [entry for entry in _slim(root) if entry[0] == name] == [(name, "parked", "progress_deadline")]
    decisions = ow.list_owner_decisions(ctx, owner_answer=True)["data"]
    assert [(asked["title"], asked["question"]["text"]) for asked in decisions] == [("build alpha", QUESTION)]
    [card] = _own(db)
    assert list(_served(kb, db)) == [card["id"]] and card["project_id"] == facts["project_id"]
    assert _answer(kb, db, 2) == "recorded"
    with monkeypatch.context() as worker:
        _become(env, worker)
        _tick(kb, host, db, name)
    assert ow.list_owner_decisions(ctx, owner_answer=True)["data"] == []
    assert [kept["board"] for kept in _returns(root)].count(name) == 1  # out of the queue, as the owner chose


# --- other boards, other stores ------------------------------------------------------------------------------------

def test_rule_reaches_every_board_from_a_workers_own_environment(exact, host, monkeypatch, tmp_path):
    """The environment the dispatcher gives a worker of proj-a: its own board, file and card pinned, a profile home.
    The rule still reads and writes the root's ledger and the boards alpha and beta, and nothing of proj-a. What it did
    is counted on the files themselves."""
    from hermes_cli import kanban_delivery_deadline as deadline

    facts = _two_deliveries(exact, monkeypatch, tmp_path, worker=True)
    kb, dbs, root, worker = facts["kb"], facts["dbs"], facts["root"], facts["worker"]
    names = ("HERMES_KANBAN_DB", "HERMES_KANBAN_BOARD", "HERMES_KANBAN_TASK", "HERMES_HOME")
    pins = {name: os.environ[name] for name in names}
    assert pins == {"HERMES_KANBAN_DB": str(worker["own_db"]), "HERMES_KANBAN_BOARD": "proj-a",
                    "HERMES_KANBAN_TASK": worker["work"], "HERMES_HOME": str(worker["profile_home"])}
    own = [_raw(worker["own_db"], f"SELECT * FROM {table} ORDER BY id") for table in ("tasks", "task_events")]
    _tick(kb, host, dbs["alpha"], "alpha")
    _raw(dbs["alpha"], "UPDATE tasks SET project_id = 'project-of-another-profile' WHERE id = ?", facts["a"][0])
    _expire("alpha")
    _tick(kb, host, dbs["beta"], "beta")  # beta's pass returns alpha's change, behind beta's
    assert _slim(root) == [("beta", "active", "granted"), ("alpha", "queued", "deadline_returned")]
    gone = _expire("beta")
    _tick(kb, host, dbs["alpha"], "alpha")
    _expire("alpha")
    for name in ("beta", "alpha", "beta"):
        _tick(kb, host, dbs[name], name)
    assert [(kept["board"], kept["source_task_id"]) for kept in _returns(root)] == [
        ("alpha", facts["a"][0]), ("beta", facts["b"][0])]
    [card] = _questions(dbs["alpha"])
    assert (card["title"], card["project_id"]) == ("build alpha", "project-of-another-profile")
    assert list(_served(kb, dbs["alpha"])) == [card["id"]] and _questions(dbs["beta"]) == []
    deadline._ask(gone)  # a question about beta's turn that went back, as a pass that stopped could leave it
    [old] = _questions(dbs["beta"])
    assert old["status"] == "blocked"
    _tick(kb, host, dbs["alpha"], "alpha")  # alpha's pass closes it on beta, and its own turn is still parked
    assert [(asked["id"], asked["status"]) for asked in _questions(dbs["beta"])] == [(old["id"], "archived")]
    assert _questions(dbs["alpha"]) == [card] and list(_served(kb, dbs["alpha"])) == [card["id"]]
    assert _answer(kb, dbs["alpha"], 1) == "recorded"
    _tick(kb, host, dbs["beta"], "beta")
    assert _slim(root) == [("beta", "active", "granted"), ("alpha", "queued", "deadline_returned")]
    assert {name: os.environ[name] for name in names} == pins
    assert [_raw(worker["own_db"], f"SELECT * FROM {table} ORDER BY id") for table in ("tasks", "task_events")] == own
    assert list(worker["profile_home"].rglob("delivery-admission.db")) == []


def test_board_that_is_no_longer_registered_is_never_replaced_by_this_process_own(change, monkeypatch):
    """The change's board is gone from the registry, and this process is pinned to a file of its own that does not
    exist: the entry stays parked and that file is not made."""
    from hermes_cli import kanban_delivery_admission as admission
    from hermes_cli import kanban_delivery_deadline as deadline

    parked = _twice(change.kb, change.host, change.db)
    own = change.root / "own" / "kanban.db"
    monkeypatch.setenv("HERMES_KANBAN_DB", str(own))
    monkeypatch.setattr(admission, "board_store", lambda name: None)
    assert deadline.released(REPO.lower()) == []
    deadline.close_stale(REPO.lower())
    with pytest.raises(admission.Unresolved):
        deadline._ask(parked)
    assert not own.exists() and _slim(change.root) == PARKED and _questions(change.db) == []


def test_record_of_another_shape_grants_nothing(change):
    """A table of that name that this version did not write: the return is not half done, and nothing is granted past
    it."""
    _expire()
    _set_ledger("CREATE TABLE admission_deadline_returns (something TEXT)")
    for _ in range(2):
        _pass(change)
    assert _slim(change.root) == PARKED and _questions(change.db) == []
    _set_ledger("DROP TABLE admission_deadline_returns")
    _pass(change)
    assert _slim(change.root) == GRANTED
