"""The kernel holds a card for the owner at its third review return.

Owner decision of 2026-12-16. ``_request_changes_within_txn`` records each
review return of a card as one ``changes_requested`` event. The returns are
counted since the owner's last answer on the card (its newest
``owner_answer_recorded`` event), or since the card was created. At the third,
``owner_questions.stop_at_review_limit`` holds the card in the transaction
that records the return: one ``owner_question_declared`` event of the stop
``review_limit`` with its fixed choices, and the block ``needs_input`` with
that question as its reason. So no fourth build can start between the return
and the stop. The first and the second return behave as before, and an owner
answer starts a new count from zero.

Every state a test proves is read by a second, read-only connection to the
board's own store, independent of the connection that wrote.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import owner_questions as oq
from hermes_cli import owner_workspace as ow

REASON = "fix the boundary"
# The fixed stop sentence of the owner text policy, asked when the reason is no plain question.
FIXED = "Raphael needs your answer before this work can continue."
REVIEW_LIMIT_CHOICES = [
    {"n": 1, "sentence": "Repair it once more with the reviewer's corrections."},
    {"n": 2, "sentence": "Stop this work and release nothing."},
]
# The longest question S2 takes, 500 code points of plain words, and one code point more.
LONGEST = ("Fix the boundary " * 30)[:500]
TOO_LONG = LONGEST + "m"


@pytest.fixture
def board(tmp_path, monkeypatch):
    """A real disposable default board under a temporary root."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    for key in (
        "HERMES_KANBAN_TASK", "HERMES_KANBAN_RUN_ID", "HERMES_KANBAN_DB",
        "HERMES_KANBAN_BOARD", "HERMES_KANBAN_ATTACHMENTS_ROOT",
    ):
        monkeypatch.delenv(key, raising=False)
    kb._INITIALIZED_PATHS.clear()
    kb.init_db()
    conn = kb.connect()
    try:
        yield conn
    finally:
        conn.close()


def _store_file(conn: sqlite3.Connection) -> str:
    return next(row[2] for row in conn.execute("PRAGMA database_list") if row[1] == "main")


def _observe(store_file: str, query: str, *params):
    """One value, as a second, read-only connection to the board sees it."""
    observer = sqlite3.connect(Path(store_file).as_uri() + "?mode=ro", uri=True)
    try:
        return observer.execute(query, params).fetchone()[0]
    finally:
        observer.close()


def _observed(conn: sqlite3.Connection, task_id: str) -> dict:
    """What a second, read-only connection to the board sees of the card."""
    observer = sqlite3.connect(Path(_store_file(conn)).as_uri() + "?mode=ro", uri=True)
    try:
        status, block_kind, run_id = observer.execute(
            "SELECT status, block_kind, current_run_id FROM tasks WHERE id = ?", (task_id,),
        ).fetchone()
        events = observer.execute(
            "SELECT kind, payload FROM task_events WHERE task_id = ? ORDER BY id", (task_id,),
        ).fetchall()
        runs = observer.execute(
            "SELECT COUNT(*) FROM task_runs WHERE task_id = ?", (task_id,),
        ).fetchone()[0]
    finally:
        observer.close()
    return {
        "status": status,
        "block_kind": block_kind,
        "run": run_id,
        "runs": runs,
        "returns": [kind for kind, _ in events].count("changes_requested"),
        "blocks": [json.loads(payload)["reason"] for kind, payload in events if kind == "blocked"],
        "declared": [json.loads(payload) for kind, payload in events if kind == oq.DECLARED_EVENT],
    }


def _held(question: str) -> dict:
    """The declaration of a review limit stop that asks *question*."""
    return {
        "object": "hermes.owner_workspace.owner_question",
        "schema_version": 1,
        "stop": "review_limit",
        "question": question,
        "choices": REVIEW_LIMIT_CHOICES,
        "words": "optional",
    }


def _park_for_review(conn, task_id, *, reviewer="reviewer"):
    """Park the card on the review lane and claim it as the reviewer."""
    task = kb.get_task(conn, task_id)
    assert task is not None
    assert kb.request_review(
        conn, task_id, summary="candidate ready", reviewer=reviewer,
        expected_run_id=task.current_run_id,
    ) is True
    claim = kb.claim_review_task(conn, task_id)
    assert claim is not None
    return claim.current_run_id


def _built_and_in_review(conn, task_id) -> int:
    """One build of the card, parked on the review lane: the review run."""
    assert kb.claim_task(conn, task_id) is not None
    return _park_for_review(conn, task_id)


def _returned(conn, task_id, *, reason=REASON) -> None:
    """One build of the card and one review that returns it to its builder."""
    review_run = _built_and_in_review(conn, task_id)
    assert kb.request_changes(
        conn, task_id, reason=reason, expected_run_id=review_run,
    ) == (True, "worker")


def _answer(conn, task_id) -> str:
    """The owner answers the card's question with its choice 1: the stop_ref answered."""
    owner = ow.resolve_owner_context()
    stop_ref = oq.decision_questions(conn, [task_id], owner)[task_id]["stop_ref"]
    assert oq.accept_answer(conn, task_id, stop_ref, 1, None, owner=owner) == "resumed"
    return stop_ref


def _finding(digest: str, n: int) -> dict:
    """Finding *n* of a typed changes-requested verdict on *digest*: a new one each round."""
    return {
        "severity": "major",
        "file": "src/app.py",
        "lines": f"{n}0-{n}9",
        "problem": f"off-by-one in loop bound {n}",
        "impact": "drops the last item in the batch",
        "smallest_fix": "use `<=` instead of `<` in the range check",
        "candidate_digest": digest,
    }


def _handed_back(conn, task_id, n: int) -> dict:
    """Build *n* of the card and the reviewer's typed findings on it."""
    review_run = _built_and_in_review(conn, task_id)
    return kb.submit_review_findings(
        conn, task_id, findings=[_finding(f"cand-{n}", n)],
        candidate_digest=f"cand-{n}", expected_run_id=review_run,
    )


def _with_returns(conn, count: int) -> str:
    """A ready card with *count* review returns, recorded as the previous version recorded them."""
    task_id = kb.create_task(conn, title="ship the widget", assignee="worker")
    with kb.write_txn(conn):
        for _ in range(count):
            kb._append_event(conn, task_id, "changes_requested", {
                "reason": REASON, "implementer": "worker", "reviewer": "reviewer", "status": "ready",
            })
    return task_id


class _ReturnsUnreadable:
    """The board's connection, on which each read of a card's review returns fails.

    ``sqlite3.Connection`` is an immutable C type, so the wrapper stands in for it.
    """

    def __init__(self, conn):
        self._conn = conn

    def execute(self, sql, *args, **kwargs):
        if "changes_requested" in sql and sql.lstrip().upper().startswith("SELECT"):
            raise sqlite3.OperationalError("disk I/O error")
        return self._conn.execute(sql, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._conn, name)


def test_the_third_return_holds_the_card_with_one_review_limit_question(board):
    """Acceptance 1: the third return blocks the card ``needs_input`` with one
    ``review_limit`` question and its fixed choices, served on the Decisions
    list, and makes no run."""
    tid = kb.create_task(board, title="ship the widget", assignee="worker")
    for _ in range(3):
        _returned(board, tid)

    seen = _observed(board, tid)
    assert (seen["status"], seen["block_kind"], seen["run"]) == ("blocked", "needs_input", None)
    assert seen["returns"] == 3
    assert seen["declared"] == [_held(REASON)]
    assert seen["blocks"] == [REASON]
    # Three builds and three reviews: the stop made no run of its own.
    assert seen["runs"] == 6
    assert oq.current_questions(board, [tid])[tid][1] == _held(REASON)
    served = oq.decision_questions(board, [tid], ow.resolve_owner_context())[tid]
    assert (served["stop"], served["text"], served["choices"], served["words"]) == (
        "review_limit", REASON, REVIEW_LIMIT_CHOICES, "optional",
    )


def test_the_stop_is_written_in_the_transaction_that_records_the_third_return(board, monkeypatch):
    """Acceptance 1: while the stop is written, the third return is recorded
    in the writer's open transaction and no other connection sees it yet."""
    tid = kb.create_task(board, title="ship the widget", assignee="worker")
    for _ in range(2):
        _returned(board, tid)
    review_run = _built_and_in_review(board, tid)
    store = _store_file(board)
    seen = []
    block = kb._block_task_within_txn

    def observed_block(conn, task_id, **kwargs):
        seen.append({
            "in_transaction": conn.in_transaction,
            "writer_returns": conn.execute(
                "SELECT COUNT(*) FROM task_events WHERE task_id = ? AND kind = 'changes_requested'",
                (task_id,),
            ).fetchone()[0],
            "writer_declared": conn.execute(
                "SELECT COUNT(*) FROM task_events WHERE task_id = ? AND kind = ?",
                (task_id, oq.DECLARED_EVENT),
            ).fetchone()[0],
            "others_returns": _observe(
                store,
                "SELECT COUNT(*) FROM task_events WHERE task_id = ? AND kind = 'changes_requested'",
                task_id,
            ),
            "others_status": _observe(store, "SELECT status FROM tasks WHERE id = ?", task_id),
        })
        return block(conn, task_id, **kwargs)

    monkeypatch.setattr(kb, "_block_task_within_txn", observed_block)
    assert kb.request_changes(board, tid, reason=REASON, expected_run_id=review_run) == (True, "worker")

    assert seen == [{
        "in_transaction": True, "writer_returns": 3, "writer_declared": 1,
        "others_returns": 2, "others_status": "running",
    }]
    after = _observed(board, tid)
    assert (after["status"], after["returns"], after["declared"]) == ("blocked", 3, [_held(REASON)])


@pytest.mark.parametrize("failing", ["declaration", "block"])
def test_a_stop_that_cannot_be_written_rolls_the_third_return_back(board, monkeypatch, failing):
    """A write that fails after the transaction opened: the return, the
    question and the block are all undone, and the review run goes on."""
    tid = kb.create_task(board, title="ship the widget", assignee="worker")
    for _ in range(2):
        _returned(board, tid)
    review_run = _built_and_in_review(board, tid)
    if failing == "declaration":
        append = kb._append_event

        def failing_append(conn, task_id, kind, *args, **kwargs):
            if kind == oq.DECLARED_EVENT:
                raise sqlite3.OperationalError("disk I/O error")
            return append(conn, task_id, kind, *args, **kwargs)

        monkeypatch.setattr(kb, "_append_event", failing_append)
    else:
        def failing_block(*_args, **_kwargs):
            raise sqlite3.OperationalError("disk I/O error")

        monkeypatch.setattr(kb, "_block_task_within_txn", failing_block)

    with pytest.raises(sqlite3.OperationalError):
        kb.request_changes(board, tid, reason=REASON, expected_run_id=review_run)

    seen = _observed(board, tid)
    assert (seen["status"], seen["run"]) == ("running", review_run)
    assert (seen["returns"], seen["declared"], seen["blocks"]) == (2, [], [])


def test_a_read_of_the_returns_that_fails_rolls_the_third_return_back(board):
    """A read that raises inside the transaction: nothing of the return is kept."""
    tid = kb.create_task(board, title="ship the widget", assignee="worker")
    for _ in range(2):
        _returned(board, tid)
    review_run = _built_and_in_review(board, tid)

    with pytest.raises(sqlite3.OperationalError):
        kb.request_changes(
            _ReturnsUnreadable(board), tid, reason=REASON, expected_run_id=review_run,
        )

    seen = _observed(board, tid)
    assert (seen["status"], seen["run"]) == ("running", review_run)
    assert (seen["returns"], seen["declared"], seen["blocks"]) == (2, [], [])


def test_no_fourth_build_is_dispatched_for_the_held_card(board, all_assignees_spawnable):
    """Acceptance 1: no claim, no promotion and no dispatcher tick starts a
    fourth build; the control card proves the tick really spawns."""
    spawns = []

    def fake_spawn(task, *_rest, **_named):
        spawns.append(task.id)
        return 4242

    tid = kb.create_task(board, title="ship the widget", assignee="worker")
    for _ in range(3):
        _returned(board, tid)

    assert kb.claim_task(board, tid) is None
    control = kb.create_task(board, title="control", assignee="worker")
    kb.recompute_ready(board)
    kb.dispatch_once(board, spawn_fn=fake_spawn)

    assert control in spawns, spawns
    assert tid not in spawns, spawns
    seen = _observed(board, tid)
    assert (seen["status"], seen["block_kind"], seen["runs"]) == ("blocked", "needs_input", 6)


def test_the_first_and_the_second_return_behave_as_before(board):
    """Acceptance 2: after the first and after the second return the card is
    ready for its builder, with no block and no question, and a third build
    starts as before."""
    tid = kb.create_task(board, title="ship the widget", assignee="worker")
    for returns in (1, 2):
        _returned(board, tid)
        seen = _observed(board, tid)
        assert (seen["status"], seen["block_kind"], seen["run"]) == ("ready", None, None)
        assert (seen["returns"], seen["declared"], seen["blocks"]) == (returns, [], [])
        assert kb.get_task(board, tid).assignee == "worker"
        assert oq.current_questions(board, [tid]) == {}

    assert kb.claim_task(board, tid) is not None


def test_an_owner_answer_starts_a_new_count_from_zero(board):
    """Acceptance 3: after the owner's answer, two further returns do not
    hold the card and the third one after the answer does, with a new
    question."""
    tid = kb.create_task(board, title="ship the widget", assignee="worker")
    for _ in range(3):
        _returned(board, tid)
    answered = _answer(board, tid)
    assert _observed(board, tid)["status"] == "ready"

    for _ in range(2):
        _returned(board, tid)
        seen = _observed(board, tid)
        assert seen["status"] == "ready"
        assert (seen["declared"], seen["blocks"]) == ([_held(REASON)], [REASON])

    _returned(board, tid)
    seen = _observed(board, tid)
    assert (seen["status"], seen["block_kind"], seen["returns"]) == ("blocked", "needs_input", 6)
    assert seen["declared"] == [_held(REASON), _held(REASON)]
    assert seen["blocks"] == [REASON, REASON]
    served = oq.decision_questions(board, [tid], ow.resolve_owner_context())[tid]
    assert served["stop"] == "review_limit"
    assert served["stop_ref"] != answered


def test_an_answer_to_the_builders_own_question_starts_a_new_count_too(board):
    """Card point 4: any owner answer on the card starts a new count, also the
    answer to a question its builder asked between two returns."""
    tid = kb.create_task(board, title="ship the widget", assignee="worker")
    for _ in range(2):
        _returned(board, tid)
    claimed = kb.claim_task(board, tid)
    oq.declare_owner_question(
        board, tid, "question", "Which sign up page should Raphael build first?",
        [{"n": 1, "sentence": "Build the short form with one field."}], "optional",
        board=kb.DEFAULT_BOARD, expected_run_id=claimed.current_run_id,
    )
    _answer(board, tid)

    for _ in range(2):
        _returned(board, tid)
        assert _observed(board, tid)["status"] == "ready"
    _returned(board, tid)
    seen = _observed(board, tid)
    assert (seen["status"], seen["returns"]) == ("blocked", 5)
    assert seen["declared"][-1] == _held(REASON)


def test_the_returns_of_another_card_do_not_count(board):
    """Card point 1: each card counts its own returns."""
    first = kb.create_task(board, title="ship the widget", assignee="worker")
    second = kb.create_task(board, title="ship the gadget", assignee="worker")
    for _ in range(2):
        _returned(board, first)
        _returned(board, second)
    assert [_observed(board, tid)["status"] for tid in (first, second)] == ["ready", "ready"]

    _returned(board, first)
    assert _observed(board, first)["status"] == "blocked"
    seen = _observed(board, second)
    assert (seen["status"], seen["declared"]) == ("ready", [])


def test_a_card_resumed_without_an_answer_is_held_again_at_its_next_return(board):
    """Only an owner answer starts a new count: a card resumed by hand is held
    again at its next return, with one open question."""
    tid = kb.create_task(board, title="ship the widget", assignee="worker")
    for _ in range(3):
        _returned(board, tid)
    assert kb.unblock_task(board, tid) is True
    assert _observed(board, tid)["status"] == "ready"

    _returned(board, tid)
    seen = _observed(board, tid)
    assert (seen["status"], seen["returns"]) == ("blocked", 4)
    assert seen["declared"] == [_held(REASON), _held(REASON)]
    assert oq.current_questions(board, [tid])[tid][1] == _held(REASON)


def test_the_stop_is_written_once(board):
    """A card that already waits on its question gets no second question and
    no second block, and no fourth return can be recorded on it."""
    tid = kb.create_task(board, title="ship the widget", assignee="worker")
    for _ in range(3):
        _returned(board, tid)
    before = _observed(board, tid)

    with kb.write_txn(board):
        oq.stop_at_review_limit(board, tid, REASON)
    assert kb.request_changes(board, tid, reason=REASON) == (False, "task is not in an active review run")

    assert _observed(board, tid) == before
    assert len(before["declared"]) == 1


def test_a_card_waiting_on_a_parent_is_held_and_resumes_to_wait_for_it(board):
    """A third return that lands the card in todo, as its parent is not done,
    holds it the same way; the owner's answer gives it back to the wait."""
    tid = kb.create_task(board, title="ship the widget", assignee="worker")
    for _ in range(2):
        _returned(board, tid)
    review_run = _built_and_in_review(board, tid)
    parent = kb.create_task(board, title="migrate the schema", assignee="worker")
    kb.link_tasks(board, parent, tid)

    assert kb.request_changes(board, tid, reason=REASON, expected_run_id=review_run) == (True, "worker")
    seen = _observed(board, tid)
    assert (seen["status"], seen["block_kind"], seen["declared"]) == ("blocked", "needs_input", [_held(REASON)])

    _answer(board, tid)
    assert _observed(board, tid)["status"] == "todo"


def test_the_typed_handback_is_held_at_its_third_return_with_the_fixed_sentence(board):
    """The reviewer's typed findings return the card through the same
    transition: the third handback holds the card. Its reason names the
    findings file, so the question is the fixed stop sentence."""
    tid = kb.create_task(board, title="ship the widget", assignee="worker")
    for n in (1, 2):
        assert _handed_back(board, tid, n)["outcome"] == "handed_back"
        assert _observed(board, tid)["status"] == "ready"

    verdict = _handed_back(board, tid, 3)

    assert verdict["outcome"] == "handed_back", verdict
    seen = _observed(board, tid)
    assert (seen["status"], seen["block_kind"], seen["returns"]) == ("blocked", "needs_input", 3)
    assert (seen["declared"], seen["blocks"]) == ([_held(FIXED)], [FIXED])
    assert _observe(
        _store_file(board),
        "SELECT COUNT(*) FROM task_events WHERE task_id = ? AND kind = 'review_findings_delivered'",
        tid,
    ) == 3


def test_a_failed_stop_in_the_typed_handback_leaves_no_findings_behind(board, monkeypatch):
    """A write of the stop that fails undoes the whole third handback: its
    attachment, its return and its staged findings file."""
    tid = kb.create_task(board, title="ship the widget", assignee="worker")
    for n in (1, 2):
        assert _handed_back(board, tid, n)["outcome"] == "handed_back"
    folder = kb.task_attachments_dir(tid)
    files = sorted(path.name for path in folder.iterdir())
    append = kb._append_event

    def failing_append(conn, task_id, kind, *args, **kwargs):
        if kind == oq.DECLARED_EVENT:
            raise sqlite3.OperationalError("disk I/O error")
        return append(conn, task_id, kind, *args, **kwargs)

    review_run = _built_and_in_review(board, tid)
    monkeypatch.setattr(kb, "_append_event", failing_append)
    with pytest.raises(sqlite3.OperationalError):
        kb.submit_review_findings(
            board, tid, findings=[_finding("cand-3", 3)], candidate_digest="cand-3",
            expected_run_id=review_run,
        )

    seen = _observed(board, tid)
    assert (seen["status"], seen["run"], seen["returns"], seen["declared"]) == ("running", review_run, 2, [])
    assert _observe(
        _store_file(board), "SELECT COUNT(*) FROM task_attachments WHERE task_id = ?", tid,
    ) == 2
    assert sorted(path.name for path in folder.iterdir()) == files


@pytest.mark.parametrize("reason, question", [
    pytest.param(LONGEST, LONGEST, id="500-code-points"),
    pytest.param("Prüfe die Zählung für Montag, bitte.", "Prüfe die Zählung für Montag, bitte.", id="multibyte"),
    pytest.param("修正してください。", "修正してください。", id="unspaced-script"),
    pytest.param(TOO_LONG, FIXED, id="501-code-points"),
    pytest.param("fix\x00the boundary", FIXED, id="nul"),
    pytest.param("Please check config/settings.py", FIXED, id="path"),
    pytest.param("-1", FIXED, id="negative-number"),
])
def test_the_question_is_the_reviewers_reason_when_it_is_plain_text(board, reason, question):
    """S2 decides the question: the reason of the third return, unchanged,
    when it is 1 to 500 code points of plain words, else the fixed sentence."""
    tid = kb.create_task(board, title="ship the widget", assignee="worker")
    for _ in range(2):
        _returned(board, tid)
    _returned(board, tid, reason=reason)

    seen = _observed(board, tid)
    assert seen["status"] == "blocked"
    assert (seen["declared"], seen["blocks"]) == ([_held(question)], [question])
    assert seen["declared"][0]["question"].encode("utf-8") == question.encode("utf-8")


@pytest.mark.parametrize("reason", ["", "   ", None])
def test_no_reason_asks_the_fixed_sentence(board, reason):
    """An empty, blank or missing reason, which no caller of the transition
    passes today, asks the fixed sentence."""
    tid = _with_returns(board, 3)

    with kb.write_txn(board):
        oq.stop_at_review_limit(board, tid, reason)

    seen = _observed(board, tid)
    assert (seen["status"], seen["block_kind"], seen["run"]) == ("blocked", "needs_input", None)
    assert (seen["declared"], seen["blocks"]) == ([_held(FIXED)], [FIXED])


@pytest.mark.parametrize("returns", [0, 2])
def test_a_card_under_three_returns_is_left_as_it_is(board, returns):
    """Zero returns, or fewer than three, hold nothing."""
    tid = _with_returns(board, returns)
    before = _observed(board, tid)

    with kb.write_txn(board):
        oq.stop_at_review_limit(board, tid, REASON)

    assert _observed(board, tid) == before
    assert before["status"] == "ready"


@pytest.mark.parametrize("asked", [
    pytest.param("t_missing", id="missing"),
    pytest.param("", id="empty"),
    pytest.param("{}é", id="multibyte"),
    pytest.param("{}\x00", id="nul"),
])
def test_a_card_id_the_board_does_not_hold_is_left_as_it_is(board, asked):
    """A card id the board does not hold writes nothing and raises nothing:
    also an empty one, or the id of a card at its third return with one more
    character, multibyte or NUL."""
    tid = _with_returns(board, 3)
    store = _store_file(board)
    events = _observe(store, "SELECT COUNT(*) FROM task_events")

    with kb.write_txn(board):
        oq.stop_at_review_limit(board, asked.format(tid), REASON)

    assert _observe(store, "SELECT COUNT(*) FROM task_events") == events
    assert _observed(board, tid)["status"] == "ready"


def test_returns_recorded_by_the_previous_version_count(board):
    """A card the previous version returned eleven times, one of them with no
    payload, is not changed by the upgrade and is held at its next return."""
    tid = _with_returns(board, 10)
    with kb.write_txn(board):
        kb._append_event(board, tid, "changes_requested", None)
    assert _observed(board, tid)["status"] == "ready"

    _returned(board, tid)

    seen = _observed(board, tid)
    assert (seen["status"], seen["returns"]) == ("blocked", 12)
    assert (seen["declared"], seen["blocks"]) == ([_held(REASON)], [REASON])
