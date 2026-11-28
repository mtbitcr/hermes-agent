"""A worker asks the owner a question on its own card, and the card waits.

Card P1 of the plan for how the owner answers a stopped card, with decisions
S1 to S3 and S6. In one write transaction
``owner_questions.declare_owner_question`` checks the question and its
choices the way the owner text policy checks anything the owner reads,
records one ``owner_question_declared`` task event and holds the card
``needs_input`` with the question as its reason; ``kanban_task_blocked``
fires once that transaction committed. Every refusal writes nothing.
``owner_questions.current_questions`` reads back the question each card waits
on now. Nothing is shown to the owner yet.

Every count a test proves is read by a second, read-only connection to the
board's own store, independent of the connection that wrote.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli import kanban_added_test_file as atf
from hermes_cli import kanban_db as kb
from hermes_cli import owner_questions as oq
from hermes_cli.owner_text import check_owner_text
from hermes_cli.plugins import get_plugin_manager

QUESTION = "Which sign up page should Raphael build first?"
SENTENCES = (
    "Build the short form with one field.",
    "Build the long form with every field.",
    "Build both forms and let people pick.",
    "Wait until the designer has drawn both forms.",
    "Ask the designer for a third form.",
)
# A reviewer's summary of its corrections: two sentences on two lines.
REVIEW_SUMMARY = (
    "The reviewer asked for two corrections.\n"
    "The title must be clearer and the form must be shorter."
)
REVIEW_LIMIT_CHOICES = [
    {"n": 1, "sentence": "Repair it once more with the reviewer's corrections."},
    {"n": 2, "sentence": "Stop this work and release nothing."},
]
PLAIN_STOP = "Raphael needs your answer on the sign up page."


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


@pytest.fixture
def fired_hooks():
    """Each ``kanban_task_blocked`` call, with the card's status as a second,
    read-only connection to ``store`` (set by the test) saw it while the hook
    ran: a hook fired inside the transaction would still see the card running.
    """
    manager = get_plugin_manager()
    saved = {name: list(callbacks) for name, callbacks in manager._hooks.items()}
    seen = SimpleNamespace(store=None, fired=[])

    def capture(**fields) -> None:
        fields.pop("telemetry_schema_version", None)
        status = _observe(
            seen.store, "SELECT status FROM tasks WHERE id = ?", fields["task_id"],
        )
        seen.fired.append((fields, status))

    manager._hooks.setdefault("kanban_task_blocked", []).append(capture)
    try:
        yield seen
    finally:
        manager._hooks = saved


def _store_file(conn: sqlite3.Connection) -> str:
    return next(row[2] for row in conn.execute("PRAGMA database_list") if row[1] == "main")


def _observe(store_file: str, query: str, *params):
    """One value, as a second, read-only connection to the board sees it."""
    observer = sqlite3.connect(Path(store_file).as_uri() + "?mode=ro", uri=True)
    try:
        return observer.execute(query, params).fetchone()[0]
    finally:
        observer.close()


def _observed_state(store_file: str, task_id: str) -> dict:
    """What another connection sees of the card and the whole board."""
    return {
        "status": _observe(store_file, "SELECT status FROM tasks WHERE id = ?", task_id),
        "block_kind": _observe(
            store_file, "SELECT block_kind FROM tasks WHERE id = ?", task_id,
        ),
        "declarations": _observe(
            store_file,
            "SELECT COUNT(*) FROM task_events WHERE task_id = ? AND kind = ?",
            task_id, oq.DECLARED_EVENT,
        ),
        "events": _observe(store_file, "SELECT COUNT(*) FROM task_events"),
        "open_runs": _observe(
            store_file,
            "SELECT COUNT(*) FROM task_runs WHERE task_id = ? AND ended_at IS NULL",
            task_id,
        ),
    }


def _running_card(conn: sqlite3.Connection, title: str = "sign up page") -> tuple[str, int]:
    """(card, run) of a card a worker claimed and is working on."""
    task_id = kb.create_task(conn, title=title, assignee="builder")
    claimed = kb.claim_task(conn, task_id)
    assert claimed is not None and claimed.status == "running"
    return task_id, claimed.current_run_id


def _resumed_and_claimed(conn: sqlite3.Connection, task_id: str) -> int:
    """The new run of *task_id* once it was resumed and a worker claimed it again."""
    assert kb.unblock_task(conn, task_id) is True
    claimed = kb.claim_task(conn, task_id)
    assert claimed is not None and claimed.status == "running"
    return claimed.current_run_id


def _choices(count: int) -> list[dict]:
    return [{"n": n, "sentence": SENTENCES[n - 1]} for n in range(1, count + 1)]


def _question_of(length: int) -> str:
    """A plain question of exactly *length* code points, and more bytes than that."""
    text = "Should Raphael build the café sign up page" + " and then the café menu page" * 20
    return text[: length - 1] + "?"


def _sentence_of(length: int) -> str:
    """One plain sentence of exactly *length* code points."""
    text = "Build the sign up form with a short title" + " and a clear button" * 10
    return text[: length - 1] + "."


def _declare(conn, task_id, run_id, stop, question, choices, words):
    return oq.declare_owner_question(
        conn, task_id, stop, question, choices, words,
        board=kb.DEFAULT_BOARD, expected_run_id=run_id,
    )


def _declared_payloads(conn: sqlite3.Connection, task_id: str) -> list[dict]:
    return [e.payload for e in kb.list_events(conn, task_id) if e.kind == oq.DECLARED_EVENT]


def _blocked_event_ids(conn: sqlite3.Connection, task_id: str) -> list[int]:
    return [e.id for e in kb.list_events(conn, task_id) if e.kind == "blocked"]


def test_the_review_limit_choices_pass_the_owner_text_policy_unchanged():
    """S3 and S2: the two fixed choices, which the read-time check runs on again."""
    assert [
        {"n": n, "sentence": sentence}
        for n, sentence in enumerate(oq.REVIEW_LIMIT_CHOICES, start=1)
    ] == REVIEW_LIMIT_CHOICES
    for choice in REVIEW_LIMIT_CHOICES:
        assert check_owner_text(choice["sentence"], "planner_prose") == choice["sentence"]


def test_the_review_limit_choices_pass_the_module_s_own_choice_check():
    """S2 and S3: each fixed choice passes the same check a worker's choice
    must pass."""
    for n, sentence in enumerate(oq.REVIEW_LIMIT_CHOICES, start=1):
        assert oq._plain_text(
            sentence, f"the sentence of choice {n}", limit=oq.MAX_CHOICE_LENGTH, sentence=True,
        ) == sentence


# ---------------------------------------------------------------------------
# Card P1 test (a): one event and the hold, in one transaction.
# ---------------------------------------------------------------------------


def test_a_declared_question_holds_the_card_needs_input_with_one_event_and_the_question_as_reason(
    board, monkeypatch, fired_hooks,
):
    """Card P1 test (a), S1: one ``owner_question_declared`` event and the
    ``needs_input`` hold with the question as its reason, written on one open
    transaction; ``kanban_task_blocked`` fires once, after the commit."""
    task_id, run_id = _running_card(board)
    store = fired_hooks.store = _store_file(board)
    before = _observed_state(store, task_id)
    hold = kb._block_task_within_txn
    seen: dict = {}

    def observed_hold(conn, held_task_id, **kwargs):
        blocked = hold(conn, held_task_id, **kwargs)
        seen["kwargs"] = kwargs
        seen["in_transaction"] = conn.in_transaction
        seen["writer"] = (
            conn.execute(
                "SELECT COUNT(*) FROM task_events WHERE task_id = ? AND kind = ?",
                (held_task_id, oq.DECLARED_EVENT),
            ).fetchone()[0],
            conn.execute("SELECT status FROM tasks WHERE id = ?", (held_task_id,)).fetchone()[0],
        )
        seen["observer"] = _observed_state(store, held_task_id)
        return blocked

    monkeypatch.setattr(kb, "_block_task_within_txn", observed_hold)

    _declare(board, task_id, run_id, "question", QUESTION, _choices(2), "optional")

    # The declaration and the hold are written on one open transaction that
    # no other connection can see until it commits.
    assert seen["in_transaction"] is True
    assert seen["kwargs"]["kind"] == "needs_input"
    assert seen["kwargs"]["reason"] == QUESTION
    assert seen["kwargs"]["expected_run_id"] == run_id
    assert seen["writer"] == (1, "blocked")
    assert seen["observer"] == before
    assert _observed_state(store, task_id) == {
        **before,
        "status": "blocked",
        "block_kind": "needs_input",
        "declarations": 1,
        "events": before["events"] + 2,  # the declaration and the hold's "blocked"
        "open_runs": 0,
    }
    (declared,) = [
        e for e in kb.list_events(board, task_id) if e.kind == "owner_question_declared"
    ]
    assert declared.payload == {
        "object": "hermes.owner_workspace.owner_question",
        "schema_version": 1,
        "stop": "question",
        "question": QUESTION,
        "choices": [
            {"n": 1, "sentence": SENTENCES[0]},
            {"n": 2, "sentence": SENTENCES[1]},
        ],
        "words": "optional",
    }
    (blocked,) = [e for e in kb.list_events(board, task_id) if e.kind == "blocked"]
    assert blocked.payload["reason"] == QUESTION
    assert blocked.payload["kind"] == "needs_input"
    assert declared.id < blocked.id
    assert _observe(store, "SELECT outcome FROM task_runs WHERE id = ?", run_id) == "blocked"
    # kanban_task_blocked fired once, after the commit.
    ((fields, status_seen),) = fired_hooks.fired
    assert status_seen == "blocked"
    assert fields["task_id"] == task_id
    assert fields["board"] == kb.DEFAULT_BOARD
    assert fields["reason"] == QUESTION
    assert fields["run_id"] == run_id
    # The question is the card's current one, from the hold it wrote (S6).
    assert oq.current_questions(board, [task_id]) == {task_id: (blocked.id, declared.payload)}


@pytest.mark.parametrize(
    "count, words", [(0, "required"), (1, "optional"), (2, "required"), (3, "optional"), (4, "optional")],
)
def test_zero_to_four_choices_are_recorded_as_given(board, count, words):
    """S1 and S2: a worker supplies 0 to 4 choices; the event holds exactly the S1 payload."""
    task_id, run_id = _running_card(board)

    _declare(board, task_id, run_id, "question", QUESTION, _choices(count), words)

    assert _declared_payloads(board, task_id) == [{
        "object": "hermes.owner_workspace.owner_question",
        "schema_version": 1,
        "stop": "question",
        "question": QUESTION,
        "choices": _choices(count),
        "words": words,
    }]


def test_a_question_of_500_code_points_and_a_choice_of_160_are_accepted(board):
    """S2: the limits count code points; a question of 500 code points is more bytes."""
    task_id, run_id = _running_card(board)
    question, sentence = _question_of(500), _sentence_of(160)
    assert len(question) == 500 < len(question.encode("utf-8")) and len(sentence) == 160

    _declare(board, task_id, run_id, "question", question, [{"n": 1, "sentence": sentence}], "optional")

    (payload,) = _declared_payloads(board, task_id)
    assert payload["question"] == question
    assert payload["choices"] == [{"n": 1, "sentence": sentence}]
    (blocked,) = [e for e in kb.list_events(board, task_id) if e.kind == "blocked"]
    assert blocked.payload["reason"] == question


# ---------------------------------------------------------------------------
# Card P1 test (b): each refused text writes nothing.
# ---------------------------------------------------------------------------


def _with_choice(sentence: str) -> list[dict]:
    return [{"n": 1, "sentence": SENTENCES[0]}, {"n": 2, "sentence": sentence}]


# case -> (stop, question, choices, words) for the card with id task_id.
REFUSED_TEXTS = {
    "a path": lambda task_id: (
        "question", "Should Raphael copy /root/site/index.html into the new folder?",
        _choices(2), "optional",
    ),
    "a card id": lambda task_id: (
        "question", f"Should Raphael wait for {task_id} to finish first?", _choices(2), "optional",
    ),
    "a commit id": lambda task_id: (
        "question", "Should Raphael keep commit 0a1b2c3 as it is?", _choices(2), "optional",
    ),
    "a model name": lambda task_id: (
        "question", "Should Raphael ask GPT-5 to write the page?", _choices(2), "optional",
    ),
    "501 code points": lambda task_id: ("question", _question_of(501), _choices(2), "optional"),
    "5 choices": lambda task_id: ("question", QUESTION, _choices(5), "optional"),
    "0 choices with words optional": lambda task_id: ("question", QUESTION, [], "optional"),
}


@pytest.mark.parametrize("case", sorted(REFUSED_TEXTS))
def test_card_p1_b_a_refused_text_writes_nothing(board, fired_hooks, case):
    """Card P1 test (b), S2: the declaration is refused with a plain error and nothing is written."""
    task_id, run_id = _running_card(board)
    stop, question, choices, words = REFUSED_TEXTS[case](task_id)
    store = fired_hooks.store = _store_file(board)
    before = _observed_state(store, task_id)

    with pytest.raises(ValueError):
        _declare(board, task_id, run_id, stop, question, choices, words)

    assert _observed_state(store, task_id) == before
    assert before["status"] == "running" and before["declarations"] == 0
    assert board.in_transaction is False
    assert fired_hooks.fired == []
    assert oq.current_questions(board, [task_id]) == {}


# The rule for a choice, as the owner decided it (S2): one line of 1 to 160
# code points that passes the owner text policy unchanged and holds a letter
# or a digit; its sentences are not counted. Each text below passes the owner
# text policy unchanged, so the one property its test is about decides alone.


def test_a_choice_of_160_code_points_is_stored_unchanged_and_one_of_161_is_refused(
    board, fired_hooks,
):
    """S2: a choice of 161 code points is refused and nothing is written; the
    same choice one code point shorter, 160, is then stored unchanged."""
    longest, too_long = _sentence_of(160), _sentence_of(161)
    assert (len(longest), len(too_long)) == (160, 161)
    for sentence in (longest, too_long):
        assert check_owner_text(sentence, "planner_prose") == sentence
    task_id, run_id = _running_card(board)
    store = fired_hooks.store = _store_file(board)
    before = _observed_state(store, task_id)

    with pytest.raises(ValueError, match="choice 2 must be"):
        _declare(board, task_id, run_id, "question", QUESTION, _with_choice(too_long), "optional")

    assert _observed_state(store, task_id) == before
    assert before["status"] == "running" and before["declarations"] == 0
    assert board.in_transaction is False
    assert fired_hooks.fired == []
    assert oq.current_questions(board, [task_id]) == {}

    _declare(board, task_id, run_id, "question", QUESTION, _with_choice(longest), "optional")

    (payload,) = _declared_payloads(board, task_id)
    assert payload["choices"] == _with_choice(longest)


def test_a_choice_with_a_line_break_is_refused_with_nothing_written(board, fired_hooks):
    """S2: a choice is one line; the two sentences one line may hold are
    refused across two lines, and nothing is written."""
    sentence = "Use the short form.\nThen add a title."
    assert check_owner_text(sentence, "planner_prose") == sentence
    task_id, run_id = _running_card(board)
    store = fired_hooks.store = _store_file(board)
    before = _observed_state(store, task_id)

    with pytest.raises(ValueError, match="choice 2 must be"):
        _declare(board, task_id, run_id, "question", QUESTION, _with_choice(sentence), "optional")

    assert _observed_state(store, task_id) == before
    assert before["status"] == "running" and before["declarations"] == 0
    assert board.in_transaction is False
    assert fired_hooks.fired == []
    assert oq.current_questions(board, [task_id]) == {}


def test_a_choice_of_two_short_sentences_on_one_line_is_stored_byte_for_byte(board):
    """S2: the platform does not count the sentences of a choice, so two short
    sentences on one line are stored exactly as given, and the card waits."""
    sentence = "Use the short form. Then add a title."
    assert check_owner_text(sentence, "planner_prose") == sentence
    task_id, run_id = _running_card(board)

    _declare(board, task_id, run_id, "question", QUESTION, _with_choice(sentence), "optional")

    (payload,) = _declared_payloads(board, task_id)
    assert payload["choices"] == _with_choice(sentence)
    assert payload["choices"][1]["sentence"].encode("utf-8") == sentence.encode("utf-8")
    assert kb.get_task(board, task_id).status == "blocked"
    assert oq.current_questions(board, [task_id]) == {
        task_id: (_blocked_event_ids(board, task_id)[-1], payload),
    }


# Choices of marks alone, with no letter and no digit (S2).
MARKS_ONLY_CHOICES = {
    "a question mark alone": "?",
    "three points alone": "...",
    "two marks alone": "!?",
    "an ellipsis alone": "…",
}


@pytest.mark.parametrize("case", sorted(MARKS_ONLY_CHOICES))
def test_a_choice_of_marks_only_is_refused_with_nothing_written(board, fired_hooks, case):
    """S2: a choice that holds no letter and no digit is refused with a plain
    error and nothing is written, though the owner text policy lets it through
    unchanged."""
    sentence = MARKS_ONLY_CHOICES[case]
    assert check_owner_text(sentence, "planner_prose") == sentence
    task_id, run_id = _running_card(board)
    store = fired_hooks.store = _store_file(board)
    before = _observed_state(store, task_id)

    with pytest.raises(ValueError, match="choice 2 must be"):
        _declare(board, task_id, run_id, "question", QUESTION, _with_choice(sentence), "optional")

    assert _observed_state(store, task_id) == before
    assert before["status"] == "running" and before["declarations"] == 0
    assert board.in_transaction is False
    assert fired_hooks.fired == []
    assert oq.current_questions(board, [task_id]) == {}


def test_a_choice_of_digits_and_no_letter_is_stored_unchanged(board):
    """S2: a choice is marks alone only when it holds no letter and no digit,
    so a choice of digits with no letter is stored as given."""
    sentence = "10:30"
    assert check_owner_text(sentence, "planner_prose") == sentence
    assert not any(char.isalpha() for char in sentence)
    task_id, run_id = _running_card(board)

    _declare(board, task_id, run_id, "question", QUESTION, _with_choice(sentence), "optional")

    (payload,) = _declared_payloads(board, task_id)
    assert payload["choices"] == _with_choice(sentence)


# The other limits S1 and S2 set, and the stops only the reader serves (S4, S5).
REFUSED_SHAPES = {
    "a path in a choice": lambda task_id: (
        "question", QUESTION, _with_choice("Copy the file at /root/site/form.html first."), "optional",
    ),
    "a card id in a choice": lambda task_id: (
        "question", QUESTION, _with_choice(f"Wait for {task_id} to finish."), "optional",
    ),
    "an empty question": lambda task_id: ("question", "", _choices(2), "optional"),
    "a blank question": lambda task_id: ("question", "   ", _choices(2), "optional"),
    "a question of marks alone": lambda task_id: ("question", "?", _choices(2), "optional"),
    "a question that is not text": lambda task_id: ("question", None, _choices(2), "optional"),
    "a choice of 161 code points": lambda task_id: (
        "question", QUESTION, _with_choice(_sentence_of(161)), "optional",
    ),
    "an empty choice": lambda task_id: ("question", QUESTION, _with_choice(""), "optional"),
    "a choice over two lines": lambda task_id: (
        "question", QUESTION, _with_choice("Build the long form\nwith every field."), "optional",
    ),
    "a gap in the choice numbers": lambda task_id: (
        "question", QUESTION,
        [{"n": 1, "sentence": SENTENCES[0]}, {"n": 3, "sentence": SENTENCES[1]}], "optional",
    ),
    "a choice numbered with text": lambda task_id: (
        "question", QUESTION, [{"n": "1", "sentence": SENTENCES[0]}], "optional",
    ),
    "a choice with an unknown field": lambda task_id: (
        "question", QUESTION, [{"n": 1, "sentence": SENTENCES[0], "url": "https://example.com"}],
        "optional",
    ),
    "a choice that is only a sentence": lambda task_id: ("question", QUESTION, [SENTENCES[0]], "optional"),
    "choices that are not a list": lambda task_id: ("question", QUESTION, SENTENCES[0], "optional"),
    "no choices given": lambda task_id: ("question", QUESTION, None, "required"),
    "an unknown words value": lambda task_id: ("question", QUESTION, _choices(2), "maybe"),
    "no words value": lambda task_id: ("question", QUESTION, _choices(2), None),
    "a plain stop, which only the reader serves": lambda task_id: (
        "plain", QUESTION, [], "required",
    ),
    "a brief stop, which only the reader serves": lambda task_id: (
        "stopped_briefly", QUESTION, [{"n": 1, "sentence": "Continue the work."}], "optional",
    ),
    "an unknown stop": lambda task_id: ("design", QUESTION, _choices(2), "optional"),
    "a review limit summary that fails the owner text policy": lambda task_id: (
        "review_limit", "The reviewer found a fault in /srv/site/form.py twice.", [], "optional",
    ),
    "a review limit summary of 501 code points": lambda task_id: (
        "review_limit", _question_of(501), [], "optional",
    ),
}


@pytest.mark.parametrize("case", sorted(REFUSED_SHAPES))
def test_every_other_refused_declaration_writes_nothing(board, fired_hooks, case):
    """S1, S2 (and S4, S5 stops are served only): refused with a plain error, nothing written."""
    task_id, run_id = _running_card(board)
    stop, question, choices, words = REFUSED_SHAPES[case](task_id)
    store = fired_hooks.store = _store_file(board)
    before = _observed_state(store, task_id)

    with pytest.raises(ValueError):
        _declare(board, task_id, run_id, stop, question, choices, words)

    assert _observed_state(store, task_id) == before
    assert before["status"] == "running" and before["declarations"] == 0
    assert board.in_transaction is False
    assert fired_hooks.fired == []


# ---------------------------------------------------------------------------
# Card P1 test (c): a review limit stop has the platform's two choices.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "worker_choices",
    [
        [],
        _choices(3),
        _choices(5),
        [{"n": 1, "sentence": "Copy the file at /root/site/form.html first."}],
        None,
    ],
    ids=["none", "three", "five", "a refused one", "not a list"],
)
@pytest.mark.parametrize("worker_words", ["optional", "required"])
def test_card_p1_c_a_review_limit_stop_ignores_worker_choices_and_stores_the_two_fixed_sentences(
    board, worker_choices, worker_words,
):
    """Card P1 test (c), S3: the worker's choices are ignored; the event holds the
    two fixed sentences and optional words, and the summary is the question."""
    task_id, run_id = _running_card(board)

    _declare(board, task_id, run_id, "review_limit", REVIEW_SUMMARY, worker_choices, worker_words)

    assert _declared_payloads(board, task_id) == [{
        "object": "hermes.owner_workspace.owner_question",
        "schema_version": 1,
        "stop": "review_limit",
        "question": REVIEW_SUMMARY,
        "choices": REVIEW_LIMIT_CHOICES,
        "words": "optional",
    }]
    (blocked,) = [e for e in kb.list_events(board, task_id) if e.kind == "blocked"]
    assert blocked.payload["reason"] == REVIEW_SUMMARY
    assert blocked.payload["kind"] == "needs_input"


# ---------------------------------------------------------------------------
# Card P1 test (d): a question is current only while its own hold lasts.
# ---------------------------------------------------------------------------


def test_card_p1_d_a_resumed_and_reblocked_card_has_no_current_question_until_it_declares_again(
    board,
):
    """Card P1 test (d), the ``_waiting_declarations`` rule and S6: a resume ends
    the question for good, a later plain stop does not bring it back, and the
    card may declare again, unlike design options."""
    task_id, run_id = _running_card(board)
    _declare(board, task_id, run_id, "question", QUESTION, _choices(2), "optional")
    (first,) = _declared_payloads(board, task_id)
    first_hold = _blocked_event_ids(board, task_id)[-1]
    assert oq.current_questions(board, [task_id]) == {task_id: (first_hold, first)}

    # An event that leaves the card's status as it is leaves the question too.
    kb.add_comment(board, task_id, "builder", "The card waits for the owner.")
    assert oq.current_questions(board, [task_id]) == {task_id: (first_hold, first)}

    run_id = _resumed_and_claimed(board, task_id)
    assert oq.current_questions(board, [task_id]) == {}

    assert kb.block_task(
        board, task_id, reason=PLAIN_STOP, kind="needs_input", expected_run_id=run_id,
    ) is True
    assert kb.task_owner_waits(board, [task_id])[task_id]["kind"] == "needs_input"
    assert oq.current_questions(board, [task_id]) == {}

    run_id = _resumed_and_claimed(board, task_id)
    _declare(board, task_id, run_id, "question", "Which page should Raphael build next?", [], "required")

    assert _declared_payloads(board, task_id) == [first, {
        "object": "hermes.owner_workspace.owner_question",
        "schema_version": 1,
        "stop": "question",
        "question": "Which page should Raphael build next?",
        "choices": [],
        "words": "required",
    }]
    second_hold = _blocked_event_ids(board, task_id)[-1]
    assert second_hold > first_hold
    assert oq.current_questions(board, [task_id]) == {
        task_id: (second_hold, _declared_payloads(board, task_id)[-1]),
    }


def test_a_held_card_cannot_declare_again_until_it_is_resumed(board, fired_hooks):
    """Card P1: the hold refuses a card that is not running, so a second
    declaration, even the same one, is refused while the first one waits."""
    task_id, run_id = _running_card(board)
    store = fired_hooks.store = _store_file(board)
    _declare(board, task_id, run_id, "question", QUESTION, _choices(2), "optional")
    first = _observed_state(store, task_id)
    current = oq.current_questions(board, [task_id])

    with pytest.raises(ValueError):
        _declare(board, task_id, run_id, "question", "Which page should Raphael build next?", [], "required")
    with pytest.raises(ValueError):
        _declare(board, task_id, run_id, "question", QUESTION, _choices(2), "optional")

    assert _observed_state(store, task_id) == first
    assert oq.current_questions(board, [task_id]) == current
    assert len(fired_hooks.fired) == 1


def test_current_questions_reads_many_cards_at_once_and_only_current_questions(board):
    """Card P1 ``current_questions``: only a card held now by the hold its own
    declaration wrote is listed, with that ``blocked`` event's id (S6)."""
    asked, asked_run = _running_card(board, "sign up page")
    _declare(board, asked, asked_run, "question", QUESTION, _choices(2), "optional")
    reviewed, reviewed_run = _running_card(board, "sign up review")
    _declare(board, reviewed, reviewed_run, "review_limit", REVIEW_SUMMARY, [], "optional")
    plain, plain_run = _running_card(board, "price page")
    assert kb.block_task(
        board, plain, reason=PLAIN_STOP, kind="needs_input", expected_run_id=plain_run,
    ) is True
    running, _ = _running_card(board, "help page")
    resumed, resumed_run = _running_card(board, "about page")
    _declare(board, resumed, resumed_run, "question", QUESTION, _choices(3), "optional")
    assert kb.unblock_task(board, resumed) is True

    current = oq.current_questions(
        board, [asked, reviewed, plain, running, resumed, "t_00000000"],
    )

    assert current == {
        asked: (_blocked_event_ids(board, asked)[-1], _declared_payloads(board, asked)[-1]),
        reviewed: (
            _blocked_event_ids(board, reviewed)[-1], _declared_payloads(board, reviewed)[-1],
        ),
    }
    assert oq.current_questions(board, []) == {}


def test_current_questions_reads_the_held_cards_and_their_events_in_one_snapshot(
    board, monkeypatch,
):
    """Card P1 ``current_questions``: the wait check and the event lookup read
    one snapshot. Between the two, A is resumed, and B is resumed, claimed
    again and declares a question; the read still returns the one state it
    began in. It joins a transaction the caller holds and leaves it open, and
    it ends the one it opened itself.

    The test puts its board in WAL mode first: the interleaving needs a writer
    that can commit while the reader holds its snapshot, which only WAL allows.
    In rollback-journal mode the reader's open read transaction blocks that
    commit, so the read is consistent by locking."""
    # The writer must be able to commit while the reader holds its snapshot.
    assert board.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
    store = _store_file(board)
    a, a_run = _running_card(board, "sign up page")
    _declare(board, a, a_run, "question", QUESTION, _choices(2), "optional")
    b, b_run = _running_card(board, "price page")
    assert kb.block_task(
        board, b, reason=PLAIN_STOP, kind="needs_input", expected_run_id=b_run,
    ) is True
    only_a = {a: (_blocked_event_ids(board, a)[-1], _declared_payloads(board, a)[-1])}
    # A read-only connection to the board, opened as the owner pages open one.
    reader = sqlite3.connect(Path(store).as_uri() + "?mode=ro", uri=True)
    reader.row_factory = sqlite3.Row
    reader.execute("PRAGMA query_only = ON")
    try:
        reader.execute("BEGIN")
        assert oq.current_questions(reader, [a, b]) == only_a
        assert reader.in_transaction is True
        reader.execute("ROLLBACK")
        with kb.write_txn(board):
            assert oq.current_questions(board, [a, b]) == only_a
            assert board.in_transaction is True
        assert oq.current_questions(reader, [a, b]) == only_a
        assert reader.in_transaction is False

        real_task_owner_waits = kb.task_owner_waits
        b_runs = []

        def wait_check_then_lifecycle(conn, task_ids):
            waits = real_task_owner_waits(conn, task_ids)
            if conn is reader and not b_runs:
                assert kb.unblock_task(board, a) is True
                b_runs.append(_resumed_and_claimed(board, b))
                _declare(
                    board, b, b_runs[0], "question",
                    "Which price page should Raphael build first?", _choices(3), "optional",
                )
            return waits

        monkeypatch.setattr(kb, "task_owner_waits", wait_check_then_lifecycle)
        assert oq.current_questions(reader, [a, b]) == only_a
        assert b_runs and reader.in_transaction is False
        assert oq.current_questions(reader, [a, b]) == {
            b: (_blocked_event_ids(board, b)[-1], _declared_payloads(board, b)[-1]),
        }
        assert _declared_payloads(board, b)[-1] != only_a[a][1]
    finally:
        reader.close()


# ---------------------------------------------------------------------------
# Card P1 test (e): only the worker's current run may declare.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("stale", ["a later run id", "an earlier run of the card"])
def test_card_p1_e_a_run_that_is_no_longer_current_writes_nothing(board, fired_hooks, stale):
    """Card P1 test (e): the hold compares the card's current run, so a run that
    is no longer current is refused and nothing is written."""
    task_id, run_id = _running_card(board)
    store = fired_hooks.store = _store_file(board)
    if stale == "a later run id":
        stale_run = run_id + 1
    else:
        stale_run = run_id
        assert kb.block_task(
            board, task_id, reason=PLAIN_STOP, kind="needs_input", expected_run_id=run_id,
        ) is True
        assert _resumed_and_claimed(board, task_id) != stale_run
    before = _observed_state(store, task_id)
    fired_before = list(fired_hooks.fired)

    with pytest.raises(ValueError):
        _declare(board, task_id, stale_run, "question", QUESTION, _choices(2), "optional")

    assert _observed_state(store, task_id) == before
    assert before["status"] == "running" and before["open_runs"] == 1
    assert before["declarations"] == 0
    assert board.in_transaction is False
    assert fired_hooks.fired == fired_before
    assert oq.current_questions(board, [task_id]) == {}


def _card_and_runs(store_file: str, task_id: str) -> tuple[list, list]:
    """The card's row and every run of it, as a second, read-only connection sees them."""
    observer = sqlite3.connect(Path(store_file).as_uri() + "?mode=ro", uri=True)
    try:
        return (
            observer.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchall(),
            observer.execute(
                "SELECT * FROM task_runs WHERE task_id = ? ORDER BY id", (task_id,),
            ).fetchall(),
        )
    finally:
        observer.close()


def test_no_run_id_on_a_card_a_newer_run_claimed_writes_nothing(board, fired_hooks):
    """Card P1: a declaration must name the worker's run. Without a run id it
    is refused before anything is written, so the newer run of a card that was
    resumed and claimed again stays its current run, and stays open."""
    task_id, first_run = _running_card(board)
    assert kb.block_task(
        board, task_id, reason=PLAIN_STOP, kind="needs_input", expected_run_id=first_run,
    ) is True
    newer_run = _resumed_and_claimed(board, task_id)
    store = fired_hooks.store = _store_file(board)
    before, rows = _observed_state(store, task_id), _card_and_runs(store, task_id)
    fired_before = list(fired_hooks.fired)

    with pytest.raises(ValueError, match="run id is required"):
        _declare(board, task_id, None, "question", QUESTION, _choices(2), "optional")

    assert _card_and_runs(store, task_id) == rows
    assert _observed_state(store, task_id) == before
    assert _observe(store, "SELECT current_run_id FROM tasks WHERE id = ?", task_id) == newer_run
    assert _observe(store, "SELECT ended_at FROM task_runs WHERE id = ?", newer_run) is None
    assert before["status"] == "running" and before["open_runs"] == 1
    assert before["declarations"] == 0 and len(_blocked_event_ids(board, task_id)) == 1
    assert board.in_transaction is False
    assert fired_hooks.fired == fired_before
    assert oq.current_questions(board, [task_id]) == {}


@pytest.mark.parametrize("run", ["no run id", "the run id of another card"])
def test_a_ready_card_no_worker_claimed_cannot_declare(board, fired_hooks, run):
    """Card P1: a ready card has no current run, so no run may hold it. Without
    a run id the call is refused; with one, the hold's current run compare
    refuses it and the event is rolled back. Nothing is written."""
    _, other_run = _running_card(board, "price page")
    task_id = kb.create_task(board, title="sign up page", assignee="builder")
    store = fired_hooks.store = _store_file(board)
    before, rows = _observed_state(store, task_id), _card_and_runs(store, task_id)

    with pytest.raises(ValueError):
        _declare(
            board, task_id, None if run == "no run id" else other_run,
            "question", QUESTION, _choices(2), "optional",
        )

    assert _card_and_runs(store, task_id) == rows
    assert _observed_state(store, task_id) == before
    assert before["status"] == "ready" and before["open_runs"] == 0
    assert _observe(store, "SELECT current_run_id FROM tasks WHERE id = ?", task_id) is None
    assert before["declarations"] == 0 and _blocked_event_ids(board, task_id) == []
    assert board.in_transaction is False
    assert fired_hooks.fired == []
    assert oq.current_questions(board, [task_id]) == {}


@pytest.mark.parametrize(
    "run_id", [True, False, 0, -1, "1", 1.0], ids=["True", "False", "0", "-1", "'1'", "1.0"],
)
def test_a_run_id_that_is_not_a_whole_number_of_at_least_1_writes_nothing(
    board, fired_hooks, run_id,
):
    """Card P1: the run id is a whole number of at least 1. True, "1" and 1.0
    would name run 1 in SQL, and False, 0 and -1 no run; each is refused
    before anything is written."""
    task_id, current_run = _running_card(board)
    assert current_run == 1
    store = fired_hooks.store = _store_file(board)
    before, rows = _observed_state(store, task_id), _card_and_runs(store, task_id)

    with pytest.raises(ValueError, match="run id is required"):
        _declare(board, task_id, run_id, "question", QUESTION, _choices(2), "optional")

    assert _card_and_runs(store, task_id) == rows
    assert _observed_state(store, task_id) == before
    assert before["status"] == "running" and before["open_runs"] == 1
    assert before["declarations"] == 0
    assert board.in_transaction is False
    assert fired_hooks.fired == []
    assert oq.current_questions(board, [task_id]) == {}


# ---------------------------------------------------------------------------
# Card F2: the stop test_file asks the owner to add one test file to the card.
# The platform checks the path once, with the check of card F1, and records
# the path, the blob and the base as data of the declaration, never as text.
# ---------------------------------------------------------------------------

TEST_FILE = "tests/hermes_cli/test_sign_up_form.py"
MULTIBYTE_FILE = "tests/hermes_cli/test_café_日本語.py"
FILE_QUESTION = (
    "Raphael wants to add the check of the sign up form to this work, "
    "because the form cannot be shown without it. May it?"
)
FILE_CHOICES = [{"n": 1, "sentence": "Add this one check to this work."}]
FILE_KEYS = [
    "object", "schema_version", "stop", "question", "choices", "words", "path", "blob", "base",
]
REVIEW_RUN_SENTENCE = (
    "This work is in a review, so no check can be added to it and the work needs a replacement as before."
)
NEEDS_A_PATH = "the stop test_file needs the path of one test file"
BASE_COMMIT = "c0ffee" + "0" * 34
BLOB_ID = "ab" * 20
AT_BASE = ("100644", BLOB_ID)
FILE_COLUMNS = {
    "owned": ("hermes_cli/sign_up_form.py",),
    "project": "site",
    "base": BASE_COMMIT,
    "workspace": "/work/tree",
}


def _set_columns(conn, task_id, *, owned, project, base, workspace) -> None:
    """The columns the check of an added test file reads: the card's scope (a list,
    or None for the whole project), its project, its base commit and its checkout."""
    with kb.write_txn(conn):
        conn.execute(
            "UPDATE tasks SET owned_paths = ?, project_id = ?, base_commit = ?, workspace_path = ?"
            " WHERE id = ?",
            (None if owned is None else json.dumps(list(owned)), project, base, workspace, task_id),
        )


def _file_card(conn, **columns) -> tuple[str, int]:
    """(card, run) of a builder's card that a worker claimed and works on."""
    task_id = kb.create_task(
        conn, title="sign up form", assignee="builder",
        workspace_kind="worktree", workspace_path="/work/tree",
        owned_paths=["hermes_cli/sign_up_form.py"],
    )
    claimed = kb.claim_task(conn, task_id)
    assert claimed is not None and claimed.status == "running"
    _set_columns(conn, task_id, **{**FILE_COLUMNS, **columns})
    return task_id, claimed.current_run_id


def _review_lane_card(conn, **columns) -> tuple[str, int]:
    """(card, run) of a card that a reviewer claimed from the review lane, with the
    columns of :func:`_file_card`, so that only the lane stands in the way."""
    task_id = kb.create_task(conn, title="sign up form", assignee="builder")
    first = kb.claim_task(conn, task_id)
    assert first is not None
    kb.request_review(conn, task_id, summary="ready", expected_run_id=first.current_run_id)
    claimed = kb.claim_review_task(conn, task_id)
    assert claimed is not None and claimed.status == "running"
    assert kb.run_claimed_from_review(conn, task_id, claimed.current_run_id) is True
    _set_columns(conn, task_id, **{**FILE_COLUMNS, **columns})
    return task_id, claimed.current_run_id


def _git_reads(monkeypatch, conn=None, entry=AT_BASE):
    """Stand in for git's read of the base: every call (what it was asked, and whether
    *conn* was inside a transaction) and the entry it answers, or the error it raises.
    ``during`` runs inside each call."""
    seen = SimpleNamespace(calls=[], in_transaction=[], entry=entry, during=None)

    def read(worktree, base_commit, path):
        seen.calls.append((worktree, base_commit, path))
        if conn is not None:
            seen.in_transaction.append(conn.in_transaction)
        if seen.during is not None:
            seen.during()
        if isinstance(seen.entry, BaseException):
            raise seen.entry
        return seen.entry

    monkeypatch.setattr(atf, "_git_read_base_entry", read)
    return seen


def _declare_file(
    conn, task_id, run_id, path=TEST_FILE, question=FILE_QUESTION, choices=None, words=None,
):
    return oq.declare_owner_question(
        conn, task_id, "test_file", question, choices, words,
        path=path, board=kb.DEFAULT_BOARD, expected_run_id=run_id,
    )


def _whole_store(store_file: str) -> dict:
    """Every row of every table of the board, as a second, read-only connection sees it."""
    observer = sqlite3.connect(Path(store_file).as_uri() + "?mode=ro", uri=True)
    try:
        tables = [
            name for (name,) in observer.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
            )
        ]
        return {table: observer.execute(f'SELECT * FROM "{table}"').fetchall() for table in tables}
    finally:
        observer.close()


def _cells_holding(store_file: str, text: str) -> list[tuple[str, str]]:
    """(table, column) of every cell of the board that holds *text*, as it was
    typed or as JSON writes it, read by a second, read-only connection."""
    wanted = {text, json.dumps(text)[1:-1]}
    observer = sqlite3.connect(Path(store_file).as_uri() + "?mode=ro", uri=True)
    try:
        tables = [
            name for (name,) in observer.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
            )
        ]
        found = []
        for table in tables:
            cursor = observer.execute(f'SELECT * FROM "{table}"')
            columns = [column[0] for column in cursor.description]
            for row in cursor:
                for column, value in zip(columns, row):
                    if isinstance(value, bytes):
                        value = value.decode("utf-8", "replace")
                    if isinstance(value, str) and any(piece in value for piece in wanted):
                        found.append((table, column))
        return found
    finally:
        observer.close()


def test_card_f2_the_fixed_choice_and_the_review_run_sentence_pass_the_owner_text_policy_unchanged(
    board, monkeypatch,
):
    """Card F2, points 10 and 12: the sentence of the one fixed choice and the sentence
    of ``review_run``, as the platform gives them, are plain owner text already."""
    _git_reads(monkeypatch)
    task_id, run_id = _file_card(board)
    _declare_file(board, task_id, run_id)
    (choice,) = _declared_payloads(board, task_id)[0]["choices"]
    assert choice == FILE_CHOICES[0]
    assert check_owner_text(choice["sentence"], "planner_prose") == choice["sentence"]

    review_id, review_run = _review_lane_card(board)
    with pytest.raises(ValueError) as refused:
        _declare_file(board, review_id, review_run)
    code, separator, sentence = str(refused.value).partition(": ")
    assert (code, separator, sentence) == ("review_run", ": ", REVIEW_RUN_SENTENCE)
    assert check_owner_text(sentence, "planner_prose") == sentence


def test_card_f2_an_accepted_test_file_stop_holds_the_card_and_records_the_path_the_blob_and_the_base(
    board, monkeypatch, fired_hooks,
):
    """Card F2, points 10, 11 and 13: the check of the path runs before the write
    transaction; then one event of nine keys, in the order of the facts, and the
    hold are written; the question is the reason; the card waits for the owner."""
    task_id, run_id = _file_card(board)
    store = fired_hooks.store = _store_file(board)
    git = _git_reads(monkeypatch, conn=board)
    asked = []
    real_lane_read = kb.run_claimed_from_review

    def lane_read(conn, asked_task_id, asked_run_id):
        asked.append((asked_task_id, asked_run_id))
        return real_lane_read(conn, asked_task_id, asked_run_id)

    monkeypatch.setattr(kb, "run_claimed_from_review", lane_read)
    before = _observed_state(store, task_id)

    _declare_file(board, task_id, run_id)

    assert asked == [(task_id, run_id)]
    assert git.calls == [("/work/tree", BASE_COMMIT, TEST_FILE)]
    assert git.in_transaction == [False]
    stored = json.loads(_observe(
        store, "SELECT payload FROM task_events WHERE task_id = ? AND kind = ?",
        task_id, oq.DECLARED_EVENT,
    ))
    assert list(stored) == FILE_KEYS
    assert stored == {
        "object": "hermes.owner_workspace.owner_question",
        "schema_version": 1,
        "stop": "test_file",
        "question": FILE_QUESTION,
        "choices": FILE_CHOICES,
        "words": "optional",
        "path": TEST_FILE,
        "blob": BLOB_ID,
        "base": BASE_COMMIT,
    }
    assert _observed_state(store, task_id) == {
        **before,
        "status": "blocked",
        "block_kind": "needs_input",
        "declarations": 1,
        "events": before["events"] + 2,  # the declaration and the hold's "blocked"
        "open_runs": 0,
    }
    (blocked,) = [e for e in kb.list_events(board, task_id) if e.kind == "blocked"]
    assert blocked.payload["reason"] == FILE_QUESTION
    assert blocked.payload["kind"] == "needs_input"
    assert _observe(store, "SELECT outcome FROM task_runs WHERE id = ?", run_id) == "blocked"
    ((fields, status_seen),) = fired_hooks.fired
    assert status_seen == "blocked"
    assert fields["task_id"] == task_id and fields["run_id"] == run_id
    assert fields["reason"] == FILE_QUESTION
    current = oq.current_questions(board, [task_id])
    assert current == {task_id: (blocked.id, stored)}
    assert list(current[task_id][1]) == FILE_KEYS

    # The question ends with the hold, as for each stop.
    _resumed_and_claimed(board, task_id)
    assert oq.current_questions(board, [task_id]) == {}


def test_card_f2_the_path_the_blob_and_the_base_are_data_of_the_declaration_and_in_no_text(
    board, monkeypatch,
):
    """Card F2, point 13: no reason, question, event of the hold or comment of the
    board holds the path or the blob; the base is also the card's own column."""
    task_id, run_id = _file_card(board)
    store = _store_file(board)
    _git_reads(monkeypatch)
    comments_before = _observe(store, "SELECT COUNT(*) FROM task_comments")

    _declare_file(board, task_id, run_id)

    assert _cells_holding(store, TEST_FILE) == [("task_events", "payload")]
    assert _cells_holding(store, BLOB_ID) == [("task_events", "payload")]
    assert sorted(_cells_holding(store, BASE_COMMIT)) == [
        ("task_events", "payload"), ("tasks", "base_commit"),
    ]
    assert _observe(store, "SELECT COUNT(*) FROM task_comments") == comments_before
    (blocked,) = [e for e in kb.list_events(board, task_id) if e.kind == "blocked"]
    assert TEST_FILE not in json.dumps(blocked.payload)
    assert TEST_FILE not in _declared_payloads(board, task_id)[0]["question"]


def test_card_f2_a_multibyte_path_is_recorded_as_it_was_given_and_is_in_no_text(
    board, monkeypatch,
):
    """Card F2, point 13, multibyte text: the path is handed to the check and
    recorded code point for code point, wherever JSON writes it."""
    task_id, run_id = _file_card(board)
    store = _store_file(board)
    git = _git_reads(monkeypatch)

    _declare_file(board, task_id, run_id, path=MULTIBYTE_FILE)

    assert git.calls == [("/work/tree", BASE_COMMIT, MULTIBYTE_FILE)]
    (payload,) = _declared_payloads(board, task_id)
    assert payload["path"] == MULTIBYTE_FILE and list(payload) == FILE_KEYS
    assert _cells_holding(store, MULTIBYTE_FILE) == [("task_events", "payload")]


def _after_a_first_addition(conn, task_id) -> None:
    with kb.write_txn(conn):
        kb._append_event(conn, task_id, "owned_path_added", {"path": "tests/hermes_cli/test_other.py"})


def _beside_a_card_of_the_whole_project(conn, task_id) -> None:
    other = kb.create_task(conn, title="whole project", assignee="builder")
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET project_id = ? WHERE id = ?", ("site", other))


# case -> (columns of the card, set-up of the card, path, what git reads at the base, code).
# ``unknown_card`` cannot come up here: a card that is not there has no run to name.
REFUSED_FILES = {
    "no write scope": ({"owned": ()}, None, TEST_FILE, AT_BASE, "no_write_scope"),
    "the whole project as no scope": ({"owned": None}, None, TEST_FILE, AT_BASE, "whole_repository"),
    "the whole project as a dot": ({"owned": (".",)}, None, TEST_FILE, AT_BASE, "whole_repository"),
    "a path with a dot in front": ({}, None, "./" + TEST_FILE, AT_BASE, "not_canonical"),
    "a path with a double slash": (
        {}, None, "tests//hermes_cli/test_sign_up_form.py", AT_BASE, "not_canonical",
    ),
    "an absolute path": ({}, None, "/" + TEST_FILE, AT_BASE, "not_canonical"),
    "a path that climbs": (
        {}, None, "tests/../tests/hermes_cli/test_sign_up_form.py", AT_BASE, "not_canonical",
    ),
    "an empty path": ({}, None, "", AT_BASE, "not_canonical"),
    "a blank path": ({}, None, "   ", AT_BASE, "not_canonical"),
    "a path with a NUL": (
        {}, None, "tests/hermes_cli/test_sign\x00_up_form.py", AT_BASE, "not_canonical",
    ),
    "a path with a line break": ({}, None, TEST_FILE + "\n", AT_BASE, "not_canonical"),
    "a source file": ({}, None, "hermes_cli/sign_up_form_helper.py", AT_BASE, "not_test_file"),
    "a helper of the tests": ({}, None, "tests/hermes_cli/conftest.py", AT_BASE, "not_test_file"),
    "a test file out of the tests folder": (
        {}, None, "hermes_cli/test_sign_up_form.py", AT_BASE, "not_test_file",
    ),
    "a file the card owns": (
        {"owned": ("hermes_cli/sign_up_form.py", TEST_FILE)}, None, TEST_FILE, AT_BASE,
        "already_owned",
    ),
    "a file in a folder the card owns": (
        {"owned": ("hermes_cli/sign_up_form.py", "tests/hermes_cli")}, None, TEST_FILE, AT_BASE,
        "already_owned",
    ),
    "a card that had one file added": (
        {}, _after_a_first_addition, TEST_FILE, AT_BASE, "second_addition",
    ),
    "a file another open card of the project covers": (
        {}, _beside_a_card_of_the_whole_project, TEST_FILE, AT_BASE, "held_by_open_card",
    ),
    "a file git does not list at the base": ({}, None, TEST_FILE, None, "not_at_base"),
    "a file that git lists as a link": (
        {}, None, TEST_FILE, ("120000", BLOB_ID), "not_at_base",
    ),
    "a file that git lists as executable": (
        {}, None, TEST_FILE, ("100755", BLOB_ID), "not_at_base",
    ),
    "a card with no base commit": ({"base": None}, None, TEST_FILE, AT_BASE, "not_at_base"),
    "a card with no checkout": ({"workspace": None}, None, TEST_FILE, AT_BASE, "not_at_base"),
}


@pytest.mark.parametrize("case", sorted(REFUSED_FILES))
def test_card_f2_a_path_the_closed_list_refuses_gives_its_code_and_sentence_and_writes_nothing(
    board, monkeypatch, fired_hooks, case,
):
    """Card F2, points 11 d and 12: the message is exactly ``"<code>: <sentence>"``
    and nothing is written, not an event, not a hold, not a row of any table."""
    columns, set_up, path, entry, code = REFUSED_FILES[case]
    task_id, run_id = _file_card(board, **columns)
    if set_up is not None:
        set_up(board, task_id)
    store = fired_hooks.store = _store_file(board)
    _git_reads(monkeypatch, entry=entry)
    before = _whole_store(store)

    with pytest.raises(ValueError) as refused:
        _declare_file(board, task_id, run_id, path=path)

    assert str(refused.value) == f"{code}: {atf.SENTENCES[code]}"
    assert _whole_store(store) == before
    assert _observed_state(store, task_id)["status"] == "running"
    assert _observed_state(store, task_id)["declarations"] == 0
    assert board.in_transaction is False
    assert fired_hooks.fired == []
    assert oq.current_questions(board, [task_id]) == {}


def test_card_f2_a_run_claimed_from_the_review_lane_gets_review_run_and_nothing_is_written(
    board, monkeypatch, fired_hooks,
):
    """Card F2, points 11 c and 12: a reviewer's run may not ask for a file, though
    the check of the path would pass on this card; the lane comes before the check."""
    task_id, run_id = _review_lane_card(board)
    store = fired_hooks.store = _store_file(board)
    git = _git_reads(monkeypatch)
    assert atf.check_added_test_file(board, task_id, TEST_FILE) == atf.AddedTestFileCheck(
        True, "ok", BLOB_ID,
    )
    git.calls.clear()
    before = _whole_store(store)

    with pytest.raises(ValueError) as refused:
        _declare_file(board, task_id, run_id)

    assert str(refused.value) == f"review_run: {REVIEW_RUN_SENTENCE}"
    assert git.calls == []
    assert _whole_store(store) == before
    assert _observed_state(store, task_id)["status"] == "running"
    assert board.in_transaction is False
    assert fired_hooks.fired == []
    assert oq.current_questions(board, [task_id]) == {}


RUN_ID_REQUIRED = (
    "the worker's run id is required: the whole number of at least 1 its dispatcher gave it"
)

# case -> (card, whether the run id is given, path, question, the message of the refusal).
ORDERED_REFUSALS = {
    "the run id before the path": ("lane", False, 5, FILE_QUESTION, RUN_ID_REQUIRED),
    "the path before the lane": ("lane", True, 5, FILE_QUESTION, NEEDS_A_PATH),
    "the lane before the check": (
        "lane", True, "hermes_cli/sign_up_form_helper.py", FILE_QUESTION,
        f"review_run: {REVIEW_RUN_SENTENCE}",
    ),
    "the path before the question": ("plain", True, 5, "", NEEDS_A_PATH),
    "the check before the question": (
        "plain", True, "hermes_cli/sign_up_form_helper.py", "",
        f"not_test_file: {atf.SENTENCES['not_test_file']}",
    ),
}


@pytest.mark.parametrize("case", sorted(ORDERED_REFUSALS))
def test_card_f2_the_steps_refuse_in_the_order_of_the_facts(
    board, monkeypatch, fired_hooks, case,
):
    """Card F2, point 11: the run id, the path, the lane, the check and then the
    question; the first step that fails gives its message and nothing is written."""
    kind, gives_run, path, question, message = ORDERED_REFUSALS[case]
    make = _review_lane_card if kind == "lane" else _file_card
    task_id, run_id = make(board)
    store = fired_hooks.store = _store_file(board)
    git = _git_reads(monkeypatch)
    before = _whole_store(store)

    with pytest.raises(ValueError) as refused:
        _declare_file(board, task_id, run_id if gives_run else None, path=path, question=question)

    assert str(refused.value) == message
    assert git.calls == []
    assert _whole_store(store) == before
    assert board.in_transaction is False
    assert fired_hooks.fired == []


@pytest.mark.parametrize(
    "path",
    [None, 5, 5.5, True, [TEST_FILE], (TEST_FILE,), TEST_FILE.encode(), {"path": TEST_FILE}],
    ids=["none", "an int", "a float", "a bool", "a list", "a tuple", "bytes", "a dict"],
)
def test_card_f2_a_path_that_is_not_a_string_is_refused_and_nothing_is_written(
    board, monkeypatch, fired_hooks, path,
):
    """Card F2, point 11 b: the path is a string, else the one plain message."""
    task_id, run_id = _file_card(board)
    store = fired_hooks.store = _store_file(board)
    git = _git_reads(monkeypatch)
    before = _whole_store(store)

    with pytest.raises(ValueError) as refused:
        _declare_file(board, task_id, run_id, path=path)

    assert str(refused.value) == NEEDS_A_PATH
    assert git.calls == []
    assert _whole_store(store) == before
    assert board.in_transaction is False
    assert fired_hooks.fired == []


def test_card_f2_a_declaration_without_the_path_keyword_gets_the_same_refusal(
    board, monkeypatch, fired_hooks,
):
    """Card F2, points 8 and 11 b: the keyword ``path`` defaults to None, so a
    call that leaves it out is a call with no path."""
    task_id, run_id = _file_card(board)
    store = fired_hooks.store = _store_file(board)
    git = _git_reads(monkeypatch)
    before = _whole_store(store)

    with pytest.raises(ValueError) as refused:
        oq.declare_owner_question(
            board, task_id, "test_file", FILE_QUESTION, None, None,
            board=kb.DEFAULT_BOARD, expected_run_id=run_id,
        )

    assert str(refused.value) == NEEDS_A_PATH
    assert git.calls == []
    assert _whole_store(store) == before
    assert fired_hooks.fired == []


OTHER_STOPS = {
    "question": (QUESTION, _choices(2), "optional"),
    "review_limit": (REVIEW_SUMMARY, [], "optional"),
}


@pytest.mark.parametrize("stop", sorted(OTHER_STOPS))
@pytest.mark.parametrize(
    "path", [TEST_FILE, MULTIBYTE_FILE, "", " ", 5, ["tests/test_a.py"], False],
    ids=["a path", "a multibyte path", "an empty path", "a blank path", "an int", "a list", "False"],
)
def test_card_f2_a_path_with_the_stop_question_or_review_limit_is_refused_and_nothing_is_written(
    board, fired_hooks, stop, path,
):
    """Card F2, point 9: a ``path`` that is not None, of any kind, is refused for
    the two old stops."""
    task_id, run_id = _running_card(board)
    store = fired_hooks.store = _store_file(board)
    question, choices, words = OTHER_STOPS[stop]
    before = _whole_store(store)

    with pytest.raises(ValueError) as refused:
        oq.declare_owner_question(
            board, task_id, stop, question, choices, words,
            path=path, board=kb.DEFAULT_BOARD, expected_run_id=run_id,
        )

    assert str(refused.value) == "the path is only for the stop test_file"
    assert _whole_store(store) == before
    assert board.in_transaction is False
    assert fired_hooks.fired == []
    assert oq.current_questions(board, [task_id]) == {}


@pytest.mark.parametrize("stop", sorted(OTHER_STOPS))
def test_card_f2_with_no_path_the_two_old_stops_write_what_they_wrote_before(board, stop):
    """Card F2, point 9: ``path=None`` is the default, and the payload of the two
    old stops has the six keys of before and no other."""
    task_id, run_id = _running_card(board)
    question, choices, words = OTHER_STOPS[stop]

    oq.declare_owner_question(
        board, task_id, stop, question, choices, words,
        path=None, board=kb.DEFAULT_BOARD, expected_run_id=run_id,
    )

    (payload,) = _declared_payloads(board, task_id)
    assert list(payload) == ["object", "schema_version", "stop", "question", "choices", "words"]
    assert payload["stop"] == stop and payload["question"] == question


@pytest.mark.parametrize(
    "stop",
    ["design", "plain", "stopped_briefly", "", "TEST_FILE", "test_file ", None, 5, ["test_file"]],
    ids=["design", "plain", "stopped_briefly", "empty", "upper case", "padded", "None", "an int", "a list"],
)
def test_card_f2_an_unknown_stop_is_refused_with_the_three_stops_named(board, fired_hooks, stop):
    """Card F2, point 7: the refusal names the three stops, and nothing is written."""
    task_id, run_id = _running_card(board)
    store = fired_hooks.store = _store_file(board)
    before = _whole_store(store)

    with pytest.raises(ValueError) as refused:
        _declare(board, task_id, run_id, stop, QUESTION, _choices(2), "optional")

    assert str(refused.value) == 'stop must be "question", "review_limit" or "test_file"'
    assert _whole_store(store) == before
    assert fired_hooks.fired == []


@pytest.mark.parametrize(
    "run", [None, True, False, 0, -1, "1", 1.0], ids=["None", "True", "False", "0", "-1", "'1'", "1.0"],
)
def test_card_f2_a_run_id_that_is_not_a_whole_number_of_at_least_1_is_refused_first(
    board, monkeypatch, fired_hooks, run,
):
    """Card F2, point 11 a: the check of the run id is the one of main and comes
    before the path, the lane, the check and the transaction."""
    task_id, current_run = _file_card(board)
    assert current_run == 1
    store = fired_hooks.store = _store_file(board)
    git = _git_reads(monkeypatch)
    before = _whole_store(store)

    with pytest.raises(ValueError, match="run id is required"):
        _declare_file(board, task_id, run)

    assert git.calls == []
    assert _whole_store(store) == before
    assert board.in_transaction is False
    assert fired_hooks.fired == []


# case -> the question of a test_file stop for the card with id task_id.
REFUSED_FILE_QUESTIONS = {
    "an empty question": lambda task_id: "",
    "a blank question": lambda task_id: "   ",
    "a question of marks alone": lambda task_id: "?",
    "a question that is not text": lambda task_id: None,
    "a question that is a number": lambda task_id: 5,
    "a question of 501 code points": lambda task_id: _question_of(501),
    "the path in the question": lambda task_id: f"May Raphael add {TEST_FILE} to this work?",
    "the bare file name in the question": lambda task_id: (
        "May Raphael add test_sign_up_form.py to this work?"
    ),
    "a web address in the question": lambda task_id: (
        "May Raphael add the check at https://example.com/form to this work?"
    ),
    "a card id in the question": lambda task_id: f"Should Raphael wait for {task_id} to finish first?",
    "a commit id in the question": lambda task_id: "May Raphael add the check of commit 0a1b2c3?",
    "the base in the question": lambda task_id: f"May Raphael add the check of commit {BASE_COMMIT}?",
    "the blob in the question": lambda task_id: f"May Raphael add the check of blob {BLOB_ID}?",
    "a NUL in the question": lambda task_id: "May Raphael add the check\x00 of the form to this work?",
}


@pytest.mark.parametrize("case", sorted(REFUSED_FILE_QUESTIONS))
def test_card_f2_a_question_refused_after_the_check_passed_leaves_no_event_and_no_hold(
    board, monkeypatch, fired_hooks, case,
):
    """Card F2, points 10 and 11 e: the question follows the rules of an ordinary
    question; the check of the path ran first and passed, so the refusal comes in the
    write transaction, which rolls back; no event, no hold."""
    task_id, run_id = _file_card(board)
    question = REFUSED_FILE_QUESTIONS[case](task_id)
    store = fired_hooks.store = _store_file(board)
    git = _git_reads(monkeypatch, conn=board)
    before = _whole_store(store)

    with pytest.raises(ValueError):
        _declare_file(board, task_id, run_id, question=question)

    assert git.calls == [("/work/tree", BASE_COMMIT, TEST_FILE)]
    assert git.in_transaction == [False]
    assert _whole_store(store) == before
    assert _observed_state(store, task_id)["status"] == "running"
    assert _observed_state(store, task_id)["declarations"] == 0
    assert board.in_transaction is False
    assert fired_hooks.fired == []
    assert oq.current_questions(board, [task_id]) == {}


def test_card_f2_a_question_of_500_code_points_of_multibyte_text_is_accepted(board, monkeypatch):
    """Card F2, point 10: the limit counts code points, as for an ordinary question."""
    task_id, run_id = _file_card(board)
    _git_reads(monkeypatch)
    question = _question_of(500)
    assert len(question) == 500 < len(question.encode("utf-8"))

    _declare_file(board, task_id, run_id, question=question)

    (payload,) = _declared_payloads(board, task_id)
    assert payload["question"] == question
    (blocked,) = [e for e in kb.list_events(board, task_id) if e.kind == "blocked"]
    assert blocked.payload["reason"] == question


@pytest.mark.parametrize(
    "worker_choices",
    [None, [], _choices(3), _choices(5), [{"n": 1, "sentence": "Copy /root/site/form.html first."}], "not a list"],
    ids=["none", "empty", "three", "five", "a refused one", "not a list"],
)
@pytest.mark.parametrize("worker_words", ["optional", "required", "maybe", None])
def test_card_f2_the_worker_s_choices_and_words_are_ignored_for_the_stop_test_file(
    board, monkeypatch, worker_choices, worker_words,
):
    """Card F2, point 10: the choice is the one fixed sentence and the words are
    optional, whatever the worker gave, as for ``review_limit``."""
    task_id, run_id = _file_card(board)
    _git_reads(monkeypatch)

    _declare_file(board, task_id, run_id, choices=worker_choices, words=worker_words)

    (payload,) = _declared_payloads(board, task_id)
    assert payload["choices"] == FILE_CHOICES
    assert payload["words"] == "optional"
    assert list(payload) == FILE_KEYS


# What git can print that the platform does not support: names of 64 characters
# (SHA-256 repositories), and anything that is not 40 lower-case hexadecimal.
UNSUPPORTED_IDS = {
    "a 64 character blob": ("blob", "ab" * 32),
    "an upper case blob": ("blob", "AB" * 20),
    "a short blob": ("blob", "abcdef"),
    "a blob that is not hexadecimal": ("blob", "g" * 40),
    "a 64 character base": ("base", "c0ffee" + "0" * 58),
    "an upper case base": ("base", "C0FFEE" + "0" * 34),
    "a base that is a branch name": ("base", "main"),
}


@pytest.mark.parametrize("case", sorted(UNSUPPORTED_IDS))
def test_card_f2_a_blob_or_a_base_that_is_not_40_lower_case_hexadecimal_is_refused(
    board, monkeypatch, fired_hooks, case,
):
    """Card F2, points 13, 14 and 28: a stop whose blob or base the owner's list would
    leave out is refused when it is declared, so that no card waits on a question
    that is never shown."""
    which, value = UNSUPPORTED_IDS[case]
    columns = {"base": value} if which == "base" else {}
    task_id, run_id = _file_card(board, **columns)
    store = fired_hooks.store = _store_file(board)
    _git_reads(monkeypatch, entry=("100644", value) if which == "blob" else AT_BASE)
    before = _whole_store(store)

    with pytest.raises(ValueError):
        _declare_file(board, task_id, run_id)

    assert _whole_store(store) == before
    assert board.in_transaction is False
    assert fired_hooks.fired == []
    assert oq.current_questions(board, [task_id]) == {}


def test_card_f2_the_base_is_the_card_s_base_commit_as_its_row_says_in_the_write_transaction(
    board, monkeypatch,
):
    """Card F2, point 13: ``base`` is read from the card's row in the transaction,
    not carried over from the check that ran before it."""
    task_id, run_id = _file_card(board)
    store = _store_file(board)
    git = _git_reads(monkeypatch)
    newer = "1" * 40

    def another_writer_moves_the_base() -> None:
        other = sqlite3.connect(store)
        try:
            with other:
                other.execute("UPDATE tasks SET base_commit = ? WHERE id = ?", (newer, task_id))
        finally:
            other.close()

    git.during = another_writer_moves_the_base

    _declare_file(board, task_id, run_id)

    assert git.calls == [("/work/tree", BASE_COMMIT, TEST_FILE)]
    (payload,) = _declared_payloads(board, task_id)
    assert payload["base"] == newer and payload["blob"] == BLOB_ID


def test_card_f2_a_git_read_that_raises_ends_the_call_and_writes_nothing(
    board, monkeypatch, fired_hooks,
):
    """Card F2, point 11 d: an error of the read is not turned into a code; it ends the
    call before the transaction, and nothing is written."""
    task_id, run_id = _file_card(board)
    store = fired_hooks.store = _store_file(board)
    git = _git_reads(monkeypatch, entry=RuntimeError("git went away"))
    before = _whole_store(store)

    with pytest.raises(RuntimeError, match="git went away"):
        _declare_file(board, task_id, run_id)

    assert git.calls == [("/work/tree", BASE_COMMIT, TEST_FILE)]
    assert _whole_store(store) == before
    assert board.in_transaction is False
    assert fired_hooks.fired == []


@pytest.mark.parametrize(
    "failure",
    [OSError("git is not installed"), subprocess.TimeoutExpired("git", 30), ValueError("embedded null byte")],
    ids=["OSError", "TimeoutExpired", "ValueError"],
)
def test_card_f2_a_git_run_that_raises_inside_the_real_read_gives_not_at_base(
    board, monkeypatch, fired_hooks, failure,
):
    """Card F2, point 11 d: the read of card F1 answers that the path is not at the
    base when git cannot run; the call is refused with that code, and nothing is written."""
    task_id, run_id = _file_card(board)
    store = fired_hooks.store = _store_file(board)

    def broken_git(worktree, env, *args):
        raise failure

    monkeypatch.setattr(atf, "_run_git", broken_git)
    before = _whole_store(store)

    with pytest.raises(ValueError) as refused:
        _declare_file(board, task_id, run_id)

    assert str(refused.value) == f"not_at_base: {atf.SENTENCES['not_at_base']}"
    assert _whole_store(store) == before
    assert board.in_transaction is False
    assert fired_hooks.fired == []


def test_card_f2_a_store_read_of_the_check_that_raises_ends_the_call_and_writes_nothing(
    board, monkeypatch, fired_hooks,
):
    """Card F2, point 11 d: the check reads the card's row; a read that fails ends the
    call with that error, git is not asked, and nothing is written."""
    task_id, run_id = _file_card(board)
    store = fired_hooks.store = _store_file(board)
    git = _git_reads(monkeypatch)
    monkeypatch.setattr(kb, "run_claimed_from_review", lambda conn, task, run: False)
    before = _whole_store(store)

    def deny_the_base_column(action, table, column, database, source):
        if action == sqlite3.SQLITE_READ and (table, column) == ("tasks", "base_commit"):
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    board.set_authorizer(deny_the_base_column)
    try:
        with pytest.raises(sqlite3.DatabaseError):
            _declare_file(board, task_id, run_id)
    finally:
        board.set_authorizer(None)

    assert git.calls == []
    assert _whole_store(store) == before
    assert board.in_transaction is False
    assert fired_hooks.fired == []


def test_card_f2_a_read_of_the_review_lane_that_raises_ends_the_call_and_writes_nothing(
    board, monkeypatch, fired_hooks,
):
    """Card F2, point 11 c: an error of the lane read ends the call; git is not asked,
    and nothing is written."""
    task_id, run_id = _file_card(board)
    store = fired_hooks.store = _store_file(board)
    git = _git_reads(monkeypatch)

    def locked(conn, task, run):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(kb, "run_claimed_from_review", locked)
    before = _whole_store(store)

    with pytest.raises(sqlite3.OperationalError, match="database is locked"):
        _declare_file(board, task_id, run_id)

    assert git.calls == []
    assert _whole_store(store) == before
    assert board.in_transaction is False
    assert fired_hooks.fired == []


@pytest.mark.parametrize("failing", ["the event", "the hold"])
def test_card_f2_a_write_that_fails_after_the_check_passed_rolls_the_whole_transaction_back(
    board, monkeypatch, fired_hooks, failing,
):
    """Card F2, point 11 e: the event and the hold are one transaction; a write that fails
    after the transaction opened leaves no event, no hold and no run closed."""
    task_id, run_id = _file_card(board)
    store = fired_hooks.store = _store_file(board)
    git = _git_reads(monkeypatch)
    seen = {}

    if failing == "the event":
        def broken_event(conn, *args, **kwargs):
            seen["in_transaction"] = conn.in_transaction
            raise sqlite3.OperationalError("disk I/O error")

        monkeypatch.setattr(kb, "_append_event", broken_event)
    else:
        def broken_hold(conn, held_task_id, **kwargs):
            seen["in_transaction"] = conn.in_transaction
            seen["event_written"] = conn.execute(
                "SELECT COUNT(*) FROM task_events WHERE task_id = ? AND kind = ?",
                (held_task_id, oq.DECLARED_EVENT),
            ).fetchone()[0]
            raise sqlite3.OperationalError("disk I/O error")

        monkeypatch.setattr(kb, "_block_task_within_txn", broken_hold)
    before = _whole_store(store)

    with pytest.raises(sqlite3.OperationalError, match="disk I/O error"):
        _declare_file(board, task_id, run_id)

    assert seen["in_transaction"] is True
    assert seen.get("event_written", 1) == 1
    assert git.calls == [("/work/tree", BASE_COMMIT, TEST_FILE)]
    assert _whole_store(store) == before
    assert _observed_state(store, task_id)["status"] == "running"
    assert _observed_state(store, task_id)["declarations"] == 0
    assert _observed_state(store, task_id)["open_runs"] == 1
    assert board.in_transaction is False
    assert fired_hooks.fired == []
    assert oq.current_questions(board, [task_id]) == {}


@pytest.mark.parametrize("stale", ["a later run id", "an earlier run of the card"])
def test_card_f2_a_run_that_is_no_longer_current_writes_nothing(
    board, monkeypatch, fired_hooks, stale,
):
    """Card F2, point 11 e, as on main: the hold compares the card's current run."""
    task_id, run_id = _file_card(board)
    store = fired_hooks.store = _store_file(board)
    _git_reads(monkeypatch)
    if stale == "a later run id":
        stale_run = run_id + 1
    else:
        stale_run = run_id
        assert kb.block_task(
            board, task_id, reason=PLAIN_STOP, kind="needs_input", expected_run_id=run_id,
        ) is True
        assert _resumed_and_claimed(board, task_id) != stale_run
    before = _whole_store(store)
    fired_before = list(fired_hooks.fired)

    with pytest.raises(ValueError):
        _declare_file(board, task_id, stale_run)

    assert _whole_store(store) == before
    assert _observed_state(store, task_id)["status"] == "running"
    assert board.in_transaction is False
    assert fired_hooks.fired == fired_before
    assert oq.current_questions(board, [task_id]) == {}


def test_card_f2_a_card_held_on_a_test_file_stop_cannot_declare_again_until_it_is_resumed(
    board, monkeypatch, fired_hooks,
):
    """Card F2: the hold refuses a card that is not running, as for each stop."""
    task_id, run_id = _file_card(board)
    store = fired_hooks.store = _store_file(board)
    _git_reads(monkeypatch)
    _declare_file(board, task_id, run_id)
    held = _whole_store(store)

    with pytest.raises(ValueError):
        _declare_file(board, task_id, run_id)
    with pytest.raises(ValueError):
        _declare(board, task_id, run_id, "question", QUESTION, _choices(2), "optional")

    assert _whole_store(store) == held
    assert len(fired_hooks.fired) == 1


def _git(root, *args: str) -> str:
    """One real git command in *root*, with a configuration of its own."""
    env = {name: value for name, value in os.environ.items() if not name.startswith("GIT_")}
    env.update(
        GIT_CONFIG_GLOBAL="/dev/null", GIT_CONFIG_NOSYSTEM="1",
        GIT_AUTHOR_NAME="Builder", GIT_AUTHOR_EMAIL="builder@example.com",
        GIT_COMMITTER_NAME="Builder", GIT_COMMITTER_EMAIL="builder@example.com",
    )
    done = subprocess.run(["git", "-C", str(root), *args], env=env, capture_output=True, check=True)
    return done.stdout.decode("utf-8").strip()


def _blob_id_of(data: bytes) -> str:
    """The id git gives a file of these bytes, worked out without git."""
    return hashlib.sha1(b"blob %d\x00" % len(data) + data).hexdigest()


@pytest.fixture
def site(tmp_path):
    """A real git repository. Its first commit, the card's base, holds the card's source
    file, a test file, a test file with a multibyte name, an executable test file and a
    link named like a test file; a second commit adds one more test file."""
    root = tmp_path / "site"
    (root / "hermes_cli").mkdir(parents=True)
    (root / "tests" / "hermes_cli").mkdir(parents=True)
    _git(root, "init", "-q")
    contents = {
        "hermes_cli/sign_up_form.py": b"def form():\n    return 'form'\n",
        TEST_FILE: b"def test_form():\n    assert True\n",
        MULTIBYTE_FILE: b"def test_accents():\n    assert True\n",
        "tests/hermes_cli/test_run_script.py": b"def test_script():\n    assert True\n",
    }
    for name, data in contents.items():
        (root / name).write_bytes(data)
    (root / "tests/hermes_cli/test_run_script.py").chmod(0o755)
    (root / "tests/hermes_cli/test_link.py").symlink_to("test_sign_up_form.py")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "base")
    base = _git(root, "rev-parse", "HEAD")
    (root / "tests/hermes_cli/test_added_later.py").write_bytes(b"def test_later():\n    assert True\n")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "later")
    return SimpleNamespace(root=os.path.realpath(root), base=base, contents=contents)


@pytest.mark.parametrize("path", [TEST_FILE, MULTIBYTE_FILE], ids=["a plain name", "a multibyte name"])
def test_card_f2_a_real_repository_gives_the_blob_of_the_path_at_the_base(
    board, fired_hooks, site, path,
):
    """Card F2, points 11 d and 13, with no stand-in: the check runs git in the card's
    checkout, and the blob and the base of the payload are those of git's own tree."""
    task_id, run_id = _file_card(board, workspace=site.root, base=site.base)
    store = fired_hooks.store = _store_file(board)

    _declare_file(board, task_id, run_id, path=path)

    stored = json.loads(_observe(
        store, "SELECT payload FROM task_events WHERE task_id = ? AND kind = ?",
        task_id, oq.DECLARED_EVENT,
    ))
    assert list(stored) == FILE_KEYS
    assert stored["path"] == path and stored["base"] == site.base
    assert stored["blob"] == _git(site.root, "rev-parse", f"{site.base}:{path}")
    assert stored["blob"] == _blob_id_of(site.contents[path])
    assert len(stored["blob"]) == 40
    assert _observed_state(store, task_id)["status"] == "blocked"
    assert _cells_holding(store, path) == [("task_events", "payload")]


REAL_REFUSALS = {
    "a test file added after the base": "tests/hermes_cli/test_added_later.py",
    "a link named like a test file": "tests/hermes_cli/test_link.py",
    "an executable test file": "tests/hermes_cli/test_run_script.py",
    "a test file that is nowhere": "tests/hermes_cli/test_nothing.py",
}


@pytest.mark.parametrize("case", sorted(REAL_REFUSALS))
def test_card_f2_a_real_repository_that_does_not_list_the_path_as_a_file_at_the_base_refuses_it(
    board, fired_hooks, site, case,
):
    """Card F2, point 11 d, with no stand-in: not at the base is a code of its own, and
    nothing is written."""
    task_id, run_id = _file_card(board, workspace=site.root, base=site.base)
    store = fired_hooks.store = _store_file(board)
    before = _whole_store(store)

    with pytest.raises(ValueError) as refused:
        _declare_file(board, task_id, run_id, path=REAL_REFUSALS[case])

    assert str(refused.value) == f"not_at_base: {atf.SENTENCES['not_at_base']}"
    assert _whole_store(store) == before
    assert board.in_transaction is False
    assert fired_hooks.fired == []
