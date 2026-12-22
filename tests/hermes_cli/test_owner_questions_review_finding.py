"""A run declares one review finding, and the owner sees it as an ordinary question with choices made from it (card 3a).

``owner_questions.declare_review_finding`` is internal. Only the run that holds the card now may call it: a reviewer's
run, or a builder's run once a reviewer delivered findings back to that card. One write records the finding with its two
to four choices and holds the card for the owner. The worker tool offers the stop. What the owner's answer does is in
``test_owner_answer_review_finding_rule.py`` (card 3b); an answer that is no answer to the finding is refused here.

Each test runs the real kernel calls on a real project board in its own temporary home. What a test says about the
stored data is read by a second, read-only connection to that board.
"""

from __future__ import annotations

import contextlib
import copy
import itertools
import json
import os
import re
import sqlite3
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer

from hermes_cli import kanban_db as kb
from hermes_cli import owner_questions as oq
from hermes_cli import owner_rules
from hermes_cli import owner_workspace as ow
from tests.gateway.test_api_server_owner_answers import _answer, _app
from tests.hermes_cli.test_owner_questions import _store_file, fired_hooks  # noqa: F401  (fired_hooks is a fixture)
from tests.hermes_cli.test_owner_questions_feed import (  # noqa: F401  (served is a fixture)
    _AT_BASE,
    _BASE,
    _BRIEF,
    _PLAIN,
    _SERVED_KEYS,
    _TEST_FILE,
    _asked,
    _asked_a_file_with_scope,
    _board,
    _brief_question,
    _briefly,
    _file_question,
    _found,
    _newest_blocked,
    _project,
    _question_of,
    _running,
    _running_with_scope,
    _served,
    _served_item,
    _shift,
    _stop_ref,
    _stopped,
    _store,
    _stored,
    served,
)
from tests.tools.test_kanban_ask_owner import (  # noqa: F401  (worker is a fixture)
    TOOL,
    _become_the_worker_of,
    _board_state,
    _dispatch,
    _every_row,
    worker,
)

_REVIEWER = "raphael-reviewer"
_FINDING = "The sign up form loses the last entry of a list."
_PARTS = {
    "limit": "a list of one entry cannot be saved.",
    "repair": "count the last entry and add one test.",
    "scope": "the list page changes too.",
}
# What the owner reads for each kind of choice: the fixed words of the card, then the part the worker gave.
_SENTENCES = {
    "limit": "Accept it as a limit: a list of one entry cannot be saved.",
    "repair": "Repair it once more: count the last entry and add one test.",
    "stop": "Stop this work and release nothing.",
    "scope": "Change what this work covers: the list page changes too.",
}
_OPENINGS = {
    "limit": "Accept it as a limit: ",
    "repair": "Repair it once more: ",
    "scope": "Change what this work covers: ",
}
_COMBINATIONS = {
    "a repair alone": ["repair", "stop"],
    "a limit too": ["limit", "repair", "stop"],
    "a scope too": ["repair", "stop", "scope"],
    "a limit and a scope too": ["limit", "repair", "stop", "scope"],
}
_ALL_FOUR = [
    {"n": 1, "sentence": _SENTENCES["limit"]},
    {"n": 2, "sentence": _SENTENCES["repair"]},
    {"n": 3, "sentence": _SENTENCES["stop"]},
    {"n": 4, "sentence": _SENTENCES["scope"]},
]
_ANOTHER_FINDING = "The list page shows no title."
_ANOTHER_REPAIR = {"repair": "show the title."}
_WORDS = "Keep the button green."
# No rule can hold these words: more than one line, bytes that are no UTF-8, none at all, too many, or no text.
_NOT_ONE_LINE_OF_WORDS = [
    "Keep it.\nMake it green.", "Keep it.\n", "\nKeep it.", "Keep\u2028it.", "Keep it.\u2029", "Keep\ud800it.", "",
    "w" * 1001, 7,
]
_DIGEST = "digest-1"
_REPORTED = {
    "severity": "major",
    "file": "src/form.py",
    "lines": "10-20",
    "problem": "the last entry of a list is not counted",
    "impact": "the form loses it",
    "smallest_fix": "count the last entry",
    "candidate_digest": _DIGEST,
}
_DELIVERED = "review_findings_delivered"
_STOPS_REFUSAL = 'stop must be "question", "review_limit", "test_file" or "files"'


class _Scene:
    """One project board, the runs that work on it, and what a second connection sees of its store."""

    def __init__(self, owner, project: dict, conn, hooks) -> None:
        self.owner, self.project, self.conn, self.hooks = owner, project, conn, hooks
        self.hooks.store = _store_file(conn)

    def build(self, title: str = "Sign up form") -> tuple[str, int]:
        """A card and the run of its first builder."""
        return _running(self.conn, self.project, title)

    def review(self, title: str = "Sign up form") -> tuple[str, int]:
        """A card and the run of the reviewer that claimed it from review."""
        card, run = self.build(title)
        return card, self.to_review(card, run)

    def repair(self, title: str = "Sign up form") -> tuple[str, int]:
        """A card and the run of the builder that claimed it after the reviewer delivered findings back."""
        card, run = self.review(title)
        handback = kb.submit_review_findings(
            self.conn, card, findings=[dict(_REPORTED)], candidate_digest=_DIGEST, expected_run_id=run,
        )
        assert handback["outcome"] == "handed_back"
        return card, self.claim(card)

    def to_review(self, card: str, run: int) -> int:
        assert kb.request_review(self.conn, card, summary="ready", reviewer=_REVIEWER, expected_run_id=run)
        return self.claim(card, "review")

    def claim(self, card: str, caller: str = "repair") -> int:
        """The run that claims *card* for the reviewer, or else for the builder."""
        claimed = kb.claim_review_task(self.conn, card) if caller == "review" else kb.claim_task(self.conn, card)
        assert claimed is not None and claimed.status == "running"
        return claimed.current_run_id

    def declare(self, card: str, run, finding=_FINDING, parts=_PARTS) -> None:
        oq.declare_review_finding(
            self.conn, card, finding, copy.deepcopy(parts), board=self.project["board"], expected_run_id=run,
        )

    def refuses(self, card: str, run, finding=_FINDING, parts=_PARTS) -> bool:
        """Whether the declaration is refused with a plain message and leaves everything as it was."""
        before = self.observed()
        try:
            self.declare(card, run, finding, parts)
        except ValueError as refused:  # the error of a decoder is a ValueError too, and no refusal
            return type(refused) is ValueError and self.observed() == before
        return False

    def observed(self) -> tuple:
        """Every row of every table, how often a hook fired and whether a transaction is open."""
        with contextlib.closing(sqlite3.connect(Path(self.hooks.store).as_uri() + "?mode=ro", uri=True)) as other:
            other.text_factory = bytes  # a damaged text compares too
            tables = [name.decode() for (name,) in other.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()]
            rows = {name: other.execute(f'SELECT * FROM "{name}"').fetchall() for name in tables}
        return rows, len(self.hooks.fired), self.conn.in_transaction

    def question(self, card: str) -> dict | None:
        return oq.decision_questions(self.conn, [card], self.owner).get(card)

    def ref(self, card: str) -> str:
        return _stop_ref(self.owner, card, _newest_blocked(self.conn, card))

    def answer(self, card: str, choice, words=None, *, ref: str | None = None) -> str:
        return oq.accept_answer(self.conn, card, ref or self.ref(card), choice, words, owner=self.owner)


@pytest.fixture
def scene(served, fired_hooks):  # noqa: F811  (the fixtures imported above)
    project = _project(served)
    with _board(project) as conn:
        yield _Scene(served, project, conn, fired_hooks)


_EITHER_CALLER = pytest.mark.parametrize("caller", ["review", "repair"])


# ---------------------------------------------------------------------------
# Who may declare
# ---------------------------------------------------------------------------


@_EITHER_CALLER
def test_a_current_review_run_or_a_builder_run_after_a_handback_declares_one_finding(scene, caller):
    card, run = getattr(scene, caller)()
    before = len(kb.list_events(scene.conn, card))

    scene.declare(card, run)

    declared, blocked = kb.list_events(scene.conn, card)[before:]
    assert declared.kind == "owner_question_declared"
    assert declared.payload == {
        "object": "hermes.owner_workspace.owner_question",
        "schema_version": 1,
        "stop": "review_finding",
        "question": _FINDING,
        "choices": _ALL_FOUR,
        "words": "optional",
        "parts": _PARTS,
        "kinds": ["limit", "repair", "stop", "scope"],
    }
    assert (blocked.kind, blocked.payload["kind"], blocked.payload["reason"]) == ("blocked", "needs_input", _FINDING)
    ((fields, status_seen),) = scene.hooks.fired
    assert status_seen == "blocked", "the hook ran before the commit: a second connection still saw the card running"
    assert (fields["task_id"], fields["run_id"], fields["reason"]) == (card, run, _FINDING)


@_EITHER_CALLER
def test_a_finding_holds_the_card_exactly_as_a_declared_question_does(scene, caller):
    """Beside the declared payload, the card, its run, its events and its hook are those of the stop ``question``."""
    seen = []
    for declare in (
        scene.declare,
        lambda card, run: oq.declare_owner_question(
            scene.conn, card, "question", _FINDING, copy.deepcopy(_ALL_FOUR), "optional",
            board=scene.project["board"], expected_run_id=run,
        ),
    ):
        card, run = getattr(scene, caller)()
        before = len(kb.list_events(scene.conn, card))
        scene.hooks.fired.clear()
        declare(card, run)
        ((fields, status_seen),) = scene.hooks.fired
        seen.append({
            "events": [
                (event.kind, event.run_id == run, None if event.kind == oq.DECLARED_EVENT else event.payload)
                for event in kb.list_events(scene.conn, card)[before:]
            ],
            "card": tuple(scene.conn.execute(
                "SELECT status, block_kind, block_recurrences, claim_lock, current_run_id, assignee "
                "FROM tasks WHERE id = ?", (card,),
            ).fetchone()),
            "run": tuple(scene.conn.execute(
                "SELECT status, outcome, summary, ended_at IS NULL FROM task_runs WHERE id = ?", (run,),
            ).fetchone()),
            "hook": {**fields, "task_id": fields["task_id"] == card, "run_id": fields["run_id"] == run},
            "status seen by the hook": status_seen,
        })
    assert seen[0] == seen[1]


def _never_reviewed(scene) -> tuple[str, int]:
    return scene.build()


def _returned_in_words_alone(scene) -> tuple[str, int]:
    card, run = scene.review()
    returned, _implementer = kb.request_changes(
        scene.conn, card, reason="Count the last entry.", expected_run_id=run,
    )
    assert returned is True
    return card, scene.claim(card)


def _beside_the_handback_of_another_card(scene) -> tuple[str, int]:
    scene.repair("List page")
    return scene.build()


def _with_a_repeated_findings_marker_alone(scene) -> tuple[str, int]:
    card, run = scene.repair()
    _shift(
        scene.conn, "UPDATE task_events SET kind = 'review_findings_repeated' WHERE task_id = ? AND kind = ?",
        card, _DELIVERED,
    )
    return card, run


def _with_the_attachment_of_the_findings_alone(scene) -> tuple[str, int]:
    card, run = scene.repair()
    _shift(scene.conn, "DELETE FROM task_events WHERE task_id = ? AND kind = ?", card, _DELIVERED)
    (attachment,) = kb.list_attachments(scene.conn, card)
    assert attachment.filename == kb.REVIEW_FINDINGS_ATTACHMENT_FILENAME
    return card, run


@pytest.mark.parametrize("prepare", [
    _never_reviewed,
    _returned_in_words_alone,
    _beside_the_handback_of_another_card,
    _with_a_repeated_findings_marker_alone,
    _with_the_attachment_of_the_findings_alone,
])
def test_a_builder_without_a_delivered_handback_on_its_own_card_is_refused(scene, prepare):
    card, run = prepare(scene)

    assert scene.refuses(card, run)

    # The same run may ask an ordinary question: the refusal is about the handback, not about the run.
    oq.declare_owner_question(
        scene.conn, card, "question", _FINDING, copy.deepcopy(_ALL_FOUR), "optional",
        board=scene.project["board"], expected_run_id=run,
    )


def _records_that_are_no_evidence(delivered: dict) -> dict[str, object]:
    """Stored payloads of a handback that show no findings a reviewer delivered, by what is wrong with them."""
    def without(key: str) -> str:
        return json.dumps({name: value for name, value in delivered.items() if name != key})

    def having(key: str, value) -> str:
        return json.dumps({**delivered, key: value})

    return {
        "no payload": None,
        "an empty payload": "",
        "no JSON": "{",
        "a list": "[]",
        "zero": "0",
        "an empty record": "{}",
        "no fingerprints": without("fingerprints"),
        "fingerprints that are one text": having("fingerprints", delivered["fingerprints"][0]),
        "not one fingerprint": having("fingerprints", []),
        "an empty fingerprint": having("fingerprints", [""]),
        "a fingerprint of spaces": having("fingerprints", ["  "]),
        "a fingerprint that is a number": having("fingerprints", [7]),
        "a fingerprint that is a record": having("fingerprints", [{}]),
        "no digest": without("candidate_digest"),
        "an empty digest": having("candidate_digest", ""),
        "a digest of spaces": having("candidate_digest", "  "),
        "a digest that is a number": having("candidate_digest", 7),
        "no attachment": without("attachment_id"),
        "attachment zero": having("attachment_id", 0),
        "an attachment below zero": having("attachment_id", -delivered["attachment_id"]),
        "an attachment above the largest id SQLite gives": having("attachment_id", 2**63),
        "an attachment that is a flag": having("attachment_id", True),
        "an attachment that is a text": having("attachment_id", str(delivered["attachment_id"])),
        "bytes that are not UTF-8": b"\xff",
        "nesting that is too deep": "[" * 100_000,
    }


def _delivered_event(scene, card: str) -> tuple[int, str]:
    event_id, payload = scene.conn.execute(
        "SELECT id, payload FROM task_events WHERE task_id = ? AND kind = ?", (card, _DELIVERED),
    ).fetchone()
    return event_id, payload


def test_a_handback_record_that_cannot_be_read_whole_does_not_let_the_builder_declare(scene):
    card, run = scene.repair()
    event_id, delivered = _delivered_event(scene, card)
    accepted = []
    for name, payload in _records_that_are_no_evidence(json.loads(delivered)).items():
        _shift(scene.conn, "UPDATE task_events SET payload = ? WHERE id = ?", payload, event_id)
        if not scene.refuses(card, run):
            accepted.append(name)
    assert accepted == []

    _shift(scene.conn, "UPDATE task_events SET payload = ? WHERE id = ?", delivered, event_id)
    scene.declare(card, run)
    assert scene.question(card)["text"] == _FINDING


def test_a_claim_record_that_does_not_show_a_review_does_not_let_the_reviewer_declare(scene):
    """The run is the reviewer's, but the store no longer says so, and no findings were delivered back before it."""
    card, run = scene.review()
    event_id, claimed = scene.conn.execute(
        "SELECT id, payload FROM task_events WHERE task_id = ? AND run_id = ? AND kind = 'claimed'", (card, run),
    ).fetchone()

    def having(source) -> str:
        return json.dumps({**json.loads(claimed), "source_status": source})

    accepted = []
    for name, payload in {
        "no payload": None, "an empty payload": "", "no JSON": "{", "a list": '["review"]', "zero": "0",
        "an empty record": "{}", "no origin": having(None), "an empty origin": having(""),
        "an origin of zero": having(0), "an origin that is a list": having(["review"]), "ready": having("ready"),
        "review in capitals": having("REVIEW"),
    }.items():
        _shift(scene.conn, "UPDATE task_events SET payload = ? WHERE id = ?", payload, event_id)
        if not scene.refuses(card, run):
            accepted.append(name)
    assert accepted == []
    # The kernel's own check ends with an error on these two, and the declaration ends with it.
    for payload, error in ((b"\xff", UnicodeDecodeError), ("[" * 100_000, RecursionError)):
        _shift(scene.conn, "UPDATE task_events SET payload = ? WHERE id = ?", payload, event_id)
        before = scene.observed()
        with pytest.raises(error):
            scene.declare(card, run)
        assert scene.observed() == before

    _shift(scene.conn, "UPDATE task_events SET payload = ? WHERE id = ?", claimed, event_id)
    scene.declare(card, run)
    assert scene.question(card)["text"] == _FINDING


def test_one_delivered_handback_is_enough_whatever_came_after_it(scene):
    """A later return in words, and a later record that shows nothing, take nothing from the handback before them."""
    card, run = scene.repair()
    review = scene.to_review(card, run)
    assert kb.request_changes(scene.conn, card, reason="Add one test.", expected_run_id=review)[0] is True
    run = scene.claim(card)
    with kb.write_txn(scene.conn):
        kb._append_event(scene.conn, card, _DELIVERED, {})

    scene.declare(card, run)

    assert scene.question(card)["text"] == _FINDING


@_EITHER_CALLER
def test_only_the_run_that_holds_the_card_now_declares(scene, caller):
    card, run = getattr(scene, caller)()
    _other_card, other_run = getattr(scene, caller)("List page")
    wrong = {
        "none": None, "zero": 0, "a negative number": -run, "a flag": True, "a fraction": float(run),
        "a text": str(run), "the run of another card": other_run, "a run that does not exist": other_run + 1,
    }

    assert [name for name, value in wrong.items() if not scene.refuses(card, value)] == []
    missing = ("t_missing", "t_é", "t_\x00", "", None, 0, -1)
    assert [other for other in missing if not scene.refuses(other, run)] == []
    before = scene.observed()
    with pytest.raises(TypeError, match="expected_run_id"):
        oq.declare_review_finding(scene.conn, card, _FINDING, dict(_PARTS), board=scene.project["board"])
    with pytest.raises(OverflowError):  # SQLite holds no such number, so the read of the claim ends with that error
        scene.declare(card, 2**63)
    assert scene.observed() == before

    scene.declare(card, run)
    assert scene.question(card)["text"] == _FINDING


@pytest.mark.parametrize("kind", ["control", "recommendation"])
def test_a_card_that_is_no_work_card_is_refused(scene, kind):
    card, run = scene.review()
    _shift(scene.conn, "UPDATE tasks SET task_kind = ? WHERE id = ?", kind, card)

    assert scene.refuses(card, run)


@_EITHER_CALLER
def test_a_takeover_makes_the_run_stale_and_the_claim_that_follows_declares(scene, caller):
    card, stale = getattr(scene, caller)()
    assert kb.reclaim_task(scene.conn, card, reason="operator takeover", signal_fn=lambda *_: None) is True
    assert scene.refuses(card, stale), "the card that no run holds took the declaration of the stale run"
    run = scene.claim(card, caller)
    assert scene.refuses(card, stale), "the stale run declared on the card of the new run"

    scene.declare(card, run)

    assert scene.question(card)["text"] == _FINDING


@_EITHER_CALLER
def test_a_second_declaration_cannot_use_the_run_the_first_one_ended(scene, caller):
    card, run = getattr(scene, caller)()
    scene.declare(card, run)
    asked = scene.question(card)

    assert scene.refuses(card, run, _ANOTHER_FINDING, _ANOTHER_REPAIR)

    assert scene.question(card) == asked


def test_a_new_stop_ends_the_choices_of_the_finding_before_it(scene):
    """The next stop of the card, of any kind, is served and answered as if no finding had come before it."""
    card, run = scene.review()
    scene.declare(card, run)
    first = scene.ref(card)
    assert kb.unblock_task(scene.conn, card) is True
    assert scene.question(card) is None

    run = scene.claim(card, "review")
    assert kb.block_task(scene.conn, card, reason=_PLAIN, kind="needs_input", expected_run_id=run) is True
    plain = scene.question(card)
    assert (plain["stop"], plain["text"], plain["choices"]) == ("plain", _PLAIN, [])
    assert scene.answer(card, 1, ref=first) == "not_waiting"
    assert scene.answer(card, None, _WORDS) == "resumed"

    run = scene.claim(card, "review")
    assert kb.block_task(scene.conn, card, reason=_BRIEF, kind="transient", expected_run_id=run) is True
    assert scene.question(card) == _brief_question(scene.owner, card, _newest_blocked(scene.conn, card))
    assert scene.answer(card, 1, ref=first) == "not_waiting"
    assert scene.answer(card, 1) == "resumed"

    scene.declare(card, scene.claim(card, "review"), _ANOTHER_FINDING, _ANOTHER_REPAIR)
    second = scene.question(card)
    assert (second["text"], [choice["sentence"] for choice in second["choices"]]) == (
        _ANOTHER_FINDING, ["Repair it once more: show the title.", _SENTENCES["stop"]],
    )
    assert second["stop_ref"] == scene.ref(card) != first
    before = scene.observed()
    assert [scene.answer(card, choice, ref=first) for choice in (1, 2, 4)] == ["not_waiting"] * 3
    assert scene.observed() == before


def _taken_over(conn, card: str) -> None:
    assert kb.reclaim_task(conn, card, reason="operator takeover", signal_fn=lambda *_: None) is True


def _without_a_record_of_its_claim(conn, card: str) -> None:
    _shift(conn, "DELETE FROM task_events WHERE task_id = ? AND kind = 'claimed'", card)


def _without_its_handback(conn, card: str) -> None:
    _shift(conn, "DELETE FROM task_events WHERE task_id = ? AND kind = ?", card, _DELIVERED)


@pytest.mark.parametrize("caller, change", [
    ("review", _taken_over),
    ("repair", _taken_over),
    ("review", _without_a_record_of_its_claim),
    ("repair", _without_its_handback),
])
def test_the_run_the_claim_and_the_handback_count_as_they_are_when_the_write_begins(scene, caller, change):
    """Another connection changes the board at the last moment, just before the declaration takes the write lock."""
    card, run = getattr(scene, caller)()
    changed: list[tuple] = []

    def meanwhile(statement: str) -> None:
        if statement == "BEGIN IMMEDIATE" and not changed:
            with _board(scene.project) as other:
                change(other, card)
            changed.append(scene.observed())

    scene.conn.set_trace_callback(meanwhile)
    try:
        with pytest.raises(ValueError):
            scene.declare(card, run)
    finally:
        scene.conn.set_trace_callback(None)
    assert changed == [scene.observed()], "the change did not come first, or the declaration left something"


# ---------------------------------------------------------------------------
# The finding, its parts and its choices
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kinds", _COMBINATIONS.values(), ids=_COMBINATIONS)
def test_the_given_parts_make_two_to_four_choices_in_the_fixed_order(scene, kinds):
    """An absent part leaves out its own choice alone, and the numbers have no gap."""
    card, run = scene.review()
    # The order the worker gives the parts in is not the order of the choices.
    scene.declare(card, run, parts={kind: _PARTS[kind] for kind in reversed(kinds) if kind in _PARTS})

    _event_id, stored = _stored(scene.conn, card)
    offered = scene.question(card)["choices"]
    assert offered == [{"n": n, "sentence": _SENTENCES[kind]} for n, kind in enumerate(kinds, start=1)]
    assert stored["choices"] == offered
    # The kind of choice n is entry n: the map card 3b takes an answer in by.
    assert {choice["n"]: stored["kinds"][choice["n"] - 1] for choice in offered} == dict(enumerate(kinds, start=1))
    assert stored["parts"] == {kind: _PARTS[kind] for kind in kinds if kind in _PARTS}


def test_parts_that_make_fewer_than_two_or_more_than_four_choices_are_refused(scene):
    """The repair is required, so no finding has one choice, and there is no fifth kind of choice."""
    card, run = scene.review()
    wrong = {
        "no part at all": {},
        "a limit without a repair": {"limit": _PARTS["limit"]},
        "a scope without a repair": {"scope": _PARTS["scope"]},
        "a limit and a scope without a repair": {"limit": _PARTS["limit"], "scope": _PARTS["scope"]},
        "a fifth kind": {**_PARTS, "delay": "wait for the next release."},
        "words of its own for the stop": {**_PARTS, "stop": "stop at once."},
        "a kind that is a number": {**_PARTS, 1: "count the last entry."},
        "a kind with no name": {**_PARTS, "": "count the last entry."},
        "a kind in capitals": {**_PARTS, "Limit": _PARTS["limit"]},
        "none": None,
        "zero": 0,
        "a text": "repair",
        "a list of names": ["repair"],
        "a list of pairs": list(_PARTS.items()),
    }

    assert [name for name, parts in wrong.items() if not scene.refuses(card, run, parts=parts)] == []

    scene.declare(card, run)
    assert scene.question(card)["choices"] == _ALL_FOUR


# Each line boundary that ``str.splitlines`` knows: an owner rule holds the finding on one line (card 1).
_LINE_BREAKS = [chr(code) for code in range(0x10000) if len(f"a{chr(code)}b".splitlines()) == 2] + ["\r\n"]
_REFUSED_TEXTS = {
    "none": None,
    "zero": 0,
    "a negative number": -1,
    "a flag": True,
    "bytes": b"Count the last entry.",
    "a list": ["Count the last entry."],
    "a record": {"text": "Count the last entry."},
    "an empty text": "",
    "spaces alone": "   ",
    "marks alone": "?!",
    "a NUL": "Count the last\x00 entry.",
    "half a character, which UTF-8 cannot store": "Count the last \ud83d entry.",
    "a path": "Repair /srv/placeholder/config.yaml first.",
    "a web address": "Read https://example.com/form first.",
    "a commit id": "Go back to commit 0a1b2c3 first.",
    "a model name": "Let GPT-5 count the last entry.",
    **{
        f"{line_break!a} {place}": text
        for line_break in _LINE_BREAKS
        for place, text in {
            "between two lines": f"Count the last entry.{line_break}Then add one test.",
            "after the line": f"Count the last entry.{line_break}",
            "before the line": f"{line_break}Count the last entry.",
        }.items()
    },
}


def test_a_finding_is_one_line_of_1_to_500_characters_of_plain_words(scene):
    card, run = scene.review()
    wrong = {**_REFUSED_TEXTS, "digits alone": "2027", "501 characters": _question_of(501)}

    assert [name for name, finding in wrong.items() if not scene.refuses(card, run, finding)] == []

    # The limit counts characters, not bytes, and one letter is enough.
    longest = _question_of(500)
    assert len(longest) == 500 < len(longest.encode("utf-8"))
    for finding in (longest, "é", "申込書は最後の項目を失う。"):
        scene.declare(card, run, finding)
        assert _stored(scene.conn, card)[1]["question"] == scene.question(card)["text"] == finding
        card, run = scene.review()


@pytest.mark.parametrize("kind", list(_PARTS))
def test_each_part_is_one_line_of_plain_words_and_its_choice_has_at_most_160_characters(scene, kind):
    card, run = scene.review()
    opening = _OPENINGS[kind]
    room = 160 - len(opening)
    wrong = {**_REFUSED_TEXTS, "a choice of 161 characters": _question_of(room + 1)}

    assert [
        name for name, part in wrong.items() if not scene.refuses(card, run, parts={**_PARTS, kind: part})
    ] == []

    # The fixed words count too; the characters are counted, not the bytes; a digit is plain text as in any choice.
    longest = _question_of(room)
    assert len(opening + longest) == 160 < len((opening + longest).encode("utf-8"))
    for part in (longest, "2", "é", "最後の項目を数える。"):
        scene.declare(card, run, parts={**_PARTS, kind: part})
        number = {"limit": 1, "repair": 2, "scope": 4}[kind]
        assert scene.question(card)["choices"][number - 1] == {"n": number, "sentence": opening + part}
        card, run = scene.review()


def test_a_path_or_a_choice_of_the_earlier_stops_cannot_be_given(scene):
    card, run = scene.review()
    earlier = {
        "stop": "question", "path": _TEST_FILE, "paths": ["src/form.py"], "choices": copy.deepcopy(_ALL_FOUR[:1]),
        "words": "required", "question": _ANOTHER_FINDING,
    }
    assert [
        name for name, value in earlier.items() if not scene.refuses(card, run, parts={**_PARTS, name: value})
    ] == []
    before = scene.observed()
    for name, value in earlier.items():
        with pytest.raises(TypeError, match=name):
            oq.declare_review_finding(
                scene.conn, card, _FINDING, dict(_PARTS), board=scene.project["board"], expected_run_id=run,
                **{name: value},
            )
    assert scene.observed() == before


def test_every_served_finding_and_choice_can_be_stored_as_an_owner_rule_of_its_kind(scene):
    """Card 1 stores the finding and the choice on one line each, so card 3b can store whatever this card serves."""
    card, run = scene.review()
    longest = {kind: _question_of(160 - len(opening)) for kind, opening in _OPENINGS.items()}
    scene.declare(card, run, _question_of(500), longest)
    asked, kinds = scene.question(card), _stored(scene.conn, card)[1]["kinds"]

    for choice, kind in zip(asked["choices"], kinds, strict=True):
        rule = owner_rules.compose_owner_rule(
            choice["n"], kind, asked["text"], choice["sentence"], _WORDS, added_at=0,
        ).splitlines()
        assert "Finding: " + asked["text"] in rule and "Owner's choice: " + choice["sentence"] in rule


# ---------------------------------------------------------------------------
# What the owner reads
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@_EITHER_CALLER
async def test_the_feed_serves_a_finding_as_an_ordinary_question(scene, caller):
    card, run = getattr(scene, caller)()
    scene.declare(card, run)
    plain = _stopped(scene.conn, scene.project, "Plain stop", reason=_FINDING)

    for tokens in (("owner_answer_v1",), ("owner_answer_v1", "owner_waiting_v1")):
        item = _served_item(await _served(*tokens), scene.owner, card)
        assert item["question"] == {
            "object": "hermes.owner_workspace.owner_question",
            "stop": "question",
            "stop_ref": scene.ref(card),
            "text": _FINDING,
            "choices": _ALL_FOUR,
            "words": "optional",
            "words_limit": 1000,
        }
        assert list(item["question"]) == _SERVED_KEYS
        assert all(set(choice) == {"n", "sentence"} for choice in item["question"]["choices"])
        assert not re.search(r"review_finding|parts|kinds", json.dumps(item))

    # A reader that does not name the token gets the item of any stop with that reason, with no question.
    for tokens in ((), ("owner_waiting_v1",)):
        body = await _served(*tokens)
        item, other = _served_item(body, scene.owner, card), _served_item(body, scene.owner, plain)
        assert item is not None and "question" not in item
        own = {"decision_ref", "title", "created_at"}
        assert {key: item[key] for key in item.keys() - own} == {key: other[key] for key in other.keys() - own}


def _damaged(stored: dict) -> dict[str, object]:
    """Stored payloads that are not what the declaration writes, by what is wrong with them."""
    limit, repair, stop, scope = stored["choices"]
    parts, kinds = stored["parts"], stored["kinds"]

    def without(key: str) -> dict:
        return {name: value for name, value in stored.items() if name != key}

    def numbered(*choices: dict) -> list[dict]:
        return [{**choice, "n": n} for n, choice in enumerate(choices, start=1)]

    return {
        "none": None,
        "a list": [],
        "zero": 0,
        "an empty record": {},
        **{f"no {key}": without(key) for key in stored},
        **{f"{key} is none": {**stored, key: None} for key in stored},
        "another object": {**stored, "object": "hermes.owner_workspace.owner_answer"},
        "schema_version is 2": {**stored, "schema_version": 2},
        "schema_version is true": {**stored, "schema_version": True},
        "schema_version is 1.0": {**stored, "schema_version": 1.0},
        "the stop is an ordinary question": {**stored, "stop": "question"},
        "the stop is unknown": {**stored, "stop": "review_findings"},
        "the finding is empty": {**stored, "question": ""},
        "the finding is a number": {**stored, "question": 7},
        "the finding has two lines": {**stored, "question": "The form loses an entry.\nThe page shows no title."},
        "the finding ends with a line break": {**stored, "question": _FINDING + "\n"},
        "the finding holds a path": {**stored, "question": "Repair /srv/placeholder/config.yaml first."},
        "the finding has 501 characters": {**stored, "question": _question_of(501)},
        "no choice": {**stored, "choices": []},
        "one choice": {**stored, "choices": numbered(stop)},
        "five choices": {**stored, "choices": numbered(limit, repair, stop, scope, repair)},
        "a choice is missing": {**stored, "choices": numbered(repair, stop, scope)},
        "the choices are in another order": {**stored, "choices": numbered(repair, limit, stop, scope)},
        "the numbers have a gap": {**stored, "choices": [limit, repair, stop, {**scope, "n": 5}]},
        "the numbers start at zero": {
            **stored, "choices": [{**choice, "n": choice["n"] - 1} for choice in stored["choices"]],
        },
        "a number is true": {**stored, "choices": [{**limit, "n": True}, repair, stop, scope]},
        "a number is 1.0": {**stored, "choices": [{**limit, "n": 1.0}, repair, stop, scope]},
        "a choice has other words": {**stored, "choices": [limit, {**repair, "sentence": "Repair it."}, stop, scope]},
        "a choice names its kind": {**stored, "choices": [{**limit, "kind": "limit"}, repair, stop, scope]},
        "the words are required": {**stored, "words": "required"},
        "no part": {**stored, "parts": {}},
        "the parts are a list": {**stored, "parts": list(parts.items())},
        "a part is missing": {**stored, "parts": {"repair": parts["repair"], "scope": parts["scope"]}},
        "a part is none": {**stored, "parts": {**parts, "limit": None}},
        "a part has other words": {**stored, "parts": {**parts, "repair": "show the title."}},
        "a part is unknown": {**stored, "parts": {**parts, "delay": "wait for the next release."}},
        "the kinds are in another order": {**stored, "kinds": [kinds[1], kinds[0], *kinds[2:]]},
        "a kind is missing": {**stored, "kinds": kinds[:-1]},
        "a kind is unknown": {**stored, "kinds": [*kinds[:-1], "delay"]},
        "the kinds are one text": {**stored, "kinds": " ".join(kinds)},
        "one key more": {**stored, "path": _TEST_FILE},
        "the keys are reversed": dict(reversed(list(stored.items()))),
    }


def test_a_damaged_record_gives_no_question_and_is_no_plain_stop(scene):
    card, run = scene.review()
    scene.declare(card, run)
    beside = _asked(scene.conn, scene.project, "Asked stop")
    event_id, stored = _stored(scene.conn, card)
    asked, asked_beside = scene.question(card), scene.question(beside)
    today = _found(scene.owner, card)
    problems = []
    for name, payload in _damaged(stored).items():
        _store(scene.conn, event_id, payload)
        before = scene.observed()
        if oq.decision_questions(scene.conn, [card, beside], scene.owner) != {beside: asked_beside}:
            problems.append(f"{name}: the card is served, or the card beside it is not")
        if _found(scene.owner, card, owner_answer=True) != today:
            problems.append(f"{name}: the owner's item is not the one without a question")
        # Choice 1 answers the finding; words alone answer a plain stop.
        if [scene.answer(card, 1), scene.answer(card, None, _WORDS)] != ["not_waiting"] * 2:
            problems.append(f"{name}: it takes an answer")
        if scene.observed() != before:
            problems.append(f"{name}: something was written")
    assert problems == []

    _store(scene.conn, event_id, stored)
    assert scene.question(card) == asked


def test_a_question_that_cannot_be_read_ends_as_that_of_an_earlier_stop_does(scene):
    """SQLite cannot give the payload as text, or it is no JSON: no question is supplied and no answer is taken."""
    card, run = scene.review()
    scene.declare(card, run)
    beside = _asked(scene.conn, scene.project, "Asked stop")
    asked, today = scene.question(card), _found(scene.owner, card)

    def errors(stopped: str, payload: str) -> list[tuple]:
        event_id, stored = _stored(scene.conn, stopped)
        _shift(scene.conn, f"UPDATE task_events SET payload = {payload} WHERE id = ?", event_id)
        before, ended = scene.observed(), []
        for read in (
            lambda: ow.list_owner_decisions(scene.owner, owner_answer=True),
            lambda: scene.answer(stopped, 1),
        ):
            with pytest.raises(Exception) as raised:
                read()
            ended.append((raised.type, getattr(raised.value, "code", None)))
        assert scene.observed() == before
        assert _found(scene.owner, card) == today
        _store(scene.conn, event_id, stored)
        return ended

    unreadable = "CAST(x'ff' AS TEXT)"
    for payload in (unreadable, "x'ff'", "NULL", "''", "'{'"):
        assert errors(card, payload) == errors(beside, payload), payload
    assert errors(card, unreadable) == [
        (ow.OwnerWorkspaceError, "snapshot_unavailable"), (sqlite3.OperationalError, None),
    ]
    assert scene.question(card) == asked


# ---------------------------------------------------------------------------
# The answers that are refused before any write (card 3b takes in the others)
# ---------------------------------------------------------------------------


@_EITHER_CALLER
@pytest.mark.parametrize("kinds", _COMBINATIONS.values(), ids=_COMBINATIONS)
def test_every_invalid_answer_to_a_finding_is_refused_and_leaves_the_stored_data_unchanged(scene, caller, kinds):
    card, run = getattr(scene, caller)()
    scene.declare(card, run, parts={kind: _PARTS[kind] for kind in kinds if kind in _PARTS})
    asked, before = scene.question(card), scene.observed()
    numbers = [choice["n"] for choice in asked["choices"]]

    answers = [scene.answer(card, number, words) for number in numbers for words in _NOT_ONE_LINE_OF_WORDS]
    answers += [scene.answer(card, None, words) for words in (None, _WORDS, "最後の項目")]

    assert answers == ["not_allowed"] * len(answers)
    assert scene.observed() == before
    assert scene.question(card) == asked


def test_an_answer_to_another_stop_or_with_a_choice_that_is_not_offered_is_not_waiting(scene):
    card, run = scene.review()
    scene.declare(card, run, parts=_ANOTHER_REPAIR)
    before = scene.observed()

    assert [scene.answer(card, number) for number in (0, -1, 3, 4)] == ["not_waiting"] * 4
    other = _stop_ref(scene.owner, card, _newest_blocked(scene.conn, card) + 1)
    assert [scene.answer(card, 1, ref=ref) for ref in (other, "stop_" + "0" * 32)] == ["not_waiting"] * 2
    assert scene.observed() == before


@pytest.mark.asyncio
async def test_the_answer_route_refuses_words_that_are_no_single_line_with_400_and_writes_nothing(scene):
    card, run = scene.review()
    scene.declare(card, run)
    item = _served_item(await _served("owner_answer_v1"), scene.owner, card)
    before = scene.observed()

    async with TestClient(TestServer(_app())) as client:
        for number, words in itertools.product((1, 2, 3, 4, None), [*_NOT_ONE_LINE_OF_WORDS, "Keep\x00it."]):
            body = {"stop_ref": item["question"]["stop_ref"], "choice": number, "words": words}
            status, answer = await _answer(client, item["decision_ref"], body)
            assert (status, answer["error"]["code"]) == (400, "invalid_argument")

    assert scene.observed() == before
    assert _served_item(await _served("owner_answer_v1"), scene.owner, card) == item


# ---------------------------------------------------------------------------
# The worker tool and the earlier stops
# ---------------------------------------------------------------------------


def _eligible_worker(worker, monkeypatch, caller: str):  # noqa: F811
    """The reviewer's run, or the builder's after a delivered handback, as the dispatcher's worker of its card."""
    card = worker.mine.id
    with contextlib.closing(kb.connect(board="own-board")) as conn:
        assert kb.request_review(
            conn, card, summary="ready", reviewer=_REVIEWER, expected_run_id=worker.mine.current_run_id,
        )
        claimed = kb.claim_review_task(conn, card)
        if caller == "repair":
            handback = kb.submit_review_findings(
                conn, card, findings=[dict(_REPORTED)], candidate_digest=_DIGEST,
                expected_run_id=claimed.current_run_id,
            )
            assert handback["outcome"] == "handed_back"
            claimed = kb.claim_task(conn, card)
    _become_the_worker_of(claimed, monkeypatch)
    return claimed


@_EITHER_CALLER
@pytest.mark.parametrize("kinds", _COMBINATIONS.values(), ids=_COMBINATIONS)
def test_the_worker_tool_declares_the_stop_for_an_eligible_run(worker, monkeypatch, caller, kinds):  # noqa: F811
    card = _eligible_worker(worker, monkeypatch, caller).id
    parts = {kind: _PARTS[kind] for kind in kinds if kind in _PARTS}
    ask = {"stop": "review_finding", "question": _FINDING, "choices": [], "words": "optional", "parts": parts}
    assert [os.environ[f"HERMES_{name}"] for name in ("KANBAN_DB", "KANBAN_BOARD", "KANBAN_TASK", "HOME")] == [
        str(worker.stores["own-board"]), "own-board", card, str(worker.root / "profiles" / "builder"),
    ]
    before, (cards, _none) = _every_row(worker.stores), _board_state(worker.stores)["own-board"]
    assert _dispatch(TOOL, ask) == {"ok": True, "task_id": card, "status": "blocked", "block_kind": "needs_input"}
    after, (held, ((asked_on, asked),)) = _every_row(worker.stores), _board_state(worker.stores)["own-board"]
    assert {**after, "own-board": None} == {**before, "own-board": None}
    assert held == [(card, "blocked", "needs_input") if row[0] == card else row for row in cards]
    assert (asked_on, json.loads(asked)) == (card, oq._finding_declaration(_FINDING, parts))
    assert json.loads(asked)["kinds"] == kinds
    assert "error" in _dispatch(TOOL, ask) and _every_row(worker.stores) == after  # the question ended the run


def test_the_entry_point_of_the_earlier_stops_refuses_the_new_one_with_its_old_text(scene):
    card, run = scene.review()
    before = scene.observed()

    for choices in (copy.deepcopy(_ALL_FOUR), None):
        with pytest.raises(ValueError) as refused:
            oq.declare_owner_question(
                scene.conn, card, "review_finding", _FINDING, choices, "optional",
                board=scene.project["board"], expected_run_id=run,
            )
        assert str(refused.value) == _STOPS_REFUSAL
    assert scene.observed() == before
    assert "review_finding" not in oq.STOPS


def test_the_earlier_stops_are_served_and_answered_as_before_beside_a_finding(scene):
    """The served objects are written out, so that the finding beside them cannot change both sides of a comparison."""
    conn, project = scene.conn, scene.project
    asked = _asked(conn, project, "Asked stop", question="Which form comes first?", choices=[
        {"n": 1, "sentence": "The short form."}, {"n": 2, "sentence": "The long form."},
    ])
    limit = _asked(
        conn, project, "Review limit", stop="review_limit", question="Two corrections remain.\nBoth are small.",
    )
    plain = _stopped(conn, project, "Plain stop")
    brief = _briefly(conn, project, "Brief stop")
    finding, run = scene.review()
    scene.declare(finding, run)
    # Last, because the check of its file refuses it while a card without a scope works beside it.
    file = _asked_a_file_with_scope(conn, project, "Needs a check")

    def question(card: str, stop: str, text: str, sentences: list[str], words: str) -> dict:
        return {
            "object": "hermes.owner_workspace.owner_question", "stop": stop, "stop_ref": scene.ref(card), "text": text,
            "choices": [{"n": n, "sentence": sentence} for n, sentence in enumerate(sentences, start=1)],
            "words": words, "words_limit": 1000,
        }

    expected = {
        asked: question(
            asked, "question", "Which form comes first?", ["The short form.", "The long form."], "optional",
        ),
        limit: question(
            limit, "review_limit", "Two corrections remain.\nBoth are small.",
            ["Repair it once more with the reviewer's corrections.", "Stop this work and release nothing."], "optional",
        ),
        file: _file_question(scene.owner, file, _newest_blocked(conn, file)),
        plain: question(plain, "plain", _PLAIN, [], "required"),
        brief: _brief_question(scene.owner, brief, _newest_blocked(conn, brief)),
        finding: question(finding, "question", _FINDING, [choice["sentence"] for choice in _ALL_FOUR], "optional"),
    }
    assert oq.decision_questions(conn, list(expected), scene.owner) == expected

    assert scene.answer(asked, None, _WORDS) == "not_allowed"
    assert scene.answer(asked, 2, _WORDS) == "resumed"
    assert scene.answer(limit, 1) == "resumed"
    assert scene.answer(file, 1) == "resumed"
    assert scene.answer(plain, None, _WORDS) == "resumed"
    assert scene.answer(brief, 1) == "resumed"
    (owned_paths,) = conn.execute("SELECT owned_paths FROM tasks WHERE id = ?", (file,)).fetchone()
    assert json.loads(owned_paths)[-1] == _TEST_FILE
    assert oq.decision_questions(conn, list(expected), scene.owner) == {finding: expected[finding]}


@pytest.mark.parametrize("stop, sentences, data, shown", [
    ("question", ["The short form."], {}, "question"),
    (
        "review_limit",
        ["Repair it once more with the reviewer's corrections.", "Stop this work and release nothing."], {},
        "review_limit",
    ),
    (
        "test_file", ["Add this one check to this work."],
        {"path": _TEST_FILE, "blob": _AT_BASE[1], "base": _BASE}, "question",
    ),
    (
        "files",
        [
            "Allow the files this fix needs for this work.",
            "Do not allow them; the work stays inside its own files.",
        ],
        {"paths": [_TEST_FILE], "blobs": [_AT_BASE[1]], "base": _BASE}, "question",
    ),
])
def test_a_record_of_the_previous_version_is_served_and_answered_as_before(scene, stop, sentences, data, shown):
    """The records are written out as that version stored them, with a question of two lines: only a finding is one."""
    card, run = _running_with_scope(scene.conn, scene.project, "Sign up form")
    _shift(scene.conn, "UPDATE tasks SET base_commit = ? WHERE id = ?", _BASE, card)
    text = "Two corrections remain.\nBoth are small."
    choices = [{"n": n, "sentence": sentence} for n, sentence in enumerate(sentences, start=1)]
    with kb.write_txn(scene.conn):
        kb._append_event(scene.conn, card, "owner_question_declared", {
            "object": "hermes.owner_workspace.owner_question", "schema_version": 1, "stop": stop, "question": text,
            "choices": choices, "words": "optional", **data,
        })
    assert kb.block_task(scene.conn, card, reason=text, kind="needs_input", expected_run_id=run) is True

    assert scene.question(card) == {
        "object": "hermes.owner_workspace.owner_question", "stop": shown, "stop_ref": scene.ref(card), "text": text,
        "choices": choices, "words": "optional", "words_limit": 1000,
    }
    assert scene.answer(card, len(choices), _WORDS) == "resumed"


# ---------------------------------------------------------------------------
# What fails leaves nothing
# ---------------------------------------------------------------------------


@_EITHER_CALLER
def test_a_record_the_checks_need_that_cannot_be_read_leaves_the_card_unchanged(scene, caller):
    """The claim of the reviewer, or the handback to the builder, holds bytes that SQLite cannot give as text."""
    card, run = getattr(scene, caller)()
    needed = {"review": "claimed", "repair": _DELIVERED}[caller]
    event_id, payload = scene.conn.execute(
        "SELECT id, payload FROM task_events WHERE task_id = ? AND kind = ? ORDER BY id DESC LIMIT 1", (card, needed),
    ).fetchone()
    _shift(scene.conn, "UPDATE task_events SET payload = CAST(x'ff' AS TEXT) WHERE id = ?", event_id)
    before = scene.observed()

    with pytest.raises(sqlite3.OperationalError):
        scene.declare(card, run)

    assert scene.observed() == before
    _shift(scene.conn, "UPDATE task_events SET payload = ? WHERE id = ?", payload, event_id)
    scene.declare(card, run)
    assert scene.question(card)["text"] == _FINDING


@_EITHER_CALLER
@pytest.mark.parametrize("fault", [
    pytest.param("INSERT ON task_events WHEN NEW.kind = 'owner_question_declared'", id="the declaration"),
    pytest.param("UPDATE ON tasks WHEN NEW.status = 'blocked'", id="the hold"),
    pytest.param("UPDATE ON task_runs WHEN NEW.outcome = 'blocked'", id="the end of the run"),
    pytest.param("INSERT ON task_events WHEN NEW.kind = 'blocked'", id="the event of the hold"),
])
def test_a_write_that_fails_leaves_no_part_of_the_declaration_and_it_can_be_made_again(scene, caller, fault):
    card, run = getattr(scene, caller)()
    scene.conn.execute(f"CREATE TRIGGER disk_fault BEFORE {fault} BEGIN SELECT RAISE(ABORT, 'disk fault'); END")
    before = scene.observed()

    with pytest.raises(sqlite3.IntegrityError, match="disk fault"):
        scene.declare(card, run)

    assert scene.observed() == before
    scene.conn.execute("DROP TRIGGER disk_fault")
    scene.declare(card, run)
    assert scene.question(card)["text"] == _FINDING


@_EITHER_CALLER
def test_whichever_step_fails_up_to_the_commit_nothing_of_the_declaration_is_left(scene, caller):
    """SQLite denies one step at a time, from the begin of the write over each of its reads and writes to its commit."""
    card, run = getattr(scene, caller)()
    before = scene.observed()
    steps: list[tuple] = []

    def deny_one(denied: int):
        def decide(action, first, *_rest):
            if action == sqlite3.SQLITE_PRAGMA:
                return sqlite3.SQLITE_OK  # a setting of the connection is no step of the write
            steps.append((action, first))
            return sqlite3.SQLITE_DENY if len(steps) == denied else sqlite3.SQLITE_OK
        return decide

    for denied in itertools.count(1):
        steps.clear()
        scene.conn.set_authorizer(deny_one(denied))
        try:
            # A board whose fence cannot be read is closed, by an error of its own.
            with pytest.raises((sqlite3.DatabaseError, kb.BoardFenceClosedError)):
                scene.declare(card, run)
        finally:
            scene.conn.set_authorizer(None)
        assert scene.observed() == before, f"step {denied}, {steps[denied - 1]}, left a part of the declaration"
        if steps[denied - 1] == (sqlite3.SQLITE_TRANSACTION, "COMMIT"):
            break

    scene.declare(card, run)
    assert scene.question(card)["text"] == _FINDING
