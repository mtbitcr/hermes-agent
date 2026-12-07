"""Card D: each review card's recorded finding reaches the review-return card. ``findings`` wins; when that key is
absent, ``finding`` is read. The selected value is judged as a whole: a string as is (even empty), an object as one
sorted JSON line, a list as every entry in order (a string as is, anything else as sorted JSON); any other type or an
empty list reads as "No findings were recorded." for that card; the 8,000-character cap holds. Real boards and git, as in
test_kanban_delivery_review_return.py, whose fixtures and helpers these tests use."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from tests.hermes_cli.test_kanban_delivery import board  # noqa: F401  (board is a fixture)
from tests.hermes_cli.test_kanban_delivery_auto_merge import _done, _reviews, armed  # noqa: F401  (armed is a fixture)
from tests.hermes_cli.test_kanban_delivery_publish_step import _tick
from tests.hermes_cli.test_kanban_delivery_review_cards import _cards, _raw, world  # noqa: F401  (world is a fixture)
from tests.hermes_cli.test_kanban_delivery_review_return import CONTINUED, _ready, _returned

NONE = "No findings were recorded."
MARKER = "The findings each returned review card's latest run recorded:\n"
CAP = 8000


def _store(db, card, started, metadata):
    """A finished run of ``card`` whose metadata column holds exactly ``metadata`` (a Python value, JSON-encoded;
    None stores NULL)."""
    _raw(db, "INSERT INTO task_runs (task_id, profile, status, outcome, started_at, ended_at, metadata) "
         "VALUES (?, 'raphael-verifier', 'done', 'completed', ?, ?, ?)",
         card, started, started + 1, None if metadata is None else json.dumps(metadata))


def _returning(armed, runs, lenses=None, monkeypatch=None):
    """H's review cards all done, each requesting changes. ``runs`` maps a responsibility to its runs' metadata
    (oldest first); a card absent from it has no run. One tick returns the work. Gives (kb, db, tid, cards, card),
    ``card`` being the one continuation card, or None when none was made."""
    kb, root, repo, gh = armed
    db = kb.kanban_db_path()
    if lenses:
        from hermes_cli import kanban_delivery

        monkeypatch.setattr(kanban_delivery, "_LENSES", {2: lenses})
    tid, head = _ready(armed)
    _tick(kb)
    cards = {card["responsibility"]: card["id"] for card in _cards(kb)}
    for responsibility, metadatas in runs.items():
        for started, metadata in enumerate(metadatas, 100):
            _store(db, cards[responsibility], started, metadata)
    _done(db)
    _reviews(gh, *[("CHANGES_REQUESTED", head, card) for card in cards.values()])
    _tick(kb)
    found = _raw(db, CONTINUED, tid)
    return kb, db, tid, cards, (found[0] if found else None)


def _section(card):
    return card["body"].split(MARKER, 1)[1]


def _read(monkeypatch, **metadata_by_card):
    """``_findings`` over cards whose latest run carries the given metadata (a SimpleNamespace stands for the run;
    ``None`` for a card with no run), with no board."""
    from hermes_cli import kanban_delivery

    runs = {name: None if meta is _NO_RUN else SimpleNamespace(metadata=meta) for name, meta in metadata_by_card.items()}
    monkeypatch.setattr(kanban_delivery.kb, "latest_run", lambda conn, card: runs[card])
    return kanban_delivery._findings(None, list(runs))


_NO_RUN = object()


def test_review_finding_recorded_as_finding_reaches_the_return_card(armed):
    """Card 594's shape: the review card recorded its paths and correction under the key ``finding``."""
    kb, db, tid, cards, card = _returning(armed, {"R12": [{"finding": "hermes_cli/owner_project_review.py: "
                                                                       "validate the plan before the review"}]})

    assert _section(card) == (f"Review card {cards['R12']}:\n"
                              "hermes_cli/owner_project_review.py: validate the plan before the review")
    assert NONE not in card["body"]
    assert [payload["cards"] for payload in _returned(kb, tid)] == [[cards["R12"]]]


def test_a_finding_object_reads_as_one_sorted_json_line(armed):
    kb, db, tid, cards, card = _returning(armed, {"R12": [{"finding": {"problem": "no check", "path": "a.py",
                                                                         "severity": "high"}}]})

    assert _section(card) == (f"Review card {cards['R12']}:\n"
                              '{"path": "a.py", "problem": "no check", "severity": "high"}')


def test_a_finding_list_reads_one_line_per_item(armed):
    kb, db, tid, cards, card = _returning(armed, {"R12": [{"finding": ["a.py: first", {"z": 1, "a": 2}]}]})

    assert _section(card) == f'Review card {cards["R12"]}:\na.py: first\n{{"a": 2, "z": 1}}'


def test_findings_key_still_wins(armed):
    """A record with both keys carries ``findings`` only, even when ``findings`` is empty."""
    kb, db, tid, cards, card = _returning(armed, {"R12": [{"findings": ["from findings"], "finding": "from finding"}]})

    assert _section(card) == f"Review card {cards['R12']}:\nfrom findings"
    assert "from finding" not in card["body"].replace("from findings", "")


@pytest.mark.parametrize("findings, line", [([], NONE), ("", ""), ({}, "{}"), (None, NONE), (5, NONE), (True, NONE)],
                         ids=["empty_list", "empty_string", "empty_object", "null", "int", "bool"])
def test_an_empty_or_unusable_findings_key_still_wins_over_finding(monkeypatch, findings, line):
    """``findings`` present wins, even when its value is unusable: the card never falls back to ``finding``."""
    assert _read(monkeypatch, R1={"findings": findings, "finding": "from finding"}) == f"Review card R1:\n{line}"


def test_a_record_stored_by_the_previous_version_reads_as_before(armed):
    """A run that recorded only ``findings`` (text, then an object), beside other metadata keys, reads as it did."""
    metadata = {"worker_session_id": "session-1", "findings": ["src/impl/feature.py: validate the input",
                                                               {"severity": "high", "problem": "no check"}]}
    kb, db, tid, cards, card = _returning(armed, {"R12": [{"findings": ["an older finding"]}, metadata]})

    assert _section(card) == (f"Review card {cards['R12']}:\nsrc/impl/feature.py: validate the input\n"
                              '{"problem": "no check", "severity": "high"}')


def test_a_findings_string_and_a_findings_object_read_as_before(monkeypatch):
    assert _read(monkeypatch, R1={"findings": "plain"}, R2={"findings": {"b": 1, "a": 2}}) == (
        'Review card R1:\nplain\nReview card R2:\n{"a": 2, "b": 1}')


def test_neither_key_reads_as_no_findings(armed):
    kb, db, tid, cards, card = _returning(armed, {"R12": [{"worker_session_id": "session-1", "summary": "ok"}]})

    assert _section(card) == f"Review card {cards['R12']}:\n{NONE}"


@pytest.mark.parametrize("metadata", [{}, {"findings": None}, {"finding": None}, {"finding": []}, {"findings": []}],
                         ids=["no_keys", "findings_null", "finding_null", "finding_empty_list", "findings_empty_list"])
def test_a_null_or_empty_list_record_is_named_as_no_findings(monkeypatch, metadata):
    assert _read(monkeypatch, R1=metadata) == f"Review card R1:\n{NONE}"


@pytest.mark.parametrize("key", ["finding", "findings"])
@pytest.mark.parametrize("value, line", [("", ""), ({}, "{}")], ids=["empty_string", "empty_object"])
def test_an_empty_string_or_object_is_rendered_not_replaced_by_no_findings(monkeypatch, key, value, line):
    """The value is valid at the key level: an empty string is the literal empty text, ``{}`` is one JSON line."""
    assert _read(monkeypatch, R1={key: value}) == f"Review card R1:\n{line}"


@pytest.mark.parametrize("key", ["findings", "finding"])
def test_a_list_with_a_nested_list_entry_keeps_both_entries_on_the_continuation_card(armed, key):
    """The dispatcher case of the review: ``[["a.py", "make the check strict"], "control"]`` copies both entries."""
    kb, db, tid, cards, card = _returning(armed, {"R12": [{key: [["a.py", "make the check strict"], "control"]}]})

    assert _section(card) == f'Review card {cards["R12"]}:\n["a.py", "make the check strict"]\ncontrol'
    assert NONE not in card["body"]
    assert [payload["cards"] for payload in _returned(kb, tid)] == [[cards["R12"]]]


@pytest.mark.parametrize("key", ["findings", "finding"])
@pytest.mark.parametrize("value, line", [("", ""), ({}, "{}"), ([], NONE), (None, NONE), (5, NONE), (True, NONE)],
                         ids=["empty_string", "empty_object", "empty_list", "null", "int", "bool"])
def test_an_empty_or_scalar_value_on_the_continuation_card(armed, key, value, line):
    kb, db, tid, cards, card = _returning(armed, {"R12": [{key: value}]})

    assert _section(card) == f"Review card {cards['R12']}:\n{line}"
    assert [payload["cards"] for payload in _returned(kb, tid)] == [[cards["R12"]]]


@pytest.mark.parametrize("key", ["findings", "finding"])
def test_multibyte_and_nul_entries_of_a_list_reach_the_continuation_card(armed, key):
    kb, db, tid, cards, card = _returning(armed, {"R12": [{key: ["é€😀 nul\x00in", {"k": "é\x00"}, ["é"]]}]})

    assert _section(card) == (f'Review card {cards["R12"]}:\né€😀 nul\x00in\n{{"k": "\\u00e9\\u0000"}}\n["\\u00e9"]')


def test_cap_of_8000_characters_holds(armed):
    """A finding recorded under ``finding`` is cut at 8,000 characters in all, its card's header included."""
    kb, db, tid, cards, card = _returning(armed, {"R12": [{"finding": "¶" * 9000}]})

    assert len(_section(card)) == CAP
    assert _section(card).startswith(f"Review card {cards['R12']}:\n¶") and set(_section(card)[-100:]) == {"¶"}


def test_the_cap_counts_characters_of_multibyte_text_not_bytes(monkeypatch):
    text = _read(monkeypatch, R1={"finding": "é€😀" * 4000})

    assert len(text) == CAP and len(text.encode()) > CAP and text.startswith("Review card R1:\né€😀")


@pytest.mark.parametrize("size", [CAP - len("Review card R1:\n") - 1, CAP - len("Review card R1:\n"),
                                  CAP - len("Review card R1:\n") + 1])
def test_the_cap_cuts_exactly_at_its_edge(monkeypatch, size):
    text = _read(monkeypatch, R1={"finding": "x" * size})

    assert len(text) == min(len("Review card R1:\n") + size, CAP)


def test_a_second_card_is_cut_whole_when_the_first_fills_the_cap(monkeypatch):
    text = _read(monkeypatch, R1={"finding": "x" * 9000}, R2={"finding": "second"})

    assert len(text) == CAP and "R2" not in text


@pytest.mark.parametrize("text", ["tab\tand\nnewline\n\n", "nul\x00inside", "\x00", "é€😀 multibyte", "mixed\x00é "])
def test_multibyte_and_nul_text_reaches_the_return_card_as_recorded(armed, text):
    kb, db, tid, cards, card = _returning(armed, {"R12": [{"finding": text}]})

    assert _section(card) == f"Review card {cards['R12']}:\n{text}"


@pytest.mark.parametrize("metadata", [
    [{"findings": "in a list"}], "a string", 7, 1.5, True, None, {"findings": 5}, {"findings": 1.5},
    {"findings": True}, {"finding": 5}, {"finding": 1.5}, {"finding": False}, {"finding": True},
    {"findings": 0}, {"finding": -3},
], ids=["list", "string", "int", "float", "bool", "null", "findings_int", "findings_float", "findings_bool",
        "finding_int", "finding_float", "finding_false", "finding_true", "findings_zero", "finding_negative"])
def test_unlisted_metadata_type_reads_as_no_findings(armed, metadata):
    """Metadata that is not a dict, or a value of a type none of missing/string/list/object: that card reads as
    "No findings were recorded."; the continuation is made all the same."""
    kb, db, tid, cards, card = _returning(armed, {"R12": [metadata]})

    assert _section(card) == f"Review card {cards['R12']}:\n{NONE}"
    assert [payload["cards"] for payload in _returned(kb, tid)] == [[cards["R12"]]]


def test_unlisted_metadata_type_reads_as_no_findings_when_there_is_no_run(armed):
    kb, db, tid, cards, card = _returning(armed, {})

    assert not _raw(db, "SELECT 1 FROM task_runs WHERE task_id = ?", cards["R12"])
    assert _section(card) == f"Review card {cards['R12']}:\n{NONE}"


def test_unlisted_metadata_type_reads_as_no_findings_for_a_metadata_that_is_not_json(armed):
    kb, root, repo, gh = armed
    db = kb.kanban_db_path()
    tid, head = _ready(armed)
    _tick(kb)
    cards = {card["responsibility"]: card["id"] for card in _cards(kb)}
    _raw(db, "INSERT INTO task_runs (task_id, profile, status, outcome, started_at, ended_at, metadata) "
         "VALUES (?, 'raphael-verifier', 'done', 'completed', 100, 101, '{not json')", cards["R12"])
    _done(db)
    _reviews(gh, *[("CHANGES_REQUESTED", head, card) for card in cards.values()])
    _tick(kb)

    (card,) = _raw(db, CONTINUED, tid)
    assert _section(card) == f"Review card {cards['R12']}:\n{NONE}"


@pytest.mark.parametrize("key", ["findings", "finding"])
@pytest.mark.parametrize("item, line", [(5, "5"), (1.5, "1.5"), (True, "true"), (None, "null"), (0, "0"), (-3, "-3"),
                                        ([], "[]"), (["nested", 1], '["nested", 1]'), ({}, "{}"), ("", ""),
                                        ({"b": 1, "a": [2]}, '{"a": [2], "b": 1}')],
                         ids=["int", "float", "true", "null", "zero", "negative", "empty_list", "nested_list",
                              "empty_object", "empty_string", "object"])
def test_every_list_entry_is_kept_in_order_as_text_or_sorted_json(monkeypatch, key, item, line):
    assert _read(monkeypatch, R1={key: ["first", item, "last"]}) == f"Review card R1:\nfirst\n{line}\nlast"


def test_the_latest_run_decides_and_an_older_run_never_shows(armed):
    kb, db, tid, cards, card = _returning(armed, {"R12": [{"finding": "older"}, {"finding": "latest"}]})

    assert _section(card) == f"Review card {cards['R12']}:\nlatest"


def test_several_review_cards_each_give_their_findings_once_in_a_stable_order_naming_the_review(armed, monkeypatch):
    """Both review cards' findings (one under ``finding``, one under ``findings``) appear once each, in the order of
    the lenses; a third card with no run is named as having none, not skipped."""
    lenses = {"R12": "security", "R15": "correctness and security", "R16": "tests"}
    kb, db, tid, cards, card = _returning(
        armed, {"R12": [{"finding": "from the first review"}], "R15": [{"findings": ["from the second review"]}]},
        lenses, monkeypatch)

    assert len(cards) == 3
    assert [payload["cards"] for payload in _returned(kb, tid)] == [[cards["R12"], cards["R15"], cards["R16"]]]
    assert _section(card) == (f"Review card {cards['R12']}:\nfrom the first review\n"
                              f"Review card {cards['R15']}:\nfrom the second review\n"
                              f"Review card {cards['R16']}:\n{NONE}")
    for text in ("from the first review", "from the second review", NONE):
        assert card["body"].count(text) == 1
    first = card["body"]

    _tick(kb)

    assert [row["body"] for row in _raw(db, CONTINUED, tid)] == [first]


def test_a_review_card_that_returned_no_changes_is_not_named(armed, monkeypatch):
    """Only the cards that requested changes are in the return; the approving one is not listed."""
    lenses = {"R12": "security", "R15": "correctness and security"}
    kb, root, repo, gh = armed
    db = kb.kanban_db_path()
    from hermes_cli import kanban_delivery

    monkeypatch.setattr(kanban_delivery, "_LENSES", {2: lenses})
    tid, head = _ready(armed)
    _tick(kb)
    cards = {card["responsibility"]: card["id"] for card in _cards(kb)}
    _store(db, cards["R12"], 100, {"finding": "fix this"})
    _store(db, cards["R15"], 100, {"finding": "approved card text"})
    _done(db)
    _reviews(gh, ("CHANGES_REQUESTED", head, cards["R12"]), ("APPROVED", head, cards["R15"]))
    _tick(kb)

    (card,) = _raw(db, CONTINUED, tid)
    assert _section(card) == f"Review card {cards['R12']}:\nfix this"


def test_a_read_that_raises_leaves_no_record_and_no_card_and_the_next_pass_returns_once(armed, monkeypatch):
    from hermes_cli import kanban_delivery

    kb, root, repo, gh = armed
    db = kb.kanban_db_path()
    tid, head = _ready(armed)
    _tick(kb)
    cards = {card["responsibility"]: card["id"] for card in _cards(kb)}
    _store(db, cards["R12"], 100, {"finding": "text"})
    _done(db)
    _reviews(gh, *[("CHANGES_REQUESTED", head, card) for card in cards.values()])
    latest_run, calls = kanban_delivery.kb.latest_run, []

    def failing(conn, task_id):
        if task_id in cards.values():
            calls.append(task_id)
            raise RuntimeError("the read failed")
        return latest_run(conn, task_id)

    monkeypatch.setattr(kanban_delivery.kb, "latest_run", failing)

    _tick(kb)

    assert calls and (_raw(db, CONTINUED, tid), _returned(kb, tid)) == ([], [])
    monkeypatch.setattr(kanban_delivery.kb, "latest_run", latest_run)
    _tick(kb)
    _tick(kb)
    (card,) = _raw(db, CONTINUED, tid)
    assert len(_returned(kb, tid)) == 1 and _section(card) == f"Review card {cards['R12']}:\ntext"
