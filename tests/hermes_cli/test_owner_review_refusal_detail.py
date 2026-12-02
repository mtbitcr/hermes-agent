"""Every limit is told to the reviewer, and every harvest refusal logs its reason without worker text."""

from __future__ import annotations

import json
import logging
import time

import pytest
import yaml

from hermes_cli import kanban_db, owner_portfolio_review as portfolio, owner_project_review as review
from hermes_cli import owner_project_review_refusal as refusal, owner_project_summary as summary, projects_db
from tests.hermes_cli.test_owner_portfolio_review import _waiting_pair
from tests.hermes_cli.test_owner_project_review_result import NOW, _quiet_project, _suggestion, root  # noqa: F401

SUMMARIES = "project-summaries"
DAY = "2026-11-09"
MARKER = "Zebra"


def _summaries():
    return kanban_db.connect_closing(kanban_db.kanban_db_path(board=SUMMARIES), board=SUMMARIES)


def _project_board(project):
    return kanban_db.connect_closing(kanban_db.kanban_db_path(board=project.board_slug), board=project.board_slug)


def _comment_on_work(project):
    with _project_board(project) as board:
        task = board.execute("SELECT id FROM tasks WHERE task_kind='work'").fetchone()[0]
        kanban_db.add_comment(board, task, "default", "The room is chosen.")
    return task


def _review_task(project):
    with _summaries() as board:
        return board.execute(
            "SELECT id, body FROM tasks WHERE idempotency_key=?", (f"project-review:{project.id}:{DAY}:0",),
        ).fetchone()


def _complete(task_id, metadata):
    with _summaries() as board:
        assert kanban_db.claim_task(board, task_id) is not None
        assert kanban_db.complete_task(board, task_id, summary="Reviewed.", metadata=metadata)


def _payload(**summary_changes):
    value = {
        "summary": {"outcome": "The meeting has a room.", "next_action": "Book the chosen room.", "owner_decision": None},
        "brief": {"headline": "The room is chosen.", "what_changed": "Book the room now has a chosen room.",
                  "next_step": "Book the chosen room.", "needs_you": None},
        "classification": [], "proposed_closures": [],
    }
    value["summary"].update(summary_changes)
    return value


def _marked(length):
    return (MARKER * length)[:length]


def test_the_review_task_names_the_summary_limits(root, monkeypatch):
    project = _quiet_project(root)
    monkeypatch.setattr(time, "time", lambda: NOW)
    _comment_on_work(project)
    assert review.review_tick(NOW) == 1
    body = _review_task(project)["body"]
    limits, brief = summary._TEXT_LIMITS, review._BRIEF_LIMITS
    assert f"outcome has at most {limits['outcome']} characters" in body
    assert f"next_action at most {limits['next_action']}" in body
    assert (f"headline has at most {brief['headline']}, what_changed {brief['what_changed']}, "
            f"next_step {brief['next_step']}, needs_you {brief['needs_you']}") in body
    assert f"The reason has at most {review._CLOSURE_REASON_LIMIT} characters" in body


def test_a_long_summary_is_refused_with_every_breach_and_the_log_names_them(root, monkeypatch, caplog):
    project = _quiet_project(root)
    monkeypatch.setattr(time, "time", lambda: NOW)
    _comment_on_work(project)
    with projects_db.connect_closing(root / "projects.db") as registry:
        previous = projects_db.get_project_summary(registry, project.id)
    assert review.review_tick(NOW) == 1
    _complete(_review_task(project)["id"], {"project_review": _payload(outcome=_marked(412), next_action=_marked(457))})
    with caplog.at_level(logging.WARNING, logger="hermes_cli.owner_project_review"):
        assert review.review_tick(NOW + 1) == 0
    with projects_db.connect_closing(root / "projects.db") as registry:
        assert projects_db.get_project_summary(registry, project.id) == previous
        assert projects_db.get_project_review_brief(registry, project.id) is None
        failures = registry.execute(
            "SELECT failures FROM project_review_state WHERE project_id=?", (project.id,),
        ).fetchone()[0]
    assert failures == 1
    [line] = [text for text in caplog.text.splitlines() if "refused Project" in text]
    assert f"Project {project.id} task " in line
    assert "(review_text_length_invalid)" in line
    assert f"day={DAY} failures=1" in line
    assert "fields=summary.outcome:length:412/400,summary.next_action:length:457/240" in line
    assert MARKER not in caplog.text


def test_a_coverage_refusal_logs_the_missing_and_extra_items(root, monkeypatch, caplog):
    project = _quiet_project(root)
    monkeypatch.setattr(time, "time", lambda: NOW)
    work = _comment_on_work(project)
    with _project_board(project) as board:
        suggestion = _suggestion(board, project)
    assert review.review_tick(NOW) == 1
    invented = "Invented-marker-item"
    value = _payload()
    value["classification"] = [
        {"item": work, "class": "current", "evidence": [f"tasks:{work}"]},
        {"item": invented, "class": "current", "evidence": []},
    ]
    _complete(_review_task(project)["id"], {"project_review": value})
    with caplog.at_level(logging.WARNING, logger="hermes_cli.owner_project_review"):
        assert review.review_tick(NOW + 1) == 0
    [line] = [text for text in caplog.text.splitlines() if "refused Project" in text]
    assert "(review_class_coverage_invalid)" in line
    assert f"missing={suggestion}" in line
    assert f"extra={work}" in line
    assert "extra_other=1" in line
    assert invented not in caplog.text


def _portfolio_on(root, *projects):
    (root / "config.yaml").write_text(yaml.safe_dump({"owner_review": {
        "enabled": True, "allowlist": [project.id for project in projects], "portfolio": True,
    }}))


def _finish_portfolio(result):
    with _summaries() as board:
        task_id = board.execute(
            "SELECT id FROM tasks WHERE idempotency_key=?", (f"project-review:portfolio:{DAY}:0",),
        ).fetchone()[0]
    _complete(task_id, {"portfolio_review": result})


def test_a_refused_portfolio_line_is_logged_with_its_code_and_position(root, monkeypatch, caplog):
    first, second = _waiting_pair(root)
    _portfolio_on(root, first, second)
    assert review.review_tick(NOW) == 1
    long_line = "Meeting Plan: " + _marked(199)
    assert len(long_line) == 213
    _finish_portfolio({"conflicts": [], "priorities": ["Meeting Plan: Book the room.", long_line], "shared_blockers": []})
    with caplog.at_level(logging.WARNING, logger="hermes_cli.owner_project_review"):
        assert review.review_tick(NOW + 1) == 0
    [line] = [text for text in caplog.text.splitlines() if "portfolio_result_refused" in text]
    assert "portfolio_result_refused (portfolio_result_text_invalid)" in line
    assert f"day={DAY} task=" in line
    assert "lines=priorities[1]:length:213/200" in line
    assert MARKER not in caplog.text
    with projects_db.connect_closing(root / "projects.db") as registry:
        assert projects_db.get_portfolio_review_brief(registry, DAY) is None


def test_the_gateway_readers_follow_the_portfolio_limits(root, monkeypatch):
    from gateway.platforms.api_server_owner_projects import _portfolio_view

    first, second = _waiting_pair(root)
    _portfolio_on(root, first, second)
    monkeypatch.setattr(portfolio, "_ITEM_LIMIT", 250, raising=False)
    assert review.review_tick(NOW) == 1
    line = "Meeting Plan: " + _marked(216)
    assert len(line) == 230
    _finish_portfolio({"conflicts": [], "priorities": [line], "shared_blockers": []})
    assert review.review_tick(NOW + 1) == 0
    with projects_db.connect_closing(root / "projects.db") as registry:
        assert projects_db.get_portfolio_review_brief(registry, DAY)["priorities"] == [line]
    view = _portfolio_view(
        [{"project_id": item.id, "slug": item.slug, "name": item.name} for item in (first, second)]
    )
    assert view is not None
    assert view["priorities"] == [line]


# --- A claim that cites a reference outside the frozen input names its item and class ---

EVIDENCE = "review_class_evidence_invalid"
COVERAGE = "review_class_coverage_invalid"
REASON = "a reference was outside the frozen input"
REJECTED = "tasks:Quokka-ghost-7731"
KNOWN = "sug-known-1"
OTHER = "task-other-2"
LEAD_IN = "Your last result for this date was refused: "


def _sources(*, suggestions=(KNOWN,), tasks=(OTHER,), decisions=()):
    return {
        "suggestions": [{"id": item} for item in suggestions], "decisions": list(decisions),
        "tasks": [{"id": item} for item in tasks], "earlier_reviews": [], "proposals": [],
    }


def _claim(item=KNOWN, cls="current", evidence=None):
    return {"item": item, "class": cls, "evidence": [f"suggestions:{KNOWN}"] if evidence is None else evidence}


def _refuse(claims, sources=None):
    with pytest.raises(review.ReviewRefused) as caught:
        refusal.claim_coverage(sources or _sources(), claims, review._REVIEW_CLASSES, review.ReviewRefused)
    return caught.value


def test_valid_evidence_is_accepted_and_empty_evidence_too():
    for evidence in ([f"suggestions:{KNOWN}"], [f"tasks:{OTHER}", f"suggestions:{KNOWN}"], []):
        expected, by_item, references = refusal.claim_coverage(
            _sources(), [_claim(evidence=evidence)], review._REVIEW_CLASSES, review.ReviewRefused)
        assert expected == {KNOWN} and set(by_item) == {KNOWN}
        assert f"suggestions:{KNOWN}" in references


@pytest.mark.parametrize("evidence", [
    [REJECTED], [f"suggestions:{KNOWN}", REJECTED], [REJECTED, f"suggestions:{KNOWN}"],
    ["tasks:Quokka\x00ghost"], ["tasks:Quokka-ghost-é中"], [""], [f"suggestions:{OTHER}"],
])
def test_a_reference_outside_the_input_is_refused_with_item_class_and_fixed_reason(evidence):
    exc = _refuse([_claim(evidence=evidence)])
    assert exc.code == EVIDENCE
    assert exc.detail == {"item": KNOWN, "class": "current", "reason": REASON}
    for ref in evidence:
        assert not ref or ref not in repr(exc.detail)
    assert refusal.refusal_tokens(exc.code, exc.detail) == ""


def test_the_named_refusal_keeps_each_accepted_class():
    for cls in sorted(review._REVIEW_CLASSES):
        assert _refuse([_claim(cls=cls, evidence=[REJECTED])]).detail["class"] == cls


def test_an_unknown_item_gets_the_generic_empty_detail():
    for item in ("Invented-marker-item", "", "sug-known-1 ", "\x00", "café-中", OTHER + "x"):
        exc = _refuse([_claim(item=item, evidence=[REJECTED])])
        assert (exc.code, exc.detail) == (EVIDENCE, {})
        assert not item or item not in str(exc.detail)


def test_the_missing_item_coverage_refusal_is_unchanged():
    exc = _refuse([])
    assert (exc.code, exc.detail) == (COVERAGE, {"missing": [KNOWN], "extra": [], "extra_other": 0})
    exc = _refuse([_claim(), _claim(item=OTHER)])
    assert (exc.code, exc.detail) == (COVERAGE, {"missing": [], "extra": [OTHER], "extra_other": 0})
    exc = _refuse([_claim(), _claim(item="Invented-marker-item")], _sources(tasks=()))
    assert (exc.code, exc.detail) == (COVERAGE, {"missing": [], "extra": [], "extra_other": 1})
    assert refusal.refusal_tokens(exc.code, exc.detail) == "missing=none extra=none extra_other=1"


@pytest.mark.parametrize("claims", ["not a list", {"item": KNOWN}, None, 5])
def test_a_claim_list_that_is_no_list_keeps_its_own_refusal(claims):
    exc = _refuse(claims)
    assert (exc.code, exc.detail) == ("review_class_list_invalid", {})



@pytest.mark.parametrize("claims", [
    [None], ["text"], [[KNOWN, "current", [REJECTED]]],
    [{"item": KNOWN, "class": "current"}],
    [{"item": KNOWN, "evidence": [REJECTED]}],
    [{"class": "current", "evidence": [REJECTED]}],
    [{"item": KNOWN, "class": "current", "evidence": [REJECTED], "note": "Quokka"}],
    [_claim(item=7, evidence=[REJECTED])],
    [_claim(item=None, evidence=[REJECTED])],
    [_claim(cls="unknown class", evidence=[REJECTED])],
    [_claim(cls=3, evidence=[REJECTED])],
    [_claim(cls=["current"], evidence=[REJECTED])],
    [_claim(cls=None, evidence=[REJECTED])],
    [_claim(evidence=REJECTED)],
    [_claim(evidence=(REJECTED,))],
    [_claim(evidence={REJECTED: 1})],
    [_claim(evidence=None) | {"evidence": None}],
    [_claim(evidence=[REJECTED, 5])],
    [_claim(evidence=[REJECTED, -1])],
    [_claim(evidence=[REJECTED, None])],
    [_claim(evidence=[REJECTED, [f"suggestions:{KNOWN}"]])],
    [_claim(evidence=[b"tasks:x", REJECTED])],
])
def test_other_invalid_claims_keep_the_generic_empty_detail(claims):
    exc = _refuse(claims)
    assert (exc.code, exc.detail) == (EVIDENCE, {})


def test_an_item_that_was_already_claimed_gets_no_named_detail():
    exc = _refuse([_claim(), _claim(evidence=[REJECTED])])
    assert (exc.code, exc.detail) == (EVIDENCE, {})
    exc = _refuse([_claim(evidence=[REJECTED]), _claim(evidence=[REJECTED])])
    assert (exc.code, exc.detail) == (EVIDENCE, {"item": KNOWN, "class": "current", "reason": REASON})
    exc = _refuse([_claim(), _claim(item=OTHER), _claim(item=OTHER, evidence=[REJECTED])], _sources())
    assert (exc.code, exc.detail) == (EVIDENCE, {})


def test_the_first_invalid_claim_decides_the_refusal_in_the_old_order():
    exc = _refuse([_claim(cls="unknown class"), _claim(evidence=[REJECTED])])
    assert exc.detail == {}
    exc = _refuse([_claim(evidence=[REJECTED]), _claim(cls="unknown class")])
    assert exc.detail == {"item": KNOWN, "class": "current", "reason": REASON}
    exc = _refuse([_claim(evidence=[REJECTED]), "text"])
    assert exc.detail["item"] == KNOWN


def test_a_decision_wait_item_and_a_multibyte_item_are_named_when_expected():
    sources = _sources(suggestions=("café-中",), decisions=[{"task_id": "wait-1"}])
    exc = _refuse([_claim(item="café-中", evidence=[REJECTED])], sources)
    assert exc.detail == {"item": "café-中", "class": "current", "reason": REASON}
    record = refusal.refusal_record(DAY, exc.code, exc.detail)
    assert record.isascii() and json.loads(record)["detail"] == exc.detail
    exc = _refuse([_claim(item="wait-1", cls="stale", evidence=[REJECTED])], sources)
    assert exc.detail == {"item": "wait-1", "class": "stale", "reason": REASON}


CAFE = "known-caf\u00e9-012"


def _stored_line(detail, day=DAY):
    return refusal.refusal_line({"last_refusal": refusal.refusal_record(day, EVIDENCE, detail)}, day)


def test_a_multibyte_item_is_named_in_storage_and_in_the_same_day_retry():
    exc = _refuse([_claim(item=CAFE, evidence=[REJECTED])], _sources(suggestions=(CAFE,)))
    assert exc.detail == {"item": CAFE, "class": "current", "reason": REASON}
    line = _stored_line(exc.detail)
    assert line == LEAD_IN + refusal.refusal_sentences(EVIDENCE, exc.detail)
    assert line.isascii() and line.isprintable() and "\n" not in line
    assert f'Item "known-caf\\u00e9-012", class current: {REASON}. Cite only references from the input.' in line
    assert line != LEAD_IN + refusal.refusal_sentences(EVIDENCE, {})
    assert REJECTED not in line and "Quokka" not in line
    stored = {"last_refusal": refusal.refusal_record(DAY, exc.code, exc.detail)}
    assert refusal.refusal_line(stored, "2026-11-10") == ""


@pytest.mark.parametrize("item", [CAFE, "café-中", "wait-\U0001f600", 'quote"d', "back\\slash", 'known-caf\\u00e9-012'])
def test_the_rendered_item_reads_back_as_the_item(item):
    sentence = refusal.refusal_sentences(EVIDENCE, {"item": item, "class": "current", "reason": REASON})
    assert sentence.isascii() and sentence.isprintable()
    assert sentence != refusal.refusal_sentences(EVIDENCE, {})
    head = sentence.split(f", class current: {REASON}.")[0].split("Item ", 1)[1]
    assert (json.loads(head) if head.startswith('"') else head) == item


def test_a_plain_ascii_item_is_rendered_as_before():
    sentence = refusal.refusal_sentences(EVIDENCE, {"item": KNOWN, "class": "current", "reason": REASON})
    assert f"Item {KNOWN}, class current: {REASON}." in sentence


@pytest.mark.parametrize("item", ["café\x00", "café\n", "caf\u00e9\u2028", "\ud800", "", " \x7f"])
def test_a_multibyte_item_with_control_or_empty_text_stays_generic_on_the_retry(item):
    detail = {"item": item, "class": "current", "reason": REASON}
    assert refusal.refusal_sentences(EVIDENCE, detail) == refusal.refusal_sentences(EVIDENCE, {})
    assert _stored_line(detail) in ("", LEAD_IN + refusal.refusal_sentences(EVIDENCE, {}))


def test_a_multibyte_class_stays_generic_on_the_retry():
    detail = {"item": CAFE, "class": "caf\u00e9", "reason": REASON}
    assert refusal.refusal_sentences(EVIDENCE, detail) == refusal.refusal_sentences(EVIDENCE, {})


def test_a_named_refusal_stored_by_the_previous_version_reads_back_named():
    stored = json.dumps({"date": DAY, "code": EVIDENCE, "detail": {"item": KNOWN, "class": "current", "reason": REASON}},
                        ensure_ascii=True, separators=(",", ":"))
    assert f"Item {KNOWN}, class current: {REASON}." in refusal.refusal_line({"last_refusal": stored}, DAY)
    stored = stored.replace(KNOWN, "known-caf\\u00e9-012")
    assert stored.isascii() and "Item " in refusal.refusal_line({"last_refusal": stored}, DAY)


class _Lookalike(str):
    """Equal to the frozen item and hashed like it, but with other text: stands for any claim item that is not the frozen one."""

    def __new__(cls, text, frozen):
        self = super().__new__(cls, text)
        self._frozen = frozen
        return self

    def __eq__(self, other):
        return other == self._frozen or str.__eq__(self, other)

    def __hash__(self):
        return hash(self._frozen)


def test_the_named_item_is_the_frozen_identifier_and_not_the_claim_text():
    claim = _claim(item=_Lookalike("Quokka-copied-text", KNOWN), evidence=[REJECTED])
    detail = refusal._outside_reference(claim, {KNOWN}, {}, review._REVIEW_CLASSES, set())
    assert detail == {"item": KNOWN, "class": "current", "reason": REASON}
    assert type(detail["item"]) is str and "Quokka" not in repr(detail)
    exc = _refuse([claim])
    assert type(exc.detail["item"]) is str and exc.detail["item"] == KNOWN
    assert "Quokka" not in json.dumps(exc.detail) and "Quokka" not in str(refusal.refusal_record(DAY, exc.code, exc.detail))


def test_the_retry_sentence_names_the_item_class_and_reason_only():
    detail = {"item": KNOWN, "class": "current", "reason": REASON}
    sentence = refusal.refusal_sentences(EVIDENCE, detail)
    assert sentence.startswith(f"The result was refused ({EVIDENCE}).")
    assert f"Item {KNOWN}, class current: {REASON}. Cite only references from the input." in sentence
    assert sentence.endswith(refusal._STILL_RUNNING)
    assert sentence != refusal.refusal_sentences(EVIDENCE, {})
    line = refusal.refusal_line({"last_refusal": refusal.refusal_record(DAY, EVIDENCE, detail)}, DAY)
    assert line == LEAD_IN + sentence
    assert refusal.refusal_line({"last_refusal": refusal.refusal_record(DAY, EVIDENCE, detail)}, "2026-11-10") == ""


def test_a_refusal_saved_by_the_previous_version_still_reads_as_the_generic_sentence():
    generic = refusal._SENTENCES[EVIDENCE]
    old = json.dumps({"date": DAY, "code": EVIDENCE, "detail": {}}, separators=(",", ":"))
    line = refusal.refusal_line({"last_refusal": old}, DAY)
    assert line == f"{LEAD_IN}The result was refused ({EVIDENCE}). {generic} {refusal._STILL_RUNNING}"
    assert refusal.refusal_sentences(EVIDENCE, None) == refusal.refusal_sentences(EVIDENCE, {})


@pytest.mark.parametrize("detail", [
    {"item": KNOWN}, {"item": KNOWN, "class": "current"},
    {"item": KNOWN, "class": "current", "reason": "another reason"},
    {"item": KNOWN, "class": "current", "reason": REASON, "extra": REJECTED},
    {"item": 5, "class": "current", "reason": REASON}, {"item": KNOWN, "class": None, "reason": REASON},
    {"item": None, "class": "current", "reason": REASON}, {"item": [KNOWN], "class": {}, "reason": REASON},
    {"item": "café\x00", "class": "current", "reason": REASON}, {"item": "", "class": "", "reason": REASON},
])
def test_a_stored_detail_of_another_shape_reads_as_the_generic_sentence_and_never_raises(detail):
    generic = refusal.refusal_sentences(EVIDENCE, {})
    stored = json.dumps({"date": DAY, "code": EVIDENCE, "detail": detail})
    assert refusal.refusal_sentences(EVIDENCE, detail) == generic
    assert refusal.refusal_line({"last_refusal": stored}, DAY) in ("", LEAD_IN + generic)


def test_the_named_detail_is_not_read_under_another_code():
    detail = {"item": KNOWN, "class": "current", "reason": REASON}
    assert refusal.refusal_sentences(COVERAGE, detail) == refusal.refusal_sentences(COVERAGE, {})
    assert refusal.refusal_tokens(COVERAGE, detail) == ""


def test_a_refused_outside_reference_is_stored_logged_and_told_without_the_reference(root, monkeypatch, caplog):
    project = _quiet_project(root)
    monkeypatch.setattr(time, "time", lambda: NOW)
    _comment_on_work(project)
    with _project_board(project) as board:
        suggestion = _suggestion(board, project)
    assert review.review_tick(NOW) == 1
    value = _payload()
    value["classification"] = [{"item": suggestion, "class": "current", "evidence": [REJECTED]}]
    _complete(_review_task(project)["id"], {"project_review": value})
    with caplog.at_level(logging.DEBUG):
        assert review.review_tick(NOW + 1) == 0
    detail = {"item": suggestion, "class": "current", "reason": REASON}
    with projects_db.connect_closing(root / "projects.db") as registry:
        stored = registry.execute(
            "SELECT last_refusal FROM project_review_state WHERE project_id=?", (project.id,)).fetchone()[0]
    assert json.loads(stored) == {"date": DAY, "code": EVIDENCE, "detail": detail}
    assert "Quokka" not in stored and REJECTED not in stored
    [line] = [text for text in caplog.text.splitlines() if "refused Project" in text]
    assert f"({EVIDENCE})" in line
    assert "Quokka" not in caplog.text and REJECTED not in caplog.text
    assert review.review_tick(NOW + 3600) == 0
    monkeypatch.setattr(time, "time", lambda: NOW + 1 + 3600)
    assert review.review_tick(NOW + 1 + 3600) == 1
    with _summaries() as board:
        body = board.execute(
            "SELECT body FROM tasks WHERE idempotency_key=?", (f"project-review:{project.id}:{DAY}:1",)).fetchone()[0]
    [retry] = [text for text in body.splitlines() if "refused" in text]
    assert retry == LEAD_IN + refusal.refusal_sentences(EVIDENCE, detail)
    assert suggestion in retry and "current" in retry
    assert "Quokka" not in body and REJECTED not in body
