"""``kanban_ask_owner`` offers the stop of one review finding (card 3b): real registry dispatch, real boards.

Each call here is refused; ``test_owner_questions_review_finding.py`` holds the worker's calls that ask the owner.
"""

from __future__ import annotations

import pytest

from hermes_cli.owner_questions import STOPS
from tests.hermes_cli.test_owner_questions_review_finding import _FINDING, _PARTS, _eligible_worker
from tests.tools.test_kanban_ask_owner import (  # noqa: F401  (caller and worker are fixtures)
    CHOICES, MODEL, REFUSED_CALLERS, TOOL, _dispatch, _every_row, caller, worker,
)

ASK = {"stop": "review_finding", "question": _FINDING, "choices": [], "words": "optional", "parts": _PARTS}


@pytest.mark.parametrize("caller", REFUSED_CALLERS, indirect=True)
def test_a_caller_the_design_options_tool_refuses_cannot_offer_the_stop(worker, caller):  # noqa: F811
    before = _every_row(worker.stores)
    refused, model = _dispatch(TOOL, ASK), _dispatch(MODEL, {})
    assert "error" in model and refused == {"error": model["error"].replace(MODEL, TOOL)}
    assert _every_row(worker.stores) == before


def test_no_handback_a_mixed_form_another_card_and_an_ended_run_are_refused(worker, monkeypatch):  # noqa: F811
    card, before = worker.mine.id, _every_row(worker.stores)
    assert _dispatch(TOOL, ASK) == {"error": (
        f"{TOOL}: task '{card}' cannot ask about a review finding: this run is not a review, and no review delivered "
        "findings back on the card"
    )}
    assert _every_row(worker.stores) == before

    run = _eligible_worker(worker, monkeypatch, "repair").current_run_id
    before = _every_row(worker.stores)
    for message, changes in {
        'the stop review_finding needs empty choices, the words "optional", no path and no paths': [
            *({"choices": given} for given in (CHOICES, None, {}, "", 0)),
            *({"words": given} for given in ("required", None, "")),
            {"path": "tests/test_form.py"}, {"path": ""}, {"paths": ["src/form.py"]}, {"paths": []},
        ],
        'the parts of a finding are "repair" and, only where they apply, "limit" and "scope"': [
            {"parts": given}
            for given in (None, {}, [], "repair", 0, {"limit": _PARTS["limit"]}, {**_PARTS, "stop": "release nothing."})
        ],
        "the parts are only for the stop review_finding": [
            {"stop": stop, "parts": given} for stop in (*STOPS, "pause", None) for given in (_PARTS, {})
        ],
        "the finding must be one line": [{"question": f"{_FINDING}\nIt also loses the first."}],
    }.items():
        for change in changes:
            assert _dispatch(TOOL, {**ASK, **change}) == {"error": f"{TOOL}: {message}"}, change
    for other in (worker.sibling.id, worker.foreign.id, worker.default_card.id):
        refused = _dispatch(TOOL, {**ASK, "task_id": other})["error"]
        assert refused.startswith(f"worker is scoped to task {card}; refusing to mutate {other}.")
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(run - 1))
    assert _dispatch(TOOL, ASK)["error"].endswith("it is not running, or this run is not its current run")
    monkeypatch.delenv("HERMES_KANBAN_RUN_ID")
    assert _dispatch(TOOL, ASK)["error"].startswith(f"{TOOL}: the worker's run id is required")
    assert _every_row(worker.stores) == before
