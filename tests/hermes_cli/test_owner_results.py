"""The owner's finished work: what a client that names ``owner_results_v1`` reads, and what stays hidden.

The five finished tasks and the source texts are the synthetic examples of the owner's file, word for word. Real
boards in a temporary home; the cards are finished through the kernel's own steps, and a record is written by hand only
where no step can make it. Each test that something stays out also holds something that must come through.
"""

from __future__ import annotations

import base64
import json
import re
import shutil
import sqlite3
import time
from contextlib import closing
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import pytest

from agent.prompt_builder import KANBAN_GUIDANCE
from hermes_cli import kanban_db, owner_results as results, owner_workspace as ow
from hermes_cli.kanban_work_items import work_item_keys
from hermes_cli.owner_planning_results import PLANNING_RESULTS_CAPABILITY
from hermes_cli.owner_questions import declare_owner_question
from hermes_cli.owner_text import check_owner_text
from hermes_constants import get_hermes_home
from plugins.kanban.dashboard import plugin_api
from tests.hermes_cli.test_kanban_work_items import _continued_by, _created
from tests.hermes_cli.test_owner_planning_results import (  # noqa: F401  (project is a fixture)
    _KEY,
    _board,
    _bodies,
    _bootstrap,
    _execute,
    project,
)
from tests.hermes_cli.test_owner_workspace import _commit_project_plan
from tools import kanban_tools

BIRTHDAY = (
    "Liebe Frau Huber, zum 70. Geburtstag gratulieren wir Ihnen von Herzen! Herzlichen Dank für Ihre Treue als "
    "Stammgast – es ist uns eine große Freude, Sie bei uns begrüßen zu dürfen. Wir wünschen Ihnen einen "
    "wunderschönen Tag, Gesundheit und alles Gute für das neue Lebensjahr."
)

PRICE_LIST = (
    "Made a German price list for Cafe Anna as one A4 PDF plus an editable text copy. All 9 source items and prices "
    "match line by line. I could not open the PDF in a viewer, so please open it once before printing."
)
PRICE_LIST_LIMITS = [
    "PDF written by hand as plain PDF code because no file or PDF tools were available. Checked by arithmetic on the "
    "stored file size (2368 bytes, matches the plan), not by opening it in a viewer or on paper",
    "A4 fit, no cut-off text and no page split are by design (one page, text well inside the margins), not by test",
]

FIRST_FLYER = (
    "The A5 flyer (one side, German) and its editable text are done. I could not open the PDF in a viewer, so please "
    "look at it once before printing."
)
FIRST_FLYER_CHECKS = [
    "Confirm that 6,00 is the final price and that the offer is really starting. The price list does not show it and "
    "the cost check in the plan is still open.",
    "The exact address and any contact details are not in the project material. The flyer only says Wien, 2. Bezirk. "
    "The district comes from the task, not from the price list.",
    "Spelling Cafe Anna is taken from the price list. Confirm that it is the spelling you want. Some people would "
    "write Café.",
    "Start date: none is on the flyer. If the offer begins on a set date, add it.",
    "Allergens are not on the flyer. Confirm that none are required on a flyer.",
    "The flyer has no photo or logo. A logo can be added if you supply one.",
]
FIRST_FLYER_LIMITS = [
    "The PDF was written by hand as plain PDF code. I checked its internal index by reading the file back. I did not "
    "open it in a viewer or print it, so A5 fit and no cut-off text is by design, not by test.",
    "Text is in the standard Helvetica font, black on white, with a border about 10 mm from the edge. It should read "
    "well in black and white.",
]
FIRST_FLYER_PRIVATE = {
    "use_attachments": ["Fruehstuecksflyer-Cafe-Anna-final.pdf (id 16)", "Fruehstuecksflyer-Cafe-Anna.txt (id 14)"],
    "ignore_attachments": [
        "id 13 and id 15 are earlier PDF copies with a wrong internal index. They may not open in every viewer. "
        "I could not delete them.",
    ],
    "price_sources": {
        "6,00 EUR Fruehstueck mit Ei": "Suggested price (range 5,90 to 6,50) from the offer and trial plan task.",
    },
}

REVISED_FLYER = (
    "New A5 flyer (one side, German) with its editable text is done: Frühstück mit Ei at 4,90 €, Montag bis Samstag, "
    "8 bis 11 Uhr, offer contents unchanged. Words went from 40 to 30 (about a quarter fewer, not half, because the "
    "required parts alone are about 23 words). I could not open the PDF in a viewer, so please look at it once before "
    'printing. Use the two files ending "v2-final" (ids 19 and 20). Ids 17 and 18 are earlier copies of mine that I '
    "could not delete; please ignore them. The earlier flyer is unchanged."
)
EGG_QUESTION = (
    "Confirm that 4,90 is the price of the breakfast WITH egg. Today the price list has the breakfast without egg at "
    "4,50 and the egg at 1,80, so 4,90 with egg would be only 0,40 above the small breakfast. If you meant the small "
    "breakfast without egg, the flyer contents must change; I did not change them."
)
REVISED_FLYER_CHECKS = [
    EGG_QUESTION,
    "The other documents (price list, window, menu and online texts) still show 4,50 and 6,00 and need your decision.",
    "Address and contact details: only 'Wien, 2. Bezirk' is known; no street, phone or web address was invented.",
    "Spelling Cafe Anna (not Café) is taken from the price list.",
    "No start date is on the flyer.",
]
REVISED_FLYER_LIMITS = [
    "The PDF was written by hand as plain PDF code. I checked by calculation that the internal index and stored length "
    "match (file size 1249 bytes) and that every line fits inside the border. I did not open it in a viewer or print "
    "it, so A5 fit and no cut-off text are by calculation, not by test.",
    "Standard Helvetica, black on white, frame about 10 mm from the page edge, no grey or colour, so it should read "
    "well in black and white.",
    "German checked by reading only, not by a native speaker.",
]
REVISED_FLYER_PRIVATE = {
    "use_attachments": [
        "Fruehstuecksflyer-Cafe-Anna-v2-final.pdf (id 19)", "Fruehstuecksflyer-Cafe-Anna-v2-final.txt (id 20)",
    ],
    "ignore_attachments": ["id 17 and id 18: earlier copies with a different closing line; could not be deleted"],
    "word_count": {"old_flyer": 40, "new_flyer": 30},
}

CAKE_FILE = "Your cake calculator is ready: kuchenrechner.html."
CAKE_NOTE = "\n\n".join((
    "Save the file and double-click it. It opens in your browser. You do not need to install anything or be online.",
    "Type the number of people, and the page shows which cakes to order.",
    "In this page, a small cake feeds 8 people and a big cake feeds 16. I found no record that these numbers came from "
    "you, so please treat them as an assumption. If your cakes are different, tell me and I will have the numbers "
    "changed.",
    "The page is not on the internet yet.",
    "You tried 20 and 30 people yourself. We checked other numbers only by reading through the calculation, not by "
    "trying them.",
))
CAKE_PRIVATE = {
    "check_basis": {
        "task": "t_32c90c89",
        "outcome": "accepted_by_owner_with_remaining_tests_waived",
        "independent_browser_pass": False,
        "owner_tested": ["20 people", "30 people", "computer", "phone width"],
        "not_tested": ["other numbers and wrong entries typed into the page", "use without internet"],
    },
    "cake_sizes": {"small": 8, "big": 16, "origin": "Stated in project specification t_135e2107."},
}

PRICES = (
    "Semmel  0,60\nKornspitz  0,90\nWeiches Ei  1,80\nEierspeise aus drei Eiern  4,90\n"
    "Frühstück klein (2 Semmeln, Butter, Marmelade, Kaffee)  4,50\nMarillenkuchen  3,80\nTopfenstrudel  4,20\n"
    "Verlängerter  3,10\nMelange  3,40"
)
FLYER_TEXT = (
    "CAFE ANNA\nWien, 2. Bezirk\n\nFrühstück mit Ei\n\n2 Semmeln, Butter,\nMarmelade, Kaffee\nund ein weiches Ei\n\n"
    "4,90 €\n\nMontag bis Samstag, 8 bis 11 Uhr\n\nWir freuen uns auf Sie!"
)

UNTESTED = [results.NO_TEST]
BARE = [results.NO_CHECKS, results.NO_LIMITS, results.NO_TEST]
# Something was saved, but nothing tells whether it belongs to the current work.
UNCONFIRMED = [results.UNCONFIRMED_NOTE, results.UNREADABLE_DETAILS, results.NO_TEST]
QUESTION = "Is the price right?"
LIMIT = "Not printed yet."
DETAILS = {"owner_to_check_before_printing": [QUESTION], "limits": [LIMIT]}


def _at(moment: str) -> float:
    return datetime.fromisoformat(moment).timestamp()


def _finish(project, title="Write the note", *, at=None, assignee="worker", claimed=True, **fields) -> str:
    """One card done the way a worker finishes it, at the moment ``at``."""
    with patch("time.time", return_value=time.time() if at is None else _at(at)), _board(project) as conn:
        card = kanban_db.create_task(conn, title=title, project_id=project["id"], assignee=assignee)
        if claimed:
            assert kanban_db.claim_task(conn, card) is not None
        assert kanban_db.complete_task(conn, card, **fields)
    return card


def _read(project) -> dict:
    return results.read_owner_results(project["id"], project["board"])


def _served(project, count) -> list[dict]:
    """The finished work the Project serves: ``count`` tasks, and none left out."""
    found = _read(project)
    assert (len(found["results"]), found["omitted"]) == (count, 0), found
    return found["results"]


def _one(project) -> dict:
    return _served(project, 1)[0]


def _notes(project) -> list[list[str]]:
    return [item["notes"] for item in _read(project)["results"]]


# The owner's examples.


def test_the_birthday_text_without_files_is_shown_once_in_german(project):
    card = _finish(project, "Write a birthday note", at="2026-12-23T20:52:37Z", result=BIRTHDAY, summary=BIRTHDAY)
    with _board(project) as conn:
        key = work_item_keys(conn, [card])[card]["key"]

    assert _one(project) == {
        "title": "Write a birthday note", "work_key": key, "completed_at": "2026-12-23T20:52:37Z",
        "notes": [BIRTHDAY], "checks": [], "limits": [], "warnings": BARE,
    }


def test_the_price_list_says_that_no_question_and_no_test_is_on_record(project):
    _finish(project, "Make a clean German price list for printing", at="2026-12-23T21:59:57Z",
            summary=PRICE_LIST, metadata={"limits": PRICE_LIST_LIMITS})

    item = _one(project)

    assert (item["notes"], item["checks"], item["limits"]) == ([PRICE_LIST], [], PRICE_LIST_LIMITS)
    assert item["warnings"] == [results.NO_CHECKS, results.NO_TEST]
    assert item["completed_at"] == "2026-12-23T21:59:57Z"


def test_the_first_flyer_shows_its_six_checks_and_two_limits_and_no_other_metadata(project):
    _finish(project, "Write a small German breakfast flyer for printing", summary=FIRST_FLYER, metadata={
        **FIRST_FLYER_PRIVATE, "owner_to_check_before_printing": FIRST_FLYER_CHECKS, "limits": FIRST_FLYER_LIMITS})

    item = _one(project)

    assert (item["notes"], item["checks"], item["limits"], item["warnings"]) == (
        [FIRST_FLYER], FIRST_FLYER_CHECKS, FIRST_FLYER_LIMITS, UNTESTED)
    shown = json.dumps(item, ensure_ascii=False)
    for private in ("attachments", "final.pdf", "id 13", "price_sources", "Suggested price", "Fruehstueck"):
        assert private not in shown


def test_the_revised_flyer_hides_its_summary_and_keeps_the_egg_question_and_the_limits(project):
    _finish(project, "Make the German breakfast flyer shorter and friendlier with the price 4,90",
            summary=REVISED_FLYER, metadata={
                **REVISED_FLYER_PRIVATE, "owner_to_check_before_printing": REVISED_FLYER_CHECKS,
                "limits": REVISED_FLYER_LIMITS})

    item = _one(project)

    assert (item["notes"], item["checks"], item["limits"]) == ([], REVISED_FLYER_CHECKS, REVISED_FLYER_LIMITS)
    assert EGG_QUESTION in item["checks"]
    assert item["warnings"] == [results.HIDDEN_NOTE, results.NO_TEST]
    shown = json.dumps(item, ensure_ascii=False)
    for private in ("€", "ids 19", "id 17", "v2-final", "word_count", "attachments"):
        assert private not in shown


def test_the_cake_note_loses_only_its_file_name_and_keeps_the_disputed_sizes_and_the_incomplete_tests(project):
    _finish(project, "Give the owner the finished cake calculator file",
            summary=f"{CAKE_FILE}\n\n{CAKE_NOTE}", metadata=CAKE_PRIVATE)

    item = _one(project)

    assert item["notes"] == [CAKE_NOTE]
    assert item["warnings"] == [results.HIDDEN_NOTE, *BARE]
    shown = json.dumps(item)
    for private in ("kuchenrechner", "t_32c90c89", "t_135e2107", "waived", "check_basis", "origin"):
        assert private not in shown


def test_the_source_texts_keep_their_language_lines_and_blank_lines(project):
    _finish(project, "Prices", at="2026-12-23T21:00:00Z", result=PRICES, summary="The price list as text.")
    _finish(project, "Flyer", at="2026-12-23T22:00:00Z", result=FLYER_TEXT)

    flyer, prices = _served(project, 2)

    assert prices["notes"] == [PRICES, "The price list as text."]
    # Only the paragraph with the euro sign is left out; the blank lines around it stay single.
    assert flyer["notes"] == [FLYER_TEXT.replace("4,90 €\n\n", "")]
    assert results.HIDDEN_NOTE in flyer["warnings"] and results.HIDDEN_NOTE not in prices["warnings"]


def test_each_project_shows_its_own_work_and_no_later_note_changes_an_earlier_price(project):
    """The test context: three separate Projects, prices are suggestions, and a file name proves no match."""
    breakfast, cake = _bootstrap("Breakfast"), _bootstrap("Cake")
    _finish(project, "Birthday", result=BIRTHDAY, summary=BIRTHDAY)
    _finish(breakfast, "First flyer", at="2026-12-23T22:03:56Z", summary=FIRST_FLYER,
            metadata={"owner_to_check_before_printing": FIRST_FLYER_CHECKS})
    _finish(breakfast, "Revised flyer", at="2026-12-23T22:18:50Z", summary=REVISED_FLYER,
            metadata={"owner_to_check_before_printing": REVISED_FLYER_CHECKS})
    _finish(cake, "Cake", summary=CAKE_NOTE)
    other = _finish(cake, "Another cake file", at="2026-12-23T21:00:00Z")
    with _board(cake) as conn:
        kanban_db.store_attachment_bytes(conn, other, "kuchenrechner.html", b"<html></html>")

    revised, first = _served(breakfast, 2)

    assert [item["notes"] for item in (first, revised)] == [[FIRST_FLYER], []]
    assert "6,00 is the final price" in first["checks"][0] and "4,90" not in json.dumps(first)
    assert "4,90 is the price" in revised["checks"][0]
    assert _notes(project) == [[BIRTHDAY]]
    assert sorted(_notes(cake)) == [[], [CAKE_NOTE]]
    assert "kuchenrechner" not in json.dumps(_read(cake))


# Which finished work, and which of its texts.


def test_two_different_texts_are_both_shown_and_the_same_text_once(project):
    _finish(project, "Two texts", at="2026-12-23T20:00:00Z", result=BIRTHDAY, summary="The birthday text is written.")
    _finish(project, "One text", at="2026-12-23T19:00:00Z", result=f"\n{BIRTHDAY}\n\n", summary=BIRTHDAY)
    _finish(project, "Same after hiding", at="2026-12-23T18:00:00Z",
            result=f"{BIRTHDAY}\n\n4,90 €", summary=f"{BIRTHDAY}\n\n6,00 €")

    assert _notes(project) == [[BIRTHDAY, "The birthday text is written."], [BIRTHDAY], [BIRTHDAY]]


def test_without_a_matching_run_only_a_result_its_own_record_confirms_is_shown(project):
    long_note = "Der Text ist lang. " * 60
    confirmed = _finish(project, "Confirmed", at="2026-12-23T20:00:04Z", result=BIRTHDAY)
    changed = _finish(project, "Changed later", at="2026-12-23T20:00:03Z", result=BIRTHDAY)
    older = _finish(project, "Older record", at="2026-12-23T20:00:02Z", result=BIRTHDAY)
    shortened = _finish(project, "Only a shortened event", at="2026-12-23T20:00:01Z", summary=long_note)
    _execute(project, "DELETE FROM task_runs")
    _execute(project, "UPDATE tasks SET result = ? WHERE id = ?", "Ein anderer Text.", changed)
    _execute(project, "UPDATE task_events SET payload = NULL WHERE task_id = ?", older)
    with _board(project) as conn:
        event = json.loads(conn.execute(
            "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'completed'", (shortened,)).fetchone()[0])
    assert confirmed and event["summary"].startswith("Der Text ist lang.")

    found = {item["title"]: item for item in _read(project)["results"]}

    assert {title: item["notes"] for title, item in found.items()} == {
        "Confirmed": [BIRTHDAY], "Changed later": [], "Older record": [], "Only a shortened event": []}
    assert found["Confirmed"]["warnings"] == BARE
    # The shortened event is not shown, but it proves that a text was saved.
    for title in ("Changed later", "Older record", "Only a shortened event"):
        assert found[title]["warnings"] == [results.UNCONFIRMED_NOTE, *BARE]


@pytest.mark.parametrize("text", [None, "", " \n\n "])
def test_a_finished_card_without_a_note_says_so(project, text):
    _finish(project, result=text, summary=text)

    item = _one(project)

    assert (item["notes"], item["warnings"]) == ([], [results.NO_NOTE, *BARE])


def test_an_edited_result_replaces_the_text_of_the_completion(project):
    card = _finish(project, result="Der alte Text.")
    with _board(project) as conn:
        assert kanban_db.edit_completed_task_result(conn, card, result=BIRTHDAY)
    assert _notes(project) == [[BIRTHDAY]]

    _execute(project, "DELETE FROM task_runs")

    assert _notes(project) == [[BIRTHDAY]]


def test_an_edit_after_the_approval_replaces_the_accepted_text(project):
    """The edit is stored over the approval, so only what the edit itself wrote there is the owner's."""
    with _board(project) as conn:
        card = _handed_over(conn, project, "Edited", summary="Der alte Text.")
        assert kanban_db.complete_task(conn, card, summary="Das Urteil.", metadata={"limits": ["Ein Urteil."]})
        assert _notes(project) == [["Der alte Text."]]
        assert kanban_db.edit_completed_task_result(conn, card, result=BIRTHDAY)
        item = _one(project)
        assert (item["notes"], item["checks"], item["limits"]) == ([BIRTHDAY], [QUESTION], [LIMIT])
        assert kanban_db.edit_completed_task_result(
            conn, card, result=BIRTHDAY, summary="Der Gruß ist jetzt länger.",
            metadata={"owner_to_check_before_printing": [QUESTION, "Is the name right?"], "limits": ["Only read once."]})

    item = _one(project)

    assert item["notes"] == [BIRTHDAY, "Der Gruß ist jetzt länger."]
    assert (item["checks"], item["limits"], item["warnings"]) == (
        [QUESTION, "Is the name right?"], [LIMIT, "Only read once."], UNTESTED)


@pytest.mark.parametrize("moment, shown, notes", [
    (None, None, []), (0, "1970-01-01T00:00:00Z", [BIRTHDAY]), (-1, "1969-12-31T23:59:59Z", [BIRTHDAY]),
], ids=["missing", "zero", "negative"])
def test_a_broken_completion_time_loses_no_card(project, moment, shown, notes):
    """Without the time nothing ties a run to this completion, so its text is not confirmed."""
    card = _finish(project, summary=BIRTHDAY, metadata=DETAILS)
    _execute(project, "UPDATE tasks SET completed_at = ? WHERE id = ?", moment, card)

    item = _one(project)

    assert (item["completed_at"], item["notes"]) == (shown, notes)
    assert (item["checks"], item["limits"], item["warnings"]) == (
        ([QUESTION], [LIMIT], UNTESTED) if notes else ([], [], UNCONFIRMED))


def test_a_text_that_is_no_text_does_not_take_the_other_work_with_it(project):
    broken = _finish(project, "Broken", at="2026-12-23T20:00:01Z", result="Kaputt")
    _finish(project, "Good", at="2026-12-23T20:00:00Z", result=BIRTHDAY)
    _execute(project, "UPDATE tasks SET result = CAST(X'4BFF6F' AS TEXT) WHERE id = ?", broken)

    assert [item["title"] for item in _served(project, 2)] == ["Broken", "Good"]
    assert _notes(project)[1] == [BIRTHDAY]


@pytest.mark.parametrize("payload", [
    "", '{"result_len"', "0", "-1", '{"result_len": 9}\x00', "Grüße", b"\xff",
], ids=["empty", "cut", "zero", "negative", "nul", "multibyte", "bytes"])
def test_an_event_that_cannot_be_read_does_not_take_the_other_work_with_it(project, payload):
    """An unreadable event cannot confirm the result. It must not prevent the reader from serving another work."""
    with _board(project) as conn:
        returned = _handed_over(conn, project, "Returned", summary="Der alte Text.")
        review = kanban_db.claim_review_task(conn, returned).current_run_id
        assert kanban_db.request_changes(conn, returned, reason="Bitte neu schreiben.", expected_run_id=review)[0]
    broken = _finish(project, "Broken", at="2026-12-23T20:00:01Z", result=BIRTHDAY, metadata=DETAILS)
    _finish(project, "Good", at="2026-12-23T20:00:00Z", result=BIRTHDAY, metadata=DETAILS)
    _execute(project, "UPDATE task_events SET payload = ? WHERE task_id IN (?, ?)", payload, returned, broken)

    found = _by_title(project, 2)

    # The run still has the text. The event cannot confirm the stored result.
    assert _shown(found["Broken"]) == ([BIRTHDAY], [QUESTION], [LIMIT], [results.UNCONFIRMED_NOTE, *UNTESTED])
    assert _shown(found["Good"]) == ([BIRTHDAY], [QUESTION], [LIMIT], UNTESTED)


def test_reopened_work_is_left_out_and_its_new_completion_never_shows_the_old_text(project):
    with _board(project) as conn:
        plan = kanban_db.create_task(conn, title="Plan", project_id=project["id"], assignee="worker")
        card = kanban_db.create_task(
            conn, title="Flyer", project_id=project["id"], assignee="worker", parents=[plan])
        with patch("time.time", return_value=_at("2026-12-23T20:00:00Z")):
            assert kanban_db.complete_task(conn, plan, summary="Der Plan steht.")
            assert kanban_db.complete_task(conn, card, result="Der alte Text.", metadata={"limits": ["Alt."]})
        assert sorted(_notes(project)) == [["Der Plan steht."], ["Der alte Text."]]
        kanban_db.invalidate_descendants_for_parent_reopen(conn, plan, author="owner")

    assert _notes(project) == [["Der Plan steht."]]

    with _board(project) as conn, patch("time.time", return_value=_at("2026-12-23T21:00:00Z")):
        kanban_db.recompute_ready(conn)
        assert kanban_db.complete_task(conn, card)
    finished_again = _read(project)["results"][0]
    assert (finished_again["title"], finished_again["notes"], finished_again["limits"]) == ("Flyer", [], [])
    assert finished_again["warnings"] == [results.NO_NOTE, *BARE]


def test_an_old_attempt_is_left_out_and_so_is_the_old_card_while_its_rework_runs(project):
    with _board(project) as conn:
        first, rework = (kanban_db.create_task(
            conn, title=title, project_id=project["id"], assignee="worker") for title in ("First", "Rework"))
        _created(conn, {first: 0, rework: 1})
        run = kanban_db.claim_task(conn, first).current_run_id
        assert kanban_db.reclaim_task(conn, first, reason="try again")
        conn.execute("UPDATE task_runs SET summary = 'Der abgebrochene Versuch.' WHERE id = ?", (run,))
        conn.commit()
        assert kanban_db.claim_task(conn, first) is not None
        assert kanban_db.complete_task(conn, first, summary="Der erste Text.")
        assert _notes(project) == [["Der erste Text."]]

        _continued_by(conn, first, rework)
        assert _notes(project) == []

        assert kanban_db.complete_task(conn, rework, summary="Der neue Text.")

    assert _notes(project) == [["Der neue Text."]]


def _owner_moves(project, card, to_status) -> None:
    """The registered owner tool's own move; only its confirmation is not under test."""
    with _board(project) as conn:
        status = kanban_db.get_task(conn, card).status
        revision = kanban_db.task_event_revision(conn, card)
    with patch.object(ow, "_confirm", lambda *_args, **_kwargs: {"approved": True}):
        moved = ow.move_task(
            ow.resolve_owner_context(), idempotency_key=f"move-{card}-{revision}", task_id=card, to_status=to_status,
            expected_status=status, expected_revision=revision, project_id=project["id"])
    assert moved["ok"] is True, moved


def _on_the_dashboard(project, card, **fields) -> None:
    """One change of a card on the dashboard, through the function its route calls."""
    assert plugin_api.update_task(card, plugin_api.UpdateTaskBody(**fields), board=project["board"])


def _details(name) -> dict:
    return {"owner_to_check_before_printing": [f"Is the {name} price right?"], "limits": [f"Limit of the {name} text."]}


def _shown(item) -> tuple:
    return item["notes"], item["checks"], item["limits"], item["warnings"]


def _of(name, *notes) -> tuple:
    """What the owner sees of the work ``name``: its note, its question and its limit, and nothing of another one."""
    details = _details(name)
    return ([f"The {name} text."], details["owner_to_check_before_printing"], details["limits"], UNTESTED)


def _handed_over(conn, project, title, reviewer="raphael-verifier", parents=(), **fields) -> str:
    """A card whose worker handed its work to the reviewer."""
    card = kanban_db.create_task(
        conn, title=title, project_id=project["id"], assignee="worker", parents=parents)
    run = kanban_db.claim_task(conn, card).current_run_id
    assert kanban_db.request_review(
        conn, card, reviewer=reviewer, expected_run_id=run, metadata=DETAILS, **fields)
    return card


def test_a_reviewed_card_shows_the_accepted_work_and_never_the_review(project):
    """Also after the clean-up dropped the events, and when a person approved the card by hand."""
    with _board(project) as conn:
        card = _handed_over(conn, project, "Reviewed", summary="Der Text mit Fehler.")
        review = kanban_db.claim_review_task(conn, card).current_run_id
        assert kanban_db.request_changes(conn, card, reason="Bitte den Preis ändern.", expected_run_id=review)[0]
        run = kanban_db.claim_task(conn, card).current_run_id
        assert kanban_db.request_review(
            conn, card, summary="Der richtige Text.", metadata=DETAILS, expected_run_id=run)
        assert _notes(project) == []
        review = kanban_db.claim_review_task(conn, card).current_run_id
        assert kanban_db.complete_task(
            conn, card, result="Das Urteil.", summary="Das Urteil der Prüfung.", metadata={"limits": ["Urteil."]},
            expected_run_id=review)
        by_hand = _handed_over(conn, project, "By hand", summary="Von Hand angenommen.")
        assert kanban_db.complete_task(conn, by_hand)

    for _ in range(2):
        found = {item["title"]: item for item in _read(project)["results"]}
        # The follow-up card that the returned review opened is closed by the kernel and holds no work.
        assert {title: item["notes"] for title, item in found.items()} == {
            "Reviewed": ["Der richtige Text."], "By hand": ["Von Hand angenommen."]}
        for item in found.values():
            assert (item["checks"], item["limits"], item["warnings"]) == ([QUESTION], [LIMIT], UNTESTED)
        _execute(project, "DELETE FROM task_events WHERE kind != 'review_followup_recorded'")


def test_a_review_that_was_taken_back_shows_the_later_work(project):
    with _board(project) as conn:
        for claimed in (True, False):
            card = _handed_over(conn, project, "Taken back", summary="Der alte Text.")
            assert kanban_db.reopen_review_task(conn, card)
            if claimed:
                assert kanban_db.claim_task(conn, card) is not None
            assert kanban_db.complete_task(conn, card, summary="Der neue Text.")

    assert _notes(project) == [["Der neue Text."]] * 2


def test_an_approval_that_only_the_events_prove_is_unconfirmed_without_them(project):
    """No reviewer was named, so the approval by hand is stored under the worker's own name."""
    with _board(project) as conn:
        card = _handed_over(conn, project, "By hand", reviewer=None, summary="Der Text.")
        assert kanban_db.complete_task(conn, card, summary="Das Urteil.")
    assert _notes(project) == [["Der Text."]]

    _execute(project, "DELETE FROM task_events")

    item = _one(project)
    assert (item["notes"], item["checks"], item["limits"], item["warnings"]) == ([], [], [], UNCONFIRMED)


def test_a_reviewed_work_that_the_owner_accepts_personally_is_shown_with_that_time(project):
    """The owner's move writes no completed run, and the card stays with the reviewer."""
    with _board(project) as conn, patch("time.time", return_value=_at("2026-12-23T20:00:00Z")):
        named = _handed_over(conn, project, "Named", summary="Der Text.")
        unnamed = _handed_over(conn, project, "Unnamed", reviewer=None, summary="Der Text.")
        nobody = _handed_over(conn, project, "Nobody", unassign_reviewer=True, reviewer=None, summary="Der Text.")
    with patch("time.time", return_value=_at("2026-12-23T21:00:00Z")):
        for card in (named, unnamed, nobody):
            _owner_moves(project, card, "done")

    for item in _served(project, 3):
        assert _shown(item) == (["Der Text."], [QUESTION], [LIMIT], UNTESTED), item["title"]
        assert item["completed_at"] == "2026-12-23T21:00:00Z"


@pytest.mark.parametrize("claimed", [False, True], ids=["command", "new run"])
def test_approved_work_that_is_finished_again_under_the_reviewers_name_is_not_lost(project, claimed):
    with _board(project) as conn:
        card = _handed_over(conn, project, "Flyer", summary="Der alte Text.")
        assert kanban_db.claim_review_task(conn, card) is not None
        assert kanban_db.complete_task(conn, card, summary="Das Urteil.")
    _owner_moves(project, card, "ready")
    assert _read(project) == {"results": [], "omitted": 0}
    with _board(project) as conn:
        if claimed:
            assert kanban_db.claim_task(conn, card) is not None
        assert kanban_db.complete_task(conn, card, summary="The new text.", metadata=_details("new"))
        assert kanban_db.get_task(conn, card).assignee == "raphael-verifier"

    assert _shown(_one(project)) == _of("new")


def test_work_finished_again_after_its_parent_was_reopened_never_shows_the_approved_text(project):
    """The dashboard reopens and finishes the parent; the command finishes the card again."""
    with _board(project) as conn:
        parent = kanban_db.create_task(conn, title="Plan", project_id=project["id"], assignee="raphael-planner")
        assert kanban_db.complete_task(conn, parent, summary="Der Plan steht.")
        card = _handed_over(conn, project, "Flyer", parents=[parent], summary="Der alte Text.")
        assert kanban_db.claim_review_task(conn, card) is not None
        assert kanban_db.complete_task(conn, card, summary="Das Urteil.")
    assert _notes(project) == [["Der alte Text."]]
    _on_the_dashboard(project, parent, status="ready")
    _on_the_dashboard(project, parent, status="done", summary="Der neue Plan steht.")
    assert _notes(project) == []

    with _board(project) as conn:
        assert kanban_db.complete_task(conn, card, summary="The new text.", metadata=_details("new"))

    assert _shown(_one(project)) == _of("new")


def test_new_text_that_the_owner_accepts_after_a_reopening_replaces_the_approved_one(project):
    with _board(project) as conn, patch("time.time", return_value=_at("2026-12-23T20:00:00Z")):
        card = _handed_over(conn, project, "Flyer", reviewer=None, summary="Der alte Text.")
        assert kanban_db.complete_task(conn, card, summary="Das Urteil.")
    _owner_moves(project, card, "ready")
    with _board(project) as conn:
        run = kanban_db.claim_task(conn, card).current_run_id
        assert kanban_db.request_review(
            conn, card, summary="The new text.", metadata=_details("new"), expected_run_id=run)
    with patch("time.time", return_value=_at("2026-12-23T21:00:00Z")):
        _owner_moves(project, card, "done")

    item = _one(project)
    assert (_shown(item), item["completed_at"]) == (_of("new"), "2026-12-23T21:00:00Z")


def test_a_corrected_title_or_description_takes_no_confirmation_away(project):
    """The dashboard stores such a correction as an edit that names nothing."""
    with _board(project) as conn:
        approved = _handed_over(conn, project, "Approved", summary="Der alte Text.")
        assert kanban_db.complete_task(conn, approved, summary="Das Urteil.")
        assert kanban_db.edit_completed_task_result(conn, approved, result="Der verbesserte Text.")
        bare = kanban_db.create_task(conn, title="Bare", project_id=project["id"], assignee="worker")
        assert kanban_db.complete_task(conn, bare, result="Der Text ohne Lauf.")
    _execute(project, "DELETE FROM task_runs WHERE task_id = ?", bare)
    expected = [["Der Text ohne Lauf."], ["Der verbesserte Text."]]
    assert sorted(_notes(project)) == expected

    _on_the_dashboard(project, approved, title="A better title")
    _on_the_dashboard(project, bare, body="A better description")

    assert sorted(_notes(project)) == expected
    assert {item["title"] for item in _read(project)["results"]} == {"A better title", "Bare"}


def _hands_over(project, card, reviewer, *, claimed=True, name) -> None:
    with _board(project) as conn:
        if reviewer == kanban_db.get_task(conn, card).assignee:
            # The kernel lets nobody review their own work, so the card goes back to its worker first.
            assert kanban_db.assign_task(conn, card, "worker")
        run = kanban_db.claim_task(conn, card).current_run_id if claimed else None
        assert kanban_db.request_review(
            conn, card, reviewer=reviewer, summary=f"The {name} text.", metadata=_details(name), expected_run_id=run)


def _reviewer_approves(project, card) -> None:
    with _board(project) as conn:
        run = kanban_db.claim_review_task(conn, card).current_run_id
        assert kanban_db.complete_task(
            conn, card, summary="Das Urteil.", metadata=_details("review"), expected_run_id=run)


def _command_approves(project, card) -> None:
    with _board(project) as conn:
        assert kanban_db.complete_task(conn, card, summary="Das Urteil.", metadata=_details("review"))


def _owner_reopens(project, card, _parent) -> None:
    _owner_moves(project, card, "ready")


def _dashboard_reopens(project, card, _parent) -> None:
    with _board(project) as conn:
        assert plugin_api._set_status_direct(conn, card, "ready")


def _parent_reopens(project, card, parent) -> None:
    with _board(project) as conn:
        assert plugin_api._set_status_direct(conn, parent, "ready")
        assert kanban_db.complete_task(conn, parent, summary="Der neue Plan steht.")
        assert kanban_db.get_task(conn, card).status == "ready"


def _new_run_finishes(project, card, name) -> None:
    with _board(project) as conn:
        run = kanban_db.claim_task(conn, card).current_run_id
        assert kanban_db.complete_task(
            conn, card, summary=f"The {name} text.", metadata=_details(name), expected_run_id=run)


def _command_finishes(project, card, name) -> None:
    with _board(project) as conn:
        assert kanban_db.complete_task(conn, card, result=f"The {name} text.", metadata=_details(name))


def _through_a_review(approve, reviewer="raphael-verifier", claimed=True):
    def finish(project, card, name) -> None:
        _hands_over(project, card, reviewer, claimed=claimed, name=name)
        approve(project, card)
    return finish


def _owner_accepts(project, card) -> None:
    _owner_moves(project, card, "done")


_FINISHES = {
    "new run": _new_run_finishes,
    "command": _command_finishes,
    "reviewer": _through_a_review(_reviewer_approves),
    "command approves": _through_a_review(_command_approves),
    "command approves, nobody named": _through_a_review(_command_approves, None),
    "command approves, never claimed": _through_a_review(_command_approves, claimed=False),
    "owner": _through_a_review(_owner_accepts),
    "owner, nobody named": _through_a_review(_owner_accepts, None),
    "owner, never claimed": _through_a_review(_owner_accepts, claimed=False),
}


_EARLIER = ["new run", "reviewer", "command approves, nobody named", "owner"]


@pytest.mark.parametrize("hours", [(18, 19, 20, 21), (20, 20, 20, 20)], ids=["", "same second"])
@pytest.mark.parametrize("reopen", [None, _owner_reopens, _dashboard_reopens, _parent_reopens],
                         ids=["first", "owner reopened", "dashboard reopened", "parent reopened"])
def test_every_way_to_done_shows_the_current_work_and_nothing_earlier(project, reopen, hours):
    """Every way to finish a card, for the first time and after it was finished and reopened."""
    created, first, second, later = (_at(f"2026-12-23T{hour}:00:00Z") for hour in hours)
    cards = {}
    for before in _EARLIER if reopen else [None]:
        for finish in _FINISHES:
            with _board(project) as conn, patch("time.time", return_value=created):
                parent = kanban_db.create_task(
                    conn, title="Plan", project_id=project["id"], assignee="raphael-planner")
                assert kanban_db.complete_task(conn, parent, summary="Der Plan steht.")
                card = kanban_db.create_task(
                    conn, title=f"{before}, then {finish}", project_id=project["id"], assignee="worker",
                    parents=[parent])
            if before:
                with patch("time.time", return_value=first):
                    _FINISHES[before](project, card, "old")
                    reopen(project, card, parent)
            with patch("time.time", return_value=second):
                _FINISHES[finish](project, card, "new")
            cards[f"{before}, then {finish}"] = card
    finished_at = f"2026-12-23T{hours[2]}:00:00Z"

    for item in _served(project, len(cards)):
        assert (_shown(item), item["completed_at"]) == (_of("new"), finished_at), item["title"]

    with patch("time.time", return_value=later):
        for title, card in cards.items():
            _on_the_dashboard(project, card, title=f"{title}, corrected")
    for item in _served(project, len(cards)):
        assert (_shown(item), item["completed_at"]) == (_of("new"), finished_at), item["title"]

    with patch("time.time", return_value=later), _board(project) as conn:
        for card in cards.values():
            assert kanban_db.edit_completed_task_result(conn, card, result="The edited text.")
    for item in _served(project, len(cards)):
        assert (item["notes"], item["completed_at"]) == (["The edited text."], finished_at), item["title"]
        assert (item["checks"], item["limits"]) == _of("new")[1:3], item["title"]


def _new_card(project, title, assignee="worker") -> str:
    with _board(project) as conn:
        return kanban_db.create_task(conn, title=title, project_id=project["id"], assignee=assignee)


def _by_title(project, count) -> dict:
    return {item["title"]: item for item in _served(project, count)}


def test_a_card_that_is_closed_again_by_hand_shows_no_work_that_was_sent_back(project):
    """That move stores no new work, and nothing says that the earlier one is good again."""
    cards = {title: _new_card(project, title) for title in ("Never worked on", "By a run", "By a reviewer", "By the owner")}
    _new_run_finishes(project, cards["By a run"], "old")
    _FINISHES["reviewer"](project, cards["By a reviewer"], "old")
    _FINISHES["owner"](project, cards["By the owner"], "old")
    for title in ("By a run", "By a reviewer", "By the owner"):
        _owner_reopens(project, cards[title], None)
    assert _read(project) == {"results": [], "omitted": 0}
    for card in cards.values():
        _owner_accepts(project, card)

    found = _by_title(project, len(cards))

    assert _shown(found.pop("Never worked on")) == (
        [], [], [], [results.NO_NOTE, results.NO_CHECKS, results.NO_LIMITS, results.NO_TEST])
    assert {title: _shown(item) for title, item in found.items()} == {
        title: ([], [], [], UNCONFIRMED) for title in ("By a run", "By a reviewer", "By the owner")}


def test_a_review_that_is_held_up_or_repeated_accepts_the_work_it_was_given(project):
    held, repeated, edited = (_new_card(project, title) for title in ("Held up", "Repeated", "Edited before"))
    _hands_over(project, held, "raphael-verifier", name="new")
    _owner_moves(project, held, "blocked")
    _owner_moves(project, held, "review")
    _command_approves(project, held)
    for card in (repeated, edited):
        _FINISHES["reviewer"](project, card, "new")
    with _board(project) as conn:
        assert kanban_db.edit_completed_task_result(conn, edited, result="The edited text.")
    for card in (repeated, edited):
        _owner_moves(project, card, "review")
        _command_approves(project, card)

    found = _by_title(project, 3)

    assert _shown(found["Held up"]) == _shown(found["Repeated"]) == _of("new")
    # The approval took the place of the edited text, and the text before the edit is not the current one.
    assert _shown(found["Edited before"]) == ([], [], [], UNCONFIRMED)


def test_an_accepted_work_without_a_text_is_listed_with_its_questions(project):
    with _board(project) as conn:
        card = _handed_over(conn, project, "No text")
    _owner_accepts(project, card)

    item = _one(project)

    assert (item["notes"], item["checks"], item["limits"]) == (
        [], DETAILS["owner_to_check_before_printing"], DETAILS["limits"])
    assert item["warnings"] == [results.NO_NOTE, results.NO_TEST]


def test_the_order_and_the_bound_use_the_time_that_is_served(project, monkeypatch):
    """The owner's own move stores no completion time, or leaves the one of an earlier completion."""
    monkeypatch.setattr(results, "_MAX_RESULTS", 2)
    moments = [_at(f"2026-12-23T{hour}:00:00Z") for hour in (10, 12, 14, 16)]
    again, plain, accepted = (_new_card(project, title) for title in ("Again", "Plain", "Accepted"))
    with patch("time.time", return_value=moments[0]):
        _new_run_finishes(project, again, "old")
        _owner_reopens(project, again, None)
    for moment, finish, card in zip(moments[1:], ("command", "owner", "owner"), (plain, accepted, again), strict=True):
        with patch("time.time", return_value=moment):
            _FINISHES[finish](project, card, "new")

    found = _read(project)

    assert [(item["title"], item["completed_at"]) for item in found["results"]] == [
        ("Again", "2026-12-23T16:00:00Z"), ("Accepted", "2026-12-23T14:00:00Z")]
    assert found["omitted"] == 1


def test_the_clean_up_of_old_events_brings_no_earlier_text_or_time_back(project):
    with patch("time.time", return_value=_at("2026-12-23T10:00:00Z")):
        first, again = _new_card(project, "First"), _new_card(project, "Again")
        _FINISHES["reviewer"](project, again, "old")
        _owner_reopens(project, again, None)
    with patch("time.time", return_value=_at("2026-12-23T12:00:00Z")):
        for card in (first, again):
            _FINISHES["owner"](project, card, "new")
    with _board(project) as conn:
        assert kanban_db.gc_events(conn, older_than_seconds=0)

    for item in _served(project, 2):
        assert (_shown(item), item["completed_at"]) == (_of("new"), None), item["title"]


def test_the_questions_of_an_edit_never_bring_those_of_an_earlier_work_back(project):
    """The kernel stores an edit in the run of the last completion, whichever work that was."""
    once, later = _new_card(project, "Once"), _new_card(project, "Later")
    _FINISHES["owner"](project, once, "new")
    _FINISHES["reviewer"](project, later, "old")
    _owner_reopens(project, later, None)
    _FINISHES["owner"](project, later, "new")
    with _board(project) as conn:
        for card in (once, later):
            assert kanban_db.edit_completed_task_result(
                conn, card, result="The first edit.", metadata={"limits": ["Limit of the edit."]})
            assert kanban_db.edit_completed_task_result(conn, card, result="The second edit.")

    found = _by_title(project, 2)

    _notes_of_new, checks, limits, _warnings = _of("new")
    assert _shown(found["Once"]) == (["The second edit."], checks, [*limits, "Limit of the edit."], UNTESTED)
    assert _shown(found["Later"]) == (["The second edit."], [], [], [results.UNREADABLE_DETAILS, results.NO_TEST])


@pytest.mark.parametrize("finished_again", [True, False])
def test_the_questions_of_an_edit_count_also_when_those_of_an_earlier_work_keep_them_back(project, finished_again):
    card = _new_card(project, "Later")
    _FINISHES["reviewer"](project, card, "old")
    _owner_reopens(project, card, None)
    if finished_again:
        _FINISHES["owner"](project, card, "new")
    else:
        _owner_accepts(project, card)
    with _board(project) as conn:
        assert kanban_db.edit_completed_task_result(
            conn, card, result="Type butterfly.\n\nThe menu is new.", metadata={"limits": ["New password"]})

    assert _shown(_one(project)) == (
        ["The menu is new."], [], [], [results.HIDDEN_NOTE, results.UNREADABLE_DETAILS, results.NO_TEST])


def test_a_review_card_stays_out_when_a_worker_once_began_it(project):
    card = _new_card(project, "Review the flyer")
    with _board(project) as conn:
        assert kanban_db.claim_task(conn, card)
        assert kanban_db.reclaim_task(conn, card)
        assert kanban_db.assign_task(conn, card, "raphael-verifier")
        assert kanban_db.complete_task(conn, card, summary="Das Urteil.")

    assert _read(project) == {"results": [], "omitted": 0}


def test_a_rework_card_that_a_worker_took_up_is_never_lost(project):
    """The clean-up keeps the record that names the follow-up card, and drops the ones that prove its approval."""
    with _board(project) as conn:
        first = _handed_over(conn, project, "Flyer", summary="Der alte Text.")
        review = kanban_db.claim_review_task(conn, first).current_run_id
        assert kanban_db.request_changes(conn, first, reason="Bitte neu schreiben.", expected_run_id=review)[0]
        rework = conn.execute("SELECT id FROM tasks WHERE title = 'Rework: Flyer'").fetchone()[0]
        _created(conn, {first: 0, rework: 1})
        assert kanban_db.unlink_tasks(conn, first, rework)
        assert kanban_db.specify_triage_task(conn, rework, author="owner")
        run = kanban_db.claim_task(conn, rework).current_run_id
        assert kanban_db.request_review(
            conn, rework, summary="Der neue Text.", metadata=DETAILS, expected_run_id=run)
        assert kanban_db.complete_task(conn, rework, summary="Das Urteil.")
    item = _one(project)
    assert (item["notes"], item["checks"], item["warnings"]) == (["Der neue Text."], [QUESTION], UNTESTED)

    _execute(project, "DELETE FROM task_events WHERE kind != 'review_followup_recorded'")

    item = _one(project)
    assert (item["notes"], item["checks"], item["warnings"]) == ([], [], UNCONFIRMED)


# Each text has its own words, so a mix-up of two of them shows.
_FULL, _SHORT, _VERDICT = "Der volle Text.", "Die kurze Notiz.", "Das Urteil."
_KEPT = _of("current")[1:3]


def _finishes_with_two_texts(project, title="Card", *, result=_FULL, summary=_SHORT) -> str:
    """A card whose worker stored the full text and, beside it, a short note."""
    card = _new_card(project, title)
    with _board(project) as conn:
        run = kanban_db.claim_task(conn, card).current_run_id
        assert kanban_db.complete_task(
            conn, card, result=result, summary=summary, metadata=_details("current"), expected_run_id=run)
    return card


def _dashboard_approves(project, card) -> None:
    _on_the_dashboard(project, card, status="done", summary=_VERDICT, metadata=_details("review"))


def _command_closes(project, card) -> None:
    with _board(project) as conn:
        assert kanban_db.complete_task(conn, card)


def _dashboard_closes(project, card) -> None:
    _on_the_dashboard(project, card, status="done")


def _cleaned_up(project) -> None:
    """The clean-up of old events, as ``hermes kanban gc`` runs it."""
    with _board(project) as conn:
        assert kanban_db.gc_events(conn)


def _plan_changes(project, card, action, **fields) -> None:
    """The registered owner tool's own plan change; only its confirmation is not under test."""
    with _board(project) as conn:
        target = {"task_id": card, "expected_status": kanban_db.get_task(conn, card).status,
                  "expected_revision": kanban_db.task_event_revision(conn, card)}
    with patch.object(ow, "_confirm", lambda *_args, **_kwargs: {"approved": True}):
        planned = _commit_project_plan(
            ow.resolve_owner_context(), idempotency_key=f"plan-{card}-{target['expected_revision']}",
            project_id=project["id"], trigger="owner_request", request_title="Adapt the plan",
            summary="Keep the work small.", specification="Apply only this change.",
            current_milestone="Finish the texts.", owner_visible_result="The texts are finished.",
            later_milestones=["Look at the next step."],
            changes=[{"action": action, "reason": "The owner answered the question.", "target": target, **fields}])
    assert planned["ok"] is True, planned


_COLUMNS = ["review", "blocked", "scheduled", "triage"]


def test_finished_work_that_the_owner_only_moves_around_keeps_both_its_texts(project):
    """The owner's moves store no text and send nothing back to a worker."""
    for column in _COLUMNS:
        card = _finishes_with_two_texts(project, column)
        _owner_moves(project, card, column)
        _owner_moves(project, card, "done")

    for title, item in _by_title(project, len(_COLUMNS)).items():
        assert _shown(item) == ([_FULL, _SHORT], *_KEPT, UNTESTED), title


@pytest.mark.parametrize("approve", [
    _command_approves, _dashboard_approves, _reviewer_approves, _command_closes, _dashboard_closes])
def test_a_text_that_an_approval_emptied_is_not_left_out_in_silence(project, approve):
    """The kernel stores the words of an approval over the result of the finished work."""
    cards = [
        _finishes_with_two_texts(project, "Two texts"),
        _finishes_with_two_texts(project, "One text", result="The current text.", summary=None),
    ]
    for card in cards:
        _owner_moves(project, card, "review")
        if approve is _reviewer_approves:
            with _board(project) as conn:
                assert kanban_db.assign_task(conn, card, "raphael-verifier")
    for card in cards:
        approve(project, card)

    shown = _by_title(project, 2)

    assert _shown(shown["Two texts"]) == ([_SHORT], *_KEPT, [results.UNCONFIRMED_NOTE, results.NO_TEST])
    # Nothing is missing where the emptied result held the words that the run still has.
    assert _shown(shown["One text"]) == _of("current")


def test_a_handed_over_text_stays_when_the_card_is_closed_without_words(project):
    """A completion that saves no words replaces none."""
    ways = {"command": _command_closes, "dashboard": _dashboard_closes}
    for title, close in ways.items():
        card = _new_card(project, title)
        _hands_over(project, card, "raphael-verifier", name="current")
        _owner_moves(project, card, "blocked")
        close(project, card)

    for title, item in _by_title(project, len(ways)).items():
        assert _shown(item) == _of("current"), title


def test_finished_work_that_is_closed_again_without_words_keeps_its_note(project):
    for column in ("blocked", "review"):
        card = _finishes_with_two_texts(project, column)
        _owner_moves(project, card, column)
        _command_closes(project, card)

    for title, item in _by_title(project, 2).items():
        assert _shown(item) == ([_SHORT], *_KEPT, [results.UNCONFIRMED_NOTE, results.NO_TEST]), title


def _together(notes, *names, warnings=(results.CLOSING_NOTE,)) -> tuple:
    """Several texts of one card, with the questions and limits of each in the order they were saved."""
    questions, limits = zip(*(_details(name).values() for name in names))
    return notes, sum(questions, []), sum(limits, []), [*warnings, results.NO_TEST]


def _closes_with(project, card, words, name) -> None:
    _owner_moves(project, card, "blocked")
    with _board(project) as conn:
        assert kanban_db.complete_task(conn, card, summary=words, metadata=_details(name))


def _is_edited(project, card, **fields) -> None:
    with _board(project) as conn:
        assert kanban_db.edit_completed_task_result(conn, card, result="Der verbesserte Text.", **fields)


def test_new_words_from_a_waiting_column_stand_beside_the_old_ones(project):
    """Nothing tells a new text from a remark, so the owner reads both. The full text went with the closing."""
    card = _finishes_with_two_texts(project)
    _closes_with(project, card, "Der neue Text.", "new")

    assert _shown(_one(project)) == _together(
        [_SHORT, "Der neue Text."], "current", "new", warnings=[results.UNCONFIRMED_NOTE, results.CLOSING_NOTE])


def _reviewer_asks(project, card) -> None:
    """The kernel's part of the tool ``kanban_ask_owner``."""
    with _board(project) as conn:
        run = kanban_db.claim_review_task(conn, card).current_run_id
        declare_owner_question(
            conn, card, "question", "Welche Farbe?", [], "required", board=project["board"], expected_run_id=run)


def _review_gives_up(project, card) -> None:
    with _board(project) as conn:
        gave_up = False
        while not gave_up:
            assert kanban_db.claim_review_task(conn, card)
            gave_up = kanban_db._record_task_failure(
                conn, card, "It did not start.", outcome="spawn_failed", release_claim=True, end_run=True)


def _owner_blocks(project, card) -> None:
    _owner_moves(project, card, "blocked")


_STOPS = [_reviewer_asks, _review_gives_up, _owner_blocks]


@pytest.mark.parametrize("close", [_dashboard_approves, _command_approves])
@pytest.mark.parametrize("stop", _STOPS)
def test_words_that_close_a_stopped_review_never_replace_the_handed_over_text(project, stop, close):
    card = _new_card(project, "Card")
    _hands_over(project, card, "raphael-verifier", name="current")
    stop(project, card)
    close(project, card)

    assert _shown(_one(project)) == _together(["The current text.", _VERDICT], "current", "review")


@pytest.mark.parametrize("close", [_dashboard_approves, _command_approves])
@pytest.mark.parametrize("stop", _STOPS)
def test_a_handed_over_text_stays_once_the_events_of_its_stopped_review_are_gone(project, stop, close):
    """Without the events the closing words can be those of an approval, which stay hidden."""
    with patch("time.time", return_value=time.time() - 40 * _DAY):
        card = _new_card(project, "Card")
        _hands_over(project, card, "raphael-verifier", name="current")
        stop(project, card)
        close(project, card)
    _cleaned_up(project)

    assert _shown(_one(project)) == _of("current")


@pytest.mark.parametrize("stop", _STOPS)
def test_a_stopped_review_that_goes_on_to_an_approval_shows_only_the_finished_text(project, stop):
    card = _new_card(project, "Card")
    _hands_over(project, card, "raphael-verifier", name="current")
    stop(project, card)
    _owner_moves(project, card, "review")
    _command_approves(project, card)

    assert _shown(_one(project)) == _of("current")


@pytest.mark.parametrize("column", ["blocked", "scheduled", "triage"])
@pytest.mark.parametrize("finish", ["new run", "command", "reviewer", "owner"])
def test_words_that_close_finished_work_again_never_replace_its_text(project, finish, column):
    """The kernel closes no card straight out of the two other columns, so the owner moves it on to "blocked"."""
    card = _new_card(project, "Card")
    _FINISHES[finish](project, card, "current")
    if column != "blocked":
        _owner_moves(project, card, column)
    _closes_with(project, card, _VERDICT, "review")

    assert _shown(_one(project)) == _together(["The current text.", _VERDICT], "current", "review")


def _dispatch_held(project, card):
    _owner_blocks(project, card)
    # The temporary home has no worker profiles. Simulate profile lookup and process launch.
    with _board(project) as conn, patch("hermes_cli.profiles.profile_exists", return_value=True):
        tick = kanban_db.dispatch_once(conn, board=project["board"], spawn_fn=lambda *args, **kwargs: 12345)
        assert any(row[0] == card for row in tick.spawned), tick
        run = kanban_db.get_task(conn, card).current_run_id
        assert run is not None
        return run


def test_a_hold_before_the_first_hand_over_has_no_earlier_work(project):
    card = _new_card(project, "Card")
    run = _dispatch_held(project, card)
    with _board(project) as conn:
        assert kanban_db.request_review(
            conn, card, reviewer="second", expected_run_id=run, summary="The first text.", metadata=_details("first"))
    _owner_accepts(project, card)

    assert _shown(_one(project)) == _of("first")


@pytest.mark.parametrize("start", ["new run", "command", "reviewer", "waiting"])
@pytest.mark.parametrize("end", ["before dispatch", "command", "dashboard", "worker", "owner", "reviewer", "approval"])
def test_a_dispatch_after_an_owner_hold_keeps_the_work(project, start, end):
    card = _new_card(project, "Card")
    if start == "waiting":
        _hands_over(project, card, "raphael-verifier", name="current")
    else:
        _FINISHES[start](project, card, "current")
    words, names = _VERDICT, ["current", "review"]
    if end == "before dispatch":
        _owner_blocks(project, card)
        _command_approves(project, card)
    else:
        run = _dispatch_held(project, card)
        if end in ("worker", "command"):
            # Neither closing saves any questions or limits of its own.
            names = ["current"]
            with _board(project) as conn:
                assert kanban_db.complete_task(
                    conn, card, summary=words, expected_run_id=run if end == "worker" else None)
        elif end == "dashboard":
            _dashboard_approves(project, card)
        else:
            words, names = "The later text.", ["current", "later"]
            with _board(project) as conn:
                assert kanban_db.request_review(
                    conn, card, reviewer="second", expected_run_id=run, summary=words, metadata=_details("later"))
            close = {"owner": _owner_accepts, "reviewer": _reviewer_approves, "approval": _command_approves}
            close[end](project, card)

    assert _shown(_one(project)) == _together(["The current text.", words], *names)


def _waits_for_another_card(conn, project, card, run) -> None:
    plan = kanban_db.create_task(conn, title="Plan", project_id=project["id"], assignee="raphael-planner")
    kanban_db.link_tasks(conn, plan, card)
    assert kanban_db.block_task(conn, card, reason="It needs the plan.", kind="dependency", expected_run_id=run)
    assert kanban_db.complete_task(conn, plan, summary="Der Plan steht.")


def _is_gone_with_other_workers(conn, _project, card, _run) -> None:
    """The dispatcher stops a card at its first failure when several workers are gone at once."""
    assert kanban_db._record_task_failure(
        conn, card, "The worker is gone.", outcome="crashed", failure_limit=1, release_claim=True, end_run=True)


@pytest.mark.parametrize("finish", ["new run", "command", "owner"])
@pytest.mark.parametrize("stop", [_waits_for_another_card, _is_gone_with_other_workers])
def test_a_second_start_by_the_platform_keeps_the_held_work(project, stop, finish):
    """Nobody returned the work: the platform starts it again on its own, as it did after the hold."""
    card = _new_card(project, "Card")
    _new_run_finishes(project, card, "current")
    run = _dispatch_held(project, card)
    with _board(project) as conn:
        stop(conn, project, card, run)
        kanban_db.recompute_ready(conn)
        assert kanban_db.get_task(conn, card).status == "ready"
    _FINISHES[finish](project, card, "later")

    assert _shown(_one(project)) == _together(["The current text.", "The later text."], "current", "later")


def test_a_return_after_a_hold_shows_only_the_new_work(project):
    card = _new_card(project, "Card")
    _new_run_finishes(project, card, "current")
    run = _dispatch_held(project, card)
    with _board(project) as conn:
        assert kanban_db.block_task(conn, card, reason="Which colour?", expected_run_id=run)
        assert kanban_db.unblock_task(conn, card)
    _new_run_finishes(project, card, "new")

    assert _shown(_one(project)) == _of("new")


@pytest.mark.parametrize("first", [
    *_FINISHES.values(), _through_a_review(_reviewer_approves, None), _through_a_review(_reviewer_approves, claimed=False),
    _through_a_review(_owner_accepts, None, claimed=False), _through_a_review(_command_approves, None, claimed=False),
])
def test_finished_histories_without_a_hold(project, first):
    """Finish, optionally move, then close, correct or finish again after an explicit return."""
    expected = {}
    for title, finish in _FINISHES.items():
        card = _new_card(project, title)
        first(project, card, "old")
        _owner_reopens(project, card, None)
        finish(project, card, "new")
        expected[title] = _of("new")
    for title in ("Original", "Correction", "Scheduled", "Triage"):
        card = _new_card(project, title)
        first(project, card, "old")
        expected[title] = _of("old")
        if title == "Correction":
            _is_edited(project, card)
            expected[title] = (["Der verbesserte Text."], *_of("old")[1:])
        if title in ("Scheduled", "Triage"):
            _owner_moves(project, card, title.lower())
            _owner_accepts(project, card)

    assert {item["title"]: _shown(item) for item in _served(project, len(expected))} == expected


def test_two_closings_in_a_row_stand_behind_the_finished_text_in_their_order(project):
    card = _new_card(project, "Card")
    _new_run_finishes(project, card, "current")
    for words, name in (("Das erste Wort.", "first"), ("Das zweite Wort.", "second")):
        _closes_with(project, card, words, name)

    assert _shown(_one(project)) == _together(
        ["The current text.", "Das erste Wort.", "Das zweite Wort."], "current", "first", "second")


def test_closing_words_without_another_text_behind_them_bring_no_new_warning(project):
    """The finished work saved no text, or the closing only repeats it."""
    cards = {title: _new_card(project, title) for title in ("No text", "The same text")}
    with _board(project) as conn:
        run = kanban_db.claim_task(conn, cards["No text"]).current_run_id
        assert kanban_db.complete_task(conn, cards["No text"], expected_run_id=run)
    _new_run_finishes(project, cards["The same text"], "current")
    for card in cards.values():
        _closes_with(project, card, " The current text.\n", "current")

    for title, item in _by_title(project, 2).items():
        assert _shown(item) == _of("current"), title


def test_closing_words_in_place_of_a_text_that_is_gone_bring_both_warnings(project):
    card = _new_card(project, "Card")
    _new_run_finishes(project, card, "current")
    _execute(project, "UPDATE task_runs SET summary = NULL")
    _closes_with(project, card, _VERDICT, "review")

    assert _shown(_one(project)) == _together(
        [_VERDICT], "current", "review", warnings=[results.UNCONFIRMED_NOTE, results.CLOSING_NOTE])


@pytest.mark.parametrize("words, shown", [
    (" \n", []), ("Schöne Grüße, ありがとう", ["Schöne Grüße, ありがとう"]), ("Das\x00 Urteil.", [_VERDICT]),
], ids=["blank", "multibyte", "NUL"])
def test_closing_words_of_every_form_leave_the_finished_text(project, words, shown):
    card = _new_card(project, "Card")
    _new_run_finishes(project, card, "current")
    _closes_with(project, card, words, "review")

    assert _shown(_one(project)) == _together(
        ["The current text.", *shown], "current", "review", warnings=[results.CLOSING_NOTE] if shown else [])


def test_a_card_with_too_many_closing_words_for_one_answer_is_left_out_alone(project):
    """All its texts would have to be checked, however often it was closed."""
    _finish(project, title="Older", summary="The older text.")
    card = _new_card(project, "Closed too often")
    _new_run_finishes(project, card, "current")
    words = "Kuchen. " * (results._MAX_SOURCE_CHARACTERS // 9)
    for number in range(results._MAX_BYTES // len(words) + 1):
        _closes_with(project, card, f"{number} {words}", "review")

    found = _read(project)

    assert ([item["title"] for item in found["results"]], found["omitted"]) == (["Older"], 1)


def test_an_edit_behind_the_closing_words_is_finished_text_as_well(project):
    """Its run keeps one text of the edit. The full one of two stood on the card and went with the closing."""
    cards = {title: _new_card(project, title) for title in ("One text", "Two texts")}
    for title, card in cards.items():
        _FINISHES["owner"](project, card, "current")
        _is_edited(project, card, summary=_SHORT if title == "Two texts" else None, metadata=_details("edited"))
        _closes_with(project, card, _VERDICT, "review")

    found = _by_title(project, 2)

    saved = "current", "edited", "review"
    assert _shown(found["One text"]) == _together(["Der verbesserte Text.", _VERDICT], *saved)
    assert _shown(found["Two texts"]) == _together(
        [_SHORT, _VERDICT], *saved, warnings=[results.UNCONFIRMED_NOTE, results.CLOSING_NOTE])


@pytest.mark.parametrize("last", ["review", "edited"])
@pytest.mark.parametrize("finish", ["new run", "owner"])
def test_an_edit_in_front_of_the_closing_words_replaces_every_text_and_no_question(project, finish, last):
    """Questions of its own take the place of those of the closing words: both stand in one run."""
    card = _new_card(project, "Card")
    _FINISHES[finish](project, card, "current")
    _closes_with(project, card, _VERDICT, "review")
    _is_edited(project, card, metadata=_details("edited") if last == "edited" else None)

    assert _shown(_one(project)) == _together(["Der verbesserte Text."], "current", last, warnings=[])


@pytest.mark.parametrize("finish", _EARLIER)
def test_words_that_close_a_returned_card_say_that_an_older_text_exists(project, finish):
    """The worker was stopped before it finished again, so the text that was sent back is not the current one."""
    card = _new_card(project, "Card")
    _FINISHES[finish](project, card, "old")
    _owner_reopens(project, card, None)
    with _board(project) as conn:
        run = kanban_db.claim_task(conn, card).current_run_id
        assert kanban_db.block_task(conn, card, reason="Which price?", expected_run_id=run)
    _command_approves(project, card)

    assert _shown(_one(project)) == _together([_VERDICT], "review", warnings=[results.UNCONFIRMED_NOTE])


_DAY = 24 * 3600


@pytest.mark.parametrize("change", ["postpone", "move"])
def test_a_plan_change_hides_no_text_once_the_old_events_are_gone(project, change):
    """The clean-up keeps an approved plan change and takes the steps around it."""
    now = time.time()
    cards = {title: None for title in ("Finished", "Accepted", "Accepted by the owner")}
    with patch("time.time", return_value=now - 60 * _DAY):
        for title in cards:
            cards[title] = card = _new_card(project, title)
            with _board(project) as conn:
                run = kanban_db.claim_task(conn, card).current_run_id
                assert kanban_db.block_task(conn, card, reason="Which price?", expected_run_id=run)
    with patch("time.time", return_value=now - 50 * _DAY):
        for card in cards.values():
            _plan_changes(project, card, change, **({"to_status": "ready"} if change == "move" else {}))
            _owner_moves(project, card, "ready")
    with patch("time.time", return_value=now - 45 * _DAY), _board(project) as conn:
        run = kanban_db.claim_task(conn, cards["Finished"]).current_run_id
        assert kanban_db.complete_task(
            conn, cards["Finished"], result=_FULL, summary=_SHORT, metadata=_details("current"), expected_run_id=run)
    for title in ("Accepted", "Accepted by the owner"):
        with patch("time.time", return_value=now - 40 * _DAY):
            _hands_over(project, cards[title], "raphael-verifier", name="current")
        with patch("time.time", return_value=now - 5 * _DAY):
            (_reviewer_approves if title == "Accepted" else _owner_accepts)(project, cards[title])
    expected = {title: _of("current") for title in cards} | {"Finished": ([_FULL, _SHORT], *_KEPT, UNTESTED)}

    assert {title: _shown(item) for title, item in _by_title(project, 3).items()} == expected
    _cleaned_up(project)
    assert {title: _shown(item) for title, item in _by_title(project, 3).items()} == expected


def test_a_card_that_the_kernel_pauses_in_review_keeps_its_handed_over_text(project):
    """The kernel pauses a card without an approved model route when the board is opened: that ends no review."""
    cards = [_new_card(project, title) for title in ("First", "Second")]
    for card in cards:
        _hands_over(project, card, "raphael-verifier", name="current")
    for card in cards:
        _dashboard_approves(project, card)

    with _board(project) as conn:
        assert conn.execute(
            "SELECT count(*) FROM task_events WHERE json_extract(payload, '$.reapproval_required')").fetchone()[0]
    assert {title: _shown(item) for title, item in _by_title(project, 2).items()} == {
        "First": _of("current"), "Second": _of("current")}


def test_words_that_can_be_a_reviewers_are_unconfirmed_once_the_old_events_are_gone(project):
    """Only the events tell that nothing was handed over: without them these words may be the work's."""
    with patch("time.time", return_value=time.time() - 40 * _DAY):
        card = _new_card(project, "Handed over without words")
        with _board(project) as conn:
            run = kanban_db.claim_task(conn, card).current_run_id
            assert kanban_db.request_review(conn, card, reviewer="raphael-verifier", expected_run_id=run)
        _reviewer_approves(project, card)
    before = _one(project)
    _cleaned_up(project)
    after = _one(project)

    assert (before["notes"], before["warnings"][0]) == ([], results.NO_NOTE)
    assert (after["notes"], after["warnings"][0]) == ([], results.UNCONFIRMED_NOTE)
    assert results.NO_NOTE not in after["warnings"]


@pytest.mark.parametrize("column", ["blocked", "scheduled", "triage", "review"])
def test_an_edited_text_stays_when_the_owner_moves_the_accepted_card(project, column):
    """The edit is stored behind the approval, and the moves after it store nothing."""
    cards = {"Finished": _finishes_with_two_texts(project, "Finished"), "Handed over": _new_card(project, "Handed over")}
    _owner_moves(project, cards["Finished"], "review")
    _hands_over(project, cards["Handed over"], "raphael-verifier", name="current")
    for card in cards.values():
        _command_approves(project, card)
        with _board(project) as conn:
            assert kanban_db.edit_completed_task_result(conn, card, result="Der verbesserte Text.")
        _owner_moves(project, card, column)
        _owner_moves(project, card, "done")

    for title, item in _by_title(project, 2).items():
        assert _shown(item) == (["Der verbesserte Text."], *_KEPT, UNTESTED), title


def test_review_control_recommendation_and_planning_cards_are_not_the_owners_results(project):
    _finish(project, "Flyer", summary="Der Text.")
    _finish(project, "Check the flyer", assignee="raphael-verifier", summary="Die Prüfung ist fertig.")
    _finish(project, "Plan the flyer", assignee="raphael-planner", summary="Der Plan steht.")
    for kind in ("control", "recommendation"):
        card = _finish(project, f"A {kind} row", summary=f"Eine Zeile: {kind}.")
        _execute(project, "UPDATE tasks SET task_kind = ? WHERE id = ?", kind, card)

    found = _read(project)

    assert ([item["title"] for item in found["results"]], found["omitted"]) == (["Flyer"], 0)


def test_only_done_cards_of_the_same_project_are_read(project):
    kept = _finish(project, "Mine", summary="Mein Text.")
    foreign = _finish(project, "Another Project", summary="Ein fremder Text.")
    loose = _finish(project, "No Project", summary="Ein loser Text.")
    _execute(project, "UPDATE tasks SET project_id = 'p_other' WHERE id = ?", foreign)
    _execute(project, "UPDATE tasks SET project_id = NULL WHERE id = ?", loose)
    archived = _finish(project, "Archived", summary="Ein alter Text.")
    deleted = _finish(project, "Deleted", summary="Ein gelöschter Text.")
    with _board(project) as conn:
        assert kanban_db.archive_task(conn, archived)
        assert kanban_db.delete_task(conn, deleted)
        for status in ("todo", "ready", "blocked"):
            card = kanban_db.create_task(conn, title=status, project_id=project["id"], assignee="worker")
            conn.execute("UPDATE tasks SET status = ?, result = 'Noch offen.' WHERE id = ?", (status, card))
        conn.commit()

    assert kept and _notes(project) == [["Mein Text."]]
    assert _read({"id": "p_other", "board": project["board"]})["results"][0]["notes"] == ["Ein fremder Text."]
    assert _read({"id": "", "board": project["board"]}) == {"results": [], "omitted": 0}


def test_a_deleted_board_gives_an_empty_answer(project):
    _finish(project, summary=BIRTHDAY)
    assert _notes(project) == [[BIRTHDAY]]

    (kanban_db.board_dir(project["board"]) / "kanban.db").unlink()

    assert _read(project) == {"results": [], "omitted": 0}


# What must never reach the owner's screen.


# One board holds many works, and at most 50 of them are served at once.
_PRIVATE_TEXTS = [
    "Rufen Sie uns an: 0660 123 45 67.",
    "Reservierungen unter (01) 234 5678.",
    "Bestellen Sie unter 0660/1234567.",
    "Call (555) 123-4567 to book a table.",
    "Call 555-123-4567 to book a table.",
    "Telefonnummer: 234 56 78",
    "Rufen Sie uns an: 0660.123.45.67.",
    "Call 555.123.4567 to book a table.",
    "Call 555 123 4567 to book a table.",
    "Write to +43 660 1234567.",
    "Write to anna@cafe.example.",
    "The money goes to AT61 1904 3002 3457 3201.",
    "Abholung in der Praterstraße 12.",
    "Wir sind in der Mariahilfer Straße 45.",
    "Praterstr. 12 ist die Adresse.",
    "Abholung am Stephansplatz 3.",
    "Visit us at 12 Main Street.",
    "Visit us at 221B Baker Street.",
    "Die Adresse: Karmelitermarkt 5.",
    "Cafe Anna, 1020 Wien",
    "Das Cafe ist in 1020 Wien.",
    "Das Cafe liegt in A-8010 Graz.",
    "The cafe is at 48.2167, 16.3957 on the map.",
    "The file is in /srv/files/flyers.",
    "The file is in C:\\Users\\Anna\\Flyer.",
    "See https://example.com/flyer for it.",
    "See www.cafe-anna.example for it.",
    "Open flyer-final.pdf before printing.",
    "This follows t_a689ff96.",
    "Use the two files with ids 19 and 20.",
    "Use the file with ID: 16.",
    "The id is 42.",
    "Attachment 19 is the right one.",
    "The change is in 3f2c9ab41d.",
    "The raphael-verifier looked at it.",
    "See owner_to_check_before_printing.",
    "The flyer is ready to print.",
    "The flyer is ready for printing.",
    "The flyer is print-ready.",
    "The flyer is ready to be printed.",
    "The flyer can now be printed.",
    "You can print it now.",
    "You can send it to the printer.",
    "The flyer can go to the printer.",
    "Send it to the printer now.",
    "Go ahead and print it.",
    "You can use it as it is.",
    "It is good to go.",
    "It is approved for print.",
    "The flyer is approved.",
    "The page is fully tested.",
    "The page has been tested.",
    "The page was tested and works.",
    "The page was tested on all devices.",
    "All tests have passed.",
    "The checks all passed.",
    "Everything has been checked.",
    "Everything is correct.",
    "The page works perfectly.",
    "No further checks are needed.",
    "The text is error-free.",
    "Not only is it pretty, it is ready to print.",
    "The text is not long and is ready to print.",
    "Der Flyer ist druckfertig.",
    "Der Flyer kann jetzt gedruckt werden.",
    "Sie können den Flyer jetzt drucken.",
    "Du kannst es jetzt an die Druckerei schicken.",
    "Schick es an die Druckerei.",
    "Der Text kann so verwendet werden.",
    "Der Text ist freigegeben.",
    "Die Druckfreigabe liegt vor.",
    "Alles wurde vollständig geprüft.",
    "Alles ist geprüft.",
    "Damit ist alles geprüft.",
    "Der Text wurde geprüft.",
    "Alles in Ordnung.",
    "Die Seite funktioniert einwandfrei.",
    "Alle Tests sind bestanden.",
    "Es sind keine weiteren Prüfungen nötig.",
    "Der Text ist fehlerfrei.",
]


@pytest.mark.parametrize("texts", [_PRIVATE_TEXTS[:45], _PRIVATE_TEXTS[45:]], ids=["first half", "second half"])
def test_a_private_or_unsupported_paragraph_entry_or_title_is_hidden_and_flagged(project, texts):
    for minute, private in enumerate(texts):
        _finish(
            project, private, at=f"2026-12-20T10:{minute:02}:00+01:00", summary=f"Vorher.\n\n{private}\n\nNachher.",
            metadata={"owner_to_check_before_printing": [private, QUESTION], "limits": [LIMIT, private]})
    # No title is left to know a work by, but the newest one comes first.
    found = dict(zip(reversed(texts), _served(project, len(texts))))

    def hidden(private):
        item = found[private]
        return (
            _shown(item) == (["Vorher.\n\nNachher."], [QUESTION], [LIMIT], [
                results.HIDDEN_NOTE, results.PARTIAL_CHECKS, results.PARTIAL_LIMITS, results.NO_TEST])
            and item["title"] == check_owner_text(None, "title")
            and private not in json.dumps(item, ensure_ascii=False))

    assert _wrong(texts, hidden) == []


def test_a_safe_paragraph_or_a_denied_claim_stays(project):
    works = {safe: f"Work {number}" for number, safe in enumerate((
        "The flyer is not ready to print.",
        "Der Flyer ist noch nicht druckfertig.",
        "The page was never fully tested.",
        "The flyer cannot be printed yet.",
        "Der Flyer kann noch nicht gedruckt werden.",
        "Do not print it before the price is approved.",
        "Do not send it to the printer yet.",
        "Should I send it to the printer?",
        "I sent the flyer to the printer.",
        "Schick es noch nicht an die Druckerei.",
        "Please check whether it is ready to print.",
        "Not everything has been checked.",
        "Ist alles richtig geschrieben?",
        "It was tested on one phone only.",
        "Nothing was tested.",
        "Der Text wurde nicht geprüft.",
        "Address: not known yet.",
        "Der Flyer wird in 1500 Exemplaren gedruckt.",
        "Am 01.02.2027 um 18.30 Uhr und am 05.01.2027",
        "Wien, 2. Bezirk",
        "Montag bis Samstag, 8 bis 11 Uhr",
        "The offer starts on 01-02-2027 and ends on 2027-03-01.",
        "Am 23.12.2026 um 18.30 Uhr, 2026-12-23",
        "Preise von 2026: 0,60 und 1,80 und 1.250,00",
        "The file size is 2368 bytes.",
        "No street, phone or web address was invented.",
        "Hering  2,50 und Matjeshering  4,90",
        "Für 10, 20, 30 oder 40 Personen",
        "Your phone needs 2 minutes.",
        "The password is not saved in this note.",
    ))}
    for safe, title in works.items():
        _finish(project, title, summary=safe, metadata={"limits": [safe]})
    found = {item["title"]: item for item in _served(project, len(works))}

    assert _wrong(works, lambda safe: _shown(found[works[safe]]) == (
        [safe], [], [safe], [results.NO_CHECKS, results.NO_TEST])) == []


@pytest.mark.parametrize("note", [
    f"Der Schlüssel ist {_KEY}",
    f"Der Schlüssel ist {_KEY[:20]}\n{_KEY[20:]}",
    f"Der Schlüssel ist {_KEY[:20]}\n\n  {_KEY[20:]}",
    f"Der Schlüssel\n\n{_KEY[:20]}\n\n{_KEY[20:]}",
    "Der Schlüssel\n\n" + "\n\n".join(_KEY[at:at + 9] for at in range(0, len(_KEY), 9)),
    f"Der Schlüssel ist {_KEY[:20]}\u200b\n\n{_KEY[20:]}",
    "The password:\n\nhunter2hunter2",
    "Das Passwort:\n\nsommerfest",
    "Kennwort lautet sommer2026",
    "Die PIN ist 4711",
], ids=range(10))
def test_a_secret_anywhere_in_a_text_hides_the_whole_text_and_keeps_the_warnings(project, note):
    _finish(project, result=f"Vorher.\n\n{note}\n\nNachher.", summary="Der Text ist da.", metadata=DETAILS)

    item = _one(project)

    assert (item["notes"], item["checks"], item["limits"]) == (["Der Text ist da."], [QUESTION], [LIMIT])
    assert item["warnings"] == [results.HIDDEN_NOTE, results.NO_TEST]


@pytest.mark.parametrize("secret", [
    "9" * 8 + ":" + "a" * 30,
    "eyJ" + "a" * 10,
    "xapp-" + "7" * 800 + "-" + "a" * 10,
    "-----BEGIN PRIVATE KEY-----" + "a" * 900 + "-----END PRIVATE KEY-----",
    "https://example.invalid/?" + "a" * 800 + "&token=sample",
    "//user:" + "a" * 800 + "@example.invalid",
    "Bearer" + " " * 800 + "a" * 16,
    "DB_PASS" + " " * 800 + "=sample",
    '"access_token": "' + "a" * 800 + '"',
    "Pass" + "\n" * 800 + "word: sample",
], ids=range(10))
def test_no_cut_can_expose_a_secret(secret):
    for cut in (results._PIECE, results._PIECE - results._OVERLAP):
        for offset in range(min(len(secret), results._OVERLAP) + 1):
            text = "A" * (cut - offset - 1) + " " + secret + " End."
            # A text that is one piece once its gaps are short is cut nowhere. One letter more in front of it changes
            # nothing there, so every 16th place stands for those beside it.
            if offset % 16 and len(results._LONG_GAP.sub(results._short_gap, text)) <= results._PIECE:
                continue
            # Only this part of the check cuts, and what it finds is a secret for the whole check.
            assert (results._secret_in_lines if offset else results._holds_secret)(text), (cut, offset)
    assert not results._holds_secret("The menu has two pages. " * 100)


@pytest.mark.parametrize("line", [
    "Key points: use the keyboard. Password safety matters.",
    "8 people = 1 cake; 16 people = 2 cakes. What does it cost?",
    "Schlüssel: bitte an der Kasse abgeben. Öffnungszeiten: 08:15 bis 16:30.",
    "Preis | Menge | Summe\nApfel | 2 | 4,50 €\nhttps://example.invalid/menu?page=2&lang=en",
])
def test_long_prose_does_not_turn_into_a_secret_at_a_cut(line):
    assert not results._holds_secret((line + "\n") * 60)


def test_a_split_token_at_the_start_of_a_line_keeps_its_boundary():
    # Joining every line puts a letter before the prefix. A window that
    # starts at that prefix still has the boundary the token rule needs.
    note = "Ink. " * (results._PIECE // 5 + 1) + "A\nfc-" + "b" * 6 + "\n" + "c" * 5 + "\nEnd."
    assert results._shown_note(note) == ("", [results.HIDDEN_NOTE])


def test_a_secret_split_over_list_entries_hides_that_list_only(project):
    _finish(project, summary="Der Text ist da.", metadata={
        "owner_to_check_before_printing": ["Vorher.", _KEY[:20], _KEY[20:], "Nachher."], "limits": [LIMIT]})

    item = _one(project)

    assert (item["notes"], item["checks"], item["limits"]) == (["Der Text ist da."], [], [LIMIT])
    assert item["warnings"] == [results.PARTIAL_CHECKS, results.NO_TEST]


# Sentences of a finished work, by what they give away or claim. The first
# line of each group is the review's, the others are of the same kind.
_HIDDEN = {
    # The owner decided on 2026-12-26 that a token and the key of a program count like a password. The last sentence is
    # harmless and withheld with them.
    "a token or the key of a program": [
        "Der Token wurde geändert. Neu ist Blume77.", "The token, butterfly, is on the card.",
        "The page asks for a token. Type butterfly.", "The API key changed. New one: Blume77",
        "The page keeps the token for the visitor.",
    ],
    "secrets": [
        "Das Passwort für das WLAN ist sommer2026.", "The password for the booking page is summer2026.",
        "The password is summerparty.", "Das Passwort ist sommerfest.", "Passwort sommer2026",
        "Log in as anna with the password summer2026.", "PIN 4711", "Der PIN-Code für die Tür ist 4711.",
        "Der Türcode ist 4711.", "WLAN-Schlüssel: sommer2026",
        "Das Kennwort für die Kasse lautet kuchen88.", "Mit dem Passwort blumenwiese kommst du hinein.",
        "Der Zugangscode zum Lager ist 90210.", "Das WLAN-Passwort heißt Kirschkuchen.",
        "Das Passwort wurde auf sommer2026 geändert.", "sommer2026 ist das Passwort für das WLAN.",
        "Geheimzahl der Karte: 2580", "Das neue Passwort für die Seite ist\nsommer2026",
        "Use the door code 4711.", "The alarm code is 2580.", "The Wi-Fi password is cafe-anna-guest.",
        "Login: anna, password: rose", "The login for the shop is anna and the password is rose.",
        "The passcode was changed to 778899.", "Your PIN: 2580", "Enter the password 'rose' on the first page.",
        "I set the password to butterfly.", "Der Code für das Tor ist 4711.", "Passwort (neu): sommerfest", "Here is the password.\nsummer2026", "Das Codewort ist sommerfest.",
    ],
    "claims": [
        "Approved.", "Status: approved", "Tests passed.", "All 12 tests passed.", "Both checks passed.",
        "The review passed.", "The flyer was reviewed.", "I tested the page and it works.", "No errors were found.",
        "The PDF opens in every viewer.", "Print it now.", "Legally compliant.", "Der Flyer ist genehmigt.",
        "Der Flyer ist abgenommen.", "Alle 12 Tests bestanden.", "Es wurden keine Fehler gefunden.",
        "Alle Preise sind richtig.",
        "The text was proofread twice.", "Anna approved the flyer.", "The prices were verified.",
        "The calculator was tested with 30 people.", "We found no mistakes.", "The flyer meets all legal requirements.",
        "Approved without changes.", "The flyer has no photo and was approved.", "The prices are correct.",
        "Nothing is missing, the flyer is approved.",
        "Geprüft und für gut befunden.", "Der Text wurde von Anna abgenommen.", "Status: genehmigt",
        "Die Prüfung wurde bestanden.", "Wir haben keine Fehler gefunden.", "Alle Angaben stimmen.",
        "Druck es jetzt.", "Der Flyer ist rechtlich einwandfrei.", "Die Seite wurde auf dem Handy getestet.",
        "Die Datei öffnet sich in jedem Programm.", "Das ist die genehmigte Fassung.",
        "The calculator works.", "Ohne Änderungen genehmigt.", "With no photo it was approved.",
    ],
    "places": [
        "Das Cafe liegt in 8010 Graz.", "Das Cafe ist in Wien 1020.", "Das Cafe ist am Kärntner Ring 12.",
        "Das Cafe ist am Karmelitermarkt 5.", "Abholung am Kurfürstendamm 21.", "Am Hof 5",
        "Visit us at 4 Church Close.",
        "Lieferung nach 6020 Innsbruck.", "Wir kommen aus Linz 4020.", "Treffpunkt am Graben 7.",
        "Im Tal 12 steht die Backstube.", "An der Alten Donau 9 gibt es Kaffee.", "Der Laden ist Unter den Linden 5.",
        "Karmelitermarkt 5, bei Anna", "Die Adresse ist Praterstern 4.",
        "Meet us at 17 Rose Gardens.", "The shop is in 10115 Berlin.", "The bakery is at Rosenhof 3.",
        "Pick it up at 22 Station Way.", "The cafe is in Vienna 1020.", "The address is Rosenhof 3.",
        "Unser Laden: Alter Markt 3",
        "Karlsplatz 5 Wien", "The shop is in 20095 Hamburg.", "Abholung: 8010 Graz", "Cafe Anna 8010 Graz",
    ],
    "contacts": [
        "Ruf Anna an unter 1 234 56 78.", "Instagram: cafeanna",
        "Ruf uns an: 234 56 78", "Ihre Nummer ist 234 56 78.", "Anna erreichst du unter 676 123 456.",
        "Folge uns auf Instagram als cafeanna.", "Schreib Anna auf Telegram: annacafe", "Der Instagram-Name ist cafeanna.",
        "Call Anna at 234 5678.", "Our number is 1 234 567.", "Text us on 234 567 89.", "Facebook: cafe.anna",
        "Find us on TikTok: cafeanna", "Skype: anna.huber", "Write to anna (at) cafe-anna (dot) example.",
        "Tag us with @cafeanna.",
        "anna at cafe-anna dot com",
    ],
    "internal details": [
        "This was run 42.", "The ids of the files are 19 and 20.", "Use file number 16 and file number 14.",
        "The worker ran in a sandbox on the kanban board.",
        "Siehe Lauf 42.", "Die Datei Nummer 16 ist die richtige.", "Die IDs der Dateien sind 19 und 20.",
        "Aufgabe Nr. 118 enthält den alten Text.", "Der Dispatcher hat die Karte neu gestartet.",
        "Der Text kam aus einer Sandbox.",
        "Run #42 made this text.", "Task 118 holds the old text.", "The dispatcher started it again.",
        "The worktree was clean.", "File no. 16 is the flyer.", "The card is on the Kanban board.",
        "Attachment number 19 is the flyer.", "The subagent wrote the text.",
    ],
    "answered requests": [
        "Has the price been approved? Yes.",
        "Is the flyer ready to print? Yes, it is.", "Is it approved? It is.", "Is the text correct? Of course.",
        "Can it be printed? Go ahead.", "Confirm that the price is right. It is approved.",
        "Please check that everything is correct. All tests passed.", "Has the price been approved?\nYes.",
        "The flyer is ready to print, right?", "Confirm that it looks good, it was tested.",
        "Can you print it now that it is approved?", "Yes.",
        "Ist der Preis genehmigt? Ja.", "Wurde der Text geprüft? Ja, von Anna.",
        "Kann der Flyer gedruckt werden? Ja, er ist druckfertig.", "Bitte prüfen, ob alles stimmt. Alles ist geprüft.",
        "Das Foto ist freigegeben, oder?", "Ja, alles gut.",
        "Wurde es geprüft? Natürlich.", "Is the flyer finished? Anna said yes.",
        "Approved, right?", "Confirm that it is fine because it was tested.", "Is it ready to print? Anna says it is.",
    ],
    "secrets by a short word": [
        "WLAN: CafeAnna, PW: sommer2026", "WLAN-PW: sommer2026", "PW sommer2026", "Pwd: sommer2026",
        "Wifi pw is sommer2026.", "Das PW ist sommer2026.", "Passw.: sommer2026", "Netzwerkschlüssel: sommer2026",
        "WPA2: sommer2026", "Schlüssel: sommer2026", "Tür: Code 4711", "Der Code ist 4711.",
        "Use the code 4711 for the door.", "Unlock code 9921",
        "pw: sommer2026", "PW = sommer2026", "WLAN PW sommer2026", "PW lautet sommer2026", "PWD sommer2026",
        "pwd is summer2026", "passw. sommer2026", "Netzwerk-Schlüssel sommer2026", "NETZWERKSCHLÜSSEL: SOMMER2026",
        "Sicherheitsschlüssel: sommer2026", "Network key: summer2026", "The security key is summer2026.",
        "WPA: sommer2026", "WPA3 sommer2026", "WPA2-Schlüssel: sommer2026", "SCHLÜSSEL: SOMMER2026",
        "Der Schlüssel für das WLAN ist sommer2026.", "Key: summer2026", "Code: 4711", "CODE 4711", "code is 4711",
        "Der Code lautet 4711.", "Der Code ist: 4711", "Unlock-Code: 9921", "The code is 9921.", "Code „4711“",
        "WLAN: sommer2026", "Wifi: Gast2026!", "WLAN Zugang: sommer2026", "Schlüssel WLAN: sommer2026",
        "Zugang: anna2026", "W-LAN: sommer2026", "WLAN: 12345678", "Zahlencode 4711", "Code: 47 11", "Alarmanlage 4711",
    ],
    # The other names of a code, a key and a login, which the first groups do not hold.
    "secrets by another name": [
        "Ihr Bestätigungscode lautet 471142.", "Bestätigungscode: 4711", "Der Sicherheitscode ist 4711.",
        "Freischaltcode 4711", "Der Aktivierungscode lautet A7B9-C3D4.", "Der Einmalcode ist 471142.",
        "Der Verifizierungscode ist 471142.", "Der Eingangscode ist 4711.", "Zutrittscode: 4711",
        "Der Zugriffscode lautet 4711.", "Der Entsperrcode ist 4711.", "Der Kassencode ist 4711.", "Garagencode 4711",
        "Der Hauscode für die Gäste ist 4711.", "SICHERHEITSCODE: 4711", "Die PUK ist 47114711.", "TAN: 471142",
        "The OTP is 471142.", "CVV: 123", "Der Lizenzschlüssel lautet ABCD-1234-EFGH-5678.",
        "Lizenzschlüssel: ABCD-1234-EFGH-5678", "Der API-Schlüssel ist ABCD-1234-EFGH-5678.",
        "Aktivierungsschlüssel ABCD-1234-EFGH-5678", "Zugangsschlüssel: ABCD-1234-EFGH-5678",
        "The API key is ABCD-1234-EFGH-5678.", "The license key is ABCD-1234-EFGH-5678.",
        "Use the access key ABCD-1234-EFGH-5678.", "The private key is ABCD-1234-EFGH-5678.",
        "The recovery key is ABCD-1234-EFGH-5678.", "Das Zugriffstoken lautet ABCD-1234-EFGH-5678.",
        "The access token is ABCD-1234-EFGH-5678.", "Der Token ist ABCD-1234-EFGH-5678.",
        "Passwörter: sommer2026 und winter2026", "Die Passwörter sind sommer2026 und winter2026.",
        "Die Kennwörter lauten sommer2026 und winter2026.", "Paßwort: sommer2026", "Logindaten: anna / sommer2026",
        "Die Anmeldedaten sind anna und sommer2026.", "The credentials are anna and summer2026.",
        "Der Mastercode ist 4711.", "Schließfachcode: 4711", "Der Lagercode ist 4711.", "Kopplungscode 471142",
        "Die Kartenprüfnummer ist 4711.", "The client secret is ABCD-1234-EFGH-5678.",
    ],
    "secrets in other words": [
        "Die Türcodes sind 4711 und 4712.", "Door codes: 4711, 4712", "The door codes are 4711 and 4712.",
        "Die PINs sind 4711 und 4712.", "Die Zugangscodes sind 4711 und 4712.", "Codes: 4711 und 4712",
        "The codes are 4711 and 4712.", "Backup codes: 4711 4712 4713", "Der Code am Eingang ist 4711.",
        "Der Code an der Hintertür lautet 4711.", "Der Code vom Tresor ist 4711.", "The code at the back door is 4711.",
        "The code on the safe is 4711.", "Code für die Kasse: 4711", "Der Code ist jetzt 4711.",
        "The code is now 4711.", "Der Code wurde auf 4711 geändert.", "The code was changed to 4711.",
        "Gib 4711 als Code ein.", "4711 ist der Code.", "4711 is the code.", "Use 4711 as the code.",
        "Die Schlüssel sind ABCD-1234 und EFGH-5678.", "Der Schlüssel lautet ABCD-1234.", "The key is ABCD-1234.",
        "API keys: ABCD-1234 and EFGH-5678", "Access tokens: ABCD-1234 and EFGH-5678", "Username: anna, pass: Blume77",
        # An umlaut in two characters, as some computers store it.
        "Der Tu\u0308rcode ist 4711.", "WLAN-Schlu\u0308ssel: sommer2026",
    ],
    # A value that ends in a sign of its own, before its name or below a blank line.
    "secrets that end in a sign": [
        "Sommer2026! ist das Passwort für das WLAN.", "Ich habe Sommer2026! als Passwort gesetzt.",
        "Bitte Sommer2026! als Passwort eingeben.", "I used Summer2026! as the password for the page.",
        "Use Summer2026! as the password.", "Summer2026! is the password for the booking page.",
        "Log in with anna and Summer2026! as password.", "Sommer2026! ist das Passwort.",
        "Summer2026! is the password.", "I used Summer2026! as the password.",
        "Ich habe Sommer2026! als Passwort genommen.", "Blume77! ist die neue PIN-Phrase und das Kennwort.",
        "Kuchen88? ist das Kennwort für die Kasse.", "anna und Sommer2026! sind die Zugangsdaten.",
        "Mit Sommer2026! als Passwort kommst du hinein.", "Passwort\n\nSommer2026!",
        "Benutzer: anna\nPasswort: siehe unten\n\nSommer2026!",
    ],
    # A password that is an ordinary word.
    "secrets that are a plain word": [
        "The password was changed to butterfly.", "The password has been set to butterfly.",
        "The password was set to butterfly.", "The password is set to butterfly.",
        "I used butterfly as the password.", "Use butterfly as the password.", "I picked butterfly as the password.",
        "butterfly is the password for the page.", "Password butterfly", "User anna, password butterfly",
        "Password for the page: butterfly", "The Wi-Fi password is butterfly now.", "Passwort kirschkuchen",
        "Passwort Kirschkuchen", "Benutzer anna, Passwort kirschkuchen", "Passwort – kirschkuchen",
        "Passwort (kirschkuchen)", "Passwort für die Seite: kirschkuchen",
        "Ich habe kirschkuchen als Passwort gesetzt.", "kirschkuchen ist das Passwort für das WLAN.",
        "Kirschkuchen ist das Passwort.", "Das Passwort bleibt kirschkuchen.",
        "Das Passwort lautet jetzt kirschkuchen.", "Das Passwort ist ab heute kirschkuchen.",
        "Das WLAN hat das Passwort kirschkuchen.",
    ],
    # A code of a door or a safe that is called just so.
    "secrets by the name code": [
        "I set the code to 4711.", "I changed the code to 4711.", "The code will be 4711.", "The code stays 4711.",
        "The code for the back door of the shop in the yard is 4711.", "The door opens with 4711, that is the code.",
        "The combination is 4711.", "Ich habe den Code auf 4711 gesetzt.", "Ich habe den Code auf 4711 geändert.",
        "Den Code habe ich auf 4711 geändert.", "Der Code bleibt 4711.", "Der Code heißt 4711.",
        "Der neue Code heißt 4711.", "Der Code für die hintere Tür im Hof beim Lager ist 4711.",
        "Tippe 4711 ein, das ist der Code.", "Die Kombination ist 4711.", "Code (neu): 4711", "Code (4711)",
        "Code – 4711", "Zahlenschloss: 4711", "Safe: 4711", "Tresor: 4711", "CVC 123", "Code: 471",
    ],
    # A key, a pass or a secret that is called just so.
    "secrets by the name key": [
        "Use the key ABCD-1234-EFGH-5678.", "Enter the key ABCD-1234-EFGH-5678.",
        "Enter the key ABCD-1234-EFGH-5678 to start the program.", "I entered ABCD-1234-EFGH-5678 as the key.",
        "The key is now ABCD-1234-EFGH-5678.", "The key is: ABCD-1234-EFGH-5678",
        "The key for the program is ABCD-1234-EFGH-5678.", "Schlüssel ABCD-1234-EFGH-5678",
        "Schlüssel (neu): ABCD-1234-EFGH-5678", "Der Schlüssel ist jetzt ABCD-1234-EFGH-5678.",
        "Der Schlüssel für das Programm ist ABCD-1234-EFGH-5678.",
        "Der Schlüssel für das Programm lautet ABCD-1234-EFGH-5678.",
        "Mit dem Schlüssel ABCD-1234-EFGH-5678 startet das Programm.", "Pass Blume77", "Secret ABCD-1234",
        "Benutzerdaten: Blume77",
    ],
    "places by a plain address": [
        "Hauptstr 5", "Taborstraße Nr. 5", "Taborstraße Nummer 5", "Tabor-Str 5", "Mariahilfer Gürtel 20",
        "Neubauer Kai 4", "Graben 12", "Wien 1020", "Cafe Anna, Wien 1020", "Graz 8010",
        "HAUPTSTR 5", "hauptstr. 5", "Hauptstr. Nr. 5", "Taborstrasse nr 5", "TABORSTRASSE NR. 5", "Taborgasse Nr. 5",
        "Tabor-Straße 5", "MARIAHILFER GÜRTEL 20", "mariahilfer gürtel 20", "Mariahilfer Gürtel Nr. 20",
        "NEUBAUER KAI 4", "Franz-Josefs-Kai 27", "Hoher Markt Nr. 5", "Hauptplatz Nr. 3", "Am Graben 12", "GRABEN 12",
        "Cafe Anna, Graben 12", "Das Cafe ist am Graben 12.", "WIEN 1020", "wien 1020", "Vienna 1020", "Wien, 1020",
        "Wien-1020", "Das Cafe ist in Wien 1020.", "Linz 4020", "Cafe Anna, Graz 8010",
        "Taborstraße Nummer: 5", "Wien (1020)", "Wien 1020 Österreich",
    ],
    # Sentences that only their words give away: no pattern knows their form.
    "a password in a German sentence": [
        "Ich habe das Passwort neu gesetzt. Du kommst jetzt mit Blume77 hinein.",
        "Das alte Passwort ging nicht mehr. Neu ist Blume77.", "Zum Anmelden brauchst du anna und Blume77.",
        "Der Zugang ist anna mit Blume77.", "Zugang zur Seite: anna, Blume77", "Passwort geändert! Neu: Sommer2026!",
        "Ich habe mich als anna mit Rose88 angemeldet.", "Das Passwort ist der Name unserer Katze: minka.",
        "Das Passwort lautet minka (klein geschrieben).", "Das Passwort, minka, habe ich nicht geändert.",
        "minka ist noch das alte Passwort.", "Das Passwort bleibt vorerst minka.",
        "Das Passwort bleibt wie besprochen minka.", "Die Seite ist mit einem Passwort geschützt (minka).",
        "Ich habe das Passwort auf minka zurückgesetzt.", "Das Passwort wurde in minka geändert.",
        "Ich habe das Passwort in minka geändert.", "Das Passwort ist im Moment minka.",
        "Das Passwort ist vorläufig minka.", "Das Passwort ist also minka.", "Das Passwort ist für alle minka.",
        "Das Passwort ist für beide Seiten minka.", "Das Passwort ist wie bisher minka.", "**Passwort**: minka",
        "Hier ist das Passwort, das du wolltest: minka", "Ich habe mich für das Passwort minka entschieden.",
        "Das Passwort könnte minka sein.",
    ],
    "a password in a German sentence, second half": [
        "Bitte prüfe, ob das WLAN-Passwort minka noch stimmt.",
        "Stimmt das WLAN-Passwort minka noch?", "Ist minka noch das richtige WLAN-Passwort?",
        "Ist das WLAN-Passwort noch minka?", "Das WLAN-Passwort minka stammt aus deiner Nachricht.",
        "Ich habe das Passwort minka aus deiner Nachricht übernommen.",
        "Ich habe das Passwort minka verwendet, das auf dem alten Schild steht.",
        "Für die Buchungsseite habe ich das Passwort minka gesetzt.",
        "Ich habe für die Buchungsseite das Passwort minka eingestellt.",
        "Das Passwort minka steht in großer Schrift auf dem Schild.", "Ich habe das Passwort minka gelassen.",
        "Ich habe das Passwort nicht geändert, also minka.", "Jeder Gast kann das Passwort minka lesen.",
        "Dein neues WLAN-Passwort, apfelbaum, steht auf Seite zwei.", "Das alte Passwort apfelbaum geht nicht mehr.",
        "Das Passwort ist in allen drei Sprachen apfelbaum.", "Das Passwort der Gäste (apfelbaum) ist fett gedruckt.",
        "Für die Galerie habe ich das Passwort rosengarten gewählt.",
        "Apfelbaum war als Passwort zu kurz, deshalb habe ich rosengarten genommen.",
        "Das Passwort rosengarten hat elf Buchstaben.",
        "Der Ordner ist gesperrt, das Passwort ist hobel wie letztes Jahr.",
        "Ich habe dem Ordner das Passwort hobel gegeben.", "Der Kassier wollte ein Passwort, jetzt ist es hobel.",
        "Druck bitte das Passwort hobel auf die Eintrittskarte.", "Der Ordner will ein Passwort. Tippe hobel.",
        "Wir haben über das Passwort geredet, und hobel hat gewonnen.", "Der Code wurde geändert. Neu ist 4711.",
        "Das Passwort wurde lavendel.",
        # A word that only ends or starts like the name of a key or of a Kennwort.
        "Passwort geändert! Neu: Whiskey", "Ich habe das Passwort monkey gesetzt.",
        "Das Passwort Whiskey steht auf der Karte.",
    ],
    # The same in English.
    "a password in an English sentence": [
        "I set a new password. You get in with Blue77 now.", "You can log in with anna and Blue77.",
        "Sign in as anna with Blue77.", "Password changed! New one: Summer2026!", "I signed in as anna using Moon88.",
        "The password is sunflower (all lower case).", "The password is of course sunflower.",
        "The password is, as agreed, sunflower.", "You need the password sunflower to open it.",
        "You need a password to open it. It's sunflower.", "The page is protected by a password, sunflower.",
        "The page is password protected (sunflower).", "The page is password-protected: sunflower",
        "Type in sunflower when it asks for a password.", "When the page asks for the password, type in sunflower.",
        "I set the password for the page to sunflower.", "I changed the password for the page to sunflower.",
        "The password is for now sunflower.", "The password is sunflower so guests can remember it.",
        "The password is sunflower because it is easy to remember.", "The password is sunflower but you can change it.",
        "The password is sunflower - please change it.", "The password is sunflower without a capital letter.",
        "The password is sunflower with a small s.", "The password is sunflower in lower case.",
        "The password is sunflower at the moment.", "The password is sunflower if you want to try it.",
        "The password is sunflower to keep it simple.", "The password is sunflower by default.",
        "The password sunflower also works on the phone.", "The password sunflower should be changed.",
    ],
    "a password in an English sentence, second half": [
        "**Password**: sunflower", "The password could be sunflower.", "The password might be sunflower.",
        "The password used to be sunflower.", "The password, sunflower, is on the card.",
        "The password on the card says sunflower.", "The passphrase is sunflower garden gate.",
        "User anna, pass sunflower", "user: anna, pass: sunflower", "The credentials are anna and sunflower.",
        "The flyer shows the Wi-Fi password sunflower in large letters.",
        "I used the password sunflower as a placeholder; replace it with the real one.",
        "Confirm that sunflower is still the Wi-Fi password.", "Is the Wi-Fi password sunflower still right?",
        "Is the Wi-Fi password still sunflower?", "Is sunflower still the Wi-Fi password?",
        "I set the password for the booking page to sunflower. Please change it.",
        "The Wi-Fi password sunflower comes from the old sign.", "I left the password at sunflower.",
        "Your new Wi-Fi password, rainbow, is on the second page.",
        "If the router asks for a password, rainbow is the right one.",
        "The password is rainbow in all three languages of the sign.",
        "The password you gave me (rainbow) is too short for the router.", "Password hint: the value is rainbow.",
        "The password for the guests (rainbow) is printed in bold.",
        "Rainbow was too short as a password, so I took moonlight.",
        "The song sheets are locked, the password is tulip as last year.", "The folder wants a password. Type tulip.",
        "We talked about the password, and tulip won.", "The code changed. The new one is 4711.",
        "Tulip remains the password for the song sheets.", "The password is new. Anna chose it. She took butterfly.",
        "Pass: monkey", "Password changed! New one: Mickey", "Is the Wi-Fi password still monkey?", "Password changed. Kenwood",
    ],
    # The value stands in a paragraph of its own.
    "a password below its name": [
        "The page asks for a password.\n\nUse sunflower.", "You need the password.\n\nsunflower",
        "Password\n\n- sunflower", "Here is the new password.\n\nsunflower\n\nPlease keep it.",
        "Die Seite fragt nach dem Passwort.\n\nNimm minka.", "Passwort\n\n1. minka",
        "Hier das Passwort.\n\nminka\n\nBitte merken.",
    ],
    # A plain word, three digits or a value that is spelled out.
    "a short key or code": [
        "The key is butterfly.", "Der Schlüssel ist schmetterling.", "The code is butterfly.",
        "Der Code ist kirschkuchen.", "471 is the code.", "Der Code 471 gilt ab Montag.",
        "The password is b u t t e r f l y.", "The PIN is four seven one one.", "The key is 12.", "The token is butterfly.",
        # A key in groups needs no name.
        "VK7JG-NPHTM-C97JM-9MPGT-3V66T", "Hier ist er: ABCD-1234-EFGH-5678", "Windows: VK7JG-NPHTM-C97JM-9MPGT-3V66T",
        "The flyer is printed.\nVK7JG-NPHTM-C97JM-9MPGT-3V66T\nThe page is done.",
    ],
    # A typing mistake in the name, or a name that no list held.
    "a secret with an unusual name": [
        "Paswort für die Kasse ist torte.", "The pasword for the photo page is candle.", "Passwrot geändert, jetzt pinsel.",
        "The combination of the lock is 30 60 90.", "Das geheime Wort für den Verteiler ist oliven.",
        "The tablet logs in with Anna2024 as before.", "Tastencode neu: 4711", "Der Kode für die Tür ist 4711.",
        "Das Kodewort für die Kasse ist kirschkuchen.", "Die Zugangskennung für die Kasse ist kirschkuchen.",
        "The recovery phrase for the tablet is butterfly.", "The security answer is butterfly.", "psw for the till: butterfly",
        # An entry: with a number or a letter behind the name, joined to another word, beside a program, in Russian.
        "PIN1: 4711", "PW1: Blume77", "Pass1: Blume77", "Code1: 4711", "CodeA: 4711", "Türcode2: 4711", "Sicherheitscode1: 4711",
        "TAN1: 471142", "Login1: Blume77", "Key1: ABCD-1234-EFGH-5678",
        "Kassenpin: 4711", "Handypin: 4711", "adminPass: Blume77", "WLANPW: Blume77", "Mytoken: Blume77", "Pins: 4711 und 4712",
        "P.I.N.: 4711", "Kenn-Wort: Blume77", "2FA: 471142",
        "GitHub Key: 4711", "Docker Code: Blume77", "Encryption key: 4711",
        "Код: 4711", "ПИН: 4711", "Ключ: ABCD-1234-EFGH-5678", "Пароль: Blume77",
        # An underscore hid the name in a title.
        "DOOR_PIN: 4711", "Door_Code: 4711", "_PIN:_ 4711",
        # A word that is harmless in a sentence, directly behind the name.
        "Passwort: geheim", "PIN: geheim", "Code: secret", "Pass: password",
    ],
    "a number in a long sentence beside a code": [
        "The key for the box is new. You will find it on the back of the blue folder: AB12.",
        "Everybody who comes early has to type 4711 on the little box at the door. The code changed on Monday.",
        "The safe has a new combination. Turn it to the left until you see 30, then right to 60 and back to 90.",
    ],
    # The sentence names no secret, only what it opens.
    "a number that opens something": [
        "Unlock the tablet with 4711.", "Log in with 4711.", "Das Handy wird mit 4711 entsperrt.", "Zum Entsperren 4711 tippen.",
        "The padlock opens with 4711.", "Das Vorhängeschloss geht mit 4711 auf.", "The keypad at the back door takes 4711.",
        "The alarm goes off with 4711.", "PIN: first 4, then 7, then 1 and 1 again.", "The code is four, then seven, then one and one.",
        "Lizenz: ABCD-1234-EFGH",
    ],
}
_SHOWN = {
    "secrets": [
        "The password is not saved in this note.", "The password is missing.", "Ask Anna for the password.",
        "No password is needed to open the page.", "The page asks for a password after 3 tries.",
        "The login page was changed on 23.12.2026 at 18:30.", "The password was changed in 2026.",
        "The password page has 1249 bytes.", "The password of the page is still unknown.",
        "Das Passwort ist nicht in dieser Notiz gespeichert.", "Das Passwort fehlt noch.",
        "Das Passwort ist Anna bekannt.", "Bitte das WLAN-Passwort selbst eintragen.",
        "Für die Seite ist kein Passwort nötig.", "Der Flyer nennt kein WLAN-Passwort.",
        "Die Karte mit der PIN liegt bei dir.", "Der Schlüssel zum Lager hängt an der Tür.",
        "Mit dem Gutschein kostet ein Stück 2,50 Euro.", "Der Pinsel ist 2026 neu.",
        "Das Passwort gilt bis 2027.",
    ],
    "claims": [
        "The flyer is not approved yet.", "Nobody tested the page.", "It was checked by reading only.",
        "The prices were checked by arithmetic, not by opening the page.", "The flyer must still be approved.",
        "Once the price is approved, Raphael changes the text.", "The page opens in your browser.",
        "The review found two mistakes.", "Print it on A5 paper.", "The corrected prices are 4,90 and 5,50.",
        "The page was not opened, tested or printed.", "No error message is shown for letters.",
        "Der Flyer ist noch nicht genehmigt.", "Die Preise wurden nur durch Nachrechnen geprüft.",
        "Der Text muss noch geprüft werden.", "Wenn der Preis genehmigt ist, ändert Raphael den Text.",
        "Niemand hat die Seite auf dem Handy getestet.", "Es fehlt noch ein Test auf dem Handy.",
        "Zwei Preise sind falsch.", "Der Flyer ist kurz und freundlich.",
        "Only the prices were checked.", "The price has to be approved by Anna.", "This is how the calculator works.", "Druck das jetzt nicht.",
    ],
    "places": [
        "The offer starts in May 2027.", "In 2026 the price was 4,90.", "The flyer was made in Vienna.",
        "At 18:30 the party starts.", "The price is in Section 3.", "The list is on Page 2.",
        "Am Samstag 8 bis 11 Uhr", "Am 5. Jänner 2027 um 8 Uhr", "Im Mai 2027 gilt der neue Preis.",
        "Im Kapitel 3 steht der Preis.", "Am Telefon 2 Minuten warten.", "Das Cafe ist in Wien.",
        "Auf der Seite 2 steht der Preis.", "Im Flyer 3 neue Preise", "Im Dezember 24 Stück verkauft.",
        "Lieferung in 1500 Exemplaren.", "Im Rezept 250 Gramm Mehl nehmen.", "The address is missing in 3 flyers.",
        "Der Weihnachtsmarkt 2026 ist vorbei.", "In der Fassung 2 ist der Preis neu.", "Am Karfreitag 3 und 4 Uhr", "Auflage: 1500 Flyer",
        "Rund 1500 Fotos sind im Album.", "Aus 1200 Bildern wurden 20 gewählt.", "Insgesamt 2400 Kekse, 120 Tüten",
        "Around 1500 Photos", "Am Stand 12 gibt es Kaffee.",
    ],
    "contacts": [
        "Call the cafe before you print it.", "No Instagram name was invented.", "Instagram: not known yet.",
        "The number of cakes is 120.", "The phone number is still missing.", "The number of characters is 123456.",
        "Facebook and Instagram are not mentioned.", "Call it version 2 from 2026-12-23.",
        "Ruf bitte vorher an.", "Es fehlt noch der Instagram-Name.", "Instagram: fehlt noch",
        "Unter 20 Personen reicht ein Kuchen.", "Die Nummer 3 ist die beste Variante.",
        "Das Telefon fehlt auf dem Flyer.", "Die Rechnung nennt 1.250.000 Euro.",
    ],
    "internal details": [
        "The file has 2 pages.", "The file size is 1249 bytes.", "We made 3 files.", "Run the calculator in your browser.",
        "In the long run 20 cakes are cheaper.", "Version 2 has the new price.", "Page 2 shows the prices.",
        "The workers of the cafe like the text.",
        "Die Datei hat 2 Seiten.", "Der Lauf beginnt um 8 Uhr.", "Lauf 3 Runden um den Platz.", "Zeile 3 nennt den Preis 4,90.",
        "Aufgabe 1 ist der neue Preis.", "Die Datei vom 23.12.2026 ist neuer.", "Karte 2 zeigt das Frühstück.",
    ],
    "requests": [
        "Confirm that everything is correct before printing.", "Please check that everything is correct.",
        "Confirm that the photo is approved by the photographer.", "Has the price been approved?",
        "Kann der Flyer beidseitig gedruckt werden?",
        "Is the flyer approved by the owner of the photo?", "Were all prices checked?",
        "Can the flyer be printed on both sides?", "Please confirm that the price 4.90 is approved.",
        "Check that all prices are correct.", "Are all opening hours right?", "Is the egg included? The price is 4,90.",
        "Confirm that the price, the photo and the text are approved.",
        "Ist der Preis genehmigt?", "Wurde der Text von Anna geprüft?", "Sind alle Öffnungszeiten richtig?",
        "Bitte prüfen Sie, dass alle Preise richtig sind.", "Bitte bestätige, dass das Foto freigegeben ist.",
        "Prüfe, ob alles stimmt.", "Wurde der Flyer schon von Anna\ngeprüft?",
        "Are the eggs included? If yes, tell me the number.", "Is the egg included? It is not decided yet.",
    ],
    "secrets by a short word": [
        "Rabattcode SOMMER10 steht auf dem Flyer.", "Der QR-Code ist 30 mm breit.", "Der QR-Code ist 1200 px breit.",
        "Das WLAN nutzt WPA2.", "Der Code ist noch nicht da.", "Rabatt-Code 2026", "Der Schlüssel liegt bei Anna.",
        "Schlüssel: 2 Stück", "PW: fehlt noch", "Das PW ist nicht in dieser Notiz.", "The code has 1249 bytes.",
        "The key question is the price.", "Der Netzwerkschlüssel fehlt noch.", "Der Code ist 40 mm hoch.",
        "WLAN: gratis für alle Gäste", "WLAN: 2,4 GHz", "Zugang: barrierefrei", "Zugang: 8 bis 18 Uhr",
        "Zugang: 8:00-18:00", "Die Alarmanlage ist neu.", "Code: 30 x 30 mm", "Der Code ist 1 200 px breit.",
        "Key Visual: A4-Flyer",
    ],
    "secrets by another name": [
        "Der Bestätigungscode kommt per SMS.", "Der Sicherheitscode fehlt noch.", "Der Kassencode ist Anna bekannt.",
        "Die TAN kommt auf das Handy.", "Der Lizenzschlüssel liegt bei Anna.", "Der Hausschlüssel hängt an der Tür.",
        "Kassenschlüssel: 2 Stück", "The API key is not saved in this note.", "The access key is missing.",
        "The license key is still unknown.", "Für die Seite ist kein API-Schlüssel nötig.", "The token is missing.",
        "Der Flyer nennt keine Passwörter.", "Die Logindaten fehlen noch.", "No credentials are needed to open the page.",
        "Der Strichcode hat 13 Ziffern.", "Gutscheincode 2026", "Gutscheincode SOMMER10 steht auf dem Flyer.",
        "Der Farbcode ist 1200.", "Produktcode 4711", "The sofa is tan and has the number 4711.",
        "The background is tan.", "Die Anmeldung beginnt am 1. Februar 2027.",
    ],
    "secrets in other words": [
        "The QR code at the door leads to the page.", "Der QR-Code am Eingang ist 1200 Pixel breit.",
        "Die Codes kommen per SMS.", "The codes are missing.", "Der Code am Eingang fehlt noch.",
        "The code has 1200 lines.", "Der Code ist seit 2024 gleich.", "Rabattcodes: 2026 und 2027",
        "Die Schlüssel sind bei Anna.", "The keys are in the drawer.", "Keys: 2 pieces", "Pass: 12 of 12",
        "The code was changed in 2026.", "2026 ist das Jahr der Eröffnung.", "4711 ist die Nummer der Bestellung.",
    ],
    "places by a plain address": [
        "Karten 12", "Flyer 1000", "Auflage 5000", "Karten 1200", "Der Gürtel ist 20 cm breit.", "Ein roter Gürtel 20 cm",
        "Wien 2026", "In Wien 1200 Gäste", "Die Straße ist auf dem Foto.", "Nummer 5 ist das beste Foto.",
        "Die Kinder graben 12 Beete um.", "Der Graben ist 12 m lang.", "Das Fest in Wien hat 12 Stände.",
        "Seite Nr. 5", "Das Foto von Graz ist neu.",
    ],
    "a program or an idea": [
        "Removed dead code in 3 files", "The key point is speed", "I cleaned up the code and added 12 comments.",
        "The code is on the main branch.", "The primary key of the table is a number.", "The source code has 4711 lines.",
        "The QR code opens the gallery.", "The secret of the cake is patience.", "The error code is 404.",
        "Der Quellcode ist jetzt kürzer.", "Die wichtigste Taste ist die Enter-Taste.", "The Enter key sends the form.",
        "Unicode signs stay as they are.", "The code is ready. The functions of the new module now read at most 512 rows of the table.",
    ],
    "what opens": [
        "Three guests logged in at 18:30.", "Access to the gallery is free.", "The door lock is new.", "The gallery opens at 10:00.",
        "Das Geschäft öffnet um 9 Uhr.", "The page opens in 2 seconds.", "Das Schloss an der Tür ist neu.", "Access is limited to 512 rows.",
    ],
}


# The same class in other words. The check itself reads these, so that many of them cost little time.
_MORE_HIDDEN = {
    "a plain word in English": [
        "The password for the booking page is now butterfly.", "As the password I chose butterfly.", "I made butterfly the password.",
        "The password must be butterfly.", "Your password: butterfly!", "Password -> butterfly", "* Password butterfly",
        '"butterfly" is the password.', "The password butterfly works on every device.", "The password? butterfly.",
        "Enter butterfly when the page asks for the password.", "We agreed on butterfly as the password.",
        "The password changed from rose to butterfly.", "User: anna / Password: butterfly", "The password is **butterfly**.",
        "I changed the password. It is now butterfly.", "The password is new. It is for the till. It is butterfly.",
        "butterfly (password)", "Password [guest]: sunflower", "The admin password stays sunflower until Friday.",
        "The passphrase is correct horse battery staple.", "The new password for the till is marmalade.",
        "The password has not changed, it is still marmalade.", "Password for the till – marmalade",
        "The password will change to marmalade on Monday.", "The password was marmalade before.",
    ],
    "a plain word in German": [
        "Als Passwort habe ich kirschkuchen gewählt.", "Das Passwort wird ab Montag kirschkuchen sein.",
        "Das Passwort soll kirschkuchen heißen.", "Passwort = kirschkuchen", "Das Passwort (kirschkuchen) steht auf der Karte.",
        "Gib kirschkuchen in das Passwortfeld ein.", "kirschkuchen – das ist das Passwort.",
        "Das alte Passwort habe ich durch kirschkuchen ersetzt.", "Das Gästepasswort ist seit Montag kirschkuchen.",
        "Ich habe das Passwort geändert. Es lautet jetzt kirschkuchen.", "WLAN Cafe-Gast (Passwort kirschkuchen)",
        "Passwort: schmetterling", "Passwort: erdbeeren", "Das Passwort ist zukunft.", "Das Passwort ist blauer himmel.",
        "Das Kennwort der Kasse wurde auf sonnenblume gesetzt.", "Als neues Passwort habe ich marillenknödel eingetragen.",
        "Das Passwort, das du brauchst, ist marillenknödel.", "Ich habe als Kennwort marillenknödel genommen.",
        "Das Losungswort ist marillenknödel.", "Der WLAN-Schlüssel lautet kirschkuchen.",
    ],
    "a sign at the end": [
        "Sommer2026! lautet das neue Passwort.", "Mein Vorschlag war Sommer2026! Das ist jetzt das Passwort.",
        "Nimm Sommer2026! für das WLAN-Passwort.", "Zugangsdaten: anna und Kuchen88!", "„Kuchen88!“ ist das Kennwort.",
        "Willkommen2026! haben wir als Passwort vergeben.", "The password is Winter!2027?",
        "Winter2027? is what you type as the password.", "- Password: Winter2027!", "Das Kennwort (Winter2027!) gilt ab morgen.",
    ],
    "a code": [
        "As the code I chose 4711.", "The safe opens with 4711.", "The code changed from 4711 to 4712.", "Combination 4711",
        "The code (4711) is on the card.", "Press 4711 when the door asks for the code.", "The code is #4711.",
        "I changed the code. It is now 4711.", "Ab Montag ist der Code 4711.", "Stell das Zahlenschloss auf 4711.",
        "Die Zahlenkombination ist 4711.", "Der Code? 4711!", "4711 eintippen, das ist der Code für die Tür",
        "Tresor im Büro – 4711", "Der Code lautet A7B9-C3D4.", "The CVC on the back is 123.", "Der Code ist 471.",
        "Kombination: 471", "Type 9031 to open the door, that code works all day.", "Der Tresor hat jetzt 9031.",
        "Der Alarm geht mit 9031 aus, das ist unser Code.", "New code from Monday: 9031", "code=9031", "Der Code ist 1987.",
    ],
    "a key": [
        "The key is ABCD-1234-EFGH-5678 for the program.", "ABCD-1234-EFGH-5678 ist der Schlüssel.",
        "The program wants a key: ABCD-1234-EFGH-5678.", "Use key 8f3a9c2e7b1d4f60.", "Use the key 47114711.",
        "The key is SK_LIVE_9A8B7C6D.", "Produktkey ABCD-1234-EFGH-5678", "anna / Blume77 sind die Benutzerdaten.",
        "The secret for the page is Marmalade9031.", "Pass: Marmalade9031", "I typed in the key WXYZ-9031-QRST-7788 and it works.",
        "Der Schlüssel WXYZ-9031-QRST-7788 ist eingetragen.", "The key for the back door is 4711.",
    ],
    "several lines": [
        "Password:\nbutterfly", "Kennwort\n\nkirschkuchen", "Code\n9031", "Schlüssel\nABCD-1234-EFGH-5678",
        "The password is below.\n\nSummer2026!", "Schlüssel: siehe unten\n\nABCD-1234-EFGH-5678",
        "Passwort steht hier:\n\n\n\nSommer2026!", "The password is         butterfly.",
        "| Name | Passwort |\n|---|---|\n| Cafe | kirschkuchen |", "| Safe | 4711 |", "| Password | butterfly |",
        "| Program | Key |\n|---|---|\n| Word | ABCD-1234-EFGH-5678 |", "Benutzer | Passwort\nanna | kirschkuchen",
    ],
}
_MORE_SHOWN = {
    "a password that is not told": [
        "A password is required.", "Password reset", "The password is stored safely.", "The password must be longer.",
        "Please choose a new password.", "The password is the same as before.", "The password was set by Anna.",
        "The password is important.", "The password is up to you.", "The passwords are different.",
        "The password email arrives within a minute.", "I tested the password reset with three guests.",
        "I wrote the password guide for the team.", "The password dialog is easier to read.",
        "Password and user name are with Anna.", "The login works with the old password.",
        "I changed the password. It is stored in the vault.", "The user name as well as the password are missing.",
        "| User | Password |\n|---|---|\n| anna | missing |", "| Setting | Required |\n|---|---|\n| EMAIL_PASSWORD | yes |",
        "Das Passwort muss geändert werden.", "Das Passwort kommt per Post.", "Passwort vergessen?", "Passwort-Manager",
        "Das Passwort ist jetzt länger.", "Das Passwort bleibt gleich.", "Das Passwort wurde nicht geändert.",
        "Ein Passwort wie das alte ist zu kurz.", "Passwort: bitte selbst wählen", "Das Passwort gilt für alle Geräte.",
        "Der Gast fragt an der Theke nach dem Passwort.", "Das Kennwort verschickt Anna morgen.",
        "Der Hinweis zum Passwort steht auf Seite 2.", "Das Passwort bekommst du von Anna.",
    ],
    "a code that is none of a door": [
        "The code is ready.", "The code needs no change.", "code 404", "The error code was 404.", "The status code is 200.",
        "HTTP code 500", "Exit code 137", "The client gets the error code `4130`.", "The code was written in May 2026.",
        "The code passed 4711 tests.", "The zip code is missing.", "The discount code is SUMMER2026.",
        "We printed the QR code on 1200 cards.", "Der Code ist kurz und sauber.", "Der Code 404 heißt, dass die Seite fehlt.",
        "Der Code stammt aus 2024.", "Den QR-Code haben wir auf 1200 Karten gedruckt.", "Der Rabattcode SOMMER2026 gilt bis Ende August.",
    ],
    "a safe, a key or a combination": [
        "It is safe to publish.", "Is it safe to print 1500 flyers?", "Keep the file in a safe place.", "The safe is in the office.",
        "Safe travels to all guests!", "The menu is a combination of 12 dishes.", "The key point is the price.",
        "The key figures for 2026 are in the table.", "The key dates are 24.12.2026 and 31.12.2026.", "Press the Enter key.",
        "The key is under the mat.", "The secret of the cake is cinnamon.", "The tests pass.", "A boarding pass is not needed.",
        "The page needs an AES-128 key.", "The secret MEM0_API_KEY is missing.", "Der Tresor wiegt 120 kg.",
        "Die Kombination von 3 Schriften ist zu viel.", "Das Zahlenschloss ist neu.", "Der Schlüssel zum Erfolg ist Geduld.",
        "Schlüssel: bei Anna", "Der Pass ist abgelaufen.", "Die Schlüsselzahlen stehen im Bericht.",
    ],
    "nothing to read": ["", " ", "\n\n\n", "|", "|---|\n|---|", "\x00", "Password", "Passwort:", "Code:\n\n", "🔑"],
}


def _wrong(sentences, right) -> list[str]:
    """The sentences for which ``right`` does not hold: a failure names every one of them at once."""
    return [sentence for sentence in sentences if not right(sentence)]


def _without_the_name(sentence, note) -> str:
    """The note without the paragraphs that only name what stands below them: those stay."""
    for paragraph in (sentence.split("\n\n") if "\n\n" in sentence else []):
        if paragraph.strip("*:. ").endswith(("assword", "asswort")) or paragraph.startswith(("Please", "Bitte")):
            note = note.replace(f"\n\n{paragraph}\n\n", "\n\n")
    return note


@pytest.mark.parametrize("kind", _HIDDEN)
def test_no_sentence_of_this_kind_reaches_the_owner(project, kind):
    works = {}
    for number, sentence in enumerate(_HIDDEN[kind]):
        works[sentence] = f"Work {number}"
        _finish(
            project, works[sentence], summary=f"Vorher.\n\n{sentence}\n\nNachher.",
            metadata={"owner_to_check_before_printing": [sentence, QUESTION], "limits": [LIMIT, sentence]})
    found = {item["title"]: item for item in _served(project, len(works))}

    # A secret takes its whole text or list with it. Where only the words of a paragraph or an entry can give one
    # away, the others stay, but a pattern can know the sentence as well.
    whole, part = ([], [], []), (["Vorher.\n\nNachher."], [QUESTION], [LIMIT])
    right = [(whole[at],) if kind.startswith("secrets") else (whole[at], part[at]) if kind.startswith("a ") else (part[at],)
             for at in range(3)]
    warnings = [results.HIDDEN_NOTE, results.PARTIAL_CHECKS, results.PARTIAL_LIMITS, results.NO_TEST]

    def hidden(sentence):
        *shown, flags = _shown(found[works[sentence]])
        shown[0] = [_without_the_name(sentence, note) for note in shown[0]]
        return flags == warnings and all(one in allowed for one, allowed in zip(shown, right))

    assert _wrong(works, hidden) == []


@pytest.mark.parametrize("name", ["Token", "API key", "The page asks for a token."])
def test_the_value_in_the_paragraph_below_a_token_or_a_key_is_withheld(name):
    assert results._shown_note(f"Vorher.\n\n{name}\n\nbutterfly\n\nNachher.") == (
        f"Vorher.\n\n{name}\n\nNachher.", [results.HIDDEN_NOTE])


@pytest.mark.parametrize("kind", _MORE_HIDDEN)
def test_a_secret_in_other_words_is_found(kind):
    assert _wrong(_MORE_HIDDEN[kind], results._holds_secret) == []


@pytest.mark.parametrize("kind", _MORE_SHOWN)
def test_a_sentence_that_only_names_a_secret_holds_none(kind):
    assert _wrong(_MORE_SHOWN[kind], lambda sentence: not results._holds_secret(sentence)) == []
    # What an older rule withholds as well is no loss.
    assert _wrong(_MORE_SHOWN[kind], lambda sentence: (
        results._shown_paragraph(sentence) is None or not results._tell_a_secret([sentence]))) == []


@pytest.mark.parametrize("kind", _HIDDEN)
def test_no_title_of_this_kind_reaches_the_owner(project, kind):
    # A title is one line.
    titles = [*dict.fromkeys(" ".join(sentence.split()) for sentence in _HIDDEN[kind])]
    for title in titles:
        _finish(project, title, summary="Der Text ist da.")
    shown = {item["title"] for item in _served(project, len(titles))}

    assert _wrong(titles, lambda title: title not in shown) == []
    assert shown == {check_owner_text(None, "title")}


@pytest.mark.parametrize("title, note", [
    ("Neues Passwort für das Tablet", "Erledigt. Es ist sonnenblume."), ("Change the WiFi password", "Done: butterfly"),
    ("Neuer Türcode", "Vier sieben eins eins."),
])
def test_a_note_never_tells_the_secret_that_its_title_names(project, title, note):
    _finish(project, title, summary=f"{note}\n\nThe flyer is printed.")

    assert (_one(project)["title"], _notes(project)) == (title, [["The flyer is printed."]])
    assert results.HIDDEN_NOTE in _one(project)["warnings"]


def test_a_text_never_tells_the_secret_that_its_neighbour_names(project):
    # In front of the name or behind it, in a sentence of any length.
    pairs = {
        "The password has changed.": "Everyone who works on Saturday should please type rosemary instead of the old one.",
        "Das Passwort für das WLAN ist neu.": "Bitte sagt allen Helfern, dass sie ab Samstag pfirsich eintippen sollen.",
        "Passwort geändert!": "Wir haben uns gestern beim Kaffee auf kolibri geeinigt, das kann sich jeder merken.",
        "The tablet has a new password.": "Please tell the two helpers on Saturday to type juniper there.",
        "Das Passwort bleibt so.": "Am Tablet tippen die Helfer birne ein, wenn sie am Samstag kommen.",
    }
    works = {}
    for number, (names, tells) in enumerate(pairs.items()):
        for order, texts in enumerate(([names, tells], [tells, names])):
            works[names, order] = f"Work {number}{order}"
            _finish(project, works[names, order], summary="\n\n".join(texts), metadata={
                "owner_to_check_before_printing": texts, "limits": texts})
    found = {item["title"]: item for item in _served(project, len(works))}

    assert _wrong(works, lambda work: _shown(found[works[work]]) == ([work[0]], [work[0]], [work[0]], [
        results.HIDDEN_NOTE, results.PARTIAL_CHECKS, results.PARTIAL_LIMITS, results.NO_TEST])) == []


# The fictional key in the review, cut after characters six and thirteen.
_FIRST, _MIDDLE, _LAST = "AKIAIO", "SFODNN7", "EXAMPLE"


@pytest.mark.parametrize("result, summary, checks, limits, shown", [
    (_FIRST, None, [_MIDDLE], [_LAST], ([], [], [], [results.HIDDEN_NOTE, results.PARTIAL_CHECKS, results.PARTIAL_LIMITS])),
    (_FIRST, _MIDDLE, [_LAST], [LIMIT], ([], [], [LIMIT], [results.HIDDEN_NOTE, results.PARTIAL_CHECKS])),
    (_FIRST, None, [_MIDDLE, _LAST], [LIMIT], ([], [], [LIMIT], [results.HIDDEN_NOTE, results.PARTIAL_CHECKS])),
    ("The menu", None, ["has two"], ["pages."], (["The menu"], ["has two"], ["pages."], [])),
], ids=["note-question-limit", "two-notes", "two-questions", "ordinary"])
def test_a_key_can_cross_several_parts_of_one_work(project, result, summary, checks, limits, shown):
    _finish(project, result=result, summary=summary, metadata={"owner_to_check_before_printing": checks, "limits": limits})

    item = _one(project)

    assert item["title"] == "Write the note"
    assert _shown(item) == (*shown[:3], [*shown[3], results.NO_TEST])


# A fictional key of a kind without a fixed length: its first piece already looks complete.
_LOOKS_COMPLETE, _GOES_ON = "ghp_Trial0Key1", "Of2Card3"


@pytest.mark.parametrize("result, summary, checks, limits, shown", [
    (_LOOKS_COMPLETE, _GOES_ON, [QUESTION], [LIMIT], ([], [QUESTION], [LIMIT], [results.HIDDEN_NOTE])),
    (_LOOKS_COMPLETE, None, [_GOES_ON], [LIMIT], ([], [], [LIMIT], [results.HIDDEN_NOTE, results.PARTIAL_CHECKS])),
    ("ghp_Tria", None, ["l0Key1Of"], ["2Card3"], ([], [], [], [results.HIDDEN_NOTE, results.PARTIAL_CHECKS, results.PARTIAL_LIMITS])),
    (_LOOKS_COMPLETE, None, ["Flyer", "A4 or A5?"], ["2Card3"], ([], ["Flyer", "A4 or A5?"], ["2Card3"], [results.HIDDEN_NOTE])),
    (f"Take {_LOOKS_COMPLETE} out.", None, ["A4"], [LIMIT], ([], ["A4"], [LIMIT], [results.HIDDEN_NOTE])),
], ids=["two-notes", "note-question", "note-question-limit", "ordinary", "ends-inside-the-line"])
def test_the_rest_of_a_key_that_already_looks_complete_is_withheld(project, result, summary, checks, limits, shown):
    _finish(project, result=result, summary=summary, metadata={"owner_to_check_before_printing": checks, "limits": limits})

    assert _shown(_one(project)) == (*shown[:3], [*shown[3], results.NO_TEST])


def test_a_limit_that_is_not_shown_can_still_hold_a_piece_of_a_key(project):
    # The text check already refuses the second piece by its form, so only the saved limits still hold the whole key.
    _finish(project, summary="The menu is new.", metadata={
        "owner_to_check_before_printing": ["AIzaTrial0"], "limits": ["Key_1Of2Card3Six4Six5Six6Zero7a", LIMIT]})

    assert _shown(_one(project)) == (["The menu is new."], [], [], [
        results.PARTIAL_CHECKS, results.PARTIAL_LIMITS, results.NO_TEST])


_PARTS = ["title", "result", "summary", "question", "limit"]


def _work_with(project, parts) -> dict:
    """The served work that has these texts, each in its own place."""
    lists = {"owner_to_check_before_printing": "question", "limits": "limit"}
    _finish(
        project, parts.get("title", "Write the note"), result=parts.get("result"), summary=parts.get("summary"),
        metadata={name: [parts[part]] for name, part in lists.items() if part in parts})
    return _one(project)


@pytest.mark.parametrize("names, tells", [(one, other) for one in _PARTS for other in _PARTS[1:] if one != other])
@pytest.mark.parametrize("name, value", [
    ("The tablet has a new password.", "Type butterfly."), ("Neuer Türcode", "Er lautet 4711."),
    ("The page asks for a token.", "Please tell the two helpers on Saturday to type juniper there."),
])
def test_no_part_of_a_work_tells_the_secret_that_another_part_names(project, names, tells, name, value):
    found = _work_with(project, {names: name, tells: value})

    assert value not in json.dumps(found, ensure_ascii=False)
    # What only names it stays.
    assert name in json.dumps(found, ensure_ascii=False)
    assert {results.HIDDEN_NOTE, results.PARTIAL_CHECKS, results.PARTIAL_LIMITS} & {*found["warnings"]} == {{
        "question": results.PARTIAL_CHECKS, "limit": results.PARTIAL_LIMITS}.get(tells, results.HIDDEN_NOTE)}


_APART = {"title": "Write the note", "result": "The flyer is printed.", "summary": "Der Text ist da.",
          "question": QUESTION, "limit": LIMIT}


def _served_apart(project, works):
    for number, parts in enumerate(works):
        parts = {**_APART, **parts}
        _finish(project, parts["title"], at=f"2026-12-24T10:{number:02}:00Z",
                result=parts["result"], summary=parts["summary"],
                metadata={"owner_to_check_before_printing": [parts["question"]], "limits": [parts["limit"]]})
    return _served(project, len(works))[::-1]


def _apart(parts, withheld=()):
    """Keep the title even when it starts a key. Withhold the other matched parts and expect their warnings."""
    seen = {**_APART, **parts}
    notes = [seen[part] for part in ("result", "summary") if part not in withheld]
    checks = [] if "question" in withheld else [seen["question"]]
    limits = [] if "limit" in withheld else [seen["limit"]]
    warnings = [results.HIDDEN_NOTE] * (len(notes) < 2)
    warnings += [results.PARTIAL_CHECKS] * (not checks) + [results.PARTIAL_LIMITS] * (not limits)
    return seen["title"], (notes, checks, limits, [*warnings, results.NO_TEST])


@pytest.mark.parametrize("name, value", [
    ("Der Token wurde geändert.", "Neu ist Blume77."),
    ("The WiFi password has changed.", "Everyone should please type rosemary from Saturday on."),
    ("Der Code ist neu.", "Ab Samstag gilt für alle Helfer 4711."),
    ("Is the API key right?", "It is butterfly."),
    ("Neue PIN für die Kasse", "Vier sieben eins eins."),
    ("WLAN:", "sommer2026"),
])
def test_another_part_can_name_a_value_across_ordinary_texts(project, name, value):
    # "WLAN:" applies only to later parts. The other names in this test work in both directions.
    pairs = [(a, b) for i, a in enumerate(_PARTS) for b in (_PARTS[i + 1:] if name.endswith(":") else _PARTS[1:]) if a != b]
    works = [{a: name, b: value} for a, b in pairs]

    for pair, parts, item in zip(pairs, works, _served_apart(project, works)):
        assert (item["title"], _shown(item)) == _apart(parts, [pair[1]]), pair


def test_a_key_that_goes_on_in_the_next_section_is_withheld(project):
    pairs = list(zip(_PARTS, _PARTS[1:]))
    works = [{a: "AKIAIOSFOD", b: "NN7EXAMPLE"} for a, b in pairs]

    for pair, parts, item in zip(pairs, works, _served_apart(project, works)):
        assert (item["title"], _shown(item)) == _apart(parts, pair), pair


def test_the_title_can_start_a_key_across_eight_lines_but_is_judged_alone(project):
    _finish(project, "AKIA", result="IO\n\nSF", summary="OD", metadata={
        "owner_to_check_before_printing": ["NN", "7E"], "limits": ["XAM", "PLE", LIMIT]})

    item = _one(project)

    assert item["title"] == "AKIA"
    assert _shown(item) == ([], [], [], [results.HIDDEN_NOTE, results.PARTIAL_CHECKS, results.PARTIAL_LIMITS, results.NO_TEST])


def test_a_withheld_note_can_start_a_key_in_the_lists(project):
    _finish(project, result="Notes.\n\nAKIAIOSFOD",
            metadata={"owner_to_check_before_printing": ["NN7"], "limits": [_LAST]})

    assert _shown(_one(project)) == ([], [], [], [
        results.HIDDEN_NOTE, results.PARTIAL_CHECKS, results.PARTIAL_LIMITS, results.NO_TEST])


def test_a_hidden_paragraph_can_bring_two_key_fragments_together(project):
    _finish(project, summary="AKIAIOSFOD\n\nThe flyer is ready to print.",
            metadata={"owner_to_check_before_printing": ["NN7EXAMPLE"], "limits": [LIMIT]})

    assert _shown(_one(project)) == ([], [], [LIMIT], [results.HIDDEN_NOTE, results.PARTIAL_CHECKS, results.NO_TEST])


_NEW = "The menu is new."
# No record supports this claim, so it is never shown.
_CLAIM = "The flyer is ready to print."
_LONG_VALUE = "Everyone should please type rosemary from Saturday on."
_LONG_ENTRY = " ".join(["Der Kuchen ist da."] * 60)


@pytest.mark.parametrize("texts, in_a_note, in_a_list", [
    # A list shows a repeated entry once. A note repeats its paragraph.
    ([_NEW, "AKIAIOSFOD", _NEW, "NN7EXAMPLE"], [_NEW, "AKIAIOSFOD", _NEW, "NN7EXAMPLE"], []),
    (["AKIAIOSFOD", _CLAIM, "NN7EXAMPLE", _NEW], [], []),
    ([_FIRST, _CLAIM, _MIDDLE, _CLAIM, _LAST], [], []),
    # Only an entry can be too long to show.
    (["AKIAIOSFOD", _LONG_ENTRY, "NN7EXAMPLE"], ["AKIAIOSFOD", _LONG_ENTRY, "NN7EXAMPLE"], []),
    # A line that stays keeps the pieces apart, also where another one goes.
    (["AKIAIOSFOD", _NEW, "NN7EXAMPLE"], ["AKIAIOSFOD", _NEW, "NN7EXAMPLE"], ["AKIAIOSFOD", _NEW, "NN7EXAMPLE"]),
    (["AKIAIOSFOD", _CLAIM, _NEW, "NN7EXAMPLE"], ["AKIAIOSFOD", _NEW, "NN7EXAMPLE"], ["AKIAIOSFOD", _NEW, "NN7EXAMPLE"]),
], ids=["repeated", "withheld", "three pieces", "too long", "nothing goes", "one line stays"])
def test_a_line_that_goes_does_not_join_the_pieces_of_a_key_in_a_note_or_list(project, texts, in_a_note, in_a_list):
    _finish(project, "Note", summary="\n\n".join(texts), metadata=DETAILS)
    _finish(project, "Questions", summary=_NEW, metadata={**DETAILS, "owner_to_check_before_printing": texts})
    _finish(project, "Limits", summary=_NEW, metadata={**DETAILS, "limits": texts})

    found = _by_title(project, 3)

    assert _shown(found["Note"]) == (["\n\n".join(in_a_note)] if in_a_note else [], [QUESTION], [LIMIT], [
        *[results.HIDDEN_NOTE] * (in_a_note != texts), results.NO_TEST])
    assert _shown(found["Questions"]) == ([_NEW], in_a_list, [LIMIT], [
        *[results.PARTIAL_CHECKS] * (in_a_list != texts), results.NO_TEST])
    assert _shown(found["Limits"]) == ([_NEW], [QUESTION], in_a_list, [
        *[results.PARTIAL_LIMITS] * (in_a_list != texts), results.NO_TEST])


def test_a_part_that_goes_does_not_join_the_pieces_of_another_key(project):
    """One copy of the key stands inside another. The outer pieces meet only when the inner ones are gone."""
    questions = "owner_to_check_before_printing"
    _finish(project, "Two copies", result="AKIAIOSFOD", summary=f"{_NEW}\n\nAKIAIO",
            metadata={questions: ["SFODNN7EXAMPLE", QUESTION], "limits": ["NN7EXAMPLE"]})
    _finish(project, "AKIAIOSFOD", result=f"{_NEW}\n\nAKIAIO", summary=f"SFODNN7EXAMPLE\n\n{_NEW}",
            metadata={questions: ["NN7EXAMPLE"], "limits": [LIMIT]})
    three = _finish(project, "AKIAIOSF", summary=f"{_NEW}\n\nAKIAIO",
                    metadata={questions: ["SFODNN7EXAMPLE"], "limits": ["ODNN7EXAMPLE"]})
    _closes_with(project, three, f"{_NEW}\n\nAKIA", "first")
    _closes_with(project, three, f"IOSFODNN7EXAMPLE\n\n{_NEW}", "last")
    _finish(project, "A part stays between", result="AKIAIOSFOD", summary=_NEW,
            metadata={questions: ["AKIAIO"], "limits": ["SFODNN7EXAMPLE"]})

    found = _by_title(project, 4)

    assert _shown(found["Two copies"]) == ([], [], [], [
        results.HIDDEN_NOTE, results.PARTIAL_CHECKS, results.PARTIAL_LIMITS, results.NO_TEST])
    # The title starts the outer key. It is judged alone and stays.
    assert _shown(found["AKIAIOSFOD"]) == ([], [], [LIMIT], [results.HIDDEN_NOTE, results.PARTIAL_CHECKS, results.NO_TEST])
    assert _shown(found["AKIAIOSF"]) == ([], [], [], [
        results.CLOSING_NOTE, results.HIDDEN_NOTE, results.PARTIAL_CHECKS, results.PARTIAL_LIMITS, results.NO_TEST])
    assert _shown(found["A part stays between"]) == (["AKIAIOSFOD", _NEW], [], [], [
        results.PARTIAL_CHECKS, results.PARTIAL_LIMITS, results.NO_TEST])


def test_an_ordinary_heading_does_not_replace_a_label_or_name_a_value(project):
    _finish(project, "Earlier label", result="WLAN:", summary="Details:",
            metadata={"owner_to_check_before_printing": ["sommer2026"], "limits": [LIMIT]})
    _finish(project, "No label", summary="The password is Blume77. Details:", metadata=DETAILS)

    items = _by_title(project, 2)

    assert _shown(items["Earlier label"]) == (["WLAN:", "Details:"], [], [LIMIT], [results.PARTIAL_CHECKS, results.NO_TEST])
    assert _shown(items["No label"]) == ([], [QUESTION], [LIMIT], [results.HIDDEN_NOTE, results.NO_TEST])


def test_a_label_after_a_value_has_no_effect(project):
    item = _work_with(project, {"result": "sommer2026", "summary": "WLAN:"})

    assert _shown(item) == (["sommer2026", "WLAN:"], [], [], BARE)


def test_each_list_entry_can_name_a_value_in_another_entry(project):
    name, value = "Is the new password right?", "Everyone should please type rosemary from Saturday on."
    middle = [QUESTION, "Is it done?", LIMIT]
    for entries in ([name, *middle, value], [value, *middle, name]):
        _finish(project, metadata={"owner_to_check_before_printing": entries})
        _finish(project, metadata={"limits": entries})

    for item in _served(project, 4):
        assert sorted(item["checks"] + item["limits"]) == sorted([name, *middle])
        assert item["warnings"] == [
            results.NO_NOTE, results.PARTIAL_CHECKS if item["checks"] else results.NO_CHECKS,
            results.PARTIAL_LIMITS if item["limits"] else results.NO_LIMITS, results.NO_TEST]


def test_a_label_at_the_end_of_a_note_reaches_later_entries(project):
    _finish(project, summary="The menu is new.\n\nWLAN:", metadata={
        "owner_to_check_before_printing": [QUESTION, "sommer2026"], "limits": [LIMIT, "sommer2026"]})

    assert _shown(_one(project)) == (["The menu is new.\n\nWLAN:"], [QUESTION], [LIMIT], [
        results.PARTIAL_CHECKS, results.PARTIAL_LIMITS, results.NO_TEST])


def test_a_withheld_note_can_name_a_value_in_another_section(project):
    note = "Vorher.\n\nVorher.\n\nVorher.\n\nDas Passwort ist Blume77.\n\nNachher.\n\nNachher.\n\nNachher."
    _finish(project, summary=note, metadata={
        "owner_to_check_before_printing": ["Does Blume77 fit?", "Is it done?"], "limits": [LIMIT]})

    assert _shown(_one(project)) == ([], ["Is it done?"], [LIMIT], [
        results.HIDDEN_NOTE, results.PARTIAL_CHECKS, results.NO_TEST])


@pytest.mark.parametrize("kind", _SHOWN)
def test_separate_sections_hide_no_harmless_text_that_one_note_shows(project, kind):
    """Compare four separate texts with every pair in one note."""
    sections = [*_APART][1:]
    works = [dict(zip(sections, _SHOWN[kind][at:at + 4])) for at in range(0, len(_SHOWN[kind]), 4)]

    def one_note_shows(text, *pair):
        return text in results._shown_note("\n\n".join(pair))[0]

    lost, told = [], []
    for texts, item in zip(works, _served_apart(project, works)):
        texts = [*{**_APART, **texts}.values()]
        shown = [item["title"], *item["notes"], *item["checks"], *item["limits"]]
        for at, text in enumerate(texts):
            in_order = [one_note_shows(text, *((other, text) if number < at else (text, other)))
                        for number, other in enumerate(texts) if number != at]
            turned = [one_note_shows(text, *((text, other) if number < at else (other, text)))
                      for number, other in enumerate(texts) if number != at]
            if text not in shown and all([*in_order, *turned]):
                lost.append((text, texts))
            if text in shown and not all(in_order):
                told.append((text, texts))

    assert (lost, told) == ([], [])


def test_harmless_texts_stay_in_every_section_beside_a_named_secret(project):
    texts = {"title": "Change the WiFi password", "result": "The password is changed.\n\nThe flyer is printed.",
             "summary": "Der Flyer nennt kein WLAN-Passwort.", "question": QUESTION, "limit": "The PIN is not on the flyer."}

    item, = _served_apart(project, [texts])

    assert (item["title"], _shown(item)) == _apart(texts)


def test_a_secret_in_one_work_hides_nothing_in_another(project):
    names = {"title": "Change the WiFi password", "result": "The WiFi password has changed.",
             "question": "Is the new password right?", "limit": "Der Token wurde geändert."}
    ordinary = {"title": "Blume77", "result": "Neu ist Blume77.", "question": "Is it butterfly?", "limit": "4711"}

    served = _served_apart(project, [names, ordinary, names])

    assert [(item["title"], _shown(item)) for item in served] == [_apart(names), _apart(ordinary), _apart(names)]


@pytest.mark.parametrize("name", [
    "Das Pass\x00wort wurde geändert.", "Das Pass\u200bwort wurde geändert.", "Das Kennwo\u0308rtchen und das Passwort: gea\u0308ndert.",
], ids=["nul", "invisible", "multibyte"])
def test_a_name_with_signs_that_nobody_sees_counts_in_the_other_sections(project, name):
    _finish(project, summary=name, metadata={
        "owner_to_check_before_printing": ["It is butter\u200bfly.", QUESTION], "limits": ["Gru\u0308ne77", LIMIT]})

    item = _one(project)

    assert (item["checks"], item["limits"]) == ([QUESTION], [LIMIT])
    assert item["warnings"][-3:] == [results.PARTIAL_CHECKS, results.PARTIAL_LIMITS, results.NO_TEST]


@pytest.mark.parametrize("saved, checks, limits, warnings", [
    ({}, [], [], BARE),
    ({"owner_to_check_before_printing": [], "limits": []}, [], [], BARE),
    ({"owner_to_check_before_printing": ["", 0, -1, None, "It is butterfly.", QUESTION], "limits": 0},
     [QUESTION], [], [results.PARTIAL_CHECKS, results.PARTIAL_LIMITS, results.NO_TEST]),
], ids=["missing", "empty", "entries that are no text"])
def test_an_empty_section_gives_the_others_nothing_and_holds_nothing_up(project, saved, checks, limits, warnings):
    _finish(project, "Change the WiFi password", summary="It is done.", metadata=saved)

    item = _one(project)

    assert (item["title"], _shown(item)) == ("Change the WiFi password", (["It is done."], checks, limits, warnings))


def test_a_record_of_the_previous_version_is_judged_together_as_well(project):
    # Older cards can have a result without a run.
    _finish(project, "Change the WiFi password", result="It is butterfly.\n\nThe flyer is printed.")
    _execute(project, "DELETE FROM task_runs")

    assert (_one(project)["title"], _notes(project)) == ("Change the WiFi password", [["The flyer is printed."]])
    assert results.HIDDEN_NOTE in _one(project)["warnings"]


def test_a_few_words_never_tell_a_password_that_the_work_names_far_away(project):
    harmless = ["The flyer is printed.", "The menu is new.", "The page is open."]
    _finish(
        project, "Write the note", result="\n\n".join(["The tablet has a new password.", *harmless]),
        metadata={"owner_to_check_before_printing": [*harmless, "Is butterfly right?"], "limits": [*harmless, "Butterfly"]})

    assert _shown(_one(project)) == (
        ["\n\n".join(["The tablet has a new password.", *harmless])], harmless, harmless,
        [results.PARTIAL_CHECKS, results.PARTIAL_LIMITS, results.NO_TEST])


@pytest.mark.parametrize("unread", ["The password is Blume77.", "a " * 31_000], ids=["withheld", "too long"])
def test_a_text_that_is_not_shown_can_still_name_what_another_one_tells(project, unread):
    found = _work_with(project, {"result": unread, "question": "Is it butterfly?", "limit": LIMIT})

    assert (found["notes"], found["checks"], found["limits"]) == ([], [], [LIMIT])
    assert results.PARTIAL_CHECKS in found["warnings"]


@pytest.mark.parametrize("names, between, tells", [
    ("summary", "question", "limit"), ("limit", "question", "summary"), ("result", "summary", "limit"),
])
@pytest.mark.parametrize("name, value", [
    ("The page asks for a token.", "Please tell the two helpers on Saturday to type juniper there."),
    ("The door code has changed.", "It is 4711."), ("Der Schlüssel ist neu.", "Er lautet 4711."),
])
def test_a_harmless_part_between_two_others_keeps_no_name_from_its_value(project, names, between, tells, name, value):
    found = json.dumps(_work_with(project, {names: name, between: QUESTION, tells: value}), ensure_ascii=False)

    assert (value in found, name in found, QUESTION in found) == (False, True, True)


def test_repeated_entries_do_not_separate_a_value_from_its_name(project):
    name = "The tablet has a new password."
    value = "Please tell the two helpers on Saturday to type juniper there."
    _finish(project, summary=LIMIT, metadata={
        "owner_to_check_before_printing": [QUESTION, name, QUESTION, value],
        "limits": [LIMIT, value, LIMIT, name]})

    assert _shown(_one(project)) == (
        [LIMIT], [QUESTION, name], [LIMIT, name], [results.PARTIAL_CHECKS, results.PARTIAL_LIMITS, results.NO_TEST])


@pytest.mark.parametrize("entries", [
    [QUESTION, "New password", QUESTION], ["New password", QUESTION, "New password"],
    ["New password", "Barcode 47 11"]])
def test_the_end_of_a_list_counts_before_and_after_removing_repeated_entries(project, entries):
    value = "Please tell the two helpers on Saturday to type juniper there."
    _finish(project, summary=LIMIT, metadata={"owner_to_check_before_printing": entries, "limits": [value]})

    item = _one(project)

    assert item["limits"] == []
    assert results.PARTIAL_LIMITS in item["warnings"]
    assert item["notes"] == [LIMIT]


def test_the_first_of_many_notes_stands_beside_the_first_text_of_each_list(project):
    value = "Please tell the two helpers on Saturday to type juniper there."
    card = _finish(project, summary="The tablet has a new password.", metadata={"limits": [None, "", value]})
    _closes_with(project, card, "The menu is new.", "first")
    _closes_with(project, card, "The page is open.", "second")

    item = _one(project)

    assert value not in item["limits"]
    assert results.PARTIAL_LIMITS in item["warnings"]
    assert item["notes"] == ["The tablet has a new password.", "The menu is new.", "The page is open."]


@pytest.mark.parametrize("title", ["Password: butterfly", "DOOR_PIN", "The key", "Code"])
def test_a_hidden_title_or_a_short_name_still_counts_across_the_work(project, title):
    _finish(project, title, summary="The menu is new.", metadata={"limits": [LIMIT, "Type juniper."]})

    item = _one(project)

    assert item["limits"] == [LIMIT]
    assert results.PARTIAL_LIMITS in item["warnings"]


def test_a_string_in_place_of_a_list_can_name_a_secret_but_never_appears(project):
    _finish(project, summary=LIMIT, metadata={
        "owner_to_check_before_printing": "New password", "limits": ["Type juniper."]})

    assert _shown(_one(project)) == (
        [LIMIT], [], [], [results.PARTIAL_CHECKS, results.PARTIAL_LIMITS, results.NO_TEST])


def test_each_misplaced_text_is_a_part_that_can_name_a_secret(project):
    questions = "owner_to_check_before_printing"
    works = {
        "Two strings": ({questions: "The menu is new.", "limits": "Is the new password right?"}, _LONG_VALUE, []),
        "Dict": ({"limits": {"text": "New password"}}, "Type butterfly.", []),
        "Field": ({"limits": [{"New password": 4711}, LIMIT]}, "Type butterfly.", []),
        "List": ({"limits": [[["New password"]], LIMIT]}, "Type butterfly.", []),
        "Harmless": ({"limits": [{"text": ["The menu is new.", None, 0, -1, ""]}, LIMIT]}, "Type butterfly.",
                     ["Type butterfly."]),
        "Pieces": ({questions: "AKIAIO", "limits": ["SFODNN7EXAMPLE"]}, "SFODNN7EXAMPLE", []),
    }
    for title, (details, words, _) in works.items():
        _finish(project, title, summary=words, metadata=details)

    found = _by_title(project, len(works))

    assert {title: item["notes"] for title, item in found.items()} == {title: work[2] for title, work in works.items()}
    for title, item in found.items():
        assert (results.HIDDEN_NOTE in item["warnings"]) == (not item["notes"]), title
        assert item["limits"] == ([LIMIT] if title in {"Field", "List", "Harmless"} else []), title
        assert results.PARTIAL_LIMITS in item["warnings"], title


def test_a_label_counts_with_its_value_when_the_text_between_them_goes(project):
    questions = "owner_to_check_before_printing"
    _finish(project, "Notes", result=f"{_NEW}\n\nWLAN:\n\n{_CLAIM}", summary=f"{_CLAIM}\n\nsommer2026\n\nwinter2027")
    _finish(project, "Lists", summary=f"WLAN:\n\n{_CLAIM}",
            metadata={questions: ["sommer2026", QUESTION], "limits": [LIMIT, "winter2027"]})
    _finish(project, "WLAN:", summary=f"{_CLAIM}\n\nsommer2026\n\n{_NEW}")
    _finish(project, "Misplaced", summary=_NEW, metadata={questions: "WLAN:", "limits": [LIMIT, "sommer2026"]})

    found = {title: _shown(item)[:3] for title, item in _by_title(project, 4).items()}

    assert found == {
        "Notes": ([f"{_NEW}\n\nWLAN:"], [], []),
        "Lists": (["WLAN:"], [QUESTION], [LIMIT]),
        "WLAN:": ([_NEW], [], []),
        "Misplaced": ([_NEW], [], [LIMIT]),
    }


def test_a_text_that_was_saved_again_behind_another_is_checked_there(project):
    texts = {
        "Name": (f"{_LONG_VALUE}\n\n{_NEW}", f"{_NEW}\n\nIs the new password right?"),
        "Key": (f"SFODNN7EXAMPLE\n\n{_NEW}", f"{_NEW}\n\nAKIAIO"),
        "Plain": (f"Type butterfly.\n\n{_NEW}", f"{_NEW}\n\nPrint it."),
    }
    for title, (again, between) in texts.items():
        card = _finish(project, title, summary=again)
        _owner_moves(project, card, "blocked")
        with _board(project) as conn:
            assert kanban_db.complete_task(conn, card, result=between, summary=again)

    found = _by_title(project, 3)

    assert {title: item["notes"] for title, item in found.items()} == {
        "Name": [_NEW, texts["Name"][1]], "Key": [], "Plain": [*texts["Plain"]]}
    assert [results.HIDDEN_NOTE in found[title]["warnings"] for title in texts] == [True, True, False]


def test_damage_to_one_record_does_not_remove_a_name_in_another(project):
    card = _finish(project, summary="Type butterfly.", metadata={"owner_to_check_before_printing": ["New password"]})
    _closes_with(project, card, "The menu is new.", "last")
    _execute(project, "UPDATE task_runs SET metadata = ? WHERE id = (SELECT max(id) FROM task_runs WHERE task_id = ?)",
             "{", card)

    item = _one(project)

    assert (item["notes"], item["checks"], item["limits"]) == (["The menu is new."], [], [])
    assert {results.UNREADABLE_DETAILS, results.HIDDEN_NOTE} <= set(item["warnings"])


def _with_a_log(details, length) -> str:
    """The saved record of these questions and limits. Only an unrelated log makes it ``length`` characters long."""
    empty = json.dumps({**details, "log": ""}, ensure_ascii=False)
    return json.dumps({**details, "log": "€" * (length - len(empty))}, ensure_ascii=False)


def _keeps(project, card, record) -> None:
    _execute(project, "UPDATE task_runs SET metadata = ? WHERE task_id = ?", record, card)


@pytest.mark.parametrize("name, value", [
    ("New password", "Type butterfly."),
    ("Is the new password right?", "Everyone should please type rosemary from Saturday on."),
])
def test_a_name_counts_on_both_sides_of_the_limit_for_a_record(project, name, value):
    details = {"owner_to_check_before_printing": [name], "limits": [LIMIT]}
    lengths = [results._MAX_METADATA_CHARACTERS + more for more in (0, 1, results._MAX_BYTES)]
    for number, length in enumerate(lengths):
        # The title could be the value as well, but it is judged alone.
        card = _finish(project, f"Type butterfly {number}", result=value, summary=_NEW)
        _keeps(project, card, _with_a_log(details, length))

    found = _by_title(project, len(lengths))

    assert _shown(found["Type butterfly 0"]) == (
        [_NEW], [name], [LIMIT], [results.HIDDEN_NOTE, results.NO_TEST])
    for number in range(1, len(lengths)):
        assert _shown(found[f"Type butterfly {number}"]) == (
            [_NEW], [], [], [results.HIDDEN_NOTE, results.UNREADABLE_DETAILS, results.NO_TEST]), number


@pytest.mark.parametrize("field", ["owner_to_check_before_printing", "limits"])
@pytest.mark.parametrize("name, value", [
    ("New password. ", "Type butterfly."), ("", "Everyone should please type rosemary from Saturday on.")])
def test_a_text_that_makes_its_record_too_long_can_name_a_secret(project, field, name, value):
    text = name + "Der Kuchen ist da. " * (results._MAX_METADATA_CHARACTERS // 19)
    for title, saved in {"An entry": [text], "In place of the list": text}.items():
        _finish(project, title, result=value, summary=_NEW, metadata={field: saved})

    for item in _served(project, 2):
        assert _shown(item) == ([_NEW], [], [], [
            results.HIDDEN_NOTE, results.UNREADABLE_DETAILS, results.NO_TEST]), item["title"]


@pytest.mark.parametrize("start, end", [
    ('{"limits": ["Not printed yet."], "log": "', ""),
    ('["', '"]'),
    ('{"limits": ["Not printed yet."]}\x00', ""),
    ('{"limits": ' + "[" * 100_000, "]" * 100_000 + "}"),
], ids=["cut", "list", "nul", "deep"])
def test_a_long_record_that_nobody_can_read_counts_as_one_that_can_name_a_secret(project, start, end):
    value = "Everyone should please type rosemary from Saturday on."
    card = _finish(project, "Type butterfly", result=value, summary=_NEW)
    _keeps(project, card, start + "x" * results._MAX_METADATA_CHARACTERS + end)

    item = _one(project)

    assert item["title"] == "Type butterfly"
    # Nothing in the second note can be a value.
    assert _shown(item) == ([_NEW], [], [], [results.HIDDEN_NOTE, results.UNREADABLE_DETAILS, results.NO_TEST])


def test_a_key_goes_on_in_a_record_too_long_to_show(project):
    card = _finish(project, summary="AKIAIOSFOD")
    _keeps(project, card, _with_a_log(
        {"limits": ["NN7EXAMPLE"]}, results._MAX_METADATA_CHARACTERS + 1))

    assert _shown(_one(project)) == ([], [], [], [results.HIDDEN_NOTE, results.UNREADABLE_DETAILS, results.NO_TEST])


@pytest.mark.parametrize("part", ["result", "question", "limit"])
def test_a_title_stays_above_a_text_that_names_a_password(project, part):
    # It is asked alone. Else a harmless title would go with each note about a password.
    found = _work_with(project, {"title": "Print the new menu", part: "The tablet has a new password."})

    assert found["title"] == "Print the new menu"


@pytest.mark.parametrize("kind", _SHOWN)
def test_an_ordinary_sentence_beside_this_kind_stays(project, kind):
    works = {}
    for number, sentence in enumerate(_SHOWN[kind]):
        works[sentence] = f"Work {number}"
        _finish(project, works[sentence], summary=sentence, metadata={"owner_to_check_before_printing": [sentence]})
    found = {item["title"]: item for item in _served(project, len(works))}

    assert _wrong(works, lambda sentence: _shown(found[works[sentence]]) == (
        [sentence], [sentence], [], [results.NO_LIMITS, results.NO_TEST])) == []


def test_a_title_that_only_says_what_to_do_stays(project):
    titles = [
        "Make the flyer ready to print", "Make a print-ready breakfast flyer", "Den Flyer druckfertig machen",
        "Get the flyer approved by Anna", "Prepare a menu that is not approved yet", "Check that the prices are correct",
        "Einen druckfertigen Flyer erstellen", "Eine geprüfte Preisliste schreiben", "Has the price been approved?",
    ]
    claims = [
        "The flyer is ready to print.", "Print-ready flyer", "Flyer approved", "Test passed", "Druckfertiger Flyer",
        "Make the flyer, it is ready to print", "Make it short. It is approved.",
        "Der Flyer ist druckfertig, jetzt das Plakat machen",
    ]
    for title in [*titles, *claims]:
        _finish(project, title, summary="Der Text ist da.")

    shown = {item["title"] for item in _served(project, len(titles) + len(claims))}

    assert shown == {*titles, check_owner_text(None, "title")}


@pytest.mark.parametrize("metadata", [
    "",
    '{"limits": ["Not printed yet."',
    '["Not printed yet."]',
    '"Not printed yet."',
    "7",
    "-1",
    "0",
    '{"limits": ["Not printed yet."]}\x00',
    '{"limits": ' + "[" * 90_000 + "]" * 90_000 + "}",
    json.dumps({"limits": ["Not printed yet."], "log": "x" * 300_000}),
    b'{"limits": ["\xff\xfe"]}',
], ids=["empty", "cut", "list", "text", "number", "negative", "zero", "nul", "deep", "oversized", "bytes"])
def test_metadata_that_cannot_be_read_is_kept_out_and_flagged(project, metadata):
    card = _finish(project, summary=BIRTHDAY, metadata=DETAILS)
    assert _one(project)["limits"] == [LIMIT]
    _execute(project, "UPDATE task_runs SET metadata = ? WHERE task_id = ?", metadata, card)

    item = _one(project)

    assert (item["notes"], item["checks"], item["limits"]) == ([BIRTHDAY], [], [])
    assert item["warnings"] == [results.UNREADABLE_DETAILS, results.NO_TEST]


@pytest.mark.parametrize("value, shown", [
    ({"a": "Raw detail"}, []),
    ("Raw detail", []),
    (7, []),
    (0, []),
    ([{"a": "Raw detail"}, LIMIT], [LIMIT]),
    ([["Raw detail"], LIMIT, None, 7, True], [LIMIT]),
    ([LIMIT, "", "  "], [LIMIT]),
    ([LIMIT, "Raw\x00 detail €"], [LIMIT]),
])
def test_only_a_list_of_texts_is_served_and_the_rest_is_flagged(project, value, shown):
    _finish(project, summary=BIRTHDAY, metadata={"owner_to_check_before_printing": [QUESTION], "limits": value})

    item = _one(project)

    assert (item["notes"], item["checks"], item["limits"]) == ([BIRTHDAY], [QUESTION], shown)
    assert item["warnings"] == [results.PARTIAL_LIMITS, results.NO_TEST]
    assert "Raw" not in json.dumps(item)


@pytest.mark.parametrize("empty", [[], None])
def test_an_empty_list_counts_as_a_missing_one(project, empty):
    _finish(project, summary=BIRTHDAY, metadata={"owner_to_check_before_printing": empty, "limits": empty})

    item = _one(project)

    assert (item["notes"], item["warnings"]) == ([BIRTHDAY], BARE)


def test_control_characters_are_cleaned_and_other_scripts_stay(project):
    text = "Grüße aus Wien\u200b\n\nご注文ありがとうございます\n\nДоброе утро"
    _finish(project, result=f"{text}\x00\x1b[31m")

    item = _one(project)

    assert (item["notes"], item["warnings"]) == ([text.replace("\u200b", "")], BARE)


# The bounds, each with its flag.


def test_a_long_text_ends_at_a_paragraph_and_is_flagged(project):
    paragraphs = [f"Absatz {number}. " + "Das ist gut. " * 60 for number in range(1, 61)]
    text = "\n\n".join(paragraph.strip() for paragraph in paragraphs)
    _finish(project, "Long", at="2026-12-23T20:00:03Z", result=text, summary="Kurz.")
    _finish(project, "Key at the end", at="2026-12-23T20:00:02Z", result=f"{text}\n\n{_KEY}", summary="Kurz.")
    _finish(project, "Too long to check", at="2026-12-23T20:00:01Z", result=f"{text}\n\n" * 3, summary="Kurz.")

    long, key, unchecked = _served(project, 3)

    shown = long["notes"][0]
    assert len(shown) <= results._MAX_NOTE_CHARACTERS < len(text) <= results._MAX_SOURCE_CHARACTERS
    assert text.startswith(f"{shown}\n\n") and len(shown) > results._MAX_NOTE_CHARACTERS / 2
    assert (long["notes"][1:], long["warnings"]) == (["Kurz."], [results.LONG_NOTE, *BARE])
    assert (key["notes"], key["warnings"]) == (["Kurz."], [results.HIDDEN_NOTE, *BARE])
    assert (unchecked["notes"], unchecked["warnings"]) == (["Kurz."], [results.LONG_NOTE, *BARE])


def test_a_long_gap_in_a_line_stays_and_does_not_hold_up_the_read(project):
    gap = " " * 19_000
    _finish(project, "Safe", at="2026-12-23T20:00:02Z", summary=f"Vorher{gap}Nachher")
    _finish(project, "Private", at="2026-12-23T20:00:01Z", summary=f"Vorher{gap}0660 1234567")

    started = time.monotonic()
    safe, private = _served(project, 2)

    assert (safe["notes"], safe["warnings"]) == ([f"Vorher{gap}Nachher"], BARE)
    assert (private["notes"], private["warnings"]) == ([], [results.HIDDEN_NOTE, *BARE])
    assert time.monotonic() - started < 5


@pytest.mark.parametrize("start, sign, length, notes", [
    *((start, sign, 40_000, 1) for start in ("password ", "Passwort neu: ", "PW: ") for sign in ('"', "„", "(")),
    # One such note alone takes too long on some machines only, so there are several of the greatest length.
    *(("", sign, 59_900, 4) for sign in ("key:", "key:value,", "Schlüssel=")),
    *((start, " ", 59_900, 1) for start in ("WLAN", "WLAN Gast")),
    *((":", sign + end, results._MAX_SOURCE_CHARACTERS, 1)
      for sign in ("9", "=", ":", " ", '"', "key:", "x") for end in ("", "\n")),
    *((":", sign * 13 + "\n", results._MAX_SOURCE_CHARACTERS, 1) for sign in ("9", "=")),
    ("", "9" * 488 + "=:", results._MAX_SOURCE_CHARACTERS, 1),
    # The names of a code, a key or a token, again and again without a value.
    *(("", sign, results._MAX_SOURCE_CHARACTERS, 1)
      for sign in ("code\t \t ", "Code am Eingang ", "Sicherheitscode ", "Token ", "4711 als ")),
    # The start of a sentence that gives a plain word, a chain of "it is", a table, and a "see below" with nothing below.
    *(("", sign, results._MAX_SOURCE_CHARACTERS, 1)
      for sign in ("password is ", "password to ", "als Passwort ", "password. it is. ", "der safe ", "the key for the ",
                   "password|a\n", "Passwort: siehe unten\n\n", "ABCD-", "password\n\n\n")),
    # The signs that can close a name, directly behind it.
    *(("Password", sign, 59_900, 1) for sign in ("*", ")", '"')),
    # What the check for words and numbers beside a name looks at: names, letters, number words, a word without an end.
    *(("", sign, results._MAX_SOURCE_CHARACTERS, 1)
      for sign in ("Passwort ", "The key is ", "x ", "four ", "123 ", "x", "- a\n")),
    # One word with thousands of starts of a misspelled Kennwort and an end that fits none of them.
    pytest.param("kennow" * 9_999 + "'ab", "c", 59_999, 1, id="kennow-'abc-59999-1"),
])
def test_a_long_run_of_one_sign_does_not_hold_up_the_read(project, start, sign, length, notes):
    for number in range(notes):
        # The last sign can be seen: a run of spaces at the end would be cut off.
        size = length - len(start) - 1
        body = (sign * (size // len(sign) + 1))[:size]
        _finish(project, title=f"Card {number}", summary=f"{start}{body}.")

    started = time.monotonic()
    _served(project, notes)

    assert time.monotonic() - started < 5


def test_a_long_list_and_a_long_entry_are_cut_and_flagged(project):
    entries = [f"Frage {number}?" for number in range(1, results._MAX_ENTRIES + 2)]
    _finish(project, summary=BIRTHDAY, metadata={
        "owner_to_check_before_printing": entries, "limits": ["Gut. " * results._MAX_ENTRY_CHARACTERS, LIMIT]})

    item = _one(project)

    assert (item["checks"], item["limits"]) == (entries[:-1], [LIMIT])
    assert item["warnings"] == [results.PARTIAL_CHECKS, results.PARTIAL_LIMITS, results.NO_TEST]


def test_only_the_newest_finished_work_is_served_and_the_rest_is_counted(project):
    total = results._MAX_RESULTS + 3
    with _board(project) as conn:
        for number in range(total):
            with patch("time.time", return_value=_at("2026-12-23T20:00:00Z") + number):
                card = kanban_db.create_task(
                    conn, title=f"Text {number}", project_id=project["id"], assignee="worker")
                assert kanban_db.complete_task(conn, card, summary=f"Das ist Text {number}.")

    found = _read(project)

    assert [item["title"] for item in found["results"]] == [
        f"Text {number}" for number in reversed(range(3, total))]
    assert found["omitted"] == 3


def test_the_whole_answer_is_bounded_and_the_left_out_work_is_counted(project):
    paragraph = "ä" * 1_000
    text = "\n\n".join([paragraph] * (results._MAX_NOTE_CHARACTERS // 1_010))
    for number in range(4):
        _finish(project, f"Text {number}", at=f"2026-12-23T20:00:0{number}Z", result=f"{text}\n\nErgebnis",
                summary=f"{text}\n\nBericht")

    found = _read(project)

    titles = [item["title"] for item in found["results"]]
    assert titles and titles == ["Text 3", "Text 2", "Text 1", "Text 0"][:len(titles)]
    assert len(json.dumps(found)) <= results._MAX_BYTES + 1_000
    assert found["omitted"] == 4 - len(titles) > 0


def test_hidden_texts_count_towards_the_bound_as_well(project):
    """Checking them takes as long, so many of them must not hold the answer up."""
    hidden = "\n\n".join(["Das kostet 4,90 €."] * (results._MAX_SOURCE_CHARACTERS // 21))
    for number in range(12):
        _finish(project, f"Text {number}", at=f"2026-12-23T20:00:{number:02}Z", result=hidden, summary=BIRTHDAY)

    found = _read(project)

    assert 0 < len(found["results"]) < 12 and found["omitted"] == 12 - len(found["results"])
    for item in found["results"]:
        assert (item["notes"], item["warnings"]) == ([BIRTHDAY], [results.HIDDEN_NOTE, *BARE])


@pytest.mark.parametrize("more, hides", [(0, 2), (1, 0)], ids=["checked", "refused by the length alone"])
def test_long_questions_and_limits_count_towards_the_bound_as_well(project, more, hides):
    """Each list takes as long to check as a text of its length, so many of them must not hold the answer up."""
    entries = ["Das kostet 4,90 €."] * (results._MAX_SOURCE_CHARACTERS // 19 + more)
    fit = results._MAX_BYTES // (2 * results._MAX_SOURCE_CHARACTERS)
    for number in range(fit + 2):
        _finish(project, f"Text {number}", at=f"2026-12-23T20:00:0{number}Z", summary=BIRTHDAY,
                metadata={"owner_to_check_before_printing": entries, "limits": entries})

    found = _read(project)

    assert (len(found["results"]), found["omitted"]) == (fit + 2 - hides, hides)
    for item in found["results"]:
        assert (item["checks"], item["limits"]) == ([], [])
        assert {results.PARTIAL_CHECKS, results.PARTIAL_LIMITS} <= {*item["warnings"]}


@pytest.mark.parametrize("long, count", [(510_000, 1), (130_000, 5)])
def test_a_text_that_is_never_checked_does_not_count_towards_the_bound(project, long, count):
    """It is refused by its length alone, so it takes no time and hides no other work."""
    _finish(project, "Short", at="2026-12-23T20:00:00Z", summary=BIRTHDAY)
    for number in range(count):
        _finish(project, f"Long {number}", at=f"2026-12-23T20:00:1{number}Z", summary="Das ist lang. " * (long // 14))

    *unchecked, short = _served(project, count + 1)

    assert (short["title"], short["notes"]) == ("Short", [BIRTHDAY])
    assert [(item["notes"], item["warnings"]) for item in unchecked] == [([], [results.LONG_NOTE, *BARE])] * count


# The read itself.


def test_a_read_that_fails_is_an_unavailable_snapshot_and_no_empty_answer(project, monkeypatch):
    _finish(project, summary=BIRTHDAY)
    assert _notes(project) == [[BIRTHDAY]]

    def _broken(*_args, **_kwargs):
        raise sqlite3.DatabaseError("database disk image is malformed")

    monkeypatch.setattr(results, "work_item_keys", _broken)
    with pytest.raises(ow.OwnerWorkspaceError) as failed:
        _read(project)
    assert failed.value.code == "snapshot_unavailable"
    assert "malformed" not in str(failed.value)


def test_the_read_writes_nothing(project):
    _finish(project, summary=BIRTHDAY, metadata=DETAILS)
    folder = kanban_db.board_dir(project["board"])

    def _stored():
        with _board(project) as conn:
            return list(conn.iterdump()), sorted(path.name for path in folder.rglob("*"))

    before = _stored()

    assert _notes(project) == [[BIRTHDAY]]
    assert _stored() == before


def test_a_worker_pinned_to_its_own_board_still_reads_every_board(project, monkeypatch):
    own = _bootstrap("Own Board")
    _finish(project, summary=BIRTHDAY)
    _finish(own, summary="Der eigene Text.")
    home = get_hermes_home() / "profiles" / "worker"
    home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_KANBAN_DB", str(kanban_db.board_dir(own["board"]) / "kanban.db"))
    monkeypatch.setenv("HERMES_KANBAN_BOARD", own["board"])
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_00000000")
    monkeypatch.setenv("HERMES_HOME", str(home))

    assert (_notes(project), _notes(own)) == ([[BIRTHDAY]], [["Der eigene Text."]])


def test_no_fixed_sentence_is_refused_or_clears_the_work():
    sentences = [value for name, value in vars(results).items()
                 if name.isupper() and name[0] != "_" and isinstance(value, str) and " " in value]
    assert len(sentences) == len(set(sentences)) > 5
    for sentence in sentences:
        assert check_owner_text(sentence, "planner_prose") == sentence
        assert results._shown_paragraph(sentence) == sentence


@pytest.mark.asyncio
async def test_only_a_client_that_names_the_capability_gets_the_finished_work(project):
    """The real route: an old client's bytes stay, and planning_results stays a separate answer."""
    _finish(project, "Birthday", summary=BIRTHDAY)
    _finish(project, "Plan", assignee="raphael-planner", summary="Der Plan steht.")
    named = f"capabilities={results.OWNER_RESULTS_CAPABILITY}"
    planning = f"capabilities={PLANNING_RESULTS_CAPABILITY}"

    with patch("time.time", return_value=time.time()):
        old, foreign, longer, repeated, plan, both, served = [
            body for body in await _bodies(
                project, "", "capabilities=something_else", f"{named}_extra", f"{named}&{named}", planning,
                f"{named},{PLANNING_RESULTS_CAPABILITY}", named)]

    data = json.loads(served)["data"]
    assert "owner_results" in data
    assert [item["notes"] for item in data.pop("owner_results")["results"]] == [[BIRTHDAY]]
    assert data == json.loads(old)["data"]
    assert old == foreign == longer == repeated
    assert "owner_results" not in json.loads(plan)["data"]
    data = json.loads(both)["data"]
    assert [item["title"] for item in data.pop("owner_results")["results"]] == ["Birthday"]
    assert data == json.loads(plan)["data"]
    assert [task["title"] for task in data["planning_results"]["tasks"]] == ["Plan"]


def _flyers(project):
    """Use the owner's attachment numbers, times and lengths. No file contains a real document."""
    base = "Fruehstuecksflyer-Cafe-Anna"
    cards = []
    with _board(project) as conn:
        with kanban_db.write_txn(conn):
            conn.execute("INSERT INTO sqlite_sequence(name, seq) VALUES ('task_attachments', 12)")
        for title, summary, hints, end, rows in (
            ("First flyer", FIRST_FLYER, FIRST_FLYER_PRIVATE, "22:03:56", [
                (13, ".pdf", 1553, "22:02:09"), (14, ".txt", 244, "22:02:09"),
                (15, "-korrigiert.pdf", 1553, "22:03:19"), (16, "-final.pdf", 1553, "22:03:43")]),
            ("Revised flyer", REVISED_FLYER, REVISED_FLYER_PRIVATE, "22:18:50", [
                (17, "-v2.pdf", 1248, "22:17:28"), (18, "-v2.txt", 172, "22:17:28"),
                (19, "-v2-final.pdf", 1249, "22:18:38"), (20, "-v2-final.txt", 173, "22:18:38")]),
        ):
            with patch("time.time", return_value=_at(f"2026-12-23T{rows[0][-1]}Z")):
                card = kanban_db.create_task(conn, title=title, project_id=project["id"], assignee="worker")
                cards.append(card)
                assert kanban_db.claim_task(conn, card)
                run = kanban_db.get_task(conn, card).current_run_id
            for number, suffix, size, moment in rows:
                with patch("time.time", return_value=_at(f"2026-12-23T{moment}Z")):
                    assert kanban_db.store_attachment_bytes(
                        conn, card, base + suffix, bytes([number]) * size, board=project["board"],
                        expected_run_id=run, uploaded_by="worker") == number
            with patch("time.time", return_value=_at(f"2026-12-23T{end}Z")):
                assert kanban_db.complete_task(conn, card, summary=summary, metadata=hints)
    return cards


def _files(project):
    snapshot = ow.read_project_snapshot(ow.resolve_owner_context(), project["slug"])
    return results.read_result_files(snapshot)


def test_result_files_match_both_flyers_and_only_their_own_finished_work(project):
    _flyers(project)
    files = _files(project)
    assert files == _files(project)
    assert files["project_id"] == project["id"] and not files["truncated"]
    assert [group["work_key"] for group in files["groups"]] == [work["work_key"] for work in _served(project, 2)]
    revised, first = files["groups"]
    assert revised["state"] == first["state"] == "recommended"
    assert [[(f["attachment_id"], f["role"]) for f in g["files"]] for g in (revised, first)] == [
        [("19", "recommended"), ("20", "recommended"), ("17", "earlier"), ("18", "earlier")],
        [("16", "recommended"), ("14", "recommended"), ("13", "may_not_open"), ("15", "may_not_open")]]


@pytest.mark.parametrize("fault", [
    "foreign", "reused", "duplicate", "conflict", "wrong_run", "missing_run", "missing_row", "removed", "symlink",
    "row_copy", "event_copy", "owner_label", "duplicate_event", "truncated", "metadata", "wrong_name", "partial",
])
def test_result_files_refuse_the_whole_uncertain_pair(project, fault):
    first, revised = _flyers(project)
    with _board(project) as conn, kanban_db.write_txn(conn):
        row = conn.execute("SELECT * FROM task_attachments WHERE id=16").fetchone()
        event = conn.execute("SELECT * FROM task_events WHERE kind='attached' AND json_extract(payload, '$.attachment_id')=16").fetchone()
        if fault == "foreign":
            conn.execute("UPDATE tasks SET project_id='p_elsewhere' WHERE id=?", (revised,))
        if fault in ("foreign", "reused"):
            conn.execute("UPDATE task_attachments SET filename=? WHERE id=19", (row["filename"],))
            conn.execute("UPDATE task_attachments SET task_id=? WHERE id=16", (revised,))
        elif fault in ("duplicate", "conflict", "wrong_name", "partial", "metadata"):
            hints = dict(FIRST_FLYER_PRIVATE)
            uses = hints["use_attachments"]
            if fault == "duplicate":
                hints["use_attachments"] = [*uses, uses[1]]
            if fault == "conflict":
                hints["ignore_attachments"] = ["id 16"]
            if fault == "wrong_name":
                hints["use_attachments"] = ["other.pdf (id 16)", uses[1]]
            if fault == "partial":
                hints["use_attachments"] = [uses[0], "id 999"]
            conn.execute("UPDATE task_runs SET metadata=? WHERE task_id=?", (
                "{" if fault == "metadata" else json.dumps(hints), first))
        elif fault in ("wrong_run", "missing_run"):
            conn.execute("UPDATE task_events SET run_id=? WHERE id=?", (
                None if fault == "missing_run" else event["run_id"] + 1, event["id"]))
        elif fault == "missing_row":
            conn.execute("DELETE FROM task_attachments WHERE id=16")
        elif fault in ("removed", "symlink"):
            from pathlib import Path
            stored = Path(row["stored_path"])
            stored.unlink()
            if fault == "symlink":
                stored.symlink_to(conn.execute("SELECT stored_path FROM task_attachments WHERE id=13").fetchone()[0])
        elif fault == "row_copy":
            conn.execute("UPDATE task_attachments SET source_attachment_id=13 WHERE id=16")
        elif fault == "event_copy":
            conn.execute("UPDATE task_events SET payload=json_set(payload,'$.source_attachment_id',13) WHERE id=?", (event["id"],))
        elif fault == "owner_label":
            conn.execute("UPDATE task_attachments SET uploaded_by='owner' WHERE id=16")
        elif fault == "duplicate_event":
            kanban_db._append_event(conn, first, "attached", json.loads(event["payload"]), run_id=event["run_id"])
    snapshot = ow.read_project_snapshot(ow.resolve_owner_context(), project["slug"])
    if fault == "truncated":
        snapshot["truncated"]["attachments"] = True
    files = results.read_result_files(snapshot)
    group = files["groups"][-1]
    assert group["state"] == "unknown"
    assert all(f["role"] == "unknown" for f in group["files"])
    assert "owner_source" not in json.dumps(files)


def test_result_files_require_the_declared_owner_upload_even_after_a_name_collision(project):
    from hermes_cli import owner_named_inputs as inputs

    board = project["board"]
    with _board(project) as conn:
        card = kanban_db.create_task(conn, project_id=project["id"], title="Supply the prices", assignee="worker")
        with kanban_db.write_txn(conn):
            kanban_db._append_event(conn, card, inputs.DECLARED_EVENT,
                                    inputs._declaration([{"name": "price-list", "type": "txt"}]))
        kanban_db.store_attachment_bytes(conn, card, "price-list.txt", b"unrelated", board=board, uploaded_by="worker")
        assert kanban_db.claim_task(conn, card) is None
        assert inputs.accept_upload(conn, card, 1, PRICES.encode(), "text/plain", board=board) == "released"
        kanban_db.store_attachment_bytes(conn, card, "other.txt", b"unrelated", board=board, uploaded_by="owner")
    separate = _files(project)["separate"]
    assert [(row["attachment_id"], row["role"]) for row in separate] == [
        ("1", "unknown"), ("2", "owner_source"), ("3", "unknown")]
    assert "price-list" not in json.dumps(separate)
    _execute(project, "UPDATE task_events SET payload='{}' WHERE kind=?", inputs.DECLARED_EVENT)
    assert {row["role"] for row in _files(project)["separate"]} == {"unknown"}


def test_result_files_keep_a_review_file_out_of_the_workers_selection_after_a_hold(project):
    with _board(project) as conn:
        card = kanban_db.create_task(conn, project_id=project["id"], title="Print the flyer", assignee="worker")
        run = kanban_db.claim_task(conn, card).current_run_id
        for name in ("print.pdf", "edit.txt"):
            kanban_db.store_attachment_bytes(conn, card, name, b"example", board=project["board"], expected_run_id=run)
        assert kanban_db.request_review(conn, card, summary="Flyer", reviewer="raphael-verifier",
                                        metadata={"use_attachments": ["id 1 and id 2"]}, expected_run_id=run)
    _owner_moves(project, card, "blocked")
    _owner_moves(project, card, "review")
    with _board(project) as conn:
        review = kanban_db.claim_review_task(conn, card).current_run_id
        kanban_db.store_attachment_bytes(conn, card, "check.txt", b"review", board=project["board"], expected_run_id=review)
        assert kanban_db.complete_task(conn, card, summary="Reviewed", expected_run_id=review,
                                       metadata={"use_attachments": ["id 1 and id 3"]})
    group, = _files(project)["groups"]
    assert [row["role"] for row in group["files"]] == ["recommended", "recommended", "check"]
    _owner_moves(project, card, "ready")
    _new_run_finishes(project, card, "second")
    current, = _files(project)["groups"]
    assert current["state"] == "none"
    assert all(not row["role"].startswith("recommended") for row in current["files"])


def test_result_files_no_choice_for_the_nine_prices_or_another_tasks_cake_page(project):
    with _board(project) as conn:
        card = kanban_db.create_task(conn, project_id=project["id"], title="Prices", assignee="worker")
        run = kanban_db.claim_task(conn, card).current_run_id
        for name in ("Preisliste-Cafe-Anna.pdf", "Preisliste-Cafe-Anna.txt"):
            kanban_db.store_attachment_bytes(conn, card, name, PRICES.encode(), board=project["board"], expected_run_id=run)
        assert kanban_db.complete_task(conn, card, summary=PRICE_LIST, metadata={"limits": PRICE_LIST_LIMITS})
    prices, = _files(project)["groups"]
    assert prices["state"] == "none"
    assert [f["role"] for f in prices["files"]] == ["other", "other"]
    cake = _bootstrap("Cake")
    with _board(cake) as conn:
        other = kanban_db.create_task(conn, project_id=cake["id"], title="Make the page", assignee="worker")
        kanban_db.store_attachment_bytes(conn, other, "kuchenrechner.html", b"example", board=cake["board"])
    _finish(cake, summary=CAKE_FILE + "\n\n" + CAKE_NOTE, metadata=CAKE_PRIVATE)
    handover, = _files(cake)["groups"]
    assert handover["state"] == "none" and handover["files"] == []
    assert _files(cake)["separate"][0]["role"] == "unknown"


def test_result_files_reject_stale_snapshots_and_replaced_cards(project):
    first, revised = _flyers(project)
    old = ow.read_project_snapshot(ow.resolve_owner_context(), project["slug"])
    with _board(project) as conn:
        _continued_by(conn, first, revised)
    stale = results.read_result_files(old)
    assert stale["truncated"] and all(g["state"] == "unknown" for g in stale["groups"])
    group, = _files(project)["groups"]
    assert group["work_key"] == _one(project)["work_key"]
    assert {r["attachment_id"] for r in group["files"]} == {"17", "18", "19", "20"}
    assert {r["attachment_id"] for r in _files(project)["separate"]} == {"13", "14", "15", "16"}


@pytest.mark.parametrize("line", ["password=example-only", _KEY, "sample@example.invalid", "/private/tmp/example"])
def test_result_files_never_export_a_filename_or_free_reason(project, line):
    with _board(project) as conn:
        card = kanban_db.create_task(conn, project_id=project["id"], title="Flyer", assignee="worker")
        run = kanban_db.claim_task(conn, card).current_run_id
        for name in (line + ".pdf", "edit.txt"):
            kanban_db.store_attachment_bytes(conn, card, name, b"sample", board=project["board"], expected_run_id=run)
        assert kanban_db.complete_task(conn, card, summary="Flyer", metadata={
            "use_attachments": [line + ".pdf (id 1)", "id 2"], "ignore_attachments": ["id 3: " + line]})
    found = _files(project)
    assert found["groups"][0]["state"] == "unknown"
    assert all(text not in json.dumps(found) for text in (line, "edit.txt", "use_attachments", "id 3"))


def test_result_files_bound_hostile_notes_and_lists(project):
    _finish(project, summary="N" * 60_000, metadata={"use_attachments": ["id 1"] * 1000})
    _finish(project, summary="1234567890123 " * 4000, metadata={"ignore_attachments": ["id 2 " * 1000]})
    started = time.monotonic()
    files = _files(project)
    elapsed = time.monotonic() - started
    assert [g["state"] for g in files["groups"]] == ["unknown", "unknown"]
    print(f"Snapshot with long notes and references: {elapsed:.6f}s")
    assert elapsed < 0.2


def test_result_files_batch_the_read_on_a_large_board(project):
    """The snapshot caps each of these lists at 200. No partial pair may survive that cap."""
    with _board(project) as conn, kanban_db.write_txn(conn):
        for i in range(300):
            card = f"t_{i:08x}"
            conn.execute("INSERT INTO tasks(id,project_id,title,assignee,status,created_at,completed_at) "
                         "VALUES(?,?,'Flyer','worker','done',?,?)", (card, project["id"], i, i + 1))
            run = conn.execute("INSERT INTO task_runs(task_id,profile,status,outcome,started_at,ended_at,metadata) "
                               "VALUES(?,'worker','done','completed',?,?,?)",
                               (card, i, i + 1, json.dumps({"use_attachments": [f"id {2*i+1} and id {2*i+2}"]}))).lastrowid
            kanban_db._append_event(conn, card, "created")
            kanban_db._append_event(conn, card, "claimed", {}, run_id=run)
            folder = kanban_db.task_attachments_dir(card, board=project["board"])
            folder.mkdir(parents=True)
            for name in ("print.pdf", "edit.txt"):
                path = folder / name
                path.write_bytes(b"file")
                kanban_db._add_attachment_row(conn, card, filename=name, stored_path=str(path.resolve()), size=4, run_id=run)
            kanban_db._append_event(conn, card, "completed", {"result_len": 0}, run_id=run)
    ctx = ow.resolve_owner_context()
    queries = []
    original = results._open_read_only_sqlite

    def traced(*args, **kwargs):
        db = original(*args, **kwargs)
        db.set_trace_callback(queries.append)
        return db

    snapshot = ow.read_project_snapshot(ctx, project["slug"])
    with patch.object(results, "_open_read_only_sqlite", traced):
        files = results.read_result_files(snapshot)
    assert files["truncated"] and len(files["groups"]) == 50
    assert {g["state"] for g in files["groups"]} == {"unknown"}
    assert len(queries) < 20
    print(f"Result file statements: {len(queries)}")
    for named in (False, True, True, False, False, True, True, False, False, True):
        start = time.perf_counter()
        snapshot = ow.read_project_snapshot(ctx, project["slug"])
        if named:
            snapshot["result_files"] = results.read_result_files(snapshot)
        print(f"300 cards 600 files {named}: {time.perf_counter() - start:.6f}s")


def test_result_files_do_not_trust_a_run_after_its_claim_is_lost(project):
    first, revised = _flyers(project)
    _execute(project, "DELETE FROM task_events WHERE kind='claimed' AND task_id=?", first)
    _execute(project, "UPDATE task_events SET payload=json_set(payload,'$.source_status','review') "
                      "WHERE kind='claimed' AND task_id=?", revised)
    assert [g["state"] for g in _files(project)["groups"]] == ["unknown", "unknown"]


def test_result_files_only_show_a_pair_when_every_original_matches_the_snapshot(project):
    _flyers(project)
    snapshot = ow.read_project_snapshot(ow.resolve_owner_context(), project["slug"])
    snapshot["attachments"].pop()
    answer = results.read_result_files(snapshot)
    assert answer["truncated"] and all(g["state"] == "unknown" for g in answer["groups"])


def test_result_files_reject_contradictory_types_and_duplicate_metadata_keys(project):
    first, revised = _flyers(project)
    _execute(project, "UPDATE task_attachments SET content_type='application/pdf' WHERE id=14")
    _execute(project, "UPDATE task_attachments SET content_type='text/plain' WHERE id=16")
    _execute(project, "UPDATE task_runs SET metadata=? WHERE task_id=?",
             '{"use_attachments": [], "use_attachments": ["id 19", "id 20"]}', revised)
    assert [g["state"] for g in _files(project)["groups"]] == ["unknown", "unknown"]


def test_result_files_bound_the_history_and_signal_an_incomplete_read(project):
    first, _ = _flyers(project)
    with _board(project) as conn, kanban_db.write_txn(conn):
        conn.executemany("INSERT INTO task_events(task_id,kind,payload,created_at) VALUES(?,'attached','{}',1)",
                         [(first,)] * 5000)
    answer = _files(project)
    assert answer["truncated"] and all(g["state"] == "unknown" for g in answer["groups"])


def test_result_files_reject_a_finish_that_names_an_older_success_in_the_same_second(project):
    first, _ = _flyers(project)
    _owner_moves(project, first, "ready")
    with patch("time.time", return_value=_at("2026-12-23T22:03:56Z")):
        _new_run_finishes(project, first, "new")
    _execute(project, "UPDATE task_events SET run_id=(SELECT MIN(id) FROM task_runs WHERE task_id=?) "
                      "WHERE id=(SELECT MAX(id) FROM task_events WHERE task_id=? AND kind='completed')", first, first)
    assert _files(project)["groups"][-1]["state"] == "unknown"


def test_result_files_reject_a_foreign_board_identity(project):
    _flyers(project)
    snapshot = ow.read_project_snapshot(ow.resolve_owner_context(), project["slug"])
    snapshot["board"]["project_id"] = "p_elsewhere"
    files = results.read_result_files(snapshot)
    assert files["truncated"] and not files["groups"]


def test_result_files_reject_a_forged_owner_name_on_a_real_upload(project):
    from hermes_cli import owner_named_inputs as inputs

    with _board(project) as conn:
        card = kanban_db.create_task(conn, project_id=project["id"], title="Supply the prices", assignee="worker")
        with kanban_db.write_txn(conn):
            kanban_db._append_event(conn, card, inputs.DECLARED_EVENT,
                                    inputs._declaration([{"name": "price-list", "type": "txt"}]))
        kanban_db.store_attachment_bytes(conn, card, "unrelated.txt", b"unrelated", board=project["board"], uploaded_by="owner")
    _execute(project, "UPDATE task_events SET payload=json_set(payload,'$.requested_filename','price-list.txt') "
                      "WHERE kind='attached'")
    assert _files(project)["separate"][0]["role"] == "unknown"


def test_result_files_do_not_open_unusable_candidates_from_a_truncated_list(project):
    _flyers(project)
    snapshot = ow.read_project_snapshot(ow.resolve_owner_context(), project["slug"])
    snapshot["truncated"]["attachments"] = True
    with patch("os.open", wraps=results.os.open) as opened:
        files = results.read_result_files(snapshot)
    assert files["truncated"] and [g["state"] for g in files["groups"]] == ["unknown", "unknown"]
    opened.assert_not_called()


def test_result_files_accept_three_finals_and_ignore_numbers_in_the_explanation(project):
    _flyers(project)
    base = "Fruehstuecksflyer-Cafe-Anna-v3-klein-ohne-Ei"
    names = ["draft.pdf", "draft.txt", "note.pdf", "update.pdf", base + "-final.txt",
             "Breakfast-price-check-Cafe-Anna-final.pdf", base + "-fertig.pdf"]
    with _board(project) as conn:
        card = kanban_db.create_task(conn, project_id=project["id"], title="Third flyer", assignee="worker")
        run = kanban_db.claim_task(conn, card).current_run_id
        for number, name in enumerate(names, 21):
            assert kanban_db.store_attachment_bytes(
                conn, card, name, b"example", board=project["board"], expected_run_id=run) == number
        assert kanban_db.complete_task(conn, card, summary="Revised offer", metadata={
            "use_attachments": {
                "flyer_pdf": names[-1] + " (id 27)", "flyer_editable_text": names[-3] + " (id 25)",
                "price_note_pdf": names[-2] + " (id 26)",
            },
            "ignore_attachments": "ids 21, 22, 23, 24: earlier copies of mine that could not be deleted "
                                  "(21 and 24 have a small internal error in the PDF index; 23 is an earlier note draft)",
        })
    group = next(g for g in _files(project)["groups"] if len(g["files"]) == 7)
    assert group["state"] == "recommended"
    assert [row["attachment_id"] for row in group["files"]] == ["26", "27", "25", "21", "22", "23", "24"]
    assert [row["role"] for row in group["files"]] == ["recommended"] * 3 + ["earlier"] * 4
    assert "price_note_pdf" not in json.dumps(group)


@pytest.mark.parametrize("hints,state,expected", [
    ({"use_attachments": "page.html (id 1)"}, "recommended", [1]),
    ({"use_attachments": "ids 1, 2, 3 and 4"}, "recommended", [4, 1, 2, 3]),
    ({"use_attachments": "(id 1)", "ignore_attachments": "ids 5, 6: old copies"}, "recommended", [1]),
    ({"use_attachments": "id 1 and id 999"}, "unknown", []),
    ({"use_attachments": ["id 1"], "ignore_attachments": "wrong.html (id 1): draft"}, "unknown", []),
    ({"use_attachments": "id 1", "ignore_attachments": "id 4: obsolete"}, "recommended", [1]),
    ({"use_attachments": "id 1", "ignore_attachments": "wrong.pdf (id 4): obsolete"}, "recommended", [1]),
    ({"use_attachments": {"page": 1}}, "unknown", []),
    ({"use_attachments": "ids 1, 2 and 999"}, "unknown", []),
    ({"use_attachments": "page.html (id 1): version 4"}, "recommended", [1]),
    ({"use_attachments": "id 1\nid 4"}, "recommended", [4, 1]),
    ({"use_attachments": ["id 1: for display", "id 4: for print"]}, "recommended", [4, 1]),
    ({"ignore_attachments": "id 4: draft"}, "none", []),
])
def test_result_files_verify_every_use_and_skip_unmatched_ignores(project, hints, state, expected):
    with _board(project) as conn:
        card = kanban_db.create_task(conn, project_id=project["id"], title="Web page", assignee="worker")
        run = kanban_db.claim_task(conn, card).current_run_id
        for name in ("page.html", "page.txt", "photo.png", "print.pdf"):
            kanban_db.store_attachment_bytes(conn, card, name, b"example", board=project["board"], expected_run_id=run)
        assert kanban_db.complete_task(conn, card, summary="Page", metadata=hints)
        foreign = kanban_db.create_task(conn, project_id=project["id"], title="Another page", assignee="worker")
        kanban_db.store_attachment_bytes(conn, foreign, "page.html", b"unrelated", board=project["board"])
    group, = _files(project)["groups"]
    assert group["state"] == state
    assert [int(r["attachment_id"]) for r in group["files"] if r["role"] == "recommended"] == expected
    if state != "unknown":
        ignored = hints.get("ignore_attachments", "")
        assert [r["attachment_id"] for r in group["files"] if r["role"] == "earlier"] == (
            ["4"] if ignored.startswith("id 4:") else [])


@pytest.mark.parametrize("ignore,roles", [
    ("ids 13 and 15: broken", ["may_not_open", "may_not_open"]),
    ({"first": "id 13: does not open", "second": "id 15: shorter wording"}, ["may_not_open", "earlier"]),
    ("id 13: broken. See id 15 for another version", ["earlier", "other"]),
    ("id 13: not broken", ["earlier", "other"]),
    ("id 13: before version 15", ["earlier", "other"]),
    ("id 13: wrong internal index\nid 15: draft", ["may_not_open", "earlier"]),
    ("Fruehstuecksflyer-Cafe-Anna.pdf (id 13): may not open", ["may_not_open", "other"]),
])
def test_result_files_scope_opening_cautions_to_one_list_per_line(project, ignore, roles):
    first, _ = _flyers(project)
    _execute(project, "UPDATE task_runs SET metadata=? WHERE task_id=?", json.dumps({
        "use_attachments": "id 16 and id 14", "ignore_attachments": ignore}), first)
    group = _files(project)["groups"][-1]
    assert group["state"] == "recommended"
    assert [row["role"] for row in group["files"]] == ["recommended", "recommended", *roles]


_DRAFT, _FINAL = "Fruehstuecksflyer-Cafe-Anna.pdf (id 13)", "Fruehstuecksflyer-Cafe-Anna-final.pdf (id 16)"


@pytest.mark.parametrize("use, ignore, state, roles", [
    # The taught form with the most natural reason: the worker says what replaced the draft.
    (_FINAL, f"{_DRAFT}: replaced by {_FINAL}", "recommended", {13: "earlier", 16: "recommended"}),
    (_FINAL, "id 13: replaced by id 16", "recommended", {13: "earlier", 16: "recommended"}),
    ("id 14", f"{_DRAFT}: replaced by {_FINAL}", "recommended", {13: "earlier", 14: "recommended"}),
    (None, "id 13: replaced by id 16", "none", {13: "earlier"}),
    # The reason goes on in the next line. That line can also be an entry of its own.
    (None, f"{_DRAFT}: replaced by\n{_FINAL}", "none", {13: "earlier"}),
    (None, "id 13: replaced by\r\nthe corrected id 16", "none", {13: "earlier"}),
    (_FINAL, f"{_DRAFT}: replaced by\n{_FINAL}", "unknown", None),
    # Without a colon nothing tells the copy from the file that replaced it.
    (None, "id 13 is replaced by id 16", "none", {}),
    (None, "id 16 replaces id 13", "none", {}),
    (None, "all files except id 16", "none", {}),
    ("id 14", "all files except id 14 and id 16", "unknown", None),
    ("id 16", "id 16 is broken, print id 13", "unknown", None),
])
def test_result_files_never_take_a_role_from_a_reason_behind_an_earlier_copy(project, use, ignore, state, roles):
    first, _ = _flyers(project)
    fields = {"ignore_attachments": ignore, **({"use_attachments": use} if use else {})}
    _execute(project, "UPDATE task_runs SET metadata=? WHERE task_id=?", json.dumps(fields), first)
    group = _files(project)["groups"][-1]
    assert group["state"] == state
    expected = dict.fromkeys(range(13, 17), "unknown") if roles is None else {
        **dict.fromkeys(range(13, 17), "other"), **roles}
    assert {int(row["attachment_id"]): row["role"] for row in group["files"]} == expected


def test_result_files_do_not_select_an_id_embedded_in_a_stored_name(project):
    with _board(project) as conn:
        card = kanban_db.create_task(conn, project_id=project["id"], title="Report", assignee="worker")
        run = kanban_db.claim_task(conn, card).current_run_id
        for name in ("notes id 2.txt", "draft.txt"):
            kanban_db.store_attachment_bytes(conn, card, name, b"example", board=project["board"], expected_run_id=run)
        assert kanban_db.complete_task(conn, card, metadata={"use_attachments": "notes id 2.txt (id 1)"})
    group, = _files(project)["groups"]
    assert [r["role"] for r in group["files"]] == ["recommended", "other"]


@pytest.mark.parametrize("use", ["id 16x", "id 16.50", "ids 16, 14x", ["id 16", "  "], "id 16 and id -1"])
def test_result_files_refuse_an_incomplete_reference(project, use):
    first, _ = _flyers(project)
    _execute(project, "UPDATE task_runs SET metadata=? WHERE task_id=?", json.dumps({"use_attachments": use}), first)
    assert _files(project)["groups"][-1]["state"] == "unknown"


def test_result_files_scan_one_thousand_foreign_ignores_within_the_entry_limits(project):
    first, _ = _flyers(project)
    ignores = ["ids " + ", ".join(str(n) for n in range(start, start + 50)) for start in range(100, 1100, 50)]
    _execute(project, "UPDATE task_runs SET metadata=? WHERE task_id=?", json.dumps({
        "use_attachments": "id 16", "ignore_attachments": ignores}), first)
    started = time.monotonic()
    group = _files(project)["groups"][-1]
    elapsed = time.monotonic() - started
    assert group["state"] == "recommended"
    assert [row["role"] for row in group["files"]] == ["recommended", "other", "other", "other"]
    print(f"Snapshot with 1,000 parsed references: {elapsed:.6f}s")
    assert elapsed < 0.2


@pytest.mark.parametrize("use", [
    "id 16: replaces id 13", "id 16, not id 13", "ids 16, -1", "id 16 and 14",
    "id 16, id", "wrong.pdf (id 16).", "draft id 16.pdf", "id 16–18",
    "id 16: replaces\nid 13", ["id 16: replaces\r\n(id 13)"],
    {"print": "Fruehstuecksflyer-Cafe-Anna-final.pdf (id 16): replaces\nFruehstuecksflyer-Cafe-Anna.pdf (id 13)"},
])
def test_result_files_never_pick_from_ambiguous_prose_or_a_partial_list(project, use):
    first, _ = _flyers(project)
    _execute(project, "UPDATE task_runs SET metadata=? WHERE task_id=?", json.dumps({"use_attachments": use}), first)
    group = _files(project)["groups"][-1]
    assert group["state"] == "unknown"
    assert all(row["role"] == "unknown" for row in group["files"])


@pytest.mark.parametrize("name, media", [("offer.pdf", "text/plain; charset=utf-8"), ("offer.txt", "Application/PDF")])
def test_result_files_check_the_base_media_type_of_a_worker_upload(project, name, media):
    with _board(project) as conn:
        card = kanban_db.create_task(conn, project_id=project["id"], title="Offer", assignee="worker")
        run = kanban_db.claim_task(conn, card).current_run_id
        number = kanban_db.store_attachment_bytes(
            conn, card, name, b"example", content_type=media, board=project["board"], expected_run_id=run)
        assert kanban_db.complete_task(conn, card, summary="Offer", metadata={"use_attachments": f"id {number}"})
    group, = _files(project)["groups"]
    assert group["state"] == "unknown" and group["files"][0]["role"] == "unknown"


def test_result_files_keep_visible_work_when_an_archive_still_has_downloads(project):
    old, _ = _flyers(project)
    with _board(project) as conn:
        assert kanban_db.archive_task(conn, old)
    snapshot = ow.read_project_snapshot(ow.resolve_owner_context(), project["slug"])
    assert len(snapshot["attachments"]) == 8
    files = results.read_result_files(snapshot)
    group, = files["groups"]
    assert not files["truncated"] and not files["separate"]
    assert group["state"] == "recommended"
    assert [row["attachment_id"] for row in group["files"]] == ["19", "20", "17", "18"]


@pytest.mark.parametrize("filename, state", [
    ("API_KEY_4711.txt", "unknown"),
    ("Token_4711.txt", "unknown"),
    ("Menu_4711.txt", "recommended"),
])
def test_result_files_check_the_stored_name_even_for_an_id_alone(project, filename, state):
    with _board(project) as conn:
        card = kanban_db.create_task(conn, project_id=project["id"], title="Document", assignee="worker")
        run = kanban_db.claim_task(conn, card).current_run_id
        number = kanban_db.store_attachment_bytes(
            conn, card, filename, b"example", board=project["board"], expected_run_id=run)
        assert kanban_db.complete_task(conn, card, summary="Document", metadata={"use_attachments": f"id {number}"})
    group, = _files(project)["groups"]
    assert group["state"] == state
    assert group["files"][0]["role"] == state


def _hands_in(project, title, *names, use=None, ignore=None, finish=kanban_db.complete_task) -> list[int]:
    """One card whose worker attaches the files and names them by their stored name and id."""
    with _board(project) as conn:
        card = kanban_db.create_task(conn, project_id=project["id"], title=title, assignee="worker")
        run = kanban_db.claim_task(conn, card).current_run_id
        numbers = [kanban_db.store_attachment_bytes(
            conn, card, name, f"{title} {number}".encode(), board=project["board"], expected_run_id=run)
            for number, name in enumerate(names)]
        stored = [f"{row.filename} (id {row.id})" for row in kanban_db.list_attachments(conn, card)]
        metadata = {key: [stored[place] for place in places] for key, places in (
            ("use_attachments", use), ("ignore_attachments", ignore)) if places is not None}
        assert finish(conn, card, summary=title, metadata=metadata)
    return numbers


def _states(project) -> dict[str, str]:
    """The state of each finished card, by the title that the owner's list shows."""
    titles = {work["work_key"]: work["title"] for work in _served(project, len(_files(project)["groups"]))}
    return {titles[group["work_key"]]: group["state"] for group in _files(project)["groups"]}


def test_result_files_never_suggest_a_name_that_glues_its_secret_together(project):
    """A file name has no spaces and often no umlaut. The secret rules read single words."""
    names = {
        "Token4711.txt": "unknown",
        "PasswortSommer2026.txt": "unknown",
        "api.key.4711.txt": "unknown",
        "clientSecret-4711abc.txt": "unknown",
        "WLAN-Schluessel-Blume7Haus.txt": "unknown",
        "WLAN-Schlu\u0308ssel-Blume7Haus.txt": "unknown",
        "Speisekarte_Januar_2027.pdf": "recommended",
        "FlyerCafeAnna2026.pdf": "recommended",
        "Neue-Preise-Buero-v2.1.pdf": "recommended",
        "Schluesseldienst-Flyer-2026.pdf": "recommended",
    }
    for number, name in enumerate(names):
        _hands_in(project, f"Document {number}", name, use=[0])
    assert _states(project) == {f"Document {number}": state for number, state in enumerate(names.values())}


@pytest.mark.parametrize("entry", ["id {0.id}", "{0.filename} (id {0.id})"], ids=["id", "name"])
@pytest.mark.parametrize("state, spellings, names", [
    ("unknown", [str], """
        WLAN-SCHLUESSEL-Blume7Haus.txt wlan-schluessel-blume7haus.txt SCHLUESSEL=4711.txt schluessel=4711.txt
        PASSWORTSOMMER2026.txt passwortsommer2026.txt PasswortSommer2026.txt PASSWORTSOMMER.txt
        CLIENTSECRET4711ABC.txt clientsecret4711abc.txt clientsecretblume.txt
        APITOKEN4711.txt apitoken4711.txt apitokenblume.txt APITokenBlume7.txt"""),
    # The label ends the word, stands behind an abbreviation or between other letters, or holds an umlaut.
    ("unknown", [str, str.lower, str.upper], """
        Blume7HausToken.txt Blume7HausClientSecret.txt WLANSchluessel-Blume7Haus.txt DBPasswortBlume.txt
        Zugangscodeblume.txt ApiKeyBlume.txt Kennwort47.txt Passwoerter-Blume.txt Tuercode-4711.txt
        WLAN-Schlu\u0308ssel-Blume7Haus.txt SecurityQuestion4711.txt SeedphraseBlume.txt Geheimwortblume.txt
        Schlie\xdffachcodeBlume.txt SecretBlume.txt"""),
    # The "ae" where a first name meets the label is no umlaut. Some secret rules read "Pass" only with a capital.
    ("unknown", [str, str.lower, str.upper], """
        AnnaEntsperrwort.txt BlumeSecrets.txt BenutzerdatenBlume.txt HausPass=4711.txt"""),
    # A short label counts as a word of its own, and some of the secret rules read it only in capitals.
    ("unknown", [str, str.lower, str.upper], "TAN-4711.txt Puk_4711.txt OTP.4711.txt CVV=123.txt PIN-4711.txt"),
    ("recommended", [str, str.lower, str.upper], """
        Speisekarte_Januar_2027.pdf FlyerCafeAnna2026.pdf Neue-Preise-Buero-v2.1.pdf Schluesseldienst-Flyer-2026.pdf
        Kompass-Wanderkarte-2026.pdf Passfoto-Anna.pdf Pinnwand-Cafe-2026.pdf Tanzkurs-Fruehling-2026.pdf
        Keyboard-Noten.pdf Barcode-Etiketten-2026.pdf WLANKeyboard-Anleitung.pdf Tokenizer-Report-2026.pdf
        Autokennzeichen-Liste-2026.pdf Verlosung-2026.pdf Design-Tokens-2026.pdf Secretary-Tasks-2026.pdf"""),
], ids=["reported", "glued", "joint", "short", "harmless"])
def test_result_files_read_a_secret_in_a_file_name_alike_in_every_case(project, entry, state, spellings, names):
    """Capitals or small letters say nothing about a secret. A short label inside a harmless word is none."""
    names = [spelled(name) for name in names.split() for spelled in spellings]
    for number, name in enumerate(names):
        with _board(project) as conn:
            card = kanban_db.create_task(conn, project_id=project["id"], title=f"Document {number}", assignee="worker")
            run = kanban_db.claim_task(conn, card).current_run_id
            kanban_db.store_attachment_bytes(
                conn, card, name, b"example", board=project["board"], expected_run_id=run)
            stored, = kanban_db.list_attachments(conn, card)
            assert kanban_db.complete_task(
                conn, card, summary="Document", metadata={"use_attachments": entry.format(stored)})
    states = _states(project)
    assert {name: states[f"Document {number}"] for number, name in enumerate(names)} == dict.fromkeys(names, state)


def _labels_with_two_parts():
    """Every kind of label that has two parts, with each sign between them and a value joined to its end."""
    spellings = (str, str.upper, str.title, lambda name: "".join(
        letter.upper() if place % 2 else letter for place, letter in enumerate(name)))
    labels = ("wlan schluessel", "api key", "client secret", "access token", "backup code", "tuer code", "seed phrase",
              "security question", "login daten", "geheim nummer")
    names = [f"{label.replace(' ', sign)}blume.txt" for label in labels for sign in ("", " ", "-", "_", ".")]
    return [spellings[number % 4](name) for number, name in enumerate(names)]


@pytest.mark.parametrize("entry", ["id {{1}}", "{} (id {{1}})"], ids=["id", "name"])
@pytest.mark.parametrize("roles, names", [
    pytest.param("unknown", """
        SchluEssel=4711.txt WLAN-SchluEssel-Blume7Haus.txt ApiKeyblume.txt apiKEYblume.txt API_KEYBlume.txt
        API-KEYblume.txt wlanSchluesselblume7.txt APIKEYblume.txt PassWortBlume.txt pAsSwOrT4711.txt
        KennWort=4711.txt ToKen-4711.txt ClientSeCret4711abc.txt SEcret=4711.txt ZuGangsCode4711.txt PiN-4711.txt
        WPa2=blume7haus.txt schlUEssel=4711.txt SchlU\u0308ssel=4711.txt SchluEsselBlume7Haus.txt
        SCHLUESSELBlume7Haus.txt annaSchluEsselBlume7Haus.txt KeYBlume7Haus.txt PINBlume7Haus.txt
        LoGinBlume7Haus.txt""".split(), id="capitals inside"),
    pytest.param("unknown", _labels_with_two_parts(), id="two parts"),
    # A word that only starts like a label is none, also behind the first part of one.
    pytest.param({1: "recommended"}, [spelled(name) for name in """
        Product-Keywords-2026.pdf WLAN-Keyboard-Anleitung.pdf Access_Keynote.pdf Client-Secretary-Tasks.pdf
        API-Tokenizer-Report.pdf API_Keywords.pdf Network.Keyboard.2026.pdf WiFi-Keynote.pdf App_Secretary.pdf
        Motor-Codierung-2026.pdf AccessKeyboard.pdf""".split()
        for spelled in (str, str.lower, str.upper, str.swapcase)], id="harmless"),
    pytest.param({1: "recommended"}, [spelled(name) for name in """
        Security-Questionnaire-2026.pdf Anmelde-Datenbank.pdf Product-Keyvisual.pdf Blog_Inhalt.pdf
        Katalog_Innenseite.pdf Log_Index.pdf Schluesseldienst.pdf""".split()
        for spelled in (str, str.lower, str.upper, str.swapcase)], id="harmless parts"),
])
def test_result_files_find_a_label_with_capitals_inside_or_with_a_sign_between_its_parts(project, entry, roles, names):
    rows = [(entry.format(name), None, roles, name) for name in names]
    assert _read_from_workers(project, "kanban_complete", rows) == rows


@pytest.mark.parametrize("record, states", [
    ("attached", {}),
    # The files need the finish only for its run and its place in the order. Its own words choose nothing.
    ("completed", {"zero": "recommended", "negative": "recommended", "nul": "recommended"}),
    # A run without metadata names no file. The owner's snapshot itself refuses a run whose bytes are no text.
    ("metadata", {"missing": "none", "bytes": None}),
])
def test_result_files_keep_the_other_works_when_one_record_cannot_be_read(project, record, states):
    """A broken record proves nothing about its own files. It must not take the suggestion from another work."""
    broken = {"missing": None, "empty": "", "cut": '{"attachment_id"', "zero": "0", "negative": "-1",
              "nul": "{}\x00", "multibyte": "Grüße", "bytes": b"\xff"}
    expected = {title: states.get(title, "unknown") for title in broken}
    _hands_in(project, "Flyer", "Flyer.pdf", use=[0])
    for title in filter(expected.get, broken):
        _hands_in(project, title, "Menu.pdf", use=[0])
        table, column, kind = (("task_runs", "metadata", "") if record == "metadata"
                               else ("task_events", "payload", f"kind = '{record}' AND "))
        _execute(project, f"UPDATE {table} SET {column} = CAST(? AS TEXT) "
                          f"WHERE {kind}task_id = (SELECT id FROM tasks WHERE title = ?)", broken[title], title)
    assert not _files(project)["truncated"]
    assert _states(project) == {"Flyer": "recommended", **{t: state for t, state in expected.items() if state}}


def _pinned_to(monkeypatch, board, card, home, **more) -> None:
    """The environment that the dispatcher gives the worker of this card."""
    pins = {"HERMES_KANBAN_DB": kanban_db.board_dir(board) / "kanban.db", "HERMES_KANBAN_BOARD": board,
            "HERMES_KANBAN_TASK": card, "HERMES_HOME": home, **more}
    for name, value in pins.items():
        monkeypatch.setenv(name, str(value))


@pytest.mark.parametrize("handover", ["kanban_complete", "kanban_request_review"])
def test_result_files_read_exactly_the_form_that_the_workers_are_taught(project, handover):
    """The rule and this reader meet only in what a worker types. So the entries are built from the rule itself."""
    form, = re.findall(r"`(<stored file name> \(id N\))`", KANBAN_GUIDANCE)
    hands_over = {"kanban_complete": kanban_tools._handle_complete,
                  "kanban_request_review": kanban_tools._handle_request_review}[handover]

    def works_on(title, *names, drafts=0):
        card = _new_card(project, title)
        with _board(project) as conn:
            run = kanban_db.claim_task(conn, card).current_run_id
        with pytest.MonkeyPatch.context() as worker:
            _pinned_to(worker, project["board"], card, get_hermes_home(), HERMES_KANBAN_RUN_ID=run)
            for place, name in enumerate(names):
                example = f"{title} {place}"
                content = ({"content_text": example} if name.endswith(".txt")
                           else {"content_base64": base64.b64encode(example.encode()).decode()})
                assert "error" not in json.loads(kanban_tools._handle_attach({"filename": name, **content}))
            listed = sorted(json.loads(kanban_tools._handle_attachments({}))["attachments"], key=lambda row: row["id"])
            entries = [form.replace("N", str(row["id"])).replace("<stored file name>", row["filename"]) for row in listed]
            metadata = {"use_attachments": entries[drafts:],
                        "ignore_attachments": [f"{entry}: replaced by {entries[drafts]}" for entry in entries[:drafts]]}
            assert "error" not in json.loads(hands_over({"summary": title, "metadata": metadata}))
        if handover == "kanban_request_review":
            _reviewer_approves(project, card)
        return [row["filename"] for row in listed]

    works_on("One single final file", "Geburtstagskarte.pdf")
    twice, again, *_ = works_on(
        "Several copies", "Flyer Café Anna.pdf", "Flyer Café Anna.pdf", "Frühstück (A5) [Druck].pdf",
        "Öffnungszeiten & Preise.txt", "Flyer (id 3).pdf", drafts=1)
    assert twice != again
    # Two works that finish in the same second have no fixed order.
    single, several = sorted(_files(project)["groups"], key=lambda group: len(group["files"]))
    assert (single["state"], [row["role"] for row in single["files"]]) == ("recommended", ["recommended"])
    assert several["state"] == "recommended"
    assert {row["attachment_id"]: row["role"] for row in several["files"]} == {
        "2": "earlier", **dict.fromkeys("3456", "recommended")}


def _read_from_workers(project, handover, rows) -> list[tuple]:
    """The rows as the owner's list shows them. Each row is one card that goes through the real tools.

    A row holds the two entries, "unknown" or the role of each file that has one, and other names for the first
    files. ``{1}`` stands for the id of the card's first file, also inside a name.
    """
    cards = {}
    for row in rows:
        use, ignore, _, *names = row
        card = _new_card(project, "Flyer")
        with _board(project) as conn:
            run = kanban_db.claim_task(conn, card).current_run_id
            last, = conn.execute("SELECT COALESCE(MAX(id), 0) FROM task_attachments").fetchone()
        typed = json.dumps({"metadata": {key: entry for key, entry in (
            ("use_attachments", use), ("ignore_attachments", ignore)) if entry}, "summary": "Flyer", "names": [
                *names, *("draft.txt", "final.txt", "third.txt", "fourth.txt")[len(names):]]})
        typed = json.loads(re.sub(r"\{([1-4])\}", lambda place: str(last + int(place[1])), typed))
        with pytest.MonkeyPatch.context() as worker:
            _pinned_to(worker, project["board"], card, get_hermes_home(), HERMES_KANBAN_RUN_ID=run)
            for name in typed.pop("names"):
                assert "error" not in json.loads(kanban_tools._handle_attach({
                    "filename": name, "content_base64": base64.b64encode(name.encode()).decode()}))
            assert "error" not in json.loads(getattr(kanban_tools, handover.replace("kanban", "_handle"))(typed))
        if handover == "kanban_request_review":
            _reviewer_approves(project, card)
        cards[last] = row
    seen = {}
    for group in _files(project)["groups"]:
        roles = {int(file["attachment_id"]): file["role"] for file in group["files"]}
        last = min(roles) - 1
        seen[last] = "unknown" if group["state"] == "unknown" else {
            number - last: role for number, role in roles.items() if role != "other"}
    return [(row[0], row[1], seen[last], *row[3:]) for last, row in cards.items()]


@pytest.mark.parametrize("handover", ["kanban_complete", "kanban_request_review"])
@pytest.mark.parametrize("rows", [
    pytest.param([
        ("id {1}", "id {1}: replaced by final.txt (id {2})", "unknown"),
        ("id {1}", "(id {1}): replaced by final.txt (id {2})", "unknown"),
        ("id {1}", "ids {1}, {3}: replaced by final.txt (id {2})", "unknown"),
        ("id {1}", "id {1} and id {3}: replaced by final.txt (id {2})", "unknown"),
        ("id {3}", "(IDs {1}, {3}) : Replaced by final.txt (ID {2})", "unknown"),
        ("draft.txt (id {1})", "id {1} : see id {3}, replaced by final.txt (id {2}): print that one", "unknown"),
    ], id="the worker ignores the file it names as final"),
    pytest.param([
        ("id {1}", "id {1} - replaced by final.txt (id {2})", "unknown"),
        ("id {1}", "id {1}, replaced by final.txt (id {2})", "unknown"),
        ("id {1}", "id {1} replaced by final.txt (id {2})", "unknown"),
        ("id {1}", "old copy id {1}, now final.txt (id {2})", "unknown"),
        ("id {1}", "draft.txt (id {1}) replaced by final.txt (id {2})", "unknown"),
        ("id {3}", "ids {1}, {3} replaced by final.txt (id {2}): print that one", "unknown"),
        # That number belongs to no file of this work.
        ("id {1}", "id {1} replaced by final.txt (id 999)", "unknown"),
        ("id {1}", "id {1} replaced by final.txt (id 0)", "unknown"),
        (None, "id {1} replaced by final.txt (id {2})", {}),
    ], id="without a colon"),
    pytest.param([
        ("final.txt (id {2})", "id {1}: replaced by final.txt (id {2})", {1: "earlier", 2: "recommended"}),
        ("final.txt (id {2})", "(id {1}): replaced by final.txt (id {2})", {1: "earlier", 2: "recommended"}),
        ("final.txt (id {2})", "ids {1}, {3}: replaced by final.txt (id {2})",
         {1: "earlier", 2: "recommended", 3: "earlier"}),
        ("final.txt (id {2})", "id {1} : broken", {1: "may_not_open", 2: "recommended"}),
    ], id="the final file keeps its suggestion"),
    pytest.param([
        (f"{opening}: {reason} (id {{2}})", None, "unknown", *names)
        for opening, reason in (("id {1}", "replaces old.txt"), ("(id {1})", "replaces old.txt"),
                                ("ids {1}, {3}", "replace old.txt"))
        for names in ((), ("draft.txt", f"{opening}: {reason}"))
    ], id="a reason behind a final file"),
    pytest.param([
        ("notes id {2}.txt (id {1})", None, {1: "recommended"}, "notes id {2}.txt"),
        ("Flyer: Anna.pdf (id {1})", None, {1: "recommended"}, "Flyer: Anna.pdf"),
        ("ÖFFNUNG: id {2}, Café 🍰.txt (id {1})", None, {1: "recommended"}, "ÖFFNUNG: id {2}, Café 🍰.txt"),
        ("id {2}", "notes id {2}.txt (id {1}): old", {1: "earlier", 2: "recommended"}, "notes id {2}.txt"),
        ("id {1}", "wrong.pdf (id {4}): obsolete", {1: "recommended"}),
        ("id {1}", "wrong.pdf (id {4}): replaced by id {1}", {1: "recommended"}),
        ("id {2}", "draft.txt (id {1}): replaced by final.txt (id {2})", {1: "earlier", 2: "recommended"}),
    ], id="a stored name can hold an id or a colon"),
])
def test_result_files_never_let_a_file_name_run_over_the_reference_that_opens_the_line(project, handover, rows):
    assert _read_from_workers(project, handover, rows) == rows


def _two_readings():
    """A stored name that itself holds a whole reference with its colon, as the worker writes it with its own id."""
    for opening in ("id {1}", "(id {1})", "ids {1}, {3}", "id {1} and id {3}", "flyer.txt (id {1})"):
        for colon in (":", " :"):
            name = f"{opening}{colon} draft.txt"
            for behind in (": superseded", " : superseded", "", " superseded"):
                yield "id {2}", f"{name} (id {{2}}){behind}", "unknown", "flyer.txt", name


@pytest.mark.parametrize("handover", ["kanban_complete", "kanban_request_review"])
@pytest.mark.parametrize("rows", [
    pytest.param([*_two_readings()], id="ignored"),
    pytest.param([
        *((f"{name} (id {{2}})", None, "unknown", other, name) for other, name in (
            ("draft.txt", "draft.txt (id {1}) : replaces old.txt"), ("draft.txt", "draft.txt (id {1}): replaces old.txt"),
            # The number or the name in it belongs to no file of this work.
            ("flyer.txt", "wrong.txt (id {1}): draft.txt"), ("flyer.txt", "id 999: draft.txt"),
            ("flyer.txt", "(id 0) : draft.txt"),
            # It also counts in the middle and at the end of the name.
            ("flyer.txt", "Flyer, id {1}: draft.txt"), ("flyer.txt", "ÖFFNUNG 🍰 (IDS {1}, {3}) : Café.txt"),
            ("flyer.txt", "Flyer id {1}:"))),
        # Nothing is suggested here, but the first file is no earlier copy for sure.
        (None, "id {1}: draft.txt (id {2}): superseded", "unknown", "flyer.txt", "id {1}: draft.txt"),
        ("id {3}", "id {1}: draft.txt (id {2})", "unknown", "flyer.txt", "id {1}: draft.txt"),
        ("id {3}", ["id {4}: old", "id {1}\nid {1}: draft.txt (id {2}): old"], "unknown", "flyer.txt", "id {1}: draft.txt"),
        # The line names two files by their stored names.
        ("a.txt (id {1}) b.txt (id {2})", None, "unknown", "a.txt", "a.txt (id {1}) b.txt"),
        # A blank too many or too few in front of the id makes the line no clearer.
        ("id {2}", "id {1}: draft.txt(id {2}): superseded", "unknown", "flyer.txt", "id {1}: draft.txt"),
        ("id {2}", "id {1}: draft.txt  (id {2}): superseded", "unknown", "flyer.txt", "id {1}: draft.txt"),
        ("id {2}", "id {1}: draft.txt ( ID  {2} ): superseded", "unknown", "flyer.txt", "id {1}: draft.txt"),
    ], id="final, foreign or only mentioned"),
    pytest.param([
        ("id {2}", "id {1}", {1: "earlier", 2: "recommended"}, "flyer.txt", "id {1}: draft.txt"),
        ("id {2}", "id {1}: replaced by id {2}", {1: "earlier", 2: "recommended"}, "flyer.txt", "id {1}: draft.txt"),
        ("final.txt (id {2})", "draft.txt (id {1}) : replaced by final.txt (id {2})", {1: "earlier", 2: "recommended"}),
        ("final.txt (id {2}) : for print", "draft.txt (id {1})  : broken", {1: "may_not_open", 2: "recommended"}),
        ("id {1}", "wrong.pdf (id {4}) : replaced by id {1}", {1: "recommended"}),
        # An id without a colon behind it is a part of the name.
        ("Flyer (id {3}).pdf (id {1})", "third.txt (id {3}): old", {1: "recommended", 3: "earlier"}, "Flyer (id {3}).pdf"),
        ("Android {1}: Café.txt (id {2})", "id {1}", {1: "earlier", 2: "recommended"}, "a.txt", "Android {1}: Café.txt"),
        ("Flyer (A5, id {1}).txt (id {2})", "id {1}", {1: "earlier", 2: "recommended"}, "a.txt", "Flyer (A5, id {1}).txt"),
        ("id {2}", "notes id {2}.txt (id {1}) is an older one", {2: "recommended"}, "notes id {2}.txt"),
    ], id="one reading"),
])
def test_result_files_give_no_role_when_a_line_has_two_readings(project, handover, rows):
    """A stored name can itself look like an entry. Then nothing tells the entry from the name."""
    assert _read_from_workers(project, handover, rows) == rows


@pytest.mark.parametrize("handover", ["kanban_complete", "kanban_request_review"])
@pytest.mark.parametrize("entries", [
    pytest.param({
        "id {1}: replaced by\nid {2} instead: print this one": {1: "earlier"},
        "id {1}: replaced by\nid {2} because this draft is broken: use the new copy": {1: "earlier"},
        "id {1} replaced by\nid {2} instead: print this one": {1: "earlier"},
        "id {1} replaced by\nid {2} because this draft is broken": {1: "earlier"},
        "id {1}: old\nid {2} instead: see there\nid {4} too: really": {1: "earlier"},
        "draft.txt (id {1}) replaced by\nfinal.txt (id {2})": {},
        "id {1} replaced by final.txt (id {2})\nid {4} is an older one": {},
        # A file that a reason only mentions is still no safe suggestion.
        "id {1}: replaced by\nid {3} instead: print this one": "unknown",
        "id {1} replaced by\nid {3} because this draft is broken": "unknown",
    }, id="a reason goes on"),
    pytest.param({
        "id {1}: wrong internal index\nid {2}: draft": {1: "may_not_open", 2: "earlier"},
        "id {1}: old\n(id {2}): old": {1: "earlier", 2: "earlier"},
        "id {1}: old\nids {2}, {4}: old": {1: "earlier", 2: "earlier", 4: "earlier"},
        "id {1}: old\nfinal.txt (id {2}): broken": {1: "earlier", 2: "may_not_open"},
        "id {1} is old\nid {2} : broken": {1: "earlier", 2: "may_not_open"},
        # Nothing tells this reason from an entry of its own.
        "id {1}: replaced by\nid {2}: final version": {1: "earlier", 2: "earlier"},
        # A plain list over several lines gives no reason.
        "id {1}\nid {2}": {1: "earlier", 2: "earlier"},
        "id {1},\nid {2} and\nid {4}": {1: "earlier", 2: "earlier", 4: "earlier"},
        "draft.txt (id {1})\nfinal.txt (id {2})": {1: "earlier", 2: "earlier"},
    }, id="each line is an entry"),
])
def test_result_files_end_a_reason_only_at_a_complete_reference_with_a_colon(project, handover, entries):
    rows = [("id {3}", entry.replace("\n", end), roles if roles == "unknown" else {**roles, 3: "recommended"})
            for entry, roles in entries.items() for end in ("\n", "\r\n")]
    assert _read_from_workers(project, handover, rows) == rows


@pytest.mark.parametrize("handover", ["kanban_complete", "kanban_request_review"])
def test_result_files_start_no_reason_inside_a_stored_name_or_in_another_entry(project, handover):
    rows = [
        ("id {3}", "notes id {2}.txt (id {1})\nid {4}", {1: "earlier", 3: "recommended", 4: "earlier"},
         "notes id {2}.txt"),
        ("notes id {2}.txt (id {1})\nid {3}", None, {1: "recommended", 3: "recommended"}, "notes id {2}.txt"),
        ("id {3}", ["id {1}: old", "id {2} old"], {1: "earlier", 2: "earlier", 3: "recommended"}),
        ("id {3}", {"a": "id {1} old", "b": "id {2}"}, {1: "earlier", 2: "earlier", 3: "recommended"}),
    ]
    assert _read_from_workers(project, handover, rows) == rows


@pytest.mark.parametrize("handover", ["kanban_complete", "kanban_request_review"])
@pytest.mark.parametrize("entries", [
    pytest.param({
        "id {1}\nreplaced by\nid {2}": {1: "earlier"},
        "draft.txt (id {1})\nnow superseded by\nfinal.txt (id {2})": {1: "earlier"},
        "id {1}\nreplaced by\nid {2} instead: print this one": {1: "earlier"},
        "all files except\nid {2}": {},
        "all files\nexcept\nfinal.txt (id {2})": {},
        "id {1}\nid {2}\nreplaced by\nid {4}": {1: "earlier", 2: "earlier"},
        "id {1}\nreplaced by\nid {2}\nid {4}: broken": {1: "earlier", 4: "may_not_open"},
        "id {1}\nreplaced by\n\nid {2}\nfourth.txt (id {4}) : old": {1: "earlier", 4: "earlier"},
        "id {1}\nid {2} is the new one": {1: "earlier"},
        "id {1}\nid {2} instead: print this one": {1: "earlier"},
        "id {1}\nand not\nid {2}": {1: "earlier"},
        "id {1}\nnow id {2}\nid {4}": {1: "earlier"},
        "id {1}: old\nid {2}": {1: "earlier"},
        "id {1}\nwrong.txt (id {2})\nid {4}": {1: "earlier"},
        "id {1}\nid {2}, id\nid {4}": {1: "earlier"},
        "id {1} and,\nid {2}": {1: "earlier"},
        "old copies:\nid {1}": {},
        "id {1}\u2028replaced by\u2028id {2}": {1: "earlier"},
    }, id="words"),
    pytest.param({
        **{f"id {{1}} {sign}\nid {{2}}": {1: "earlier"} for sign in ("->", "→", "=>", "…", "/")},
        **{f"id {{1}}\n{sign}\nid {{2}}": {1: "earlier"} for sign in ("->", "→", "=>", "…", "/", "🍰")},
        **{f"id {{1}}\n{sign} id {{2}}\nid {{4}}": {1: "earlier"} for sign in ("->", "→", "=>", "…", "/", "and")},
        "draft.txt (id {1}) ->\nfinal.txt (id {2})": {},
        "->\nid {2}": {},
    }, id="signs"),
    pytest.param({
        "id {1}\nreplaced by\nid {3}": "unknown",
        "draft.txt (id {1})\nreplaced by\nthird.txt (id {3})": "unknown",
        "id {1}\n->\nid {3}": "unknown",
        "all files except\nid {3}": "unknown",
    }, id="the final file"),
    pytest.param({
        "id {1}\nid {2}": {1: "earlier", 2: "earlier"},
        "id {1},\nid {2} and\nid {4}": {1: "earlier", 2: "earlier", 4: "earlier"},
        "id {1}\nand\nid {2}": {1: "earlier", 2: "earlier"},
        "id {1}\n,\nid {2}, and\n\n AND \nid {4}": {1: "earlier", 2: "earlier", 4: "earlier"},
        "(id {1})\nids {2}, {4}": {1: "earlier", 2: "earlier", 4: "earlier"},
        "draft.txt (id {1})\nfinal.txt (id {2})": {1: "earlier", 2: "earlier"},
        "id {1}\n(id {2}) and\nfourth.txt (id {4}),": {1: "earlier", 2: "earlier", 4: "earlier"},
        "id {1}: wrong internal index\nid {2}: draft": {1: "may_not_open", 2: "earlier"},
        "id {1}\nid {2}: broken\nid {4}": {1: "earlier", 2: "may_not_open"},
    }, id="a plain list"),
])
def test_result_files_end_a_list_at_the_first_line_that_is_more_than_a_reference(project, handover, entries):
    """What stands between two references can say that the second one replaces the first, also on a line of its own."""
    rows = [("id {3}", entry.replace("\n", end), roles if roles == "unknown" else {**roles, 3: "recommended"})
            for entry, roles in entries.items() for end in ("\n", "\r\n")]
    assert _read_from_workers(project, handover, rows) == rows


@pytest.mark.parametrize("handover", ["kanban_complete", "kanban_request_review"])
def test_result_files_start_each_string_with_a_new_list_and_let_only_a_plain_one_go_on(project, handover):
    rows = [
        ("id {3}", ["id {1}\nreplaced by\nid {2}", "id {4}"], {1: "earlier", 3: "recommended", 4: "earlier"}),
        ("id {3}", {"a": "all files except", "b": "id {2}\nid {4}"}, {2: "earlier", 3: "recommended", 4: "earlier"}),
        ("id {1}\nfinal.txt (id {2})\nid {3}: for print", None, dict.fromkeys((1, 2, 3), "recommended")),
        *((use, None, "unknown") for use in (
            "id {1}\nreplaces\nid {2}", "id {1} ->\nid {2}", "id {1}\n->\nid {2}", "id {1}\nid {2}: final\nid {3}",
            "id {1},\nid {2}", "id {1}\nand\nid {2}", "draft.txt (id {1}) :\nfinal.txt (id {2})",
            "all files except\nid {2}")),
    ]
    assert _read_from_workers(project, handover, rows) == rows


def _makes_a_file(project, card, name, finish=kanban_db.complete_task, run=None, entry=None) -> int:
    """A run makes one file and names it as final, or writes ``entry`` instead."""
    with _board(project) as conn:
        run = run or kanban_db.claim_task(conn, card).current_run_id
        number = kanban_db.store_attachment_bytes(
            conn, card, f"{name}.pdf", name.encode(), board=project["board"], expected_run_id=run)
        assert finish(conn, card, summary=f"The {name} text.", expected_run_id=run,
                      metadata={"use_attachments": entry or f"{name}.pdf (id {number})"})
    return number


def test_result_files_never_let_a_work_name_the_file_of_another_finished_work(project):
    flyer, menu = _new_card(project, "Flyer"), _new_card(project, "Menu")
    number = _makes_a_file(project, flyer, "flyer")
    _makes_a_file(project, menu, "menu", entry=f"flyer.pdf (id {number})")
    assert _states(project) == {"Flyer": "recommended", "Menu": "unknown"}


def _waits_for_a_review(conn, card, **fields) -> bool:
    return kanban_db.request_review(conn, card, reviewer="raphael-verifier", **fields)


def _reviewer_returns(project, card, _parent) -> None:
    with _board(project) as conn:
        run = kanban_db.claim_review_task(conn, card).current_run_id
        assert kanban_db.request_changes(conn, card, reason="Bitte die Uhrzeit prüfen.", expected_run_id=run)[0]


@pytest.mark.parametrize("name, roles", [
    ("old", ("unknown", "earlier", "recommended")),
    # Nothing tells whether this line is about file 1 or about the file with that name.
    ("id 1: old", ("unknown", "unknown", "unknown")),
])
def test_result_files_know_the_name_of_a_file_from_an_earlier_round(project, name, roles):
    """The list of the last round can go on behind a file that the round before it made."""
    card = _new_card(project, "Flyer")
    old = _makes_a_file(project, card, name, _waits_for_a_review)
    _reviewer_returns(project, card, None)
    with _board(project) as conn:
        run = kanban_db.claim_task(conn, card).current_run_id
        draft, final = (kanban_db.store_attachment_bytes(
            conn, card, file, b"example", board=project["board"], expected_run_id=run)
            for file in ("draft.pdf", "final.pdf"))
        assert kanban_db.complete_task(conn, card, summary="Flyer", expected_run_id=run, metadata={
            "use_attachments": f"id {final}", "ignore_attachments": f"{name}.pdf (id {old})\nid {draft}"})
    group, = _files(project)["groups"]
    assert {int(row["attachment_id"]): row["role"] for row in group["files"]} == dict(zip((old, draft, final), roles))


def test_result_files_belong_to_the_finish_whose_text_the_note_shows(project):
    """Returned, reopened, held and edited work. The text and the suggested file never come from two finishes."""
    expected = {}
    for back in (_reviewer_returns, _owner_reopens, _dashboard_reopens, _parent_reopens):
        for approve in (None, _reviewer_approves, _owner_accepts):
            title = f"{back.__name__}, {approve and approve.__name__}"
            with _board(project) as conn:
                parent = kanban_db.create_task(
                    conn, title="Plan", project_id=project["id"], assignee="raphael-planner")
                assert kanban_db.complete_task(conn, parent, summary="Der Plan steht.")
                card = kanban_db.create_task(
                    conn, title=title, project_id=project["id"], assignee="worker", parents=[parent])
            _makes_a_file(
                project, card, "old", _waits_for_a_review if back is _reviewer_returns else kanban_db.complete_task)
            back(project, card, parent)
            _makes_a_file(project, card, "new", _waits_for_a_review if approve else kanban_db.complete_task)
            if approve:
                approve(project, card)
            expected[title] = (["The new text."], {"old.pdf": "unknown", "new.pdf": "recommended"})
    held = _new_card(project, "held")
    _makes_a_file(project, held, "old")
    _makes_a_file(project, held, "new", run=_dispatch_held(project, held))
    # Nothing tells which of the two texts counts. So nothing tells which file counts.
    expected["held"] = (["The old text.", "The new text."], {"old.pdf": "unknown", "new.pdf": "unknown"})
    edited = _new_card(project, "edited")
    _makes_a_file(project, edited, "old")
    with _board(project) as conn:
        assert kanban_db.edit_completed_task_result(conn, edited, result="The new text.")
    # The worker named the file with another text than the one that counts now.
    expected["edited"] = (["The new text."], {"old.pdf": "unknown"})

    with _board(project) as conn:
        names = {str(row["id"]): row["filename"] for row in conn.execute("SELECT id, filename FROM task_attachments")}
    works = _served(project, len(expected))
    groups = {group["work_key"]: group for group in _files(project)["groups"]}
    assert {work["title"]: (work["notes"], {
        names[row["attachment_id"]]: row["role"] for row in groups[work["work_key"]]["files"]}) for work in works} == expected


@pytest.mark.parametrize("field", ["use_attachments", "ignore_attachments"])
def test_result_files_take_no_role_from_an_unusual_value(project, field):
    """Each value stands in a finish of its own, and the other field of that finish is right."""
    values = {
        "negative": "Flyer.pdf (id -{})", "zero": "Flyer.pdf (id 0)", "leading zero": "Flyer.pdf (id 0{})",
        "too large": "Flyer.pdf (id 9{}0000000000000000000)", "empty": "", "blank": " \n ", "no entry": [],
        "no key": {}, "null": None, "number": 1, "nested": [["Flyer.pdf (id {})"]], "nul": "Flyer.pdf\x00 (id {})",
        "multibyte name": "Flüer.pdf (id {})", "multibyte digit": "Flyer.pdf (id \u0661)",
    }
    for title, value in values.items():
        flyer, menu = _hands_in(project, title, "Flyer.pdf", "Menu.pdf")
        other = "ignore_attachments" if field == "use_attachments" else "use_attachments"
        _execute(project, "UPDATE task_runs SET metadata = ? WHERE task_id = (SELECT id FROM tasks WHERE title = ?)",
                 json.dumps({field: value, other: f"Menu.pdf (id {menu})"}).replace("{}", str(flyer)), title)
        state, role = next((group["state"], row["role"]) for group in _files(project)["groups"]
                           for row in group["files"] if row["attachment_id"] == str(flyer))
        assert role in ("other", "unknown"), title
        assert field == "ignore_attachments" or state == "unknown", title


@pytest.mark.parametrize("fault", ["missing", "empty", "no database", "a table is gone"])
def test_result_files_suggest_nothing_when_the_board_cannot_be_read(project, fault):
    _flyers(project)
    snapshot = ow.read_project_snapshot(ow.resolve_owner_context(), project["slug"])
    path = kanban_db.board_dir(project["board"]) / "kanban.db"
    if fault == "a table is gone":
        _execute(project, "DROP TABLE task_runs")
    else:
        for part in path.parent.glob("kanban.db*"):
            part.unlink()
        if fault != "missing":
            path.write_bytes(b"" if fault == "empty" else b"no database")
    assert results.read_result_files(snapshot) == {
        "project_id": project["id"], "groups": [], "separate": [], "truncated": True}


@pytest.mark.parametrize("fault", ["empty", "longer", "folder", "unreadable"])
def test_result_files_suggest_no_file_that_does_not_open_as_it_was_stored(project, fault):
    """Root can read every file. For root the case "unreadable" fails, for a normal user it holds."""
    number, = _hands_in(project, "Flyer", "Flyer.pdf", use=[0])
    _hands_in(project, "Menu", "Menu.pdf", use=[0])
    with _board(project) as conn:
        stored = Path(kanban_db.get_attachment(conn, number).stored_path)
    if fault == "unreadable":
        stored.chmod(0)
    elif fault == "folder":
        stored.unlink()
        stored.mkdir()
    else:
        stored.write_bytes(b"" if fault == "empty" else stored.read_bytes() + b"more")
    assert _states(project) == {"Flyer": "unknown", "Menu": "recommended"}


@pytest.mark.asyncio
async def test_result_files_that_cannot_be_read_leave_the_files_and_the_notes(project, monkeypatch):
    """The real route, with a read that fails after the board was opened."""
    _flyers(project)
    both = f"capabilities={results.OWNER_RESULTS_CAPABILITY},{results.RESULT_FILES_CAPABILITY}"
    with patch("time.time", return_value=time.time()):
        before, = await _bodies(project, f"capabilities={results.OWNER_RESULTS_CAPABILITY}")
        monkeypatch.setattr(results, "_FILE_STEPS", "SELECT ? FROM a_table_that_is_gone")
        after, = await _bodies(project, both)
    data = json.loads(after)["data"]
    assert data.pop("result_files") == {"project_id": project["id"], "groups": [], "separate": [], "truncated": True}
    assert data == json.loads(before)["data"]
    assert len(data["attachments"]) == 8 and len(data["owner_results"]["results"]) == 2


def test_result_files_take_no_proof_from_an_unusual_record(project):
    """The receipt and the row of a file prove who made it. An odd value costs its own work the suggestion, no other."""
    _flyers(project)
    with _board(project) as conn:
        row = dict(conn.execute("SELECT * FROM task_attachments WHERE id=16").fetchone())
        event, saved = conn.execute("SELECT id, payload FROM task_events WHERE kind='attached' "
                                    "AND json_extract(payload,'$.attachment_id')=16").fetchone()

    def states():
        files = _files(project)
        return files["truncated"], [group["state"] for group in files["groups"]]

    intact, name = (False, ["recommended", "recommended"]), row["filename"]
    assert states() == intact
    for value in ({"attachment_id": 0}, {"attachment_id": -16}, {"attachment_id": "16"}, {"attachment_id": None},
                  {"size": 0}, {"size": -1553}, {"size": None}, {"size": "1553"}, {"by": ""}, {"by": None},
                  {"filename": ""}, {"filename": None}, {"filename": name + "\0"}, {"filename": "Frühstück.pdf"},
                  None, "", "null", "[]", "0", "\0", "Ü", b"\xff\xfe"):
        payload = json.dumps({**json.loads(saved), **value}) if isinstance(value, dict) else value
        _execute(project, "UPDATE task_events SET payload=? WHERE id=?", payload, event)
        assert states() == (False, ["recommended", "unknown"]), value
    _execute(project, "UPDATE task_events SET payload=? WHERE id=?", saved, event)
    for column, value in (("size", 0), ("size", -1553), ("filename", ""), ("filename", name + "\0"),
                          ("filename", "Frühstück.pdf"), ("stored_path", ""), ("stored_path", row["stored_path"] + "\0"),
                          ("uploaded_by", ""), ("uploaded_by", None), ("created_at", 0), ("created_at", -1)):
        _execute(project, f"UPDATE task_attachments SET {column}=? WHERE id=16", value)
        assert states() == (False, ["recommended", "unknown"]), (column, value)
        _execute(project, f"UPDATE task_attachments SET {column}=? WHERE id=16", row[column])
    assert states() == intact
    # A number that no download can have is a sign of a broken board. Then nothing is suggested at all.
    for number in (0, -16):
        _execute(project, "UPDATE task_attachments SET id=? WHERE filename=?", number, name)
        assert states() == (True, ["unknown", "unknown"]), number


def test_result_files_reach_every_board_from_a_worker_pinned_to_its_own(project, monkeypatch):
    """The board and its files are found by name, never through the worker's pins. A plain count checks the answer.

    The snapshot comes from the owner's process: the list of the owner's Projects lies in the owner's own profile.
    """
    own = _bootstrap("Own Board")
    _flyers(project)
    card = _new_card(own, "Own work")
    _makes_a_file(own, card, "own")
    owner, root = ow.resolve_owner_context(), kanban_db.kanban_home()
    snapshots = [ow.read_project_snapshot(owner, slug) for slug in (project["slug"], own["slug"], project["slug"])]
    # No Project lies on the default board here. Its place at the root is different, so a copy stands there.
    default = kanban_db.DEFAULT_BOARD
    shutil.copytree(kanban_db.board_dir(project["board"]) / "attachments", root / "kanban" / "attachments")
    with _board(project) as conn, closing(sqlite3.connect(root / "kanban.db")) as copy:
        conn.backup(copy)
        copy.execute("UPDATE task_attachments SET stored_path = ? || '/' || task_id || '/' || filename",
                     (str((root / "kanban" / "attachments").resolve()),))
        copy.commit()
    home = get_hermes_home() / "profiles" / "worker"
    home.mkdir(parents=True)
    _pinned_to(monkeypatch, own["board"], card, home)

    assert get_hermes_home() == home
    boards = root / "kanban" / "boards"
    for snapshot, board, path in zip(snapshots, (project["board"], own["board"], default), (
            boards / project["board"] / "kanban.db", boards / own["board"] / "kanban.db", root / "kanban.db")):
        snapshot["project"]["board"] = snapshot["board"]["slug"] = board
        files = results.read_result_files(snapshot)
        with closing(sqlite3.connect(path)) as db:
            works, = db.execute("SELECT count(*) FROM tasks WHERE status = 'done'").fetchone()
            stored, = db.execute("SELECT count(*) FROM task_attachments").fetchone()
        assert works and stored and not files["truncated"]
        assert [group["state"] for group in files["groups"]] == ["recommended"] * works
        assert sum(len(group["files"]) for group in files["groups"]) == stored


@pytest.mark.parametrize("change, value, truncated, states", [
    ("INSERT INTO task_runs(task_id, profile, status, outcome, started_at, ended_at) "
     "WITH RECURSIVE runs(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM runs WHERE n < ?) "
     "SELECT task_id, 'worker', 'done', 'completed', 1, 1 FROM runs, task_attachments WHERE id = 16", 4_001, True, []),
    ("INSERT INTO task_events(task_id, kind, payload, created_at) "
     "SELECT task_id, 'note', ?, 1 FROM task_attachments WHERE id = 16", "N" * 2_000_000, True, []),
    ("UPDATE task_runs SET metadata = json_set(metadata, '$.more', ?) "
     "WHERE task_id = (SELECT task_id FROM task_attachments WHERE id = 16)",
     "N" * 200_000, False, ["recommended", "recommended", "unknown"]),
    ("UPDATE task_runs SET metadata = json_set(metadata, '$.more', ?)", "N" * 190_000, True, ["unknown"] * 3),
], ids=["runs", "event text", "metadata of one run", "metadata of all runs"])
def test_result_files_suggest_nothing_beyond_a_limit(project, change, value, truncated, states):
    """Beyond a limit a part stays unread, and the final file can lie in that part."""
    _flyers(project)
    _hands_in(project, "Menu", "Menu.pdf", use=[0])
    assert [group["state"] for group in _files(project)["groups"]] == ["recommended"] * 3
    _execute(project, change, value)
    files = _files(project)
    assert (files["truncated"], [group["state"] for group in files["groups"]]) == (truncated, states)


def test_result_files_stop_where_the_owners_list_of_files_stops(project):
    """The owner sees at most 200 files. The file that the worker named can be one of the others."""
    _hands_in(project, "Flyer", *(f"Flyer {number}.txt" for number in range(201)), use=[200])
    files = _files(project)
    group, = files["groups"]
    assert files["truncated"] and group["state"] == "unknown"
    assert len(group["files"]) == 200 and not files["separate"]


def test_result_files_stay_named_when_their_note_is_hidden(project):
    """A note that may hold a password is not shown. Its files have checks of their own."""
    def finish(conn, card, **given):
        return kanban_db.complete_task(conn, card, **{**given, "summary": "password=example-only-4711"})

    _hands_in(project, "Flyer", "Flyer.pdf", use=[0], finish=finish)
    assert _one(project)["notes"] == []
    assert _states(project) == {"Flyer": "recommended"}
