"""The fact reader of the outside-cause classifier and its place in the delivery review pass.

Two worlds. The reader's own: a stand-in for the transport's classification projection that answers each
bounded GET from a table, so every read, fault and stale reading of points 13 to 18 and 27 of the owner facts
is one row. The delivery's: the review cards world, GitHub the real transport with only its exchange replaced,
so the first acceptance case (a sole cancelled required job with every workflow completed) goes through the
transport, the reader and the delivery pass, with the setting off, absent, invalid, record and act."""

from __future__ import annotations

import copy
import json
import logging
import sqlite3
import threading
from urllib.parse import parse_qs, urlsplit

import pytest

from hermes_cli.kanban_delivery_ci_cause import Case
from hermes_cli.kanban_delivery_ci_facts import Cause, read_cause
from tests.hermes_cli.test_kanban_delivery import IMPLEMENTER, board  # noqa: F401  (a fixture)
from tests.hermes_cli.test_kanban_delivery_cancelled_check import runs  # noqa: F401  (a fixture)
from tests.hermes_cli.test_kanban_delivery_github import REPO
from tests.hermes_cli.test_kanban_delivery_publish_step import _events, _tick
from tests.hermes_cli.test_kanban_delivery_review_cards import (  # noqa: F401  (world is a fixture)
    CHECK, NEWER, OLDER, _cards, _raw, _ready, _source, _state, world,
)

HEAD, BASE, OTHER = "a" * 40, "b" * 40, "d" * 40
GATE, SLICE = "All required checks pass", "Python tests / Run tests slice 3/12"
P = f"/repos/{REPO}"
CHECKS, RUNS, JOBS, PULL = f"{P}/commits/{HEAD}/check-runs", f"{P}/actions/runs", f"{P}/actions/runs/700/jobs", f"{P}/pulls/41"
FILES, MAIN = f"{P}/pulls/41/files", f"{P}/git/ref/heads/main"
NOTES = lambda ident: f"{P}/check-runs/{ident}/annotations"  # noqa: E731
CHECKRUN = lambda ident: f"{P}/check-runs/{ident}"  # noqa: E731
SETUP = ("Set up job", "success")
VERDICT = "Evaluate job results"


def job(ident, name, conclusion, steps, run=700, head=HEAD, check=0, attempt=1):
    """One Actions job. ``check`` is the check run id its URL names (0: its own id, None: it has no URL) and
    ``attempt`` its own run attempt (None: it supplies none)."""
    return {"id": ident, "run_id": run, "run_attempt": attempt, "head_sha": head, "name": name, "status": "completed",
            "conclusion": conclusion, "check_run_id": ident if check == 0 else check,
            "steps": [{"number": n, "name": step, "status": "completed", "conclusion": result}
                      for n, (step, result) in enumerate(steps, 1)]}


def joined(each):
    """The check run id a job joins: its URL's, else its own id."""
    return each["id"] if each["check_run_id"] is None else each["check_run_id"]


def check(ident, name, conclusion, suite=5, status="completed", count=0, head=HEAD):
    return {"id": ident, "head_sha": head, "name": name, "status": status, "conclusion": conclusion,
            "check_suite": {"id": suite}, "output": {"annotations_count": count}}


def note(title, message, level):
    return {"title": title, "message": message, "level": level}


def scene(jobs, *, checks=None, notes=None, runs=None, files=None, pull=None, main=BASE):
    """The answers of the classification projection for one head: its checks, workflow runs, the latest jobs of
    run 700, each job's check run and annotations (``notes`` by check run id), the pull request, its files and
    main. The named page states the count of its check run's annotations, as GitHub's list rows do."""
    notes = notes or {}
    checks = checks if checks is not None else [check(900, jobs[0]["name"], jobs[0]["conclusion"])]
    for row in checks:
        row["output"]["annotations_count"] = len(notes.get(row["id"], []))
    runs = runs if runs is not None else [{"id": 700, "head_sha": HEAD, "status": "completed",
                                           "conclusion": "cancelled", "run_attempt": 1}]
    table = {
        CHECKS: {"total_count": len(checks), "check_runs": checks},
        RUNS: {"total_count": len(runs), "workflow_runs": runs},
        JOBS: {"total_count": len(jobs), "jobs": jobs},
        PULL: pull or {"number": 41, "state": "open", "mergeable": True, "changed_files": 2,
                       "head": {"sha": HEAD}, "base": {"sha": BASE}},
        FILES: ([{"filename": "docs/a.md"}, {"filename": "src/b.py"}] if files is None else files, False),
        MAIN: {"object": {"sha": main}},
    }
    for each in jobs:
        listed = notes.get(joined(each), [])
        table[CHECKRUN(joined(each))] = check(joined(each), each["name"], each["conclusion"], count=len(listed))
        table[NOTES(joined(each))] = (listed, False)
    return table


def uncounted(table):
    """The named page states no annotations count, so each count is read from its check run."""
    for row in table[CHECKS]["check_runs"]:
        row["output"] = {"annotations_count": None}
    return table


def pages(*answers):
    """A path whose n-th read answers ``answers[n-1]``, the last one for any later read."""
    return lambda n: answers[min(n, len(answers)) - 1]


def run_rows(first, count, status="completed", conclusion="cancelled"):
    return [{"id": first + n, "head_sha": HEAD, "status": status, "conclusion": conclusion, "run_attempt": 1}
            for n in range(count)]


def cancelled_gate():
    return scene([job(900, GATE, "cancelled", [SETUP, (VERDICT, "cancelled")])])


def cancelled_quality():
    return scene([job(900, "quality", "cancelled", [SETUP, ("Run npm ci", "cancelled")])],
                 checks=[check(900, "quality", "cancelled")])


def failed_test(tests=("tests/test_x.py::test_a",), files=None):
    """The original timing-test shape: slice 3 failed one test, the gate failed at its verdict."""
    listed = [note("Failed test", f"count {len(tests)}", "notice")] + [note("Failed test", t, "failure") for t in tests]
    return scene([job(900, GATE, "failure", [SETUP, (VERDICT, "failure")]),
                  job(901, SLICE, "failure", [SETUP, ("Run tests (slice 3/12)", "failure")])],
                 notes={901: listed}, files=files,
                 runs=[{"id": 700, "head_sha": HEAD, "status": "completed", "conclusion": "failure", "run_attempt": 1}])


def no_step_job():
    return scene([job(900, "quality", "failure", [])], checks=[check(900, "quality", "failure")],
                 notes={900: [note("Payment required", "the job was not started", "failure")]},
                 runs=[{"id": 700, "head_sha": HEAD, "status": "completed", "conclusion": "failure", "run_attempt": 1}])


def no_check(runs=()):
    return scene([job(900, GATE, "success", [SETUP])], checks=[],
                 runs=[{"id": 700 + n, "head_sha": HEAD, "status": "completed", "conclusion": "success", "run_attempt": 1}
                       for n in range(len(runs))])


def doubled(first="success", second="failure"):
    return scene([job(900, GATE, "success", [SETUP])], checks=[check(900, GATE, first), check(901, GATE, second)],
                 runs=[{"id": 700, "head_sha": HEAD, "status": "completed", "conclusion": "success", "run_attempt": 1}])


class Hub:
    """The transport's classification projection as a table of answers by path. A value is the 200 answer
    ``(data, next_page)`` or ``data`` alone; an int is that status; an exception is raised; a function gets the
    number of this path's call. A path with no entry fails the test: no other read is allowed."""

    def __init__(self, table):
        self.table, self.calls = dict(table), []

    def request(self, method, path, *, query=None, body=None, facts=False):
        self.calls.append((method, path, dict(query or {}), facts))
        got = self.table[path]
        if callable(got):
            got = got(sum(1 for call in self.calls if call[1] == path))
        if isinstance(got, Exception):
            raise got
        if isinstance(got, int):
            return {"status": got, "data": None, "next_page": None}
        data, more = got if isinstance(got, tuple) else (got, False)
        return {"status": 200, "data": copy.deepcopy(data), "next_page": more}

    def paths(self):
        return [call[1] for call in self.calls]


def read(table, *, names=(GATE,), base=BASE, proven=True, elapsed=1200, hub=None, observed=()):
    hub = hub or Hub(table)
    return read_cause(hub, REPO, head=HEAD, names=list(names), number=41, base=base, proven=proven,
                      elapsed=elapsed, threshold=1200, observed_bases=observed), hub


def case_of(table, **options):
    cause, _ = read(table, **options)
    return None if cause is None else cause.case


# ---------------------------------------------------------------------------------------------------------------------
# The rule (points 19 to 24), read through the reader


@pytest.mark.parametrize("table, names", [(cancelled_gate(), (GATE,)), (cancelled_quality(), ("quality",))],
                         ids=["platform_gate", "quality_npm_ci"])
def test_a_sole_cancelled_required_job_with_every_workflow_completed_is_c(table, names):
    """Point 19: the cancelled check, its completed cancelled job and a completed cancelled run give C with the ids
    that verify it; nothing but the bounded GETs of the facts is read, each of the classification projection. The
    named page states the check's annotations count, so the check run itself is not read (point 15)."""
    cause, hub = read(table, names=names)

    assert cause == Cause(Case.C, {"check_runs": [900], "runs": [{"id": 700, "attempt": 1}], "jobs": [900]})
    assert hub.paths() == [CHECKS, RUNS, JOBS, NOTES(900), RUNS, PULL]
    assert {(method, facts) for method, _, _, facts in hub.calls} == {("GET", True)}


def test_the_check_run_is_read_for_its_count_only_when_the_named_page_states_none():
    """Finding 4, positive control: with no count on the named page the check run's own count is the count."""
    cause, hub = read(uncounted(cancelled_gate()))

    assert cause.case is Case.C and hub.paths() == [CHECKS, RUNS, JOBS, CHECKRUN(900), NOTES(900), RUNS, PULL]


def test_the_platform_gate_cancelled_beside_green_siblings_is_c():
    table = scene([job(900, GATE, "cancelled", [SETUP, (VERDICT, "cancelled")]),
                   job(901, "lint", "success", [SETUP, ("Run lint", "success")])])
    assert case_of(table) is Case.C


def test_a_cancelled_sibling_with_a_gate_failed_only_at_its_verdict_is_c():
    table = scene([job(900, GATE, "failure", [SETUP, (VERDICT, "failure")]),
                   job(901, "lint", "cancelled", [SETUP, ("Run lint", "cancelled")])],
                  checks=[check(900, GATE, "failure")])
    assert case_of(table) is Case.C


@pytest.mark.parametrize("sibling", [
    job(901, "lint", "failure", [SETUP, ("Run lint", "failure")]),
    job(901, "lint", "cancelled", [("Set up job", "failure")]),
], ids=["failed_sibling", "failed_setup_step"])
def test_a_failed_non_gate_job_or_failed_setup_step_gives_f(sibling):
    table = scene([job(900, GATE, "failure", [SETUP, (VERDICT, "failure")]), sibling],
                  checks=[check(900, GATE, "failure")])
    assert case_of(table) is Case.F


def test_a_failed_test_note_in_a_cancelled_lone_job_gives_f():
    table = scene([job(900, GATE, "cancelled", [SETUP, (VERDICT, "cancelled")])],
                  notes={900: [note("Failed test", "count 1", "notice"), note("Failed test", "t/a.py::x", "failure")]})
    assert case_of(table) is Case.F


def test_an_active_workflow_gives_no_c_and_no_record_at_all():
    """Finding 9 (this test held F before): a workflow of the head still active beside the cancellation is the
    existing wait, so the reader has nothing to record, not an F that would use up the head's one record."""
    runs = [{"id": 700, "head_sha": HEAD, "status": "completed", "conclusion": "cancelled", "run_attempt": 1},
            {"id": 701, "head_sha": HEAD, "status": "in_progress", "conclusion": None, "run_attempt": 1}]
    table = scene([job(900, GATE, "cancelled", [SETUP, (VERDICT, "cancelled")])], runs=runs)
    cause, hub = read(table)

    assert cause is None and hub.paths() == [CHECKS, RUNS] and PULL not in hub.paths()


def test_an_active_workflow_beside_a_failed_gate_and_a_cancelled_sibling_gives_no_record():
    """Finding 9: the check itself is not cancelled, a job beside it is, and the head's workflow list shows a run
    still active: the wait stands, nothing is recorded; the same input with every run completed is C."""
    jobs = [job(900, GATE, "failure", [SETUP, (VERDICT, "failure")]),
            job(901, "lint", "cancelled", [SETUP, ("Run lint", "cancelled")])]
    runs = [{"id": 700, "head_sha": HEAD, "status": "completed", "conclusion": "cancelled", "run_attempt": 1},
            {"id": 701, "head_sha": HEAD, "status": "queued", "conclusion": None, "run_attempt": 1}]

    assert read(scene(jobs, checks=[check(900, GATE, "failure")], runs=runs))[0] is None
    assert case_of(scene(jobs, checks=[check(900, GATE, "failure")])) is Case.C


def test_an_active_workflow_beside_a_failed_check_is_still_classified_by_what_is_read():
    """Finding 9 leaves the cases that are not cancellations as they were: a failed check with no cancelled job
    beside an active run is read as before (here F: the classifier needs every workflow completed)."""
    runs = [{"id": 700, "head_sha": HEAD, "status": "completed", "conclusion": "failure", "run_attempt": 1},
            {"id": 701, "head_sha": HEAD, "status": "in_progress", "conclusion": None, "run_attempt": 1}]
    table = scene([job(900, GATE, "failure", [SETUP, ("Run lint", "failure")])], runs=runs,
                  checks=[check(900, GATE, "failure")])
    assert case_of(table) is Case.F


def test_a_failed_test_outside_the_changed_paths_is_a_and_names_its_test():
    cause, hub = read(failed_test())

    assert (cause.case, cause.ids["tests"]) == (Case.A, ["tests/test_x.py::test_a"])
    assert cause.ids["jobs"] == [900, 901]
    assert hub.paths() == [CHECKS, RUNS, JOBS, NOTES(900), CHECKRUN(901), NOTES(901), PULL, FILES, RUNS, PULL]


@pytest.mark.parametrize("option, files", [
    ({}, [{"filename": "tests/test_x.py"}, {"filename": "src/b.py"}]),
    ({}, [{"filename": "docs/a.md"}, {"filename": "tests/conftest.py"}]),
    ({}, [{"filename": "docs/a.md", "previous_filename": "tests/test_x.py"}, {"filename": "src/b.py"}]),
    ({"proven": False}, None), ({"base": OTHER}, None), ({"base": None}, None),
], ids=["failed_file_changed", "shared_conftest", "failed_file_renamed", "no_ancestry_proof", "another_base", "no_base"])
def test_a_needs_its_changed_paths_outside_the_failure_and_the_delivery_proof(option, files):
    assert case_of(failed_test(files=files), **option) is Case.F


def test_a_job_with_no_steps_and_a_titled_note_is_b():
    cause, _ = read(no_step_job(), names=("quality",))
    assert cause == Cause(Case.B, {"check_runs": [900], "runs": [{"id": 700, "attempt": 1}], "jobs": [900]})


def test_a_head_with_no_required_check_after_the_wait_is_d_and_before_it_is_not():
    table = no_check()
    assert case_of(table, elapsed=1200) is Case.D
    assert case_of(table, elapsed=1199) is Case.F
    assert case_of(table, elapsed=None) is Case.F
    assert case_of(no_check(runs=[0, 1])) is Case.D


@pytest.mark.parametrize("pull, main", [
    ({"state": "closed"}, BASE), ({"mergeable": None}, BASE), ({"mergeable": False}, BASE), ({}, OTHER),
], ids=["closed", "unknown_mergeable", "conflicting", "main_moved"])
def test_d_needs_an_open_mergeable_pull_on_the_current_main(pull, main):
    table = no_check()
    table[PULL] = {"number": 41, "state": "open", "mergeable": True, "changed_files": 2,
                   "head": {"sha": HEAD}, "base": {"sha": BASE}, **pull}
    table[MAIN] = {"object": {"sha": main}}
    assert case_of(table) in (Case.F, None)


def test_a_doubled_check_in_its_newest_suite_is_e_equal_or_different_and_an_older_suite_is_history():
    assert case_of(doubled("success", "success")) is Case.E
    assert case_of(doubled("success", "failure")) is Case.E
    table = doubled()
    table[CHECKS] = {"total_count": 2, "check_runs": [check(900, GATE, "failure", suite=4), check(901, GATE, "success")]}
    assert case_of(table) is Case.F


# ---------------------------------------------------------------------------------------------------------------------
# Fault model (point 27): each added read, one failure at a time


FAILURES = [403, 404, 429, 500, 502, TimeoutError("timed out")]
FAILURE_IDS = ["403", "404", "429", "500", "502", "timeout"]
C_READS = [(CHECKS, 1), (RUNS, 1), (JOBS, 1), (CHECKRUN(900), 1), (NOTES(900), 1), (RUNS, 2)]


@pytest.mark.parametrize("failure", FAILURES, ids=FAILURE_IDS)
@pytest.mark.parametrize("path, at", C_READS, ids=lambda v: str(v).rsplit("/", 1)[-1])
def test_a_read_that_fails_gives_f_while_the_open_pull_at_h_is_still_confirmed(path, at, failure):
    """27a, rows through d of the single failure: F, and the pull request read last still confirms H. The check
    run is read only when the named page states no count, so its row reads the uncounted page."""
    table = uncounted(cancelled_gate()) if path == CHECKRUN(900) else cancelled_gate()
    good = table[path]
    table[path] = lambda n: failure if n == at else good
    cause, hub = read(table)

    assert cause.case is Case.F
    assert hub.paths()[-1] == PULL


@pytest.mark.parametrize("failure", FAILURES, ids=FAILURE_IDS)
def test_a_pull_read_that_fails_leaves_no_cause_to_record(failure):
    table = cancelled_gate()
    table[PULL] = failure
    assert read(table)[0] is None


def mutated(base, path, change):
    table = base()
    change(table[path])
    return table


def lacking(key):
    return lambda data: data.pop(key)


def setting(key, value):
    return lambda data: data.update({key: value})


def first(path_key, change):
    return lambda data: change(data[path_key][0])


MUTATIONS = {
    "check_id_missing": (CHECKS, first("check_runs", lacking("id"))),
    "check_id_zero": (CHECKS, first("check_runs", setting("id", 0))),
    "check_id_bool": (CHECKS, first("check_runs", setting("id", True))),
    "check_head_other": (CHECKS, first("check_runs", setting("head_sha", OTHER))),
    "check_name_other": (CHECKS, first("check_runs", setting("name", "quality"))),
    "check_suite_missing": (CHECKS, first("check_runs", setting("check_suite", {"id": None}))),
    "checks_total_missing": (CHECKS, lacking("total_count")),
    "checks_total_negative": (CHECKS, setting("total_count", -1)),
    "checks_total_over_bound": (CHECKS, setting("total_count", 101)),
    "checks_total_over_rows": (CHECKS, setting("total_count", 2)),
    "run_id_zero": (RUNS, first("workflow_runs", setting("id", 0))),
    "run_head_other": (RUNS, first("workflow_runs", setting("head_sha", OTHER))),
    "run_attempt_missing": (RUNS, first("workflow_runs", setting("run_attempt", None))),
    "run_attempt_zero": (RUNS, first("workflow_runs", setting("run_attempt", 0))),
    "run_status_missing": (RUNS, first("workflow_runs", setting("status", None))),
    "runs_total_short": (RUNS, setting("total_count", 2)),
    "runs_total_missing": (RUNS, setting("total_count", None)),
    "job_run_other": (JOBS, first("jobs", setting("run_id", 701))),
    "job_head_other": (JOBS, first("jobs", setting("head_sha", OTHER))),
    "job_id_missing": (JOBS, first("jobs", setting("id", None))),
    "job_check_url_other": (JOBS, first("jobs", setting("check_run_id", 901))),
    "job_steps_missing": (JOBS, first("jobs", setting("steps", None))),
    "job_step_number_zero": (JOBS, lambda d: d["jobs"][0]["steps"][0].update(number=0)),
    "job_steps_unordered": (JOBS, lambda d: d["jobs"][0]["steps"][1].update(number=1)),
    "job_step_status_missing": (JOBS, lambda d: d["jobs"][0]["steps"][1].update(status=None)),
    "job_step_status_in_progress": (JOBS, lambda d: d["jobs"][0]["steps"][1].update(status="in_progress")),
    "job_step_status_queued": (JOBS, lambda d: d["jobs"][0]["steps"][0].update(status="queued")),
    "job_step_status_not_a_string": (JOBS, lambda d: d["jobs"][0]["steps"][1].update(status=1)),
    "job_step_conclusion_missing": (JOBS, lambda d: d["jobs"][0]["steps"][1].update(conclusion=None)),
    "job_attempt_other": (JOBS, first("jobs", setting("run_attempt", 2))),
    "job_attempt_zero": (JOBS, first("jobs", setting("run_attempt", 0))),
    "job_check_run_id_zero": (JOBS, first("jobs", setting("check_run_id", 0))),
    "job_check_run_id_negative": (JOBS, first("jobs", setting("check_run_id", -900))),
    "job_check_run_id_bool": (JOBS, first("jobs", setting("check_run_id", True))),
    "job_row_invalid": (JOBS, lambda d: d["jobs"].__setitem__(0, None)),
    "jobs_total_short": (JOBS, setting("total_count", 2)),
    "checkrun_id_other": (CHECKRUN(900), setting("id", 901)),
    "checkrun_head_other": (CHECKRUN(900), setting("head_sha", OTHER)),
    "checkrun_name_other": (CHECKRUN(900), setting("name", "quality")),
    "checkrun_count_missing": (CHECKRUN(900), setting("output", {"annotations_count": None})),
    "checkrun_count_negative": (CHECKRUN(900), setting("output", {"annotations_count": -1})),
    "checkrun_count_over_list": (CHECKRUN(900), setting("output", {"annotations_count": 1})),
    "pull_number_other": (PULL, setting("number", 42)),
    "pull_head_masked": (PULL, setting("head", {"sha": None})),
    # Round 3 sweep: the exact status and conclusion pair of every row the reader hands the classifier, the types of
    # every identity and count, and a pull request whose read cannot confirm it open at H.
    "run_status_uppercase": (RUNS, first("workflow_runs", setting("status", "COMPLETED"))),
    "run_status_not_a_string": (RUNS, first("workflow_runs", setting("status", 5))),
    "run_status_unknown": (RUNS, first("workflow_runs", setting("status", "paused"))),
    "run_active_with_a_conclusion": (RUNS, first("workflow_runs", setting("status", "in_progress"))),
    "run_completed_without_a_conclusion": (RUNS, first("workflow_runs", setting("conclusion", None))),
    "run_conclusion_unknown": (RUNS, first("workflow_runs", setting("conclusion", "weird"))),
    "run_attempt_text": (RUNS, first("workflow_runs", setting("run_attempt", "1"))),
    "run_attempt_bool": (RUNS, first("workflow_runs", setting("run_attempt", True))),
    "run_id_bool": (RUNS, first("workflow_runs", setting("id", True))),
    "runs_total_negative": (RUNS, setting("total_count", -1)),
    "runs_total_text": (RUNS, setting("total_count", "1")),
    "job_status_missing": (JOBS, first("jobs", setting("status", None))),
    "job_status_uppercase": (JOBS, first("jobs", setting("status", "COMPLETED"))),
    "job_status_in_progress": (JOBS, first("jobs", setting("status", "in_progress"))),
    "job_conclusion_missing": (JOBS, first("jobs", setting("conclusion", None))),
    "job_conclusion_unknown": (JOBS, first("jobs", setting("conclusion", "weird"))),
    "job_conclusion_not_a_string": (JOBS, first("jobs", setting("conclusion", 5))),
    "job_attempt_text": (JOBS, first("jobs", setting("run_attempt", "1"))),
    "job_attempt_bool": (JOBS, first("jobs", setting("run_attempt", True))),
    "job_run_missing": (JOBS, first("jobs", setting("run_id", None))),
    "job_id_bool": (JOBS, first("jobs", setting("id", True))),
    "jobs_total_missing": (JOBS, lacking("total_count")),
    "jobs_total_over_bound": (JOBS, setting("total_count", 101)),
    "check_status_missing": (CHECKS, first("check_runs", setting("status", None))),
    "check_status_uppercase": (CHECKS, first("check_runs", setting("status", "COMPLETED"))),
    "check_conclusion_missing": (CHECKS, first("check_runs", setting("conclusion", None))),
    "check_conclusion_unknown": (CHECKS, first("check_runs", setting("conclusion", "weird"))),
    "check_suite_text": (CHECKS, first("check_runs", setting("check_suite", {"id": "5"}))),
    "check_suite_not_a_map": (CHECKS, first("check_runs", setting("check_suite", None))),
    "check_name_missing": (CHECKS, first("check_runs", lacking("name"))),
    "check_head_missing": (CHECKS, first("check_runs", lacking("head_sha"))),
    "checks_total_text": (CHECKS, setting("total_count", "1")),
    "checkrun_name_not_a_string": (CHECKRUN(900), setting("name", 5)),
    "checkrun_output_not_a_map": (CHECKRUN(900), setting("output", None)),
    "checkrun_count_bool": (CHECKRUN(900), setting("output", {"annotations_count": True})),
    "checkrun_count_text": (CHECKRUN(900), setting("output", {"annotations_count": "0"})),
    "checkrun_head_missing": (CHECKRUN(900), lacking("head_sha")),
    "checkrun_id_missing": (CHECKRUN(900), lacking("id")),
    "pull_state_unknown": (PULL, setting("state", "merged")),
    "pull_state_closed": (PULL, setting("state", "closed")),
    "pull_head_other": (PULL, setting("head", {"sha": OTHER})),
    "pull_head_not_a_map": (PULL, setting("head", None)),
    "pull_head_short": (PULL, setting("head", {"sha": "abc"})),
    "pull_number_missing": (PULL, lacking("number")),
}


@pytest.mark.parametrize("name", sorted(MUTATIONS))
def test_a_needed_field_that_is_missing_invalid_or_in_conflict_gives_f_or_no_record(name):
    """27b and 27c: one successful answer lacks a field, has an invalid type, value or identity, or a list that is
    short, over its bound or in conflict with its count: the reader gives F, and none when the pull is the answer."""
    path, change = MUTATIONS[name]
    base = (lambda: uncounted(cancelled_gate())) if path == CHECKRUN(900) else cancelled_gate  # its one read
    cause = read(mutated(base, path, change))[0]

    assert (cause is None) if path == PULL else (cause.case is Case.F)


@pytest.mark.parametrize("change", [
    lambda notes: notes.pop(),
    lambda notes: notes.append(copy.deepcopy(notes[-1])),
    lambda notes: notes[1].update(level="notice"),
    lambda notes: notes[0].update(message="count 2"),
    lambda notes: notes[1].update(message="tests/test_x.py::"),
    lambda notes: notes[1].update(message="tests/test_x.py::test_a[1"),
    lambda notes: notes[1].update(message=None),
    lambda notes: notes[1].update(title=None),
    lambda notes: notes[1].update(level=None),
    lambda notes: notes[1].update(message="/abs/test_x.py::test_a"),
    lambda notes: notes[1].update(message="tests/../test_x.py::test_a"),
    lambda notes: notes[1].update(message="tests/test_x.py::test_a\x00"),
], ids=["list_short", "repeated_note", "level_changed", "count_changed", "blank_name", "cut_bracket", "masked_message",
        "masked_title", "masked_level", "absolute_path", "dot_component", "nul"])
def test_an_incomplete_or_invalid_failed_test_list_never_gives_a(change):
    table = failed_test()
    change(table[NOTES(901)][0])
    table[CHECKRUN(901)]["output"]["annotations_count"] = len(table[NOTES(901)][0])
    assert case_of(table) is Case.F


@pytest.mark.parametrize("count", [0, 1, 3, -1])
def test_a_count_that_disagrees_with_the_listed_annotations_gives_f(count):
    table = failed_test()
    table[CHECKRUN(901)]["output"]["annotations_count"] = count
    assert case_of(table) is Case.F


def test_an_empty_annotation_list_needs_an_explicit_zero_count():
    table = uncounted(cancelled_gate())
    assert case_of(table) is Case.C
    table[CHECKRUN(900)]["output"] = {}
    assert case_of(table) is Case.F
    assert case_of(cancelled_gate()) is Case.C  # the named page's explicit zero is the count


@pytest.mark.parametrize("count", [None, -1, True, "0", 1.0])
def test_a_named_count_that_is_not_a_whole_number_is_none_given_and_the_check_run_is_read(count):
    """Finding 4: only a valid count on the named page is used; anything else leaves the count to the check run."""
    table = cancelled_gate()
    table[CHECKS]["check_runs"][0]["output"]["annotations_count"] = count
    cause, hub = read(table)

    assert cause.case is Case.C and CHECKRUN(900) in hub.paths()


def test_a_named_count_of_one_against_an_empty_list_is_f_and_the_check_run_is_not_asked():
    """Finding 4: the named page said one annotation; the check run (never read) would say none: the list has none."""
    table = cancelled_gate()
    table[CHECKS]["check_runs"][0]["output"]["annotations_count"] = 1
    cause, hub = read(table)

    assert cause.case is Case.F and CHECKRUN(900) not in hub.paths()


def test_a_named_count_of_zero_against_a_listed_note_is_f_and_the_check_run_is_not_asked():
    table = cancelled_gate()
    table[NOTES(900)] = ([note("Annotation", "text", "warning")], False)
    cause, hub = read(table)

    assert cause.case is Case.F and CHECKRUN(900) not in hub.paths()


def test_a_listing_that_never_ends_is_read_within_its_bound_and_gives_f():
    table = cancelled_gate()
    seen = []

    def endless(n):
        seen.append(n)
        return ({"total_count": 5000, "workflow_runs": [
            {"id": 10_000 * n + k, "head_sha": HEAD, "status": "completed", "conclusion": "success", "run_attempt": 1}
            for k in range(100)]}, True)

    table[RUNS] = endless
    cause, hub = read(table)

    assert cause.case is Case.F and len(seen) == 10 and hub.paths().count(RUNS) == 10


def test_an_annotation_list_that_never_ends_or_repeats_is_read_within_ten_pages():
    table = cancelled_gate()
    table[NOTES(900)] = ([note("T", "m", "warning")], True)
    table[CHECKS]["check_runs"][0]["output"]["annotations_count"] = 10
    cause, hub = read(table)

    assert cause.case is Case.F and hub.paths().count(NOTES(900)) == 10


def test_a_file_list_that_is_short_repeated_or_empty_gives_f_for_a():
    for files in ([{"filename": "docs/a.md"}], [{"filename": "docs/a.md"}, {"filename": "docs/a.md"}], []):
        assert case_of(failed_test(files=files)) is Case.F
    table = failed_test()
    table[PULL]["changed_files"] = 0
    assert case_of(table) is Case.F


@pytest.mark.parametrize("filename", ["", "/etc/x", "a//b", "a/./b", "a/../b", "a\x00b", "a\nb", "a\\b"])
def test_a_changed_path_that_is_not_clean_gives_f_for_a(filename):
    assert case_of(failed_test(files=[{"filename": filename}, {"filename": "src/b.py"}])) is Case.F


def test_a_multibyte_path_and_name_are_compared_exactly():
    tests = ("tests/test_é.py::test_ünï[日本]",)
    assert case_of(failed_test(tests=tests, files=[{"filename": "tests/test_e.py"}, {"filename": "src/b.py"}])) is Case.A
    assert case_of(failed_test(tests=tests, files=[{"filename": "tests/test_é.py"}, {"filename": "src/b.py"}])) is Case.F


# ---------------------------------------------------------------------------------------------------------------------
# Stale readings (27e): nothing is returned for a pull request or run that changed under the reads


def test_a_run_attempt_that_changes_during_the_reads_gives_no_cause():
    table = cancelled_gate()
    changed = copy.deepcopy(table[RUNS])
    changed["workflow_runs"][0]["run_attempt"] = 2
    first_read = table[RUNS]
    table[RUNS] = lambda n: first_read if n == 1 else changed
    assert read(table)[0] is None


@pytest.mark.parametrize("pull", [
    {"state": "closed"}, {"head": {"sha": OTHER}}, {"head": {"sha": None}},
], ids=["closed", "moved", "masked"])
def test_a_pull_that_is_not_open_at_h_at_the_last_read_gives_no_cause(pull):
    table = cancelled_gate()
    table[PULL] = {**table[PULL], **pull}
    assert read(table)[0] is None


@pytest.mark.parametrize("change", [{"base": {"sha": OTHER}}, {"changed_files": 3}, {"state": "closed"}, {"head": {"sha": OTHER}}])
def test_a_pull_that_changes_while_the_files_are_read_gives_no_cause(change):
    """A changed base, state or head is a confirmed change: no cause. A count of changed files that differs between
    the two reads is a conflict of the evidence, not a change (round 3 finding 6): F while the pull request is
    still confirmed open at H on the same base."""
    table = failed_test()
    first_read = table[PULL]
    table[PULL] = lambda n: first_read if n == 1 else {**first_read, **change}
    cause = read(table)[0]
    assert (cause is not None and cause.case is Case.F) if "changed_files" in change else cause is None


def test_a_mergeable_value_that_settles_between_reads_is_not_a_change():
    table = failed_test()
    first_read = {**table[PULL], "mergeable": None}
    table[PULL] = lambda n: first_read if n == 1 else {**first_read, "mergeable": True}
    assert case_of(table) is Case.A


# ---------------------------------------------------------------------------------------------------------------------
# Round 2: the independent review's findings, each through the reader's own seam


def test_a_job_is_joined_to_the_check_run_its_url_names_not_to_its_own_id():
    """Finding 1: the Actions job id and the check run id are two numbers; the validated URL's is the join."""
    table = scene([job(1900, GATE, "cancelled", [SETUP, (VERDICT, "cancelled")], check=900)])
    cause, hub = read(table)

    assert cause == Cause(Case.C, {"check_runs": [900], "runs": [{"id": 700, "attempt": 1}], "jobs": [1900]})
    assert NOTES(900) in hub.paths() and NOTES(1900) not in hub.paths()


def test_a_job_with_no_check_run_url_is_joined_by_its_own_id():
    """Finding 1: the match main makes when the URL is absent: the job's and the check's ids are equal."""
    assert case_of(scene([job(900, GATE, "cancelled", [SETUP, (VERDICT, "cancelled")], check=None)])) is Case.C
    assert case_of(scene([job(901, GATE, "cancelled", [SETUP, (VERDICT, "cancelled")], check=None)],
                         checks=[check(900, GATE, "cancelled")])) is Case.F


@pytest.mark.parametrize("attempt, case", [(None, Case.C), (1, Case.C), (2, Case.F)], ids=["absent", "same", "other"])
def test_a_jobs_own_attempt_is_optional_and_when_given_is_its_workflows(attempt, case):
    """Finding 1: the attempt is the workflow's; a job that supplies one must agree with it, one that does not is fine."""
    assert case_of(scene([job(900, GATE, "cancelled", [SETUP, (VERDICT, "cancelled")], attempt=attempt)])) is case


def two_failed_jobs(repeated):
    """Two required checks failed to start (B), both jobs in run 700; with ``repeated`` run 701 holds the join of one."""
    steps = []
    runs = run_rows(700, 2 if repeated else 1, conclusion="failure")
    listed = [note("Payment required", "the job was not started", "failure")]
    table = scene([job(900, "quality", "failure", steps), job(901, "lint", "failure", steps)], runs=runs,
                  checks=[check(900, "quality", "failure")], notes={900: listed, 901: listed})
    table[CHECKS] = pages({"total_count": 1, "check_runs": [check(900, "quality", "failure", count=1)]},
                          {"total_count": 1, "check_runs": [check(901, "lint", "failure", count=1)]})
    if repeated:
        table[f"{P}/actions/runs/701/jobs"] = {"total_count": 1, "jobs": [job(901, "lint", "failure", steps, run=701)]}
    return table


def test_a_join_repeated_by_a_second_run_for_one_of_two_red_checks_is_f():
    """Finding 1: two red required checks, run 700 holds both jobs and run 701 repeats the join of one of them."""
    assert case_of(two_failed_jobs(True), names=("quality", "lint")) is Case.F
    assert case_of(two_failed_jobs(False), names=("quality", "lint")) is Case.B  # the control: one run holds both


def test_two_jobs_of_one_run_naming_the_same_check_run_are_f():
    table = scene([job(900, GATE, "cancelled", [SETUP, (VERDICT, "cancelled")]),
                   job(901, "lint", "cancelled", [SETUP, ("Run lint", "cancelled")], check=900)])
    assert case_of(table) is Case.F


def many_runs(count, jobs=None):
    """``count`` completed cancelled runs of the head, one per page of 100 at most, run 700 holding the gate's job."""
    jobs = jobs or [job(900, GATE, "cancelled", [SETUP, (VERDICT, "cancelled")])]
    table = scene(jobs, runs=run_rows(700, count))
    for number in range(701, 700 + count):
        table[f"{P}/actions/runs/{number}/jobs"] = {"total_count": 0, "jobs": []}
    return table


@pytest.mark.parametrize("count", [11, 100])
def test_every_completed_run_of_a_full_page_is_read_and_one_cancellation_among_them_is_c(count):
    """Finding 10: the reader adds no cap of its own below the page bound (it read at most ten runs' jobs)."""
    cause, hub = read(many_runs(count))

    assert cause.case is Case.C and len(cause.ids["runs"]) == count
    assert hub.paths().count(JOBS) == 1 and sum(1 for p in hub.paths() if p.endswith("/jobs")) == count


def test_a_run_list_over_its_page_bound_in_pages_is_read_whole():
    """Finding 3 (positive control): 150 runs in two pages of 100 and 50, each flag agreeing with the count."""
    table = many_runs(150)
    rows = table[RUNS]["workflow_runs"]
    one, two = ({"total_count": 150, "workflow_runs": rows[:100]}, True), ({"total_count": 150, "workflow_runs": rows[100:]}, False)
    table[RUNS] = pages(one, two, one, two)
    cause, hub = read(table)

    assert cause.case is Case.C and hub.paths().count(RUNS) == 4  # two pages, and two again after the jobs


def test_a_complete_page_of_thirty_one_jobs_is_read_whole_and_is_c():
    """Finding 10: the reader adds no cap of thirty non-passing jobs; a cancelled run with 31 cancelled jobs is C."""
    jobs = [job(900, GATE, "cancelled", [SETUP, (VERDICT, "cancelled")])] + [
        job(1000 + n, f"job {n}", "cancelled", [SETUP, (f"Run {n}", "cancelled")]) for n in range(30)]
    cause, hub = read(scene(jobs))

    assert cause.case is Case.C and len(cause.ids["jobs"]) == 31
    assert hub.paths().count(JOBS) == 1 and sum(1 for p in hub.paths() if p.endswith("/annotations")) == 31


def test_two_runs_listed_in_another_order_on_the_second_read_are_the_same_runs():
    """Finding 10: the lists are compared by run id and attempt; a change in order alone is not a change."""
    table = cancelled_gate()
    runs = run_rows(700, 2)
    table[f"{P}/actions/runs/701/jobs"] = {"total_count": 0, "jobs": []}
    table[RUNS] = pages({"total_count": 2, "workflow_runs": runs}, {"total_count": 2, "workflow_runs": runs[::-1]})
    cause, _ = read(table)

    assert cause.case is Case.C


def test_a_run_that_changes_its_status_between_the_two_run_reads_gives_no_cause():
    table = cancelled_gate()
    runs = run_rows(700, 2)
    table[f"{P}/actions/runs/701/jobs"] = {"total_count": 0, "jobs": []}
    later = [dict(runs[0]), {**runs[1], "status": "in_progress", "conclusion": None}]
    table[RUNS] = pages({"total_count": 2, "workflow_runs": runs}, {"total_count": 2, "workflow_runs": later})
    assert read(table)[0] is None


def test_a_named_page_that_says_another_page_follows_gives_f():
    """Finding 3: the named page holds the whole count of a page of at most 100, and no page after it."""
    table = cancelled_gate()
    table[CHECKS] = (table[CHECKS], True)
    cause, hub = read(table)

    assert cause.case is Case.F and hub.paths() == [CHECKS, PULL]


def test_a_workflow_page_of_more_than_100_rows_is_f():
    table = cancelled_gate()
    table[RUNS] = {"total_count": 101, "workflow_runs": run_rows(700, 101)}
    cause, hub = read(table)

    assert cause.case is Case.F and hub.paths() == [CHECKS, RUNS, PULL]


@pytest.mark.parametrize("answer", [
    ({"total_count": 150, "workflow_runs": run_rows(700, 100)}, False),
    ({"total_count": 1, "workflow_runs": run_rows(700, 1)}, True),
], ids=["ends_before_its_count", "continues_after_its_count"])
def test_a_workflow_page_flag_that_disagrees_with_the_count_is_f(answer):
    """Finding 3: a page that ends the list before the count, or goes on after it, is evidence in conflict."""
    table = cancelled_gate()
    table[RUNS] = answer
    cause, hub = read(table)

    assert cause.case is Case.F and JOBS not in hub.paths()


@pytest.mark.parametrize("count, case", [(100, Case.C), (101, Case.F)])
def test_an_annotation_page_holds_at_most_100_rows(count, case):
    """Finding 3: 101 rows on one page are refused even when the count says 101; 100 on one page are read."""
    table = cancelled_gate()
    table[CHECKS]["check_runs"][0]["output"]["annotations_count"] = count
    table[NOTES(900)] = ([note("T", "m", "notice")] * count, False)

    assert case_of(table) is case


def test_an_annotation_page_that_ends_before_its_count_or_goes_on_after_it_is_f():
    table = cancelled_gate()
    table[CHECKS]["check_runs"][0]["output"]["annotations_count"] = 2
    table[NOTES(900)] = ([note("T", "m", "notice")], False)
    assert case_of(table) is Case.F
    table[CHECKS]["check_runs"][0]["output"]["annotations_count"] = 1
    table[NOTES(900)] = ([note("T", "m", "notice")], True)
    assert case_of(table) is Case.F
    table[NOTES(900)] = ([note("T", "m", "notice")], False)
    assert case_of(table) is Case.C


@pytest.mark.parametrize("count, case", [(100, Case.A), (101, Case.F)])
def test_a_files_page_holds_at_most_100_rows(count, case):
    """Finding 3: 101 changed files on one page are refused even when the pull request counts 101."""
    table = failed_test(files=[{"filename": f"docs/{n}.md"} for n in range(count)])
    table[PULL]["changed_files"] = count

    assert case_of(table) is case


def test_a_files_page_that_goes_on_after_its_count_or_ends_before_it_is_f():
    table = failed_test()
    table[FILES] = (table[FILES][0], True)
    assert case_of(table) is Case.F
    table = failed_test()
    table[PULL]["changed_files"] = 3
    assert case_of(table) is Case.F


@pytest.mark.parametrize("change", [lambda row: row.pop("changed_files"), lambda row: row.update(changed_files=None),
                                    lambda row: row.update(changed_files=-1), lambda row: row.update(changed_files=True),
                                    lambda row: row.update(changed_files="2")],
                         ids=["absent", "none", "negative", "bool", "text"])
def test_a_last_pull_read_without_a_valid_changed_files_count_gives_f_for_a(change):
    """Finding 6: the pull request is still confirmed open at H, so an A that needs the count is F, not no record."""
    table = failed_test()
    first_read = table[PULL]

    def last(n):
        later = dict(first_read)
        if n > 1:
            change(later)
        return later

    table[PULL] = last
    cause, _ = read(table)

    assert cause is not None and cause.case is Case.F


def test_a_last_pull_read_lacking_a_field_no_case_needs_still_confirms_the_pull():
    """Finding 6, positive control: C needs only the pull request's identity, state, head and base."""
    table = cancelled_gate()
    del table[PULL]["changed_files"], table[PULL]["mergeable"]
    assert case_of(table) is Case.C


@pytest.mark.parametrize("first_value, last_value, case", [
    (True, True, Case.D), (None, True, Case.D), (True, False, Case.F), (False, True, Case.F), (True, None, Case.F),
    (None, None, Case.F), (False, False, Case.F)])
def test_d_takes_the_exact_boolean_of_the_last_pull_read_and_refuses_two_that_conflict(first_value, last_value, case):
    """Finding 7: ``mergeable`` is a lazy value: null settling is not a change, true then false is a conflict, and
    the last read's value is the one D needs (true)."""
    table = no_check()
    first_read = table[PULL]
    table[PULL] = lambda n: {**first_read, "mergeable": first_value if n == 1 else last_value}

    assert case_of(table) is case


# ---------------------------------------------------------------------------------------------------------------------
# What is never read, and what never leaves


def test_nothing_is_read_that_no_case_needs_and_nothing_is_written():
    for table, expected in ((no_check(), [CHECKS, RUNS, PULL, MAIN, PULL]), (doubled(), [CHECKS, RUNS, PULL]),
                            (cancelled_gate(), [CHECKS, RUNS, JOBS, NOTES(900), RUNS, PULL])):
        cause, hub = read(table)
        assert hub.paths() == expected and {call[0] for call in hub.calls} == {"GET"}


def test_a_stand_in_without_the_projection_is_refused_by_the_reader_not_trusted():
    class Plain:
        def request(self, method, path, *, query=None, body=None):
            raise AssertionError("the reader asks for the classification projection")

    assert read_cause(Plain(), REPO, head=HEAD, names=[GATE], number=41, base=BASE, proven=True,
                      elapsed=0, threshold=1200) is None


# ---------------------------------------------------------------------------------------------------------------------
# Round 3: the review's findings 2 to 7 and 10, through the reader


def run_row(ident=700, status="completed", conclusion="cancelled", attempt=1):
    return {"id": ident, "head_sha": HEAD, "status": status, "conclusion": conclusion, "run_attempt": attempt}


def listed(*rows):
    return {"total_count": len(rows), "workflow_runs": list(rows)}


def jobs_of_run(ident, *rows):
    return f"{P}/actions/runs/{ident}/jobs", {"total_count": len(rows), "jobs": list(rows)}


def replaced_jobs(table):
    table[JOBS] = {"total_count": 1, "jobs": [job(950, GATE, "cancelled", [SETUP, (VERDICT, "cancelled")], attempt=2)]}
    table[CHECKRUN(950)], table[NOTES(950)] = check(950, GATE, "cancelled"), ([], False)


ASSEMBLY_FAULTS = {
    "jobs_500": lambda table: table.update({JOBS: 500}),
    "annotations_403": lambda table: table.update({NOTES(900): 403}),
    "job_attempt_moved": lambda table: table[JOBS]["jobs"][0].update(run_attempt=2),
    "replacement_job_and_check_ids": replaced_jobs,
}


@pytest.mark.parametrize("fault", sorted(ASSEMBLY_FAULTS))
def test_a_workflow_attempt_that_moves_while_the_jobs_are_read_gives_no_cause_whether_or_not_they_assemble(fault):
    """Finding 2: the first listing shows attempt 1 and the jobs already show attempt 2 (or cannot be read at all);
    the workflow list is read again after that work whatever it gave, and the moved attempt is stale: no cause."""
    table = cancelled_gate()
    ASSEMBLY_FAULTS[fault](table)
    table[RUNS] = pages(listed(run_row()), listed(run_row(attempt=2)))
    cause, hub = read(table)

    assert cause is None and hub.paths().count(RUNS) == 2


@pytest.mark.parametrize("fault", sorted(ASSEMBLY_FAULTS))
def test_the_last_two_reads_of_every_f_after_job_work_are_the_workflow_list_and_the_pull(fault):
    """Finding 2, outcome (e): the attempt did not move and the job facts are unusable: F, but only after the
    workflow list was read again and the pull request confirmed open at H."""
    table = cancelled_gate()
    ASSEMBLY_FAULTS[fault](table)
    cause, hub = read(table)

    assert cause is not None and cause.case is Case.F and hub.paths()[-2:] == [RUNS, PULL]


@pytest.mark.parametrize("active, waits", [
    (run_row(701, "in_progress", None), True), (run_row(701, "queued", None), True),
    (run_row(701, "waiting", None), True), (run_row(701, "IN_PROGRESS", None), False),
    (run_row(701, "in_progress", "cancelled"), False), (run_row(701, "in_progress", "success"), False),
    (run_row(701, "queued", "cancelled"), False), (run_row(701, "weird", None), False),
    (run_row(701, "completed", None), False), (run_row(701, "completed", "weird"), False),
], ids=["in_progress", "queued", "waiting", "uppercase", "in_progress_cancelled", "in_progress_success",
        "queued_cancelled", "unknown_status", "completed_without_conclusion", "completed_unknown_conclusion"])
def test_only_a_workflow_with_an_exact_active_pair_makes_a_cancelled_check_wait(active, waits):
    """Finding 3: the wait is proven by exact status and conclusion values; a malformed or contradictory pair is not
    proof of it: F with the pull request confirmed open, not a no-event exit that holds the head's record back."""
    table = cancelled_gate()
    table[RUNS] = listed(run_row(), active)
    cause, hub = read(table)

    assert (cause is None and PULL not in hub.paths()) if waits else (cause is not None and cause.case is Case.F)


SIBLINGS = {
    "completed_cancelled": ({}, None),
    "in_progress_cancelled": ({"status": "in_progress"}, Case.F),
    "queued_cancelled": ({"status": "queued"}, Case.F),
    "uppercase_status": ({"status": "COMPLETED"}, Case.F),
    "status_missing": ({"status": None}, Case.F),
    "unknown_conclusion": ({"conclusion": "weird"}, Case.F),
}


@pytest.mark.parametrize("patch", sorted(SIBLINGS))
def test_a_sibling_job_proves_the_wait_only_as_a_completed_cancelled_job(patch):
    """Finding 3: a failed gate, a valid active run and a sibling job that carries the cancelled conclusion: the
    wait stands only for a sibling whose status is exactly completed."""
    changed, expected = SIBLINGS[patch]
    sibling = {**job(901, "lint", "cancelled", [SETUP, ("Run lint", "cancelled")]), **changed}
    table = scene([job(900, GATE, "failure", [SETUP, (VERDICT, "failure")]), sibling],
                  checks=[check(900, GATE, "failure")], runs=[run_row(), run_row(701, "queued", None)])
    cause = read(table)[0]

    assert (cause is None) if expected is None else (cause is not None and cause.case is expected)


@pytest.mark.parametrize("failure", FAILURES, ids=FAILURE_IDS)
@pytest.mark.parametrize("path", [NOTES(900), NOTES(901)], ids=["gate", "sibling"])
def test_an_annotation_that_cannot_be_read_does_not_turn_a_proven_wait_into_f(path, failure):
    """Finding 4: the failed gate, its completed cancelled sibling and the active run decide the wait before any
    annotation is needed; no annotation or check run answer is asked for, so none can discard the evidence."""
    table = scene([job(900, GATE, "failure", [SETUP, (VERDICT, "failure")]),
                   job(901, "lint", "cancelled", [SETUP, ("Run lint", "cancelled")])],
                  checks=[check(900, GATE, "failure")], runs=[run_row(), run_row(701, "queued", None)])
    table[path] = failure
    cause, hub = read(table)

    assert cause is None
    assert not [seen for seen in hub.paths() if seen.endswith("/annotations") or seen.startswith(f"{P}/check-runs/")]


BASE_FAULTS = {
    "base_missing": lambda pull: pull.pop("base"),
    "base_null": lambda pull: pull.update(base=None),
    "base_not_a_map": lambda pull: pull.update(base="main"),
    "base_empty": lambda pull: pull.update(base={}),
    "sha_null": lambda pull: pull.update(base={"sha": None}),
    "sha_int": lambda pull: pull.update(base={"sha": 5}),
    "sha_short": lambda pull: pull.update(base={"sha": "xyz"}),
    "sha_uppercase": lambda pull: pull.update(base={"sha": BASE.upper()}),
}


@pytest.mark.parametrize("fault", sorted(BASE_FAULTS))
def test_a_final_pull_that_confirms_h_open_but_has_no_valid_base_gives_f(fault):
    """Finding 5: number, state and head match, only the base evidence is unavailable: F, not a no-event exit."""
    table = cancelled_gate()
    BASE_FAULTS[fault](table[PULL])
    cause, hub = read(table)

    assert cause is not None and cause.case is Case.F and hub.paths()[-1] == PULL


def faulted_later_read(first_read, fault):
    later = copy.deepcopy(first_read)
    BASE_FAULTS[fault](later)
    return later


@pytest.mark.parametrize("fault", sorted(BASE_FAULTS))
def test_a_final_pull_without_a_valid_base_after_an_earlier_valid_one_gives_f_for_a_and_d(fault):
    for table in (failed_test(), no_check()):
        first_read = table[PULL]
        table[PULL] = lambda n, first_read=first_read: first_read if n == 1 else faulted_later_read(first_read, fault)
        cause = read(table)[0]
        assert cause is not None and cause.case is Case.F


@pytest.mark.parametrize("change, observed, case", [
    ({}, (), Case.C), ({}, (BASE,), Case.C), ({"base": {"sha": OTHER}}, (BASE,), None),
    ({"base": {"sha": OTHER}}, (), Case.C), ({"head": {"sha": None}}, (), None), ({"head": {"sha": OTHER}}, (), None),
    ({"state": "closed"}, (), None), ({"number": 42}, (), None), ({"state": "merged"}, (), None),
    ({"state": "closed", "base": {}}, (), None), ({"head": {"sha": OTHER}, "base": {}}, (), None),
    ({"number": 42, "base": None}, (), None),
], ids=["same_base", "same_base_observed", "other_base_observed", "other_base_unobserved", "head_masked", "head_other",
        "closed", "number_other", "state_unknown", "closed_without_base", "head_other_without_base",
        "number_other_without_base"])
def test_a_final_pull_that_is_not_open_at_h_or_whose_base_moved_gives_no_cause(change, observed, case):
    """Finding 5, the controls: a confirmed different base (against one the delivery observed), or a final pull that
    does not confirm the pull request open at H, writes nothing; the identity is judged before the base."""
    table = cancelled_gate()
    table[PULL] = {**table[PULL], **change}
    cause = read(table, observed=observed)[0]

    assert (cause is None) if case is None else (cause is not None and cause.case is case)


def test_a_count_of_changed_files_that_differs_between_the_pull_reads_leaves_a_missing_check_with_f():
    """Finding 6: a disagreement of the count between two reads of a pull request that stayed open at H on its base is
    a conflict of the evidence, not a change of the pull request: F (the failed-test world is the existing test)."""
    table = no_check()
    first_read = table[PULL]
    table[PULL] = lambda n: first_read if n == 1 else {**first_read, "changed_files": 3}
    cause = read(table)[0]

    assert cause is not None and cause.case is Case.F
    assert case_of(no_check()) is Case.D


RERUN = f"{P}/actions/runs/701/jobs"


@pytest.mark.parametrize("first, again", [
    ([run_row()], [run_row(), run_row(701, conclusion="success")]),
    ([run_row(), run_row(701, conclusion="success")], [run_row()]),
    ([run_row()], [run_row(701, conclusion="success")]),
], ids=["a_run_added", "a_run_gone", "a_run_replaced"])
def test_a_workflow_list_that_differs_only_in_its_members_between_reads_gives_f(first, again):
    """Finding 6: one completed workflow more (total one to two), fewer, or another, the attempts unchanged and no run
    active: the lists disagree, the job facts are out, the pull request is still confirmed: F."""
    table = cancelled_gate()
    table[RUNS] = pages(listed(*first), listed(*again))
    table[RERUN] = {"total_count": 0, "jobs": []}
    cause, hub = read(table)

    assert cause is not None and cause.case is Case.F and hub.paths()[-2:] == [RUNS, PULL]


@pytest.mark.parametrize("first, again, case", [
    ([run_row()], [run_row(attempt=2), run_row(701, conclusion="success")], None),
    ([run_row()], [run_row(status="in_progress", conclusion=None)], None),
    ([run_row()], [run_row(conclusion="failure")], Case.F),
    ([run_row()], [run_row(), run_row(701, "in_progress", None)], None),
    ([run_row()], [run_row(), run_row(701, "queued", None)], None),
], ids=["attempt_moved_and_a_run_added", "status_moved", "conclusion_moved", "an_active_run_added",
        "a_queued_run_added"])
def test_a_workflow_that_moved_or_became_active_while_the_jobs_were_read_gives_no_cause(first, again, case):
    """A confirmed move of a run (its attempt), or a run that became active beside the cancellation (the wait), writes
    nothing. Round 4 finding 4 changed one expectation: a conclusion that differs between the two lists, with the run's
    id, head and attempt as they were and no run active, is a disagreement of the evidence, not a move: F."""
    table = cancelled_gate()
    table[RUNS] = pages(listed(*first), listed(*again))
    table[RERUN] = {"total_count": 0, "jobs": []}
    cause = read(table)[0]

    assert (cause is None) if case is None else (cause is not None and cause.case is case)


def test_a_job_id_that_two_completed_runs_both_list_is_a_conflict_not_c():
    """Finding 7: the cancelled required job's Actions job id is also claimed by a green job of another completed run
    of H, with another check run id: the listings conflict on its identity and run; F. Another id there is C."""
    def world(green_id, green_check):
        table = cancelled_gate()
        table[RUNS] = listed(run_row(), run_row(701, conclusion="success"))
        path, answer = jobs_of_run(701, job(green_id, "lint", "success", [SETUP, ("Run lint", "success")],
                                            run=701, check=green_check))
        table[path] = answer
        return table

    cause = read(world(900, 950))[0]
    assert cause is not None and cause.case is Case.F
    assert case_of(world(901, 951)) is Case.C


@pytest.mark.parametrize("detail", [lacking("name"), setting("name", None)], ids=["absent", "null"])
def test_a_check_run_detail_without_a_name_still_gives_its_count(detail):
    """Finding 10: the detail's id, head and count are enough to read the annotations: the job and the named check
    were joined by name already. Only a name that conflicts is refused (the fault table's checkrun_name_other)."""
    table = uncounted(cancelled_gate())
    detail(table[CHECKRUN(900)])
    cause, hub = read(table)

    assert cause is not None and cause.case is Case.C and CHECKRUN(900) in hub.paths()


# ---------------------------------------------------------------------------------------------------------------------
# Round 3 sweep (point 40b): the reads and fields of cases A, B, D and E, one fault at a time, as the fault table above
# does for C


OTHER_WORLDS = {
    # world: (builder, required names, its case, the call that reads the pull request last, its reads in order)
    "A": (failed_test, (GATE,), Case.A, 2, [(CHECKS, 1), (RUNS, 1), (JOBS, 1), (NOTES(900), 1), (CHECKRUN(901), 1),
                                            (NOTES(901), 1), (PULL, 1), (FILES, 1), (RUNS, 2)]),
    "B": (no_step_job, ("quality",), Case.B, 1, [(CHECKS, 1), (RUNS, 1), (JOBS, 1), (NOTES(900), 1), (RUNS, 2)]),
    "D": (no_check, (GATE,), Case.D, 2, [(CHECKS, 1), (RUNS, 1), (PULL, 1), (MAIN, 1)]),
    "E": (doubled, (GATE,), Case.E, 1, [(CHECKS, 1), (RUNS, 1)]),
}
OTHER_READS = [pytest.param(world, path, at, id=f"{world}-{path.replace(P + '/', '').replace('/', '_')}-{at}")
               for world, (*_, reads) in OTHER_WORLDS.items() for path, at in reads]


@pytest.mark.parametrize("failure", FAILURES, ids=FAILURE_IDS)
@pytest.mark.parametrize("world, path, at", OTHER_READS)
def test_the_single_failure_of_any_read_of_a_b_d_and_e_gives_f_while_the_open_pull_at_h_is_confirmed(
        world, path, at, failure):
    build, names, case, _, _ = OTHER_WORLDS[world]
    assert case_of(build(), names=names) is case
    table = build()
    good = table[path]
    table[path] = lambda n: failure if n == at else good
    cause, hub = read(table, names=names)

    assert cause is not None and cause.case is Case.F
    assert hub.paths()[-1] == PULL


@pytest.mark.parametrize("failure", FAILURES, ids=FAILURE_IDS)
@pytest.mark.parametrize("world", sorted(OTHER_WORLDS))
def test_a_last_pull_read_that_fails_gives_no_cause_for_a_b_d_and_e(world, failure):
    build, names, _, last, _ = OTHER_WORLDS[world]
    table = build()
    good = table[PULL]
    table[PULL] = lambda n: failure if n == last else good

    assert read(table, names=names)[0] is None


OTHER_MUTATIONS = {
    "A_check_status_uppercase": ("A", CHECKS, first("check_runs", setting("status", "COMPLETED")), Case.F),
    "A_run_conclusion_unknown": ("A", RUNS, first("workflow_runs", setting("conclusion", "weird")), Case.F),
    "A_sibling_status_uppercase": ("A", JOBS, lambda d: d["jobs"][1].update(status="COMPLETED"), Case.F),
    "A_sibling_conclusion_unknown": ("A", JOBS, lambda d: d["jobs"][1].update(conclusion="weird"), Case.F),
    "A_sibling_steps_missing": ("A", JOBS, lambda d: d["jobs"][1].update(steps=None), Case.F),
    "A_sibling_step_in_progress": ("A", JOBS, lambda d: d["jobs"][1]["steps"][1].update(status="in_progress"), Case.F),
    "A_note_title_missing": ("A", NOTES(901), lambda d: d[0][0].update(title=None), Case.F),
    "A_note_level_missing": ("A", NOTES(901), lambda d: d[0][1].update(level=None), Case.F),
    "A_note_message_not_a_string": ("A", NOTES(901), lambda d: d[0][1].update(message=5), Case.F),
    "A_file_name_missing": ("A", FILES, lambda d: d[0][0].pop("filename"), Case.F),
    "A_file_name_not_a_string": ("A", FILES, lambda d: d[0][0].update(filename=5), Case.F),
    "A_file_previous_name_not_a_string": ("A", FILES, lambda d: d[0][0].update(previous_filename=5), Case.F),
    "A_pull_base_missing": ("A", PULL, lacking("base"), Case.F),
    "A_pull_changed_files_negative": ("A", PULL, setting("changed_files", -1), Case.F),
    "A_pull_changed_files_short": ("A", PULL, setting("changed_files", 3), Case.F),
    "B_job_steps_missing": ("B", JOBS, first("jobs", setting("steps", None)), Case.F),
    "B_job_status_missing": ("B", JOBS, first("jobs", setting("status", None)), Case.F),
    "B_job_name_other": ("B", JOBS, first("jobs", setting("name", "other")), Case.F),
    "B_note_title_missing": ("B", NOTES(900), lambda d: d[0][0].update(title=None), Case.F),
    "B_note_level_missing": ("B", NOTES(900), lambda d: d[0][0].update(level=None), Case.F),
    "B_check_conclusion_unknown": ("B", CHECKS, first("check_runs", setting("conclusion", "weird")), Case.F),
    "B_run_status_uppercase": ("B", RUNS, first("workflow_runs", setting("status", "COMPLETED")), Case.F),
    "D_main_sha_short": ("D", MAIN, setting("object", {"sha": "abc"}), Case.F),
    "D_main_object_missing": ("D", MAIN, lacking("object"), Case.F),
    "D_pull_mergeable_text": ("D", PULL, setting("mergeable", "yes"), Case.F),
    "D_pull_base_not_text": ("D", PULL, setting("base", {"sha": 5}), Case.F),
    "D_pull_base_missing": ("D", PULL, lacking("base"), Case.F),
    "D_pull_state_unknown": ("D", PULL, setting("state", "merged"), None),
    "D_pull_head_other": ("D", PULL, setting("head", {"sha": OTHER}), None),
    "E_check_suite_missing": ("E", CHECKS, first("check_runs", setting("check_suite", {"id": None})), Case.F),
    "E_second_conclusion_unknown": ("E", CHECKS, lambda d: d["check_runs"][1].update(conclusion="weird"), Case.F),
    "E_second_status_uppercase": ("E", CHECKS, lambda d: d["check_runs"][1].update(status="COMPLETED"), Case.F),
    "E_second_status_in_progress": ("E", CHECKS, lambda d: d["check_runs"][1].update(status="in_progress"), Case.F),
    "E_second_id_repeated": ("E", CHECKS, lambda d: d["check_runs"][1].update(id=900), Case.F),
    "E_second_name_other": ("E", CHECKS, lambda d: d["check_runs"][1].update(name="quality"), Case.F),
    "E_run_status_unknown": ("E", RUNS, first("workflow_runs", setting("status", "paused")), Case.F),
    "E_pull_base_missing": ("E", PULL, lacking("base"), Case.F),
    "E_pull_state_closed": ("E", PULL, setting("state", "closed"), None),
}


@pytest.mark.parametrize("name", sorted(OTHER_MUTATIONS))
def test_a_needed_field_of_case_a_b_d_or_e_that_is_missing_invalid_or_in_conflict_gives_f_or_no_record(name):
    world, path, change, expected = OTHER_MUTATIONS[name]
    build, names, case, _, _ = OTHER_WORLDS[world]
    table = build()
    change(table[path])

    assert case_of(build(), names=names) is case
    assert case_of(table, names=names) is expected


@pytest.mark.parametrize("damage", [
    lambda row: row.update(status=None), lambda row: row.update(status="COMPLETED"),
    lambda row: row.update(status="queued"), lambda row: row.update(conclusion=None),
    lambda row: row.update(conclusion="weird"), lambda row: row.update(conclusion=5),
], ids=["status_null", "status_uppercase", "status_unfinished_with_a_conclusion", "conclusion_null",
        "conclusion_unknown", "conclusion_not_text"])
def test_the_status_and_conclusion_of_an_older_suite_row_decide_nothing_through_the_reader(damage):
    """Finding 9 through the reader: two completed matches of the newest suite are E whatever the pair of an
    older suite's row is; the row still has an id, the name, the head and a suite."""
    table = doubled()
    table[CHECKS] = {"total_count": 3, "check_runs": [check(899, GATE, "failure", suite=4), check(900, GATE, "success"),
                                                      check(901, GATE, "failure")]}
    damage(table[CHECKS]["check_runs"][0])

    assert case_of(table) is Case.E


# ---------------------------------------------------------------------------------------------------------------------
# The delivery pass (points 25, 26, 36, 37): the real transport, GitHub as a table


@pytest.fixture
def causes(runs, monkeypatch):
    """The review cards world with H's workflow runs, whose table also answers each read of the reader: the jobs of
    each run (gh["jobs"], a run's number to its jobs), their annotations (gh["notes"], a job's id), the pull
    request's files, main and the pull request's base, changed files and mergeability. The setting is off until
    :func:`mode` says otherwise."""
    kb, root, repo, gh = runs
    from hermes_cli import kanban_delivery_github as transport

    table = transport._exchange
    gh.update(jobs={}, notes={}, files=[{"filename": "docs/a.md"}, {"filename": "src/b.py"}], main=BASE, counts=None,
              pull={"base": {"sha": BASE}, "changed_files": 2, "mergeable": True})

    def exchange(method, target, authorization, payload=None):
        path, query = urlsplit(target).path, parse_qs(urlsplit(target).query)
        found = [j for jobs in gh["jobs"].values() for j in jobs]
        mine = None
        if method == "GET" and path.endswith("/jobs") and path.startswith(f"{P}/actions/runs/"):
            jobs = gh["jobs"].get(int(path.split("/")[-2]))
            raw = [{**{k: v for k, v in j.items() if k != "check_run_id" and not (k == "run_attempt" and v is None)},
                    **({"check_run_url": f"https://{transport.API_HOST}/repos/{REPO}/check-runs/{j['check_run_id']}"}
                       if j["check_run_id"] is not None else {})}
                   for j in jobs or ()]
            mine = (200, {"total_count": len(raw), "jobs": raw}, False) if jobs is not None else (404, None, False)
        elif method == "GET" and path == f"{P}/pulls/41/files":
            mine = (200, gh["files"], False)
        elif method == "GET" and path == f"{P}/git/ref/heads/main":
            mine = (200, {"ref": "refs/heads/main", "object": {"sha": gh["main"]}}, False)
        elif method == "GET" and path.startswith(f"{P}/check-runs/"):
            ident = int(path.split("/")[5])
            listed = gh["notes"].get(ident, [])
            row = next((j for j in found if joined(j) == ident), None)
            if path.endswith("/annotations"):
                mine = (200, [{"title": n["title"], "message": n["message"], "annotation_level": n["level"]}
                              for n in listed], False)
            elif row is not None:
                mine = (200, check(ident, row["name"], row["conclusion"], suite=OLDER, count=len(listed),
                                   head=gh["head"]), False)
        if mine is None:
            answer = table(method, target, authorization, payload)
            if method == "GET" and path.endswith("/check-runs") and gh["counts"] is not None and answer[0] == 200:
                rows = [{**row, "output": {"annotations_count": gh["counts"].get(row["id"])}}  # the named page's counts
                        for row in answer[1]["check_runs"]]
                answer = (200, {**answer[1], "check_runs": rows}, *answer[2:])
            return answer
        gh["calls"].append((method, path))
        gh["queries"].append((path, query))
        if gh["each"]:
            gh["each"]()
        if gh["move_after"] and path.endswith(gh["move_after"]):  # the pull request moves on while its facts are read
            gh["pull_head"] = "f" * 40
        return mine

    monkeypatch.setattr(transport, "_exchange", exchange)
    return kb, root, repo, gh


def mode(root, value="record", *, home=None):
    """Write the configuration with delivery on and ``kanban.delivery.outside_cause`` set to ``value``;
    ``None`` writes no such key."""
    line = "" if value is None else f"    outside_cause: {json.dumps(value)}\n"
    ((home or root) / "config.yaml").write_text(f"kanban:\n  delivery:\n    enabled: true\n{line}", encoding="utf-8")


def lone_gate(gh, head, *, workflows="completed"):
    """The first acceptance input: the required check on H is the cancelled lone job of run 700, whose steps are
    set up, then the verdict, and every workflow run of H is ``workflows``."""
    gh["copies"] = [("completed", "cancelled", OLDER)]
    gh["runs"] = [{"status": workflows, "conclusion": "cancelled" if workflows == "completed" else None,
                   "run_attempt": 1}]
    gh["jobs"] = {700: [job(900, GATE, "cancelled", [SETUP, (VERDICT, "cancelled")], head=head)]}


def waits(kb, tid):
    return [payload for kind, payload in _events(kb, tid) if kind == "delivery_review_waiting"]


def causes_of(kb, tid):
    return [payload for payload in waits(kb, tid) if payload["code"] == "ci_cause"]


def fresh_pass(kb, gh, tid, ticks=1):
    """The open row's pass from a clean slate: its waiting records are cleared, then it is reviewed ``ticks`` times.
    Returns the records and the calls of the passes."""
    _raw(kb.kanban_db_path(), "DELETE FROM task_events WHERE task_id = ? AND kind = 'delivery_review_waiting'", tid)
    gh["calls"].clear()
    gh["queries"].clear()
    for _ in range(ticks):
        _tick(kb)
    return [(p["code"], p.get("case")) for p in waits(kb, tid)], list(gh["calls"])


def calls_of_a_pass(kb, gh):
    gh["calls"].clear()
    _tick(kb)
    return list(gh["calls"])


CAUSE_READS = {("GET", f"{P}/actions/runs/700/jobs"), ("GET", f"{P}/check-runs/900"), ("GET", f"{P}/check-runs/900/annotations"),
               ("GET", f"{P}/actions/runs")}


def test_the_first_acceptance_input_is_c_through_transport_reader_and_delivery_under_a_workers_environment(causes, monkeypatch):
    """A sole cancelled required job with every workflow completed: the transport answers each bounded read, the
    reader's facts reach the classifier and the delivery pass records C once for H, as a worker the dispatcher
    started would (its board, its file and its task pinned, a profile home of its own with the setting on)."""
    kb, root, repo, gh = causes
    tid, head = _ready(causes)
    lone_gate(gh, head)
    profile = root / "profiles" / IMPLEMENTER
    profile.mkdir(parents=True)
    mode(root, "record", home=profile)
    for name, value in (("HERMES_KANBAN_DB", str(kb.kanban_db_path())), ("HERMES_KANBAN_BOARD", "default"),
                        ("HERMES_KANBAN_TASK", tid), ("HERMES_HOME", str(profile))):
        monkeypatch.setenv(name, value)

    _tick(kb)

    assert [(p["code"], p.get("case")) for p in waits(kb, tid)] == [("red_check_waiting", None), ("ci_cause", "C")]
    assert causes_of(kb, tid)[0]["head"] == head and causes_of(kb, tid)[0]["ids"]["check_runs"] == [900]
    assert {call[0] for call in gh["calls"]} == {"GET"} and set(gh["steps"]) == {"read_checks"}
    assert all(call[0] == "GET" for call in gh["calls"])


@pytest.mark.parametrize("bound, case", [
    ({"base_commit": BASE, "base_is_ancestor": True}, "A"),
    ({"base_commit": BASE, "base_is_ancestor": False}, "F"),
    ({"base_commit": BASE, "base_is_ancestor": "true"}, "F"),
    ({"base_commit": BASE}, "F"),
    ({"base_commit": OTHER, "base_is_ancestor": True}, "F"),
])
def test_a_failed_test_outside_the_changed_paths_is_a_only_on_the_deliverys_ancestry_proof(causes, bound, case):
    """A through the transport, the reader and the delivery pass: the newest delivery_bound record of H is the
    delivery's proof, and it counts only when its base is the pull request's base and base_is_ancestor is true."""
    kb, root, repo, gh = causes
    tid, head = _ready(causes)
    gh["copies"] = [("completed", "failure", OLDER)]
    gh["runs"] = [{"status": "completed", "conclusion": "failure", "run_attempt": 1}]
    gh["jobs"] = {700: [job(900, GATE, "failure", [SETUP, (VERDICT, "failure")], head=head),
                        job(901, SLICE, "failure", [SETUP, ("Run tests (slice 3/12)", "failure")], head=head)]}
    gh["notes"] = {901: [note("Failed test", "count 1", "notice"), note("Failed test", "tests/test_x.py::test_a", "failure")]}
    conn = kb.connect()
    try:
        with kb.write_txn(conn):
            kb._append_event(conn, tid, "delivery_bound", {"source_task_id": tid, "head": head, **bound})
    finally:
        conn.close()
    mode(root, "record")

    _tick(kb)

    assert [(p["code"], p.get("case")) for p in waits(kb, tid)] == [("red_check_waiting", None), ("ci_cause", case)]
    assert {call[0] for call in gh["calls"]} == {"GET"} and set(gh["steps"]) == {"read_checks"}
    if case == "A":
        assert causes_of(kb, tid)[0]["ids"]["jobs"] == [900, 901]


def test_an_active_workflow_beside_the_lone_cancelled_job_is_a_wait_not_a_cause(causes):
    kb, root, repo, gh = causes
    tid, head = _ready(causes)
    lone_gate(gh, head, workflows="in_progress")
    mode(root, "record")

    for _ in range(3):
        _tick(kb)

    assert waits(kb, tid) == [] and _cards(kb) == [] and _state(kb, head) == "open"


@pytest.mark.parametrize("value", [None, "off", "", "bogus", "RECORD", "Record", " record", 1, True, ["record"], {"a": 1}],
                         ids=["absent", "off", "empty", "unknown", "upper", "title", "padded", "int", "bool", "list", "map"])
def test_a_setting_that_is_off_absent_or_invalid_leaves_the_pass_as_it_was(causes, value):
    """With the setting not exactly record or act, the pass records and reads what it did before this change."""
    kb, root, repo, gh = causes
    tid, head = _ready(causes)
    lone_gate(gh, head)
    mode(root, "off")
    baseline = fresh_pass(kb, gh, tid)

    mode(root, value)
    traced = fresh_pass(kb, gh, tid)

    assert traced == baseline and baseline[0] == [("red_check_waiting", None)]
    assert not CAUSE_READS & {call for call in baseline[1] if call[1] != f"{P}/actions/runs/700/jobs"} - {("GET", RUNS)}


@pytest.mark.parametrize("value", ["record", "act"])
def test_record_and_act_record_one_cause_per_head_however_often_the_row_is_reviewed(causes, value):
    kb, root, repo, gh = causes
    tid, head = _ready(causes)
    lone_gate(gh, head)
    mode(root, value)

    for _ in range(4):
        _tick(kb)

    assert [(p["code"], p.get("case")) for p in waits(kb, tid)] == [("red_check_waiting", None), ("ci_cause", "C")]
    recorded = calls_of_a_pass(kb, gh)
    mode(root, "off")
    assert recorded == calls_of_a_pass(kb, gh)  # a head with its cause recorded is read as with the setting off
    assert len(causes_of(kb, tid)) == 1


def test_a_doubled_required_check_is_recorded_as_e_with_its_ids(causes):
    kb, root, repo, gh = causes
    tid, head = _ready(causes)
    gh["copies"] = [("completed", "success", OLDER), ("completed", "failure", OLDER)]
    gh["runs"] = [{"status": "completed", "conclusion": "success", "run_attempt": 1}]
    gh["jobs"] = {700: [job(900, GATE, "success", [SETUP], head=head)]}
    mode(root, "record")

    for _ in range(3):
        _tick(kb)

    assert [(p["code"], p.get("case")) for p in waits(kb, tid)] == [("ci_cause", "E")]
    assert _cards(kb) == [] and _state(kb, head) == "open"


@pytest.mark.parametrize("age, main, case", [(0, BASE, None), (1199, BASE, None), (1200, BASE, "D"), (5000, BASE, "D"),
                                             (1200, OTHER, "F")])
def test_a_missing_required_check_is_classified_only_after_the_publication_wait(causes, monkeypatch, age, main, case):
    """D: no required check on H. Until 1200 seconds after H's publication nothing is read for it and nothing is
    recorded; from then on the pull request, main and the clock are the facts: an open, mergeable pull request on
    the current main is D, one whose main moved is F."""
    kb, root, repo, gh = causes
    tid, head = _ready(causes)
    gh["copies"], gh["runs"], gh["main"] = [], [], main
    published = _raw(kb.kanban_db_path(), "SELECT created_at FROM task_events WHERE task_id = ? AND "
                     "kind = 'delivery_published'", tid)[0]["created_at"]
    from hermes_cli import kanban_delivery

    monkeypatch.setattr(kanban_delivery, "_now", lambda: published + age)
    mode(root, "record")

    _tick(kb)

    assert [p.get("case") for p in causes_of(kb, tid)] == ([] if case is None else [case])


def test_a_head_with_no_publication_record_is_classified_from_what_is_known(causes):
    kb, root, repo, gh = causes
    tid, head = _ready(causes)
    gh["copies"], gh["runs"] = [], []
    _raw(kb.kanban_db_path(), "DELETE FROM task_events WHERE task_id = ? AND kind = 'delivery_published'", tid)
    mode(root, "record")

    _tick(kb)

    assert [p.get("case") for p in causes_of(kb, tid)] == ["F"]


def test_a_green_required_check_reads_no_cause_and_records_none(causes):
    kb, root, repo, gh = causes
    tid, head = _ready(causes)
    gh["copies"] = [("completed", "success", OLDER)]
    mode(root, "record")

    _tick(kb)

    assert causes_of(kb, tid) == [] and len(_cards(kb)) == 1
    assert not CAUSE_READS & set(gh["calls"]) - {("GET", RUNS)}


def test_a_pull_request_that_moves_while_the_cause_is_read_records_no_cause(causes):
    kb, root, repo, gh = causes
    tid, head = _ready(causes)
    lone_gate(gh, head)
    gh["move_after"] = "/jobs"
    mode(root, "record")

    _tick(kb)

    assert causes_of(kb, tid) == []


def test_a_cause_that_cannot_be_inserted_leaves_the_red_record_and_the_pass_standing(causes):
    kb, root, repo, gh = causes
    tid, head = _ready(causes)
    lone_gate(gh, head)
    mode(root, "record")
    db = kb.kanban_db_path()
    _raw(db, "CREATE TRIGGER no_cause BEFORE INSERT ON task_events WHEN NEW.kind = 'delivery_review_waiting' AND "
             "json_extract(NEW.payload, '$.code') = 'ci_cause' BEGIN SELECT RAISE(ABORT, 'disk I/O error'); END")

    _tick(kb)

    assert [(p["code"], p.get("case")) for p in waits(kb, tid)] == [("red_check_waiting", None)]
    _raw(db, "DROP TRIGGER no_cause")
    _tick(kb)
    assert [(p["code"], p.get("case")) for p in waits(kb, tid)] == [("red_check_waiting", None), ("ci_cause", "C")]


def test_a_red_record_of_the_previous_version_gets_its_one_cause_and_stays_as_it_was(causes):
    """A head whose red_check_waiting the previous version recorded (it knew no ci_cause) gets one ci_cause and its
    old record is neither repeated nor changed."""
    kb, root, repo, gh = causes
    tid, head = _ready(causes)
    lone_gate(gh, head)
    _tick(kb)
    old = waits(kb, tid)
    mode(root, "record")

    for _ in range(3):
        _tick(kb)

    assert waits(kb, tid)[:1] == old and [p["code"] for p in waits(kb, tid)] == ["red_check_waiting", "ci_cause"]


def test_a_credential_in_an_annotation_never_reaches_the_classifier_or_the_record(causes):
    secret = "ghp_" + "A1b2C3d4E5f6G7h8I9j0" * 2
    kb, root, repo, gh = causes
    tid, head = _ready(causes)
    lone_gate(gh, head)
    gh["notes"] = {900: [{"title": "Failed test", "message": f"token {secret}", "level": "failure"}]}
    mode(root, "record")

    _tick(kb)

    assert secret not in json.dumps(_events(kb, tid)) and secret not in repr(gh["queries"])
    assert [p.get("case") for p in causes_of(kb, tid)] == ["F"]


def test_a_closed_pull_request_gets_no_cause(causes):
    kb, root, repo, gh = causes
    tid, head = _ready(causes)
    lone_gate(gh, head)
    gh["pull"] = {**gh["pull"], "state": "closed", "merged": False}
    mode(root, "record")

    _tick(kb)

    assert causes_of(kb, tid) == [] and _state(kb, head) != "open"


def test_a_new_head_has_its_own_cause_and_the_old_heads_stays_one(causes):
    kb, root, repo, gh = causes
    first, first_head = _ready(causes)
    lone_gate(gh, first_head)
    mode(root, "record")
    _tick(kb)
    second, second_head = _ready(causes, name="second")
    lone_gate(gh, second_head)

    for _ in range(3):
        _tick(kb)

    assert [p["head"] for p in causes_of(kb, first)] == [first_head]
    assert [p["head"] for p in causes_of(kb, second)] == [second_head]


def test_two_passes_racing_to_record_one_head_leave_one_event(causes):
    kb, root, repo, gh = causes
    tid, head = _ready(causes)
    row = _raw(kb.kanban_db_path(), "SELECT * FROM kanban_deliveries WHERE source_head = ?", head)[0]
    from hermes_cli import kanban_delivery

    start, outcomes = threading.Barrier(2), []

    def record():
        conn = kb.connect()
        try:
            start.wait()
            with kb.write_txn(conn):
                kanban_delivery._record_cause(conn, row, Cause(Case.C, {"check_runs": [900]}))
            outcomes.append("done")
        finally:
            conn.close()

    threads = [threading.Thread(target=record) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert outcomes == ["done", "done"] and len(causes_of(kb, tid)) == 1


@pytest.mark.parametrize("missing", ["delivery_bound", "delivery_published"])
def test_a_legacy_head_without_its_bound_base_or_publication_record_still_gets_one_cause(causes, missing):
    kb, root, repo, gh = causes
    tid, head = _ready(causes)
    lone_gate(gh, head)
    _raw(kb.kanban_db_path(), "DELETE FROM task_events WHERE task_id = ? AND kind = ?", tid, missing)
    mode(root, "record")

    for _ in range(2):
        _tick(kb)

    assert [p.get("case") for p in causes_of(kb, tid)] == ["C"]


def test_no_read_of_the_cause_runs_inside_a_write_transaction(causes):
    """Each request of the pass finds the board file free to write: GitHub is read outside every transaction."""
    kb, root, repo, gh = causes
    tid, head = _ready(causes)
    lone_gate(gh, head)
    mode(root, "record")
    locked = []

    def probe():
        raw = sqlite3.connect(str(kb.kanban_db_path()), timeout=0)
        try:
            raw.execute("BEGIN IMMEDIATE")
            raw.execute("ROLLBACK")
        except sqlite3.OperationalError as exc:
            locked.append(str(exc))
        finally:
            raw.close()

    gh["each"] = probe

    _tick(kb)

    assert locked == [] and len(causes_of(kb, tid)) == 1


# ---------------------------------------------------------------------------------------------------------------------
# Round 2 on the delivery pass: findings 4, 5, 8, 9 and 11 through the real transport, finding 13 at the reader


@pytest.mark.parametrize("message", [None, 7, "", "x" * 300, "é" * 10 + "\x00"],
                         ids=["none", "int", "empty", "long", "multibyte and NUL"])
def test_a_note_that_is_not_a_failed_tests_needs_no_message(message):
    """Finding 13: the B case reads a note's title; the message of any other note is neither kept nor asked for."""
    table = no_step_job()
    table[NOTES(900)] = ([{"title": "Payment required", "message": message, "level": "failure"}], False)

    assert case_of(table, names=("quality",)) is Case.B


@pytest.mark.parametrize("message", [None, 7])
def test_a_failed_test_note_without_its_message_text_gives_f_not_a(message):
    table = failed_test()
    table[NOTES(901)] = ([note("Failed test", "count 1", "notice"),
                          {"title": "Failed test", "message": message, "level": "failure"}], False)

    assert case_of(table) is Case.F


def test_a_failed_test_name_of_exactly_256_characters_is_whole_text_and_one_more_is_cut_text():
    stem = "tests/test_x.py::test_"
    name = stem + "a" * (256 - len(stem))
    assert len(name) == 256

    assert case_of(failed_test((name,))) is Case.A
    assert case_of(failed_test((name + "a",))) is Case.F


@pytest.mark.parametrize("counts, detail", [(None, True), ({900: 0}, False)], ids=["no count", "counted"])
def test_the_delivery_pass_reads_a_check_run_for_its_count_only_when_the_named_page_states_none(causes, counts, detail):
    """Finding 4 through the transport: the named page's annotations_count is the count, and the check run is read
    for it only when the page states none. Every call is a GET either way."""
    kb, root, repo, gh = causes
    tid, head = _ready(causes)
    lone_gate(gh, head)
    gh["counts"] = counts
    mode(root, "record")

    _tick(kb)

    assert [p.get("case") for p in causes_of(kb, tid)] == ["C"]
    assert (("GET", CHECKRUN(900)) in gh["calls"]) is detail and {call[0] for call in gh["calls"]} == {"GET"}


def test_a_base_that_moved_since_the_deliverys_own_pull_reads_records_no_cause_until_the_reads_agree(causes):
    """Finding 5: the delivery's reads of the pull request showed one base, the cause read's last read shows
    another, so the cause is not of what the decision saw: no record; a later pass whose reads all agree records."""
    kb, root, repo, gh = causes
    tid, head = _ready(causes)
    lone_gate(gh, head)
    mode(root, "record")

    def move():
        if gh["calls"][-1] == ("GET", JOBS):
            gh["pull"] = {**gh["pull"], "base": {"sha": OTHER}}

    gh["each"] = move
    _tick(kb)

    assert [(p["code"], p.get("case")) for p in waits(kb, tid)] == [("red_check_waiting", None)]
    gh["each"] = None
    _tick(kb)
    assert [(p["code"], p.get("case")) for p in waits(kb, tid)] == [("red_check_waiting", None), ("ci_cause", "C")]


def test_a_missing_check_whose_base_and_main_moved_since_the_deliverys_pull_read_records_no_cause(causes, monkeypatch):
    """Finding 5 for D: the pull request is on the current main at the cause read, which is the case D, but not on
    the base the delivery's own read showed; the next pass, whose reads all agree, records D."""
    kb, root, repo, gh = causes
    tid, head = _ready(causes)
    gh["copies"], gh["runs"] = [], []
    published = _raw(kb.kanban_db_path(), "SELECT created_at FROM task_events WHERE task_id = ? AND "
                     "kind = 'delivery_published'", tid)[0]["created_at"]
    from hermes_cli import kanban_delivery

    monkeypatch.setattr(kanban_delivery, "_now", lambda: published + 1200)
    mode(root, "record")

    def move():
        if gh["calls"][-1] == ("GET", RUNS):
            gh["pull"] = {**gh["pull"], "base": {"sha": OTHER}}
            gh["main"] = OTHER

    gh["each"] = move
    _tick(kb)

    assert waits(kb, tid) == []
    gh["each"] = None
    _tick(kb)
    assert [(p["code"], p.get("case")) for p in waits(kb, tid)] == [("ci_cause", "D")]


@pytest.mark.parametrize("swapped, case", [(True, "F"), (False, "C")], ids=["another check run", "the same check run"])
def test_a_cause_read_of_other_check_runs_than_the_decisions_is_f_and_of_the_same_is_c(causes, swapped, case):
    """Finding 8: the decision showed check run 900 (the older suite); the cause read shows 901 in a newer suite.
    The red record names 900, so a cause of 901 is not its cause: F. With the same check run the case is C."""
    kb, root, repo, gh = causes
    tid, head = _ready(causes)
    lone_gate(gh, head)
    if swapped:
        gh["jobs"] = {700: [job(901, GATE, "cancelled", [SETUP, (VERDICT, "cancelled")], head=head)]}
    mode(root, "record")

    def swap():
        reads = [call for call in gh["calls"] if call[1].startswith(f"{P}/commits/") and call[1].endswith("/check-runs")]
        if swapped and len(reads) == 2:
            gh["copies"] = [("completed", "cancelled", OLDER), ("completed", "cancelled", NEWER)]

    gh["each"] = swap
    _tick(kb)

    assert [p["check_runs"][0]["id"] for p in waits(kb, tid) if p["code"] == "red_check_waiting"] == [900]
    assert [p.get("case") for p in causes_of(kb, tid)] == [case]
    if case == "C":
        assert causes_of(kb, tid)[0]["ids"]["check_runs"] == [900]


def test_a_workflow_that_turns_active_during_the_cause_read_leaves_no_cause_until_all_are_completed(causes):
    """Finding 9 through the transport: the delivery's guard read every workflow completed, the cause read's own
    list shows one active beside the cancellation. The wait stands and nothing is recorded; a later pass that finds
    them all completed records C."""
    kb, root, repo, gh = causes
    tid, head = _ready(causes)
    lone_gate(gh, head)
    mode(root, "record")
    reads = []

    def active():
        if gh["calls"][-1] == ("GET", RUNS):
            reads.append(1)
            if len(reads) == 2:
                gh["runs"] = [{"status": "in_progress", "conclusion": None, "run_attempt": 1}]

    gh["each"] = active
    _tick(kb)

    assert causes_of(kb, tid) == [] and len(reads) >= 2  # the guard, the cause read, and the return step's own
    gh["each"] = None
    lone_gate(gh, head)
    _tick(kb)
    assert [p.get("case") for p in causes_of(kb, tid)] == ["C"]


@pytest.mark.parametrize("rename, case", [
    ({"status": "renamed"}, "F"),
    ({"status": "renamed", "previous_filename": "docs/old.md"}, "A"),
    ({"status": "renamed", "previous_filename": 7}, "F"),
    ({"status": "modified"}, "A"),
], ids=["renamed without its old path", "renamed with its old path", "old path not text", "not renamed"])
def test_a_renamed_file_row_without_its_previous_path_gives_f_through_the_transport(causes, rename, case):
    """Finding 11: a renamed row always carries previous_filename through the transport, None when GitHub gave none
    (or no text), and a changed-path list with such a row is not evidence for A."""
    kb, root, repo, gh = causes
    tid, head = _ready(causes)
    gh["copies"] = [("completed", "failure", OLDER)]
    gh["runs"] = [{"status": "completed", "conclusion": "failure", "run_attempt": 1}]
    gh["jobs"] = {700: [job(900, GATE, "failure", [SETUP, (VERDICT, "failure")], head=head),
                        job(901, SLICE, "failure", [SETUP, ("Run tests (slice 3/12)", "failure")], head=head)]}
    gh["notes"] = {901: [note("Failed test", "count 1", "notice"), note("Failed test", "tests/test_x.py::test_a", "failure")]}
    gh["files"] = [{"filename": "docs/a.md", **rename}, {"filename": "src/b.py"}]
    conn = kb.connect()
    try:
        with kb.write_txn(conn):
            kb._append_event(conn, tid, "delivery_bound", {"source_task_id": tid, "head": head, "base_commit": BASE,
                                                           "base_is_ancestor": True})
    finally:
        conn.close()
    mode(root, "record")

    _tick(kb)

    assert [p.get("case") for p in causes_of(kb, tid)] == [case]
    assert {call[0] for call in gh["calls"]} == {"GET"}


@pytest.mark.parametrize("message", ["x" * 300, "é" * 10 + "\x00", None, 7],
                         ids=["over the limit", "multibyte and NUL", "none", "not text"])
def test_a_note_of_another_title_whose_message_the_transport_withholds_leaves_the_cause_as_it_was(causes, message):
    """Finding 13 through the transport: a message the transport cannot pass whole (cut, absent, not text) is
    withheld as None, and only a Failed test note needs its message, so another note's message cannot turn a
    sole cancelled required job into F."""
    kb, root, repo, gh = causes
    tid, head = _ready(causes)
    lone_gate(gh, head)
    gh["notes"] = {900: [{"title": "Cancelled by the platform", "message": message, "level": "notice"}]}
    mode(root, "record")

    _tick(kb)

    assert [p.get("case") for p in causes_of(kb, tid)] == ["C"]


def test_a_failed_test_note_whose_message_the_transport_withholds_is_f_through_the_delivery(causes):
    kb, root, repo, gh = causes
    tid, head = _ready(causes)
    lone_gate(gh, head)
    gh["notes"] = {900: [{"title": "Failed test", "message": "x" * 300, "level": "failure"}]}
    mode(root, "record")

    _tick(kb)

    assert [p.get("case") for p in causes_of(kb, tid)] == ["F"]


# ---------------------------------------------------------------------------------------------------------------------
# Round 3: findings 1 and 8 through the real transport and the delivery pass


@pytest.mark.parametrize("attempt, case", [
    (None, "C"), (1, "C"), (True, "F"), (False, "F"), ("1", "F"), ("", "F"), (1.0, "F"), (1.5, "F"), ([1], "F"),
    (2, "F"), (0, "F"),
], ids=["absent", "matching_int", "true", "false", "text_1", "empty", "float_1", "float_1_5", "list", "other_int",
        "zero"])
def test_a_supplied_job_attempt_that_is_not_the_runs_integer_is_never_taken_for_an_absent_one(causes, attempt, case):
    """Finding 8, through the transport, the reader and the pass: an omitted attempt is no evidence and the cause is
    C; a supplied one that is Boolean, text, a float or another number is malformed evidence, and an integer that
    disagrees with the run is a conflict: F."""
    kb, root, repo, gh = causes
    tid, head = _ready(causes)
    lone_gate(gh, head)
    gh["jobs"][700][0]["run_attempt"] = attempt
    mode(root, "record")

    _tick(kb)

    assert [p.get("case") for p in causes_of(kb, tid)] == [case]


@pytest.mark.parametrize("fault", ["ABORT", "FAIL", "ROLLBACK"])
def test_a_cause_insert_fault_does_not_fail_the_pass_of_a_doubled_check(causes, caplog, fault):
    """Finding 1, the missing and doubled branch: an error of the ci_cause insert, even one that SQLite takes for
    the whole transaction, is the optional record's alone: the pass of the row neither fails nor is logged as not
    reviewed, and a later pass without the fault writes the one cause."""
    kb, root, repo, gh = causes
    tid, head = _ready(causes)
    gh["copies"] = [("completed", "success", OLDER), ("completed", "failure", OLDER)]
    gh["runs"] = [{"status": "completed", "conclusion": "success", "run_attempt": 1}]
    gh["jobs"] = {700: [job(900, GATE, "success", [SETUP], head=head)]}
    mode(root, "record")
    db = kb.kanban_db_path()
    _raw(db, "CREATE TRIGGER no_cause BEFORE INSERT ON task_events WHEN NEW.kind = 'delivery_review_waiting' AND "
             f"json_extract(NEW.payload, '$.code') = 'ci_cause' BEGIN SELECT RAISE({fault}, 'disk I/O error'); END")

    with caplog.at_level(logging.WARNING):
        _tick(kb)

    assert waits(kb, tid) == [] and not [r for r in caplog.records if "not reviewed" in r.getMessage()]
    _raw(db, "DROP TRIGGER no_cause")
    _tick(kb)
    assert [(p["code"], p.get("case")) for p in waits(kb, tid)] == [("ci_cause", "E")]


# ---------------------------------------------------------------------------------------------------------------------
# Round 4: defects 1 to 4 through the real transport, the reader and the delivery pass, in a worker's environment


def as_a_worker(kb, root, monkeypatch, tid, value="record"):
    """The environment of the first acceptance test: a profile home of its own with the setting on, and the board,
    its file and the task pinned as the dispatcher pins them for a worker."""
    profile = root / "profiles" / IMPLEMENTER
    profile.mkdir(parents=True)
    mode(root, value, home=profile)
    for name, setting in (("HERMES_KANBAN_DB", str(kb.kanban_db_path())), ("HERMES_KANBAN_BOARD", "default"),
                          ("HERMES_KANBAN_TASK", tid), ("HERMES_HOME", str(profile))):
        monkeypatch.setenv(name, setting)


def runs_read_after_the_jobs(gh, rows):
    """From the reader's read of a run's jobs on, every read of H's workflow runs lists ``rows``: its re-read."""
    def moved():
        if gh["calls"][-1] == ("GET", RUNS) and any(call[1].endswith("/jobs") for call in gh["calls"]):
            gh["runs"] = rows
    gh["each"] = moved


def annotation_reads(gh):
    return [call for call in gh["calls"] if call[1].endswith("/annotations")]


NOT_SENT = object()
ACTIVE, DONE = "in_progress", "completed"


@pytest.mark.parametrize("at", [2, 3], ids=["first list", "re-read only"])
@pytest.mark.parametrize("status, conclusion, cases", [
    (ACTIVE, NOT_SENT, ["F"]), (ACTIVE, 5, ["F"]), (ACTIVE, 0, ["F"]), (ACTIVE, -1, ["F"]),
    (ACTIVE, "c" * 257, ["F"]), (ACTIVE, True, ["F"]), (ACTIVE, "cancel\x00led", ["F"]), (ACTIVE, "é" * 10, ["F"]),
    (ACTIVE, "", ["F"]), (ACTIVE, None, []), (DONE, "cancelled", ["C"]),
], ids=["omitted", "integer", "zero", "negative", "over_limit", "bool", "nul", "multibyte", "empty", "explicit_null",
        "all_completed"])
def test_a_workflow_conclusion_that_is_no_explicit_null_never_stands_for_an_active_workflow_through_the_delivery(
        causes, monkeypatch, at, status, conclusion, cases):
    """Defect 1: the delivery's own guard read every workflow of H completed, then the reader's lists show one run
    ``status`` with a conclusion the projection could not pass on whole (omitted, an integer, over 256 characters,
    a Boolean, text with a NUL, text that is not a conclusion). Only an explicit null is an active workflow's: the
    wait stands for it and nothing is recorded; the others are refused, F with the pull request still open at H. All
    completed is C. ``at`` is the read of the list from which the row is shown: the reader's first, or only its
    re-read."""
    kb, root, repo, gh = causes
    tid, head = _ready(causes)
    lone_gate(gh, head)
    as_a_worker(kb, root, monkeypatch, tid)
    row = {"status": status, "run_attempt": 1, **({} if conclusion is NOT_SENT else {"conclusion": conclusion})}
    reads = []

    def shown():
        if gh["calls"][-1] == ("GET", RUNS):
            reads.append(1)
            if len(reads) >= at:
                gh["runs"] = [row]

    gh["each"] = shown
    _tick(kb)

    assert [p.get("case") for p in causes_of(kb, tid)] == cases
    assert [p["code"] for p in waits(kb, tid) if p["code"] != "ci_cause"] == ["red_check_waiting"]
    assert _state(kb, head) == "open" and _cards(kb) == []
    assert {call[0] for call in gh["calls"]} == {"GET"} and set(gh["steps"]) == {"read_checks"}


def beside_a_cancelled_sibling(gh, head, *, name=GATE, conclusion="failure"):
    """The required gate failed on H in completed run 700, beside a cancelled job of the same run that is no
    required check and no test slice (the return step reads a failed slice's annotations itself), while run 701 of H
    is still active. The job the gate's check joins is ``name`` and ``conclusion``."""
    gh["copies"] = [("completed", "failure", OLDER)]
    gh["runs"] = [{"status": DONE, "conclusion": "failure", "run_attempt": 1},
                  {"status": ACTIVE, "conclusion": None, "run_attempt": 1}]
    gh["jobs"] = {700: [job(900, name, conclusion, [SETUP, (VERDICT, conclusion)], head=head),
                        job(901, "docs / lint", "cancelled", [SETUP], head=head)]}


@pytest.mark.parametrize("joined_job, cases", [
    ({}, []),
    ({"name": "Renamed gate"}, ["F"]),
    ({"name": ""}, ["F"]),
    ({"name": "Ünï gate"}, ["F"]),
    ({"name": GATE + "\x00"}, ["F"]),
    ({"name": None}, ["F"]),
    ({"conclusion": "success"}, ["F"]),
    ({"conclusion": "cancelled"}, ["F"]),
    ({"conclusion": "timed_out"}, ["F"]),
    ({"conclusion": None}, ["F"]),
], ids=["matched", "name", "empty_name", "multibyte_name", "nul_name", "missing_name", "conclusion_success",
        "conclusion_cancelled", "conclusion_timed_out", "missing_conclusion"])
def test_a_cancelled_sibling_proves_a_wait_only_through_a_job_joined_to_the_failed_check_by_name_and_conclusion(
        causes, monkeypatch, joined_job, cases):
    """Defect 2: the failed gate and a cancelled sibling job sit in completed run 700 and run 701 is active. When the
    job the gate's check joins is that check's exact name and conclusion, the cancelled sibling proves the wait: no
    record, and no annotation read. A job of another name or conclusion is a join that does not hold: it proves
    nothing, and the failed gate is F on the open pull request."""
    kb, root, repo, gh = causes
    tid, head = _ready(causes)
    beside_a_cancelled_sibling(gh, head, **joined_job)
    as_a_worker(kb, root, monkeypatch, tid)

    for _ in range(2):
        _tick(kb)

    assert [p.get("case") for p in causes_of(kb, tid)] == cases
    assert [p["code"] for p in waits(kb, tid) if p["code"] != "ci_cause"] == ["red_check_waiting"]
    assert annotation_reads(gh) == []
    assert _state(kb, head) == "open" and _cards(kb) == []


@pytest.mark.parametrize("claimed, case", [(951, "F"), (962, "C")], ids=["duplicate", "distinct"])
def test_a_check_run_that_two_completed_runs_job_lists_both_claim_is_f_though_no_required_check_is_it(
        causes, monkeypatch, claimed, case):
    """Defect 3: the cancelled gate sits beside a green job whose check run is 951, in completed run 700; completed
    run 701 lists a job (a different Actions job) that names check run ``claimed``. A check run that two lists claim has
    an ambiguous source, whoever the check is: F. A distinct one leaves the sole cancelled required job: C."""
    kb, root, repo, gh = causes
    tid, head = _ready(causes)
    lone_gate(gh, head)
    gh["runs"] = [{"status": DONE, "conclusion": "cancelled", "run_attempt": 1},
                  {"status": DONE, "conclusion": "success", "run_attempt": 1}]
    gh["jobs"] = {700: [job(900, GATE, "cancelled", [SETUP, (VERDICT, "cancelled")], head=head),
                        job(951, "docs / lint", "success", [SETUP], head=head)],
                  701: [job(961, "docs / spelling", "success", [SETUP], run=701, head=head, check=claimed)]}
    as_a_worker(kb, root, monkeypatch, tid)

    _tick(kb)

    assert [p.get("case") for p in causes_of(kb, tid)] == [case]
    assert _state(kb, head) == "open" and _cards(kb) == []


@pytest.mark.parametrize("own, case", [(True, "F"), (False, "C")], ids=["own id", "its own check run"])
def test_a_job_with_no_check_run_url_claims_its_own_id_across_lists_whatever_its_actions_job_id(
        causes, monkeypatch, own, case):
    """Defect 3, the Actions job ids kept apart from the claims: the green job of run 700 names check run 951 and has
    Actions job id 952; run 701's job has Actions job id 951 and no check run URL, so it claims check run 951 by its
    own id. The job ids are distinct and the claim is doubled: F. With its own check run (and URL) it claims none: C."""
    kb, root, repo, gh = causes
    tid, head = _ready(causes)
    lone_gate(gh, head)
    gh["runs"] = [{"status": DONE, "conclusion": "cancelled", "run_attempt": 1},
                  {"status": DONE, "conclusion": "success", "run_attempt": 1}]
    gh["jobs"] = {700: [job(900, GATE, "cancelled", [SETUP, (VERDICT, "cancelled")], head=head),
                        job(952, "docs / lint", "success", [SETUP], head=head, check=951)],
                  701: [job(951, "docs / spelling", "success", [SETUP], run=701, head=head, check=None if own else 953)]}
    as_a_worker(kb, root, monkeypatch, tid)

    _tick(kb)

    assert [p.get("case") for p in causes_of(kb, tid)] == [case]


def unstarted_gate(gh, head):
    """The required gate failed on H with no step: the host did not start it and said so in a note (B)."""
    gh["copies"] = [("completed", "failure", OLDER)]
    gh["runs"] = [{"status": DONE, "conclusion": "failure", "run_attempt": 1}]
    gh["jobs"] = {700: [job(900, GATE, "failure", [], head=head)]}
    gh["notes"] = {900: [note("Payment required", "the job was not started", "failure")]}


FAILED_RUN = {"status": DONE, "conclusion": "failure", "run_attempt": 1}
ANOTHER_RUN = {"status": DONE, "conclusion": "success", "run_attempt": 1}


@pytest.mark.parametrize("again, cases", [
    ([FAILED_RUN], ["B"]),
    ([{**FAILED_RUN, "run_attempt": 2}], []),
    ([{**FAILED_RUN, "conclusion": "cancelled"}], ["F"]),
    ([{**FAILED_RUN, "conclusion": "success"}], ["F"]),
    ([{"status": ACTIVE, "conclusion": None, "run_attempt": 1}], ["F"]),
    ([FAILED_RUN, ANOTHER_RUN], ["F"]),
    ([], ["F"]),
], ids=["unchanged", "attempt_moved", "conclusion_cancelled", "conclusion_success", "status_active", "run_added",
        "run_removed"])
def test_a_workflow_list_read_again_after_the_jobs_is_a_change_only_when_a_runs_attempt_moves(
        causes, monkeypatch, again, cases):
    """Defect 4: a failed gate the host did not start is B when the workflow list read again after its jobs is the
    first read's. A run whose attempt moved is a confirmed change: nothing is recorded. A run whose status or
    conclusion differs, or a run added or removed, is a conflict of two readings, not a change: the jobs and notes are
    dropped, the open pull request at H is confirmed and the failed gate is F."""
    kb, root, repo, gh = causes
    tid, head = _ready(causes)
    unstarted_gate(gh, head)
    as_a_worker(kb, root, monkeypatch, tid)
    runs_read_after_the_jobs(gh, again)

    _tick(kb)

    assert [p.get("case") for p in causes_of(kb, tid)] == cases
    assert [p["code"] for p in waits(kb, tid) if p["code"] != "ci_cause"] == ["red_check_waiting"]
    assert _state(kb, head) == "open" and _cards(kb) == []


@pytest.mark.parametrize("again, cases", [
    ([{"status": DONE, "conclusion": "cancelled", "run_attempt": 1}], ["C"]),
    ([{"status": ACTIVE, "conclusion": None, "run_attempt": 1}], []),
    ([{"status": DONE, "conclusion": "cancelled", "run_attempt": 2}], []),
    ([{"status": DONE, "conclusion": "failure", "run_attempt": 1}], ["F"]),
    ([{"status": DONE, "conclusion": "cancelled", "run_attempt": 1}, ANOTHER_RUN], ["F"]),
    ([{"status": DONE, "conclusion": "cancelled", "run_attempt": 1},
      {"status": ACTIVE, "conclusion": None, "run_attempt": 1}], []),
], ids=["unchanged", "turned_active", "attempt_moved", "conclusion_moved", "run_added", "run_added_active"])
def test_a_cancelled_gate_stands_unchanged_waits_for_an_active_workflow_or_is_f_when_the_lists_conflict(
        causes, monkeypatch, again, cases):
    """Defect 4, the cancelled gate: the same lists give C; a workflow active in the re-read is the proven wait
    beside the cancellation, and a moved attempt a confirmed change: nothing is recorded for either. A conclusion that
    differs, or a completed run that appears, is a conflict: F. A run added that is active is the wait."""
    kb, root, repo, gh = causes
    tid, head = _ready(causes)
    lone_gate(gh, head)
    as_a_worker(kb, root, monkeypatch, tid)
    runs_read_after_the_jobs(gh, again)

    _tick(kb)

    assert [p.get("case") for p in causes_of(kb, tid)] == cases
    assert _state(kb, head) == "open" and _cards(kb) == []


@pytest.mark.parametrize("tests, case", [
    (("tests/test_x.py::[parameter-only]",), "F"),
    (("tests/test_x.py:::",), "F"),
    (("tests/test_x.py::test_a", "tests/test_x.py:::"), "F"),
    (("tests/test_x.py::test_a[a::b]",), "A"),
    (("tests/test_x.py::test_a[::]",), "A"),
    (("tests/test_x.py::test_ä[é::ü]",), "A"),
    (("tests/test_x.py::test_a",), "A"),
], ids=["parameter_only", "separators_only", "one_of_two_incomplete", "separator_in_a_parameter",
        "separators_alone_in_a_parameter", "multibyte_parameter", "plain"])
def test_a_failed_test_id_with_no_node_name_outside_its_parameters_is_f_through_the_delivery(
        causes, monkeypatch, tests, case):
    """Defect 5, through the transport, the reader and the pass: the failed slice's complete list names ids whose node
    is only a parameter suffix, or is a separator left by a cut: F, not a failure A could name. A full id keeps its
    node name, and a separator inside its parameter: A."""
    kb, root, repo, gh = causes
    tid, head = _ready(causes)
    gh["copies"] = [("completed", "failure", OLDER)]
    gh["runs"] = [{"status": DONE, "conclusion": "failure", "run_attempt": 1}]
    gh["jobs"] = {700: [job(900, GATE, "failure", [SETUP, (VERDICT, "failure")], head=head),
                        job(901, SLICE, "failure", [SETUP, ("Run tests (slice 3/12)", "failure")], head=head)]}
    gh["notes"] = {901: [note("Failed test", f"count {len(tests)}", "notice")]
                   + [note("Failed test", ident, "failure") for ident in tests]}
    conn = kb.connect()
    try:
        with kb.write_txn(conn):
            kb._append_event(conn, tid, "delivery_bound", {"source_task_id": tid, "head": head, "base_commit": BASE,
                                                           "base_is_ancestor": True})
    finally:
        conn.close()
    as_a_worker(kb, root, monkeypatch, tid)

    _tick(kb)

    assert [p.get("case") for p in causes_of(kb, tid)] == [case]
    if case == "A":
        assert causes_of(kb, tid)[0]["ids"]["tests"] == sorted(tests)
    assert _state(kb, head) == "open" and _cards(kb) == []


# ---------------------------------------------------------------------------------------------------------------------
# Round 4: the same defects through the reader's own seam, each beside the control that differs in one thing


def unsent(row):
    """The row as the projection sends a run whose conclusion it could not pass on whole: no conclusion key at all."""
    return {key: value for key, value in row.items() if key != "conclusion"}


@pytest.mark.parametrize("where", ["first", "again"])
@pytest.mark.parametrize("status", ["in_progress", "queued", "waiting"])
@pytest.mark.parametrize("row, waits", [
    (lambda status: run_row(701, status, None), True),
    (lambda status: unsent(run_row(701, status, None)), False),
    (lambda status: run_row(701, status, 5), False),
    (lambda status: run_row(701, status, "c" * 257), False),
], ids=["explicit_null", "omitted", "integer", "over_limit"])
def test_only_an_explicit_null_conclusion_is_an_active_workflows_and_any_other_is_f_not_the_wait(
        row, waits, status, where):
    """Defect 1, the reader's seam: the cancelled gate's run 700 is completed and run 701 is ``status`` with a
    conclusion that is an explicit null (the wait: no cause, no pull request read), or one that is not (omitted, not
    text, over the limit: the list is refused and the gate is F with the pull request confirmed). The row is in the
    reader's first list or only in its re-read."""
    table = cancelled_gate()
    shown = listed(run_row(), row(status))
    table[RUNS] = shown if where == "first" else pages(listed(run_row()), shown)
    table[RERUN] = {"total_count": 0, "jobs": []}
    cause, hub = read(table)

    assert (cause is None) if waits else (cause is not None and cause.case is Case.F and PULL in hub.paths())


def test_a_completed_workflow_whose_conclusion_is_omitted_is_f_and_one_with_it_is_c():
    """Defect 1, the control: a completed run is C with its conclusion and F without it; none reads as active."""
    table = cancelled_gate()
    table[RUNS] = listed(run_row(), unsent(run_row(701, "completed", "success")))
    table[RERUN] = {"total_count": 0, "jobs": []}
    cause, hub = read(table)

    assert cause is not None and cause.case is Case.F and PULL in hub.paths()
    table[RUNS] = listed(run_row(), run_row(701, "completed", "success"))
    assert case_of(table) is Case.C


def waiting_beside_a_sibling(*, gate=None, lint=None, active="queued"):
    """The failed gate and a completed cancelled job that no required check names, in run 700, with run 701 active:
    the wait of a cancelled job beside an active workflow. ``gate`` changes the job the gate's check joins; ``lint``
    adds a second required check that passed, with the job ``lint`` changes."""
    jobs = [{**job(900, GATE, "failure", [SETUP, (VERDICT, "failure")]), **(gate or {})},
            job(901, "docs", "cancelled", [SETUP, ("Run docs", "cancelled")])]
    checks = [check(900, GATE, "failure")]
    if lint is not None:
        jobs.append({**job(902, "lint", "success", [SETUP, ("Run lint", "success")]), **lint})
        checks.append(check(902, "lint", "success"))
    table = scene(jobs, checks=checks, runs=[run_row(), run_row(701, active, None)])
    if lint is not None:
        table[CHECKS] = pages(*({"total_count": 1, "check_runs": [row]} for row in checks))
    return table


@pytest.mark.parametrize("gate, lint, waits", [
    (None, None, True),
    ({"id": 1900, "check_run_id": 900}, None, True),
    ({"name": "Renamed gate"}, None, False),
    ({"name": ""}, None, False),
    ({"name": "Gäte"}, None, False),
    ({"name": GATE + "\x00"}, None, False),
    ({"conclusion": "success"}, None, False),
    ({"conclusion": "cancelled"}, None, False),
    ({"id": 1900, "check_run_id": 900, "name": "Renamed gate"}, None, False),
    ({"id": 1900, "check_run_id": 900, "conclusion": "success"}, None, False),
    (None, {}, True),
    (None, {"name": "other lint"}, False),
    (None, {"conclusion": "failure"}, False),
    (None, {"conclusion": "cancelled"}, False),
], ids=["matched", "matched_by_url", "name", "empty_name", "multibyte_name", "nul_name", "conclusion_success",
        "conclusion_cancelled", "name_by_url", "conclusion_by_url", "passing_matched", "passing_name",
        "passing_conclusion_failure", "passing_conclusion_cancelled"])
def test_a_cancelled_sibling_beside_an_active_workflow_proves_a_wait_only_with_every_required_check_joined_exactly(
        gate, lint, waits):
    """Defect 2, the reader's seam: the wait is decided from the jobs alone, with no annotation or check run asked
    for, so each required check, failed or passed, must be joined to a job of its exact name and conclusion first. A
    join that does not hold proves nothing: the workflow list is read again, the pull request confirmed, and F."""
    names = (GATE,) if lint is None else (GATE, "lint")
    cause, hub = read(waiting_beside_a_sibling(gate=gate, lint=lint), names=names)

    if waits:
        assert cause is None and PULL not in hub.paths()
    else:
        assert cause is not None and cause.case is Case.F and hub.paths()[-2:] == [RUNS, PULL]
    assert not [seen for seen in hub.paths() if seen.endswith("/annotations") or seen.startswith(f"{P}/check-runs/")]


def two_lists(first, second, *, checks=None, names=(GATE,)):
    """Run 700's list ``first`` and completed run 701's ``second``, the gate cancelled in the first."""
    table = scene(first, checks=checks, runs=[run_row(), run_row(701, conclusion="success")])
    table[RERUN] = {"total_count": len(second), "jobs": second}
    if checks is not None and len(checks) > 1:
        table[CHECKS] = pages(*({"total_count": 1, "check_runs": [row]} for row in checks))
    return table


def cancelled(ident=900, **options):
    return job(ident, GATE, "cancelled", [SETUP, (VERDICT, "cancelled")], **options)


def green(ident, name="docs", run=700, **options):
    return job(ident, name, "success", [SETUP, (f"Run {name}", "success")], run=run, **options)


@pytest.mark.parametrize("first, second, case", [
    ([cancelled(), green(952, check=951)], [green(961, run=701, check=951)], Case.F),
    ([cancelled(), green(952, check=951)], [green(961, run=701, check=962)], Case.C),
    ([cancelled(), green(952, check=951)], [green(951, run=701, check=None)], Case.F),
    ([cancelled(), green(952, check=951)], [green(951, run=701, check=953)], Case.C),
    ([cancelled(), green(951)], [green(961, run=701, check=951)], Case.F),
    ([cancelled(), green(951)], [green(961, run=701, check=962), green(963, run=701, check=962)], Case.F),
    ([cancelled(), green(951)], [green(961, run=701, check=962), green(963, run=701, check=964)], Case.C),
    ([cancelled(1900, check=900), green(951)], [green(961, run=701, check=900)], Case.F),
    ([cancelled(1900, check=900), green(951)], [green(961, run=701, check=901)], Case.C),
], ids=["sibling_claim_doubled", "sibling_claim_distinct", "own_id_claim_doubled", "own_id_claim_distinct",
        "sibling_own_claim_doubled", "second_list_repeats_itself", "second_list_distinct",
        "gate_claim_doubled_by_url", "gate_claim_distinct"])
def test_a_check_run_claimed_by_jobs_of_two_completed_lists_is_f_whoever_the_check_is_and_a_distinct_one_is_c(
        first, second, case):
    """Defect 3, the reader's seam: every validated join (a job's check run URL, else its own id) of every completed
    run's list is a claim, kept apart from the Actions job ids; one check run claimed twice, or a list that repeats
    its own claim, is an ambiguous source: F. The control beside each has the same lists with distinct claims: C."""
    cause, hub = read(two_lists(first, second))

    assert cause is not None and cause.case is case
    if case is Case.F:
        assert hub.paths()[-2:] == [RUNS, PULL]


@pytest.mark.parametrize("claimed, case", [(902, Case.F), (903, Case.C)], ids=["doubled", "distinct"])
def test_the_check_run_of_a_passed_required_check_claimed_by_a_job_of_another_completed_list_is_f(claimed, case):
    """Defect 3, a passed required check: lint's job and check run are 902 in run 700; run 701's job claims
    ``claimed``. The claim is doubled for one, whichever check it is: F; the distinct one is C."""
    checks = [check(900, GATE, "cancelled"), check(902, "lint", "success")]
    first = [cancelled(), green(902, "lint")]
    cause, _ = read(two_lists(first, [green(961, run=701, check=claimed)], checks=checks), names=(GATE, "lint"))

    assert cause is not None and cause.case is case


def unstarted_failure(again, *, base=None):
    """The failed gate the host did not start (B), run 700 read first, then ``again``."""
    table = scene([job(900, GATE, "failure", [])], checks=[check(900, GATE, "failure")],
                  notes={900: [note("Payment required", "the job was not started", "failure")]},
                  runs=[run_row(conclusion="failure")])
    table[RUNS] = pages(listed(run_row(conclusion="failure")), listed(*again))
    table[RERUN] = {"total_count": 0, "jobs": []}
    return table


@pytest.mark.parametrize("again, case", [
    ([run_row(conclusion="failure")], Case.B),
    ([run_row(conclusion="failure", attempt=2)], None),
    ([run_row(conclusion="failure", attempt=2), run_row(701, conclusion="success")], None),
    ([run_row(conclusion="cancelled")], Case.F),
    ([run_row(conclusion="success")], Case.F),
    ([run_row(status="in_progress", conclusion=None)], Case.F),
    ([run_row(status="queued", conclusion=None)], Case.F),
    ([run_row(conclusion="failure"), run_row(701, "in_progress", None)], Case.F),
    ([run_row(conclusion="failure"), run_row(701, conclusion="success")], Case.F),
    ([run_row(701, conclusion="failure")], Case.F),
    ([], Case.F),
], ids=["unchanged", "attempt_moved", "attempt_moved_and_a_run_added", "conclusion_cancelled", "conclusion_success",
        "status_active", "status_queued", "active_run_added", "run_added", "run_replaced", "run_gone"])
def test_a_failed_gate_the_host_did_not_start_is_b_or_f_by_what_the_second_workflow_list_agrees_on(again, case):
    """Defect 4, the reader's seam, with no cancelled check to wait for: an unchanged second list is B; a moved attempt
    is a confirmed change (no cause); a status, conclusion or member that differs is a conflict, so the job facts are
    out, the workflow list was read twice, the pull request confirmed, and F."""
    cause, hub = read(unstarted_failure(again), names=(GATE,))

    assert (cause is None) if case is None else (cause is not None and cause.case is case)
    if case is Case.F:
        assert hub.paths()[-2:] == [RUNS, PULL]
    if case is not None:
        assert hub.paths().count(RUNS) == 2
