"""The fact reader of the outside-cause classifier and its place in the delivery review pass.

Two worlds. The reader's own: a stand-in for the transport's classification projection that answers each
bounded GET from a table, so every read, fault and stale reading of points 13 to 18 and 27 of the owner facts
is one row. The delivery's: the review cards world, GitHub the real transport with only its exchange replaced,
so the first acceptance case (a sole cancelled required job with every workflow completed) goes through the
transport, the reader and the delivery pass, with the setting off, absent, invalid, record and act."""

from __future__ import annotations

import copy
import json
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
    CHECK, OLDER, _cards, _raw, _ready, _source, _state, world,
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


def job(ident, name, conclusion, steps, run=700, head=HEAD):
    return {"id": ident, "run_id": run, "run_attempt": 1, "head_sha": head, "name": name, "status": "completed",
            "conclusion": conclusion, "check_run_id": ident,
            "steps": [{"number": n, "name": step, "status": "completed", "conclusion": result}
                      for n, (step, result) in enumerate(steps, 1)]}


def check(ident, name, conclusion, suite=5, status="completed", count=0, head=HEAD):
    return {"id": ident, "head_sha": head, "name": name, "status": status, "conclusion": conclusion,
            "check_suite": {"id": suite}, "output": {"annotations_count": count}}


def note(title, message, level):
    return {"title": title, "message": message, "level": level}


def scene(jobs, *, checks=None, notes=None, runs=None, files=None, pull=None, main=BASE):
    """The answers of the classification projection for one head: its checks, workflow runs, the latest jobs of
    run 700, each job's check run and annotations, the pull request, its files and main."""
    notes = notes or {}
    checks = checks if checks is not None else [check(900, jobs[0]["name"], jobs[0]["conclusion"])]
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
        listed = notes.get(each["id"], [])
        table[CHECKRUN(each["id"])] = check(each["id"], each["name"], each["conclusion"], count=len(listed))
        table[NOTES(each["id"])] = (listed, False)
    return table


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


def read(table, *, names=(GATE,), base=BASE, proven=True, elapsed=1200, hub=None):
    hub = hub or Hub(table)
    return read_cause(hub, REPO, head=HEAD, names=list(names), number=41, base=base, proven=proven,
                      elapsed=elapsed, threshold=1200), hub


def case_of(table, **options):
    cause, _ = read(table, **options)
    return None if cause is None else cause.case


# ---------------------------------------------------------------------------------------------------------------------
# The rule (points 19 to 24), read through the reader


@pytest.mark.parametrize("table, names", [(cancelled_gate(), (GATE,)), (cancelled_quality(), ("quality",))],
                         ids=["platform_gate", "quality_npm_ci"])
def test_a_sole_cancelled_required_job_with_every_workflow_completed_is_c(table, names):
    """Point 19: the cancelled check, its completed cancelled job and a completed cancelled run give C with the ids
    that verify it; nothing but the bounded GETs of the facts is read, each of the classification projection."""
    cause, hub = read(table, names=names)

    assert cause == Cause(Case.C, {"check_runs": [900], "runs": [{"id": 700, "attempt": 1}], "jobs": [900]})
    assert hub.paths() == [CHECKS, RUNS, JOBS, CHECKRUN(900), NOTES(900), RUNS, PULL]
    assert {(method, facts) for method, _, _, facts in hub.calls} == {("GET", True)}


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


def test_an_active_workflow_gives_no_c():
    runs = [{"id": 700, "head_sha": HEAD, "status": "completed", "conclusion": "cancelled", "run_attempt": 1},
            {"id": 701, "head_sha": HEAD, "status": "in_progress", "conclusion": None, "run_attempt": 1}]
    assert case_of(scene([job(900, GATE, "cancelled", [SETUP, (VERDICT, "cancelled")])], runs=runs)) is Case.F


def test_a_failed_test_outside_the_changed_paths_is_a_and_names_its_test():
    cause, hub = read(failed_test())

    assert (cause.case, cause.ids["tests"]) == (Case.A, ["tests/test_x.py::test_a"])
    assert cause.ids["jobs"] == [900, 901]
    assert hub.paths() == [CHECKS, RUNS, JOBS, CHECKRUN(900), NOTES(900), CHECKRUN(901), NOTES(901), PULL, FILES, RUNS,
                           PULL]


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
    """27a, rows through d of the single failure: F, and the pull request read last still confirms H."""
    table = cancelled_gate()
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
}


@pytest.mark.parametrize("name", sorted(MUTATIONS))
def test_a_needed_field_that_is_missing_invalid_or_in_conflict_gives_f_or_no_record(name):
    """27b and 27c: one successful answer lacks a field, has an invalid type, value or identity, or a list that is
    short, over its bound or in conflict with its count: the reader gives F, and none when the pull is the answer."""
    path, change = MUTATIONS[name]
    cause = read(mutated(cancelled_gate, path, change))[0]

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
    table = cancelled_gate()
    assert case_of(table) is Case.C
    table[CHECKRUN(900)]["output"] = {}
    assert case_of(table) is Case.F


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
    table[CHECKRUN(900)]["output"]["annotations_count"] = 10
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
    table = failed_test()
    first_read = table[PULL]
    table[PULL] = lambda n: first_read if n == 1 else {**first_read, **change}
    assert read(table)[0] is None


def test_a_mergeable_value_that_settles_between_reads_is_not_a_change():
    table = failed_test()
    first_read = {**table[PULL], "mergeable": None}
    table[PULL] = lambda n: first_read if n == 1 else {**first_read, "mergeable": True}
    assert case_of(table) is Case.A


# ---------------------------------------------------------------------------------------------------------------------
# What is never read, and what never leaves


def test_nothing_is_read_that_no_case_needs_and_nothing_is_written():
    for table, expected in ((no_check(), [CHECKS, RUNS, PULL, MAIN, PULL]), (doubled(), [CHECKS, RUNS, PULL]),
                            (cancelled_gate(), [CHECKS, RUNS, JOBS, CHECKRUN(900), NOTES(900), RUNS, PULL])):
        cause, hub = read(table)
        assert hub.paths() == expected and {call[0] for call in hub.calls} == {"GET"}


def test_a_stand_in_without_the_projection_is_refused_by_the_reader_not_trusted():
    class Plain:
        def request(self, method, path, *, query=None, body=None):
            raise AssertionError("the reader asks for the classification projection")

    assert read_cause(Plain(), REPO, head=HEAD, names=[GATE], number=41, base=BASE, proven=True,
                      elapsed=0, threshold=1200) is None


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
    gh.update(jobs={}, notes={}, files=[{"filename": "docs/a.md"}, {"filename": "src/b.py"}], main=BASE,
              pull={"base": {"sha": BASE}, "changed_files": 2, "mergeable": True})

    def exchange(method, target, authorization, payload=None):
        path, query = urlsplit(target).path, parse_qs(urlsplit(target).query)
        found = [j for jobs in gh["jobs"].values() for j in jobs]
        mine = None
        if method == "GET" and path.endswith("/jobs") and path.startswith(f"{P}/actions/runs/"):
            jobs = gh["jobs"].get(int(path.split("/")[-2]))
            raw = [{**{k: v for k, v in j.items() if k != "check_run_id"},
                    "check_run_url": f"https://{transport.API_HOST}/repos/{REPO}/check-runs/{j['check_run_id']}"}
                   for j in jobs or ()]
            mine = (200, {"total_count": len(raw), "jobs": raw}, False) if jobs is not None else (404, None, False)
        elif method == "GET" and path == f"{P}/pulls/41/files":
            mine = (200, gh["files"], False)
        elif method == "GET" and path == f"{P}/git/ref/heads/main":
            mine = (200, {"ref": "refs/heads/main", "object": {"sha": gh["main"]}}, False)
        elif method == "GET" and path.startswith(f"{P}/check-runs/"):
            ident = int(path.split("/")[5])
            listed = gh["notes"].get(ident, [])
            row = next((j for j in found if j["id"] == ident), None)
            if path.endswith("/annotations"):
                mine = (200, [{"title": n["title"], "message": n["message"], "annotation_level": n["level"]}
                              for n in listed], False)
            elif row is not None:
                mine = (200, check(ident, row["name"], row["conclusion"], suite=OLDER, count=len(listed),
                                   head=gh["head"]), False)
        if mine is None:
            return table(method, target, authorization, payload)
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
