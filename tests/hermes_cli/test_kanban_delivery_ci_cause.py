"""Table tests for the pure classifier of a failed or missing required delivery check."""
from __future__ import annotations

import builtins
import copy
import random
import time

import pytest

import hermes_cli.kanban_delivery_ci_cause as cause
from hermes_cli.kanban_delivery_ci_cause import Case, classify, is_shared_test_path

HEAD = "a" * 40
BASE = "b" * 40
OTHER = "c" * 40
GATE = "All required checks pass"
SLICE3 = "Python tests / Run tests slice 3/12"
SLICE4 = "Python tests / Run tests slice 4/12"
WINDOWS = "OS-specific tests / Windows-only tests"
LINT = "Lint / ruff"
TEST_FILE = "tests/hermes_cli/test_timing.py"
STEPS = [{"name": "Set up job", "conclusion": "success"}, {"name": "Run tests", "conclusion": "failure"}]
CANCELLED_STEPS = [{"name": "Set up job", "conclusion": "success"}, {"name": "Run tests", "conclusion": "cancelled"}]


def _slice_steps(name, conclusion):
    """The steps of a Linux slice as the workflow names them: the named test step carries the result."""
    number = name.rsplit(" ", 1)[-1].split("/")[0]
    return [
        {"name": "Set up job", "conclusion": "success"},
        {"name": "Install dependencies", "conclusion": "success"},
        {"name": f"Run tests (slice {number}/12)", "conclusion": conclusion},
    ]


def _gate_steps(conclusion):
    """The steps of the gate job of ci.yaml: the setup step and the one verdict step, which carries the result."""
    return [{"name": "Set up job", "conclusion": "success"}, {"name": "Evaluate job results", "conclusion": conclusion}]


def _job(job_id, name, conclusion="failure", steps=None, status="completed", run_id=100, run_attempt=1, head=HEAD):
    if steps is None:
        if name.startswith("Python tests / Run tests slice "):
            steps = _slice_steps(name, conclusion)
        elif name == GATE:
            steps = _gate_steps(conclusion)
        else:
            steps = CANCELLED_STEPS if conclusion == "cancelled" else STEPS
    return {
        "id": job_id, "name": name, "status": status, "conclusion": conclusion, "steps": [dict(s) for s in steps],
        "run_id": run_id, "run_attempt": run_attempt, "head_sha": head,
    }


def _failed(*ids, count=None):
    notes = [f"count {len(ids) if count is None else count}", *ids]
    return [{"title": "Failed test", "message": note, "level": "notice" if index == 0 else "failure"}
            for index, note in enumerate(notes)]


def _check(check_id=3, suite=7, conclusion="failure", name=GATE):
    return {"id": check_id, "name": name, "conclusion": conclusion, "suite": suite}


def _run(run_id=100, status="completed", head=HEAD, conclusion="failure", run_attempt=1):
    return {"id": run_id, "head_sha": head, "status": status, "conclusion": conclusion, "run_attempt": run_attempt}


def _set_checks(facts, checks):
    facts["checks"] = checks
    facts["checks_total"] = len(checks)
    return facts


def _set_runs(facts, runs):
    facts["runs"] = runs
    facts["runs_total"] = len(runs)
    return facts


def _set_jobs(facts, jobs):
    facts["jobs"] = jobs
    facts["jobs_total"] = len(jobs)
    return facts


def _common(**over):
    facts = {
        "required_checks": [GATE],
        "head": HEAD,
        "checks": [_check()],
        "runs": [_run()],
    }
    facts.update(over)
    facts.setdefault("checks_total", len(facts["checks"]))
    facts.setdefault("runs_total", len(facts["runs"]))
    return facts


def _red(jobs, annotations, touched=("hermes_cli/other.py",), **over):
    if "checks" not in over:
        gates = [job for job in jobs if job["name"] == GATE]
        over["checks"] = [_check(job["id"], 7, job["conclusion"]) for job in gates]
    return _common(
        jobs=jobs,
        jobs_total=len(jobs),
        annotations=annotations,
        touched=list(touched),
        **over,
    )


def a_timing_test():
    jobs = [_job(1, SLICE3), _job(2, SLICE4, "success"), _job(3, GATE)]
    return _red(jobs, {1: _failed(f"{TEST_FILE}::test_waits_two_seconds"), 2: [], 3: []})


def b_payment_note():
    jobs = [_job(1, SLICE3, steps=[]), _job(2, GATE)]
    note = [{"title": "Notice", "message": "The job was not started because of a payment issue"}]
    return _red(jobs, {1: note, 2: []})


def c_cancelled_slice():
    jobs = [_job(1, SLICE3, "cancelled"), _job(2, SLICE4, "success"), _job(3, GATE)]
    return _red(jobs, {1: [], 2: [], 3: []})


def d_no_run_at_all():
    return _common(
        checks=[], runs=[], runs_total=0, pull={"state": "open", "head_sha": HEAD, "mergeable": True, "base_sha": BASE},
        main_sha=BASE, elapsed_seconds=1380, threshold_seconds=1200,
    )


def d_all_runs_completed_without_the_check():
    facts = d_no_run_at_all()
    facts.update(runs=[_run(conclusion="success"), _run(101, conclusion="cancelled")], runs_total=2)
    return facts


def e_doubled_gate():
    return _common(checks=[_check(10, 7, "failure"), _check(11, 7, "success")])


CASES = [
    pytest.param(a_timing_test, Case.A, {"required_checks", "head", "checks", "checks_total", "runs", "runs_total", "jobs", "jobs_total", "annotations", "touched"}, id="A-timing-test"),
    pytest.param(b_payment_note, Case.B, {"required_checks", "head", "checks", "checks_total", "runs", "runs_total", "jobs", "jobs_total", "annotations"}, id="B-empty-steps-payment-note"),
    pytest.param(c_cancelled_slice, Case.C, {"required_checks", "head", "checks", "checks_total", "runs", "runs_total", "jobs", "jobs_total", "annotations"}, id="C-cancelled-slice"),
    pytest.param(d_no_run_at_all, Case.D, {"required_checks", "head", "checks", "checks_total", "runs", "runs_total", "pull", "main_sha", "elapsed_seconds", "threshold_seconds"}, id="D-no-run"),
    pytest.param(d_all_runs_completed_without_the_check, Case.D, {"required_checks", "head", "checks", "checks_total", "runs", "runs_total", "pull", "main_sha", "elapsed_seconds", "threshold_seconds"}, id="D-1106-all-completed"),
    pytest.param(e_doubled_gate, Case.E, {"required_checks", "head", "checks", "checks_total", "runs", "runs_total"}, id="E-1019-doubled-gate"),
]


@pytest.mark.parametrize("build, expected, needed", CASES)
def test_each_case_is_decided_from_its_fixture(build, expected, needed):
    assert classify(build()) is expected


@pytest.mark.parametrize("build, expected, needed", CASES)
def test_a_missing_or_emptied_fact_yields_f(build, expected, needed):
    for key in needed:
        for broken in (None, "x", -1, [], {}):
            facts = build()
            if facts[key] == broken:
                continue
            facts[key] = broken
            assert classify(facts) is Case.F, (key, broken)
        facts = build()
        del facts[key]
        assert classify(facts) is Case.F, key


@pytest.mark.parametrize("build, expected, needed", CASES)
def test_facts_no_rule_reads_do_not_change_the_case(build, expected, needed):
    facts = build()
    for key in set(facts) - needed:
        del facts[key]
    assert classify(facts) is expected


@pytest.mark.parametrize("facts", [None, [], "A", 5, (), {}], ids=repr)
def test_facts_that_are_not_a_filled_mapping_yield_f(facts):
    assert classify(facts) is Case.F


@pytest.mark.parametrize("build, expected, needed", CASES)
def test_classify_neither_changes_its_input_nor_reads_clock_files_or_randomness(build, expected, needed, monkeypatch):
    facts = build()
    before = copy.deepcopy(facts)

    def refuse(*args, **kwargs):
        raise AssertionError("the classifier must not read the clock, a file or randomness")

    for module, name in ((time, "time"), (time, "monotonic"), (random, "random"), (builtins, "open")):
        monkeypatch.setattr(module, name, refuse)
    assert classify(facts) is expected
    assert classify(facts) is expected
    assert facts == before


def test_the_cases_are_the_six_letters_in_order():
    assert [case.value for case in Case] == list("ABCDEF")


# ---- Case A -------------------------------------------------------------------------


def _a_with(touched=("hermes_cli/other.py",), tests=(f"{TEST_FILE}::test_x",), count=None, extra=()):
    jobs = [_job(1, SLICE3), _job(3, GATE)]
    return _red(jobs, {1: _failed(*tests, *extra, count=count), 3: []}, touched=touched)


def test_a_test_file_in_the_change_is_f():
    assert classify(_a_with(touched=("hermes_cli/other.py", TEST_FILE))) is Case.F


@pytest.mark.parametrize(
    "path",
    [
        "conftest.py",
        "tests/conftest.py",
        "tests/hermes_cli/deep/er/conftest.py",
        "pyproject.toml",
        "uv.lock",
        "scripts/run_tests.sh",
        "scripts/run_tests_parallel.py",
        ".github/workflows/ci.yaml",
        ".github/CODEOWNERS",
        "scripts/ci/check.py",
    ],
)
def test_a_shared_test_file_in_the_change_is_f(path):
    assert is_shared_test_path(path)
    assert classify(_a_with(touched=("hermes_cli/other.py", path))) is Case.F


@pytest.mark.parametrize(
    "path",
    ["hermes_cli/other.py", "tests/test_conftest_helpers.py", "scripts/run_tests_other.py", "scripts/cirrus.py",
     ".githubx/a.yaml", "docs/pyproject.toml.md", "my_conftest.py", "scripts/ci", "", "uv.lock.bak"],
)
def test_other_paths_are_not_shared_test_paths(path):
    assert not is_shared_test_path(path)


@pytest.mark.parametrize(
    "facts",
    [
        pytest.param(_a_with(count=5, tests=(f"{TEST_FILE}::t1", f"{TEST_FILE}::t2", f"{TEST_FILE}::t3")), id="cut-list-count-5-three-ids"),
        pytest.param(_a_with(count=1, tests=(f"{TEST_FILE}::t1", f"{TEST_FILE}::t2")), id="more-ids-than-count"),
        pytest.param(_a_with(count=0, tests=(f"{TEST_FILE}::t1",)), id="count-zero"),
        pytest.param(_a_with(count=2, tests=(f"{TEST_FILE}::t1", f"{TEST_FILE}::t1")), id="repeated-id-is-one-distinct-id"),
        pytest.param(_a_with(tests=(), count=0), id="no-ids"),
        pytest.param(_a_with(extra=("count 1",), tests=(f"{TEST_FILE}::t1",), count=1), id="two-count-notes"),
        pytest.param(_a_with(tests=("no-separator",)), id="id-without-double-colon"),
        pytest.param(_a_with(tests=(f"{TEST_FILE}::",)), id="id-without-name"),
        pytest.param(_a_with(tests=("::test_x",)), id="id-without-path"),
        pytest.param(_a_with(tests=("../tests/test_x.py::t",)), id="path-climbs"),
        pytest.param(_a_with(tests=("/abs/tests/test_x.py::t",)), id="absolute-path"),
        pytest.param(_a_with(tests=("tests//test_x.py::t",)), id="empty-path-segment"),
        pytest.param(_a_with(tests=("tests\\test_x.py::t",)), id="backslash-path"),
        pytest.param(_a_with(tests=("tests/test_x\x00.py::t",)), id="nul-in-path"),
        pytest.param(_a_with(tests=("tests/test_x.py::t\x00",)), id="nul-in-name"),
        pytest.param(_a_with(tests=("tests/test_x.py::t\n",)), id="newline-in-name"),
        pytest.param(_a_with(extra=("count -1",), tests=(f"{TEST_FILE}::t1",), count=1), id="negative-count-note"),
        pytest.param(_a_with(touched=()), id="empty-change"),
        pytest.param(_a_with(touched=("../x.py",)), id="malformed-touched-path"),
        pytest.param(_a_with(touched=("a\x00b.py",)), id="nul-in-touched-path"),
        pytest.param(_a_with(touched=[5]), id="touched-not-text"),
    ],
)
def test_a_list_that_cannot_be_read_whole_or_a_malformed_path_is_f(facts):
    assert classify(facts) is Case.F


@pytest.mark.parametrize(
    "ident",
    [
        f"{TEST_FILE}::TestClass::",
        f"{TEST_FILE}::TestClass::::test_a",
        f"{TEST_FILE}::::test_a",
        f"{TEST_FILE}::test_a::",
        f"{TEST_FILE}::test_a[1]::",
        f"{TEST_FILE}::TestClass:: ::test_a",
        f"{TEST_FILE}::test_a:: ",
        f"{TEST_FILE}::TestClass::test_a[1]::::test_b",
        f"{TEST_FILE}::::",
    ],
    ids=["trailing-after-class", "doubled", "empty-first-component", "trailing-after-test", "trailing-after-parameter",
         "blank-middle-component", "blank-last-component", "doubled-after-parameter", "only-separators"],
)
def test_a_failed_test_id_with_an_empty_component_outside_its_parameters_is_f(ident):
    """Round 3 finding 11: a node id cut at a separator, or with an empty component between two, is incomplete
    evidence however the count note reads."""
    assert classify(_a_with(tests=(ident,))) is Case.F


@pytest.mark.parametrize(
    "ident",
    [
        f"{TEST_FILE}::test_a",
        f"{TEST_FILE}::TestClass::test_a",
        f"{TEST_FILE}::A::B::test_c",
        f"{TEST_FILE}::test_a[1]",
        f"{TEST_FILE}::test_a[a::b]",
        f"{TEST_FILE}::test_a[::]",
        f"{TEST_FILE}::TestClass::test_a[x::y::z]",
    ],
)
def test_a_complete_failed_test_id_keeps_its_separators_inside_a_parameter_and_is_a(ident):
    assert classify(_a_with(tests=(ident,))) is Case.A


@pytest.mark.parametrize(
    "ident",
    [
        "tests/test_other.py::[parameter-only]",
        "tests/test_other.py:::",
        f"{TEST_FILE}::[]",
        f"{TEST_FILE}::[:]",
        f"{TEST_FILE}::[::]",
        f"{TEST_FILE}:: [p]",
        f"{TEST_FILE}:: ",
        f"{TEST_FILE}:::test_a",
        f"{TEST_FILE}::test_a:",
        f"{TEST_FILE}::test_a:::",
        f"{TEST_FILE}::TestClass:::test_a",
        f"{TEST_FILE}::TestClass:::",
        f"{TEST_FILE}::::",
        f"{TEST_FILE}::::::",
        f"{TEST_FILE}:::::",
        f"{TEST_FILE}:::::test_a",
        f"{TEST_FILE}::TestClass::[p]",
        f"{TEST_FILE}::[p]::test_a",
        f"{TEST_FILE}::TestClass::[p]::test_a",
        f"{TEST_FILE}::TestClass::[p]::test_a[1]",
        f"{TEST_FILE}::[1]test_a",
        f"{TEST_FILE}::test_a[1]b",
        f"{TEST_FILE}::test_[1]a",
        f"{TEST_FILE}::TestClass[1]x::test_a",
        "tests/a.py::Cls::",
        "tests/a.py::::test_x",
        "tests/a.py::Cls::::test_x",
        "tests/a.py::Cls:: ::test_x",
    ],
    ids=["reported-bracket-only-node", "reported-colon-only-residue", "empty-parameter-only", "colon-parameter-only",
         "separator-parameter-only", "blank-then-parameter", "blank-node", "colon-led-node", "colon-after-node",
         "colon-residue-after-separator", "colon-residue-between-nodes", "colon-residue-after-class", "only-separators",
         "six-colons", "five-colons", "five-colons-then-node", "bracket-only-last-after-class", "bracket-only-first",
         "bracket-only-middle", "bracket-only-middle-before-parameterized-node", "bracket-only-then-text",
         "text-after-the-suffix", "suffix-inside-the-name", "text-after-a-class-suffix", "empty-last-component",
         "empty-first-component", "empty-middle-component", "blank-middle-component"],
)
def test_a_failed_test_id_with_no_node_name_outside_its_parameters_or_a_leftover_separator_is_f(ident):
    """Round 4 finding 5 (points 16, 20, 24 and 30): every component of the node chain after the path names a node, a
    nonempty text outside the parameter suffix with no ':' left in it from a cut or doubled separator, and a
    parameter suffix runs from the node's first '[' to its end: such an id is incomplete evidence, F."""
    assert classify(_a_with(tests=(ident,))) is Case.F


@pytest.mark.parametrize(
    "ident",
    [
        "tests/test_other.py::test_a[control]",
        "tests/test_other.py::test_a[a::b]",
        "tests/test_other.py::Cls::test_a[x-y]",
        "tests/test_other.py::test_a[]",
        "tests/test_other.py::test_a[:]",
        "tests/test_other.py::test_a[a:b]",
        "tests/test_other.py::test_a[::]",
        "tests/test_other.py::test_a[[1]]",
        "tests/test_other.py::test_a[[::]-x]",
        "tests/test_other.py::Outer::Inner::test_a[a::b::c]",
        "tests/test_other.py::Tést::test_ü[ß-日本語::x]",
        "tests/test_other.py::test_日本語",
        "tests/test_other.py::test_a_1",
        "tests/test_other.py::Test_A::test_b",
    ],
    ids=["reported-control", "reported-separators-in-a-parameter", "reported-chain-with-a-parameter", "empty-parameter",
         "colon-parameter", "colon-inside-a-parameter", "separator-parameter", "nested-brackets-in-a-parameter",
         "separator-in-nested-brackets", "separators-inside-a-parameter-of-a-chain", "multibyte-node-and-parameter",
         "multibyte-node", "digits-in-a-node", "mixed-case-chain"],
)
def test_a_full_failed_test_id_keeps_its_node_names_and_parameters_and_is_a(ident):
    """Round 4 finding 5, the controls: a node name outside the parameter suffix, whatever the suffix holds
    (separators, colons, brackets, multibyte text), is a complete id."""
    assert classify(_a_with(tests=(ident,))) is Case.A


def test_a_failed_slice_with_a_failed_test_but_empty_steps_is_f():
    jobs = [_job(1, SLICE3, steps=[]), _job(3, GATE)]
    assert classify(_red(jobs, {1: _failed(f"{TEST_FILE}::t"), 3: []})) is Case.F


def test_a_failed_slice_with_no_failed_test_note_is_f():
    jobs = [_job(1, SLICE3), _job(3, GATE)]
    notes = [{"title": "Notice", "message": "something"}]
    assert classify(_red(jobs, {1: notes, 3: []})) is Case.F


def test_a_failed_slice_whose_annotations_were_not_read_is_f():
    jobs = [_job(1, SLICE3), _job(3, GATE)]
    assert classify(_red(jobs, {3: []})) is Case.F


@pytest.mark.parametrize("conclusion", ["timed_out", "cancelled", "action_required", "startup_failure"])
def test_a_slice_that_ended_otherwise_than_by_failure_is_not_a(conclusion):
    jobs = [_job(1, SLICE3, conclusion), _job(3, GATE)]
    assert classify(_red(jobs, {1: _failed(f"{TEST_FILE}::t"), 3: []})) is not Case.A


def test_a_red_gate_with_no_failed_test_job_is_f():
    jobs = [_job(1, SLICE3, "success"), _job(3, GATE)]
    assert classify(_red(jobs, {1: [], 3: []})) is Case.F


def test_a_red_lint_job_beside_a_failed_slice_is_f():
    jobs = [_job(1, SLICE3), _job(2, LINT), _job(3, GATE)]
    assert classify(_red(jobs, {1: _failed(f"{TEST_FILE}::t"), 2: [], 3: []})) is Case.F


def test_a_red_windows_job_is_f():
    jobs = [_job(1, WINDOWS), _job(3, GATE)]
    assert classify(_red(jobs, {1: [], 3: []})) is Case.F


def test_a_red_windows_job_beside_a_failed_slice_is_f():
    jobs = [_job(1, SLICE3), _job(2, WINDOWS), _job(3, GATE)]
    assert classify(_red(jobs, {1: _failed(f"{TEST_FILE}::t"), 2: [], 3: []})) is Case.F


def test_a_single_required_check_that_is_itself_the_failing_job_is_f():
    jobs = [_job(1, "quality")]
    facts = _red(jobs, {1: []}, required_checks=["quality"], checks=[_check(1, name="quality")])
    assert classify(facts) is Case.F


# ---- Case B -------------------------------------------------------------------------


def test_b_empty_steps_with_a_note_of_any_wording_is_b():
    for message in ("payments failed", "Ünïcode ✓ note", "nul \x00 inside", "x" * 255):
        jobs = [_job(1, SLICE3, steps=[]), _job(2, GATE)]
        note = [{"title": "Notice", "message": message}]
        assert classify(_red(jobs, {1: note, 2: []})) is Case.B, message


def test_b_empty_steps_without_a_note_is_f():
    jobs = [_job(1, SLICE3, steps=[]), _job(2, GATE)]
    assert classify(_red(jobs, {1: [], 2: []})) is Case.F


def test_b_empty_steps_with_only_failed_test_notes_is_f():
    jobs = [_job(1, SLICE3, steps=[]), _job(2, GATE)]
    assert classify(_red(jobs, {1: _failed(f"{TEST_FILE}::t"), 2: []})) is Case.F


def test_b_with_unread_annotations_is_f():
    jobs = [_job(1, SLICE3, steps=[]), _job(2, GATE)]
    assert classify(_red(jobs, {2: []})) is Case.F


def test_b_with_a_second_job_that_also_was_not_started_is_b():
    jobs = [_job(1, SLICE3, steps=[]), _job(2, SLICE4, steps=[]), _job(3, GATE)]
    note = [{"title": "Notice", "message": "n"}]
    assert classify(_red(jobs, {1: note, 2: note, 3: []})) is Case.B


def test_b_beside_a_normal_failed_slice_is_f():
    jobs = [_job(1, SLICE3, steps=[]), _job(2, SLICE4), _job(3, GATE)]
    note = [{"title": "Notice", "message": "n"}]
    assert classify(_red(jobs, {1: note, 2: _failed(f"{TEST_FILE}::t"), 3: []})) is Case.F


def test_b_beside_a_red_lint_job_is_f():
    jobs = [_job(1, SLICE3, steps=[]), _job(2, LINT), _job(3, GATE)]
    note = [{"title": "Notice", "message": "n"}]
    assert classify(_red(jobs, {1: note, 2: [], 3: []})) is Case.F


def test_b_with_a_malformed_annotation_is_f():
    jobs = [_job(1, SLICE3, steps=[]), _job(2, GATE)]
    for note in ([{"message": "n"}], [{"title": 5, "message": "n"}], ["n"], None):
        assert classify(_red(jobs, {1: note, 2: []})) is Case.F, note
    assert classify(_red(jobs, {1: [{"title": "Notice"}], 2: []})) is Case.B


NOTE = [{"title": "Notice", "message": "The job was not started because of a payment issue"}]


def _single_required_job(steps=(), conclusion="failure", notes=NOTE):
    jobs = [_job(1, "quality", conclusion, steps=steps)]
    return _red(jobs, {1: notes}, required_checks=["quality"], checks=[_check(1, name="quality", conclusion=conclusion)])


def test_b_a_single_required_job_that_the_host_did_not_start_is_b():
    assert classify(_single_required_job()) is Case.B


def test_b_the_gate_alone_with_empty_steps_and_a_note_is_b():
    assert classify(_red([_job(2, GATE, steps=[])], {2: NOTE})) is Case.B


@pytest.mark.parametrize(
    "facts",
    [
        pytest.param(_single_required_job(steps=STEPS), id="single-required-job-with-steps"),
        pytest.param(_single_required_job(notes=[]), id="single-required-job-no-note"),
        pytest.param(_single_required_job(notes=_failed("t.py::t")), id="single-required-job-only-failed-test-notes"),
        pytest.param(_single_required_job(conclusion="cancelled"), id="single-required-job-cancelled"),
        pytest.param(_single_required_job(conclusion="timed_out"), id="single-required-job-timed-out"),
        pytest.param(_red([_job(2, GATE, steps=[])], {}), id="gate-alone-annotations-omitted"),
        pytest.param(_red([_job(2, GATE, steps=[])], {2: []}), id="gate-alone-empty-steps-no-note"),
        pytest.param(_red([_job(2, GATE)], {2: NOTE}), id="gate-with-steps-and-a-note"),
        pytest.param(_red([_job(1, SLICE3, "success"), _job(2, GATE)], {2: NOTE}), id="ordinary-gate-failure"),
        pytest.param(_red([_job(2, GATE, "cancelled", steps=[])], {2: NOTE}), id="gate-cancelled-empty-steps"),
        pytest.param(_red([_job(2, GATE, steps=[])], {2: NOTE + _failed("t.py::t")}), id="gate-empty-steps-with-failed-test"),
    ],
)
def test_b_the_gate_supplies_evidence_only_when_it_shows_a_host_failure(facts):
    assert classify(facts) is not Case.B


def test_b_the_gate_is_exempt_from_the_rule_for_the_other_failed_jobs_only_at_its_verdict_step():
    jobs = [_job(1, SLICE3, steps=[]), _job(2, GATE)]
    assert classify(_red(jobs, {1: NOTE, 2: []})) is Case.B
    jobs = [_job(1, SLICE3, steps=[]), _job(2, GATE, steps=[])]
    assert classify(_red(jobs, {1: NOTE, 2: []})) is Case.F


@pytest.mark.parametrize("extra", [[], [{"title": "Notice", "message": "n"}]])
def test_b_empty_steps_with_a_failed_test_note_is_contradictory_and_declined(extra):
    jobs = [_job(1, SLICE3, steps=[]), _job(2, GATE)]
    assert classify(_red(jobs, {1: NOTE + _failed(f"{TEST_FILE}::t") + extra, 2: []})) is Case.F


def test_b_a_second_not_started_job_with_a_failed_test_note_declines_b():
    jobs = [_job(1, SLICE3, steps=[]), _job(2, SLICE4, steps=[]), _job(3, GATE)]
    assert classify(_red(jobs, {1: NOTE, 2: _failed(f"{TEST_FILE}::t"), 3: []})) is Case.F


# ---- Case C -------------------------------------------------------------------------


def test_c_a_cancelled_slice_and_a_failed_gate_is_c():
    assert classify(c_cancelled_slice()) is Case.C


def test_c_two_cancelled_slices_and_a_cancelled_gate_is_c():
    jobs = [_job(1, SLICE3, "cancelled"), _job(2, SLICE4, "cancelled"), _job(3, GATE, "cancelled")]
    facts = _red(jobs, {1: [], 2: [], 3: []})
    facts["runs"][0]["conclusion"] = "cancelled"
    assert classify(facts) is Case.C


def test_c_a_cancelled_slice_beside_a_failed_slice_is_f():
    jobs = [_job(1, SLICE3, "cancelled"), _job(2, SLICE4), _job(3, GATE)]
    assert classify(_red(jobs, {1: [], 2: _failed(f"{TEST_FILE}::t")})) is Case.F


def test_c_a_cancelled_slice_beside_a_failed_lint_job_is_f():
    jobs = [_job(1, SLICE3, "cancelled"), _job(2, LINT), _job(3, GATE)]
    assert classify(_red(jobs, {1: [], 2: []})) is Case.F


def test_c_a_cancelled_slice_beside_a_timed_out_job_is_f():
    jobs = [_job(1, SLICE3, "cancelled"), _job(2, SLICE4, "timed_out"), _job(3, GATE)]
    assert classify(_red(jobs, {1: [], 2: []})) is Case.F


def test_c_only_a_failed_gate_with_every_other_job_green_is_f():
    jobs = [_job(1, SLICE3, "success"), _job(3, GATE)]
    assert classify(_red(jobs, {})) is Case.F


def test_c_an_unrelated_workflow_of_the_head_that_is_still_going_is_not_c():
    facts = c_cancelled_slice()
    assert classify(facts) is Case.C
    _set_runs(facts, facts["runs"] + [_run(101, "in_progress", conclusion=None)])
    assert classify(facts) is Case.F


@pytest.mark.parametrize("status", ["queued", "in_progress", "waiting", "pending", "requested"])
def test_c_an_unrelated_workflow_in_any_running_state_is_not_c(status):
    facts = c_cancelled_slice()
    _set_runs(facts, facts["runs"] + [_run(101, status, conclusion=None, run_attempt=2)])
    assert classify(facts) is Case.F


def test_c_a_cancelled_gate_waits_while_an_unrelated_workflow_of_the_head_is_still_going():
    jobs = [_job(1, SLICE3, "cancelled"), _job(2, SLICE4, "success"), _job(3, GATE, "cancelled")]
    facts = _red(jobs, {1: [], 2: [], 3: []})
    facts["runs"][0]["conclusion"] = "cancelled"
    assert classify(facts) is Case.C
    _set_runs(facts, facts["runs"] + [_run(101, "in_progress", conclusion=None)])
    assert classify(facts) is Case.F


def test_c_an_unrelated_running_workflow_that_is_malformed_is_still_f():
    facts = c_cancelled_slice()
    _set_runs(facts, facts["runs"] + [_run(101, "in_progress", conclusion="success")])
    assert classify(facts) is Case.F


def test_c_a_cancelled_slice_that_is_not_completed_is_f():
    jobs = [_job(1, SLICE3, "cancelled", status="in_progress"), _job(3, GATE)]
    assert classify(_red(jobs, {1: []})) is Case.F


# ---- Jobs and checks that cannot be read whole --------------------------------------


@pytest.mark.parametrize("build", [a_timing_test, b_payment_note, c_cancelled_slice])
def test_a_jobs_list_that_is_not_the_whole_run_is_f(build):
    facts = build()
    facts["jobs_total"] += 1
    assert classify(facts) is Case.F
    facts["jobs_total"] -= 2
    assert classify(facts) is Case.F


@pytest.mark.parametrize("build", [a_timing_test, b_payment_note, c_cancelled_slice])
def test_a_job_with_a_missing_or_malformed_field_is_f(build):
    for field, value in (("name", None), ("status", None), ("steps", None), ("steps", "x"), ("id", "1"), ("id", True), ("conclusion", None)):
        facts = build()
        facts["jobs"][0][field] = value
        assert classify(facts) is Case.F, (field, value)
    facts = build()
    del facts["jobs"][0]["steps"]
    assert classify(facts) is Case.F


@pytest.mark.parametrize("build", [a_timing_test, b_payment_note, c_cancelled_slice])
def test_no_job_that_did_not_pass_is_f(build):
    facts = build()
    facts["jobs"] = [_job(9, SLICE3, "success")]
    facts["jobs_total"] = 1
    assert classify(facts) is Case.F


@pytest.mark.parametrize("build", [a_timing_test, b_payment_note, c_cancelled_slice])
def test_a_red_required_check_that_is_green_or_unfinished_is_f(build):
    for conclusion in ("success", "skipped", "neutral", None, ""):
        facts = build()
        facts["checks"] = [_check(conclusion=conclusion)]
        assert classify(facts) is Case.F, conclusion


@pytest.mark.parametrize("build", [a_timing_test, b_payment_note, c_cancelled_slice])
def test_a_doubled_gate_never_reaches_a_to_c(build):
    facts = _set_checks(build(), [_check(10, 7, "failure"), _check(11, 7, "failure")])
    assert classify(facts) is Case.E


# ---- Runs of the head (W) -----------------------------------------------------------


def _with_independent_running_run(build):
    facts = build()
    return _set_runs(facts, facts["runs"] + [_run(101, "in_progress", conclusion=None)])


@pytest.mark.parametrize("build", [d_no_run_at_all, e_doubled_gate])
def test_d_and_e_wait_for_every_run_of_the_head(build):
    assert classify(build()) is not Case.F
    assert classify(_with_independent_running_run(build)) is Case.F


@pytest.mark.parametrize("build, expected", [(a_timing_test, Case.A), (b_payment_note, Case.B)])
def test_a_and_b_are_not_held_by_an_independent_running_workflow_of_the_head(build, expected):
    assert classify(_with_independent_running_run(build)) is expected


@pytest.mark.parametrize("status", ["queued", "in_progress", "waiting", "pending", "requested"])
@pytest.mark.parametrize("build, expected", [(a_timing_test, Case.A), (b_payment_note, Case.B)])
def test_a_and_b_ignore_the_state_of_an_independent_running_workflow(build, expected, status):
    facts = build()
    _set_runs(facts, facts["runs"] + [_run(101, status, conclusion=None, run_attempt=2)])
    assert classify(facts) is expected


@pytest.mark.parametrize("build", [a_timing_test, b_payment_note])
def test_a_and_b_still_need_the_independent_running_workflow_to_be_well_formed(build):
    for broken in ({"id": 101}, _run(101, "in_progress", conclusion="success"), _run(101, "completed", conclusion=None),
                   _run(101, "in_progress", conclusion=None, head=OTHER), _run(100, "in_progress", conclusion=None)):
        facts = build()
        _set_runs(facts, facts["runs"] + [broken])
        assert classify(facts) is Case.F, broken
    facts = _with_independent_running_run(build)
    facts["runs_total"] += 1
    assert classify(facts) is Case.F


@pytest.mark.parametrize("build", [a_timing_test, b_payment_note])
def test_a_and_b_need_their_own_run_to_be_completed(build):
    facts = build()
    facts["runs"][0].update(status="in_progress", conclusion=None)
    assert classify(facts) is Case.F


def _cancelled_gate_with_a_failed_test():
    jobs = [_job(1, SLICE3), _job(3, GATE, "cancelled")]
    return _red(jobs, {1: _failed(f"{TEST_FILE}::t"), 3: []})


def test_a_cancelled_required_check_still_waits_while_any_run_of_the_head_is_going():
    assert classify(_cancelled_gate_with_a_failed_test()) is Case.F
    facts = _cancelled_gate_with_a_failed_test()
    _set_runs(facts, facts["runs"] + [_run(101, "in_progress", conclusion=None)])
    assert classify(facts) is Case.F
    jobs = [_job(1, SLICE3, steps=[]), _job(3, GATE, "cancelled")]
    note = [{"title": "Notice", "message": "n"}]
    facts = _red(jobs, {1: note, 3: []})
    assert classify(facts) is Case.F
    _set_runs(facts, facts["runs"] + [_run(101, "queued", conclusion=None)])
    assert classify(facts) is Case.F
    facts = _red([_job(1, SLICE3, steps=[]), _job(3, GATE)], {1: note, 3: []})
    assert classify(facts) is Case.B
    _set_runs(facts, facts["runs"] + [_run(101, "queued", conclusion=None)])
    assert classify(facts) is Case.B


@pytest.mark.parametrize("status", ["queued", "in_progress", "waiting", "pending", "requested", None, 3])
def test_a_run_that_is_not_completed_is_f(status):
    facts = e_doubled_gate()
    facts["runs"] = [_run(status=status, conclusion=None)]
    assert classify(facts) is Case.F


@pytest.mark.parametrize("build", [a_timing_test, d_no_run_at_all, e_doubled_gate])
def test_runs_that_are_partial_or_contradict_the_head_are_f(build):
    facts = build()
    facts["runs"] = facts["runs"] + [_run(102)]
    facts["runs_total"] = len(facts["runs"]) - 1
    assert classify(facts) is Case.F
    facts = build()
    facts["runs_total"] = len(facts["runs"]) + 1
    assert classify(facts) is Case.F
    facts = build()
    facts["runs"] = facts["runs"] + [_run(103, head=OTHER)]
    facts["runs_total"] = len(facts["runs"])
    assert classify(facts) is Case.F
    facts = build()
    facts["runs"] = facts["runs"] + [{"id": 5}]
    facts["runs_total"] = len(facts["runs"])
    assert classify(facts) is Case.F


@pytest.mark.parametrize("head", ["", "a" * 39, "A" * 40, "g" * 40, None, 5])
def test_a_head_that_is_not_a_commit_id_is_f(head):
    facts = e_doubled_gate()
    facts["head"] = head
    assert classify(facts) is Case.F


# ---- Case D -------------------------------------------------------------------------


def _d(**over):
    facts = d_no_run_at_all()
    facts.update(over)
    return facts


def test_d_the_threshold_is_met_exactly_at_its_value():
    assert classify(_d(elapsed_seconds=1200, threshold_seconds=1200)) is Case.D


def test_d_before_the_threshold_only_waits():
    assert classify(_d(elapsed_seconds=1199, threshold_seconds=1200)) is Case.F


def test_d_elapsed_zero_is_before_any_positive_threshold():
    assert classify(_d(elapsed_seconds=0, threshold_seconds=1200)) is Case.F


def test_d_the_threshold_is_whatever_the_caller_supplies():
    assert classify(_d(elapsed_seconds=5, threshold_seconds=5)) is Case.D
    assert classify(_d(elapsed_seconds=10**9, threshold_seconds=10**9 + 1)) is Case.F


@pytest.mark.parametrize("threshold", [0, -1, -1200, True, 1200.0, "1200", None])
def test_d_a_threshold_that_is_not_a_positive_whole_number_is_f(threshold):
    assert classify(_d(threshold_seconds=threshold)) is Case.F


@pytest.mark.parametrize("elapsed", [-1, True, 1380.0, "1380", None])
def test_d_an_elapsed_time_that_is_not_a_non_negative_whole_number_is_f(elapsed):
    assert classify(_d(elapsed_seconds=elapsed)) is Case.F


@pytest.mark.parametrize(
    "pull",
    [
        {"state": "open", "head_sha": HEAD, "mergeable": False, "base_sha": BASE},
        {"state": "open", "head_sha": HEAD, "mergeable": None, "base_sha": BASE},
        {"state": "open", "head_sha": HEAD, "mergeable": "true", "base_sha": BASE},
        {"state": "open", "head_sha": HEAD, "mergeable": 1, "base_sha": BASE},
        {"state": "open", "head_sha": HEAD, "mergeable": True, "base_sha": OTHER},
        {"state": "open", "head_sha": OTHER, "mergeable": True, "base_sha": BASE},
        {"state": "closed", "head_sha": HEAD, "mergeable": True, "base_sha": BASE},
        {"state": "open", "head_sha": HEAD, "mergeable": True},
        {"state": "open", "head_sha": HEAD, "mergeable": True, "base_sha": "short"},
        {},
    ],
)
def test_d_a_pull_request_that_is_not_mergeable_on_the_present_main_is_f(pull):
    assert classify(_d(pull=pull)) is Case.F


@pytest.mark.parametrize("main_sha", [OTHER, "", None, "b" * 39])
def test_d_main_that_moved_or_is_unreadable_is_f(main_sha):
    assert classify(_d(main_sha=main_sha)) is Case.F


def test_d_a_check_that_exists_is_not_d():
    facts = _set_checks(_d(), [_check(conclusion="success")])
    assert classify(facts) is Case.F


def test_d_a_check_of_another_name_is_ignored():
    facts = _set_checks(_d(), [_check(name="Something else")])
    assert classify(facts) is Case.D


def test_d_a_missing_check_in_the_newest_suite_only_is_not_d():
    facts = _set_checks(_d(), [_check(10, 6, "failure")])
    assert classify(facts) is Case.F


def test_d_with_no_required_check_named_is_f():
    assert classify(_d(required_checks=[])) is Case.F


def test_d_a_required_name_that_is_not_text_is_f():
    for names in ([""], [5], "All required checks pass", [GATE, ""]):
        assert classify(_d(required_checks=names)) is Case.F, names


# ---- Case E -------------------------------------------------------------------------


def test_e_a_doubled_gate_with_the_same_result_is_e():
    assert classify(_common(checks=[_check(10, 7, "success"), _check(11, 7, "success")])) is Case.E


def test_e_the_doubling_in_an_older_suite_is_decided_by_the_newest_suite():
    older_doubled = _common(checks=[_check(10, 6, "failure"), _check(11, 6, "success"), _check(12, 7, "success")])
    assert classify(older_doubled) is Case.F


def test_e_the_newest_suite_decides_even_when_listed_first():
    facts = _common(checks=[_check(12, 8, "failure"), _check(10, 7, "failure"), _check(11, 8, "success")])
    assert classify(facts) is Case.E


def test_e_a_check_with_a_missing_field_is_f():
    for field in ("id", "name", "suite"):
        facts = e_doubled_gate()
        del facts["checks"][0][field]
        assert classify(facts) is Case.F, field
    facts = e_doubled_gate()
    facts["checks"][1]["suite"] = "7"
    assert classify(facts) is Case.F


def test_e_a_conclusion_that_is_not_text_is_f():
    facts = e_doubled_gate()
    facts["checks"][0]["conclusion"] = 5
    assert classify(facts) is Case.F


OLDER_ROW_DAMAGE = {
    "status_null": lambda row: row.update(status=None),
    "status_uppercase": lambda row: row.update(status="COMPLETED"),
    "status_not_text": lambda row: row.update(status=5),
    "status_unfinished_with_a_conclusion": lambda row: row.update(status="queued"),
    "conclusion_dropped": lambda row: row.pop("conclusion"),
    "conclusion_unknown": lambda row: row.update(conclusion="weird"),
    "conclusion_not_text": lambda row: row.update(conclusion=5),
}


@pytest.mark.parametrize("damage", sorted(OLDER_ROW_DAMAGE))
def test_e_a_row_of_an_older_suite_is_history_once_its_identity_and_suite_are_valid(damage):
    """Round 3 finding 9: the status and conclusion of a row that is not in the newest suite decide nothing; two
    completed, valid matches of the newest suite are E whatever those two fields of the older row are."""
    facts = _common(checks=[_check(9, 6, "failure"), _check(10, 7, "success"), _check(11, 7, "success")])
    OLDER_ROW_DAMAGE[damage](facts["checks"][0])
    assert classify(facts) is Case.E


@pytest.mark.parametrize("damage", [
    lambda row: row.update(id=0), lambda row: row.pop("id"), lambda row: row.pop("name"), lambda row: row.update(name=5),
    lambda row: row.update(suite="6"), lambda row: row.pop("suite"), lambda row: row.update(id=10),
], ids=["id_zero", "id_missing", "name_missing", "name_not_text", "suite_text", "suite_missing", "id_repeated"])
def test_e_the_identity_and_suite_of_an_older_row_are_still_checked(damage):
    facts = _common(checks=[_check(9, 6, "failure"), _check(10, 7, "success"), _check(11, 7, "success")])
    damage(facts["checks"][0])
    assert classify(facts) is Case.F


@pytest.mark.parametrize("damage", sorted(OLDER_ROW_DAMAGE))
def test_e_a_newest_suite_row_with_the_same_damage_is_f(damage):
    facts = _common(checks=[_check(9, 6, "failure"), _check(10, 7, "success"), _check(11, 7, "success")])
    OLDER_ROW_DAMAGE[damage](facts["checks"][2])
    assert classify(facts) is Case.F


# ---- Evidence that would let several rules fire --------------------------------------


def test_a_single_green_gate_is_f():
    assert classify(_common(checks=[_check(conclusion="success")])) is Case.F


def test_two_required_names_with_one_missing_is_f():
    facts = _common(required_checks=[GATE, "quality"], checks=[_check()])
    assert classify(facts) is Case.F


def test_two_required_names_with_one_doubled_is_e():
    facts = _common(
        required_checks=[GATE, "quality"],
        checks=[_check(10, 7, "success"), _check(11, 7, "success"), _check(12, 7, name="quality")],
    )
    assert classify(facts) is Case.E


# ---- The red check is bound to the jobs of its own workflow run (finding 1) ----------

RED_BUILDS = [a_timing_test, b_payment_note, c_cancelled_slice]


def _gate(facts):
    return next(job for job in facts["jobs"] if job["name"] == GATE)


@pytest.mark.parametrize("build", RED_BUILDS)
def test_the_positive_fixtures_join_the_check_to_its_job_by_id_name_and_conclusion(build):
    facts = build()
    gate, check = _gate(facts), facts["checks"][0]
    assert (gate["id"], gate["name"], gate["conclusion"]) == (check["id"], check["name"], check["conclusion"])
    assert {job["run_id"] for job in facts["jobs"]} == {facts["runs"][0]["id"]}


@pytest.mark.parametrize("build", RED_BUILDS)
@pytest.mark.parametrize(
    "mutate",
    [
        pytest.param(lambda f: _gate(f).update(id=99), id="gate-job-id-differs-from-check-id"),
        pytest.param(lambda f: f["checks"][0].update(id=99), id="check-id-has-no-job"),
        pytest.param(lambda f: _gate(f).update(name="Other gate"), id="job-name-differs"),
        pytest.param(lambda f: _gate(f).update(conclusion="success"), id="matching-gate-job-is-green"),
        pytest.param(lambda f: _gate(f).update(conclusion="skipped"), id="matching-gate-job-is-skipped"),
        pytest.param(lambda f: f["checks"][0].update(conclusion="cancelled" if f["checks"][0]["conclusion"] == "failure" else "failure"), id="conclusions-contradict"),
        pytest.param(lambda f: [job.update(head_sha=OTHER) for job in f["jobs"]], id="jobs-of-another-head"),
        pytest.param(lambda f: f["jobs"][0].update(head_sha=OTHER), id="one-job-of-another-head"),
        pytest.param(lambda f: [job.update(run_attempt=2) for job in f["jobs"]], id="jobs-of-another-attempt"),
        pytest.param(lambda f: f["jobs"][0].update(run_attempt=2), id="one-job-of-another-attempt"),
        pytest.param(lambda f: [job.update(run_id=555) for job in f["jobs"]], id="run-id-absent-from-the-workflow-list"),
        pytest.param(lambda f: f["jobs"][0].update(run_id=101), id="jobs-of-two-runs"),
        pytest.param(lambda f: f["runs"][0].update(run_attempt=2), id="run-is-on-a-later-attempt"),
        pytest.param(lambda f: [job.pop("run_id") for job in f["jobs"]], id="run-id-missing"),
        pytest.param(lambda f: [job.pop("head_sha") for job in f["jobs"]], id="job-head-missing"),
        pytest.param(lambda f: _set_jobs(f, [job for job in f["jobs"] if job["name"] != GATE]), id="gate-job-absent"),
        pytest.param(lambda f: _set_jobs(f, []), id="no-jobs"),
    ],
)
def test_a_red_check_that_does_not_join_the_jobs_of_its_own_run_is_f(build, mutate):
    facts = build()
    facts["runs"].append(_run(101, "completed"))
    facts["runs_total"] = len(facts["runs"])
    mutate(facts)
    assert classify(facts) is Case.F


@pytest.mark.parametrize("build, expected", [(a_timing_test, Case.A), (b_payment_note, Case.B), (c_cancelled_slice, Case.C)])
def test_the_join_follows_the_run_of_the_jobs_not_the_first_run_listed(build, expected):
    facts = build()
    _set_runs(facts, [_run(101, "completed"), _run(100, "completed", run_attempt=3)])
    for job in facts["jobs"]:
        job["run_attempt"] = 3
    assert classify(facts) is expected


@pytest.mark.parametrize("build", [a_timing_test, c_cancelled_slice])
def test_a_second_failed_job_with_a_required_name_is_not_excluded(build):
    facts = build()
    facts["jobs"].append(_job(9, GATE))
    facts["jobs_total"] += 1
    facts["annotations"][9] = []
    assert classify(facts) is Case.F


def test_a_second_failed_job_with_a_required_name_is_judged_by_the_b_rules():
    facts = b_payment_note()
    facts["jobs"].append(_job(9, GATE))
    facts["jobs_total"] += 1
    facts["annotations"][9] = []
    assert classify(facts) is Case.F
    facts["jobs"][-1]["steps"] = []
    facts["annotations"][9] = NOTE
    assert classify(facts) is Case.B


def test_each_red_required_check_needs_its_own_job():
    jobs = [_job(1, SLICE3), _job(3, GATE)]
    checks = [_check(3, 7, "failure"), _check(4, 7, "failure", name="quality")]
    facts = _red(jobs, {1: _failed(f"{TEST_FILE}::t"), 3: []}, checks=checks, required_checks=[GATE, "quality"])
    assert classify(facts) is Case.F
    jobs.append(_job(4, "quality"))
    facts = _red(jobs, {1: _failed(f"{TEST_FILE}::t"), 3: [], 4: []}, checks=checks, required_checks=[GATE, "quality"])
    assert classify(facts) is Case.F


def test_a_green_required_check_needs_no_job_of_its_own():
    jobs = [_job(1, SLICE3), _job(3, GATE)]
    checks = [_check(3, 7, "failure"), _check(4, 7, "success", name="quality")]
    facts = _red(jobs, {1: _failed(f"{TEST_FILE}::t"), 3: []}, checks=checks, required_checks=[GATE, "quality"])
    assert classify(facts) is Case.A


def test_a_multibyte_gate_name_joins_and_a_multibyte_job_name_is_not_a_test_job():
    gate = "Tous les contrôles ✓ 日本語"
    jobs = [_job(1, SLICE3), _job(3, gate)]
    facts = _red(jobs, {1: _failed(f"{TEST_FILE}::t"), 3: []}, required_checks=[gate], checks=[_check(3, name=gate)])
    assert classify(facts) is Case.F
    facts["jobs"].append(_job(4, "Lint ünï ✓"))
    facts["jobs_total"] += 1
    facts["annotations"][4] = []
    assert classify(facts) is Case.F


def test_nul_in_a_job_or_step_name_is_only_text():
    facts = a_timing_test()
    facts["jobs"][1]["name"] = "Lint \x00 ✓"
    facts["jobs"][1]["steps"] = [{"name": "step \x00", "conclusion": "success"}]
    assert classify(facts) is Case.A
    facts["jobs"][0]["name"] = "Python tests / Run tests slice 3/12\x00"
    assert classify(facts) is Case.F


# ---- Validation before classification (finding 2) ------------------------------------

ALL_BUILDS = [a_timing_test, b_payment_note, c_cancelled_slice, d_no_run_at_all, d_all_runs_completed_without_the_check, e_doubled_gate]


@pytest.mark.parametrize("build", ALL_BUILDS)
@pytest.mark.parametrize("total", [None, "1", True, -1, 0, 5, 1.0])
def test_a_check_read_that_is_not_known_to_be_complete_is_f(build, total):
    facts = build()
    if facts["checks_total"] == total and type(facts["checks_total"]) is type(total):
        pytest.skip("same value")
    facts["checks_total"] = total
    assert classify(facts) is Case.F


@pytest.mark.parametrize("build", ALL_BUILDS)
def test_a_check_read_without_a_total_is_f(build):
    facts = build()
    del facts["checks_total"]
    assert classify(facts) is Case.F


def test_a_complete_empty_check_read_is_not_a_truncated_one():
    assert classify(d_no_run_at_all()) is Case.D
    facts = d_no_run_at_all()
    facts["checks_total"] = 1
    assert classify(facts) is Case.F
    facts = d_no_run_at_all()
    facts["checks_total"] = 0
    facts["checks"] = [_check(10, 7, "failure")]
    assert classify(facts) is Case.F


def test_a_check_list_that_is_not_a_list_is_f():
    for checks in (None, (), "x", {}, {"id": 1}):
        facts = d_no_run_at_all()
        facts["checks"] = checks
        assert classify(facts) is Case.F, checks


@pytest.mark.parametrize("bad_id", [0, -1, True, "3", None, 3.0])
@pytest.mark.parametrize("field", ["id", "suite"])
def test_a_check_id_or_suite_that_is_not_a_positive_whole_number_is_f(bad_id, field):
    facts = e_doubled_gate()
    facts["checks"][0][field] = bad_id
    assert classify(facts) is Case.F
    facts = a_timing_test()
    facts["checks"][0][field] = bad_id
    assert classify(facts) is Case.F


@pytest.mark.parametrize("name", [None, "", 5])
def test_a_check_name_that_is_not_text_is_f(name):
    facts = e_doubled_gate()
    facts["checks"][0]["name"] = name
    assert classify(facts) is Case.F


def test_two_copies_of_one_check_are_not_a_doubled_gate():
    facts = _common(checks=[_check(10, 7, "failure"), _check(10, 7, "failure")])
    assert classify(facts) is Case.F
    facts = _common(checks=[_check(10, 7, "failure"), _check(10, 8, "success")])
    assert classify(facts) is Case.F
    facts = _set_checks(d_no_run_at_all(), [_check(10, 7, name="a"), _check(10, 7, name="b")])
    assert classify(facts) is Case.F


def test_a_check_with_an_absent_conclusion_is_not_a_check_with_a_null_one():
    facts = e_doubled_gate()
    del facts["checks"][0]["conclusion"]
    assert classify(facts) is Case.F
    facts = e_doubled_gate()
    facts["checks"][0]["conclusion"] = None
    facts["checks"][1]["conclusion"] = None
    assert classify(facts) is Case.F, "a pending required check is never classified"


@pytest.mark.parametrize("conclusion", ["", "weird", "FAILURE", "Failure", 5, True, [], {}, "completed"])
@pytest.mark.parametrize("build", [a_timing_test, c_cancelled_slice, e_doubled_gate])
def test_an_unrecognized_check_conclusion_is_not_red(build, conclusion):
    facts = build()
    facts["checks"][0]["conclusion"] = conclusion
    assert classify(facts) is Case.F


@pytest.mark.parametrize("conclusion", ["failure", "timed_out", "action_required", "stale", "startup_failure"])
def test_every_recognized_non_passing_conclusion_is_red(conclusion):
    jobs = [_job(1, SLICE3), _job(3, GATE, conclusion)]
    assert classify(_red(jobs, {1: _failed(f"{TEST_FILE}::t"), 3: []})) is (Case.A if conclusion == "failure" else Case.F)


@pytest.mark.parametrize("build", ALL_BUILDS[:3] + ALL_BUILDS[4:])
@pytest.mark.parametrize("bad_id", [0, -1, True, "100", None])
def test_a_workflow_id_that_is_not_a_positive_whole_number_is_f(build, bad_id):
    facts = build()
    facts["runs"][0]["id"] = bad_id
    assert classify(facts) is Case.F


@pytest.mark.parametrize("build", [a_timing_test, d_all_runs_completed_without_the_check, e_doubled_gate])
def test_duplicate_workflow_ids_are_f(build):
    facts = build()
    _set_runs(facts, facts["runs"] + [dict(facts["runs"][0])])
    assert classify(facts) is Case.F


@pytest.mark.parametrize("build", ALL_BUILDS[:3] + ALL_BUILDS[4:])
@pytest.mark.parametrize("attempt", [0, -1, True, "1", None, 1.0])
def test_a_workflow_run_attempt_that_is_not_a_positive_whole_number_is_f(build, attempt):
    facts = build()
    facts["runs"][0]["run_attempt"] = attempt
    assert classify(facts) is Case.F


@pytest.mark.parametrize("build", ALL_BUILDS[:3] + ALL_BUILDS[4:])
def test_a_completed_workflow_without_a_conclusion_is_malformed(build):
    for mutate in (lambda r: r.update(conclusion=None), lambda r: r.pop("conclusion"), lambda r: r.update(conclusion=""),
                   lambda r: r.update(conclusion="weird")):
        facts = build()
        mutate(facts["runs"][0])
        assert classify(facts) is Case.F


@pytest.mark.parametrize("build", [a_timing_test, b_payment_note, d_no_run_at_all, e_doubled_gate])
@pytest.mark.parametrize(
    "run",
    [
        pytest.param(_run(101, "in_progress", conclusion="failure"), id="running-with-a-conclusion"),
        pytest.param(_run(101, "queued", conclusion="success"), id="queued-with-a-conclusion"),
        pytest.param(_run(101, "mystery", conclusion=None), id="unknown-status"),
        pytest.param({"id": 101, "head_sha": HEAD, "status": "queued", "run_attempt": 1}, id="running-conclusion-absent"),
        pytest.param({"id": 101, "head_sha": HEAD, "conclusion": None, "run_attempt": 1}, id="status-absent"),
        pytest.param("run", id="not-a-mapping"),
    ],
)
def test_a_workflow_with_an_invalid_status_and_conclusion_pair_is_f_even_if_independent(build, run):
    facts = build()
    _set_runs(facts, facts["runs"] + [run])
    assert classify(facts) is Case.F


@pytest.mark.parametrize("build", RED_BUILDS)
@pytest.mark.parametrize(
    "field, value",
    [
        ("id", 0), ("id", -1), ("id", True), ("id", "1"), ("id", None),
        ("name", None), ("name", ""), ("name", 5),
        ("status", None), ("status", "queued"), ("status", "weird"),
        ("conclusion", None), ("conclusion", ""), ("conclusion", "weird"), ("conclusion", 5),
        ("steps", None), ("steps", "x"), ("steps", ()), ("steps", {}),
        ("run_id", 0), ("run_id", True), ("run_id", "100"),
        ("run_attempt", 0), ("run_attempt", True), ("run_attempt", "1"),
        ("head_sha", "short"), ("head_sha", None), ("head_sha", OTHER),
    ],
)
def test_a_job_with_an_invalid_field_is_f(build, field, value):
    facts = build()
    facts["jobs"][0][field] = value
    assert classify(facts) is Case.F


@pytest.mark.parametrize("build", RED_BUILDS)
@pytest.mark.parametrize("field", ["id", "name", "status", "conclusion", "steps", "run_id", "head_sha"])
def test_a_job_with_a_missing_field_is_f(build, field):
    facts = build()
    del facts["jobs"][0][field]
    assert classify(facts) is Case.F


@pytest.mark.parametrize("build", RED_BUILDS)
def test_duplicate_job_ids_are_f(build):
    facts = build()
    facts["jobs"][1]["id"] = facts["jobs"][0]["id"]
    assert classify(facts) is Case.F
    facts = build()
    facts["jobs"].append(dict(facts["jobs"][0]))
    facts["jobs_total"] += 1
    assert classify(facts) is Case.F


@pytest.mark.parametrize("build", [a_timing_test, b_payment_note, c_cancelled_slice])
@pytest.mark.parametrize(
    "steps",
    [
        pytest.param([{}], id="empty-step"),
        pytest.param([{"name": "x"}], id="no-conclusion"),
        pytest.param([{"conclusion": "success"}], id="no-name"),
        pytest.param([{"name": "", "conclusion": "success"}], id="empty-name"),
        pytest.param([{"name": 5, "conclusion": "success"}], id="name-not-text"),
        pytest.param([{"name": "x", "conclusion": "weird"}], id="unrecognized-conclusion"),
        pytest.param([{"name": "x", "conclusion": None}], id="null-conclusion"),
        pytest.param(["x"], id="not-a-mapping"),
        pytest.param([None], id="none"),
        pytest.param(STEPS + [{}], id="one-bad-step-among-good"),
    ],
)
def test_a_step_with_invalid_fields_is_f(build, steps):
    facts = build()
    facts["jobs"][0]["steps"] = steps
    assert classify(facts) is Case.F


def test_a_step_with_multibyte_text_is_valid():
    facts = a_timing_test()
    facts["jobs"][0]["steps"] += [{"name": "Étape ✓ 日本語", "conclusion": "failure"}]
    assert classify(facts) is Case.F


@pytest.mark.parametrize("build", ALL_BUILDS)
def test_a_record_stored_by_the_previous_version_is_f(build):
    facts = build()
    facts.pop("checks_total")
    for run in facts["runs"]:
        run.pop("run_attempt", None)
    for job in facts.get("jobs", []):
        for key in ("run_id", "run_attempt", "head_sha"):
            job.pop(key)
    assert classify(facts) is Case.F


def test_the_input_of_the_previous_version_is_f():
    old = {
        "required_checks": [GATE], "head": HEAD, "checks": [{"id": 10, "name": GATE, "conclusion": "failure", "suite": 7}],
        "runs": [{"id": 100, "head_sha": HEAD, "status": "completed", "conclusion": "failure"}], "runs_total": 1,
        "jobs": [
            {"id": 1, "name": SLICE3, "status": "completed", "conclusion": "failure", "steps": list(STEPS)},
            {"id": 3, "name": GATE, "status": "completed", "conclusion": "failure", "steps": list(STEPS)},
        ],
        "jobs_total": 2, "annotations": {1: _failed(f"{TEST_FILE}::t"), 3: []}, "touched": ["hermes_cli/other.py"],
    }
    assert classify(old) is Case.F


# ---- Changed files and annotations are required (finding 3) --------------------------

NEEDS_TOUCHED = [a_timing_test]


@pytest.mark.parametrize("build", NEEDS_TOUCHED)
@pytest.mark.parametrize(
    "touched",
    [None, [], (), "hermes_cli/a.py", ["../x.py"], [5], ["a\x00b.py"], [""], {"a.py": 1}, ["/abs.py"], ["a.py", None]],
    ids=repr,
)
def test_an_unreadable_changed_file_list_is_f(build, touched):
    facts = build()
    facts["touched"] = touched
    assert classify(facts) is Case.F


@pytest.mark.parametrize("build", NEEDS_TOUCHED)
def test_an_omitted_changed_file_list_is_f(build):
    facts = build()
    del facts["touched"]
    assert classify(facts) is Case.F


@pytest.mark.parametrize("build, expected", [(b_payment_note, Case.B), (c_cancelled_slice, Case.C)])
def test_b_and_c_need_no_changed_file_list_and_do_not_look_at_it(build, expected):
    for touched in (["hermes_cli/other.py"], [TEST_FILE, "pyproject.toml"], ["tests/ünï.py", "日本語/x.py"],
                    None, [], "x", ["../x"], [5]):
        facts = build()
        facts["touched"] = touched
        assert classify(facts) is expected
    facts = build()
    del facts["touched"]
    assert classify(facts) is expected


def test_d_and_e_do_not_need_the_changed_files():
    assert classify(d_no_run_at_all()) is Case.D and "touched" not in d_no_run_at_all()
    assert classify(e_doubled_gate()) is Case.E and "touched" not in e_doubled_gate()


@pytest.mark.parametrize("build", [a_timing_test, c_cancelled_slice])
@pytest.mark.parametrize("annotations", [None, "x", [], (), {}, {2: []}, {"1": []}, {1: None}, {1: "x"}, {1: {}}, {1: [{}]},
                                       {1: ["x"]}, {1: [{"title": None, "message": "m"}]}], ids=repr)
def test_annotations_of_a_failed_job_that_were_not_read_or_are_malformed_are_f(build, annotations):
    facts = build()
    facts["annotations"] = annotations
    assert classify(facts) is Case.F


def test_c_an_omitted_annotation_read_is_not_a_successful_empty_one():
    facts = c_cancelled_slice()
    assert facts["annotations"][1] == []
    assert classify(facts) is Case.C
    del facts["annotations"]
    assert classify(facts) is Case.F
    facts["annotations"] = {}
    assert classify(facts) is Case.F
    facts["annotations"] = {1: [], 3: []}
    assert classify(facts) is Case.C


def test_c_a_cancelled_slice_with_notes_of_any_wording_is_c():
    for message in ("The run was canceled", "Ünï ✓ 日本語", "nul \x00 inside", "x" * 255):
        facts = c_cancelled_slice()
        facts["annotations"][1] = [{"title": "Notice", "message": message}]
        assert classify(facts) is Case.C, message


def test_c_the_annotations_of_a_passing_job_are_not_needed_nor_checked():
    facts = c_cancelled_slice()
    facts["annotations"] = {1: [], 2: "garbage", 3: [], 7: None}
    assert classify(facts) is Case.C


def test_b_a_not_started_slice_with_unread_or_malformed_annotations_is_f():
    for annotations in (None, {}, {2: []}, {1: None}, {1: [{}]}, {1: "x"}):
        facts = b_payment_note()
        facts["annotations"] = annotations
        assert classify(facts) is Case.F, annotations


# ---- Annotation reads of the matched gate are validated for every case (round 3, finding 1) ----

GATE_NOTE_BUILDS = [
    pytest.param(a_timing_test, 3, Case.A, id="A"),
    pytest.param(b_payment_note, 2, Case.B, id="B"),
    pytest.param(c_cancelled_slice, 3, Case.C, id="C"),
]
BAD_NOTE_READS = [
    None, "x", 0, {}, "", [{}], ["x"], [{"title": None, "message": "m"}], [{"message": "m"}], [{"title": "t", "level": 5}],
    [{"title": "Failed test"}], [{"title": "Failed test", "message": None}], (),
]


@pytest.mark.parametrize("build, gate_id, expected", GATE_NOTE_BUILDS)
def test_a_gate_with_an_omitted_annotation_read_is_f(build, gate_id, expected):
    facts = build()
    assert gate_id in facts["annotations"]
    del facts["annotations"][gate_id]
    assert classify(facts) is Case.F


@pytest.mark.parametrize("build, gate_id, expected", GATE_NOTE_BUILDS)
@pytest.mark.parametrize("notes", BAD_NOTE_READS, ids=repr)
def test_a_gate_with_a_malformed_annotation_read_is_f(build, gate_id, expected, notes):
    facts = build()
    facts["annotations"][gate_id] = notes
    assert classify(facts) is Case.F


@pytest.mark.parametrize("build, gate_id, expected", GATE_NOTE_BUILDS)
def test_a_gate_with_a_successful_empty_annotation_read_keeps_its_case(build, gate_id, expected):
    facts = build()
    facts["annotations"][gate_id] = []
    assert classify(facts) is expected


@pytest.mark.parametrize("build, gate_id, expected", GATE_NOTE_BUILDS)
def test_gate_notes_of_any_wording_do_not_change_the_case(build, gate_id, expected):
    for message in ("Process completed with exit code 1.", "Ünï ✓ 日本語", "nul \x00 inside", "x" * 255):
        facts = build()
        facts["annotations"][gate_id] = [{"title": "Notice", "message": message}]
        assert classify(facts) is expected, message


@pytest.mark.parametrize("build, gate_id, expected", GATE_NOTE_BUILDS)
def test_a_gate_with_failed_test_notes_is_f_because_the_gate_has_no_named_test_step(build, gate_id, expected):
    facts = build()
    facts["annotations"][gate_id] = _failed("t.py::t")
    assert classify(facts) is Case.F


@pytest.mark.parametrize("build, gate_id, expected", GATE_NOTE_BUILDS)
def test_the_previous_version_input_without_gate_notes_is_f(build, gate_id, expected):
    facts = build()
    facts["annotations"] = {k: v for k, v in facts["annotations"].items() if k != gate_id}
    assert classify(facts) is Case.F


# ---- The run join: workflow and required-gate outcomes agree, every selected check is settled (finding 2) ----

@pytest.mark.parametrize("build, expected", [(a_timing_test, Case.A), (b_payment_note, Case.B), (c_cancelled_slice, Case.C)])
def test_a_completed_run_that_matches_its_red_gate_keeps_its_case(build, expected):
    for conclusion in ("failure", "cancelled", "timed_out"):
        facts = build()
        facts["runs"][0]["conclusion"] = conclusion
        assert classify(facts) is expected, conclusion


@pytest.mark.parametrize("build", RED_BUILDS)
@pytest.mark.parametrize("conclusion", ["success", "skipped", "neutral"])
def test_a_run_that_succeeded_while_its_required_gate_failed_is_f(build, conclusion):
    facts = build()
    assert facts["checks"][0]["conclusion"] in ("failure", "cancelled")
    facts["runs"][0]["conclusion"] = conclusion
    assert classify(facts) is Case.F


@pytest.mark.parametrize("conclusion", ["success", "skipped", "neutral"])
def test_a_run_that_succeeded_while_its_cancelled_gate_is_red_is_f(conclusion):
    facts = _cancelled_gate_with_a_failed_test()
    assert classify(facts) is Case.F
    facts["runs"][0]["conclusion"] = conclusion
    assert classify(facts) is Case.F


def _gate_and_quality(quality_conclusion, run_conclusion):
    jobs = [_job(1, SLICE3), _job(3, GATE), _job(4, "quality", quality_conclusion)]
    checks = [_check(3, 7, "failure"), _check(4, 7, quality_conclusion, name="quality")]
    facts = _red(jobs, {1: _failed(f"{TEST_FILE}::t"), 3: [], 4: []}, checks=checks, required_checks=[GATE, "quality"])
    facts["runs"][0]["conclusion"] = run_conclusion
    return facts


def test_a_green_required_job_of_a_failed_run_does_not_stand_in_the_way_but_a_red_one_does():
    assert classify(_gate_and_quality("failure", "failure")) is Case.F
    for green in ("success", "skipped", "neutral"):
        for run in ("failure", "cancelled"):
            assert classify(_gate_and_quality(green, run)) is Case.A, (green, run)
        assert classify(_gate_and_quality(green, "success")) is Case.F, green


def test_a_passing_required_check_of_another_run_is_not_judged_by_this_run():
    facts = _gate_and_quality("success", "failure")
    facts["jobs"] = [job for job in facts["jobs"] if job["name"] != "quality"]
    facts["jobs_total"] = len(facts["jobs"])
    assert classify(facts) is Case.A


def test_a_joined_passing_required_check_must_agree_with_its_job():
    facts = _gate_and_quality("failure", "failure")
    facts["checks"][1]["conclusion"] = "success"
    assert classify(facts) is Case.F
    facts = _gate_and_quality("failure", "failure")
    facts["jobs"][2]["name"] = "other"
    facts["checks"][1]["conclusion"] = "success"
    assert classify(facts) is Case.F


@pytest.mark.parametrize("build", RED_BUILDS)
def test_a_second_selected_required_check_that_is_unfinished_is_f(build):
    facts = build()
    facts["required_checks"] = [GATE, "quality"]
    facts["checks"].append(_check(40, 7, None, name="quality"))
    facts["checks_total"] = len(facts["checks"])
    assert classify(facts) is Case.F


@pytest.mark.parametrize("build, expected", [(a_timing_test, Case.A), (b_payment_note, Case.B), (c_cancelled_slice, Case.C)])
def test_a_second_selected_required_check_that_passed_leaves_the_case(build, expected):
    facts = build()
    facts["required_checks"] = [GATE, "quality"]
    facts["checks"].append(_check(40, 7, "success", name="quality"))
    facts["checks_total"] = len(facts["checks"])
    assert classify(facts) is expected


@pytest.mark.parametrize("build, expected", [(a_timing_test, Case.A), (b_payment_note, Case.B)])
def test_passing_other_checks_and_unrelated_running_workflows_keep_the_case(build, expected):
    facts = build()
    facts["checks"].append(_check(50, 7, "success", name="Lint / ruff"))
    facts["checks_total"] = len(facts["checks"])
    _set_runs(facts, facts["runs"] + [_run(101, "in_progress", conclusion=None)])
    assert classify(facts) is expected


# ---- The named test step must report the failure (finding 3) ----------------------------

def _a_with_steps(steps):
    facts = a_timing_test()
    facts["jobs"][0]["steps"] = steps
    return facts


def test_the_positive_fixture_uses_the_real_workflow_step_name():
    steps = a_timing_test()["jobs"][0]["steps"]
    assert [s["name"] for s in steps if s["conclusion"] == "failure"] == ["Run tests (slice 3/12)"]
    assert classify(_a_with_steps(steps)) is Case.A


def _setup_failed(test_step):
    return [
        {"name": "Set up job", "conclusion": "success"},
        {"name": "Install dependencies", "conclusion": "failure"},
        test_step,
    ]


def test_a_setup_failure_with_the_test_step_skipped_and_complete_notes_is_f():
    steps = _setup_failed({"name": "Run tests (slice 3/12)", "conclusion": "skipped"})
    assert classify(_a_with_steps(steps)) is Case.F


@pytest.mark.parametrize("conclusion", ["skipped", "success", "neutral", "cancelled", "timed_out"])
def test_a_named_test_step_that_did_not_fail_with_complete_notes_is_f(conclusion):
    steps = _slice_steps(SLICE3, conclusion)
    assert classify(_a_with_steps(steps)) is Case.F


def test_a_missing_named_test_step_with_complete_notes_is_f():
    for steps in (
        [],
        STEPS,
        [{"name": "Run tests", "conclusion": "failure"}],
        [{"name": "Run tests (slice 4/12)", "conclusion": "failure"}],
        [{"name": "run tests (slice 3/12)", "conclusion": "failure"}],
        [{"name": "Run tests (slice 3/12) ", "conclusion": "failure"}],
        [{"name": "Run tests (slice 3/12)\x00", "conclusion": "failure"}],
        [{"name": "Run tests (slice 3/１2)", "conclusion": "failure"}],
    ):
        assert classify(_a_with_steps(steps)) is Case.F, steps


def test_a_named_test_step_listed_twice_is_f():
    named = {"name": "Run tests (slice 3/12)", "conclusion": "failure"}
    assert classify(_a_with_steps([named, dict(named)])) is Case.F
    assert classify(_a_with_steps([named, {"name": "Run tests (slice 3/12)", "conclusion": "success"}])) is Case.F


def test_the_named_step_of_every_failed_slice_must_fail():
    jobs = [_job(1, SLICE3), _job(2, SLICE4), _job(3, GATE)]
    notes = {1: _failed(f"{TEST_FILE}::a"), 2: _failed(f"{TEST_FILE}::b"), 3: []}
    assert classify(_red(jobs, notes)) is Case.A
    jobs[1]["steps"] = _slice_steps(SLICE4, "skipped")
    assert classify(_red(jobs, notes)) is Case.F


def test_a_multibyte_extra_step_beside_the_named_step_is_fine():
    steps = _slice_steps(SLICE3, "failure") + [{"name": "Étape ✓ 日本語 \x00", "conclusion": "success"}]
    assert classify(_a_with_steps(steps)) is Case.A


# ---- Clipped or oversized values (finding 4) -----------------------------------------------

def _test_id(length, filler="t"):
    base = f"{TEST_FILE}::"
    return base + filler * (length - len(base))


def _a_with_ids(*ids, count=None):
    jobs = [_job(1, SLICE3), _job(3, GATE)]
    return _red(jobs, {1: _failed(*ids, count=count), 3: []})


def test_a_test_id_longer_than_the_annotation_projection_cap_is_f_and_one_of_exactly_the_cap_is_whole():
    full = _test_id(293)
    assert len(full) == 293
    assert classify(_a_with_ids(full)) is Case.F
    assert classify(_a_with_ids(full[:257])) is Case.F
    assert classify(_a_with_ids(full[:256])) is Case.A


@pytest.mark.parametrize(
    "length, expected",
    [(1 + len(TEST_FILE) + 2, Case.A), (255, Case.A), (256, Case.A), (257, Case.F), (5000, Case.F)],
)
def test_a_test_id_over_the_projection_cap_may_be_clipped(length, expected):
    assert classify(_a_with_ids(_test_id(length))) is expected


def test_one_clipped_id_among_whole_ones_is_f():
    assert classify(_a_with_ids(f"{TEST_FILE}::a", _test_id(257))) is Case.F
    assert classify(_a_with_ids(f"{TEST_FILE}::a", _test_id(256))) is Case.A


def test_a_count_with_thousands_of_digits_is_f_and_never_raises():
    for digits in ("9" * 4301, "1" + "0" * 4300, "0" * 4301, "1" * 10_000, "9" * 4300, "9" * 20):
        facts = _a_with_ids(f"{TEST_FILE}::a", count=digits)
        assert classify(facts) is Case.F, len(digits)


def test_a_count_with_leading_zeros_is_f():
    assert classify(_a_with_ids(f"{TEST_FILE}::a", count="01")) is Case.F
    assert classify(_a_with_ids(f"{TEST_FILE}::a", count="0" * 5000 + "1")) is Case.F


@pytest.mark.parametrize("count", ["0", "00", "-1", "+1", "1.0", "１", " 1", "1 ", "", "१"])
def test_a_count_that_is_not_the_number_of_ids_is_f(count):
    assert classify(_a_with_ids(f"{TEST_FILE}::a", count=count)) is Case.F


def test_a_count_note_with_nul_text_is_f():
    assert classify(_a_with_ids(f"{TEST_FILE}::a", count="1\x00")) is Case.F


# ---- Round 3: the closed list (owner decision 225g) ------------------------------------------------
# A case A to E is returned only when every fact it needs is present, whole, unclipped, not blank, not
# masked and in agreement with the other facts. Every other input is F.

PINNED_CASE_FACTS = {
    Case.A: ("R", "W", "J", "A", "C", "S"),
    Case.B: ("R", "W", "J", "A", "S"),
    Case.C: ("R", "W", "J", "A", "S"),
    Case.D: ("R", "W", "P", "M", "K"),
    Case.E: ("R", "W"),
}
PINNED_FACT_KEYS = {
    "R": ("required_checks", "head", "checks", "checks_total"),
    "W": ("runs", "runs_total"),
    "J": ("jobs", "jobs_total"),
    "A": ("annotations",),
    "C": ("touched",),
    "S": ("jobs",),
    "P": ("pull",),
    "M": ("main_sha",),
    "K": ("elapsed_seconds", "threshold_seconds"),
}
BUILDS_BY_CASE = {
    Case.A: [a_timing_test],
    Case.B: [b_payment_note],
    Case.C: [c_cancelled_slice],
    Case.D: [d_no_run_at_all, d_all_runs_completed_without_the_check],
    Case.E: [e_doubled_gate],
}
RED_BUILDS_BY_CASE = [pytest.param(a_timing_test, id="A"), pytest.param(b_payment_note, id="B"), pytest.param(c_cancelled_slice, id="C")]


def _keys_of(case):
    return {key for fact in cause.CASE_FACTS[case] for key in cause.FACT_KEYS[fact]}


def test_the_closed_list_names_exactly_the_cases_a_to_e_with_their_facts():
    assert {case: tuple(facts) for case, facts in cause.CASE_FACTS.items()} == PINNED_CASE_FACTS
    assert Case.F not in cause.CASE_FACTS
    assert {fact: tuple(keys) for fact, keys in cause.FACT_KEYS.items()} == PINNED_FACT_KEYS


def test_the_module_text_states_the_closed_list_rule():
    text = " ".join(cause.__doc__.split())
    assert "closed list" in text
    assert "present, whole, unclipped, not blank, not masked and consistent" in text


@pytest.mark.parametrize("case", list(BUILDS_BY_CASE), ids=lambda case: case.value)
def test_each_closed_list_names_facts_that_the_positive_fixture_holds(case):
    for build in BUILDS_BY_CASE[case]:
        facts = build()
        assert classify(facts) is case
        assert _keys_of(case) <= set(facts)


@pytest.mark.parametrize("case", list(BUILDS_BY_CASE), ids=lambda case: case.value)
def test_removing_each_listed_fact_one_at_a_time_yields_f(case):
    for build in BUILDS_BY_CASE[case]:
        for fact in cause.CASE_FACTS[case]:
            facts = build()
            for key in cause.FACT_KEYS[fact]:
                del facts[key]
            assert classify(facts) is Case.F, (fact, build.__name__)
        for key in _keys_of(case):
            facts = build()
            del facts[key]
            assert classify(facts) is Case.F, (key, build.__name__)
            facts = build()
            facts[key] = None
            assert classify(facts) is Case.F, (key, build.__name__)


# ---- One negative row per fact: missing, None, wrong type, empty, blank, cut, masked, contradicting ----


def _set(key, value):
    def mutate(facts):
        facts[key] = value

    return mutate


def _drop(key):
    def mutate(facts):
        del facts[key]

    return mutate


def _rows(key, *values):
    return [(key, f"{key}={value!r}"[:48], _set(key, value)) for value in values]


def _gate_job(facts):
    return next(job for job in facts["jobs"] if job["name"] == GATE)


def _total_rows(key):
    def plus(delta):
        return lambda facts: facts.__setitem__(key, facts[key] + delta)

    return [
        *_rows(key, None, True, False, "1", 1.0, -1, [], {}),
        (key, f"{key}+1-cut", plus(1)),
        (key, f"{key}-1-short", plus(-1)),
    ]


def _check_with(**over):
    return lambda facts: _set_checks(facts, [{**_check(facts["checks"][0]["id"]), **over}])


def _job_field(index, field, value):
    return lambda facts: facts["jobs"][index].__setitem__(field, value)


def _add_pending_second_required(facts):
    facts["required_checks"] = [GATE, "quality"]
    _set_checks(facts, [*facts["checks"], _check(40, 7, None, "quality")])


BLANK_TEXTS = ["", " ", "\t", "\n", " \t\n", " ", "　", " "]
MASKED_TEXTS = ["*", "***", "…", "...", "[REDACTED]", "[redacted]", "####", "?"]

RED_KEYS = ("required_checks", "head", "checks", "checks_total", "runs", "runs_total", "jobs", "jobs_total", "annotations", "touched")
RED_ROWS = [
    *[(key, f"missing-{key}", _drop(key)) for key in RED_KEYS],
    *_rows("required_checks", None, GATE, (GATE,), [], [None], [5], [GATE, GATE], ["No such check"], *[[b] for b in BLANK_TEXTS[1:]], *[[m] for m in MASKED_TEXTS]),
    *_rows("head", None, "", " ", "*" * 40, "a" * 39, "a" * 41, "A" * 40, 5, True, b"a" * 40, OTHER),
    *_rows("checks", None, "x", {}),
    ("checks", "empty-complete-read", lambda facts: _set_checks(facts, [])),
    ("checks", "entry-none", lambda facts: _set_checks(facts, [None])),
    ("checks", "entry-empty", lambda facts: _set_checks(facts, [{}])),
    ("checks", "gate-pending", lambda facts: facts["checks"][0].update(conclusion=None)),
    ("checks", "second-required-pending", _add_pending_second_required),
    *[("checks", f"gate-check-{field}={value!r}", _check_with(**{field: value}))
      for field, value in [("name", b) for b in BLANK_TEXTS] + [("name", m) for m in MASKED_TEXTS]
      + [("name", None), ("id", True), ("id", 0), ("suite", 0), ("suite", True), ("conclusion", ""), ("conclusion", "FAILURE"), ("conclusion", 5)]],
    *_total_rows("checks_total"),
    *_rows("runs", None, "x", {}),
    ("runs", "empty-complete-read", lambda facts: _set_runs(facts, [])),
    ("runs", "entry-none", lambda facts: _set_runs(facts, [None])),
    ("runs", "entry-empty", lambda facts: _set_runs(facts, [{}])),
    ("runs", "run-of-another-head", lambda facts: _set_runs(facts, [_run(head=OTHER)])),
    ("runs", "run-of-another-attempt", lambda facts: _set_runs(facts, [_run(run_attempt=2)])),
    ("runs", "run-of-the-jobs-missing", lambda facts: _set_runs(facts, [_run(999)])),
    ("runs", "run-pending", lambda facts: _set_runs(facts, [_run(status="in_progress", conclusion=None)])),
    ("runs", "run-blank-status", lambda facts: _set_runs(facts, [_run(status=" ")])),
    ("runs", "run-without-conclusion", lambda facts: _set_runs(facts, [_run(conclusion=None)])),
    ("runs", "duplicate-run", lambda facts: _set_runs(facts, [_run(), _run()])),
    *[("runs", f"run-{conclusion}-but-gate-failed", lambda facts, c=conclusion: facts["runs"][0].update(conclusion=c))
      for conclusion in ("success", "skipped", "neutral")],
    *_total_rows("runs_total"),
    *_rows("jobs", None, "x", {}),
    ("jobs", "empty-complete-read", lambda facts: _set_jobs(facts, [])),
    ("jobs", "entry-none", lambda facts: _set_jobs(facts, [None])),
    ("jobs", "entry-empty", lambda facts: _set_jobs(facts, [{}])),
    *[("jobs", f"job-name={value!r}", _job_field(0, "name", value)) for value in BLANK_TEXTS + MASKED_TEXTS],
    *[("jobs", f"job-steps={value!r}", _job_field(0, "steps", value))
      for value in (None, "x", {}, [None], [{}], [{"name": " ", "conclusion": "failure"}], [{"name": "***", "conclusion": "failure"}],
                    [{"name": "Run", "conclusion": ""}], [{"name": "Run", "conclusion": None}])],
    ("jobs", "gate-job-green-while-check-failed", lambda facts: _gate_job(facts).update(conclusion="success")),
    ("jobs", "gate-job-cancelled-while-check-failed", lambda facts: _gate_job(facts).update(conclusion="cancelled")),
    ("jobs", "gate-job-running", lambda facts: _gate_job(facts).update(status="in_progress")),
    ("jobs", "job-of-another-head", _job_field(0, "head_sha", OTHER)),
    ("jobs", "job-of-another-run", _job_field(0, "run_id", 999)),
    *_total_rows("jobs_total"),
    *_rows("annotations", None, "x", [], (), {}, {"1": []}, {True: []}),
    *_rows("touched", None, "x", {}, [], [""], [None], [5], [True], ["a", "a"], ["../x"], ["/abs"], ["a\x00b"], ["a\nb"], ["a\x85b"],
           ["tests/x.py", " "], ["a/ /b"], [" a"], ["a "], *[[b] for b in BLANK_TEXTS[1:]], *[[m] for m in MASKED_TEXTS], ["src/***/x.py"], ["a...b.py"],
           ["[REDACTED]"]),
]


@pytest.mark.parametrize(
    "build, row",
    [pytest.param(build.values[0], row, id=f"{row[0]}:{row[1]}-{build.id}")
     for build in RED_BUILDS_BY_CASE for row in RED_ROWS if row[0] != "touched" or build.id == "A"],
)
def test_a_to_c_each_fact_that_is_missing_wrong_empty_blank_cut_masked_or_contradicting_is_f(build, row):
    key, label, mutate = row
    facts = build()
    mutate(facts)
    assert repr(facts) != repr(build()), "the row must change the fixture"
    assert classify(facts) is Case.F


def test_every_fact_of_cases_b_and_c_has_rows_of_each_kind():
    keys_with_rows = {row[0] for row in RED_ROWS}
    for case in (Case.B, Case.C):
        assert _keys_of(case) <= keys_with_rows
    for key in RED_KEYS:
        labels = [row[1] for row in RED_ROWS if row[0] == key]
        assert any(label.startswith("missing-") for label in labels), key
        assert len(labels) >= 5, key


D_KEYS = ("required_checks", "head", "checks", "checks_total", "runs", "runs_total", "pull", "main_sha", "elapsed_seconds", "threshold_seconds")


def _pull_with(**over):
    return lambda facts: facts.__setitem__("pull", {**facts["pull"], **over})


def _pull_without(key):
    return lambda facts: facts["pull"].pop(key)


D_ROWS = [
    *[(key, f"missing-{key}", _drop(key)) for key in D_KEYS],
    *_rows("required_checks", None, GATE, [], [None], [5], [GATE, GATE], *[[b] for b in BLANK_TEXTS[1:]], *[[m] for m in MASKED_TEXTS]),
    *_rows("head", None, "", " ", "*" * 40, "a" * 39, "A" * 40, 5, True, OTHER),
    *_rows("checks", None, "x", {}),
    ("checks", "entry-none", lambda facts: _set_checks(facts, [None])),
    ("checks", "entry-empty", lambda facts: _set_checks(facts, [{}])),
    ("checks", "the-check-exists-failed", lambda facts: _set_checks(facts, [_check()])),
    ("checks", "the-check-exists-green", lambda facts: _set_checks(facts, [_check(conclusion="success")])),
    ("checks", "the-check-exists-pending", lambda facts: _set_checks(facts, [_check(conclusion=None)])),
    ("checks", "blank-name-entry", lambda facts: _set_checks(facts, [_check(name=" ")])),
    *_total_rows("checks_total"),
    *_rows("runs", None, "x", {}),
    ("runs", "entry-none", lambda facts: _set_runs(facts, [None])),
    ("runs", "entry-empty", lambda facts: _set_runs(facts, [{}])),
    ("runs", "a-run-still-going", lambda facts: _set_runs(facts, [*facts["runs"], _run(77, "in_progress", conclusion=None)])),
    ("runs", "a-run-queued", lambda facts: _set_runs(facts, [*facts["runs"], _run(77, "queued", conclusion=None)])),
    ("runs", "run-of-another-head", lambda facts: _set_runs(facts, [*facts["runs"], _run(77, head=OTHER)])),
    ("runs", "run-blank-status", lambda facts: _set_runs(facts, [*facts["runs"], _run(77, status=" ")])),
    ("runs", "run-completed-without-conclusion", lambda facts: _set_runs(facts, [*facts["runs"], _run(77, conclusion=None)])),
    *_total_rows("runs_total"),
    *_rows("pull", None, "x", [], {}, {"state": "open"}),
    ("pull", "closed", _pull_with(state="closed")),
    ("pull", "merged", _pull_with(state="merged")),
    *[("pull", f"state={value!r}", _pull_with(state=value)) for value in (None, 5, *BLANK_TEXTS, *MASKED_TEXTS)],
    ("pull", "head-moved", _pull_with(head_sha=OTHER)),
    *[("pull", f"head_sha={value!r}", _pull_with(head_sha=value)) for value in (None, "", " ", "*" * 40, "A" * 40, 5)],
    *[("pull", f"mergeable={value!r}", _pull_with(mergeable=value)) for value in (None, False, "true", 1, 0, "")],
    ("pull", "base-moved", _pull_with(base_sha=OTHER)),
    *[("pull", f"base_sha={value!r}", _pull_with(base_sha=value)) for value in (None, "", " ", "*" * 40, "B" * 40, 5)],
    *[("pull", f"missing-{field}", _pull_without(field)) for field in ("state", "head_sha", "mergeable", "base_sha")],
    *_rows("main_sha", None, "", *BLANK_TEXTS[1:], *MASKED_TEXTS, "*" * 40, OTHER, "B" * 40, "b" * 39, 5, True),
    *_rows("elapsed_seconds", None, True, False, "1380", 1380.0, -1, 1199, 0, [], {}, *BLANK_TEXTS[1:], *MASKED_TEXTS),
    *_rows("threshold_seconds", None, True, False, "1200", 1200.0, 0, -1, 1381, [], {}, *BLANK_TEXTS[1:], *MASKED_TEXTS),
]


@pytest.mark.parametrize("build", [d_no_run_at_all, d_all_runs_completed_without_the_check], ids=["no-run", "all-completed"])
@pytest.mark.parametrize("row", D_ROWS, ids=lambda row: f"{row[0]}:{row[1]}")
def test_d_each_fact_that_is_missing_wrong_empty_blank_cut_masked_or_contradicting_is_f(build, row):
    key, label, mutate = row
    facts = build()
    mutate(facts)
    assert repr(facts) != repr(build()), "the row must change the fixture"
    assert classify(facts) is Case.F


def test_every_fact_of_case_d_has_rows():
    assert _keys_of(Case.D) <= {row[0] for row in D_ROWS}
    for key in D_KEYS:
        assert len([row for row in D_ROWS if row[0] == key]) >= 5, key


def test_d_with_a_huge_but_whole_elapsed_time_is_still_d():
    facts = d_no_run_at_all()
    facts["elapsed_seconds"] = 10**400
    assert classify(facts) is Case.D


E_KEYS = ("required_checks", "head", "checks", "checks_total", "runs", "runs_total")
E_ROWS = [
    *[(key, f"missing-{key}", _drop(key)) for key in E_KEYS],
    *_rows("required_checks", None, GATE, [], [None], [5], [GATE, GATE], *[[b] for b in BLANK_TEXTS[1:]], *[[m] for m in MASKED_TEXTS]),
    ("required_checks", "second-required-name-missing", _set("required_checks", [GATE, "quality"])),
    *_rows("head", None, "", " ", "*" * 40, "a" * 39, "A" * 40, 5, True, OTHER),
    *_rows("checks", None, "x", {}),
    ("checks", "empty", lambda facts: _set_checks(facts, [])),
    ("checks", "entry-none", lambda facts: _set_checks(facts, [None, _check(11, 7, "success")])),
    ("checks", "entry-empty", lambda facts: _set_checks(facts, [{}, _check(11, 7, "success")])),
    ("checks", "not-doubled", lambda facts: _set_checks(facts, [_check(10, 7, "failure")])),
    ("checks", "doubled-in-two-suites-only", lambda facts: _set_checks(facts, [_check(10, 6, "failure"), _check(11, 7, "success")])),
    ("checks", "doubled-one-pending", lambda facts: _set_checks(facts, [_check(10, 7, None), _check(11, 7, "success")])),
    ("checks", "doubled-both-pending", lambda facts: _set_checks(facts, [_check(10, 7, None), _check(11, 7, None)])),
    ("checks", "doubled-blank-name", lambda facts: _set_checks(facts, [_check(10, 7, "failure", " "), _check(11, 7, "success", " ")])),
    ("checks", "doubled-same-id", lambda facts: _set_checks(facts, [_check(10, 7, "failure"), _check(10, 7, "success")])),
    ("checks", "doubled-unknown-conclusion", lambda facts: _set_checks(facts, [_check(10, 7, "weird"), _check(11, 7, "success")])),
    *_total_rows("checks_total"),
    *_rows("runs", None, "x", {}),
    ("runs", "entry-none", lambda facts: _set_runs(facts, [None])),
    ("runs", "entry-empty", lambda facts: _set_runs(facts, [{}])),
    ("runs", "a-run-still-going", lambda facts: _set_runs(facts, [*facts["runs"], _run(77, "in_progress", conclusion=None)])),
    ("runs", "run-of-another-head", lambda facts: _set_runs(facts, [_run(head=OTHER)])),
    ("runs", "run-blank-status", lambda facts: _set_runs(facts, [_run(status=" ")])),
    *_total_rows("runs_total"),
]


@pytest.mark.parametrize("row", E_ROWS, ids=lambda row: f"{row[0]}:{row[1]}")
def test_e_each_fact_that_is_missing_wrong_empty_blank_cut_masked_or_contradicting_is_f(row):
    key, label, mutate = row
    facts = e_doubled_gate()
    mutate(facts)
    assert repr(facts) != repr(e_doubled_gate()), "the row must change the fixture"
    assert classify(facts) is Case.F


def test_every_fact_of_case_e_has_rows():
    assert _keys_of(Case.E) <= {row[0] for row in E_ROWS}
    for key in E_KEYS:
        assert len([row for row in E_ROWS if row[0] == key]) >= 4, key


# ---- Check notes (annotations) of every job that did not pass, the gate included -----------------

NOTE_JOBS = [
    pytest.param(a_timing_test, 3, id="A-gate"),
    pytest.param(a_timing_test, 1, id="A-slice"),
    pytest.param(b_payment_note, 2, id="B-gate"),
    pytest.param(b_payment_note, 1, id="B-host-job"),
    pytest.param(c_cancelled_slice, 3, id="C-gate"),
    pytest.param(c_cancelled_slice, 1, id="C-slice"),
]
BAD_ENTRIES = [
    {},
    {"message": "m"},
    None,
    "x",
    {"title": None, "message": "m"},
    {"title": 5, "message": "m"},
    {"title": "Notice", "level": "info"},
    *[{"title": blank, "message": "m"} for blank in BLANK_TEXTS],
    *[{"title": blank, "message": blank} for blank in BLANK_TEXTS],
    *[{"title": mask, "message": "m"} for mask in MASKED_TEXTS],
    {"title": " [REDACTED] ", "message": "m"},
    {"title": "Failed test"},
    {"title": "Failed test", "message": None},
    {"title": "Failed test", "message": 5},
    *[{"title": "Failed test", "message": blank} for blank in BLANK_TEXTS],
    *[{"title": "Failed test", "message": mask} for mask in MASKED_TEXTS],
    {"title": "Failed test", "message": " [REDACTED] "},
]


@pytest.mark.parametrize("build, job_id", NOTE_JOBS)
@pytest.mark.parametrize("entry", BAD_ENTRIES, ids=repr)
def test_a_note_that_is_missing_blank_or_masked_makes_the_read_unusable(build, job_id, entry):
    alone = build()
    alone["annotations"][job_id] = [entry]
    assert classify(alone) is Case.F
    beside = build()
    beside["annotations"][job_id] = [*beside["annotations"][job_id], entry]
    assert classify(beside) is Case.F


@pytest.mark.parametrize("build, job_id", NOTE_JOBS)
@pytest.mark.parametrize("read", [None, "x", 0, {}, "", (), [], [[]]], ids=repr)
def test_a_note_read_that_is_absent_or_not_a_list_of_notes_is_f_but_a_list_is_a_read(build, job_id, read):
    facts = build()
    facts["annotations"][job_id] = read
    expected = Case.F
    if read == [] and not (build is b_payment_note and job_id == 1) and not (build is a_timing_test and job_id == 1):
        expected = build_case(build)
    assert classify(facts) is expected


def build_case(build):
    return {a_timing_test: Case.A, b_payment_note: Case.B, c_cancelled_slice: Case.C}[build]


@pytest.mark.parametrize("build, job_id", NOTE_JOBS)
def test_an_omitted_note_entry_is_f(build, job_id):
    facts = build()
    del facts["annotations"][job_id]
    assert classify(facts) is Case.F


@pytest.mark.parametrize("build", RED_BUILDS_BY_CASE)
def test_a_note_with_multibyte_text_is_a_whole_note(build):
    facts = build()
    gate = _gate_job(facts)["id"]
    facts["annotations"][gate] = [{"title": "Hinweis ✓", "message": "日本語 – Zahlung fällig"}]
    assert classify(facts) is build_case(build)


@pytest.mark.parametrize("build", RED_BUILDS_BY_CASE)
def test_a_gate_note_that_says_something_keeps_its_case_whatever_the_wording(build):
    facts = build()
    gate = _gate_job(facts)["id"]
    facts["annotations"][gate] = [{"title": "Process completed", "message": "Process completed with exit code 1."}]
    assert classify(facts) is build_case(build)


def test_the_notes_of_a_passing_job_are_not_read():
    facts = a_timing_test()
    facts["annotations"][2] = [{}, None, "junk"]
    assert classify(facts) is Case.A


# ---- Failed test ids and the count note (T) ------------------------------------------------------

T1 = f"{TEST_FILE}::test_x"


def _a_notes(*notes):
    facts = a_timing_test()
    facts["annotations"][1] = [{"title": "Failed test", "message": note} for note in notes]
    return facts


COUNT_BAD = [
    "count 01", "count 001", "count " + "0" * 5000 + "1", "count 0", "count 00", "count +1", "count -1", "count  1", "count 1 ",
    " count 1", "count 1\n", "count\t1", "count1", "Count 1", "count １", "count १", "count ١", "count 1.0", "count 1e0", "count 0x1",
    "count 1_0", "count " + "9" * 4301, "count 1" + "0" * 4300, "count " + "1" * 10_000, "count 9" * 1 + "9" * 19, "count ", "count",
    "count ***", "count …", "count [REDACTED]", "count \x00", "count 1\x00", "count 2", "count 3",
]


@pytest.mark.parametrize("note", COUNT_BAD, ids=lambda note: repr(note)[:40])
def test_a_count_note_that_is_not_a_plain_whole_number_equal_to_the_ids_is_f(note):
    assert classify(_a_notes(note, T1)) is Case.F


@pytest.mark.parametrize(
    "notes",
    [
        pytest.param((T1,), id="no-count-note"),
        pytest.param(("count 1", "count 1", T1), id="two-count-notes"),
        pytest.param(("count 1",), id="count-without-ids"),
        pytest.param((), id="no-notes"),
        pytest.param(("count 1", T1, T1), id="count-1-duplicate-id"),
        pytest.param(("count 2", T1, T1), id="count-2-duplicate-id"),
        pytest.param(("count 3", T1, f"{TEST_FILE}::test_y"), id="count-3-two-ids"),
        pytest.param(("count 2", T1, f"{TEST_FILE}::test_y", f"{TEST_FILE}::test_z"), id="count-2-three-ids"),
        pytest.param(("count 2", T1, T1, f"{TEST_FILE}::test_y"), id="count-2-with-a-duplicate-among-three-notes"),
        pytest.param(("count 3", T1, T1, T1), id="count-3-same-id-thrice"),
    ],
)
def test_a_count_that_does_not_match_the_distinct_ids_or_a_duplicate_id_is_f(notes):
    assert classify(_a_notes(*notes)) is Case.F


MASKED_IDS = [
    "***", "…", "...", "[REDACTED]", "[redacted]", "*", "?", "::", f"{TEST_FILE}::***", f"{TEST_FILE}::*", f"{TEST_FILE}::…",
    f"{TEST_FILE}::...", f"{TEST_FILE}::[REDACTED]", f"{TEST_FILE}::[redacted]", f"{TEST_FILE}::t[...]", f"{TEST_FILE}::t[**]",
    f"{TEST_FILE}::t…", "***::test_x", "tests/***/test_x.py::t", "tests/…/test_x.py::t", "...::t", "[REDACTED]::[REDACTED]",
    f"{TEST_FILE}::REDACTED",
]
BLANK_IDS = [
    "", " ", "\t", "\n", " ", "　", " ::", ":: ", f" ::{'t'}", f"{TEST_FILE}:: ", f"{TEST_FILE}::\t", f"{TEST_FILE}::　",
    " " + T1, T1 + " ", T1 + "\n", " " + T1, f"{TEST_FILE}::", "::t", "  ::  ",
]
CONTROL_IDS = [
    f"{TEST_FILE}::t\x00", f"{TEST_FILE}::t\x01", f"{TEST_FILE}::t\x1f", f"{TEST_FILE}::t\x7f", f"{TEST_FILE}::t\x85", f"{TEST_FILE}::t\x9f",
    f"{TEST_FILE}::t ", f"{TEST_FILE}::t ", f"{TEST_FILE}::t\n", f"{TEST_FILE}::t\r", f"{TEST_FILE}::t\ta", f"\x00{TEST_FILE}::t",
    "tests/\x00/test_x.py::t",
]


@pytest.mark.parametrize("test_id", MASKED_IDS + BLANK_IDS + CONTROL_IDS, ids=lambda value: repr(value)[:50])
def test_a_test_id_that_is_blank_masked_or_holds_a_control_character_is_f(test_id):
    assert classify(_a_notes("count 1", test_id)) is Case.F
    assert classify(_a_notes("count 2", T1, test_id)) is Case.F


def test_one_blank_or_masked_id_among_whole_ones_is_f():
    assert classify(_a_notes("count 2", T1, "***")) is Case.F
    assert classify(_a_notes("count 2", T1, " ")) is Case.F


@pytest.mark.parametrize("length", [256, 257, 293, 4096])
def test_an_id_at_or_above_the_cap_may_be_clipped(length):
    assert classify(_a_notes("count 1", _test_id(length))) is Case.F


def test_a_failed_test_note_with_a_blank_title_is_not_a_failed_test_note_but_a_bad_read():
    facts = a_timing_test()
    facts["annotations"][1] = [*_failed(T1), {"title": " ", "message": T1}]
    assert classify(facts) is Case.F


# ---- The named test step must report failure (S) -------------------------------------------------


def _a_steps(steps):
    facts = a_timing_test()
    facts["jobs"][0]["steps"] = steps
    return facts


SET_UP = [{"name": "Set up job", "conclusion": "success"}, {"name": "Install dependencies", "conclusion": "success"}]
NAMED = "Run tests (slice 3/12)"


@pytest.mark.parametrize("conclusion", ["success", "skipped", "neutral", "cancelled", "timed_out", "action_required", "stale", "startup_failure"])
def test_a_named_test_step_that_did_not_fail_is_f_even_with_whole_notes(conclusion):
    assert classify(_a_steps([*SET_UP, {"name": NAMED, "conclusion": conclusion}])) is Case.F


def test_a_failed_install_with_a_skipped_test_step_and_whole_notes_is_f():
    steps = [{"name": "Set up job", "conclusion": "success"}, {"name": "Install dependencies", "conclusion": "failure"}, {"name": NAMED, "conclusion": "skipped"}]
    assert classify(_a_steps(steps)) is Case.F


@pytest.mark.parametrize(
    "steps",
    [
        pytest.param(SET_UP, id="named-step-missing"),
        pytest.param([], id="no-steps"),
        pytest.param([*SET_UP, {"name": "Run tests (slice 4/12)", "conclusion": "failure"}], id="another-slices-step"),
        pytest.param([*SET_UP, {"name": "Run tests", "conclusion": "failure"}], id="generic-step-name"),
        pytest.param([*SET_UP, {"name": NAMED + " ", "conclusion": "failure"}], id="trailing-space"),
        pytest.param([*SET_UP, {"name": NAMED.lower(), "conclusion": "failure"}], id="lower-case"),
        pytest.param([*SET_UP, {"name": NAMED, "conclusion": "failure"}, {"name": NAMED, "conclusion": "failure"}], id="named-step-twice"),
        pytest.param([*SET_UP, {"name": NAMED, "conclusion": "success"}, {"name": NAMED, "conclusion": "failure"}], id="named-step-twice-mixed"),
        pytest.param([*SET_UP, {"name": NAMED, "conclusion": None}], id="conclusion-none"),
        pytest.param([*SET_UP, {"name": NAMED, "conclusion": ""}], id="conclusion-blank"),
        pytest.param([*SET_UP, {"name": NAMED}], id="conclusion-missing"),
        pytest.param([*SET_UP, {"conclusion": "failure"}], id="name-missing"),
        pytest.param([*SET_UP, {"name": " ", "conclusion": "failure"}], id="name-blank"),
        pytest.param([*SET_UP, {"name": "***", "conclusion": "failure"}], id="name-masked"),
        pytest.param("x", id="steps-a-string"),
        pytest.param(None, id="steps-none"),
        pytest.param({}, id="steps-a-dict"),
    ],
)
def test_a_test_job_whose_steps_do_not_show_the_named_step_failing_is_f(steps):
    assert classify(_a_steps(steps)) is Case.F


def test_every_one_of_the_twelve_slices_uses_its_own_named_step():
    for number in range(1, 13):
        name = f"Python tests / Run tests slice {number}/12"
        jobs = [_job(1, name), _job(3, GATE)]
        assert classify(_red(jobs, {1: _failed(T1), 3: []})) is Case.A, number
        jobs[0]["steps"] = _slice_steps(name, "skipped")
        assert classify(_red(jobs, {1: _failed(T1), 3: []})) is Case.F, number


def test_the_positive_fixture_uses_the_real_step_name_of_the_slice_job():
    from hermes_cli.kanban_delivery_fences import TEST_JOB_STEPS

    steps = a_timing_test()["jobs"][0]["steps"]
    assert [s["name"] for s in steps if s["conclusion"] == "failure"] == [TEST_JOB_STEPS[SLICE3]]


# ---- The run (W) and the required gate (R, J) must agree; a pending required check is F -----------


@pytest.mark.parametrize("build", RED_BUILDS_BY_CASE)
@pytest.mark.parametrize("run_conclusion", ["success", "skipped", "neutral"])
def test_a_successful_run_beside_a_failed_gate_is_f(build, run_conclusion):
    facts = build()
    facts["runs"][0]["conclusion"] = run_conclusion
    assert classify(facts) is Case.F


@pytest.mark.parametrize("build", RED_BUILDS_BY_CASE)
def test_a_failed_gate_in_r_and_j_with_a_pending_gate_in_r_is_f(build):
    facts = build()
    facts["checks"][0]["conclusion"] = None
    assert classify(facts) is Case.F


@pytest.mark.parametrize("build", RED_BUILDS_BY_CASE)
def test_a_pending_second_required_check_is_f_not_dropped(build):
    facts = build()
    _add_pending_second_required(facts)
    assert classify(facts) is Case.F


@pytest.mark.parametrize("build, expected", [(a_timing_test, Case.A), (b_payment_note, Case.B), (c_cancelled_slice, Case.F)])
def test_a_completed_failed_run_with_a_failed_gate_and_an_unrelated_running_workflow_keeps_its_case(build, expected):
    facts = build()
    _set_runs(facts, [*facts["runs"], _run(101, "in_progress", conclusion=None)])
    assert classify(facts) is expected


# ---- Never raise ---------------------------------------------------------------------------------

JUNK = [None, True, False, 0, -1, 10**400, 1.5, float("nan"), "", " ", "x", "***", "9" * 5000, "\x00", b"x", [], {}, [None], [{}], {"a": 1}, (), {1, 2}, object()]


def _leaf_paths(value, prefix=()):
    paths = [prefix]
    if isinstance(value, dict):
        for key in value:
            paths += _leaf_paths(value[key], (*prefix, key))
    elif isinstance(value, list):
        for index in range(len(value)):
            paths += _leaf_paths(value[index], (*prefix, index))
    return paths


@pytest.mark.parametrize("build", [a_timing_test, b_payment_note, c_cancelled_slice, d_no_run_at_all, d_all_runs_completed_without_the_check, e_doubled_gate])
def test_junk_anywhere_in_the_facts_never_raises_and_always_yields_a_case(build):
    rng = random.Random(225)
    paths = [path for path in _leaf_paths(build()) if path]
    for path in paths:
        for junk in JUNK:
            facts = build()
            target = facts
            for step in path[:-1]:
                target = target[step]
            target[path[-1]] = junk
            assert isinstance(classify(facts), Case), (path, junk)
    for _ in range(300):
        facts = build()
        for path in rng.sample(paths, 3):
            target = facts
            try:
                for step in path[:-1]:
                    target = target[step]
                target[path[-1]] = rng.choice(JUNK)
            except (KeyError, IndexError, TypeError):
                continue
        assert isinstance(classify(facts), Case)


@pytest.mark.parametrize("facts", [{"head": 1}, {"required_checks": "x"}, {"checks": [[]]}, {"runs": [[]]}, {1: 2}, {None: None}, {"jobs": 5, "jobs_total": 5}],
                         ids=repr)
def test_odd_mappings_are_f(facts):
    assert classify(facts) is Case.F


def test_a_mapping_subclass_and_a_string_key_variant_are_still_judged_by_value():
    class Facts(dict):
        pass

    assert classify(Facts(a_timing_test())) is Case.A
    assert classify({str(key): value for key, value in a_timing_test().items()}) is Case.A
    facts = a_timing_test()
    facts["annotations"] = {str(key): value for key, value in facts["annotations"].items()}
    assert classify(facts) is Case.F


# ---- Decision 226 (a): cut or masked notes, cut test ids, failed-test notes of a step that did not run ----


def _projected(raw):
    """A note as the transport hands it over: the real projection of kanban_delivery_github."""
    from hermes_cli.kanban_delivery_github import GitHubTransport

    transport = object.__new__(GitHubTransport)
    transport._token = "ghs_test_token_value"
    return transport._annotation(raw)


def _note_beside(build, job_id, note, replace=False):
    facts = build()
    facts["annotations"][job_id] = [note] if replace else [*facts["annotations"][job_id], note]
    return facts


GOOD_NOTE = {"title": "Notice", "message": "The runner lost its connection to the server"}
CUT_NOTE = _projected({"title": "Notice", "message": "The runner lost its connection " + "to the server " * 40})
MASKED_NOTE = _projected({"title": "Notice", "message": "Token ghp_" + "A" * 36 + " was rejected"})
SECRET_NOTE = _projected({"title": "Notice", "message": "Used ghs_test_token_value to call the host"})
NOTE_PLACES = [
    pytest.param(a_timing_test, 3, Case.A, id="A-gate"),
    pytest.param(a_timing_test, 1, Case.A, id="A-slice"),
    pytest.param(b_payment_note, 2, Case.B, id="B-gate"),
    pytest.param(b_payment_note, 1, Case.B, id="B-host-job"),
    pytest.param(c_cancelled_slice, 3, Case.C, id="C-gate"),
    pytest.param(c_cancelled_slice, 1, Case.C, id="C-slice"),
]
BAD_NOTES = [
    pytest.param({"title": "Notice…", "message": "The runner lost its connection"}, id="title-ends-in-ellipsis"),
    pytest.param({"title": "Notice...", "message": "The runner lost its connection"}, id="title-ends-in-dots"),
    pytest.param({"title": "No***ice", "message": "The runner lost its connection"}, id="title-masked"),
    pytest.param({"title": "[REDACTED]", "message": "The runner lost its connection"}, id="title-redacted"),
    pytest.param({"title": "n" * 257, "message": "The runner lost its connection"}, id="title-over-the-cap"),
    pytest.param({"title": "日" * 257, "message": "The runner lost its connection"}, id="multibyte-title-over-the-cap"),
]
WHOLE_TITLE_NOTES = [
    pytest.param(CUT_NOTE, id="message-cut-by-the-projection"),
    pytest.param(MASKED_NOTE, id="message-masked-by-the-projection"),
    pytest.param(SECRET_NOTE, id="message-secret-replaced-by-the-projection"),
    pytest.param({"title": "Notice", "message": "The runner lost its connection..."}, id="message-ends-in-dots"),
    pytest.param({"title": "Notice", "message": "The runner lost its connection…"}, id="message-ends-in-ellipsis"),
    pytest.param({"title": "Notice", "message": "The runner *** its connection"}, id="message-masked-inside"),
    pytest.param({"title": "Notice", "message": "n" * 256}, id="message-of-the-cap-length"),
    pytest.param({"title": "Notice", "message": "n" * 257}, id="message-over-the-cap"),
    pytest.param({"title": "n" * 256, "message": "The runner lost its connection"}, id="title-of-the-cap-length"),
    pytest.param({"title": "日" * 256, "message": "The runner lost its connection"}, id="multibyte-title-of-the-cap-length"),
    pytest.param({"title": "Notice", "message": "日" * 256}, id="multibyte-message-of-the-cap-length"),
]


def test_the_projection_note_fixtures_are_what_the_transport_hands_over():
    assert len(CUT_NOTE["message"]) == 256
    assert "..." in MASKED_NOTE["message"] and "ghp_" + "A" * 36 not in MASKED_NOTE["message"]
    assert "[redacted]" in SECRET_NOTE["message"]


@pytest.mark.parametrize("build, job_id, expected", NOTE_PLACES)
def test_a_complete_note_leaves_the_case_as_it_is(build, job_id, expected):
    assert classify(_note_beside(build, job_id, GOOD_NOTE)) is expected
    assert classify(_note_beside(build, job_id, {"title": "Notice", "message": "n" * 255})) is expected


@pytest.mark.parametrize("build, job_id, expected", NOTE_PLACES)
@pytest.mark.parametrize("note", BAD_NOTES)
def test_a_check_note_whose_title_is_cut_or_partly_masked_is_f(build, job_id, expected, note):
    assert classify(_note_beside(build, job_id, note)) is Case.F


@pytest.mark.parametrize("build, job_id, expected", NOTE_PLACES)
@pytest.mark.parametrize("note", WHOLE_TITLE_NOTES)
def test_a_check_note_with_a_whole_title_keeps_its_case_whatever_its_message(build, job_id, expected, note):
    assert classify(_note_beside(build, job_id, note)) is expected


@pytest.mark.parametrize("note", BAD_NOTES)
def test_the_only_note_of_a_job_that_the_host_did_not_start_must_have_a_whole_title(note):
    assert classify(_note_beside(b_payment_note, 1, note, replace=True)) is Case.F


@pytest.mark.parametrize("note", WHOLE_TITLE_NOTES)
def test_the_only_note_of_a_job_that_the_host_did_not_start_needs_a_whole_title_only(note):
    assert classify(_note_beside(b_payment_note, 1, note, replace=True)) is Case.B


@pytest.mark.parametrize("build, job_id, expected", NOTE_PLACES)
def test_a_note_with_multibyte_or_nul_text_that_is_whole_keeps_its_case(build, job_id, expected):
    note = {"title": "Hinweis", "message": "Der Läufer verlor die Verbindung 日本語\x00 ohne Ende"}
    assert classify(_note_beside(build, job_id, note)) is expected
    assert classify(_note_beside(build, job_id, {"title": "Hinweis", "message": "日" * 255})) is expected


def _a_ids(*ids, count=None):
    facts = a_timing_test()
    facts["annotations"][1] = _failed(*ids, count=count)
    return facts


LONG_PARAM_ID = f"{TEST_FILE}::test_waits[" + "case-" * 80 + "]"
CUT_IDS = [
    pytest.param(_projected({"title": "Failed test", "message": LONG_PARAM_ID})["message"], id="parameterized-id-cut-at-the-cap"),
    pytest.param(f"{TEST_FILE}::test_waits[a-b", id="bracket-never-closed"),
    pytest.param(f"{TEST_FILE}::test_waits[a[b]", id="inner-bracket-never-closed"),
    pytest.param(f"{TEST_FILE}::test_waits]", id="bracket-closed-never-opened"),
    pytest.param(f"{TEST_FILE}::test_waits[a]]", id="closing-bracket-too-many"),
    pytest.param(f"{TEST_FILE}::test_waits[a]b[", id="bracket-opened-at-the-end"),
    pytest.param(f"{TEST_FILE}::test_waits[a-...", id="ends-in-dots"),
    pytest.param(f"{TEST_FILE}::test_waits[a-b-…", id="ends-in-ellipsis"),
    pytest.param(f"{TEST_FILE}::test_waits[***]", id="masked-parameter"),
    pytest.param(
        _projected({"title": "Failed test", "message": f"{TEST_FILE}::test_waits[ghp_" + "A" * 36 + "]"})["message"],
        id="masked-by-the-projection",
    ),
    pytest.param(f"{TEST_FILE}::test_waits[日本", id="multibyte-cut-inside-a-parameter"),
    pytest.param(f"{TEST_FILE}::test_waits[a\x00", id="nul-cut-inside-a-parameter"),
]


def test_the_cut_id_fixture_has_the_cap_length_and_the_whole_ones_are_f_too():
    assert len(CUT_IDS[0].values[0]) == 256
    assert classify(_a_ids(f"{TEST_FILE}::test_waits[a-b]", f"{TEST_FILE}::test_waits[a[b]]")) is Case.A
    assert classify(_a_ids(f"{TEST_FILE}::test_waits[日本語-ü]")) is Case.A
    assert classify(_a_ids(f"{TEST_FILE}::TestX::test_waits[a-b]")) is Case.A


@pytest.mark.parametrize("test_id", CUT_IDS)
def test_a_cut_failed_test_name_is_f_with_the_count_unchanged(test_id):
    assert classify(_a_ids(test_id)) is Case.F
    assert classify(_a_ids(f"{TEST_FILE}::test_whole", test_id, count=2)) is Case.F


@pytest.mark.parametrize("test_id", CUT_IDS)
def test_a_cut_failed_test_name_in_a_second_slice_is_f(test_id):
    jobs = [_job(1, SLICE3), _job(2, SLICE4), _job(3, GATE)]
    notes = {1: _failed(f"{TEST_FILE}::a"), 2: _failed(test_id), 3: []}
    assert classify(_red(jobs, notes)) is Case.F


def _a_step(job_name, steps):
    jobs = [_job(1, SLICE3), _job(3, GATE)]
    for job in jobs:
        if job["name"] == job_name:
            job["steps"] = steps
    return _red(jobs, {1: _failed(f"{TEST_FILE}::test_x"), 3: []})


def _steps_with(conclusion):
    steps = _slice_steps(SLICE3, "failure")
    steps[2] = {"name": "Run tests (slice 3/12)", **({} if conclusion == "absent" else {"conclusion": conclusion})}
    return steps


@pytest.mark.parametrize("conclusion", ["skipped", "cancelled", None, "absent", "", "success", "neutral"])
def test_a_failed_test_note_of_a_step_that_did_not_run_is_f(conclusion):
    assert classify(_a_step(SLICE3, _steps_with(conclusion))) is Case.F


def test_a_failed_test_note_of_a_step_that_is_not_the_named_step_of_its_job_is_f():
    steps = [*_slice_steps(SLICE3, "skipped")[:2], {"name": "Run tests (slice 4/12)", "conclusion": "failure"}]
    assert classify(_a_step(SLICE3, steps)) is Case.F
    assert classify(_a_step(SLICE3, [*_slice_steps(SLICE3, "skipped")[:2], {"name": "Install dependencies", "conclusion": "failure"}])) is Case.F


def test_a_failed_test_note_on_the_gate_or_on_a_job_that_is_not_a_test_slice_is_f():
    facts = a_timing_test()
    facts["annotations"][3] = _failed(f"{TEST_FILE}::test_x")
    assert classify(facts) is Case.F
    lint = [_job(1, SLICE3), _job(2, LINT), _job(3, GATE)]
    assert classify(_red(lint, {1: _failed(f"{TEST_FILE}::test_x"), 2: _failed(f"{TEST_FILE}::test_x"), 3: []})) is Case.F


def test_a_failed_test_note_on_a_slice_that_passed_is_f():
    facts = a_timing_test()
    facts["annotations"][2] = _failed(f"{TEST_FILE}::test_other")
    assert classify(facts) is Case.F


def test_a_failed_test_note_on_a_slice_whose_test_step_did_not_run_is_f_for_b_and_c_too():
    cancelled = c_cancelled_slice()
    cancelled["annotations"][1] = _failed(f"{TEST_FILE}::test_x")
    assert classify(cancelled) is Case.F
    cancelled_step = c_cancelled_slice()
    cancelled_step["jobs"][0]["steps"] = _slice_steps(SLICE3, "cancelled")
    cancelled_step["annotations"][1] = _failed(f"{TEST_FILE}::test_x")
    assert classify(cancelled_step) is Case.F
    not_started = b_payment_note()
    not_started["annotations"][1] = [*t_note(), *_failed(f"{TEST_FILE}::test_x")]
    assert classify(not_started) is Case.F
    gate = b_payment_note()
    gate["annotations"][2] = _failed(f"{TEST_FILE}::test_x")
    assert classify(gate) is Case.F


def t_note():
    return [dict(note) for note in NOTE]


# ---- Decision 229 (a): case A is not returned; cut, masked or contradicting free text gives F ----


def _outside_failure(job_name=SLICE3, steps=None, notes=None, tests=(f"{TEST_FILE}::test_waits_two_seconds",), count=None):
    """The shape that case A used to match: one failed slice with a whole failed test list and a red gate."""
    if steps is None:
        steps = _slice_steps(SLICE3, "failure")
    job = _job(1, job_name, steps=steps)
    notes = _failed(*tests, count=count) if notes is None else notes
    return _red([job, _job(3, GATE)], {1: notes, 3: []})


ALL_FIXTURES = [a_timing_test, b_payment_note, c_cancelled_slice, d_no_run_at_all, d_all_runs_completed_without_the_check, e_doubled_gate]


@pytest.mark.parametrize("build", [b_payment_note, c_cancelled_slice, d_no_run_at_all, d_all_runs_completed_without_the_check, e_doubled_gate])
def test_no_input_but_the_timing_test_shape_gives_case_a(build):
    assert classify(build()) is not Case.A


def test_the_timing_test_of_1016_is_case_a_with_complete_evidence():
    assert classify(a_timing_test()) is Case.A
    assert classify(_outside_failure()) is Case.A


def test_a_failure_in_two_slices_with_whole_lists_and_an_untouched_test_file_is_f():
    jobs = [_job(1, SLICE3), _job(2, SLICE4), _job(3, GATE)]
    notes = {1: _failed(f"{TEST_FILE}::test_a", f"{TEST_FILE}::test_b[x-1]"), 2: _failed("tests/test_z.py::test_c"), 3: []}
    assert classify(_red(jobs, notes)) is Case.A
    assert classify(_red(jobs, notes, touched=(f"{TEST_FILE}",))) is Case.F


def test_the_text_of_a_note_or_a_test_id_is_not_read_to_choose_a_case():
    ids = [f"{TEST_FILE}::t", "no-separator", "", "***", f"{TEST_FILE}::t[", "tests/日本語.py::テスト\x00"]
    assert [classify(_outside_failure(tests=(test_id,))) for test_id in ids] == [Case.A] + [Case.F] * 5


# (a) a test name that the test runner cut
CUT_TEST_NAMES = [
    pytest.param(f"{TEST_FILE}::test_x[1-", id="unbalanced-bracket"),
    pytest.param(f"{TEST_FILE}::test_x]", id="closing-bracket-only"),
    pytest.param(f"{TEST_FILE}::test_" + "x" * 300, id="over-the-cap"),
    pytest.param(f"{TEST_FILE}::" + "y" * (257 - len(TEST_FILE) - 2), id="just-over-the-cap"),
    pytest.param(f"{TEST_FILE}::test_x...", id="three-dots"),
    pytest.param(f"{TEST_FILE}::test_x…", id="ellipsis"),
    pytest.param(f"{TEST_FILE}::***", id="masked-asterisks"),
    pytest.param(f"{TEST_FILE}::[REDACTED]", id="masked-redacted"),
    pytest.param(f"{TEST_FILE}::test_日本語[é", id="multibyte-cut"),
    pytest.param(f"{TEST_FILE}::test_x\x00[", id="nul-cut"),
    pytest.param("", id="blank"),
]


@pytest.mark.parametrize("name", CUT_TEST_NAMES)
def test_a_test_name_that_the_runner_cut_is_f(name):
    assert classify(_outside_failure(tests=(name,))) is Case.F
    assert classify(_outside_failure(tests=(f"{TEST_FILE}::test_whole", name), count=2)) is Case.F


def test_a_cut_test_name_beside_a_whole_one_and_the_whole_one_alone_are_both_f():
    assert classify(_outside_failure(tests=(f"{TEST_FILE}::test_whole",))) is Case.A
    assert classify(_outside_failure(tests=("tests/test_ünï.py::test_日本語[é-1]",))) is Case.A


@pytest.mark.parametrize("count", ["count -1", "count 0", "count 00", "count ", "", "count 99999999999999999999999"])
def test_a_negative_zero_or_empty_count_note_is_f(count):
    notes = [{"title": "Failed test", "message": count}, {"title": "Failed test", "message": f"{TEST_FILE}::test_x"}]
    assert classify(_outside_failure(notes=notes)) is Case.F


# (b) a cut name of a job or of a step
CUT_JOB_NAMES = [
    pytest.param(SLICE3[:-1], id="prefix-of-the-job-name"),
    pytest.param(SLICE3[: -len(" slice 3/12")], id="shorter-prefix"),
    pytest.param(SLICE3 + " (retry)", id="known-name-as-a-prefix-part"),
    pytest.param("retry of " + SLICE3, id="known-name-as-a-suffix-part"),
    pytest.param("Python tests / Run tests slice 3/12…", id="ellipsis"),
    pytest.param("Python tests / Run tests slice 3/12\x00", id="nul"),
    pytest.param("Python tests / Run tests slice 3/１２", id="multibyte-digits"),
    pytest.param("python tests / run tests slice 3/12", id="other-case"),
]
CUT_STEP_NAMES = [
    pytest.param("Run tests (slice 3/1", id="prefix-of-the-step-name"),
    pytest.param("Run tests (slice 3/12) and upload", id="known-name-as-a-prefix-part"),
    pytest.param("Then Run tests (slice 3/12)", id="known-name-as-a-suffix-part"),
    pytest.param("Run tests (slice 3/12)…", id="ellipsis"),
    pytest.param("Run tests (slice 3/12)\x00", id="nul"),
    pytest.param("Run tests (slice 3/１２)", id="multibyte-digits"),
]


@pytest.mark.parametrize("name", CUT_JOB_NAMES)
def test_a_cut_name_of_a_failed_slice_with_a_whole_test_list_is_f(name):
    assert classify(_outside_failure(job_name=name)) is Case.F


@pytest.mark.parametrize("name", CUT_STEP_NAMES)
def test_a_cut_name_of_the_test_step_with_a_whole_test_list_is_f(name):
    steps = _slice_steps(SLICE3, "failure")
    steps[2]["name"] = name
    assert classify(_outside_failure(steps=steps)) is Case.F


def test_a_cut_title_of_the_failed_test_notes_is_f():
    for title in ["Failed tes", "Failed tests", "failed test", "Failed test ", "Failed test…"]:
        notes = [{"title": title, "message": m} for m in ("count 1", f"{TEST_FILE}::test_x")]
        assert classify(_outside_failure(notes=notes)) is Case.F, title


def test_a_gate_job_whose_name_is_cut_does_not_join_its_check():
    for name in [GATE[:-1], GATE + " (retry)", "x " + GATE]:
        facts = c_cancelled_slice()
        facts["jobs"][2]["name"] = name
        assert classify(facts) is Case.F, name


# names and titles equal to the known value still match
def test_the_exact_names_and_titles_still_match_for_cases_b_to_e():
    assert classify(c_cancelled_slice()) is Case.C
    assert classify(b_payment_note()) is Case.B
    assert classify(d_no_run_at_all()) is Case.D
    assert classify(e_doubled_gate()) is Case.E
    assert c_cancelled_slice()["jobs"][0]["name"] == SLICE3 and c_cancelled_slice()["jobs"][2]["name"] == GATE


def test_a_note_titled_exactly_failed_test_on_a_job_that_was_not_started_still_declines_b():
    facts = b_payment_note()
    facts["annotations"][1] = [*t_note(), {"title": "Failed test", "message": "count 1"}]
    assert classify(facts) is Case.F


def test_a_cancelled_slice_with_failed_test_notes_titled_exactly_is_f_and_without_them_is_c():
    facts = c_cancelled_slice()
    assert classify(facts) is Case.C
    facts["annotations"][1] = _failed(f"{TEST_FILE}::test_x")
    assert classify(facts) is Case.F


# (c) the test result of a job whose setup step failed
def _setup_failed_steps(test_conclusion="failure", setup="Install dependencies", setup_conclusion="failure"):
    steps = _slice_steps(SLICE3, test_conclusion)
    for step in steps:
        if step["name"] == setup:
            step["conclusion"] = setup_conclusion
    return steps


def test_a_test_result_of_a_job_whose_install_step_failed_is_f():
    steps = _setup_failed_steps()
    assert [s["conclusion"] for s in steps] == ["success", "failure", "failure"]
    assert classify(_outside_failure(steps=steps)) is Case.F


@pytest.mark.parametrize("setup", ["Set up job", "Install dependencies", "Checkout", "日本語 setup", "setup\x00"])
def test_any_failed_step_before_the_named_test_step_is_f(setup):
    steps = [{"name": "Set up job", "conclusion": "success"}, {"name": setup, "conclusion": "failure"}, {"name": "Run tests (slice 3/12)", "conclusion": "failure"}]
    assert classify(_outside_failure(steps=steps)) is Case.F


@pytest.mark.parametrize("conclusion", ["failure", "timed_out"])
def test_a_failed_step_after_the_named_test_step_is_f_too(conclusion):
    steps = [*_slice_steps(SLICE3, "failure"), {"name": "Upload results", "conclusion": conclusion}]
    assert classify(_outside_failure(steps=steps)) is Case.F


def test_a_cancelled_slice_whose_install_step_failed_is_f():
    facts = c_cancelled_slice()
    facts["jobs"][0]["steps"] = _setup_failed_steps(test_conclusion="cancelled")
    assert classify(facts) is Case.F


def test_a_cancelled_slice_whose_named_test_step_failed_is_f():
    facts = c_cancelled_slice()
    facts["jobs"][0]["steps"] = _slice_steps(SLICE3, "failure")
    assert classify(facts) is Case.F


def test_a_cancelled_job_that_is_not_a_slice_with_a_failed_step_is_f():
    facts = _red(
        [_job(1, "Lint / ruff", "cancelled", steps=[{"name": "Run ruff", "conclusion": "failure"}]), _job(3, GATE)],
        {1: [], 3: []},
    )
    assert classify(facts) is Case.F
    facts["jobs"][0]["steps"] = [{"name": "Run ruff", "conclusion": "cancelled"}]
    assert classify(facts) is Case.C


@pytest.mark.parametrize("steps", [[], [{"name": "Set up job", "conclusion": "cancelled"}], [{"name": "a", "conclusion": "success"}, {"name": "b", "conclusion": "skipped"}]])
def test_a_cancelled_slice_whose_steps_show_no_failure_is_c(steps):
    facts = c_cancelled_slice()
    facts["jobs"][0]["steps"] = steps
    assert classify(facts) is Case.C


def test_a_failed_gate_whose_steps_show_no_failure_is_f_but_one_without_steps_is_not_judged_by_them():
    facts = c_cancelled_slice()
    facts["jobs"][2]["steps"] = [{"name": "Set up job", "conclusion": "success"}, {"name": "Evaluate job results", "conclusion": "success"}]
    assert classify(facts) is Case.F
    facts["jobs"][2]["steps"] = []
    assert classify(facts) is Case.F


def test_a_failed_gate_that_fails_in_its_evaluation_step_is_still_c_beside_a_cancelled_slice():
    facts = c_cancelled_slice()
    facts["jobs"][2]["steps"] = [{"name": "Set up job", "conclusion": "success"}, {"name": "Evaluate job results", "conclusion": "failure"}]
    assert classify(facts) is Case.C


def test_a_cancelled_gate_whose_steps_show_a_failure_is_f():
    facts = c_cancelled_slice()
    facts["jobs"][2]["conclusion"] = "cancelled"
    facts["checks"][0]["conclusion"] = "cancelled"
    facts["runs"][0]["conclusion"] = "cancelled"
    facts["jobs"][2]["steps"] = [{"name": "Evaluate job results", "conclusion": "failure"}]
    assert classify(facts) is Case.F
    facts["jobs"][2]["steps"] = [{"name": "Evaluate job results", "conclusion": "cancelled"}]
    assert classify(facts) is Case.C


def test_a_failed_gate_beside_a_job_not_started_with_contradicting_gate_steps_is_f():
    facts = b_payment_note()
    facts["jobs"][1]["steps"] = [{"name": "Evaluate job results", "conclusion": "success"}]
    assert classify(facts) is Case.F


def test_a_step_without_a_conclusion_or_a_name_is_f_for_every_case_with_jobs():
    for build in (b_payment_note, c_cancelled_slice):
        for step in ({"name": "x"}, {"conclusion": "failure"}, {"name": "", "conclusion": "failure"}, {"name": "x", "conclusion": None}):
            facts = build()
            facts["jobs"][1 if build is b_payment_note else 0]["steps"] = [step]
            assert classify(facts) is Case.F, (build.__name__, step)


def test_a_record_stored_by_the_previous_version_that_was_case_a_is_f():
    stored = copy.deepcopy(a_timing_test())
    assert classify(stored) is Case.A
    assert classify(copy.deepcopy(stored)) is Case.A


def test_multibyte_and_nul_step_names_that_did_not_fail_leave_c_as_it_is():
    facts = c_cancelled_slice()
    facts["jobs"][0]["steps"] = [
        {"name": "Étape ✓ 日本語", "conclusion": "success"},
        {"name": "step \x00", "conclusion": "success"},
        {"name": "Run tests (slice 3/12)", "conclusion": "cancelled"},
    ]
    assert classify(facts) is Case.C


@pytest.mark.parametrize("name", ["Étape ✓ 日本語", "step \x00", "Run tests (slice 3/12)"])
def test_multibyte_nul_or_named_failed_step_of_a_cancelled_slice_is_f(name):
    facts = c_cancelled_slice()
    facts["jobs"][0]["steps"] = [{"name": name, "conclusion": "failure"}]
    assert classify(facts) is Case.F


def test_a_multibyte_gate_name_still_joins_its_equal_check_name_for_c():
    gate = "Tous les contrôles ✓ 日本語"
    jobs = [_job(3, gate, "cancelled")]
    facts = _red(jobs, {3: []}, required_checks=[gate], checks=[_check(3, name=gate, conclusion="cancelled")])
    facts["runs"][0]["conclusion"] = "cancelled"
    assert classify(facts) is Case.C
    facts["jobs"][0]["name"] = gate + "\x00"
    assert classify(facts) is Case.F


def test_a_failed_gate_step_that_is_not_the_verdict_step_is_f_beside_a_not_started_job():
    facts = b_payment_note()
    facts["jobs"][1]["steps"] = [{"name": "Evaluate \x00 ✓", "conclusion": "failure"}]
    assert classify(facts) is Case.F
    facts["jobs"][1]["steps"] = _gate_steps("failure")
    assert classify(facts) is Case.B


# Decision 232 (a) point 3: a job, the gate included, has no failed step before its verdict step or its tests.
SETUP_NOTE = [{"title": "Notice", "message": "The job failed during setup"}]
SHAPES = [pytest.param(b_payment_note, Case.B, id="b-shape"), pytest.param(c_cancelled_slice, Case.C, id="c-shape")]


def _with_gate_steps(build, steps, notes=None):
    facts = build()
    gate = _gate(facts)
    gate["steps"] = steps
    if notes is not None:
        facts["annotations"][gate["id"]] = notes
    return facts


def _setup_failed_gate_steps(verdict):
    return [{"name": "Set up job", "conclusion": "failure"}, {"name": "Evaluate job results", "conclusion": verdict}]


def test_the_required_check_that_failed_during_its_setup_is_f():
    facts = _with_gate_steps(b_payment_note, _setup_failed_gate_steps("skipped"), SETUP_NOTE)
    assert classify(facts) is Case.F
    assert classify(_with_gate_steps(b_payment_note, _gate_steps("failure"), SETUP_NOTE)) is Case.B
    alone = _red([_job(3, GATE, steps=_setup_failed_gate_steps("skipped"))], {3: SETUP_NOTE})
    assert classify(alone) is Case.F


def _lint_required_job(steps):
    jobs = [_job(1, SLICE3, steps=[]), _job(3, LINT, steps=steps)]
    return _red(jobs, {1: SETUP_NOTE, 3: SETUP_NOTE}, required_checks=[LINT], checks=[_check(3, name=LINT)])


def test_a_single_required_job_that_is_not_the_gate_and_failed_during_its_setup_is_f():
    setup_failed = [{"name": "Set up job", "conclusion": "failure"}, {"name": "Run ruff", "conclusion": "skipped"}]
    assert classify(_lint_required_job(setup_failed)) is Case.F
    assert classify(_lint_required_job([])) is Case.B


@pytest.mark.parametrize("verdict", ["skipped", "failure", "success", "cancelled"])
@pytest.mark.parametrize("build, expected", SHAPES)
def test_a_gate_whose_setup_step_failed_is_f_whatever_its_verdict_step_says(build, expected, verdict):
    assert classify(_with_gate_steps(build, _setup_failed_gate_steps(verdict))) is Case.F
    assert classify(_with_gate_steps(build, _gate_steps("failure"))) is expected


def test_a_gate_whose_setup_step_failed_beside_a_cancelled_slice_is_f_not_c():
    facts = _with_gate_steps(c_cancelled_slice, _setup_failed_gate_steps("failure"))
    assert [job["conclusion"] for job in facts["jobs"]][0] == "cancelled"
    assert classify(facts) is Case.F
    assert classify(_with_gate_steps(c_cancelled_slice, _gate_steps("failure"))) is Case.C


@pytest.mark.parametrize("conclusion", ["failure", "timed_out"])
@pytest.mark.parametrize("step", ["Checkout", "Install dependencies", "Étape ✓ 日本語", "step \x00", "Run tests (slice 3/12)"])
@pytest.mark.parametrize("build, expected", SHAPES)
def test_any_other_failed_step_before_the_verdict_step_of_the_gate_is_f(build, expected, step, conclusion):
    steps = [
        {"name": "Set up job", "conclusion": "success"},
        {"name": step, "conclusion": conclusion},
        {"name": "Evaluate job results", "conclusion": "failure"},
    ]
    assert classify(_with_gate_steps(build, steps)) is Case.F
    assert classify(_with_gate_steps(build, [steps[0], {**steps[1], "conclusion": "skipped"}, steps[2]])) is expected


@pytest.mark.parametrize("conclusion, timed_out", [("failure", False), ("timed_out", True)])
@pytest.mark.parametrize("build, expected", SHAPES)
def test_a_verdict_step_that_failed_is_the_one_failed_step_a_gate_may_have_but_one_that_timed_out_is_not(
    build, expected, conclusion, timed_out
):
    steps = [{"name": "Set up job", "conclusion": "success"}, {"name": "Evaluate job results", "conclusion": conclusion}]
    assert classify(_with_gate_steps(build, steps)) is (Case.F if timed_out else expected)


@pytest.mark.parametrize("build, expected", SHAPES)
def test_a_gate_record_stored_by_the_previous_version_with_a_generic_failed_step_is_f(build, expected):
    assert classify(_with_gate_steps(build, [dict(s) for s in STEPS])) is Case.F


def test_a_cancelled_slice_whose_setup_step_failed_is_f():
    facts = c_cancelled_slice()
    facts["jobs"][0]["steps"] = [
        {"name": "Set up job", "conclusion": "failure"},
        {"name": "Run tests (slice 3/12)", "conclusion": "cancelled"},
    ]
    assert classify(facts) is Case.F
    facts["jobs"][0]["steps"][0]["conclusion"] = "success"
    assert classify(facts) is Case.C


def test_a_cancelled_job_that_is_not_a_slice_and_whose_setup_step_failed_is_f():
    steps = [{"name": "Set up job", "conclusion": "failure"}, {"name": "Run ruff", "conclusion": "cancelled"}]
    facts = _red([_job(1, LINT, "cancelled", steps=steps), _job(3, GATE)], {1: [], 3: []})
    assert classify(facts) is Case.F
    facts["jobs"][0]["steps"][0]["conclusion"] = "success"
    assert classify(facts) is Case.C


# ---- C: a cancelled required check with every workflow completed (facts point 19) ----

NPM_CI_CANCELLED = [{"name": "Set up job", "conclusion": "success"}, {"name": "Run npm ci", "conclusion": "cancelled"}]


def _lone(name, steps=None, conclusion="cancelled", run_conclusion="cancelled", notes=()):
    job = _job(1, name, conclusion, steps=steps)
    return _common(
        required_checks=[name], checks=[_check(1, 7, conclusion, name=name)], runs=[_run(conclusion=run_conclusion)],
        jobs=[job], jobs_total=1, annotations={1: list(notes)},
    )


def test_c_a_sole_cancelled_quality_job_with_completed_workflows_is_c():
    assert classify(_lone("quality", NPM_CI_CANCELLED)) is Case.C


def test_c_a_sole_cancelled_platform_gate_is_c():
    assert classify(_lone(GATE)) is Case.C


def test_c_a_cancelled_platform_gate_with_green_siblings_is_c():
    jobs = [_job(1, SLICE3, "success"), _job(2, SLICE4, "success"), _job(3, GATE, "cancelled")]
    facts = _red(jobs, {1: [], 2: [], 3: []})
    facts["runs"][0]["conclusion"] = "cancelled"
    assert classify(facts) is Case.C


def test_c_needs_no_change_list():
    facts = _lone("quality", NPM_CI_CANCELLED)
    assert "touched" not in facts
    assert classify(facts) is Case.C


def test_c_an_active_workflow_of_the_head_is_not_c():
    facts = _lone("quality", NPM_CI_CANCELLED)
    _set_runs(facts, [*facts["runs"], _run(101, "in_progress", conclusion=None)])
    assert classify(facts) is Case.F


@pytest.mark.parametrize(
    "mutate",
    [
        pytest.param(lambda f: f["jobs"][0].update(steps=[{"name": "Set up job", "conclusion": "failure"}, {"name": "Run npm ci", "conclusion": "cancelled"}]), id="failed-setup-step"),
        pytest.param(lambda f: f["jobs"][0].update(steps=[{"name": "Run npm ci", "conclusion": "timed_out"}]), id="timed-out-step"),
        pytest.param(lambda f: f["annotations"].update({1: _failed("tests/test_x.py::t")}), id="failed-test-note"),
        pytest.param(lambda f: f["runs"][0].update(conclusion="failure"), id="run-not-cancelled"),
        pytest.param(lambda f: f["runs"][0].update(conclusion="success"), id="run-succeeded"),
        pytest.param(lambda f: f["annotations"].pop(1), id="annotations-unread"),
        pytest.param(lambda f: f["annotations"].update({1: None}), id="annotation-read-failed"),
        pytest.param(lambda f: f.update(jobs=[], jobs_total=0), id="job-missing"),
        pytest.param(lambda f: f["jobs"][0].update(name="quality "), id="job-name-differs"),
        pytest.param(lambda f: f["jobs"][0].update(head_sha=OTHER), id="job-of-another-head"),
        pytest.param(lambda f: f["jobs"][0].update(status="in_progress"), id="job-still-running"),
    ],
)
def test_c_one_missing_or_contradicting_fact_gives_f(mutate):
    facts = _lone("quality", NPM_CI_CANCELLED)
    mutate(facts)
    assert classify(facts) is Case.F


def test_c_a_failed_non_gate_job_beside_a_cancelled_one_is_f():
    jobs = [_job(1, SLICE3, "cancelled"), _job(2, SLICE4, "failure"), _job(3, GATE)]
    assert classify(_red(jobs, {1: [], 2: _failed(f"{TEST_FILE}::t"), 3: []})) is Case.F


def test_c_a_lone_failed_job_is_not_c():
    assert classify(_lone("quality", STEPS, conclusion="failure", run_conclusion="failure")) is Case.F


def test_c_a_cancelled_required_job_in_a_failed_run_is_f():
    assert classify(_lone("quality", NPM_CI_CANCELLED, run_conclusion="failure")) is Case.F


# ---- A: a failed test outside the changed paths (facts point 20) ----


def test_a_a_failed_test_file_in_the_change_is_f_but_another_file_is_a():
    assert classify(_red(a_timing_test()["jobs"], a_timing_test()["annotations"], touched=("hermes_cli/other.py",))) is Case.A
    assert classify(_red(a_timing_test()["jobs"], a_timing_test()["annotations"], touched=(TEST_FILE,))) is Case.F


@pytest.mark.parametrize(
    "path",
    ["conftest.py", "tests/conftest.py", "tests/hermes_cli/conftest.py", "pyproject.toml", "uv.lock", "scripts/run_tests.sh",
     "scripts/run_tests_parallel.py", ".github/workflows/ci.yaml", "scripts/ci/check.py"],
)
def test_a_a_shared_test_file_in_the_change_is_f(path):
    facts = a_timing_test()
    facts["touched"] = ["hermes_cli/other.py", path]
    assert classify(facts) is Case.F


@pytest.mark.parametrize("touched", [None, [], "x", ["a/b.py", "a/b.py"], ["/abs.py"], ["a//b.py"], ["a/./b.py"], ["a/../b.py"], ["a\x00b.py"], [""], [5]])
def test_a_an_unreadable_change_list_is_f(touched):
    facts = a_timing_test()
    facts["touched"] = touched
    assert classify(facts) is Case.F


# ---- Review findings 1 and 2: the join by check run id, the optional job attempt, the step status ----

JOINED_SHAPES = [(a_timing_test, Case.A), (b_payment_note, Case.B), (c_cancelled_slice, Case.C)]
BAD_CHECK_RUN_IDS = [0, -1, True, False, "900", 900.0, "", [], {}]
BAD_JOB_ATTEMPTS = [0, -1, True, False, "1", 1.0, 2, 99, [], {}]
BAD_STEP_STATUSES = [
    "in_progress", "queued", "pending", "waiting", "requested", "", " completed", "completed ", "Completed",
    "COMPLETED", "complété", "completed\x00", "\x00", "完了", None, 1, 0, True, False, [], {},
]


def _joined_by(build, check_run_id, job_id=5, check_id=900):
    """The facts of build with its gate job renumbered and bound to check_id through its check_run_id."""
    facts = build()
    gate = _gate(facts)
    facts["annotations"][job_id] = facts["annotations"].pop(gate["id"])
    gate.update(id=job_id, check_run_id=check_run_id)
    facts["checks"] = [_check(check_id, 7, "failure")]
    return facts


def _with_green_job(facts, **over):
    job = _job(over.pop("id"), "docs", "success", steps=[{"name": "Build", "conclusion": "success"}])
    job.update(over)
    return _set_jobs(facts, [*facts["jobs"], job])


@pytest.mark.parametrize("build, expected", JOINED_SHAPES)
def test_a_job_is_joined_to_its_check_by_its_check_run_id_not_by_its_own_id(build, expected):
    assert classify(_joined_by(build, 900)) is expected


@pytest.mark.parametrize("build", RED_BUILDS)
def test_a_job_with_a_check_run_id_is_not_joined_to_the_check_that_has_its_own_id(build):
    assert classify(_joined_by(build, 900, check_id=5)) is Case.F
    facts = _joined_by(build, 900)
    facts["checks"] = [_check(901, 7, "failure")]
    assert classify(facts) is Case.F


@pytest.mark.parametrize("build, expected", JOINED_SHAPES)
@pytest.mark.parametrize("key", ["absent", "null"])
def test_a_job_with_no_check_run_id_is_joined_by_its_own_id(build, expected, key):
    facts = build()
    for job in facts["jobs"]:
        if key == "null":
            job["check_run_id"] = None
    assert classify(facts) is expected
    for job in facts["jobs"]:
        job["check_run_id"] = job["id"]
    assert classify(facts) is expected


@pytest.mark.parametrize("build", RED_BUILDS)
def test_the_annotations_of_a_joined_job_stay_keyed_by_the_job_id(build):
    facts = _joined_by(build, 900)
    facts["annotations"][900] = facts["annotations"].pop(5)
    assert classify(facts) is Case.F


@pytest.mark.parametrize("build, expected", JOINED_SHAPES)
@pytest.mark.parametrize("extra", [{"id": 900}, {"id": 901, "check_run_id": 900}], ids=["job-id", "check-run-id"])
def test_two_jobs_with_one_join_key_are_f(build, expected, extra):
    assert classify(_with_green_job(_joined_by(build, 900), id=901)) is expected
    assert classify(_with_green_job(_joined_by(build, 900), **extra)) is Case.F


@pytest.mark.parametrize("build, expected", JOINED_SHAPES)
def test_two_jobs_that_share_a_check_run_id_are_f_even_when_no_required_check_names_them(build, expected):
    one = _with_green_job(_joined_by(build, 900), id=901, check_run_id=905)
    assert classify(_with_green_job(one, id=902, check_run_id=906)) is expected
    assert classify(_with_green_job(one, id=902, check_run_id=905)) is Case.F


@pytest.mark.parametrize("build, expected", JOINED_SHAPES)
@pytest.mark.parametrize("value", BAD_CHECK_RUN_IDS, ids=repr)
def test_a_present_check_run_id_that_is_not_a_positive_whole_number_makes_the_jobs_unusable(build, expected, value):
    assert classify(_joined_by(build, value)) is Case.F
    facts = build()
    facts["jobs"][0]["check_run_id"] = 901
    assert classify(facts) is expected
    facts["jobs"][0]["check_run_id"] = value
    assert classify(facts) is Case.F


@pytest.mark.parametrize("build, expected", JOINED_SHAPES)
def test_a_job_attempt_may_be_absent_or_null(build, expected):
    facts = build()
    for job in facts["jobs"]:
        del job["run_attempt"]
    assert classify(facts) is expected
    for job in facts["jobs"]:
        job["run_attempt"] = None
    assert classify(facts) is expected
    facts["jobs"][0]["run_attempt"] = 1
    assert classify(facts) is expected


@pytest.mark.parametrize("build, expected", JOINED_SHAPES)
@pytest.mark.parametrize("position", [0, -1])
@pytest.mark.parametrize("value", BAD_JOB_ATTEMPTS, ids=repr)
def test_a_present_job_attempt_that_is_not_the_attempt_of_its_run_is_f(build, expected, position, value):
    facts = build()
    for job in facts["jobs"]:
        del job["run_attempt"]
    facts["jobs"][position]["run_attempt"] = 1
    assert classify(facts) is expected
    facts["jobs"][position]["run_attempt"] = value
    assert classify(facts) is Case.F


@pytest.mark.parametrize("build, expected", JOINED_SHAPES)
def test_a_present_job_attempt_is_compared_with_the_attempt_of_its_own_run(build, expected):
    facts = build()
    facts["runs"][0]["run_attempt"] = 3
    for job in facts["jobs"]:
        del job["run_attempt"]
    assert classify(facts) is expected
    facts["jobs"][0]["run_attempt"] = 3
    assert classify(facts) is expected
    facts["jobs"][0]["run_attempt"] = 1
    assert classify(facts) is Case.F


def _set_step_status(facts, status):
    for job in facts["jobs"]:
        for step in job["steps"]:
            step["status"] = status
    return facts


@pytest.mark.parametrize("build, expected", JOINED_SHAPES)
@pytest.mark.parametrize("status", BAD_STEP_STATUSES, ids=repr)
def test_a_step_that_is_not_completed_makes_the_steps_of_its_job_unusable(build, expected, status):
    assert classify(_set_step_status(build(), "completed")) is expected
    for index, job in enumerate(build()["jobs"]):
        if job["steps"]:
            facts = build()
            facts["jobs"][index]["steps"][-1]["status"] = status
            assert classify(facts) is Case.F, index


@pytest.mark.parametrize("build, expected", JOINED_SHAPES)
def test_a_completed_step_still_needs_a_known_conclusion_and_a_missing_status_is_accepted(build, expected):
    facts = _set_step_status(build(), "completed")
    assert classify(facts) is expected
    for conclusion in (None, "", "done", "in_progress", 1, True):
        broken = _set_step_status(build(), "completed")
        broken["jobs"][-1]["steps"][-1]["conclusion"] = conclusion
        assert classify(broken) is Case.F, conclusion
    mixed = build()
    mixed["jobs"][-1]["steps"][0]["status"] = "completed"
    assert classify(mixed) is expected


# ---- Review finding 12: case B needs every job that did not pass to be unstarted, or the gate at its verdict ----

VERDICT_TIMED_OUT = [
    {"name": "Set up job", "conclusion": "success"},
    {"name": "Evaluate job results", "conclusion": "timed_out"},
]


@pytest.mark.parametrize("steps", [None, []], ids=["gate-steps", "no-steps"])
@pytest.mark.parametrize("notes", [[], NOTE], ids=["no-note", "titled-note"])
def test_b_a_cancelled_gate_beside_a_job_the_host_did_not_start_is_f(steps, notes):
    jobs = [_job(1, SLICE3, steps=[]), _job(2, GATE, "cancelled", steps=steps)]
    assert classify(_red(jobs, {1: NOTE, 2: notes})) is Case.F
    assert classify(_red([_job(1, SLICE3, steps=[]), _job(2, GATE)], {1: NOTE, 2: notes})) is Case.B


def test_b_a_gate_with_no_steps_and_no_titled_note_beside_a_job_the_host_did_not_start_is_f():
    jobs = [_job(1, SLICE3, steps=[]), _job(2, GATE, steps=[])]
    assert classify(_red(jobs, {1: NOTE, 2: []})) is Case.F
    assert classify(_red(jobs, {1: NOTE, 2: NOTE})) is Case.B
    assert classify(_red([_job(1, SLICE3, steps=[]), _job(2, GATE)], {1: NOTE, 2: []})) is Case.B


def test_b_a_gate_with_no_steps_and_only_failed_test_notes_beside_a_job_the_host_did_not_start_is_f():
    jobs = [_job(1, SLICE3, steps=[]), _job(2, GATE, steps=[])]
    assert classify(_red(jobs, {1: NOTE, 2: _failed(f"{TEST_FILE}::t")})) is Case.F
    assert classify(_red(jobs, {1: NOTE, 2: NOTE})) is Case.B


@pytest.mark.parametrize("build, expected", JOINED_SHAPES)
def test_a_gate_whose_verdict_step_timed_out_is_not_a_gate_that_failed_at_its_verdict(build, expected):
    facts = build()
    _gate(facts)["steps"] = [dict(step) for step in VERDICT_TIMED_OUT]
    assert classify(facts) is Case.F
    _gate(facts)["steps"] = _gate_steps("failure")
    assert classify(facts) is expected


def test_c_a_cancelled_sibling_beside_a_gate_whose_verdict_step_timed_out_is_f_not_c():
    jobs = [_job(1, SLICE3, "cancelled"), _job(3, GATE, steps=VERDICT_TIMED_OUT)]
    assert classify(_red(jobs, {1: [], 3: []})) is Case.F
    jobs[1] = _job(3, GATE)
    assert classify(_red(jobs, {1: [], 3: []})) is Case.C
    jobs[1] = _job(3, GATE, "timed_out", steps=_gate_steps("timed_out"))
    assert classify(_red(jobs, {1: [], 3: []})) is Case.F


def test_a_a_failed_slice_beside_a_gate_whose_verdict_step_timed_out_is_f_not_a():
    jobs = [_job(1, SLICE3), _job(3, GATE, steps=VERDICT_TIMED_OUT)]
    assert classify(_red(jobs, {1: _failed(f"{TEST_FILE}::t"), 3: []})) is Case.F
    jobs[1] = _job(3, GATE)
    assert classify(_red(jobs, {1: _failed(f"{TEST_FILE}::t"), 3: []})) is Case.A


def test_a_timed_out_step_still_counts_as_a_failed_step_of_a_job_that_did_not_pass():
    steps = [{"name": "Set up job", "conclusion": "success"}, {"name": "Run ruff", "conclusion": "timed_out"}]
    assert classify(_red([_job(1, LINT, "cancelled", steps=steps), _job(3, GATE)], {1: [], 3: []})) is Case.F
    steps[1]["conclusion"] = "cancelled"
    assert classify(_red([_job(1, LINT, "cancelled", steps=steps), _job(3, GATE)], {1: [], 3: []})) is Case.C


# ---- Review finding 13: only a Failed test note needs a message, and a text of exactly the cap is whole ----

UNREAD_NOTES = [
    pytest.param({"title": "Notice"}, id="message-missing"),
    pytest.param({"title": "Notice", "message": None}, id="message-null"),
    pytest.param({"title": "Notice", "message": ""}, id="message-empty"),
    pytest.param({"title": "Notice", "message": "   "}, id="message-blank"),
    pytest.param({"title": "Notice", "message": "x" * 256}, id="message-at-the-cap"),
    pytest.param({"title": "Notice", "message": "x" * 257}, id="message-over-the-cap"),
    pytest.param({"title": "Notice", "message": "ü✓日" * 500}, id="message-multibyte-far-over-the-cap"),
    pytest.param({"title": "Notice", "message": "cut off..."}, id="message-with-dots"),
    pytest.param({"title": "Notice", "message": "***"}, id="message-masked"),
    pytest.param({"title": "Notice", "message": "[REDACTED]"}, id="message-redacted"),
    pytest.param({"title": "Notice", "message": "…"}, id="message-ellipsis"),
    pytest.param({"title": "Notice", "message": 5}, id="message-not-text"),
    pytest.param({"title": "Notice", "message": ["x"]}, id="message-a-list"),
    pytest.param({"title": "Notice", "message": "nul \x00 inside"}, id="message-nul"),
    pytest.param({"title": "Notice", "level": "warning"}, id="message-missing-with-a-level"),
]
BAD_TITLES = [
    None, "", "   ", "***", "...", "…", "[REDACTED]", "cut…", "x" * 257, "ü" * 300, 5, True, ["Notice"],
    "\n", "\x00",
]


def _b_with_notes(notes, gate_notes=()):
    return _red([_job(1, SLICE3, steps=[]), _job(2, GATE)], {1: list(notes), 2: list(gate_notes)})


@pytest.mark.parametrize("note", UNREAD_NOTES)
def test_a_note_that_is_not_a_failed_test_needs_no_message_and_none_is_read(note):
    assert classify(_b_with_notes([note])) is Case.B
    assert classify(_b_with_notes([NOTE[0], note], [note])) is Case.B
    cancelled = [_job(1, SLICE3, "cancelled"), _job(2, SLICE4, "success"), _job(3, GATE)]
    assert classify(_red(cancelled, {1: [note], 2: [], 3: [note]})) is Case.C
    failed = [_job(1, SLICE3), _job(3, GATE)]
    assert classify(_red(failed, {1: _failed(f"{TEST_FILE}::t") + [note], 3: [note]})) is Case.A


@pytest.mark.parametrize("title", BAD_TITLES, ids=repr)
def test_a_note_without_a_whole_title_is_still_unusable(title):
    assert classify(_b_with_notes([{"title": title, "message": "n"}])) is Case.F
    assert classify(_b_with_notes([{"title": "Notice"}, {"title": title}])) is Case.F
    assert classify(_b_with_notes([{"message": "n"}])) is Case.F
    assert classify(_b_with_notes([{"title": "Notice"}])) is Case.B


@pytest.mark.parametrize("level", ["info", "", None, 5, True, "Notice", ["notice"]], ids=repr)
def test_a_present_level_that_is_not_a_known_level_still_makes_a_note_unusable(level):
    assert classify(_b_with_notes([{"title": "Notice", "level": level}])) is Case.F
    for known in ("notice", "warning", "failure"):
        assert classify(_b_with_notes([{"title": "Notice", "level": known}])) is Case.B


@pytest.mark.parametrize("fill", ["T", "é", "日"])
@pytest.mark.parametrize("length, expected", [(1, Case.B), (255, Case.B), (256, Case.B), (257, Case.F), (1000, Case.F)])
def test_a_title_of_exactly_the_cap_is_whole_and_a_longer_one_is_not(length, expected, fill):
    assert classify(_b_with_notes([{"title": fill * length}])) is expected
    assert classify(_b_with_notes([{"title": fill * length, "message": "n"}])) is expected


def _id_of_length(length, fill="x"):
    head = f"{TEST_FILE}::test_"
    return head + fill * (length - len(head))


@pytest.mark.parametrize("fill", ["x", "é", "日"])
@pytest.mark.parametrize("length, expected", [(255, Case.A), (256, Case.A), (257, Case.F), (300, Case.F)])
def test_a_failed_test_id_of_exactly_the_cap_gives_a_and_a_longer_one_is_f(length, expected, fill):
    ident = _id_of_length(length, fill)
    assert len(ident) == length
    assert classify(_a_with(tests=(ident,))) is expected
    assert classify(_a_with(tests=(f"{TEST_FILE}::other", ident), count=2)) is expected


@pytest.mark.parametrize("position", [0, 1], ids=["count-note", "id-note"])
@pytest.mark.parametrize(
    "message",
    [None, "", "   ", "***", "...", "…", "[REDACTED]", 5, ["x"], "x" * 257, "count 1" + "." * 3, "ü" * 300],
    ids=repr,
)
def test_a_failed_test_note_without_a_whole_message_is_f(position, message):
    facts = a_timing_test()
    assert classify(facts) is Case.A
    facts["annotations"][1][position]["message"] = message
    assert classify(facts) is Case.F
    del facts["annotations"][1][position]["message"]
    assert classify(facts) is Case.F


def test_a_failed_test_note_is_the_only_note_whose_message_is_required():
    facts = a_timing_test()
    facts["annotations"][1].append({"title": "Notice"})
    facts["annotations"][1].append({"title": "Warning", "message": None, "level": "warning"})
    assert classify(facts) is Case.A
    facts["annotations"][1].append({"title": "Failed test", "level": "failure"})
    assert classify(facts) is Case.F


# ---- Review finding 14: a head with one required name missing and the others settled, and a green sibling ----


def _d_names(*checks, names=(GATE, "quality")):
    facts = d_no_run_at_all()
    facts["required_checks"] = list(names)
    return _set_checks(facts, list(checks))


def _quality(check_id=10, conclusion="success", suite=7):
    return _check(check_id, suite, conclusion, name="quality")


@pytest.mark.parametrize("conclusion", ["success", "failure", "cancelled", "skipped", "neutral", "timed_out"])
def test_d_one_required_name_with_no_check_beside_a_settled_one_is_d(conclusion):
    assert classify(_d_names(_quality(conclusion=conclusion))) is Case.D
    assert classify(_d_names(_quality(conclusion=conclusion), names=("quality", GATE))) is Case.D


def test_d_several_missing_names_beside_a_settled_one_are_d():
    names = (GATE, "quality", "lint")
    assert classify(_d_names(_quality(), names=names)) is Case.D
    assert classify(_d_names(_quality(), _check(11, 7, "failure", name="lint"), names=names)) is Case.D
    assert classify(_d_names(names=names)) is Case.D


def test_d_every_name_missing_is_still_d():
    assert classify(_d_names()) is Case.D
    assert classify(d_no_run_at_all()) is Case.D


@pytest.mark.parametrize(
    "checks",
    [
        pytest.param([_check(10, 7, None, name="quality")], id="other-name-unfinished"),
        pytest.param([{**_check(10, 7, None, name="quality"), "status": "in_progress"}], id="other-name-in-progress"),
        pytest.param([{**_check(10, 7, None, name="quality"), "status": "queued"}], id="other-name-queued"),
        pytest.param([_quality(10), _quality(11)], id="other-name-doubled"),
        pytest.param([_quality(10, "success"), _quality(11, "failure")], id="other-name-doubled-with-two-conclusions"),
        pytest.param([_quality(10), _quality(11, suite=3), _quality(12, None)], id="other-name-doubled-and-unfinished"),
        pytest.param([_quality(10, None), _quality(11, suite=3)], id="other-name-unfinished-in-the-newest-suite"),
    ],
)
def test_d_another_name_that_is_not_one_settled_check_is_not_d(checks):
    assert classify(_d_names(*checks)) is Case.F
    assert classify(_d_names(_quality())) is Case.D


def test_d_a_doubled_check_of_an_older_suite_is_only_history():
    assert classify(_d_names(_quality(10, suite=7), _quality(11, suite=3), _quality(12, "failure", suite=3))) is Case.D
    assert classify(_d_names(_quality(10, suite=3), _quality(11, suite=3), _quality(12, suite=7))) is Case.D


def test_d_a_missing_name_beside_two_others_needs_both_others_settled():
    names = (GATE, "quality", "lint")
    assert classify(_d_names(_quality(), _check(11, 7, "success", name="lint"), names=names)) is Case.D
    assert classify(_d_names(_quality(), _check(11, 7, None, name="lint"), names=names)) is Case.F
    assert classify(_d_names(_quality(), _quality(12), _check(11, 7, "success", name="lint"), names=names)) is Case.F


def test_d_every_name_present_is_not_d():
    assert classify(_d_names(_quality(), _check(11, 7, "success"))) is not Case.D
    assert classify(_d_names(_quality(), _check(11, 7, "success"))) is Case.F


@pytest.mark.parametrize("status", ["queued", "in_progress", "waiting", "pending", "requested"])
def test_d_a_missing_name_beside_a_settled_one_still_waits_for_every_run_of_the_head(status):
    facts = _d_names(_quality())
    _set_runs(facts, [_run(101, status, conclusion=None)])
    assert classify(facts) is Case.F
    _set_runs(facts, [_run(101, "completed", conclusion="success")])
    assert classify(facts) is Case.D


@pytest.mark.parametrize(
    "mutate",
    [
        pytest.param(lambda f: f["pull"].update(state="closed"), id="pull-closed"),
        pytest.param(lambda f: f["pull"].update(head_sha=OTHER), id="pull-head-moved"),
        pytest.param(lambda f: f["pull"].update(mergeable=None), id="mergeable-unknown"),
        pytest.param(lambda f: f["pull"].update(mergeable=False), id="not-mergeable"),
        pytest.param(lambda f: f["pull"].update(mergeable=1), id="mergeable-not-a-boolean"),
        pytest.param(lambda f: f["pull"].update(base_sha=OTHER), id="base-is-not-main"),
        pytest.param(lambda f: f.update(main_sha=OTHER), id="main-moved"),
        pytest.param(lambda f: f.update(elapsed_seconds=1199), id="before-the-threshold"),
        pytest.param(lambda f: f.pop("pull"), id="no-pull"),
    ],
)
def test_d_with_a_settled_name_keeps_every_other_rule_of_d(mutate):
    facts = _d_names(_quality())
    assert classify(facts) is Case.D
    mutate(facts)
    assert classify(facts) is Case.F


def _with_a_required_sibling(build, conclusion="success", run_conclusion="failure"):
    facts = build()
    facts["required_checks"] = [GATE, "quality"]
    facts["runs"][0]["conclusion"] = run_conclusion
    steps = [{"name": "Set up job", "conclusion": "success"}, {"name": "Run npm ci", "conclusion": "success"}]
    facts["jobs"].append(_job(50, "quality", conclusion, steps=steps))
    facts["jobs_total"] = len(facts["jobs"])
    facts["annotations"][50] = []
    return _set_checks(facts, [*facts["checks"], _check(50, 7, conclusion, name="quality")])


@pytest.mark.parametrize("run_conclusion", ["failure", "cancelled"])
@pytest.mark.parametrize("conclusion", ["success", "skipped", "neutral"])
@pytest.mark.parametrize("build, expected", JOINED_SHAPES)
def test_a_green_sibling_that_agrees_with_its_job_is_fine_in_a_red_run(build, expected, conclusion, run_conclusion):
    assert classify(_with_a_required_sibling(build, conclusion, run_conclusion)) is expected


@pytest.mark.parametrize("build", RED_BUILDS)
def test_a_green_required_sibling_that_disagrees_with_its_job_is_f(build):
    facts = _with_a_required_sibling(build)
    assert classify(facts) is not Case.F
    facts["jobs"][-1]["conclusion"] = "failure"
    assert classify(facts) is Case.F
    facts = _with_a_required_sibling(build)
    facts["jobs"][-1]["name"] = "quality "
    assert classify(facts) is Case.F


@pytest.mark.parametrize("build", RED_BUILDS)
def test_a_red_required_check_joined_to_a_job_of_a_passing_run_is_f(build):
    assert classify(build()) is not Case.F
    for conclusion in ("success", "skipped", "neutral"):
        facts = build()
        facts["runs"][0]["conclusion"] = conclusion
        assert classify(facts) is Case.F, conclusion
        assert classify(_with_a_required_sibling(build, run_conclusion=conclusion)) is Case.F, conclusion


@pytest.mark.parametrize("build", RED_BUILDS)
def test_a_red_required_sibling_needs_its_job_in_the_same_run(build):
    facts = _with_a_required_sibling(build, "failure")
    facts["jobs"][-1]["steps"] = [dict(step) for step in STEPS]
    assert classify(facts) is Case.F
    facts = _with_a_required_sibling(build, "failure")
    del facts["jobs"][-1]
    facts["jobs_total"] -= 1
    assert classify(facts) is Case.F
    facts = _with_a_required_sibling(build)
    del facts["jobs"][-1]
    facts["jobs_total"] -= 1
    assert classify(facts) is not Case.F


@pytest.mark.parametrize("build, expected", JOINED_SHAPES)
def test_a_green_required_check_with_no_job_is_still_not_in_the_way(build, expected):
    facts = _with_a_required_sibling(build)
    del facts["jobs"][-1]
    facts["jobs_total"] -= 1
    assert classify(facts) is expected
