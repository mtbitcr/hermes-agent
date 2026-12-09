"""Delivery check cause: did the change cause a failed or missing required check?

Today every red required check goes back to the builder and a head with no check waits without a
record. This module tells the cases apart so that later steps can act on the ones the builder cannot
fix. It is one pure, deterministic function over facts its caller supplies: no network, no GitHub
fetch, no restart of a check, no change of a delivery, no clock, no randomness, no file or
environment read. The elapsed time and its threshold come in as facts, so no timeout is chosen here.

The classifier is a closed list. CASE_FACTS names, for each case A to E, the facts that case needs
(FACT_KEYS maps each fact to the keys of the facts dict). A case is returned only if every fact it
needs is present, whole, unclipped, not blank, not masked and consistent with the other facts;
otherwise that case does not match. Every input that matches no case yields F, the answer that sends
the work back to the builder exactly as today. Each case has one verify step that tests all of its
facts before its predicate is evaluated. The rules run in the order C, A, B, D, E, F and the first
match decides.

Case A (a test that fails by chance) needs the complete failed test list of every failed Linux slice:
one notice titled "Failed test" whose message is "count N" (N a positive decimal number) and exactly N
distinct failure notes with that title, each a complete "path::name" id with a clean repository path
(the path before the first "::"), and the changed files of the pull request. It is returned only when
no failed test path is among the changed files and no shared test file changed. It records eligibility
only: the owner's restart rule decides what a later step does. Case C (a cancelled job) needs no
changed file: a cancelled required job (or a cancelled sibling of a gate that failed only at its
verdict step) with every workflow of the head completed. The platform gate is the job named
PLATFORM_GATE; a required job of another name, such as "quality", is an ordinary job. Case B needs
every job that did not pass to be a failed job with no steps and a note titled other than "Failed
test", or the gate failed only at its verdict step with that step failed, not timed out, and at least
one job of the first kind. Case D needs at least one required name with no check and every other
required name with one finished check in its newest suite. Names of jobs and steps and the titles of
notes match a known value only when they are equal to it, never by a prefix or a part. A job that is
used as evidence and whose steps show a failure before its tests, or whose steps contradict its
result, yields F.

The facts are one dict:

- required_checks: names of the required checks; head: the commit id (R).
- checks and checks_total: the required check runs of the head, each with id, name, suite and
  conclusion (the key is present; null while not finished), and the total the read reported (R). A
  read is complete only when the total equals the list, so an empty read is complete only with a total
  of 0. A required check that is still unfinished is never classified.
- runs and runs_total: every workflow run of the head (id, head_sha, status, conclusion, run_attempt)
  and their total count (W). A completed run has a conclusion; a run that is not completed has none.
- jobs and jobs_total: the latest jobs of the run that holds the red check, each with id, name,
  status, conclusion, steps (each with name, conclusion and, if given, the status "completed"), run_id,
  head_sha and, if given, check_run_id and run_attempt (J, and S, the step evidence). A job is the job
  of the check run named by its check_run_id, or by its own id when that is null or absent, and no two
  jobs share that id. The run_id must name a completed run of the list, on the same attempt when the
  job gives one, and every red required check must have a job with its id, name and conclusion.
  Every required check must be single and finished, a green one that has a job must agree with it, and
  a red one must not sit in a run that passed. A job that did not pass needs steps that agree with its
  result: a cancelled job has no failed step, a failed job that has steps has a failed one, and a job has no
  failed step other than its own named test step (TEST_JOB_STEPS) or, on the gate, its verdict step
  (GATE_VERDICT_STEP), so a failed setup step, on the gate too, gives F. A job of a Linux test slice
  also needs its named test step to report failure before its Failed test notes count.
- annotations: for each job id that did not pass, the gate included, the annotations read for that
  job (title, message), each with a title that says something, and a message that says something when
  the title is "Failed test" (A), which is the only note whose message is read; an empty list is a
  successful empty read, an omitted or malformed entry, or a note that is blank, only a placeholder,
  cut or partly masked, is no read: a title (or Failed test message) of more than 256 characters may
  have been cut by the transport, and one with an ellipsis, three dots, two asterisks or REDACTED is
  masked or cut. A note titled exactly "Failed test" is read for its text by case A only. It is allowed only on a
  Linux slice that failed with its named test step (TEST_JOB_STEPS) reporting failure: on the gate, on
  another job, or on a slice whose test step is skipped, cancelled, not finished, absent or not the
  named one, it contradicts the jobs and the answer is F. A note may carry its level (notice, warning
  or failure); case A needs it.
- touched: the files the change touched (filename and previous_filename), readable, not empty, not
  blank, not masked, distinct; only case A reads them (C).
- pull, main_sha, elapsed_seconds and threshold_seconds: the pull request (state, head_sha, mergeable,
  base_sha) (P), main now (M), and the time since publication with the threshold to compare it to (K);
  only case D reads them.

Ids are positive whole numbers and distinct within their own list. Cases A and B need the workflow
list whole and well formed and their own run completed; a different run that is still going does not
hold them back. Cases C, D and E also need every run of the head completed.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType

from hermes_cli.kanban_delivery_fences import _PASSING, TEST_JOB_STEPS


class Case(str, Enum):
    """A: a test outside the change failed. B: the code host did not start a job. C: a job was cancelled.
    D: the head has no check. E: a required check is doubled. F: the change caused it, or the kernel
    cannot decide."""

    A = "A"
    B = "B"
    C = "C"
    D = "D"
    E = "E"
    F = "F"


# The keys of the facts dict that each fact of the plan (section 2) is read from. S is the step
# evidence of the jobs.
FACT_KEYS = MappingProxyType(
    {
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
)
# The closed list: the facts each case needs. A, B and C read the annotations and the steps of every job
# that did not pass; only A needs the changed files readable. D needs no job: its check is missing.
CASE_FACTS = MappingProxyType(
    {
        Case.A: ("R", "W", "J", "A", "C", "S"),
        Case.B: ("R", "W", "J", "A", "S"),
        Case.C: ("R", "W", "J", "A", "S"),
        Case.D: ("R", "W", "P", "M", "K"),
        Case.E: ("R", "W"),
    }
)
_NEEDED_KEYS = {
    case: tuple(dict.fromkeys(key for fact in facts for key in FACT_KEYS[fact])) for case, facts in CASE_FACTS.items()
}

# A change to any of these can break every test, so a failure is never judged outside the change.
SHARED_TEST_FILES = frozenset({"pyproject.toml", "uv.lock", "scripts/run_tests.sh", "scripts/run_tests_parallel.py"})
SHARED_TEST_PREFIXES = (".github/", "scripts/ci/")

_SHA = re.compile(r"[0-9a-f]{40}")
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]")
# Text that stands in for hidden text: two or more asterisks, three or more dots, an ellipsis, REDACTED.
_MASK = re.compile(r"\*{2,}|\.{3,}|\u2026|redacted", re.IGNORECASE)
_FAILED_TEST = "Failed test"
_COUNT = re.compile(r"count ([0-9]+)")
_LEVELS = frozenset({"notice", "warning", "failure"})
_STEP_FAILED = frozenset({"failure", "timed_out"})
# The one step of the gate job of ci.yaml (all-checks-pass) that evaluates the other jobs: the gate fails
# only through it, so it is the one failed step the gate may have. A failed 'Set up job' or any other step
# means the gate did not reach its verdict, and says nothing about the change.
GATE_VERDICT_STEP = "Evaluate job results"
# The name ci.yaml gives the gate job on a pull request. A required check bound to a job of another name is an
# ordinary job: it is not exempt from the rules that the jobs besides the gate must meet.
PLATFORM_GATE = "All required checks pass"
# The transport cuts annotation text to 256 characters (kanban_delivery_github._MAX_TEXT), so a text
# longer than that may be a cut one.
_NOTE_CAP = 256
_CONCLUSIONS = frozenset(
    {"success", "failure", "cancelled", "skipped", "neutral", "timed_out", "action_required", "stale", "startup_failure"}
)
_UNFINISHED = frozenset({"queued", "in_progress", "waiting", "pending", "requested"})


@dataclass(frozen=True)
class _Settled:
    """The facts every case reads: the checks per required name and the whole, well formed list of
    runs, with whether every run of the head has completed."""

    names: tuple[str, ...]
    newest: dict[str, list[dict]]
    runs: dict[int, dict]
    all_completed: bool


@dataclass(frozen=True)
class _Evidence:
    """The jobs of the run that holds the red check: the matched jobs of the red required checks that
    are the platform gate, the other jobs that did not pass (a red required job of another name
    included), the whole annotation read of each of those jobs, the run, and the red required checks."""

    gates: list[dict]
    others: list[dict]
    notes: dict[int, list[dict]]
    run: dict
    red: list[dict]


@dataclass(frozen=True)
class _Verified:
    """The facts of one case after its verify step: what the predicate of the case reads."""

    settled: _Settled
    evidence: _Evidence | None = None
    touched: frozenset[str] | None = None


def is_shared_test_path(path: str) -> bool:
    """True for a file that every test depends on: a conftest.py at any depth, the test runner and
    dependency files, anything under .github/ or scripts/ci/."""
    return (
        path in SHARED_TEST_FILES
        or path.startswith(SHARED_TEST_PREFIXES)
        or path.rsplit("/", 1)[-1] == "conftest.py"
    )


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_sha(value: object) -> bool:
    return isinstance(value, str) and _SHA.fullmatch(value) is not None


def _meaningful(text: object) -> bool:
    """Text that says something: not blank and not only filler such as '***', '...' or '[REDACTED]'."""
    return isinstance(text, str) and any(char.isalnum() for char in re.sub("redacted", "", text, flags=re.IGNORECASE))


def _clean_path(path: object) -> bool:
    if not isinstance(path, str) or not _meaningful(path) or path != path.strip() or path.startswith("/"):
        return False
    if _CONTROL.search(path) or _MASK.search(path) or "\\" in path:
        return False
    return all(part.strip() and part not in (".", "..") for part in path.split("/"))


def _is_id(value: object) -> bool:
    return _is_int(value) and value > 0


def _known(conclusion: object) -> bool:
    return isinstance(conclusion, str) and conclusion in _CONCLUSIONS


def _pair_ok(item: dict) -> bool:
    """A finished item has a recognized conclusion; an unfinished one has none."""
    status = item.get("status")
    if status == "completed":
        return _known(item.get("conclusion"))
    return isinstance(status, str) and status in _UNFINISHED and "conclusion" in item and item["conclusion"] is None


def _newest_checks(facts: dict, names: tuple[str, ...]) -> dict[str, list[dict]] | None:
    """The check runs of each required name that sit in its newest suite, as the review decides, from
    a read that is known to be whole. Every row of the page has a distinct id, a name and a suite id; only the
    status and conclusion of the rows in a newest suite are evidence, those of an older suite's rows are history."""
    checks, total = facts.get("checks"), facts.get("checks_total")
    if not isinstance(checks, list) or not _is_int(total) or total != len(checks):
        return None
    by_name: dict[str, list[dict]] = {name: [] for name in names}
    seen: set[int] = set()
    for check in checks:
        if not (
            isinstance(check, dict)
            and _is_id(check.get("id"))
            and check["id"] not in seen
            and _meaningful(check.get("name"))
            and _is_id(check.get("suite"))
        ):
            return None
        seen.add(check["id"])
        same_name = by_name.get(check["name"])
        if same_name is not None:
            same_name.append(check)
    newest = {}
    for name, runs in by_name.items():
        top = max((run["suite"] for run in runs), default=None)
        newest[name] = [run for run in runs if run["suite"] == top]
        if not all(
            "conclusion" in run
            and (run["conclusion"] is None or _known(run["conclusion"]))
            and ("status" not in run or _pair_ok(run))
            for run in newest[name]
        ):
            return None
    return newest


def _read_runs(facts: dict) -> dict[int, dict] | None:
    """The workflow runs of the head by id, only when the list is whole and every run is well formed."""
    runs, total = facts.get("runs"), facts.get("runs_total")
    if not isinstance(runs, list) or not _is_int(total) or total != len(runs):
        return None
    by_id: dict[int, dict] = {}
    for run in runs:
        if not (
            isinstance(run, dict)
            and _is_id(run.get("id"))
            and run["id"] not in by_id
            and run.get("head_sha") == facts["head"]
            and _is_id(run.get("run_attempt"))
            and _pair_ok(run)
        ):
            return None
        by_id[run["id"]] = run
    return by_id


def _settle(facts: dict) -> _Settled | None:
    """R and W: the required names, the head, the whole check read and the whole run read."""
    names = facts.get("required_checks")
    if not isinstance(names, list) or not names or not all(_meaningful(n) for n in names) or len(set(names)) != len(names):
        return None
    if not _is_sha(facts.get("head")):
        return None
    runs = _read_runs(facts)
    newest = _newest_checks(facts, tuple(names))
    if runs is None or newest is None:
        return None
    return _Settled(tuple(names), newest, runs, all(run["status"] == "completed" for run in runs.values()))


def _valid_steps(steps: object) -> bool:
    """Each step has a name and a known conclusion, and a status only if it is exactly "completed"."""
    return isinstance(steps, list) and all(
        isinstance(step, dict)
        and _meaningful(step.get("name"))
        and _known(step.get("conclusion"))
        and ("status" not in step or step["status"] == "completed")
        for step in steps
    )


def _optional_id(value: object) -> bool:
    return value is None or _is_id(value)


def _join_key(job: dict) -> int:
    """The id of the check run that the job is the job of: its check_run_id, else (no check run URL) its own id."""
    return job["id"] if job.get("check_run_id") is None else job["check_run_id"]


def _read_jobs(facts: dict) -> list[dict] | None:
    """J and S: the latest jobs of one run, only when the list is whole and every job is well formed."""
    jobs, total = facts.get("jobs"), facts.get("jobs_total")
    if not isinstance(jobs, list) or not jobs or not _is_int(total) or total != len(jobs):
        return None
    seen: set[int] = set()
    keys: set[int] = set()
    for job in jobs:
        if not (
            isinstance(job, dict)
            and _is_id(job.get("id"))
            and job["id"] not in seen
            and _meaningful(job.get("name"))
            and job.get("status") == "completed"
            and _known(job.get("conclusion"))
            and _valid_steps(job.get("steps"))
            and _is_id(job.get("run_id"))
            and _optional_id(job.get("check_run_id"))
            and _optional_id(job.get("run_attempt"))
            and job.get("head_sha") == facts["head"]
            and _join_key(job) not in keys
        ):
            return None
        seen.add(job["id"])
        keys.add(_join_key(job))
    return jobs


def _whole_text(text: object) -> bool:
    """Note text that says something and that the projection did not cut or mask: at most the cap, and
    with no ellipsis, run of dots or asterisks, or REDACTED marker."""
    return _meaningful(text) and len(text) <= _NOTE_CAP and not _MASK.search(text)


def _note_ok(note: object) -> bool:
    """A note has a whole title and a known level if it has one; only a Failed test note needs a whole message."""
    if not isinstance(note, dict) or not _whole_text(note.get("title")):
        return False
    if note["title"] == _FAILED_TEST and not _whole_text(note.get("message")):
        return False
    return "level" not in note or (isinstance(note["level"], str) and note["level"] in _LEVELS)


def _annotations(facts: dict, job: dict) -> list[dict] | None:
    """A: the notes of one job, only from a successful read whose every note says something."""
    by_job = facts.get("annotations")
    notes = by_job.get(job["id"]) if isinstance(by_job, dict) else None
    if not isinstance(notes, list) or not all(_note_ok(note) for note in notes):
        return None
    return notes


def _evidence(facts: dict, settled: _Settled) -> _Evidence | None:
    """Bind each required check to its own job and run, or None when it cannot be done: every required
    check is single and settled, the run agrees with its checks, and every job that did not pass,
    gate included, has a successful, whole annotation read."""
    if not all(len(settled.newest[name]) == 1 for name in settled.names):
        return None
    checks = [settled.newest[name][0] for name in settled.names]
    if any(check["conclusion"] is None for check in checks):
        return None
    red = [check for check in checks if check["conclusion"] not in _PASSING]
    if not red or (not settled.all_completed and any(check["conclusion"] == "cancelled" for check in red)):
        return None
    jobs = _read_jobs(facts)
    if jobs is None:
        return None
    by_key = {_join_key(job): job for job in jobs}
    joined = []
    for check in checks:
        job = by_key.get(check["id"])
        if job is None:
            if check["conclusion"] not in _PASSING:
                return None
            continue
        if job["name"] != check["name"] or job["conclusion"] != check["conclusion"]:
            return None
        joined.append((check, job))
    run = settled.runs.get(jobs[0]["run_id"])
    if run is None or run["status"] != "completed" or any(
        job["run_id"] != run["id"] or job.get("run_attempt") not in (None, run["run_attempt"]) for job in jobs
    ):
        return None
    if run["conclusion"] in _PASSING and any(check["conclusion"] not in _PASSING for check, _ in joined):
        return None
    red_jobs = [job for check, job in joined if check["conclusion"] not in _PASSING]
    gates = [job for job in red_jobs if job["name"] == PLATFORM_GATE]
    gate_ids = {job["id"] for job in gates}
    others = [job for job in jobs if job["conclusion"] not in _PASSING and job["id"] not in gate_ids]
    if not all(_steps_fit(job, job["id"] in gate_ids) for job in gates + others):
        return None
    notes = {}
    for job in gates + others:
        read = _annotations(facts, job)
        if read is None:
            return None
        notes[job["id"]] = read
    if not all(_failed_test_notes_fit(job, facts["annotations"].get(job["id"])) for job in jobs):
        return None
    return _Evidence(gates, others, notes, run, red_jobs)


def _touched(facts: dict) -> frozenset[str] | None:
    """C: the changed files, only when the list is readable and holds no blank, masked or doubled path."""
    touched = facts.get("touched")
    if not isinstance(touched, list) or not touched or not all(_clean_path(p) for p in touched):
        return None
    if len(set(touched)) != len(touched):
        return None
    return frozenset(touched)


def _test_step_failed(job: dict) -> bool:
    """S: the named test step of a Linux slice ran once and failed: the workflow writes the Failed test
    annotations from that step only when the test command fails."""
    named = [step for step in job["steps"] if step["name"] == TEST_JOB_STEPS[job["name"]]]
    return len(named) == 1 and named[0]["conclusion"] == "failure"


def _steps_fit(job: dict, is_gate: bool) -> bool:
    """S: the steps of a job that did not pass agree with its result. A cancelled job has no failed step,
    and a failed job that lists steps has one. The only failed step a job may have is its named test step
    or, on the gate, its verdict step (GATE_VERDICT_STEP); any other failed step, a failed setup step
    included, gives F, on the gate as on any other job."""
    failed = [step for step in job["steps"] if step["conclusion"] in _STEP_FAILED]
    if job["conclusion"] == "cancelled" and failed:
        return False
    if job["conclusion"] == "failure" and job["steps"] and not failed:
        return False
    named = TEST_JOB_STEPS.get(job["name"])
    allowed = named if named is not None else (GATE_VERDICT_STEP if is_gate else None)
    return all(step["name"] == allowed for step in failed)


def _failed_test_notes_fit(job: dict, notes: object) -> bool:
    """Failed test notes are evidence only on a Linux slice that failed in its named test step; on
    any other job, or on a slice whose test step did not run or did not fail, they contradict the jobs."""
    if not isinstance(notes, list) or not any(isinstance(n, dict) and n.get("title") == _FAILED_TEST for n in notes):
        return True
    return TEST_JOB_STEPS.get(job["name"]) is not None and job["conclusion"] == "failure" and _test_step_failed(job)


def _verify_jobs(facts: dict) -> _Verified | None:
    """R, W, J, A and S, which cases B and C read."""
    settled = _settle(facts)
    if settled is None:
        return None
    evidence = _evidence(facts, settled)
    if evidence is None:
        return None
    return _Verified(settled, evidence)


def _verify_a(facts: dict) -> _Verified | None:
    """R, W, J, A, S and C: what cases B and C read, and the changed files."""
    verified = _verify_jobs(facts)
    touched = _touched(facts)
    if verified is None or touched is None:
        return None
    return _Verified(verified.settled, verified.evidence, touched)


def _verify_d(facts: dict) -> _Verified | None:
    settled = _settle(facts)
    pull, main = facts.get("pull"), facts.get("main_sha")
    elapsed, threshold = facts.get("elapsed_seconds"), facts.get("threshold_seconds")
    if (
        settled is None
        or not (
            isinstance(pull, dict)
            and isinstance(pull.get("state"), str)
            and _is_sha(pull.get("head_sha"))
            and "mergeable" in pull
            and (pull["mergeable"] is None or isinstance(pull["mergeable"], bool))
            and _is_sha(pull.get("base_sha"))
        )
        or not _is_sha(main)
        or not (_is_int(elapsed) and elapsed >= 0 and _is_int(threshold) and threshold > 0)
    ):
        return None
    return _Verified(settled)


def _verify_e(facts: dict) -> _Verified | None:
    """R and W: every required name has a check and every one finished."""
    settled = _settle(facts)
    if settled is None:
        return None
    if any(not newest or any(check["conclusion"] is None for check in newest) for newest in settled.newest.values()):
        return None
    return _Verified(settled)


def _not_started(job: dict, notes: list[dict]) -> bool:
    """The host did not start the job: it failed with no steps and has a note titled other than Failed test,
    and none titled so. Only the titles are read."""
    titles = [note["title"] for note in notes]
    return job["conclusion"] == "failure" and job["steps"] == [] and bool(titles) and _FAILED_TEST not in titles


def _is_b(facts: dict, verified: _Verified) -> bool:
    """Every job that did not pass is a job the host did not start or the gate failed at its verdict step, and
    at least one is a job the host did not start."""
    evidence = verified.evidence
    gate_ids = {job["id"] for job in evidence.gates}
    host_failure = False
    for job in evidence.gates + evidence.others:
        if _not_started(job, evidence.notes[job["id"]]):
            host_failure = True
        elif job["id"] not in gate_ids or not _gate_failed_at_verdict(job):
            return False
    return host_failure


def _gate_failed_at_verdict(job: dict) -> bool:
    """The gate failed, and in its one verdict step only, which itself failed (it did not time out)."""
    failed = [step for step in job["steps"] if step["conclusion"] in _STEP_FAILED]
    return (
        job["conclusion"] == "failure"
        and len(failed) == 1
        and failed[0]["name"] == GATE_VERDICT_STEP
        and failed[0]["conclusion"] == "failure"
    )


def _is_c(facts: dict, verified: _Verified) -> bool:
    """Every workflow of the head is completed; every job that did not pass besides the gate is
    cancelled, and at least one job is; a gate that did not pass was cancelled or failed only at its
    verdict step; a required job that was cancelled sits in a cancelled run."""
    evidence = verified.evidence
    if not verified.settled.all_completed or not evidence.others + evidence.gates:
        return False
    if not any(job["conclusion"] == "cancelled" for job in evidence.others + evidence.gates):
        return False
    if any(job["conclusion"] != "cancelled" for job in evidence.others):
        return False
    if not all(job["conclusion"] == "cancelled" or _gate_failed_at_verdict(job) for job in evidence.gates):
        return False
    if any(note["title"] == _FAILED_TEST for notes in evidence.notes.values() for note in notes):
        return False
    return evidence.run["conclusion"] == "cancelled" or not any(
        job["conclusion"] == "cancelled" for job in evidence.red)


def _failed_test_ids(notes: list[dict]) -> list[str] | None:
    """The test ids of one failed slice, only from the complete list: one notice "count N" and exactly N
    distinct failure notes, each a "path::name" with a clean path and a name; no other note carries the title."""
    titled = [note for note in notes if note["title"] == _FAILED_TEST]
    counts = [note for note in titled if note.get("level") == "notice"]
    tests = [note for note in titled if note.get("level") == "failure"]
    if len(counts) != 1 or len(counts) + len(tests) != len(titled):
        return None
    found = _COUNT.fullmatch(counts[0]["message"])
    if found is None or found[1] != str(int(found[1])) or int(found[1]) == 0:
        return None
    ids = [note["message"] for note in tests]
    if len(ids) != int(found[1]) or len(set(ids)) != len(ids):
        return None
    for ident in ids:
        path, separator, name = ident.partition("::")
        if not separator or not _clean_path(path) or not name.strip() or _CONTROL.search(ident):
            return None
        if not _brackets_close(name) or not all(_names_a_node(part) for part in _components(name)):
            return None
    return ids


def _names_a_node(component: str) -> bool:
    """One part of a test id after its path names a node: a nonempty name before its parameter suffix, which has
    no ':' left in it by a cut or doubled separator, and a suffix, if any, that runs from the first '[' to the
    part's end (pytest appends nothing after the bracket it closes). The brackets are known to close."""
    node, bracket, rest = component.partition("[")
    return bool(node.strip()) and ":" not in node and (not bracket or rest.endswith("]"))


def _components(name: str) -> list[str]:
    """The parts of a test id after its path: the text between "::" separators outside parameter brackets, which
    may hold "::" themselves. The brackets are known to close."""
    parts, depth, start, index = [], 0, 0, 0
    while index < len(name):
        if name.startswith("::", index) and depth == 0:
            parts.append(name[start:index])
            index = start = index + 2
            continue
        depth += (name[index] == "[") - (name[index] == "]")
        index += 1
    return [*parts, name[start:]]


def _brackets_close(name: str) -> bool:
    """A test id whose parameter brackets do not close was cut: pytest closes every bracket it opens."""
    depth = 0
    for char in name:
        depth += (char == "[") - (char == "]")
        if depth < 0:
            return False
    return depth == 0


def _is_a(facts: dict, verified: _Verified) -> bool:
    """Only failed Linux slices, each with its exact test step failed and its complete test list, and, if
    it did not pass, the gate failed at its verdict step; no failed test file and no shared test file is
    in the change."""
    evidence = verified.evidence
    if not evidence.others or evidence.run["conclusion"] in _PASSING:
        return False
    if not all(job["conclusion"] == "failure" and _gate_failed_at_verdict(job) for job in evidence.gates):
        return False
    failed_paths: set[str] = set()
    for job in evidence.others:
        if TEST_JOB_STEPS.get(job["name"]) is None or job["conclusion"] != "failure" or not _test_step_failed(job):
            return False
        ids = _failed_test_ids(evidence.notes[job["id"]])
        if ids is None:
            return False
        failed_paths.update(ident.partition("::")[0] for ident in ids)
    touched = verified.touched
    return not any(is_shared_test_path(path) for path in touched) and not failed_paths & touched


def _one_settled(checks: list[dict]) -> bool:
    return len(checks) == 1 and checks[0]["conclusion"] is not None


def _is_d(facts: dict, verified: _Verified) -> bool:
    """At least one required name has no check, and every other has one finished check in its newest suite."""
    settled, pull = verified.settled, facts["pull"]
    newest = [settled.newest[name] for name in settled.names]
    return (
        settled.all_completed
        and not all(newest)
        and all(_one_settled(checks) for checks in newest if checks)
        and pull["state"] == "open"
        and pull["head_sha"] == facts["head"]
        and pull["mergeable"] is True
        and pull["base_sha"] == facts["main_sha"]
        and facts["elapsed_seconds"] >= facts["threshold_seconds"]
    )


def _is_e(facts: dict, verified: _Verified) -> bool:
    settled = verified.settled
    return settled.all_completed and any(len(runs) > 1 for runs in settled.newest.values())


_RULES = (
    (Case.C, _verify_jobs, _is_c),
    (Case.A, _verify_a, _is_a),
    (Case.B, _verify_jobs, _is_b),
    (Case.D, _verify_d, _is_d),
    (Case.E, _verify_e, _is_e),
)


def classify(facts: object) -> Case:
    """Sort a red or missing required check of a head into one case, from the facts alone. A case is
    returned only when every fact in its CASE_FACTS list passes its verify step."""
    if not isinstance(facts, dict):
        return Case.F
    for case, verify, matches in _RULES:
        if any(facts.get(key) is None for key in _NEEDED_KEYS[case]):
            continue
        verified = verify(facts)
        if verified is not None and matches(facts, verified):
            return case
    return Case.F
