"""The fact reader of the outside-cause classifier.

It reads, through the read_checks transport and its opt-in classification projection, only the facts
:mod:`hermes_cli.kanban_delivery_ci_cause` needs, validates each one before the classifier sees it, and
returns the classifier's case with the safe ids that let a later reader verify it. Every read is a bounded
GET named in the owner's facts; none writes, none leaves the bound repository, and nothing is read that no
case needs: a required check that is red is bound to its job and annotations, and the files of the pull
request are read only when a failed test slice could make case A.

A read that fails (an error status, a transport error, a missing or invalid field, a list that is short,
long, repeated or in conflict with its count) leaves the facts that depend on it out, so the classifier
gives F. A pull request or workflow list that changes while the facts are read makes the reading stale:
nothing is returned for it. Nothing here reads the database, the clock or the configuration.
"""

from __future__ import annotations

import re
from typing import NamedTuple, Optional

from hermes_cli.kanban_delivery_ci_cause import Case, _failed_test_ids, classify
from hermes_cli.kanban_delivery_fences import _PASSING, TEST_JOB_STEPS

RUN_PAGES = 10  # GitHub lists at most 1,000 workflow runs for one head_sha query: up to 10 pages of 100
ANNOTATION_PAGES = 10
FILE_PAGES = 30  # GitHub lists at most 3,000 files of a pull request
MAX_FILES = 3000
MAX_JOB_RUNS = 10  # the completed runs of the head whose jobs are read to find the red check's run
MAX_RED_JOBS = 30  # the jobs of one run that did not pass, each with its own annotation reads
MAX_TESTS = 200  # the failed test ids a record may hold
_SHA = re.compile(r"[0-9a-f]{40}")


class Cause(NamedTuple):
    case: Case
    ids: dict


class _Unavailable(Exception):
    """One read or fact cannot be used: the cases that need it get none."""


class _Stale(Exception):
    """The pull request or the workflow list changed while the facts were read."""


def _ident(value) -> bool:
    return type(value) is int and value > 0


def _count(value) -> bool:
    return type(value) is int and value >= 0


def _sha(value) -> bool:
    return isinstance(value, str) and _SHA.fullmatch(value) is not None


def _get(github, path: str, **query) -> tuple:
    """``(data, next_page)`` of one 200 answer of the classification projection; anything else is unavailable."""
    try:
        answer = github.request("GET", path, query=query or None, facts=True)
    except Exception:  # a refusal, a network error or a stand-in that raises: this read gives nothing
        raise _Unavailable from None
    if not isinstance(answer, dict) or answer.get("status") != 200 or not isinstance(answer.get("data"), (dict, list)):
        raise _Unavailable
    return answer["data"], answer.get("next_page")


def _listing(data, key: str, limit: int) -> tuple:
    """``(rows, total_count)`` of one answer that lists dict rows under ``key``."""
    rows = data.get(key) if isinstance(data, dict) else None
    total = data.get("total_count") if isinstance(data, dict) else None
    if not isinstance(rows, list) or not _count(total) or total > limit or not all(isinstance(r, dict) for r in rows):
        raise _Unavailable
    return rows, total


def _checks(github, repository: str, head: str, names: list) -> list:
    """Each required name's check runs on the head: one whole page of up to 100 rows by ``filter=latest`` and
    the exact name, each row of the head and the name, with distinct positive ids and a valid suite."""
    found = []
    for name in names:
        data, _ = _get(github, f"/repos/{repository}/commits/{head}/check-runs",
                       filter="latest", check_name=name, per_page=100)
        rows, total = _listing(data, "check_runs", 100)
        if len(rows) != total:
            raise _Unavailable
        for row in rows:
            suite = row.get("check_suite")
            if (not _ident(row.get("id")) or row.get("head_sha") != head or row.get("name") != name
                    or not isinstance(suite, dict) or not _ident(suite.get("id"))):
                raise _Unavailable
            found.append({"id": row["id"], "name": name, "status": row.get("status"),
                          "conclusion": row.get("conclusion"), "suite": suite["id"]})
    if len({check["id"] for check in found}) != len(found):
        raise _Unavailable
    return found


def _runs(github, repository: str, head: str) -> list:
    """The workflow runs of the head, page by page of up to 100 within :data:`RUN_PAGES`, each page of the
    same total and the distinct ids exactly that many."""
    runs, seen, total = [], set(), None
    for page in range(1, RUN_PAGES + 1):
        data, more = _get(github, f"/repos/{repository}/actions/runs", head_sha=head, per_page=100, page=page)
        rows, count = _listing(data, "workflow_runs", 10**9)
        if total is not None and count != total:
            raise _Unavailable
        total = count
        for row in rows:
            if (not _ident(row.get("id")) or row["id"] in seen or row.get("head_sha") != head
                    or not _ident(row.get("run_attempt")) or not isinstance(row.get("status"), str)):
                raise _Unavailable
            seen.add(row["id"])
            runs.append({"id": row["id"], "head_sha": head, "status": row["status"],
                         "conclusion": row.get("conclusion"), "run_attempt": row["run_attempt"]})
        if len(seen) > total or (not rows and len(seen) < total):
            raise _Unavailable
        if len(seen) == total:
            if more is True:
                raise _Unavailable  # the code host names a page after the last run it counted
            return runs
    raise _Unavailable  # not read whole within the bound


def _steps(steps) -> list:
    if not isinstance(steps, list):
        raise _Unavailable
    out, last = [], 0
    for step in steps:
        if not isinstance(step, dict) or not _ident(step.get("number")) or step["number"] <= last:
            raise _Unavailable
        last = step["number"]
        out.append({"name": step.get("name"), "conclusion": step.get("conclusion")})
    return out


def _jobs_of(github, repository: str, head: str, run: dict) -> list:
    """The latest jobs of one run: one page of up to 100, whole, each job of the run and the head, its
    ordered steps, and its check run url, when it has one, naming its own id."""
    data, more = _get(github, f"/repos/{repository}/actions/runs/{run['id']}/jobs", filter="latest", per_page=100)
    rows, total = _listing(data, "jobs", 100)
    if len(rows) != total or more is True:
        raise _Unavailable
    jobs = []
    for row in rows:
        if (not _ident(row.get("id")) or row.get("run_id") != run["id"] or row.get("head_sha") != head
                or row.get("check_run_id") not in (None, row["id"])):
            raise _Unavailable
        jobs.append({"id": row["id"], "name": row.get("name"), "status": row.get("status"),
                     "conclusion": row.get("conclusion"), "steps": _steps(row.get("steps")),
                     "run_id": row["run_id"], "run_attempt": row.get("run_attempt"), "head_sha": head})
    if len({job["id"] for job in jobs}) != len(jobs):
        raise _Unavailable
    return jobs


def _notes(github, repository: str, head: str, job: dict) -> list:
    """The annotations of one job that did not pass: the check run's own count, then its list, which must
    end (no next page) with exactly that many whole notes within :data:`ANNOTATION_PAGES` pages."""
    data, _ = _get(github, f"/repos/{repository}/check-runs/{job['id']}")
    output = data.get("output") if isinstance(data, dict) else None
    count = output.get("annotations_count") if isinstance(output, dict) else None
    if (not isinstance(data, dict) or data.get("id") != job["id"] or data.get("head_sha") != head
            or data.get("name") != job["name"] or not _count(count)):
        raise _Unavailable
    notes = []
    for page in range(1, ANNOTATION_PAGES + 1):
        data, more = _get(github, f"/repos/{repository}/check-runs/{job['id']}/annotations", per_page=100, page=page)
        if not isinstance(data, list) or more is None or (more and not data):
            raise _Unavailable
        for note in data:
            if not isinstance(note, dict) or not all(isinstance(note.get(k), str) for k in ("title", "message", "level")):
                raise _Unavailable
            notes.append({"title": note["title"], "message": note["message"], "level": note["level"]})
        if not more:
            break
    else:
        raise _Unavailable
    if len(notes) != count:
        raise _Unavailable
    return notes


def _job_facts(github, repository: str, head: str, runs: list, red: list) -> tuple:
    """``(jobs, annotations)`` of the one completed run whose latest jobs hold every red required check, and
    the notes of each job there that did not pass. No run, or more than one, holding them is unavailable."""
    candidates = [run for run in runs if run["status"] == "completed"]
    if len(candidates) > MAX_JOB_RUNS:
        raise _Unavailable
    holding = []
    for run in candidates:
        jobs = _jobs_of(github, repository, head, run)
        ids = {job["id"] for job in jobs}
        if all(check["id"] in ids for check in red):
            holding.append(jobs)
    if len(holding) != 1:
        raise _Unavailable
    jobs = holding[0]
    unfinished = [job for job in jobs if job["conclusion"] not in _PASSING]
    if len(unfinished) > MAX_RED_JOBS:
        raise _Unavailable
    return jobs, {job["id"]: _notes(github, repository, head, job) for job in unfinished}


def _pull(github, repository: str, number: int) -> dict:
    data, _ = _get(github, f"/repos/{repository}/pulls/{number}")
    head, base = (data.get(k) if isinstance(data, dict) else None for k in ("head", "base"))
    if (not isinstance(data, dict) or data.get("number") != number or data.get("state") not in ("open", "closed")
            or not isinstance(head, dict) or not _sha(head.get("sha")) or not isinstance(base, dict)
            or not _sha(base.get("sha")) or not _count(data.get("changed_files"))
            or data.get("mergeable") not in (True, False, None)):
        raise _Unavailable
    return {"number": number, "state": data["state"], "head_sha": head["sha"], "base_sha": base["sha"],
            "mergeable": data["mergeable"], "changed_files": data["changed_files"]}


def _same(before: dict, after: dict) -> bool:
    """The same pull request, state, head, base and count of changed files: ``mergeable`` is GitHub's lazy
    value and may settle between two reads."""
    return all(before[key] == after[key] for key in ("number", "state", "head_sha", "base_sha", "changed_files"))


def _files(github, repository: str, number: int, count: int) -> list:
    """The paths the pull request changes, from its files list read to its end: ``filename`` and a rename's
    ``previous_filename``, one row per file, as many rows as the pull request's ``changed_files``."""
    if not 1 <= count <= MAX_FILES:
        raise _Unavailable
    names, paths = [], []
    for page in range(1, FILE_PAGES + 1):
        data, more = _get(github, f"/repos/{repository}/pulls/{number}/files", per_page=100, page=page)
        if not isinstance(data, list) or more is None or (more and not data):
            raise _Unavailable
        for row in data:
            if not isinstance(row, dict) or not isinstance(row.get("filename"), str):
                raise _Unavailable
            names.append(row["filename"])
            paths.append(row["filename"])
            if "previous_filename" in row:
                if not isinstance(row["previous_filename"], str):
                    raise _Unavailable
                paths.append(row["previous_filename"])
        if not more:
            break
    else:
        raise _Unavailable
    if len(names) != count or len(set(names)) != len(names):
        raise _Unavailable
    return list(dict.fromkeys(paths))


def _main(github, repository: str) -> str:
    data, _ = _get(github, f"/repos/{repository}/git/ref/heads/main")
    target = data.get("object") if isinstance(data, dict) else None
    if not isinstance(target, dict) or not _sha(target.get("sha")):
        raise _Unavailable
    return target["sha"]


def _newest(checks: list, names: list) -> dict:
    """Each name's check runs of its newest suite, as the review decides."""
    out = {}
    for name in names:
        rows = [check for check in checks if check["name"] == name]
        top = max((check["suite"] for check in rows), default=None)
        out[name] = [check for check in rows if check["suite"] == top]
    return out


def read_cause(github, repository: str, *, head: str, names: list, number: int, base: Optional[str],
               proven: bool, elapsed: Optional[int], threshold: int) -> Optional[Cause]:
    """The case of a red, missing or doubled required check of ``head`` and its safe ids, or None when the
    reading is stale or the pull request cannot be confirmed open at ``head`` at its end.

    ``base`` is the base the delivery bound ``head`` to and ``proven`` the delivery's own record that it is an
    ancestor of ``head``; ``elapsed`` is the seconds since the head's publication, when known."""
    facts: dict = {"required_checks": list(names), "head": head}
    ids: dict = {}
    before = first_runs = None
    try:
        checks = _checks(github, repository, head, names)
        runs = _runs(github, repository, head)
    except _Unavailable:
        checks = runs = None
    if checks is not None:
        facts.update(checks=checks, checks_total=len(checks), runs=runs, runs_total=len(runs))
        newest = _newest(checks, names)
        ids = {"check_runs": [check["id"] for rows in newest.values() for check in rows],
               "runs": [{"id": run["id"], "attempt": run["run_attempt"]} for run in runs]}
        single = all(len(rows) == 1 and rows[0]["status"] == "completed" for rows in newest.values())
        red = [rows[0] for rows in newest.values() if single and rows[0]["conclusion"] not in _PASSING]
        if red:
            try:
                jobs, notes = _job_facts(github, repository, head, runs, red)
                first_runs = runs
                facts.update(jobs=jobs, jobs_total=len(jobs), annotations=notes)
                ids["jobs"] = [job["id"] for job in jobs if job["conclusion"] not in _PASSING]
            except _Unavailable:
                jobs = None
            if jobs is not None and any(
                    TEST_JOB_STEPS.get(job["name"]) and job["conclusion"] == "failure" for job in jobs):
                try:
                    if base is None or not proven:
                        raise _Unavailable
                    before = _pull(github, repository, number)
                    if before["base_sha"] != base or before["head_sha"] != head or before["state"] != "open":
                        raise _Unavailable
                    facts["touched"] = _files(github, repository, number, before["changed_files"])
                except _Unavailable:
                    facts.pop("touched", None)
        if any(not rows for rows in newest.values()):
            try:
                before = before or _pull(github, repository, number)
                facts.update(pull={"state": before["state"], "head_sha": before["head_sha"],
                                   "mergeable": before["mergeable"], "base_sha": before["base_sha"]},
                             main_sha=_main(github, repository))
                if elapsed is not None:
                    facts.update(elapsed_seconds=elapsed, threshold_seconds=threshold)
            except _Unavailable:
                for key in ("pull", "main_sha", "elapsed_seconds", "threshold_seconds"):
                    facts.pop(key, None)
    if first_runs is not None:
        try:
            if _runs(github, repository, head) != first_runs:
                return None  # a run, or its attempt, changed while its jobs and notes were read
        except _Unavailable:
            for key in ("jobs", "jobs_total", "annotations", "touched"):
                facts.pop(key, None)
    try:
        after = _pull(github, repository, number)
    except _Unavailable:
        return None
    if (after["state"], after["head_sha"]) != ("open", head) or (before is not None and not _same(before, after)):
        return None  # the pull request is not open at the head any more, or moved while its files were read
    case = classify(facts)
    if case is Case.A:
        tests = sorted({test for job in facts["jobs"] if job["id"] in facts["annotations"]
                        and TEST_JOB_STEPS.get(job["name"]) and job["conclusion"] == "failure"
                        for test in _failed_test_ids(facts["annotations"][job["id"]]) or ()})
        ids["tests"] = tests[:MAX_TESTS]
    return Cause(case, ids)
