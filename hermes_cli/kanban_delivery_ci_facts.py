"""The fact reader of the outside-cause classifier.

It reads, through the read_checks transport and its opt-in classification projection, only the facts
:mod:`hermes_cli.kanban_delivery_ci_cause` needs, validates each one before the classifier sees it, and
returns the classifier's case with the safe ids that let a later reader verify it. Every read is a bounded
GET named in the owner's facts; none writes, none leaves the bound repository, and nothing is read that no
case needs: a required check that is red is bound to its job and annotations, and the files of the pull
request are read only when a failed test slice could make case A.

A read that fails (an error status, a transport error, a missing or invalid field, a list that is short,
long, repeated, ended early or in conflict with its count, a count that differs between two reads) leaves
the facts that depend on it out, so the classifier gives F. Nothing is returned for a confirmed change:
a workflow run whose attempt moved, a pull request that is no longer open at the head, or whose number,
head or base changed; nor while a workflow is active beside a cancellation, whose wait stands (decided from
exactly validated runs, jobs and joins before any annotation is read). Two workflow lists that differ in a
status, a conclusion or the runs they hold, the attempts as they were, are a conflict of the evidence, not a
change: the job facts are left out. Every F or class is written only
if the last two reads, the workflow list again after any job work and then the pull request, still confirm
the pull request open at the head; a final base that is missing or invalid is F, a different valid one is a
change. Nothing here reads the database, the clock or the configuration.
"""

from __future__ import annotations

import re
from typing import NamedTuple, Optional

from hermes_cli.kanban_delivery_ci_cause import Case, _failed_test_ids, _known, _pair_ok, classify
from hermes_cli.kanban_delivery_fences import _PASSING, TEST_JOB_STEPS

RUN_PAGES = 10  # GitHub lists at most 1,000 workflow runs for one head_sha query: up to 10 pages of 100
ANNOTATION_PAGES = 10
FILE_PAGES = 30  # GitHub lists at most 3,000 files of a pull request
MAX_FILES = 3000
MAX_TESTS = 200  # the failed test ids a record may hold
PAGE_ROWS = 100  # every list is read with per_page=100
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


def _more(rows: int, seen: int, total: int, more, *, signal: bool) -> bool:
    """Whether a page after this one is read: a page holds at most 100 rows and a list never more than its count,
    the next-page flag names no page after the last counted row and does not end the list before it. With
    ``signal`` the flag must be known (the list's end is shown by it alone); without, an unknown flag leaves the
    count to decide."""
    if rows > PAGE_ROWS or seen > total:
        raise _Unavailable
    if seen == total:
        if more is True or (signal and more is None):
            raise _Unavailable
        return False
    if more is False or (signal and more is None) or not rows:
        raise _Unavailable
    return True


def _checks(github, repository: str, head: str, names: list) -> tuple:
    """``(checks, named)``: each required name's check runs on the head, one whole page of up to 100 rows by
    ``filter=latest`` and the exact name that no next page follows, each row of the head and the name, with
    distinct positive ids and a valid suite; and, by check id, the name and the output's annotations count the
    page supplies (None when it supplies no valid count)."""
    found, named = [], {}
    for name in names:
        data, more = _get(github, f"/repos/{repository}/commits/{head}/check-runs",
                          filter="latest", check_name=name, per_page=PAGE_ROWS)
        rows, total = _listing(data, "check_runs", PAGE_ROWS)
        if len(rows) != total or more is True:
            raise _Unavailable
        for row in rows:
            suite = row.get("check_suite")
            if (not _ident(row.get("id")) or row.get("head_sha") != head or row.get("name") != name
                    or not isinstance(suite, dict) or not _ident(suite.get("id"))):
                raise _Unavailable
            found.append({"id": row["id"], "name": name, "status": row.get("status"),
                          "conclusion": row.get("conclusion"), "suite": suite["id"]})
            output = row.get("output")
            counted = output.get("annotations_count") if isinstance(output, dict) else None
            named[row["id"]] = (name, counted if _count(counted) else None)
    if len({check["id"] for check in found}) != len(found):
        raise _Unavailable
    return found, named


def _runs(github, repository: str, head: str) -> list:
    """The workflow runs of the head, page by page of up to 100 within :data:`RUN_PAGES`, each page of the
    same total and the distinct ids exactly that many, the code host's page flag agreeing with the count; each
    run with the exact status and conclusion pair the classifier accepts, so an active run is never taken
    from a status that is only not ``completed``."""
    runs, seen, total = [], set(), None
    for page in range(1, RUN_PAGES + 1):
        data, more = _get(github, f"/repos/{repository}/actions/runs", head_sha=head, per_page=PAGE_ROWS, page=page)
        rows, count = _listing(data, "workflow_runs", 10**9)
        if total is not None and count != total:
            raise _Unavailable
        total = count
        for row in rows:
            run = {"id": row.get("id"), "head_sha": head, "status": row.get("status"),
                   "run_attempt": row.get("run_attempt")}
            if "conclusion" in row:  # the projection leaves out one it cannot pass on whole: no explicit null
                run["conclusion"] = row["conclusion"]
            if (not _ident(run["id"]) or run["id"] in seen or row.get("head_sha") != head
                    or not _ident(run["run_attempt"]) or not _pair_ok(run)):
                raise _Unavailable
            seen.add(run["id"])
            runs.append(run)
        if not _more(len(rows), len(seen), total, more, signal=False):
            return runs
    raise _Unavailable  # not read whole within the bound


def _steps(steps) -> list:
    """The ordered steps of one job: each numbered in order, its status exactly ``completed`` and its
    conclusion a string; any other pair is unavailable, never reduced to its conclusion."""
    if not isinstance(steps, list):
        raise _Unavailable
    out, last = [], 0
    for step in steps:
        if (not isinstance(step, dict) or not _ident(step.get("number")) or step["number"] <= last
                or step.get("status") != "completed" or not isinstance(step.get("conclusion"), str)):
            raise _Unavailable
        last = step["number"]
        out.append({"name": step.get("name"), "status": "completed", "conclusion": step["conclusion"]})
    return out


def _join(job: dict) -> int:
    """The check run id of a job: its check run url's id, else its own id (the match main makes)."""
    return job["id"] if job["check_run_id"] is None else job["check_run_id"]


def _jobs_of(github, repository: str, head: str, run: dict) -> list:
    """The latest jobs of one run: one page of up to 100, whole, each job of the run and the head, completed
    with a recognized conclusion, its ordered steps, its check run url (when it has one) naming a check run
    id, and its attempt (when it supplies one) the run's."""
    data, more = _get(github, f"/repos/{repository}/actions/runs/{run['id']}/jobs", filter="latest",
                      per_page=PAGE_ROWS)
    rows, total = _listing(data, "jobs", PAGE_ROWS)
    if len(rows) != total or more is True:
        raise _Unavailable
    jobs = []
    for row in rows:
        check, attempt = row.get("check_run_id"), row.get("run_attempt")
        if (not _ident(row.get("id")) or row.get("run_id") != run["id"] or row.get("head_sha") != head
                or row.get("status") != "completed" or not _known(row.get("conclusion"))
                or (check is not None and not _ident(check))
                or (attempt is not None and (not _ident(attempt) or attempt != run["run_attempt"]))):
            raise _Unavailable
        jobs.append({"id": row["id"], "check_run_id": check, "name": row.get("name"), "status": row.get("status"),
                     "conclusion": row.get("conclusion"), "steps": _steps(row.get("steps")),
                     "run_id": row["run_id"], "run_attempt": attempt, "head_sha": head})
    if len({job["id"] for job in jobs}) != len(jobs) or len({_join(job) for job in jobs}) != len(jobs):
        raise _Unavailable
    return jobs


def _notes(github, repository: str, head: str, job: dict, named: dict) -> list:
    """The annotations of one job that did not pass: the check run's own count, from the named check page when
    it supplied one for this check and name, else from the check run itself; then its list, which must end
    (the page flag) with exactly that many notes within :data:`ANNOTATION_PAGES` pages of up to 100. A note
    keeps its message only when it is a failed test's, the one message a case reads."""
    check = _join(job)
    title, count = named.get(check, (None, None))
    if count is None or title != job["name"]:
        data, _ = _get(github, f"/repos/{repository}/check-runs/{check}")
        output = data.get("output") if isinstance(data, dict) else None
        count = output.get("annotations_count") if isinstance(output, dict) else None
        if (not isinstance(data, dict) or data.get("id") != check or data.get("head_sha") != head
                or data.get("name") not in (None, job["name"]) or not _count(count)):
            raise _Unavailable  # a name that is absent is no conflict: the job and the named check were joined already
    notes = []
    for page in range(1, ANNOTATION_PAGES + 1):
        data, more = _get(github, f"/repos/{repository}/check-runs/{check}/annotations",
                          per_page=PAGE_ROWS, page=page)
        if not isinstance(data, list):
            raise _Unavailable
        for note in data:
            if not isinstance(note, dict) or not all(isinstance(note.get(k), str) for k in ("title", "level")):
                raise _Unavailable
            kept = {"title": note["title"], "level": note["level"]}
            if note["title"] == "Failed test":
                if not isinstance(note.get("message"), str):
                    raise _Unavailable
                kept["message"] = note["message"]
            notes.append(kept)
        if not _more(len(data), len(notes), count, more, signal=True):
            return notes
    raise _Unavailable


def _job_lists(github, repository: str, head: str, runs: list, required: list) -> list:
    """The latest jobs of the one completed run whose jobs hold every red required check, each joined to a job
    of its exact name and conclusion (as the classifier joins every required check). A red check held by no
    run, by two, or the red checks split over runs, is unavailable, so is a broken join, and so is one Actions
    job id listed by two runs or one check run claimed by jobs of two lists, whoever the job is: every completed
    run's jobs are read. No annotation is read here: the wait beside a cancelled job is decided from these
    jobs alone, which a join that does not hold cannot prove."""
    wanted = {check["id"] for check in required if check["conclusion"] not in _PASSING}
    holding, listed, claimed = [], set(), set()
    for run in runs:
        if run["status"] == "completed":
            jobs = _jobs_of(github, repository, head, run)
            mine = {job["id"] for job in jobs}
            if listed & mine:
                raise _Unavailable  # the listings conflict on this job's identity and run
            listed |= mine
            joined = {_join(job) for job in jobs}
            if claimed & joined:
                raise _Unavailable  # the source of that check run's annotations is ambiguous
            claimed |= joined
            if wanted & joined:
                holding.append((jobs, wanted - joined))
    if len(holding) != 1 or holding[0][1]:
        raise _Unavailable
    jobs = holding[0][0]
    by_join = {_join(job): job for job in jobs}
    for check in required:
        job = by_join.get(check["id"])
        if job is None:
            if check["conclusion"] not in _PASSING:
                raise _Unavailable
        elif job["name"] != check["name"] or job["conclusion"] != check["conclusion"]:
            raise _Unavailable
    return jobs


def _job_notes(github, repository: str, head: str, jobs: list, named: dict) -> dict:
    """The notes of each job that did not pass."""
    return {job["id"]: _notes(github, repository, head, job, named) for job in jobs if job["conclusion"] not in _PASSING}


def _pull(github, repository: str, number: int) -> dict:
    """The pull request's identity (number, state, head) or unavailable; its ``base_sha``, ``changed_files``
    and ``mergeable`` as the facts that only some cases need: None when invalid, so that an open pull request
    at the head whose base evidence is unavailable is still known to be open."""
    data, _ = _get(github, f"/repos/{repository}/pulls/{number}")
    head, base = (data.get(k) if isinstance(data, dict) else None for k in ("head", "base"))
    if (not isinstance(data, dict) or data.get("number") != number or data.get("state") not in ("open", "closed")
            or not isinstance(head, dict) or not _sha(head.get("sha"))):
        raise _Unavailable
    base_sha = base.get("sha") if isinstance(base, dict) else None
    mergeable, changed = data.get("mergeable"), data.get("changed_files")
    return {"number": number, "state": data["state"], "head_sha": head["sha"],
            "base_sha": base_sha if _sha(base_sha) else None,
            "mergeable": mergeable if isinstance(mergeable, bool) else None,
            "changed_files": changed if _count(changed) else None}


_DEPENDING_ON_THE_PULL = ("pull", "main_sha", "elapsed_seconds", "threshold_seconds")


def _files(github, repository: str, number: int, count: int) -> list:
    """The paths the pull request changes, from its files list read to its end: ``filename`` and a rename's
    ``previous_filename``, one row per file, as many rows as the pull request's ``changed_files``."""
    if not 1 <= count <= MAX_FILES:
        raise _Unavailable
    names, paths = [], []
    for page in range(1, FILE_PAGES + 1):
        data, more = _get(github, f"/repos/{repository}/pulls/{number}/files", per_page=PAGE_ROWS, page=page)
        if not isinstance(data, list):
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
        if not _more(len(data), len(names), count, more, signal=True):
            break
    else:
        raise _Unavailable
    if len(set(names)) != len(names):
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


def _decided(newest: dict) -> dict:
    """Each name's newest check runs as ``(id, suite, status, conclusion)``, in the order of their ids."""
    return {name: sorted((c["id"], c["suite"], c["status"], c["conclusion"]) for c in rows)
            for name, rows in newest.items()}


def _by_id(runs: list) -> dict:
    return {run["id"]: run for run in runs}


def read_cause(github, repository: str, *, head: str, names: list, number: int, base: Optional[str],
               proven: bool, elapsed: Optional[int], threshold: int, selected: Optional[dict] = None,
               observed_bases: tuple = ()) -> Optional[Cause]:
    """The case of a red, missing or doubled required check of ``head`` and its safe ids, or None when the
    reading is stale, the pull request cannot be confirmed open at ``head`` on the base the delivery's own
    pull request reads showed, or a workflow is active beside a cancellation (the existing wait).

    ``base`` is the base the delivery bound ``head`` to and ``proven`` the delivery's own record that it is an
    ancestor of ``head``; ``elapsed`` is the seconds since the head's publication, when known. ``selected``
    is each required name's check runs the delivery's decision read chose (:func:`_decided`), and
    ``observed_bases`` the bases its pull request reads showed: the evidence read here must agree with them."""
    facts: dict = {"required_checks": list(names), "head": head}
    ids: dict = {}
    before = first_runs = None
    cancelled = False
    try:
        checks, named = _checks(github, repository, head, names)
        runs = _runs(github, repository, head)
        if selected is not None and _decided(_newest(checks, names)) != selected:
            raise _Unavailable  # not the check runs the decision was made on
    except _Unavailable:
        checks = runs = None
    if checks is not None:
        facts.update(checks=checks, checks_total=len(checks), runs=runs, runs_total=len(runs))
        newest = _newest(checks, names)
        ids = {"check_runs": [check["id"] for rows in newest.values() for check in rows],
               "runs": [{"id": run["id"], "attempt": run["run_attempt"]} for run in runs]}
        single = all(len(rows) == 1 and rows[0]["status"] == "completed" for rows in newest.values())
        red = [rows[0] for rows in newest.values() if single and rows[0]["conclusion"] not in _PASSING]
        active = any(run["status"] != "completed" for run in runs)
        cancelled = any(check["conclusion"] == "cancelled" for check in red)
        if active and cancelled:
            return None  # a workflow of the head is active: the existing wait stands
        if red:
            first_runs = runs  # whatever the jobs and notes give, the workflow list is read again after them
            try:
                jobs = _job_lists(github, repository, head, runs, [rows[0] for rows in newest.values()])
            except _Unavailable:
                jobs = None
            if jobs is not None and any(job["conclusion"] == "cancelled" for job in jobs):
                cancelled = True
                if active:
                    return None  # a workflow is active beside a completed cancelled job: the wait stands
            notes = None
            if jobs is not None:
                try:
                    notes = _job_notes(github, repository, head, jobs, named)
                except _Unavailable:
                    jobs = None
            if jobs is not None:
                facts.update(jobs=jobs, jobs_total=len(jobs), annotations=notes)
                ids["jobs"] = [job["id"] for job in jobs if job["conclusion"] not in _PASSING]
            if jobs is not None and any(
                    TEST_JOB_STEPS.get(job["name"]) and job["conclusion"] == "failure" for job in jobs):
                try:
                    if base is None or not proven:
                        raise _Unavailable
                    before = _pull(github, repository, number)
                    if (before["base_sha"] != base or before["head_sha"] != head or before["state"] != "open"
                            or before["changed_files"] is None):
                        raise _Unavailable
                    facts["touched"] = _files(github, repository, number, before["changed_files"])
                except _Unavailable:
                    facts.pop("touched", None)
        if any(not rows for rows in newest.values()):
            try:
                before = before or _pull(github, repository, number)
                if before["base_sha"] is None:
                    raise _Unavailable
                facts.update(pull={"state": before["state"], "head_sha": before["head_sha"],
                                   "mergeable": before["mergeable"], "base_sha": before["base_sha"]},
                             main_sha=_main(github, repository))
                if elapsed is not None:
                    facts.update(elapsed_seconds=elapsed, threshold_seconds=threshold)
            except _Unavailable:
                for key in _DEPENDING_ON_THE_PULL:
                    facts.pop(key, None)
    if first_runs is not None:
        try:
            again = _runs(github, repository, head)
        except _Unavailable:
            again = None
        agreed = again is not None
        if agreed:
            now, then = _by_id(again), _by_id(first_runs)
            if any(ident in now and now[ident]["run_attempt"] != run["run_attempt"] for ident, run in then.items()):
                return None  # a run's attempt moved while its jobs and notes were read: a confirmed change
            if cancelled and any(run["status"] != "completed" for run in again):
                return None  # a workflow is active beside the cancellation: the existing wait stands
            agreed = now == then  # a status, conclusion or run that differs is a conflict of the lists, not a change
        if not agreed:
            for key in ("jobs", "jobs_total", "annotations", "touched"):
                facts.pop(key, None)
            ids.pop("jobs", None)
    try:
        after = _pull(github, repository, number)
    except _Unavailable:
        return None
    if (after["state"], after["head_sha"]) != ("open", head):
        return None  # the pull request is not open at the head any more
    if before is not None and (before["state"], before["head_sha"]) != (after["state"], after["head_sha"]):
        return None
    if after["base_sha"] is None:
        return Cause(Case.F, ids)  # open at the head, its base evidence unavailable: no class can be verified
    if (any(seen != after["base_sha"] for seen in observed_bases)
            or (before is not None and before["base_sha"] not in (None, after["base_sha"]))):
        return None  # the base moved while the pull request was read
    if before is not None and None not in (before["changed_files"], after["changed_files"]) \
            and before["changed_files"] != after["changed_files"]:
        for key in ("touched", *_DEPENDING_ON_THE_PULL):
            facts.pop(key, None)  # the two reads disagree on the count: a conflict of the evidence, not a change
    if after["changed_files"] is None:
        facts.pop("touched", None)
    if "pull" in facts:
        if len({read["mergeable"] for read in (before, after) if isinstance(read["mergeable"], bool)}) > 1:
            for key in _DEPENDING_ON_THE_PULL:
                facts.pop(key, None)  # the last read of the pull request contradicts an earlier one
        else:
            facts["pull"] = {"state": after["state"], "head_sha": after["head_sha"],
                             "mergeable": after["mergeable"], "base_sha": after["base_sha"]}
    case = classify(facts)
    if case is Case.A:
        tests = sorted({test for job in facts["jobs"] if job["id"] in facts["annotations"]
                        and TEST_JOB_STEPS.get(job["name"]) and job["conclusion"] == "failure"
                        for test in _failed_test_ids(facts["annotations"][job["id"]]) or ()})
        ids["tests"] = tests[:MAX_TESTS]
    return Cause(case, ids)
