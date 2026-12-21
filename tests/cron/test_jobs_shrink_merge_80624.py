"""Regression for #80624 — concurrent creates must not be clobbered on save.

``no_agent`` watchdog jobs (and any CLI/tool create while the gateway ticker
or a ``cron remove`` is live) were vanishing from ``jobs.json`` when a writer
persisted a stale/smaller in-memory snapshot. The save path now merges
unexpected on-disk ids back unless the caller passes ``removed_ids``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest


@pytest.fixture
def hermes_env(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "scripts").mkdir()
    (home / "cron").mkdir()
    (home / "scripts" / "watch.sh").write_text("#!/bin/bash\necho alert\n")
    monkeypatch.setenv("HERMES_HOME", str(home))

    import importlib
    import hermes_constants
    import cron.jobs

    importlib.reload(hermes_constants)
    importlib.reload(cron.jobs)
    return home


def test_stale_empty_save_preserves_concurrent_no_agent_create(hermes_env):
    """Gateway-style stale writer with [] must not wipe a concurrent create."""
    from cron.jobs import create_job, load_jobs, save_jobs

    job = create_job(
        prompt=None,
        schedule="every 2m",
        script="watch.sh",
        no_agent=True,
        deliver="local",
        name="watchdog",
        repeat=0,
    )
    assert [j["id"] for j in load_jobs()] == [job["id"]]

    # Simulate a degraded-lock writer that still holds an empty snapshot from
    # before the create (the filed incident: jobs.json rewritten empty).
    save_jobs([])

    remaining = load_jobs()
    assert [j["id"] for j in remaining] == [job["id"]]
    assert remaining[0].get("no_agent") is True
    assert remaining[0].get("script") == "watch.sh"


def test_remove_other_job_preserves_concurrent_create(hermes_env):
    """``cron remove`` of job A must not drop job B created mid-flight."""
    from cron.jobs import create_job, load_jobs, remove_job, save_jobs

    agent = create_job(
        prompt="hello",
        schedule="every 5m",
        name="agent",
        deliver="local",
    )
    # Stale remove payload: only knew about `agent`, never saw the watchdog.
    stale_after_remove = []
    save_jobs(stale_after_remove, removed_ids={agent["id"]})

    watchdog = create_job(
        prompt=None,
        schedule="every 2m",
        script="watch.sh",
        no_agent=True,
        deliver="local",
        name="watchdog",
        repeat=0,
    )
    # A second stale remove of `agent` (already gone) with empty payload —
    # must keep the watchdog that landed on disk in between.
    save_jobs([], removed_ids={agent["id"]})

    ids = {j["id"] for j in load_jobs()}
    assert ids == {watchdog["id"]}


def test_intentional_remove_still_deletes(hermes_env):
    from cron.jobs import create_job, get_job, remove_job

    job = create_job(
        prompt=None,
        schedule="every 2m",
        script="watch.sh",
        no_agent=True,
        deliver="local",
        name="watchdog",
        repeat=0,
    )
    assert remove_job(job["id"]) is True
    assert get_job(job["id"]) is None


def test_replace_flag_allows_wholesale_rewrite(hermes_env):
    from cron.jobs import create_job, load_jobs, save_jobs

    create_job(
        prompt=None,
        schedule="every 2m",
        script="watch.sh",
        no_agent=True,
        deliver="local",
        name="watchdog",
        repeat=0,
    )
    save_jobs([], replace=True)
    assert load_jobs() == []


def test_jobs_json_on_disk_matches_merge(hermes_env):
    from cron.jobs import create_job, save_jobs

    job = create_job(
        prompt=None,
        schedule="every 2m",
        script="watch.sh",
        no_agent=True,
        deliver="local",
        name="watchdog",
        repeat=0,
    )
    save_jobs([])
    payload = json.loads((Path(hermes_env) / "cron" / "jobs.json").read_text())
    assert [j["id"] for j in payload["jobs"]] == [job["id"]]


def test_stamp_fast_path_skips_merge_when_file_unchanged(hermes_env, monkeypatch):
    """Inside a critical section whose load stamp still matches, the save
    must not re-read jobs.json at all (#80703's single-stat fast path)."""
    import cron.jobs as jobs
    from cron.jobs import create_job

    job = create_job(
        prompt=None,
        schedule="every 2m",
        script="watch.sh",
        no_agent=True,
        deliver="local",
        name="watchdog",
        repeat=0,
    )

    peeks = {"count": 0}
    real_peek = jobs._peek_jobs_unlocked

    def _counting_peek():
        peeks["count"] += 1
        return real_peek()

    monkeypatch.setattr(jobs, "_peek_jobs_unlocked", _counting_peek)

    # load -> save inside ONE critical section, no sibling write in between:
    # the stamp matches, so the merge (and its peek) must be skipped.
    with jobs._jobs_lock():
        current = jobs.load_jobs()
        jobs._save_jobs_unlocked(current)
    assert peeks["count"] == 0, "healthy same-section save should not re-parse"

    # A sibling write invalidates the stamp -> the merge runs again.
    with jobs._jobs_lock():
        current = jobs.load_jobs()
        (jobs._current_cron_store().jobs_file).write_text(
            json.dumps({"jobs": [dict(job), {"id": "bbbbbbbbbbbb", "name": "b"}]}),
            encoding="utf-8",
        )
        jobs._save_jobs_unlocked(current)
    assert peeks["count"] > 0, "changed stamp must re-trigger the merge"
    ids = {j["id"] for j in jobs.load_jobs()}
    assert ids == {job["id"], "bbbbbbbbbbbb"}


def test_merge_does_not_mutate_caller_list(hermes_env):
    """The shrink-merge returns a new list; the caller's payload object must
    not grow as a side effect of save_jobs()."""
    from cron.jobs import create_job, save_jobs

    job = create_job(
        prompt=None,
        schedule="every 2m",
        script="watch.sh",
        no_agent=True,
        deliver="local",
        name="watchdog",
        repeat=0,
    )
    my_payload = []  # stale snapshot from before the create
    save_jobs(my_payload)
    assert my_payload == [], "caller's list was mutated in place by the merge"


def test_corrupt_disk_file_does_not_break_save(hermes_env):
    """A corrupt jobs.json under a save must not recurse or crash: the
    non-repairing peek returns None and the save overwrites cleanly."""
    import cron.jobs as jobs
    from cron.jobs import load_jobs, save_jobs

    jobs.ensure_dirs()
    jobs_file = jobs._current_cron_store().jobs_file
    jobs_file.write_text('{"jobs": [{"id": "ccc', encoding="utf-8")
    save_jobs([{"id": "aaaaaaaaaaaa", "name": "a"}])
    assert [j["id"] for j in load_jobs()] == ["aaaaaaaaaaaa"]


def test_nested_create_survives_outer_stale_save(hermes_env):
    """A save inside a critical section invalidates the section's stamp, so
    an outer caller's later save with a pre-create payload must re-merge and
    keep the nested create (stamp refresh here would deterministically
    clobber it)."""
    import cron.jobs as jobs
    from cron.jobs import create_job, load_jobs, save_jobs

    seed = {"id": "aaaaaaaaaaaa", "name": "a"}
    save_jobs([seed], replace=True)

    with jobs._jobs_lock():
        stale = jobs.load_jobs()  # records the stamp
        created = create_job(
            prompt="x", schedule="every 5m", name="nested", deliver="local"
        )
        jobs._save_jobs_unlocked(stale)  # outer save with pre-create payload

    ids = {j["id"] for j in load_jobs()}
    assert created["id"] in ids, "nested create was clobbered by outer stale save"
    assert seed["id"] in ids


# The owner's report-approval receipts (facts m2-r20, point 14) ride every
# save beside the jobs: stale, nested, wholesale and failed writes keep them.

_KEY = "approval-" + "d" * 32


def _approved(prompt="Report"):
    from datetime import timedelta

    from cron import report_approval
    from cron.jobs import _hermes_now, create_job

    grant = report_approval.grant_owner_approval(
        actor="default", profile="default", provider="basic", user_id="owner",
        namespace="default", project_id="p_alpha", slug="alpha-garden",
        project_created_at=1_700_000_000, lifecycle_revision=0, recheck=lambda saved_at: None,
    )
    run_at = (_hermes_now() + timedelta(days=1)).replace(microsecond=0).isoformat()
    return create_job(prompt=prompt, schedule=run_at, project="alpha-garden",
                      idempotency_key=_KEY, owner_approval=grant)


def _disk(hermes_env) -> dict:
    return json.loads((Path(hermes_env) / "cron" / "jobs.json").read_text(encoding="utf-8"))


def test_stale_and_nested_saves_keep_the_receipt(hermes_env):
    import cron.jobs as jobs
    from cron.jobs import save_jobs

    seed = {"id": "aaaaaaaaaaaa", "name": "a"}
    save_jobs([seed], replace=True)
    with jobs._jobs_lock():
        stale = jobs.load_jobs()
        approved = _approved()
        jobs._save_jobs_unlocked(stale)  # outer save with the pre-create payload
    entry = _disk(hermes_env)["report_approvals"][approved["id"]]
    save_jobs([])  # a stale empty writer
    payload = _disk(hermes_env)
    assert {j["id"] for j in payload["jobs"]} == {seed["id"], approved["id"]}
    assert payload["report_approvals"] == {approved["id"]: entry} and entry["superseded"] is False


def test_wholesale_rewrite_keeps_kept_jobs_receipts_and_drops_orphans(hermes_env):
    from cron.jobs import load_jobs, save_jobs

    approved = _approved()
    row = next(j for j in load_jobs() if j["id"] == approved["id"])
    entry = _disk(hermes_env)["report_approvals"][approved["id"]]
    save_jobs([row, {"id": "bbbbbbbbbbbb", "name": "b"}], replace=True)
    assert _disk(hermes_env)["report_approvals"] == {approved["id"]: entry}
    save_jobs([{"id": "bbbbbbbbbbbb", "name": "b"}], replace=True)
    assert _disk(hermes_env)["report_approvals"] == {}


def test_fast_path_keeps_the_receipt_without_another_read(hermes_env, monkeypatch):
    import cron.jobs as jobs

    approved = _approved()
    entry = _disk(hermes_env)["report_approvals"][approved["id"]]
    reads = []
    real_parse, real_peek = jobs._parse_jobs_file, jobs._peek_jobs_unlocked
    with jobs._jobs_lock():
        current = jobs.load_jobs()
        monkeypatch.setattr(jobs, "_parse_jobs_file", lambda *a, **k: (reads.append(1), real_parse(*a, **k))[1])
        monkeypatch.setattr(jobs, "_peek_jobs_unlocked", lambda: (reads.append(2), real_peek())[1])
        jobs._save_jobs_unlocked(current)
    assert reads == [], "an unchanged store needs no second read"
    assert _disk(hermes_env)["report_approvals"] == {approved["id"]: entry}


def test_unreadable_store_holding_receipts_is_never_written_over(hermes_env):
    import cron.jobs as jobs
    from cron.jobs import save_jobs

    _approved()
    jobs_file = jobs._current_cron_store().jobs_file
    torn = jobs_file.read_bytes()[:-40]  # a torn copy that still names the map
    jobs_file.write_bytes(torn)
    with pytest.raises(jobs._SaveDeferred):
        save_jobs([{"id": "aaaaaaaaaaaa", "name": "a"}])
    assert jobs_file.read_bytes() == torn
    jobs_file.write_bytes(b'{"jobs": [{"id": "ccc')  # no map named: the old repair still writes
    save_jobs([{"id": "aaaaaaaaaaaa", "name": "a"}])
    assert "report_approvals" not in _disk(hermes_env)


def test_failed_write_after_open_leaves_store_and_receipt(hermes_env, monkeypatch):
    import cron.jobs as jobs
    from cron.jobs import update_job

    approved = _approved()
    jobs_file = jobs._current_cron_store().jobs_file
    before = jobs_file.read_bytes()

    def full_disk(fd):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(jobs.os, "fsync", full_disk)
    with pytest.raises(OSError):
        update_job(approved["id"], {"prompt": "Changed"})
    monkeypatch.undo()
    assert jobs_file.read_bytes() == before
    assert not list(jobs_file.parent.glob(".jobs_*.tmp"))


def test_sibling_write_during_staging_restages_with_its_receipt(hermes_env, monkeypatch):
    """A degraded writer whose disk changed after its map read restages, so a
    receipt a sibling saved meanwhile survives."""
    import cron.jobs as jobs
    from cron.jobs import save_jobs

    seed = {"id": "aaaaaaaaaaaa", "name": "a"}
    save_jobs([seed], replace=True)
    sibling = {}
    real_fsync = jobs.os.fsync

    def sibling_lands(fd):
        real_fsync(fd)
        if not sibling:
            monkeypatch.setattr(jobs.os, "fsync", real_fsync)
            sibling["job"] = _approved()

    with jobs._jobs_lock():
        stale = jobs.load_jobs()
        monkeypatch.setattr(jobs.os, "fsync", sibling_lands)
        jobs._save_jobs_unlocked(stale)
    payload = _disk(hermes_env)
    assert {j["id"] for j in payload["jobs"]} == {seed["id"], sibling["job"]["id"]}
    assert set(payload["report_approvals"]) == {sibling["job"]["id"]}
