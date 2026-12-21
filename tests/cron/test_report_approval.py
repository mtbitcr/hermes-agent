"""The owner's approval of one dated Project report (facts m2-r20, producer A).

Points 9 to 17 of the owner's facts: the private receipt beside the jobs in
each profile's ``cron/jobs.json``, its two digests, the store's protection of
the receipt and the date, the permanent ``superseded`` mark, and the bounded
read-only lookup for card 2. The three named tests (points 21 to 23) drive the
real served routes, the real basic provider, the real store and the real M4
binding; the rest pin the private format directly. Expected values are
recomputed here from the file on disk, never through the code under test.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from cron import jobs as cron_jobs
from cron import report_approval as ra


def _canon(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha(value) -> str:
    return hashlib.sha256(_canon(value).encode("utf-8")).hexdigest()


_DEF_FIELDS = (
    "id", "created_at", "project", "name", "prompt", "schedule", "deliver", "origin",
    "skills", "skill", "model", "provider", "model_snapshot", "provider_snapshot",
    "base_url", "script", "no_agent", "monitor_script", "monitor_url", "context_from",
    "enabled_toolsets", "max_turns", "workdir", "attach_to_session",
)
_RECEIPT_FIELDS = {
    "schema_version", "job_id", "namespace", "actor", "profile", "approver_ref",
    "project_id", "slug", "project_created_at", "saved_at", "run_at", "step",
    "required", "definition_sha256",
}


def _independent_definition(row: dict) -> dict:
    out = {k: row[k] for k in _DEF_FIELDS if k in row}
    if "repeat" in row:
        out["repeat"] = {"times": row["repeat"]["times"]} if "times" in row["repeat"] else {}
    return out


def _row(**extra) -> dict:
    row = {
        "id": "abc123def456", "created_at": "2026-12-21T10:00:00+00:00",
        "project": "alpha-garden", "name": "dated report", "prompt": "Write it — ünïcode",
        "schedule": {"kind": "once", "run_at": "2026-12-22T09:00:00+00:00", "display": "once"},
        "repeat": {"times": 1, "completed": 0}, "deliver": "local", "origin": None,
        "skills": [], "skill": None, "model": None, "provider": None, "model_snapshot": None,
        "provider_snapshot": None, "base_url": None, "script": None, "no_agent": False,
        "monitor_script": None, "monitor_url": None, "context_from": None,
        "enabled_toolsets": ["project_steward"], "max_turns": None, "workdir": None,
        "state": "scheduled", "next_run_at": "2026-12-22T09:00:00+00:00", "last_run_at": None,
        "enabled": True, "scheduled_run_at": "2026-12-22T09:00:00+00:00",
    }
    row.update(extra)
    return row


# --------------------------------------------------------------------------
# Point 12: the two canonical digests.
# --------------------------------------------------------------------------


def test_definition_digest_matches_independent_canonical_hash():
    row = _row()
    assert ra.definition_digest(row) == _sha(_independent_definition(row))
    # Bookkeeping, pause state and the internal schedule stamp are excluded.
    moved = _row(state="paused", enabled=False, last_run_at="x", next_run_at=None,
                 scheduled_run_at=None, repeat={"times": 1, "completed": 1},
                 schedule_display="other", last_status="ok", failure_streak=3)
    assert ra.definition_digest(moved) == ra.definition_digest(row)


def test_definition_digest_keeps_absent_fields_absent():
    row = _row()
    assert "attach_to_session" not in ra.definition_object(row)
    row["attach_to_session"] = False
    assert ra.definition_object(row)["attach_to_session"] is False
    assert ra.definition_digest(row) != ra.definition_digest(_row())


@pytest.mark.parametrize("field,value", [
    ("project", "bravo-ledger"), ("prompt", "other"), ("schedule", {"kind": "once", "run_at": "x"}),
    ("deliver", "telegram"), ("skills", ["s"]), ("skill", "s"), ("created_at", "2026-12-21T10:00:01+00:00"),
    ("repeat", {"times": 2, "completed": 0}), ("origin", {"chat": "1"}), ("workdir", "/tmp"),
])
def test_every_definition_field_changes_the_digest(field, value):
    assert ra.definition_digest(_row(**{field: value})) != ra.definition_digest(_row())


@pytest.mark.parametrize("bad", [
    {"repeat": [1]}, {"repeat": "1"}, {"schedule": "every 5m"}, {"schedule": None},
    {"max_turns": float("nan")}, {"max_turns": float("inf")}, {"origin": {1: "x"}},
    {"origin": {"a": object()}}, {"repeat": {"times": float("-inf")}},
])
def test_definition_digest_rejects_ambiguous_shapes(bad):
    with pytest.raises(ValueError):
        ra.definition_digest(_row(**bad))


def test_approver_ref_hashes_the_ordered_pair():
    assert ra.approver_ref("basic", "öwner") == _sha(["basic", "öwner"])
    assert ra.approver_ref("basic", "a") != ra.approver_ref("a", "basic")
    for provider, user in (("", "x"), ("basic", ""), ("basic", "a\x00b"), (None, "x"), ("basic", 7)):
        with pytest.raises(ValueError):
            ra.approver_ref(provider, user)


def test_canonical_json_rejects_nonfinite_and_duplicate_keys():
    with pytest.raises(ValueError):
        ra.canonical_json({"a": math.nan})
    with pytest.raises(ValueError):
        ra.strict_loads('{"a": 1, "a": 2}')
    with pytest.raises(ValueError):
        ra.strict_loads('{"a": NaN}')
    assert ra.strict_loads('{"a": "\\u00e4"}') == {"a": "ä"}


# --------------------------------------------------------------------------
# Points 11 and 14: the private grant and the map merge.
# --------------------------------------------------------------------------


def _grant(**overrides):
    values = dict(
        actor="default", profile="default", provider="basic", user_id="owner",
        namespace="default", project_id="p_alpha", slug="alpha-garden",
        project_created_at=1_700_000_000, lifecycle_revision=1, recheck=lambda saved_at: None,
    )
    values.update(overrides)
    return ra.grant_owner_approval(**values)


def test_grant_cannot_be_forged_or_passed_as_data():
    with pytest.raises(TypeError):
        ra.OwnerApproval()  # no private token
    for forged in ({"actor": "default"}, "approve", True, object()):
        with pytest.raises(ValueError):
            ra.require_grant(forged)
    assert ra.require_grant(_grant()).slug == "alpha-garden"


@pytest.mark.parametrize("field,value", [
    ("actor", ""), ("profile", None), ("namespace", "a\x00"), ("project_id", 5),
    ("slug", ""), ("project_created_at", True), ("project_created_at", 0),
    ("project_created_at", -5), ("project_created_at", 1.5), ("lifecycle_revision", -1),
    ("lifecycle_revision", True), ("recheck", None),
])
def test_grant_rejects_bad_values(field, value):
    with pytest.raises(ValueError):
        _grant(**{field: value})


def test_new_entry_has_exactly_the_receipt_fields():
    row = _row()
    entry = ra.new_entry(_grant(), row)
    assert set(entry) == {"receipt", "superseded"} and entry["superseded"] is False
    receipt = entry["receipt"]
    assert set(receipt) == _RECEIPT_FIELDS
    assert receipt["schema_version"] == 1 and receipt["required"] is True
    assert receipt["step"] == "project_steward_snapshot"
    assert receipt["saved_at"] == row["created_at"]
    assert receipt["run_at"] == row["schedule"]["run_at"]
    assert receipt["definition_sha256"] == _sha(_independent_definition(row))
    assert receipt["approver_ref"] == _sha(["basic", "owner"])
    text = json.dumps(entry, ensure_ascii=False)
    for private in ("Write it", "owner\"", "dated report"):
        assert private not in text


def test_merge_preserves_supersedes_and_drops_orphans():
    row = _row()
    entry = ra.new_entry(_grant(), row)
    other = _row(id="fff000fff000")
    disk = {row["id"]: entry, "orphan000000": copy.deepcopy(entry), other["id"]: {"junk": 1}}
    merged = ra.merged_map(disk, [row, other], removed_ids=set(), new_entries=None)
    assert merged == {row["id"]: entry, other["id"]: {"junk": 1}}  # orphan gone, junk kept verbatim
    edited = dict(row, prompt="changed")
    merged = ra.merged_map(merged, [edited, other], removed_ids=set(), new_entries=None)
    assert merged[row["id"]] == {"receipt": entry["receipt"], "superseded": True}
    # Restoring the old definition cannot revive the receipt.
    merged = ra.merged_map(merged, [row, other], removed_ids=set(), new_entries=None)
    assert merged[row["id"]]["superseded"] is True
    assert ra.merged_map(merged, [row], removed_ids={row["id"]}, new_entries=None) == {}


def test_merge_never_replaces_a_receipt_and_absent_stays_absent():
    row = _row()
    entry = ra.new_entry(_grant(), row)
    assert ra.merged_map(ra.ABSENT, [row], removed_ids=set(), new_entries=None) is ra.ABSENT
    with pytest.raises(ValueError):
        ra.merged_map({row["id"]: entry}, [row], removed_ids=set(), new_entries={row["id"]: entry})
    with pytest.raises(ValueError):  # a new entry needs its job in the same write
        ra.merged_map(ra.ABSENT, [], removed_ids=set(), new_entries={row["id"]: entry})
    with pytest.raises(ValueError):  # a malformed map cannot take a new receipt
        ra.merged_map(["junk"], [row], removed_ids=set(), new_entries={row["id"]: entry})
    assert ra.merged_map(["junk"], [row], removed_ids=set(), new_entries=None) == ["junk"]


# --------------------------------------------------------------------------
# Point 20: the served setup. Disposable profiles under one root, the root
# registry with two owned Projects (A and B), a fixed clock, the real basic
# provider with a disposable login, a fake scheduler provider, and the real
# routes, store, M4 checks and execution binding. No network.
# --------------------------------------------------------------------------

import logging  # noqa: E402
import secrets  # noqa: E402

import cron.scheduler as cron_scheduler  # noqa: E402
from hermes_cli import kanban_db, owner_workspace as ow, web_server  # noqa: E402
from tests.cron.test_dated_project_binding import (  # noqa: E402,F401  (root, world, runtime are fixtures)
    PLANNER, _assert_reads_only, _call, _create_job, _install_agent, _refused, _rows,
    root, runtime, world,
)

_KEY = "report-" + "a" * 32
_PRIVATE_NAMES = ("report_approvals", "approver_ref", "definition_sha256", "superseded")


@pytest.fixture
def clock(monkeypatch):
    """The store's clock, fixed: every save and date check sees this instant."""
    state = {"now": cron_jobs._hermes_now().replace(microsecond=0)}
    monkeypatch.setattr("cron.jobs._hermes_now", lambda: state["now"])
    return state


@pytest.fixture
def scheduler(monkeypatch):
    """The fake scheduler provider: records each registration and the payload
    it was given, or fails."""
    state = {"registered": [], "fail": False, "payloads": []}

    class _Provider:
        def register_job(self, job):
            state["payloads"].append(json.dumps(job, default=str, ensure_ascii=False))
            if state["fail"]:
                raise RuntimeError("provider offline")
            state["registered"].append(job["id"])

        def on_jobs_changed(self):
            return None

    monkeypatch.setattr("cron.scheduler_provider.resolve_cron_scheduler", lambda: _Provider())
    return state


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """No test here may reach a network: name resolution and connects fail."""
    import socket

    def refuse(*_args, **_kwargs):
        raise OSError("network disabled in this test")

    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)


@pytest.fixture
def served(root, monkeypatch):
    """The real dashboard app behind its gate, signed in once as the one basic
    account with a disposable password."""
    from fastapi.testclient import TestClient

    import plugins.dashboard_auth.basic as basic
    from hermes_cli.dashboard_auth import clear_providers, register_provider
    from hermes_cli.dashboard_auth.routes import _reset_password_rate_limit

    password = secrets.token_urlsafe(18)
    state = web_server.app.state
    previous = {name: getattr(state, name, None) for name in ("bound_host", "bound_port", "auth_required")}
    clear_providers()
    register_provider(basic.BasicAuthProvider(
        username="owner", password_hash=basic.hash_password(password), secret=secrets.token_bytes(32),
    ))
    state.bound_host, state.bound_port, state.auth_required = "fly-app.fly.dev", 443, True
    _reset_password_rate_limit()  # the sign-ins of earlier tests in this process share one bucket
    client = TestClient(web_server.app, base_url="https://fly-app.fly.dev")
    login = client.post("/auth/password-login", json={
        "provider": "basic", "username": "owner", "password": password,
    })
    assert login.status_code == 200, login.text
    client.password = password
    try:
        yield client
    finally:
        client.close()
        clear_providers()
        _reset_password_rate_limit()
        for name, value in previous.items():
            setattr(state, name, value)


def _run_at(clock, days=1) -> str:
    return (clock["now"] + timedelta(days=days)).isoformat()


def _approval(project: dict, **overrides) -> dict:
    return {"project_id": project["id"], "lifecycle_revision": 0,
            "step": "project_steward_snapshot", "required": True, **overrides}


def _body(target: dict, clock, *, approval=True, **overrides) -> dict:
    body = {
        "prompt": "Write the dated Project report — ünïcode ✓.", "schedule": _run_at(clock),
        "name": "dated report", "project": target["slug"], "enabled_toolsets": ["project_steward"],
    }
    if approval:
        body["approve_project_report"] = _approval(target)
    body.update(overrides)
    return body


def _post(client, body, key=_KEY, **kwargs):
    headers = {"Idempotency-Key": key} if key else {}
    return client.post("/api/cron/jobs?profile=default", json=body, headers=headers, **kwargs)


def _jobs_file(root: Path) -> Path:
    return root / "cron" / "jobs.json"


def _disk(root: Path) -> dict:
    """The store, read straight from the file: never through the code under test."""
    path = _jobs_file(root)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"jobs": []}


def _created_at(root: Path, project: dict) -> int:
    [(created_at,)] = _rows(root / "projects.db", "SELECT created_at FROM projects WHERE id = ?",
                            (project["id"],))
    return created_at


def _no_private(text: str, receipt: dict | None = None) -> None:
    for name in _PRIVATE_NAMES:
        assert name not in text
    if receipt is not None:
        assert receipt["approver_ref"] not in text
        assert receipt["definition_sha256"] not in text


def _expected_receipt(root: Path, project: dict, stored: dict) -> dict:
    return {
        "schema_version": 1, "job_id": stored["id"], "namespace": "default",
        "actor": "default", "profile": "default", "approver_ref": _sha(["basic", "owner"]),
        "project_id": project["id"], "slug": project["slug"],
        "project_created_at": _created_at(root, project), "saved_at": stored["created_at"],
        "run_at": stored["schedule"]["run_at"], "step": "project_steward_snapshot",
        "required": True, "definition_sha256": _sha(_independent_definition(stored)),
    }


def _script(*project_ids):
    def script(prompt):
        for project_id in project_ids:
            yield _call(project_id)
    return script


# --------------------------------------------------------------------------
# Points 21 to 23: the three named tests.
# --------------------------------------------------------------------------


def test_owner_approves_one_dated_report(world, root, runtime, served, scheduler, clock, monkeypatch, caplog):
    """Point 21: the signed-in owner's one explicit action saves one dated job
    and exactly one private receipt in one write; a replay returns the same
    job and adds nothing; card 2's lookup proves it; the run reads only A."""
    caplog.set_level(logging.DEBUG)
    a, b = world["A"], world["B"]
    created = _post(served, _body(a, clock))
    assert created.status_code == 200, created.text
    job = created.json()

    data = _disk(root)
    [stored] = data["jobs"]
    assert stored["id"] == job["id"] and stored["project"] == a["slug"]
    assert stored["created_at"] == clock["now"].isoformat()
    assert stored["scheduled_run_at"] == stored["schedule"]["run_at"]  # PR 699's stamp kept
    assert set(data) - {"updated_at"} == {"jobs", "report_approvals"}
    assert list(data["report_approvals"]) == [job["id"]]
    entry = data["report_approvals"][job["id"]]
    assert entry == {"receipt": _expected_receipt(root, a, stored), "superseded": False}
    receipt = entry["receipt"]
    assert receipt["saved_at"] == stored["created_at"] and receipt["run_at"] == _run_at(clock)
    assert scheduler["registered"] == [job["id"]]
    _no_private(created.text, receipt)

    # An exact retry returns the original identity and adds no job and no proof.
    before = _jobs_file(root).read_bytes()
    again = _post(served, _body(a, clock))
    assert again.status_code == 200, again.text
    assert again.json()["id"] == job["id"]
    assert _jobs_file(root).read_bytes() == before
    # A changed retry under the same key is a conflict that writes nothing.
    changed = _post(served, _body(a, clock, prompt="Something else."))
    assert changed.status_code == 409
    assert _jobs_file(root).read_bytes() == before

    # Card 2's bounded lookup: the checked values, against the file and the registry.
    proof = ra.lookup_report_approval("default", job["id"])
    assert proof is not None
    assert (proof.job_id, proof.project_id, proof.slug, proof.namespace) == (
        job["id"], a["id"], a["slug"], "default")
    assert proof.project_created_at == _created_at(root, a)
    assert proof.saved_at == stored["created_at"]
    assert proof.saved_at_epoch == datetime.fromisoformat(stored["created_at"]).timestamp()
    assert proof.definition_sha256 == receipt["definition_sha256"]
    assert _jobs_file(root).read_bytes() == before  # read only

    # No answer or listing carries the private record.
    listed = served.get("/api/cron/jobs?profile=default")
    assert listed.status_code == 200 and job["id"] in listed.text
    _no_private(listed.text, receipt)
    one = served.get(f"/api/cron/jobs/{job['id']}?profile=default")
    assert one.status_code == 200
    _no_private(one.text, receipt)

    # The real execution binding: the run reads only A, and B is refused.
    record = _install_agent(monkeypatch, {job["id"]: _script(a["id"], b["id"])})
    assert cron_scheduler.run_job(cron_jobs.get_job(job["id"]))[0] is True
    read_a, read_b = record["results"][job["id"]]
    _assert_reads_only(read_a, world, root, "A")
    assert _refused(read_b)
    assert _disk(root)["report_approvals"] == {job["id"]: entry}
    _no_private(caplog.text, receipt)
    assert served.password not in caplog.text


def test_project_edit_preserves_the_run_but_ends_the_proof(world, root, runtime, served, scheduler, clock, monkeypatch):
    """Point 22: the Project stays editable and the next run uses the current
    Project under the ordinary M4 checks, but the receipt is marked superseded
    for good; protected fields are refused as a unit with no write."""
    a, b = world["A"], world["B"]
    created = _post(served, _body(a, clock))
    assert created.status_code == 200, created.text
    job_id = created.json()["id"]
    entry = copy.deepcopy(_disk(root)["report_approvals"][job_id])
    assert ra.lookup_report_approval("default", job_id) is not None

    edited = served.put(f"/api/cron/jobs/{job_id}?profile=default",
                        json={"updates": {"project": b["slug"]}})
    assert edited.status_code == 200, edited.text
    _no_private(edited.text, entry["receipt"])
    data = _disk(root)
    [stored] = data["jobs"]
    assert stored["project"] == b["slug"]
    assert stored["created_at"] == entry["receipt"]["saved_at"]
    assert stored["scheduled_run_at"] == stored["schedule"]["run_at"]
    assert data["report_approvals"] == {job_id: {"receipt": entry["receipt"], "superseded": True}}
    assert ra.lookup_report_approval("default", job_id) is None

    # The run is kept: it now reads B (the current Project), and A is refused.
    record = _install_agent(monkeypatch, {job_id: _script(b["id"], a["id"])})
    assert cron_scheduler.run_job(cron_jobs.get_job(job_id))[0] is True
    read_b, read_a = record["results"][job_id]
    _assert_reads_only(read_b, world, root, "B")
    assert _refused(read_a)

    # Sticky: restoring the approved Project does not restore the proof.
    back = served.put(f"/api/cron/jobs/{job_id}?profile=default", json={"updates": {"project": a["slug"]}})
    assert back.status_code == 200, back.text
    assert _disk(root)["report_approvals"][job_id] == {"receipt": entry["receipt"], "superseded": True}
    assert ra.lookup_report_approval("default", job_id) is None

    # Protected fields: a mixed update is rejected whole, and nothing is written.
    before = _jobs_file(root).read_bytes()
    for field, value in (
        ("created_at", "2020-01-01T00:00:00+00:00"), ("id", "other"), ("receipt", {}),
        ("superseded", False), ("report_approvals", {}), ("idempotency", None),
        ("approve_project_report", _approval(a)),
    ):
        refused = served.put(f"/api/cron/jobs/{job_id}?profile=default",
                             json={"updates": {"prompt": "Changed.", field: value}})
        assert refused.status_code == 400, (field, refused.text)
        for value in entry["receipt"].values():  # it names the refused field, never the record
            assert not isinstance(value, str) or len(value) < 12 or value not in refused.text
    assert _jobs_file(root).read_bytes() == before


def test_untrusted_or_old_jobs_never_gain_approval(world, root, served, scheduler, clock, monkeypatch, tmp_path, caplog):
    """Point 23: only the signed-in owner's explicit action approves. A machine
    token, loopback alone, a missing session, an in-process caller, a replay,
    an invalid action, a direct store call and an old job never create or
    imply a receipt, and a refused action creates no job."""
    caplog.set_level(logging.DEBUG)
    a, b = world["A"], world["B"]

    # A record from the previous version: no map, readable, editable, unapproved.
    old = _create_job(a["slug"])
    assert "report_approvals" not in _disk(root)
    assert ra.lookup_report_approval("default", old["id"]) is None
    for path in (f"/api/cron/jobs/{old['id']}/pause", f"/api/cron/jobs/{old['id']}/resume"):
        assert served.post(path + "?profile=default").status_code == 200
    assert served.put(f"/api/cron/jobs/{old['id']}?profile=default",
                      json={"updates": {"prompt": "Edited old job."}}).status_code == 200
    assert "report_approvals" not in _disk(root)
    assert cron_jobs.get_job(old["id"])["prompt"] == "Edited old job."

    # A replay can never attach an approval to an ordinary job.
    ordinary = _post(served, _body(a, clock, approval=False), key="ordinary-" + "b" * 32)
    assert ordinary.status_code == 200, ordinary.text
    replay = _post(served, _body(a, clock), key="ordinary-" + "b" * 32)
    assert replay.status_code == 409
    assert "report_approvals" not in _disk(root)
    jobs_before = _jobs_file(root).read_bytes()

    def nothing_written(response, status):
        assert response.status_code == status, response.text
        assert _jobs_file(root).read_bytes() == jobs_before
        _no_private(response.text)

    # Callers that are not the signed-in owner.
    from fastapi.testclient import TestClient

    anonymous = TestClient(web_server.app, base_url="https://fly-app.fly.dev")
    nothing_written(_post(anonymous, _body(a, clock)), 401)
    from hermes_cli.dashboard_auth import register_provider
    from plugins.dashboard_auth.raphael_workspace import AutomationsManageTokenProvider, token_store

    register_provider(AutomationsManageTokenProvider())
    token_dir = tmp_path / "machine-tokens"
    token_dir.mkdir(mode=0o700)
    token_path = token_dir / "automations.token"
    token_store.issue(out_path=token_path, surface=token_store.AUTOMATIONS_SURFACE)
    bearer = {"Authorization": "Bearer " + token_path.read_text(encoding="utf-8").strip()}
    nothing_written(anonymous.post("/api/cron/jobs?profile=default", json=_body(a, clock),
                                   headers={**bearer, "Idempotency-Key": _KEY}), 403)
    nothing_written(served.post("/api/cron/jobs?profile=default", json=_body(a, clock),
                                headers={**bearer, "Idempotency-Key": _KEY}), 403)
    web_server.app.state.auth_required = False  # loopback alone
    try:
        nothing_written(anonymous.post(
            "/api/cron/jobs?profile=default", json=_body(a, clock),
            headers={web_server._SESSION_HEADER_NAME: web_server._SESSION_TOKEN, "Idempotency-Key": _KEY},
        ), 403)
    finally:
        web_server.app.state.auth_required = True
    from hermes_cli.web_models import CronJobCreate

    with pytest.raises(web_server.HTTPException) as seam:  # a tool or import, in process
        web_server._create_cron_job_sync(CronJobCreate(**_body(a, clock)), "default", _KEY)
    assert seam.value.status_code == 403
    assert _jobs_file(root).read_bytes() == jobs_before

    # Invalid explicit actions: refused before or at the store, creating no job.
    raw = json.dumps(_body(a, clock), ensure_ascii=False).replace(
        '"required": true', '"required": true, "required": true')
    nothing_written(served.post("/api/cron/jobs?profile=default", content=raw.encode("utf-8"),
                                headers={"Content-Type": "application/json", "Idempotency-Key": _KEY}), 400)
    for bad in (
        {"extra": 1}, {"required": 1}, {"required": False}, {"required": "true"},
        {"lifecycle_revision": -1}, {"lifecycle_revision": "0"}, {"lifecycle_revision": True},
        {"project_id": ""}, {"project_id": "p\x00x"}, {"step": "other"}, {"project_id": 5},
    ):
        nothing_written(_post(served, _body(a, clock, approve_project_report=_approval(a, **bad))), 422)
    for missing in ("project_id", "lifecycle_revision", "step", "required"):
        approval = _approval(a)
        del approval[missing]
        nothing_written(_post(served, _body(a, clock, approve_project_report=approval)), 422)
    nothing_written(_post(served, _body(a, clock, approve_project_report=None)), 400)
    nothing_written(_post(served, _body(a, clock, approve_project_report={})), 422)
    for refused in (
        _body(a, clock, approve_project_report=_approval(a, lifecycle_revision=1)),  # stale revision
        _body(a, clock, approve_project_report=_approval(b)),  # another Project's ID
        _body(a, clock, schedule=_run_at(clock, days=-1)),  # a past date
        _body(a, clock, schedule="every 1h"), _body(a, clock, schedule="30m"),
        _body(a, clock, schedule=(clock["now"] + timedelta(days=1)).replace(tzinfo=None).isoformat()),
        _body(a, clock, no_agent=True, script="report.sh"), _body(a, clock, project=None),
        _body(a, clock, project=b["slug"]),
    ):
        response = _post(served, refused)
        assert response.status_code in (400, 422), response.text
        nothing_written(response, response.status_code)
    nothing_written(_post(served, _body(a, clock), key=None), 400)  # no idempotency key

    # Direct store calls: data is never a grant, and no update adds a receipt.
    with pytest.raises(ValueError):
        cron_jobs.create_job(prompt="x", schedule=_run_at(clock), project=a["slug"],
                             idempotency_key=_KEY, owner_approval={"project_id": a["id"]})
    for field in ("report_approvals", "receipt", "superseded", "approve_project_report"):
        with pytest.raises(ValueError):
            cron_jobs.update_job(old["id"], {field: {}})
    assert _jobs_file(root).read_bytes() == jobs_before
    assert scheduler["registered"] == [old["id"], ordinary.json()["id"]]
    assert served.password not in caplog.text


# --------------------------------------------------------------------------
# The worker environment, the registration failure, and the edge cases.
# --------------------------------------------------------------------------


def test_worker_environment_cannot_approve_but_the_lookup_reaches_the_root_registry(
    world, root, served, scheduler, clock, monkeypatch,
):
    """A kanban worker's environment (board pinned to B, a task set, a profile
    home under the root) cannot approve: 403 and no write. From there the
    lookup still reaches the root registry and every board, checked against
    independent SQLite counts."""
    from hermes_cli import projects_db
    from tests.cron.test_dated_project_binding import _snapshot

    a, b = world["A"], world["B"]
    created = _post(served, _body(a, clock))
    assert created.status_code == 200, created.text
    job_id = created.json()["id"]
    with kanban_db.connect(board=b["board"]) as conn:
        task_id = kanban_db.create_task(conn, title="Bravo worker", assignee=PLANNER, project_id=b["id"])
    profile_home = root / "profiles" / PLANNER
    profile_home.mkdir(parents=True)
    with projects_db.connect_closing(profile_home / "projects.db"):
        pass
    pins = {
        "HERMES_KANBAN_DB": str(kanban_db.kanban_db_path(board=b["board"])),
        "HERMES_KANBAN_WORKSPACES_ROOT": str(kanban_db.workspaces_root(board=b["board"])),
        "HERMES_KANBAN_BOARD": b["board"], "HERMES_KANBAN_TASK": task_id,
        "HERMES_HOME": str(profile_home), "HERMES_PROFILE": PLANNER,
    }
    for name, value in pins.items():
        monkeypatch.setenv(name, value)
    before = _jobs_file(root).read_bytes()

    refused = _post(served, _body(b, clock), key="worker-" + "d" * 32)
    assert refused.status_code == 403
    assert refused.json() == {"detail": "Only the signed-in owner can approve a Project report."}
    assert _jobs_file(root).read_bytes() == before
    assert not (profile_home / "cron" / "jobs.json").exists()

    proof = ra.lookup_report_approval("default", job_id)
    assert proof is not None and (proof.project_id, proof.slug) == (a["id"], a["slug"])
    [(live,)] = _rows(root / "projects.db", "SELECT COUNT(*) FROM projects WHERE archived = 0")
    assert live == len(world) == 2
    assert proof.project_created_at == _created_at(root, a)
    assert _rows(profile_home / "projects.db", "SELECT id FROM projects") == []
    with ow._owner_executor_scope():
        listed = ow.list_committed_projects(ow.resolve_owner_context())
    assert sorted(item["project_id"] for item in listed) == sorted(p["id"] for p in world.values())
    _assert_reads_only(_snapshot(a["id"]), world, root, "A")
    _assert_reads_only(_snapshot(b["id"]), world, root, "B")
    assert _jobs_file(root).read_bytes() == before


def test_registration_failure_keeps_the_job_and_its_receipt_without_a_second_job(
    world, root, served, scheduler, clock,
):
    """Point 13: a failed registration answers 424 and keeps the saved job with
    its one receipt; the retry returns the same job and writes nothing new."""
    a = world["A"]
    scheduler["fail"] = True
    failed = _post(served, _body(a, clock))
    assert failed.status_code == 424
    detail = failed.json()["detail"]
    assert detail["job_saved"] is True and detail["scheduler_registered"] is False
    data = _disk(root)
    [stored] = data["jobs"]
    assert detail["job_id"] == stored["id"] and list(data["report_approvals"]) == [stored["id"]]
    _no_private(failed.text, data["report_approvals"][stored["id"]]["receipt"])
    before = _jobs_file(root).read_bytes()
    scheduler["fail"] = False
    retried = _post(served, _body(a, clock))
    assert retried.status_code == 200 and retried.json()["id"] == stored["id"]
    assert _jobs_file(root).read_bytes() == before
    assert scheduler["registered"] == [stored["id"]]


class _Agent:
    valid_tool_names = {"project_steward_snapshot"}


def test_approved_binding_needs_the_saved_project_time_and_date(world, root, served, scheduler, clock, monkeypatch):
    """Point 15: while the job names the receipt's Project, the run binds only
    the Project with the receipt's creation time, and only for the receipt's
    saved_at; a receipt that cannot be read binds nothing. An ordinary job on
    the same Project keeps the ordinary checks."""
    a = world["A"]
    created = _post(served, _body(a, clock))
    assert created.status_code == 200, created.text
    job = cron_jobs.get_job(created.json()["id"])
    ordinary = _create_job(a["slug"])
    assert ow.resolve_dated_project_scope(job, _Agent()).project_id == a["id"]

    with monkeypatch.context() as broken:
        broken.setattr(cron_jobs, "stored_report_receipt", lambda job_id: (_ for _ in ()).throw(OSError("read")))
        assert ow.resolve_dated_project_scope(job, _Agent()).project_id is None
    moved = dict(job, created_at=(clock["now"] - timedelta(seconds=5)).isoformat())
    assert ow.resolve_dated_project_scope(moved, _Agent()).project_id is None

    # The Project row now carries another creation time (a re-created Project).
    conn = sqlite3.connect(root / "projects.db")
    with conn:
        conn.execute("UPDATE projects SET created_at = created_at - 10 WHERE id = ?", (a["id"],))
    conn.close()
    assert ow.resolve_dated_project_scope(job, _Agent()).project_id is None
    assert ra.lookup_report_approval("default", job["id"]) is None
    assert ow.resolve_dated_project_scope(ordinary, _Agent()).project_id == a["id"]


def test_lookup_returns_nothing_on_any_doubt(world, root, served, scheduler, clock, monkeypatch):
    """Point 16: the lookup is bounded and read only, and answers None for a
    missing, empty, NUL or multibyte ID, an unknown profile, a busy or
    unreadable store, a malformed or edited record, and a job without one."""
    import fcntl

    a = world["A"]
    created = _post(served, _body(a, clock))
    assert created.status_code == 200, created.text
    job_id = created.json()["id"]
    ordinary = _create_job(a["slug"])
    assert ra.lookup_report_approval("default", job_id) is not None
    before = _jobs_file(root).read_bytes()
    for profile, wanted in (
        ("default", ""), ("default", None), ("default", job_id + "\x00"), ("default", "ü" * 12),
        ("default", ordinary["id"]), ("default", "0" * 12), ("nobody", job_id), ("", job_id),
        (None, job_id), ("default", -1), ("default", 0),
    ):
        assert ra.lookup_report_approval(profile, wanted) is None, (profile, wanted)

    with open(root / "cron" / ".jobs.lock", "rb") as held:  # a writer holds the store
        fcntl.flock(held.fileno(), fcntl.LOCK_EX)
        try:
            assert ra.lookup_report_approval("default", job_id) is None
        finally:
            fcntl.flock(held.fileno(), fcntl.LOCK_UN)

    def unreadable(*_args, **_kwargs):
        raise OSError("read failed")

    with monkeypatch.context() as broken:
        broken.setattr(ra, "open", unreadable, raising=False)
        assert ra.lookup_report_approval("default", job_id) is None

    def edited(change):
        data = json.loads(before)
        change(data)
        _jobs_file(root).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        try:
            return ra.lookup_report_approval("default", job_id)
        finally:
            _jobs_file(root).write_bytes(before)

    receipt = lambda data: data["report_approvals"][job_id]["receipt"]  # noqa: E731
    for change in (
        lambda d: receipt(d).update(schema_version=2),  # unknown versions, one per case
        lambda d: receipt(d).update(schema_version=0),
        lambda d: receipt(d).update(schema_version=True),
        lambda d: receipt(d).update(project_created_at=receipt(d)["project_created_at"] - 1),
        lambda d: receipt(d).update(saved_at=receipt(d)["run_at"]),
        lambda d: receipt(d).update(required=1),
        lambda d: receipt(d).update(approver_ref="x"),
        lambda d: receipt(d).pop("step"),
        lambda d: d["report_approvals"][job_id].update(superseded=True),
        lambda d: d["report_approvals"][job_id].update(extra=1),
        lambda d: d.update(report_approvals=[]),
        lambda d: d["jobs"].append(copy.deepcopy(d["jobs"][0])),
        lambda d: d["jobs"][0].update(prompt="Edited on the host."),
    ):
        assert edited(change) is None
    duplicated = before.replace(b'"superseded": false', b'"superseded": false, "superseded": false')
    assert duplicated != before
    _jobs_file(root).write_bytes(duplicated)
    assert ra.lookup_report_approval("default", job_id) is None
    _jobs_file(root).write_bytes(before)
    assert ra.lookup_report_approval("default", job_id) is not None
    assert _jobs_file(root).read_bytes() == before


# --------------------------------------------------------------------------
# Review round 1, finding 1: each security check of the change, caught by a
# test that fails when that one check is taken out.
# --------------------------------------------------------------------------

_SERVED_PROFILE = "reports"


def _profile_home(root: Path, name: str) -> Path:
    """A disposable named profile under the root (its directory is the profile)."""
    home = root / "profiles" / name
    home.mkdir(parents=True, exist_ok=True)
    return home


def _pin_unrelated_worker(root: Path, monkeypatch) -> None:
    """The exact environment the dispatcher gives a worker: its own unrelated
    board pinned (DB, workspaces, board), its task set, and HERMES_HOME at a
    profile home under the root."""
    from hermes_cli import projects_db

    kanban_db.create_board("worker-desk", name="Worker desk")
    with kanban_db.connect(board="worker-desk") as conn:
        task_id = kanban_db.create_task(conn, title="Unrelated worker card", assignee=PLANNER)
    profile_home = _profile_home(root, PLANNER)
    with projects_db.connect_closing(profile_home / "projects.db"):
        pass
    for name, value in {
        "HERMES_KANBAN_DB": str(kanban_db.kanban_db_path(board="worker-desk")),
        "HERMES_KANBAN_WORKSPACES_ROOT": str(kanban_db.workspaces_root(board="worker-desk")),
        "HERMES_KANBAN_BOARD": "worker-desk", "HERMES_KANBAN_TASK": task_id,
        "HERMES_HOME": str(profile_home), "HERMES_PROFILE": PLANNER,
    }.items():
        monkeypatch.setenv(name, value)


def test_finding_1a_a_verified_session_of_another_basic_account_cannot_approve(
    world, root, served, scheduler, clock,
):
    """Facts 9 and 23 (wrong accounts): a verified, unexpired basic session for
    an account other than the configured one (minted while the account had
    another name, under the same secret) is signed in, yet its approval is
    refused with no job and no receipt; the configured account then approves."""
    from fastapi.testclient import TestClient

    import plugins.dashboard_auth.basic as basic
    from hermes_cli.dashboard_auth import clear_providers, register_provider, registry

    a = world["A"]
    configured = registry.get_provider("basic")
    password = secrets.token_urlsafe(18)
    clear_providers()
    register_provider(basic.BasicAuthProvider(
        username="former-owner", password_hash=basic.hash_password(password),
        secret=configured._secret,
    ))
    other = TestClient(web_server.app, base_url="https://fly-app.fly.dev")
    try:
        login = other.post("/auth/password-login", json={
            "provider": "basic", "username": "former-owner", "password": password,
        })
        assert login.status_code == 200, login.text
        clear_providers()
        register_provider(configured)  # the one configured account is "owner"
        session = configured.verify_session(access_token=next(
            value for value in other.cookies.values()
            if configured.verify_session(access_token=value) is not None
        ))
        assert session.user_id == "former-owner" and session.expires_at > clock["now"].timestamp()
        assert other.get("/api/cron/jobs?profile=default").status_code == 200  # signed in

        refused = _post(other, _body(a, clock))
        assert refused.status_code == 403, refused.text
        assert refused.json() == {"detail": "Only the signed-in owner can approve a Project report."}
        assert not _jobs_file(root).exists()  # no job, no receipt
        assert ra.lookup_report_approval("default", "0" * 12) is None
        assert scheduler["registered"] == []
    finally:
        other.close()

    created = _post(served, _body(a, clock))  # the configured account, same request
    assert created.status_code == 200, created.text
    data = _disk(root)
    assert [job["id"] for job in data["jobs"]] == [created.json()["id"]]
    assert data["report_approvals"][created.json()["id"]]["receipt"]["approver_ref"] == _sha(["basic", "owner"])


def test_finding_1b_a_lookup_under_another_profile_returns_no_proof(
    world, root, served, scheduler, clock, monkeypatch,
):
    """Facts 16 and 23 (swapped profiles): the same store bytes under another
    profile prove nothing, since the receipt names the profile it was saved
    in. Run from a dispatcher worker's environment, the lookup still reaches
    the root registry and the owning board, checked against independent reads."""
    a = world["A"]
    created = _post(served, _body(a, clock))
    assert created.status_code == 200, created.text
    job_id = created.json()["id"]
    swapped = _profile_home(root, _SERVED_PROFILE) / "cron" / "jobs.json"
    swapped.parent.mkdir()
    swapped.write_bytes(_jobs_file(root).read_bytes())
    before = {path: path.read_bytes() for path in (_jobs_file(root), swapped)}
    _pin_unrelated_worker(root, monkeypatch)

    proof = ra.lookup_report_approval("default", job_id)
    data = json.loads(_jobs_file(root).read_text(encoding="utf-8"))
    [stored] = data["jobs"]
    receipt = data["report_approvals"][job_id]["receipt"]
    assert receipt == _expected_receipt(root, a, stored)
    assert proof is not None
    assert {name: getattr(proof, name) for name in _RECEIPT_FIELDS - {"schema_version", "approver_ref"}} == {
        name: receipt[name] for name in _RECEIPT_FIELDS - {"schema_version", "approver_ref"}}
    assert proof.project_created_at == _created_at(root, a)
    from tests.cron.test_dated_project_binding import _board_db

    owning = _board_db(root, a["board"])  # the owning board's file, read directly
    titles = _rows(owning, "SELECT title FROM tasks WHERE project_id = ?", (a["id"],))
    assert len([title for (title,) in titles if title.startswith("Alpha sentinel")]) == 5
    assert Path(os.environ["HERMES_KANBAN_DB"]).resolve() != owning.resolve()
    assert os.environ["HERMES_KANBAN_BOARD"] == "worker-desk" and os.environ["HERMES_KANBAN_TASK"]

    for profile in (_SERVED_PROFILE, PLANNER):
        assert ra.lookup_report_approval(profile, job_id) is None, profile
    assert {path: path.read_bytes() for path in before} == before  # read only


def test_finding_1c_a_store_that_keeps_changing_writes_nothing_and_keeps_every_receipt(
    world, root, served, scheduler, clock, monkeypatch,
):
    """Facts 13, 14 and 23 (stale writer races): while another writer keeps
    replacing jobs.json, every retry restages, and when the retries run out
    the save writes nothing: an approved create is refused, a stale edit
    raises, and every receipt stays as it was, still proving."""
    a, b = world["A"], world["B"]
    first = _post(served, _body(a, clock))
    second = _post(served, _body(b, clock, schedule=_run_at(clock, days=2)), key="second-" + "c" * 32)
    assert first.status_code == 200 and second.status_code == 200, (first.text, second.text)
    ids = [first.json()["id"], second.json()["id"]]
    base = _jobs_file(root).read_bytes()
    approvals = json.loads(base)["report_approvals"]
    assert sorted(approvals) == sorted(ids)
    writes: list = []
    real = cron_jobs._approvals_for_write

    def sibling_writes_after_each_read(*args, **kwargs):
        result = real(*args, **kwargs)
        staged = _jobs_file(root).with_name(".sibling.tmp")
        staged.write_bytes(base + b" " * (len(writes) + 1))  # same rows, a new file each time
        os.replace(staged, _jobs_file(root))
        writes.append(_jobs_file(root).read_bytes())
        return result

    def unchanged_and_still_proving():
        assert _jobs_file(root).read_bytes() == writes[-1]
        data = _disk(root)
        assert data["report_approvals"] == approvals
        assert [job["id"] for job in data["jobs"]] == ids
        for job_id in ids:
            assert ra.lookup_report_approval("default", job_id) is not None
        assert not list((root / "cron").glob(".jobs_*.tmp"))

    with monkeypatch.context() as racing:
        racing.setattr(cron_jobs, "_approvals_for_write", sibling_writes_after_each_read)
        refused = _post(served, _body(a, clock, schedule=_run_at(clock, days=3)), key="third-" + "d" * 32)
        assert refused.status_code == 400, refused.text
        assert refused.json() == {"detail": "The owner approval could not be accepted."}
        assert len(writes) > 1  # every attempt restaged
        unchanged_and_still_proving()

        writes.clear()
        with pytest.raises(cron_jobs._SaveDeferred, match="kept changing"):
            cron_jobs.update_job(ids[0], {"prompt": "A stale edit."})
        assert len(writes) > 1
        unchanged_and_still_proving()
    assert scheduler["registered"] == ids


def test_finding_1d_the_approved_create_needs_the_cross_process_jobs_lock(
    world, root, served, scheduler, clock, monkeypatch,
):
    """Fact 13: the approved create saves only under the cross-process jobs
    lock. While another process holds it, the create waits out the lock
    timeout and writes nothing; once the lock is free, the same request saves
    one job and one receipt while holding it."""
    import fcntl

    a = world["A"]
    monkeypatch.setattr(cron_jobs, "_JOBS_LOCK_TIMEOUT_SECONDS", 0.3)
    (root / "cron").mkdir(exist_ok=True)
    with open(root / "cron" / ".jobs.lock", "a+") as held:  # another process's section
        fcntl.flock(held.fileno(), fcntl.LOCK_EX)
        try:
            refused = _post(served, _body(a, clock))
        finally:
            fcntl.flock(held.fileno(), fcntl.LOCK_UN)
    assert refused.status_code == 400, refused.text
    assert refused.json() == {"detail": "The owner approval could not be accepted."}
    assert not _jobs_file(root).exists()
    assert scheduler["registered"] == []

    held_during_save = []
    real = cron_jobs._save_jobs_unlocked

    def records_the_lock(*args, **kwargs):
        held_during_save.append(bool(cron_jobs._jobs_lock_state.file_locked))
        return real(*args, **kwargs)

    monkeypatch.setattr(cron_jobs, "_save_jobs_unlocked", records_the_lock)
    created = _post(served, _body(a, clock))
    assert created.status_code == 200, created.text
    assert held_during_save == [True]
    assert list(_disk(root)["report_approvals"]) == [created.json()["id"]]


def test_finding_1e_the_served_profile_is_the_receipt_namespace(world, root, served, scheduler, clock):
    """Fact 10: the job's namespace is the profile actually served, while
    actor and profile are the owner executor's; the two are never equated.
    Served from another profile, the receipt names that profile as its
    namespace, and only that profile's lookup proves it."""
    a = world["A"]
    home = _profile_home(root, _SERVED_PROFILE)
    created = served.post(f"/api/cron/jobs?profile={_SERVED_PROFILE}", json=_body(a, clock),
                          headers={"Idempotency-Key": _KEY})
    assert created.status_code == 200, created.text
    job_id = created.json()["id"]
    assert not _jobs_file(root).exists()  # nothing in the owner profile's store
    data = json.loads((home / "cron" / "jobs.json").read_text(encoding="utf-8"))
    [stored] = data["jobs"]
    entry = data["report_approvals"][job_id]
    assert entry == {"receipt": dict(_expected_receipt(root, a, stored), namespace=_SERVED_PROFILE),
                     "superseded": False}
    assert (entry["receipt"]["namespace"], entry["receipt"]["actor"], entry["receipt"]["profile"]) == (
        _SERVED_PROFILE, "default", "default")
    _no_private(created.text, entry["receipt"])

    proof = ra.lookup_report_approval(_SERVED_PROFILE, job_id)
    assert proof is not None
    assert (proof.namespace, proof.actor, proof.profile) == (_SERVED_PROFILE, "default", "default")
    assert ra.lookup_report_approval("default", job_id) is None


# --------------------------------------------------------------------------
# Review round 2: the lookup's last check that the store did not change while
# it was checked, caught by a test that fails when that check is taken out.
# --------------------------------------------------------------------------


def test_finding_2_an_edit_during_owner_verification_returns_no_proof(
    world, root, served, scheduler, clock, monkeypatch,
):
    """Fact 16 (changing evidence): the owner check runs after the lookup has
    read the store and released its lock, so an owner edit can land while it
    runs. The edit's own save supersedes the receipt; the lookup, holding the
    read from before it, sees the store changed and returns no proof, though
    the owner check itself still passes."""
    a = world["A"]
    created = _post(served, _body(a, clock))
    assert created.status_code == 200, created.text
    job_id = created.json()["id"]
    assert ra.lookup_report_approval("default", job_id) is not None  # control: nothing wrapped yet
    before = _disk(root)
    [original] = before["jobs"]
    entry = before["report_approvals"][job_id]
    assert entry["superseded"] is False
    edited = "An owner edit that lands while the owner check runs."
    real = ow.verify_report_approval_owner
    answers: list = []

    def edits_then_verifies(*args, **kwargs):
        if not answers:  # the first call only
            cron_jobs.update_job(job_id, {"prompt": edited})
        answers.append(real(*args, **kwargs))
        return answers[-1]

    monkeypatch.setattr(ow, "verify_report_approval_owner", edits_then_verifies)
    assert ra.lookup_report_approval("default", job_id) is None
    assert answers == [True]  # called once, and the owner check itself passed
    data = _disk(root)
    [stored] = data["jobs"]
    assert original["prompt"] != edited and stored["prompt"] == edited  # the edit really landed
    assert data["report_approvals"] == {job_id: {"receipt": entry["receipt"], "superseded": True}}
    assert stored["state"] == "scheduled"
    _stamps_kept(data, "edit during the owner check")


# --------------------------------------------------------------------------
# Review round 1, finding 2: the sub-cases of the three named tests, each in
# a test whose name starts with its named test (so -k selects it with them).
# --------------------------------------------------------------------------


def _saves_recorded(root: Path, monkeypatch) -> list:
    """Each completed save of the store, as the file read back right after it."""
    saves: list = []
    real = cron_jobs._save_jobs_unlocked

    def recorded(*args, **kwargs):
        result = real(*args, **kwargs)
        saves.append(_disk(root))
        return result

    monkeypatch.setattr(cron_jobs, "_save_jobs_unlocked", recorded)
    return saves


def _stamps_kept(data: dict, name: str) -> None:
    """PR 699's stamp names each scheduled job's due time in this version of the file."""
    for job in data["jobs"]:
        if job.get("state") == "scheduled":
            assert job["scheduled_run_at"] == job["next_run_at"], (name, job["id"])


def test_owner_approves_one_dated_report_racing_identical_requests_make_one_job(
    world, root, served, scheduler, clock, monkeypatch,
):
    """Point 21 (finding 2): identical approved requests, same key and body,
    race: each holds its grant until all do, then all save at once. One job,
    one receipt and one identity in every answer."""
    import threading

    from fastapi.testclient import TestClient

    a = world["A"]
    racers = 4
    gate = threading.Barrier(racers, timeout=30)
    real_grant = ow.grant_project_report_approval

    def granted_then_held(**kwargs):
        grant = real_grant(**kwargs)
        gate.wait()  # no request saves before every request holds its grant
        return grant

    monkeypatch.setattr(ow, "grant_project_report_approval", granted_then_held)
    answers: list = [None] * racers
    errors: list = []

    def race(index: int) -> None:
        client = TestClient(web_server.app, base_url="https://fly-app.fly.dev", cookies=served.cookies)
        try:
            answers[index] = _post(client, _body(a, clock))
        except BaseException as exc:  # reported below, with the answers
            errors.append(exc)
        finally:
            client.close()

    threads = [threading.Thread(target=race, args=(index,)) for index in range(racers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(120)
    assert not any(thread.is_alive() for thread in threads) and errors == []
    assert [answer.status_code for answer in answers] == [200] * racers, [answer.text for answer in answers]
    assert not gate.broken
    [job_id] = {answer.json()["id"] for answer in answers}
    data = _disk(root)
    [stored] = data["jobs"]
    assert stored["id"] == job_id and stored["scheduled_run_at"] == stored["schedule"]["run_at"]
    entry = {"receipt": _expected_receipt(root, a, stored), "superseded": False}
    assert data["report_approvals"] == {job_id: entry}
    assert set(scheduler["registered"]) == {job_id}
    assert ra.lookup_report_approval("default", job_id) is not None
    for answer in answers:
        _no_private(answer.text, entry["receipt"])


def test_owner_approves_one_dated_report_card_1_binding_across_owner_and_execution_profiles(
    world, root, served, scheduler, clock, monkeypatch,
):
    """Points 16 and 21 (finding 2): card 1's binding, recomputed from card 2's
    proof alone, equals the binding the real capture computes for a run of the
    job in its execution profile, while the owner's profile is another one;
    the same run seen from the owner's profile binds otherwise."""
    from cron import executions

    a = world["A"]
    home = _profile_home(root, _SERVED_PROFILE)
    created = served.post(f"/api/cron/jobs?profile={_SERVED_PROFILE}", json=_body(a, clock),
                          headers={"Idempotency-Key": _KEY})
    assert created.status_code == 200, created.text
    job_id = created.json()["id"]
    proof = ra.lookup_report_approval(_SERVED_PROFILE, job_id)
    assert proof is not None
    assert (proof.namespace, proof.actor, proof.profile) == (_SERVED_PROFILE, "default", "default")
    assert proof.step == "project_steward_snapshot"

    def recomputed(execution_id: str) -> str:  # card 1's formula, fed only by the proof
        parts = ["required-snapshot-binding-v1", proof.namespace, proof.profile, execution_id,
                 proof.job_id, proof.project_id, proof.slug, proof.actor, proof.saved_at_epoch, proof.step]
        return hashlib.sha256(json.dumps(parts, separators=(",", ":")).encode()).hexdigest()

    monkeypatch.setenv("HERMES_HOME", str(home))  # the scheduled run's own profile
    assert executions._profile_namespace() == _SERVED_PROFILE
    job = cron_jobs.get_job(job_id)
    scope = ow.resolve_dated_project_scope(job, _Agent())
    assert (scope.project_id, scope.slug, scope.actor, scope.profile) == (a["id"], a["slug"], "default", "default")
    capture = executions.RequiredSnapshotCapture(scope, job_id)
    rows = {execution_id: capture.row(execution_id, job_id) for execution_id in ("exec-one", "exec-two")}
    for execution_id, row in rows.items():
        assert (row[2], row[3], row[4]) == (_SERVED_PROFILE, job_id, a["id"])
        assert row[5] == recomputed(execution_id)
    assert rows["exec-one"][5] != rows["exec-two"][5]

    monkeypatch.setenv("HERMES_HOME", str(root))  # the owner's profile
    assert executions._profile_namespace() == "default"
    seen_from_owner = executions.RequiredSnapshotCapture(scope, job_id).row("exec-one", job_id)
    assert seen_from_owner[2] == "default" and seen_from_owner[5] != recomputed("exec-one")
    assert ra.lookup_report_approval("default", job_id) is None


def test_owner_approves_one_dated_report_each_changed_input_under_the_same_key_is_a_conflict(
    world, root, runtime, served, scheduler, clock,
):
    """Point 21: each approved input changed alone to another valid value under
    the same key, through the real route, is a conflict that writes and
    registers nothing; the exact retry still returns the original identity."""
    a, b = world["A"], world["B"]
    created = _post(served, _body(a, clock))
    assert created.status_code == 200, created.text
    job_id = created.json()["id"]
    receipt = _disk(root)["report_approvals"][job_id]["receipt"]
    before = _jobs_file(root).read_bytes()
    for name, body in {
        "prompt": _body(a, clock, prompt="Something else."),
        "date": _body(a, clock, schedule=_run_at(clock, days=2)),
        "name": _body(a, clock, name="another report"),
        "toolsets": _body(a, clock, enabled_toolsets=[]),
        "delivery": _body(a, clock, deliver="origin"),
        "Project and action": _body(b, clock),
        "no action": _body(a, clock, approval=False),
    }.items():
        changed = _post(served, body)
        assert changed.status_code == 409, (name, changed.status_code, changed.text)
        assert _jobs_file(root).read_bytes() == before, name
        _no_private(changed.text, receipt)
    assert scheduler["registered"] == [job_id]
    again = _post(served, _body(a, clock))
    assert again.status_code == 200 and again.json()["id"] == job_id
    assert _jobs_file(root).read_bytes() == before


def test_project_edit_preserves_the_run_but_ends_the_proof_for_schedule_delivery_and_skill_rewrite(
    world, root, runtime, served, scheduler, clock, monkeypatch,
):
    """Point 22 (finding 2): a schedule edit, a delivery edit and a skill
    rewrite each set the mark in the very save that changes the job; the next
    run still works on the saved Project; restoring the old setting (the
    approved definition again) revives nothing."""
    a, b = world["A"], world["B"]
    ids = {}
    for name in ("schedule", "deliver", "skills"):
        extra = {"skills": ["old-report-skill"]} if name == "skills" else {}
        created = _post(served, _body(a, clock, **extra), key=f"{name}-" + "e" * 32)
        assert created.status_code == 200, created.text
        ids[name] = created.json()["id"]
    entries = copy.deepcopy(_disk(root)["report_approvals"])
    assert sorted(entries) == sorted(ids.values())
    original = {name: cron_jobs.get_job(job_id) for name, job_id in ids.items()}
    saves = _saves_recorded(root, monkeypatch)
    record = _install_agent(monkeypatch, {job_id: _script(a["id"], b["id"]) for job_id in ids.values()})

    def put(job_id, updates):
        response = served.put(f"/api/cron/jobs/{job_id}?profile=default", json={"updates": updates})
        assert response.status_code == 200, response.text
        _no_private(response.text, entries[job_id]["receipt"])

    edits = {
        "schedule": (lambda: put(ids["schedule"], {"schedule": _run_at(clock, days=2)}),
                     lambda: put(ids["schedule"], {"schedule": original["schedule"]["schedule"]["run_at"]})),
        "deliver": (lambda: put(ids["deliver"], {"deliver": "origin"}),  # runnable with no gateway
                    lambda: put(ids["deliver"], {"deliver": original["deliver"]["deliver"]})),
        "skills": (lambda: cron_jobs.rewrite_skill_refs(consolidated={"old-report-skill": "new-report-skill"}),
                   lambda: cron_jobs.rewrite_skill_refs(consolidated={"new-report-skill": "old-report-skill"})),
    }
    marked: set = set()
    for name, (edit, restore) in edits.items():
        job_id = ids[name]
        assert ra.lookup_report_approval("default", job_id) is not None, name
        saves.clear()
        edit()
        assert len(saves) == 1, name  # one save carries both the change and the mark
        [written] = saves
        row = next(job for job in written["jobs"] if job["id"] == job_id)
        assert row[name] != original[name][name], name
        _stamps_kept(written, name)
        marked.add(job_id)
        assert written["report_approvals"] == {
            other: {"receipt": entries[other]["receipt"], "superseded": other in marked}
            for other in ids.values()}, name
        assert ra.lookup_report_approval("default", job_id) is None, name

        # The next run still works on the saved Project: A reads, B is refused.
        assert cron_scheduler.run_job(cron_jobs.get_job(job_id))[0] is True, name
        read_a, read_b = record["results"][job_id]
        _assert_reads_only(read_a, world, root, "A")
        assert _refused(read_b), name

        # Restoring the old setting gives back the approved definition, not the proof.
        restore()
        restored = cron_jobs.get_job(job_id)
        assert restored[name] == original[name][name], name
        assert ra.definition_digest(restored) == entries[job_id]["receipt"]["definition_sha256"], name
        assert _disk(root)["report_approvals"][job_id] == {
            "receipt": entries[job_id]["receipt"], "superseded": True}, name
        assert ra.lookup_report_approval("default", job_id) is None, name


def test_project_edit_preserves_the_run_but_ends_the_proof_not_for_booking_pause_or_resume(
    world, root, runtime, served, scheduler, clock, monkeypatch,
):
    """Point 22 (finding 2): pause, resume and the run's own booking (its
    dispatch claim and its recorded run, through the native scheduled path)
    change no definition field, so the receipt stays unmarked and proving."""
    a, b = world["A"], world["B"]
    created = _post(served, _body(a, clock))
    assert created.status_code == 200, created.text
    job_id = created.json()["id"]
    entry = copy.deepcopy(_disk(root)["report_approvals"][job_id])
    saves = _saves_recorded(root, monkeypatch)

    for action, state in (("pause", "paused"), ("resume", "scheduled")):
        response = served.post(f"/api/cron/jobs/{job_id}/{action}?profile=default")
        assert response.status_code == 200, response.text
        _no_private(response.text, entry["receipt"])
        data = _disk(root)
        assert data["jobs"][0]["state"] == state, action
        _stamps_kept(data, action)
        assert data["report_approvals"] == {job_id: entry}, action
        assert ra.lookup_report_approval("default", job_id) is not None, action

    saves.clear()
    clock["now"] = datetime.fromisoformat(entry["receipt"]["run_at"]) + timedelta(seconds=1)
    record = _install_agent(monkeypatch, {job_id: _script(a["id"], b["id"])})
    [due] = cron_jobs.get_due_jobs()
    assert due["id"] == job_id
    assert cron_scheduler.run_one_job(due) is True
    read_a, read_b = record["results"][job_id]
    _assert_reads_only(read_a, world, root, "A")
    assert _refused(read_b)
    assert saves  # the run booked itself in the store
    for written in saves:
        assert written["report_approvals"] == {job_id: entry}
    [stored] = _disk(root)["jobs"]
    assert stored["state"] == "completed" and stored["last_run_at"]
    assert ra.lookup_report_approval("default", job_id) is not None


def test_untrusted_or_old_jobs_never_gain_approval_retention_sweep_drops_job_and_entry_together(
    world, root, served, scheduler, clock, monkeypatch,
):
    """Points 14 and 23 (finding 2): the retention sweep removes a finished
    approved one-shot and its map entry in one save; the other receipt stays
    and still proves, and the removed job proves nothing."""
    a, b = world["A"], world["B"]
    first = _post(served, _body(a, clock))
    later = _post(served, _body(b, clock, schedule=_run_at(clock, days=30)), key="later-" + "e" * 32)
    assert first.status_code == 200 and later.status_code == 200, (first.text, later.text)
    done, kept = first.json()["id"], later.json()["id"]
    entries = copy.deepcopy(_disk(root)["report_approvals"])
    assert cron_jobs.mark_job_run(done, True) is True  # the run is booked: a finished one-shot
    data = _disk(root)
    assert {job["id"]: job["state"] for job in data["jobs"]} == {done: "completed", kept: "scheduled"}
    assert data["report_approvals"] == entries
    assert ra.lookup_report_approval("default", done) is not None

    saves = _saves_recorded(root, monkeypatch)
    clock["now"] += timedelta(days=cron_jobs._completed_oneshot_retention_days() + 1)
    assert cron_jobs.get_due_jobs() == []
    assert saves, "the sweep saved nothing"
    first_save = saves[0]
    assert [job["id"] for job in first_save["jobs"]] == [kept]
    assert first_save["report_approvals"] == {kept: entries[kept]}  # the same write
    _stamps_kept(first_save, "sweep")
    assert ra.lookup_report_approval("default", done) is None
    assert ra.lookup_report_approval("default", kept) is not None


def test_untrusted_or_old_jobs_never_gain_approval_interrupted_saves_leave_original_or_one_version(
    world, root, served, scheduler, clock, monkeypatch,
):
    """Points 13 and 14 (finding 2): each save path, interrupted just before
    the file is replaced, leaves the original file and no staged copy; run
    again, it leaves one complete new version with every receipt and mark."""
    a, b = world["A"], world["B"]
    created = _post(served, _body(a, clock))
    assert created.status_code == 200, created.text
    first = created.json()["id"]
    real_replace = cron_jobs.atomic_replace
    hits: list = []
    armed = {"on": False}

    def interrupted(src, dst, *args, **kwargs):
        if armed["on"] and Path(dst).name == "jobs.json":
            hits.append(str(dst))
            raise OSError("interrupted before the replacement")
        return real_replace(src, dst, *args, **kwargs)

    monkeypatch.setattr(cron_jobs, "atomic_replace", interrupted)

    def one_complete_version(name: str) -> dict:
        data = ra.strict_loads(_jobs_file(root).read_text(encoding="utf-8"))
        assert set(data) - {"updated_at"} <= {"jobs", "report_approvals"}, name
        ids = [job["id"] for job in data["jobs"]]
        assert len(ids) == len(set(ids)) and set(data.get("report_approvals", {})) <= set(ids), name
        _stamps_kept(data, name)
        assert not list((root / "cron").glob(".jobs_*.tmp")), name
        return data

    def interrupted_then_whole(name, save):
        before = _jobs_file(root).read_bytes()
        hits.clear()
        armed["on"] = True
        try:
            outcome = save()
        except OSError:
            outcome = None
        finally:
            armed["on"] = False
        assert hits, name  # the save reached its replacement
        assert _jobs_file(root).read_bytes() == before, name  # the original, untouched
        assert not list((root / "cron").glob(".jobs_*.tmp")), name
        if hasattr(outcome, "status_code"):
            assert outcome.status_code == 400, (name, outcome.text)
            _no_private(outcome.text)
        outcome = save()
        assert _jobs_file(root).read_bytes() != before, name
        return outcome, one_complete_version(name)

    second_body = _body(b, clock, schedule=_run_at(clock, days=2))
    response, data = interrupted_then_whole(
        "approved create", lambda: _post(served, second_body, key="second-" + "f" * 32))
    assert response.status_code == 200, response.text
    second = response.json()["id"]
    entries = copy.deepcopy(data["report_approvals"])
    assert sorted(entries) == sorted([first, second])
    assert scheduler["registered"] == [first, second]

    for name, save in (("pause", lambda: cron_jobs.pause_job(first)),
                       ("resume", lambda: cron_jobs.resume_job(first))):
        _, data = interrupted_then_whole(name, save)
        assert data["report_approvals"] == entries, name
        assert ra.lookup_report_approval("default", first) is not None, name
    _, data = interrupted_then_whole("edit", lambda: cron_jobs.update_job(first, {"prompt": "An edited prompt."}))
    entries[first] = {"receipt": entries[first]["receipt"], "superseded": True}
    assert data["report_approvals"] == entries
    _, data = interrupted_then_whole("booking", lambda: cron_jobs.mark_job_run(second, True))
    assert data["report_approvals"] == entries
    assert ra.lookup_report_approval("default", second) is not None
    _, data = interrupted_then_whole("removal", lambda: cron_jobs.remove_job(second))
    assert [job["id"] for job in data["jobs"]] == [first]
    assert data["report_approvals"] == {first: entries[first]}

    # The last, exhausted-retry write: another writer replaces the file after
    # each of the five staged reads, so the save reaches its final write.
    base = _jobs_file(root).read_bytes()
    reads: list = []
    real_read = cron_jobs._approvals_for_write

    def sibling_writes_while_retrying(*args, **kwargs):
        result = real_read(*args, **kwargs)
        reads.append(len(reads))
        if len(reads) <= 5:
            staged = _jobs_file(root).with_name(".sibling.tmp")
            staged.write_bytes(base + b" " * len(reads))
            os.replace(staged, _jobs_file(root))
        return result

    monkeypatch.setattr(cron_jobs, "_approvals_for_write", sibling_writes_while_retrying)
    hits.clear()
    armed["on"] = True
    try:
        refused = _post(served, _body(a, clock, schedule=_run_at(clock, days=3)), key="third-" + "d" * 32)
    finally:
        armed["on"] = False
    assert refused.status_code == 400, refused.text
    assert len(reads) == 6 and len(hits) == 1  # the final write, interrupted
    assert _jobs_file(root).read_bytes() == base + b" " * 5  # the other writer's version, whole
    assert not list((root / "cron").glob(".jobs_*.tmp"))
    assert _disk(root)["report_approvals"] == {first: entries[first]}
    assert scheduler["registered"] == [first, second]


def test_untrusted_or_old_jobs_never_gain_approval_leaks_nothing_anywhere(
    world, root, runtime, served, scheduler, clock, monkeypatch, caplog,
):
    """Point 17 (finding 2): the receipt's distinctive values (its approver and
    definition digests) and the owner's password appear in no public job,
    error, history, prompt, tool result, provider payload, audit line, log or
    other file; the private names appear in none of them either, except a
    refusal naming the caller's own field. Only the store holds the receipt."""
    from fastapi.testclient import TestClient

    import run_agent

    caplog.set_level(logging.DEBUG)
    a, b = world["A"], world["B"]
    created = _post(served, _body(a, clock))
    assert created.status_code == 200, created.text
    job_id = created.json()["id"]
    receipt = _disk(root)["report_approvals"][job_id]["receipt"]
    values = (receipt["approver_ref"], receipt["definition_sha256"], served.password)
    texts = {"create": created.text}

    texts["conflict"] = _post(served, _body(a, clock, prompt="Another report.")).text
    texts["refused field"] = served.put(f"/api/cron/jobs/{job_id}?profile=default",
                                        json={"updates": {"receipt": receipt}}).text
    texts["invalid action"] = _post(served, _body(a, clock, approve_project_report=_approval(a, extra=1)),
                                    key="invalid-" + "e" * 32).text
    texts["stale action"] = _post(served, _body(a, clock, approve_project_report=_approval(a, lifecycle_revision=3)),
                                  key="stale-" + "e" * 32).text
    stranger = TestClient(web_server.app, base_url="https://fly-app.fly.dev")
    try:
        texts["stranger"] = _post(stranger, _body(a, clock)).text
    finally:
        stranger.close()
    texts["list"] = served.get("/api/cron/jobs?profile=default").text
    texts["list with link"] = served.get("/api/cron/jobs?profile=default&capabilities=automation_project").text
    texts["one"] = served.get(f"/api/cron/jobs/{job_id}?profile=default").text
    assert job_id in texts["list"] and job_id in texts["one"]

    clock["now"] = datetime.fromisoformat(receipt["run_at"]) + timedelta(seconds=1)
    record = _install_agent(monkeypatch, {job_id: _script(a["id"], b["id"])})
    sent = []  # each model call's whole provider payload, as the agent hands it over
    installed = run_agent.AIAgent

    class _Recorded(installed):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            respond = self._interruptible_api_call

            def recorded(api_kwargs, **extra):
                sent.append(json.dumps(api_kwargs, default=str, ensure_ascii=False))
                return respond(api_kwargs, **extra)

            self._interruptible_api_call = self._interruptible_streaming_api_call = recorded

    monkeypatch.setattr(run_agent, "AIAgent", _Recorded)
    [due] = cron_jobs.get_due_jobs()
    assert cron_scheduler.run_one_job(due) is True
    read_a, read_b = record["results"][job_id]
    _assert_reads_only(read_a, world, root, "A")
    assert _refused(read_b)
    for name in ("prompts", "systems", "texts", "results", "tools", "kwargs", "ephemeral"):
        texts["run " + name] = json.dumps(record.get(name), default=str, ensure_ascii=False)
    assert sent and scheduler["payloads"] and job_id in scheduler["payloads"][0]
    texts["provider payloads"] = "\n".join(sent)
    texts["scheduler payloads"] = "\n".join(scheduler["payloads"])
    texts["history"] = served.get("/api/cron/executions?profile=default").text
    texts["runs"] = served.get(f"/api/cron/jobs/{job_id}/runs?profile=default").text
    assert job_id in texts["history"]
    audit = root / "logs" / "dashboard-auth.log"
    assert audit.exists()
    texts["audit"] = audit.read_text(encoding="utf-8")
    texts["logs"] = caplog.text

    for name, text in texts.items():
        for value in values:
            assert value not in text, name
        if name != "refused field":  # that refusal names the caller's own field
            for private in _PRIVATE_NAMES:
                assert private not in text, (name, private)
    store = _jobs_file(root).resolve()
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.resolve() != store:
            raw = path.read_bytes()
            for value in values:
                assert value.encode("utf-8") not in raw, path


def test_untrusted_or_old_jobs_never_gain_approval_after_rollback_to_the_older_writer_shape(
    world, root, runtime, served, scheduler, clock, monkeypatch,
):
    """Point 17, rollback in isolation (finding 2): the store rewritten as the
    older writer writes it (only ``jobs`` and ``updated_at``) stays readable,
    editable and runnable with PR 699's schedule stamp, and proves nothing;
    later saves write no map and no receipt."""
    a, b = world["A"], world["B"]
    created = _post(served, _body(a, clock))
    assert created.status_code == 200, created.text
    job_id = created.json()["id"]
    data = _disk(root)
    older = {"jobs": data["jobs"], "updated_at": data.get("updated_at") or clock["now"].isoformat()}
    _jobs_file(root).write_text(json.dumps(older, indent=2, ensure_ascii=False), encoding="utf-8")
    [stored] = _disk(root)["jobs"]
    assert stored["scheduled_run_at"] == stored["next_run_at"] == stored["schedule"]["run_at"]
    assert ra.lookup_report_approval("default", job_id) is None

    job = cron_jobs.get_job(job_id)
    assert (job["project"], job["created_at"]) == (a["slug"], stored["created_at"])
    listed = served.get("/api/cron/jobs?profile=default")
    assert listed.status_code == 200 and job_id in listed.text
    for action in ("pause", "resume"):
        assert served.post(f"/api/cron/jobs/{job_id}/{action}?profile=default").status_code == 200, action
        after = _disk(root)
        assert set(after) == {"jobs", "updated_at"}, action
        _stamps_kept(after, action)
        assert ra.lookup_report_approval("default", job_id) is None, action
    assert after["jobs"][0]["scheduled_run_at"] == stored["schedule"]["run_at"]

    clock["now"] = datetime.fromisoformat(stored["schedule"]["run_at"]) + timedelta(seconds=1)
    record = _install_agent(monkeypatch, {job_id: _script(a["id"], b["id"])})
    [due] = cron_jobs.get_due_jobs()
    assert due["id"] == job_id
    assert cron_scheduler.run_one_job(due) is True
    read_a, read_b = record["results"][job_id]
    _assert_reads_only(read_a, world, root, "A")
    assert _refused(read_b)
    after = _disk(root)
    assert set(after) == {"jobs", "updated_at"}
    assert after["jobs"][0]["state"] == "completed"
    assert ra.lookup_report_approval("default", job_id) is None


def test_untrusted_or_old_jobs_never_gain_approval_ordinary_saves_keep_receipts_and_marks(
    world, root, served, scheduler, clock,
):
    """Points 14 and 23 (finding 2): saves made without the owner's action
    (ordinary and native creates, edits, pauses, resumes, a booking and
    removals of other jobs, and a pause of an approved one) keep every
    existing receipt and mark exactly, and add none."""
    a, b = world["A"], world["B"]
    first = _post(served, _body(a, clock))
    second = _post(served, _body(b, clock, schedule=_run_at(clock, days=2)), key="marked-" + "c" * 32)
    assert first.status_code == 200 and second.status_code == 200, (first.text, second.text)
    kept, marked = first.json()["id"], second.json()["id"]
    edited = served.put(f"/api/cron/jobs/{marked}?profile=default", json={"updates": {"prompt": "Edited."}})
    assert edited.status_code == 200, edited.text
    entries = copy.deepcopy(_disk(root)["report_approvals"])
    assert (entries[kept]["superseded"], entries[marked]["superseded"]) == (False, True)

    def unchanged(name: str) -> None:
        data = _disk(root)
        assert data["report_approvals"] == entries, name
        _stamps_kept(data, name)
        assert ra.lookup_report_approval("default", kept) is not None, name
        assert ra.lookup_report_approval("default", marked) is None, name

    ordinary = _post(served, _body(a, clock, approval=False), key="ordinary-" + "b" * 32)
    assert ordinary.status_code == 200, ordinary.text
    unchanged("ordinary create")
    other = _create_job(b["slug"])
    unchanged("native create")
    plain = ordinary.json()["id"]
    route = f"/api/cron/jobs/{plain}"
    for name, save in (
        ("edit", lambda: served.put(route + "?profile=default", json={"updates": {
            "name": "renamed", "prompt": "Other words.", "project": b["slug"]}})),
        ("pause", lambda: served.post(route + "/pause?profile=default")),
        ("resume", lambda: served.post(route + "/resume?profile=default")),
        ("approved pause", lambda: served.post(f"/api/cron/jobs/{kept}/pause?profile=default")),
        ("approved resume", lambda: served.post(f"/api/cron/jobs/{kept}/resume?profile=default")),
        ("store edit", lambda: cron_jobs.update_job(other["id"], {"deliver": "telegram"})),
        ("booking", lambda: cron_jobs.mark_job_run(other["id"], True)),
        ("removal", lambda: served.delete(route + "?profile=default")),
        ("store removal", lambda: cron_jobs.remove_job(other["id"])),
    ):
        outcome = save()
        if hasattr(outcome, "status_code"):
            assert outcome.status_code == 200, (name, outcome.text)
        else:
            assert outcome, name
        unchanged(name)
    assert sorted(job["id"] for job in _disk(root)["jobs"]) == sorted([kept, marked])
