"""An Automation can carry one optional link to a Project, held as its slug."""

import json

import pytest
from fastapi import HTTPException

from cron import jobs as cron_jobs
from hermes_cli import owner_workspace as ow
from hermes_cli import projects_db, web_server
from hermes_cli.web_models import CronJobCreate
from tools import approval

SESSION = "run_cron_project"


@pytest.fixture(autouse=True)
def _scheduler_registration(monkeypatch):
    class _Provider:
        def register_job(self, job):
            return None

    monkeypatch.setattr(
        "cron.scheduler_provider.resolve_cron_scheduler", lambda: _Provider()
    )


def _make_project(name: str = "Cron Link Project", key: str = "cron-link-1") -> dict:
    ctx = ow.OwnerContext(actor="default", profile="default", session=SESSION)
    approval.register_gateway_notify(SESSION, lambda data: None)
    import threading
    import time

    def approve():
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            with approval._lock:
                queue = approval._gateway_queues.get(SESSION)
                aid = queue[0].approval_id if queue else None
            if aid:
                approval.resolve_gateway_approval(SESSION, "once", approval_id=aid)
                return
            time.sleep(0.005)

    thread = threading.Thread(target=approve)
    thread.start()
    try:
        result = ow.bootstrap(ctx, idempotency_key=key, name=name, description="d")
    finally:
        thread.join()
        approval.unregister_gateway_notify(SESSION)
    assert result["ok"] is True
    with projects_db.connect_closing() as conn:
        project = projects_db.get_project(conn, result["project_id"])
    return {"id": result["project_id"], "slug": project.slug}


def _stored_jobs() -> list:
    path = cron_jobs._current_cron_store().jobs_file
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["jobs"] if isinstance(data, dict) else data


def _create(**fields):
    return web_server._create_cron_job_sync(
        CronJobCreate(prompt="say hi", schedule="every 1h", name="linked", **fields)
    )


def test_valid_slug_is_listed_only_when_capability_requested():
    project = _make_project()

    created = _create(project=project["slug"])
    assert created["project"] == project["slug"]
    assert _stored_jobs()[0]["project"] == project["slug"]

    with_cap = web_server._list_cron_jobs_sync("default", include_project=True)
    assert [job["project"] for job in with_cap] == [project["slug"]]

    without_cap = web_server._list_cron_jobs_sync("default")
    assert len(without_cap) == 1
    assert "project" not in without_cap[0]


def test_unknown_slug_is_refused_plainly_and_nothing_is_stored():
    _make_project()

    with pytest.raises(HTTPException) as excinfo:
        _create(project="no-such-project")

    assert 400 <= excinfo.value.status_code < 500
    detail = str(excinfo.value.detail)
    assert "project" in detail.lower()
    for leak in ("Traceback", "/", "Error(", "sqlite", ".db"):
        assert leak not in detail
    assert _stored_jobs() == []


def test_unknown_slug_with_no_projects_at_all_is_refused():
    with pytest.raises(HTTPException) as excinfo:
        _create(project="anything")
    assert 400 <= excinfo.value.status_code < 500
    assert _stored_jobs() == []


def test_archived_project_slug_is_refused():
    project = _make_project()
    with projects_db.connect_closing() as conn:
        assert projects_db.archive_project(conn, project["id"]) is True

    with pytest.raises(HTTPException) as excinfo:
        _create(project=project["slug"])

    assert 400 <= excinfo.value.status_code < 500
    assert _stored_jobs() == []


def test_job_created_without_project_is_unchanged():
    created = _create()
    assert "project" not in created

    stored = _stored_jobs()
    assert len(stored) == 1
    assert "project" not in stored[0]

    from starlette.testclient import TestClient

    listed = web_server._list_cron_jobs_sync("default")
    assert len(listed) == 1
    assert "project" not in listed[0]

    client = TestClient(web_server.app)
    headers = {web_server._SESSION_HEADER_NAME: web_server._SESSION_TOKEN}
    try:
        routed = client.get(
            "/api/cron/jobs?profile=default&capabilities=automation_project",
            headers=headers,
        )
    finally:
        client.close()
    assert routed.status_code == 200
    assert [job["id"] for job in routed.json()] == [listed[0]["id"]]
    assert all("project" not in job for job in routed.json())


def test_list_route_reads_the_capabilities_query_parameter():
    from starlette.testclient import TestClient

    project = _make_project()
    _create(project=project["slug"])
    client = TestClient(web_server.app)
    headers = {web_server._SESSION_HEADER_NAME: web_server._SESSION_TOKEN}
    try:
        plain = client.get("/api/cron/jobs?profile=default", headers=headers)
        asked = client.get(
            "/api/cron/jobs?profile=default&capabilities=other,automation_project",
            headers=headers,
        )
    finally:
        client.close()

    assert plain.status_code == 200
    assert all("project" not in job for job in plain.json())
    assert [job["project"] for job in asked.json()] == [project["slug"]]


_RECEIPT_ONLY = (
    "report_approvals", "receipt", "superseded", "schema_version", "job_id", "namespace",
    "actor", "approver_ref", "project_id", "slug", "project_created_at", "saved_at", "step",
    "required", "definition_sha256",
)


@pytest.fixture
def owner_client():
    """The real dashboard app behind its gate, signed in once as the one basic
    account with a disposable password."""
    import secrets

    from fastapi.testclient import TestClient

    import plugins.dashboard_auth.basic as basic
    from hermes_cli.dashboard_auth import clear_providers, register_provider

    password = secrets.token_urlsafe(18)
    state = web_server.app.state
    previous = {name: getattr(state, name, None) for name in ("bound_host", "bound_port", "auth_required")}
    clear_providers()
    register_provider(basic.BasicAuthProvider(
        username="owner", password_hash=basic.hash_password(password), secret=secrets.token_bytes(32),
    ))
    state.bound_host, state.bound_port, state.auth_required = "fly-app.fly.dev", 443, True
    client = TestClient(web_server.app, base_url="https://fly-app.fly.dev")
    login = client.post("/auth/password-login", json={
        "provider": "basic", "username": "owner", "password": password,
    })
    assert login.status_code == 200, login.text
    try:
        yield client
    finally:
        client.close()
        clear_providers()
        for name, value in previous.items():
            setattr(state, name, value)


def test_receipted_job_keeps_the_link_capability_and_hides_the_receipt(owner_client, monkeypatch):
    """Review round 1, finding 3 (facts points 3, 5 and 17): with a job the
    signed-in owner approved in the store, the optional link and the list
    answer keep their capability, and no answer carries the private map or any
    receipt field: the approved job answers with the same fields as an ordinary
    dated job saved through the same route."""
    import time
    from datetime import timedelta

    with monkeypatch.context() as clock:  # the Project predates the job by an hour
        backdated = int(time.time()) - 3600
        clock.setattr(projects_db, "_now", lambda: backdated)
        project = _make_project()
    run_at = (cron_jobs._hermes_now() + timedelta(days=1)).replace(microsecond=0).isoformat()
    body = {
        "prompt": "say hi", "schedule": run_at, "name": "linked", "project": project["slug"],
        "enabled_toolsets": ["project_steward"],
    }
    approved = owner_client.post(
        "/api/cron/jobs?profile=default", headers={"Idempotency-Key": "link-" + "a" * 32},
        json={**body, "approve_project_report": {
            "project_id": project["id"], "lifecycle_revision": 0,
            "step": "project_steward_snapshot", "required": True,
        }},
    )
    assert approved.status_code == 200, approved.text
    plain = owner_client.post(
        "/api/cron/jobs?profile=default", headers={"Idempotency-Key": "link-" + "b" * 32}, json=body,
    )
    assert plain.status_code == 200, plain.text
    recurring = _create(project=project["slug"])
    ids = [approved.json()["id"], plain.json()["id"], recurring["id"]]

    data = json.loads(cron_jobs._current_cron_store().jobs_file.read_text(encoding="utf-8"))
    assert list(data["report_approvals"]) == [ids[0]]
    receipt = data["report_approvals"][ids[0]]["receipt"]
    assert receipt["project_id"] == project["id"] and receipt["slug"] == project["slug"]

    with_cap = {job["id"]: job for job in web_server._list_cron_jobs_sync("default", include_project=True)}
    without_cap = {job["id"]: job for job in web_server._list_cron_jobs_sync("default")}
    assert [with_cap[job_id]["project"] for job_id in ids] == [project["slug"]] * 3
    assert sorted(without_cap) == sorted(ids)
    assert all("project" not in job for job in without_cap.values())
    routed_plain = owner_client.get("/api/cron/jobs?profile=default")
    routed_asked = owner_client.get("/api/cron/jobs?profile=default&capabilities=automation_project")
    one = owner_client.get(f"/api/cron/jobs/{ids[0]}?profile=default")
    assert routed_plain.status_code == routed_asked.status_code == one.status_code == 200
    assert all("project" not in job for job in routed_plain.json())
    assert {job["id"]: job["project"] for job in routed_asked.json()} == dict.fromkeys(ids, project["slug"])

    answers = {
        "create": (approved.json(), plain.json()),
        "list": (with_cap[ids[0]], with_cap[ids[1]]),
        "plain list": (without_cap[ids[0]], without_cap[ids[1]]),
        "routed": tuple({job["id"]: job for job in routed_asked.json()}[i] for i in ids[:2]),
        "one": (one.json(), owner_client.get(f"/api/cron/jobs/{ids[1]}?profile=default").json()),
    }
    for name, (receipted, ordinary) in answers.items():
        assert sorted(receipted) == sorted(ordinary), name
        assert not set(receipted) & set(_RECEIPT_ONLY), name
    texts = [approved.text, routed_plain.text, routed_asked.text, one.text,
             json.dumps(list(with_cap.values())), json.dumps(list(without_cap.values()))]
    for text in texts:
        for name in ("report_approvals", "approver_ref", "definition_sha256", "superseded",
                     receipt["approver_ref"], receipt["definition_sha256"], project["id"]):
            assert name not in text
