"""Item 32G: exact read-only Kanban surface used by Raphael Workspace."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from hermes_cli import kanban_db as kb
from hermes_cli import owner_workspace as ow
from hermes_cli import projects_db as pdb
from hermes_cli.dashboard_auth import clear_providers, register_provider
from hermes_cli.dashboard_auth import token_auth
from plugins.dashboard_auth.raphael_workspace import (
    BOARD,
    PROJECT,
    WorkspaceReadTokenProvider,
    token_store,
)
from plugins.kanban.dashboard import plugin_api


@pytest.fixture
def workspace_surface(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb._INITIALIZED_PATHS.clear()
    monkeypatch.setattr(kb, "_pid_alive", lambda pid: int(pid or 0) == 4242)

    repo = tmp_path / "workspace-repo"
    repo.mkdir()
    with pdb.connect_closing() as conn:
        project_id = pdb.create_project(
            conn, name="Raphael Workspace", primary_path=str(repo)
        )
        assert pdb.get_project(conn, project_id).slug == PROJECT

    kb.create_board(BOARD, name="Raphael Workspace", project_id=project_id)
    kb.init_db(board=BOARD)
    conn = kb.connect(board=BOARD)
    try:
        ready_id = kb.create_task(
            conn,
            title="Ready work",
            assignee="coder",
            responsibility="B03",
            board=BOARD,
        )
        running_id = kb.create_task(
            conn, title="Running work", assignee="coder", board=BOARD
        )
        claimed = kb.claim_task(
            conn,
            running_id,
            claimer=f"{kb._claimer_id().split(':', 1)[0]}:worker",
        )
        assert claimed is not None and claimed.current_run_id is not None
        run_id = claimed.current_run_id
        conn.execute(
            "UPDATE tasks SET worker_pid = 4242 WHERE id = ?", (running_id,)
        )
        conn.execute(
            "UPDATE task_runs SET worker_pid = 4242 WHERE id = ?", (run_id,)
        )

        attachment_dir = kb.task_attachments_dir(ready_id, board=BOARD)
        attachment_dir.mkdir(parents=True, exist_ok=True)
        attachment_path = attachment_dir / "proof.txt"
        attachment_body = b"workspace proof\n"
        attachment_path.write_bytes(attachment_body)
        attachment_id = kb.add_attachment(
            conn,
            ready_id,
            filename="proof.txt",
            stored_path=str(attachment_path),
            content_type="text/plain",
            size=len(attachment_body),
            uploaded_by="test",
        )

        # A recommendation is owner-review authority, not ordinary work. It
        # must never leak into this work/task/count/attachment/run surface.
        recommendation_task_id = "t_recommendation_hidden"
        recommendation_run_id = 9001
        recommendation_attachment_id = 9001
        conn.execute(
            "INSERT INTO tasks "
            "(id, title, status, created_at, workspace_kind, task_kind, "
            "project_id, review_policy) "
            "VALUES (?, 'Hidden advice', 'review', 1, 'scratch', "
            "'capability_recommendation', ?, 'owner')",
            (recommendation_task_id, project_id),
        )
        conn.execute(
            "INSERT INTO task_runs (id, task_id, status, started_at) "
            "VALUES (?, ?, 'done', 1)",
            (recommendation_run_id, recommendation_task_id),
        )
        recommendation_path = (
            kb.task_attachments_dir(recommendation_task_id, board=BOARD)
            / "hidden.txt"
        )
        recommendation_path.parent.mkdir(parents=True, exist_ok=True)
        recommendation_path.write_bytes(b"hidden")
        conn.execute(
            "INSERT INTO task_attachments "
            "(id, task_id, filename, stored_path, content_type, size, created_at) "
            "VALUES (?, ?, 'hidden.txt', ?, 'text/plain', 6, 1)",
            (
                recommendation_attachment_id,
                recommendation_task_id,
                str(recommendation_path),
            ),
        )
        conn.commit()
        baseline_event_count = conn.execute(
            "SELECT COUNT(*) FROM task_events"
        ).fetchone()[0]
    finally:
        conn.close()

    profile_dir = home / "profiles" / "coder"
    profile_dir.mkdir(parents=True)
    (profile_dir / "config.yaml").write_text("profile: coder\n", encoding="utf-8")

    kb.create_board("other-board", name="Other")
    kb.init_db(board="other-board")
    other_conn = kb.connect(board="other-board")
    try:
        other_task_id = kb.create_task(other_conn, title="Other work", board="other-board")
        other_conn.execute(
            "INSERT INTO task_runs (id, task_id, status, started_at) "
            "VALUES (9999, ?, 'done', 1)",
            (other_task_id,),
        )
        other_file = kb.task_attachments_dir(
            other_task_id, board="other-board"
        ) / "other.txt"
        other_file.parent.mkdir(parents=True, exist_ok=True)
        other_file.write_bytes(b"other")
        other_conn.execute(
            "INSERT INTO task_attachments "
            "(id, task_id, filename, stored_path, content_type, size, created_at) "
            "VALUES (9999, ?, 'other.txt', ?, 'text/plain', 5, 1)",
            (other_task_id, str(other_file)),
        )
        other_conn.commit()
    finally:
        other_conn.close()

    token_dir = home / "workspace-token"
    token_dir.mkdir(mode=0o700)
    token_path = token_dir / "bearer"
    record = token_store.issue(out_path=token_path)
    bearer = token_path.read_text(encoding="utf-8").strip()

    clear_providers()
    token_auth.clear_token_routes()
    register_provider(WorkspaceReadTokenProvider())
    plugin_api._register_workspace_machine_routes()

    app = FastAPI()
    app.include_router(plugin_api.router, prefix="/api/plugins/kanban")

    @app.middleware("http")
    async def machine_auth(request, call_next):
        return await token_auth.token_auth_middleware(request, call_next)

    with TestClient(app) as client:
        yield {
            "home": home,
            "client": client,
            "headers": {"Authorization": f"Bearer {bearer}"},
            "bearer": bearer,
            "record": record,
            "project_id": project_id,
            "ready_id": ready_id,
            "running_id": running_id,
            "run_id": run_id,
            "attachment_id": attachment_id,
            "attachment_body": attachment_body,
            "other_task_id": other_task_id,
            "recommendation_task_id": recommendation_task_id,
            "recommendation_run_id": recommendation_run_id,
            "recommendation_attachment_id": recommendation_attachment_id,
            "baseline_event_count": baseline_event_count,
        }

    clear_providers()
    token_auth.clear_token_routes()
    kb._INITIALIZED_PATHS.clear()


def _get(surface, path: str, *, query: str = ""):
    return surface["client"].get(
        path + query,
        headers={**surface["headers"], "X-Forwarded-For": "203.0.113.10"},
    )


def test_exact_workspace_projection_is_current_scoped_and_read_only(workspace_surface):
    s = workspace_surface
    profiles = _get(s, "/api/plugins/kanban/profiles")
    assert profiles.status_code == 200
    assert set(profiles.json()) == {"profiles"}
    coder_profile = next(
        item for item in profiles.json()["profiles"] if item["name"] == "coder"
    )
    assert coder_profile == {"name": "coder", "description": ""}
    assert all(
        set(item) == {"name", "description"}
        for item in profiles.json()["profiles"]
    )

    project = _get(s, "/api/plugins/kanban/projects")
    assert project.status_code == 200
    assert project.json() == {
        "projects": [
            {"id": s["project_id"], "slug": PROJECT, "name": "Raphael Workspace"}
        ]
    }

    boards = _get(s, "/api/plugins/kanban/boards")
    assert boards.status_code == 200
    board_item = boards.json()["boards"][0]
    assert set(board_item) == {"slug", "name", "project_id", "counts", "total"}
    assert board_item["slug"] == BOARD
    assert board_item["project_id"] == s["project_id"]
    assert board_item["counts"]["ready"] == 1
    assert board_item["counts"]["running"] == 1
    assert board_item["counts"]["review"] == 0
    assert board_item["total"] == 2

    board = _get(s, "/api/plugins/kanban/board", query=f"?board={BOARD}")
    assert board.status_code == 200
    assert set(board.json()) == {"columns"}
    task_items = [
        task for column in board.json()["columns"] for task in column["tasks"]
    ]
    assert {task["id"] for task in task_items} == {s["ready_id"], s["running_id"]}
    assert all(
        set(task) == {
            "id", "title", "assignee_name", "responsibility", "updated_at", "event_revision",
            "review_state", "stopped_work", "parent_ids", "child_ids", "risk_tier", "risk_tier_raised",
        }
        for task in task_items
    )
    assert next(task for task in task_items if task["id"] == s["ready_id"])["responsibility"] == "B03"
    assert next(task for task in task_items if task["id"] == s["running_id"])["responsibility"] is None
    assert all(task["updated_at"].endswith("Z") for task in task_items)
    assert all(type(task["event_revision"]) is int and task["event_revision"] > 0 for task in task_items)
    assert all(type(task["parent_ids"]) is list for task in task_items)
    assert all(type(task["child_ids"]) is list for task in task_items)

    workers = _get(
        s, "/api/plugins/kanban/workers/active", query=f"?board={BOARD}"
    )
    assert workers.status_code == 200
    assert workers.json() == {
        "workers": [
            {
                "profile": "coder",
                "task_title": "Running work",
                "started_at": workers.json()["workers"][0]["started_at"],
            }
        ]
    }
    assert type(workers.json()["workers"][0]["started_at"]) is int

    assignees = _get(s, "/api/plugins/kanban/assignees", query=f"?board={BOARD}")
    assert assignees.status_code == 200
    coder = next(item for item in assignees.json()["assignees"] if item["name"] == "coder")
    assert set(coder) == {"name", "on_disk", "counts"}
    assert coder["on_disk"] is True
    assert coder["counts"] == {"ready": 1, "running": 1}

    task = _get(
        s,
        f"/api/plugins/kanban/tasks/{s['running_id']}",
        query=f"?board={BOARD}",
    )
    assert task.status_code == 200
    assert task.json() == {"runs": [s["run_id"]]}

    attachments = _get(
        s,
        f"/api/plugins/kanban/tasks/{s['ready_id']}/attachments",
        query=f"?board={BOARD}",
    )
    assert attachments.status_code == 200
    item = attachments.json()["attachments"][0]
    assert set(item) == {"id", "filename", "media_type", "size", "created_at", "source_attachment_id"}
    assert item["id"] == s["attachment_id"]
    assert item["created_at"].endswith("Z")

    run = _get(
        s, f"/api/plugins/kanban/runs/{s['run_id']}", query=f"?board={BOARD}"
    )
    assert run.status_code == 200
    assert set(run.json()["run"]) == {"started_at", "finished_at", "receipt"}
    assert run.json()["run"]["receipt"] == {
        "outcome": "running",
        "summary": "Work is still in progress.",
        "external_effect": {
            "state": "unknown",
            "summary": (
                "This record does not confirm whether an external service changed."
            ),
        },
        "runtime": {
            "state": "unknown",
            "summary": "This record does not contain an authoritative model route.",
        },
        "cost": {
            "state": "unknown",
            "summary": "This record does not contain an authoritative cost.",
        },
        "evidence": {"state": "available", "kind": "project_activity"},
    }
    assert run.json()["run"]["started_at"].endswith("Z")
    assert run.json()["run"]["finished_at"] is None

    attachment = _get(
        s,
        f"/api/plugins/kanban/attachments/{s['attachment_id']}",
        query=f"?board={BOARD}",
    )
    assert attachment.status_code == 200
    assert attachment.content == s["attachment_body"]
    assert set(attachment.headers) == {
        "content-type", "content-length", "content-disposition", "cache-control"
    }
    assert attachment.headers["content-type"] == "text/plain"
    assert attachment.headers["cache-control"] == "no-store"

    conn = kb.connect(board=BOARD)
    try:
        assert conn.execute("SELECT COUNT(*) FROM task_events").fetchone()[0] == s[
            "baseline_event_count"
        ]
    finally:
        conn.close()

    audit_text = (s["home"] / "logs" / "dashboard-auth.log").read_text(
        encoding="utf-8"
    )
    assert s["bearer"] not in audit_text
    entries = [json.loads(line) for line in audit_text.splitlines()]
    request_entries = [entry for entry in entries if entry.get("credential_id") == s["record"].token_id]
    assert request_entries
    assert all(entry.get("ip") != "203.0.113.10" for entry in request_entries)
    assert all("secret" not in json.dumps(entry).lower() for entry in request_entries)


def test_native_project_response_projects_an_unsafe_project_name(workspace_surface):
    """This builder only ever serves the owner reader, so it always projects.

    Unlike the board/worker titles, the native Project response has no
    interactive caller to preserve a raw shape for — a browser falls through
    to the ordinary handler — so the name is sanitized, credential-masked and
    bounded at 160 code points unconditionally, with no capability to ask for.
    """
    s = workspace_surface
    zero_width, annotation_anchor = chr(0x200B), chr(0xFFF9)
    unsafe = (
        f"Rap{zero_width}hael\x00 \x1b[31mWorkspace{annotation_anchor}"
        " https://deploy:hunter2verylongpassword@git.example.com/repo.git"
    )
    with pdb.connect_closing() as conn:
        conn.execute(
            "UPDATE projects SET name = ? WHERE id = ?", (unsafe, s["project_id"])
        )
        conn.commit()

    project = _get(s, "/api/plugins/kanban/projects")

    assert project.status_code == 200
    assert project.json() == {
        "projects": [{
            "id": s["project_id"],
            "slug": PROJECT,
            "name": "This project has a name Raphael cannot show here.",
        }]
    }
    name = project.json()["projects"][0]["name"]
    assert name == ow.owner_project_name(unsafe)
    # Asserted on the string, not on serialized JSON, which would render a
    # NUL as an escape and pass whether or not the control survived.
    for forbidden in (
        "hunter2verylongpassword", "\x00", "\x1b", zero_width, annotation_anchor,
    ):
        assert forbidden not in name


def test_native_boards_response_projects_an_unsafe_board_name(workspace_surface):
    """The board's display name is stored text and gets the same projection.

    ``/boards`` served this builder's ``meta["name"]`` straight off the board
    metadata file, which ordinary board creation and rename write — so an
    escape sequence, an invisible reordering character or a URL credential in
    a board name reached the owner reader verbatim.
    """
    s = workspace_surface
    zero_width, right_to_left_mark = chr(0x200B), chr(0x200F)
    unsafe = (
        f"Rap{zero_width}hael\x00 \x1b[31mBoard{right_to_left_mark}"
        " https://deploy:hunter2verylongpassword@git.example.com/repo.git"
    )
    kb.write_board_metadata(BOARD, name=unsafe)

    boards = _get(s, "/api/plugins/kanban/boards")

    assert boards.status_code == 200
    board_item = boards.json()["boards"][0]
    assert board_item["slug"] == BOARD
    assert (
        board_item["name"]
        == "This project has a name Raphael cannot show here."
    )
    assert board_item["name"] == ow.owner_project_name(unsafe)
    for forbidden in (
        "hunter2verylongpassword", "\x00", "\x1b",
        zero_width, right_to_left_mark,
    ):
        assert forbidden not in board_item["name"]


def test_owner_title_capability_projects_board_and_worker_titles(workspace_surface):
    s = workspace_surface
    raw_ready = "B03 — db.password=hunter2verylongpassword"
    raw_running = (
        'R07: curl -H "Authorization: Bearer sk-abcdef1234567890"'
    )
    conn = kb.connect(board=BOARD)
    try:
        conn.execute(
            "UPDATE tasks SET title = ? WHERE id = ?", (raw_ready, s["ready_id"])
        )
        conn.execute(
            "UPDATE tasks SET title = ? WHERE id = ?",
            (raw_running, s["running_id"]),
        )
        conn.commit()
    finally:
        conn.close()

    query = (
        f"?board={BOARD}&capabilities="
        f"{plugin_api.WORKSPACE_OWNER_TITLES_CAPABILITY}"
    )
    board = _get(s, "/api/plugins/kanban/board", query=query)
    workers = _get(s, "/api/plugins/kanban/workers/active", query=query)

    assert board.status_code == 200
    assert workers.status_code == 200
    task_titles = {
        task["id"]: task["title"]
        for column in board.json()["columns"]
        for task in column["tasks"]
    }
    assert task_titles == {
        s["ready_id"]: ow.owner_title(raw_ready),
        s["running_id"]: ow.owner_title(raw_running),
    }
    assert workers.json()["workers"][0]["task_title"] == ow.owner_title(
        raw_running
    )
    serialized = json.dumps({"board": board.json(), "workers": workers.json()})
    assert "hunter2verylongpassword" not in serialized
    assert "sk-abcdef1234567890" not in serialized
    assert all(not title.startswith("B03") for title in task_titles.values())

    assert all(not title.startswith("R07") for title in task_titles.values())

    # No capability means the legacy response shape and semantics remain
    # unchanged for an older Workspace during a Hermes-first rollout.
    legacy = _get(s, "/api/plugins/kanban/board", query=f"?board={BOARD}")
    legacy_titles = {
        task["id"]: task["title"]
        for column in legacy.json()["columns"]
        for task in column["tasks"]
    }
    assert legacy_titles[s["ready_id"]] == raw_ready
    assert legacy_titles[s["running_id"]] == raw_running


def test_owner_worker_projection_omits_a_recorded_run_without_live_process_proof(
    workspace_surface, monkeypatch,
):
    s = workspace_surface
    monkeypatch.setattr(kb, "_pid_alive", lambda _pid: False)
    query = (
        f"?board={BOARD}&capabilities="
        f"{plugin_api.WORKSPACE_OWNER_TITLES_CAPABILITY}"
    )

    workers = _get(s, "/api/plugins/kanban/workers/active", query=query)

    assert workers.status_code == 200
    assert workers.json() == {"workers": []}


def _machine_audit_entries(surface) -> list[dict]:
    log = surface["home"] / "logs" / "dashboard-auth.log"
    if not log.exists():
        return []
    return [
        entry
        for entry in (
            json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()
        )
        if entry.get("source") == "raphael-workspace-machine"
    ]


def test_capability_read_is_audited_from_the_validated_query(workspace_surface):
    """The audit records the granted board and a fixed capability marker.

    The capability parameter is part of an admitted query, not a reason to
    stop recording which board was asked for, and what gets recorded is this
    module's own constant — never a value echoed back out of the query.
    """
    s = workspace_surface
    capability = plugin_api.WORKSPACE_OWNER_TITLES_CAPABILITY

    before = len(_machine_audit_entries(s))
    assert _get(
        s,
        "/api/plugins/kanban/board",
        query=f"?board={BOARD}&capabilities={capability}",
    ).status_code == 200
    granted = _machine_audit_entries(s)[before:]
    assert granted and all(
        entry["decision"] == "allow"
        and entry["requested_board"] == BOARD
        and entry["applied_capability"] == capability
        for entry in granted
    )

    # A legacy call names no capability, so none is recorded — the board it
    # asked for still is.
    before = len(_machine_audit_entries(s))
    assert _get(
        s, "/api/plugins/kanban/board", query=f"?board={BOARD}"
    ).status_code == 200
    legacy = _machine_audit_entries(s)[before:]
    assert legacy and all(
        entry["decision"] == "allow"
        and entry["requested_board"] == BOARD
        and entry["applied_capability"] is None
        for entry in legacy
    )

    # A rejected capability is admitted nowhere: not into the response, not
    # into the audit record, and not as a board this caller asked for.
    before = len(_machine_audit_entries(s))
    assert _get(
        s,
        "/api/plugins/kanban/board",
        query=f"?board={BOARD}&capabilities={capability},run_task_context",
    ).status_code == 400
    denied = _machine_audit_entries(s)[before:]
    assert denied and all(
        entry["decision"] == "deny"
        and entry["requested_board"] is None
        and entry["applied_capability"] is None
        for entry in denied
    )
    assert all(
        "run_task_context" not in json.dumps(entry) for entry in _machine_audit_entries(s)
    )


@pytest.mark.parametrize(
    ("path", "query"),
    [
        ("/api/plugins/kanban/profiles", "?extra=1"),
        ("/api/plugins/kanban/projects", "?extra=1"),
        ("/api/plugins/kanban/boards", "?include_archived=false"),
        ("/api/plugins/kanban/board", ""),
        ("/api/plugins/kanban/board", "?board=other-board"),
        ("/api/plugins/kanban/board", f"?board={BOARD}&extra=1"),
        ("/api/plugins/kanban/board", f"?board={BOARD}&board={BOARD}"),
        ("/api/plugins/kanban/board", f"?board={BOARD}&capabilities=unknown"),
        # The /v1 receipt-snapshot capability is a different contract on a
        # different surface and is never admitted here.
        ("/api/plugins/kanban/board", f"?board={BOARD}&capabilities=run_task_context"),
        # A repeated capability has no single admitted value, in either order.
        (
            "/api/plugins/kanban/board",
            f"?board={BOARD}"
            f"&capabilities={plugin_api.WORKSPACE_OWNER_TITLES_CAPABILITY}"
            "&capabilities=unknown",
        ),
        (
            "/api/plugins/kanban/board",
            f"?board={BOARD}&capabilities=unknown"
            f"&capabilities={plugin_api.WORKSPACE_OWNER_TITLES_CAPABILITY}",
        ),
        (
            "/api/plugins/kanban/assignees",
            f"?board={BOARD}&capabilities="
            f"{plugin_api.WORKSPACE_OWNER_TITLES_CAPABILITY}",
        ),
    ],
)
def test_query_contract_fails_closed(workspace_surface, path, query):
    response = _get(workspace_surface, path, query=query)
    assert response.status_code == 400
    assert response.json() == {"detail": "Bad Request"}


@pytest.mark.parametrize(
    "path",
    [
        "/api/plugins/kanban/tasks/{other_task_id}",
        "/api/plugins/kanban/tasks/{other_task_id}/attachments",
        "/api/plugins/kanban/attachments/9999",
        "/api/plugins/kanban/runs/9999",
    ],
)
def test_cross_board_objects_are_indistinguishable_from_missing(workspace_surface, path):
    s = workspace_surface
    response = _get(
        s,
        path.format(other_task_id=s["other_task_id"]),
        query=f"?board={BOARD}",
    )
    assert response.status_code == 404
    assert response.json() == {"detail": "Not Found"}


@pytest.mark.parametrize(
    "path",
    [
        "/api/plugins/kanban/tasks/{recommendation_task_id}",
        "/api/plugins/kanban/tasks/{recommendation_task_id}/attachments",
        "/api/plugins/kanban/attachments/{recommendation_attachment_id}",
        "/api/plugins/kanban/runs/{recommendation_run_id}",
    ],
)
def test_recommendation_objects_are_indistinguishable_from_missing(
    workspace_surface, path
):
    s = workspace_surface
    response = _get(s, path.format(**s), query=f"?board={BOARD}")
    assert response.status_code == 404
    assert response.json() == {"detail": "Not Found"}


def test_attachment_metadata_is_sanitized(workspace_surface):
    s = workspace_surface
    conn = kb.connect(board=BOARD)
    try:
        conn.execute(
            "UPDATE task_attachments SET filename = ?, content_type = ? "
            "WHERE id = ?",
            ("../../unsafe\nfür.txt", "text/html\r\nX-Injected: yes", s["attachment_id"]),
        )
        conn.commit()
    finally:
        conn.close()

    metadata = _get(
        s,
        f"/api/plugins/kanban/tasks/{s['ready_id']}/attachments",
        query=f"?board={BOARD}",
    )
    assert metadata.status_code == 200
    item = metadata.json()["attachments"][0]
    assert item["filename"] == "unsafe_für.txt"
    assert item["media_type"] == "application/octet-stream"

    download = _get(
        s,
        f"/api/plugins/kanban/attachments/{s['attachment_id']}",
        query=f"?board={BOARD}",
    )
    assert download.status_code == 200
    assert download.headers["content-type"] == "application/octet-stream"
    assert download.headers["content-disposition"] == (
        'attachment; filename="unsafe_f_r.txt"'
    )
    # The dashboard route sends the English form only.
    assert "x-file-name" not in download.headers


@pytest.mark.parametrize(
    "path",
    [
        "/api/plugins/kanban/attachments/not-an-integer",
        "/api/plugins/kanban/runs/not-an-integer",
    ],
)
def test_typed_path_rejections_are_strictly_audited(workspace_surface, path):
    s = workspace_surface
    response = _get(s, path, query=f"?board={BOARD}")
    assert response.status_code == 422

    entries = [
        json.loads(line)
        for line in (s["home"] / "logs" / "dashboard-auth.log")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert any(
        entry.get("credential_id") == s["record"].token_id
        and entry.get("reason") == "downstream_rejected"
        and entry.get("status") == 422
        for entry in entries
    )


def test_interactive_and_session_bearer_paths_remain_interactive(workspace_surface):
    s = workspace_surface
    for headers in ({}, {"Authorization": "Bearer dashboard-session"}):
        response = s["client"].get(
            f"/api/plugins/kanban/board?board={BOARD}", headers=headers
        )
        assert response.status_code == 200
        assert {"columns", "tenants", "assignees", "latest_event_id", "now"} <= set(
            response.json()
        )


def test_revocation_is_effective_on_the_next_request(workspace_surface):
    s = workspace_surface
    assert _get(s, "/api/plugins/kanban/projects").status_code == 200
    token_store.revoke(s["record"].token_id)
    response = _get(s, "/api/plugins/kanban/projects")
    assert response.status_code == 401
    assert response.json() == {"error": "unauthenticated", "detail": "Unauthorized"}


def test_a_mismatched_binding_is_an_authority_failure_not_an_absence(
    workspace_surface,
):
    """Both halves of the grant still exist; only their binding disagrees. A 404
    there told the owner their Project does not exist."""
    s = workspace_surface
    kb.write_board_metadata(BOARD, project_id="p_wrong")
    response = _get(s, "/api/plugins/kanban/projects")
    assert response.status_code == 503
    assert response.json() == {"detail": "Service Unavailable"}


def test_a_project_row_with_no_board_is_an_authority_failure(workspace_surface):
    """Half the grant is gone and half is still there, which is not absence."""
    s = workspace_surface
    import shutil

    shutil.rmtree(kb.board_dir(BOARD))
    assert kb.board_exists(BOARD) is False
    response = _get(s, "/api/plugins/kanban/projects")
    assert response.status_code == 503
    assert response.json() == {"detail": "Service Unavailable"}


def test_a_board_with_no_project_row_is_an_authority_failure(workspace_surface):
    s = workspace_surface
    conn = pdb.connect()
    try:
        with ow.write_txn(conn):
            conn.execute("DELETE FROM projects")
    finally:
        conn.close()
    response = _get(s, "/api/plugins/kanban/projects")
    assert response.status_code == 503
    assert response.json() == {"detail": "Service Unavailable"}


def test_malformed_board_ownership_metadata_blocks_the_machine_read(
    workspace_surface,
):
    """A ``board.json`` that parses but publishes an unusable authority field is
    unread ownership, not verified ownership."""
    s = workspace_surface
    path = kb.board_metadata_path(BOARD)
    meta = json.loads(path.read_text(encoding="utf-8"))
    meta["dispatch_enabled"] = "yes"
    path.write_text(json.dumps(meta), encoding="utf-8")
    assert kb.read_board_metadata(BOARD)["ownership_verified"] is False
    response = _get(s, "/api/plugins/kanban/projects")
    assert response.status_code == 503
    assert response.json() == {"detail": "Service Unavailable"}


def test_process_path_overrides_cannot_widen_the_fixed_board(
    workspace_surface, monkeypatch
):
    s = workspace_surface
    monkeypatch.setenv(
        "HERMES_KANBAN_DB", str(kb.board_dir("other-board") / "kanban.db")
    )
    monkeypatch.setenv(
        "HERMES_KANBAN_ATTACHMENTS_ROOT",
        str(kb.board_dir("other-board") / "attachments"),
    )

    board = _get(s, "/api/plugins/kanban/board", query=f"?board={BOARD}")
    task_ids = {
        task["id"] for column in board.json()["columns"] for task in column["tasks"]
    }
    assert task_ids == {s["ready_id"], s["running_id"]}
    attachment = _get(
        s,
        f"/api/plugins/kanban/attachments/{s['attachment_id']}",
        query=f"?board={BOARD}",
    )
    assert attachment.content == s["attachment_body"]


# An existing board database that cannot be OPENED is not a board with no work
# on it. Answering an empty 200 (or a per-object 404) for it hands Workspace a
# complete, zero-task plan it can then plan against, so every machine read that
# touches board state must fail closed with 503 instead. A board file that is
# genuinely absent keeps its own, different answer.
def _break_board_open(monkeypatch):
    real_connect = plugin_api.sqlite3.connect

    def refuse(target, *args, **kwargs):
        if isinstance(target, str) and "kanban.db" in target:
            raise plugin_api.sqlite3.OperationalError("unable to open database file")
        return real_connect(target, *args, **kwargs)

    monkeypatch.setattr(plugin_api.sqlite3, "connect", refuse)


@pytest.mark.parametrize(
    "path",
    [
        "/api/plugins/kanban/board",
        "/api/plugins/kanban/boards",
        "/api/plugins/kanban/assignees",
        "/api/plugins/kanban/workers/active",
        "/api/plugins/kanban/tasks/{ready_id}",
        "/api/plugins/kanban/tasks/{ready_id}/attachments",
        "/api/plugins/kanban/attachments/{attachment_id}",
        "/api/plugins/kanban/runs/{run_id}",
    ],
)
def test_unreadable_board_is_unavailable_not_empty_or_missing(
    workspace_surface, monkeypatch, path
):
    s = workspace_surface
    board_query = "" if path.endswith("/boards") else f"?board={BOARD}"
    _break_board_open(monkeypatch)

    response = _get(s, path.format(**s), query=board_query)
    assert response.status_code == 503
    assert response.json() == {"detail": "Service Unavailable"}


def test_unreadable_board_read_is_audited_as_a_denied_read(
    workspace_surface, monkeypatch
):
    s = workspace_surface
    _break_board_open(monkeypatch)

    assert _get(
        s, "/api/plugins/kanban/board", query=f"?board={BOARD}"
    ).status_code == 503
    denials = [
        entry
        for entry in _machine_audit_entries(s)
        if entry.get("decision") == "deny" and entry.get("status") == 503
    ]
    assert denials and denials[-1]["reason"] == "read_unavailable"
    assert all("kanban.db" not in json.dumps(entry) for entry in denials)


def test_absent_board_database_still_projects_as_no_board_state(
    workspace_surface, monkeypatch
):
    """Absence keeps its own answer: an empty board, not an outage."""
    s = workspace_surface
    kb.kanban_db_path(BOARD).unlink()

    board = _get(s, "/api/plugins/kanban/board", query=f"?board={BOARD}")
    assert board.status_code == 200
    assert all(column["tasks"] == [] for column in board.json()["columns"])
    assert _get(
        s, f"/api/plugins/kanban/runs/{s['run_id']}", query=f"?board={BOARD}"
    ).status_code == 404


# ---------------------------------------------------------------------------
# Item 32TK: an existing Project must not disappear during an outage, and a
# storage fault behind an authorized attachment is not proven absence
# ---------------------------------------------------------------------------


def test_an_unreadable_projects_db_is_unavailable_not_a_missing_scope(
    workspace_surface, monkeypatch
):
    """Collapsing an open failure to an inactive scope made existing Projects
    disappear behind a 404 whenever projects.db could not be read."""
    s = workspace_surface
    real_connect = plugin_api.sqlite3.connect

    def refuse(target, *args, **kwargs):
        if isinstance(target, str) and "projects.db" in target:
            raise plugin_api.sqlite3.OperationalError("unable to open database file")
        return real_connect(target, *args, **kwargs)

    monkeypatch.setattr(plugin_api.sqlite3, "connect", refuse)

    response = _get(s, "/api/plugins/kanban/projects")
    assert response.status_code == 503
    assert response.json() == {"detail": "Service Unavailable"}


def test_an_absent_projects_db_still_projects_as_no_scope(workspace_surface):
    """Absence keeps its own answer."""
    s = workspace_surface
    pdb.projects_db_path().unlink()

    response = _get(s, "/api/plugins/kanban/projects")
    assert response.status_code == 404


def test_unreadable_board_ownership_is_unavailable_not_a_missing_scope(
    workspace_surface
):
    s = workspace_surface
    kb.board_metadata_path(BOARD).write_text("{not json", encoding="utf-8")

    response = _get(s, "/api/plugins/kanban/projects")
    assert response.status_code == 503
    assert response.json() == {"detail": "Service Unavailable"}


@pytest.mark.parametrize(
    "break_it", ["missing_file", "short_file", "trailing_bytes", "unreadable"],
)
def test_a_storage_fault_behind_an_authorized_attachment_is_not_a_404(
    workspace_surface, break_it
):
    """Once the authority row is found, "not found" is off the table: a short
    read, a size race or an I/O error is a fault, not proven absence."""
    s = workspace_surface
    conn = kb.connect(board=BOARD)
    try:
        stored = Path(
            conn.execute(
                "SELECT stored_path FROM task_attachments WHERE id = ?",
                (s["attachment_id"],),
            ).fetchone()["stored_path"]
        )
    finally:
        conn.close()

    if break_it == "missing_file":
        stored.unlink()
    elif break_it == "short_file":
        stored.write_bytes(s["attachment_body"][:2])
    elif break_it == "trailing_bytes":
        stored.write_bytes(s["attachment_body"] + b"extra")
    else:
        stored.chmod(0o000)

    try:
        response = _get(
            s,
            f"/api/plugins/kanban/attachments/{s['attachment_id']}",
            query=f"?board={BOARD}",
        )
    finally:
        if break_it == "unreadable":
            stored.chmod(0o600)

    assert response.status_code == 503
    assert response.json() == {"detail": "Service Unavailable"}


def test_an_attachment_id_with_no_row_is_still_indistinguishable_from_missing(
    workspace_surface
):
    """The adjacent success path: proven absence keeps its 404."""
    s = workspace_surface
    response = _get(
        s, "/api/plugins/kanban/attachments/987654", query=f"?board={BOARD}",
    )
    assert response.status_code == 404
    assert response.json() == {"detail": "Not Found"}
