"""Item 32G: exact read-only Kanban surface used by Raphael Workspace."""
from __future__ import annotations

import builtins
import contextlib
import errno
import json
import os
import socket
import sys
from pathlib import Path

import pytest
import yaml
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
    assert (coder_profile["name"], coder_profile["description"]) == ("coder", "")
    assert "coder" in _report(profiles.json())
    assert all(
        set(item) == {"name", "description", "start"}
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


# --- The optional ``start`` block of the list of roles: what a role's work needs before it can
# start, and what the role can use now. Only the owner app's answer carries it. ---

PROFILES_PATH = "/api/plugins/kanban/profiles"
START_ENTRIES = ["needs_folder", "needs_machine", "machine", "viewer", "browser", "pdf"]
# Under settings that rule out no tool. It is also all that is known when no settings can be read,
# so each "no" here comes from a fixed rule.
TEAM_STARTS = {
    role: dict(zip(START_ENTRIES, values.split(), strict=True))
    for role, values in {
        "default": "no no no no no unknown",
        "raphael-planner": "unknown unknown unknown no no unknown",
        "raphael-business": "no no no no no unknown",
        "raphael-designer": "unknown unknown unknown unknown unknown unknown",
        "raphael-builder": "unknown unknown unknown no no unknown",
        "raphael-verifier": "unknown unknown unknown unknown unknown unknown",
        "raphael-claude-worker": "yes yes unknown unknown unknown unknown",
    }.items()
}
MACHINE_ROLES = set(TEAM_STARTS) - {"default", "raphael-business"}
TOOL_OF_ENTRY = {
    "machine": "raphael_sandbox_provision",
    "viewer": "kanban_view_image",
    "browser": "design_browser",
}
PINNED_IMAGE = "registry.private.example/build/worker@sha256:" + "a1" * 32
DENY_ALL = {"agent": {"disabled_toolsets": ["all"]}}


def _design(**changes) -> dict:
    return {
        "boards": [BOARD],
        "cdp_url": "http://browser.private.example:9222",
        "allowed_hosts": ["*.preview.private.example"],
        **changes,
    }


def _machine(**changes) -> dict:
    """The settings of the build machine, which the coordinator's file holds for the whole host."""
    return {"raphael": {"sandbox": {
        "image": PINNED_IMAGE, "domain": "machines.private.example", **changes}}}


def _save(home: Path, role: str, settings: dict | bytes) -> Path:
    """Write the settings file of ``role``. A dict replaces whole sections of settings that rule out
    none of the role's tools; bytes are the whole file."""
    if isinstance(settings, dict):
        settings = yaml.safe_dump({
            "platform_toolsets": {"cli": ["hermes-cli", "design_vision", "raphael_sandbox"]},
            "design_browser": _design(),
            **(_machine() if role == "default" else {}),
            **settings,
        }, allow_unicode=True).encode()
    path = (home if role == "default" else home / "profiles" / role) / "config.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(settings)
    return path


@pytest.fixture
def team(workspace_surface):
    """The seven roles on the board's setup, beside its own role ``coder``."""
    for role in TEAM_STARTS:
        _save(workspace_surface["home"], role, {})
    return workspace_surface


@pytest.fixture
def home(tmp_path, monkeypatch):
    """The seven roles alone, for what depends on no board and no request."""
    home = tmp_path / ".hermes"
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    for role in TEAM_STARTS:
        _save(home, role, {})
    return home


def _report(answer: dict | None = None) -> dict[str, dict]:
    """The ``start`` block of every role, each one well formed, in the owner app's answer or as the
    route builds it now."""
    rows = (answer or plugin_api._workspace_profiles_response())["profiles"]
    without = [row["name"] for row in rows if "start" not in row]
    assert not without, f"the report is missing for {without}"
    for row in rows:
        assert list(row["start"]) == START_ENTRIES
        assert set(row["start"].values()) <= {"yes", "no", "unknown"}
    return {row["name"]: row["start"] for row in rows}


def _ask(team: dict) -> dict:
    """The owner app's answer."""
    answer = _get(team, PROFILES_PATH)
    assert answer.status_code == 200
    return answer.json()


def _without_tools(role: str) -> dict:
    """The block of ``role`` when its settings deny every tool. What work needs stays the same."""
    return {**TEAM_STARTS[role], "machine": "no", "viewer": "no", "browser": "no"}


def test_every_role_reports_what_its_work_needs_and_what_it_can_use(team):
    from hermes_cli import profiles as profiles_mod

    planner = team["home"] / "profiles" / "raphael-planner" / "profile.yaml"
    planner.write_text("description: Shapes the plan.\n", encoding="utf-8")

    answer = _ask(team)
    # No rule names the role ``coder``, so what its work needs is not known.
    coder = dict(zip(START_ENTRIES, "unknown unknown no no no unknown".split(), strict=True))
    assert _report(answer) == {**TEAM_STARTS, "coder": coder}
    assert all(list(row) == ["name", "description", "start"] for row in answer["profiles"])
    kept = {row["name"]: row["description"] for row in answer["profiles"]}
    assert kept == {p.name: p.description or "" for p in profiles_mod.list_profiles()}
    assert kept["raphael-planner"] == "Shapes the plan."


def test_the_needs_match_what_the_board_asks_of_such_a_card(team, monkeypatch):
    """The board has no project here, so a card without files is a simple card with no folder."""
    from tools import kanban_tools

    report = _report(_ask(team))
    needs = {role: (start["needs_folder"], start["needs_machine"]) for role, start in report.items()}
    build = {"assignee": "raphael-claude-worker", "owned_paths": ["src/page.py"]}
    with contextlib.closing(kb.connect(board="other-board")) as conn:
        assert needs[build["assignee"]] == ("yes", "yes")
        assert kb._owner_plan_task_skills(**build) == ["running-build-work"]
        with pytest.raises(ValueError, match="worktree"):
            kb.create_task(conn, title="Build the page", board="other-board", **build)

        attaches = {role for role, need in needs.items() if need == ("no", "no")}
        assert attaches == {"default", "raphael-business"}
        for role in attaches:
            task_id = kb.create_task(conn, title="Write it up", assignee=role, board="other-board")
            claimed = kb.claim_task(conn, task_id)
            assert (claimed.workspace_kind, claimed.workspace_path) == ("scratch", None)
            monkeypatch.setenv("HERMES_KANBAN_BOARD", "other-board")
            monkeypatch.setenv("HERMES_KANBAN_TASK", task_id)
            monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(claimed.current_run_id))
            answer = json.loads(kanban_tools._handle_attach(
                {"filename": "outline.md", "content_text": "The workshop has three parts."}))
            assert "error" not in answer
            assert [a.filename for a in kb.list_attachments(conn, task_id)] == ["outline.md"]


def _tools_of_a_run(role_home: Path) -> set[str]:
    """The tools that the platform's own resolver gives a run of the role in ``role_home``."""
    import model_tools
    from agent.skill_utils import parse_config_string_list
    from hermes_cli.config import load_config
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    enabled = kb._resolve_worker_cli_toolsets(str(role_home))
    token = set_hermes_home_override(str(role_home))
    try:
        denied = parse_config_string_list(load_config()["agent"].get("disabled_toolsets"))
        return model_tools._select_tool_names(enabled, denied, True)
    finally:
        reset_hermes_home_override(token)


def _refused(role_home: Path) -> set[str]:
    """The entries that the platform itself refuses to a run of the role in ``role_home`` by its
    settings alone: the run gets no such tool, or the tool's own checks stop it before any contact.
    A placeholder stands for the key of the machine service. A connection is recorded and fails, and
    every name leads to one public address."""
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    from plugins.dashboard_auth.raphael_workspace import sandbox_dispatch
    from tools import design_access, design_browser_tool, url_safety
    from tools.design_url_policy import design_url_refusal

    given = _tools_of_a_run(role_home)
    refused = {entry for entry, tool in TOOL_OF_ENTRY.items() if tool not in given}
    tried: list = []

    def connect(address, *_args, **_kwargs):
        tried.append(address)
        raise OSError("a test opens no connection")

    public = (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0))
    token = set_hermes_home_override(str(role_home))
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(socket, "create_connection", connect)
            patch.setattr(socket, "getaddrinfo", lambda *_args, **_kwargs: [public])
            patch.setattr(url_safety, "_allow_private_resolved", True)
            patch.setattr(url_safety, "_cached_allow_private", False)
            patch.setenv("OPEN_SANDBOX_API_KEY", "placeholder")
            for name, value in (("TASK", "t_1"), ("RUN_ID", "1"), ("BOARD", BOARD)):
                patch.setenv(f"HERMES_KANBAN_{name}", value)

            try:
                sandbox_dispatch._resolve_connection()
            except sandbox_dispatch.SandboxDispatchError:
                refused.add("machine")

            design = design_browser_tool._design_config()
            # The gate finds no enabled board, or it goes on to the card, which is not there.
            gate = design_access.check_design_access(design)
            assert not gate.allowed
            no_view = gate.reason == design_access.NO_BOARDS
            pages = design_browser_tool._allowed_hosts(design)
            if role_home.name == design_access.BUILDER:
                own = design_access._builder_host(design, "t_1a2b3c4d", "wt/t_1a2b3c4d", None)
                no_view = no_view or own is None
                pages = [own] if own else []
            if no_view:
                refused |= {"viewer", "browser"}

            with pytest.raises((design_browser_tool._Unavailable, ValueError)):
                design_browser_tool._discover(design_browser_tool._configured_address(design))
            opens = [page for page in pages
                     if design_url_refusal(f"https://{page.replace('*', 't', 1)}/", pages) is None]
            if not tried or not opens:
                refused.add("browser")
    finally:
        reset_hermes_home_override(token)
    return refused


@pytest.mark.parametrize(("settings", "denied"), [
    pytest.param({}, "", id="nothing-denied"),
    pytest.param({"agent": {"disabled_toolsets": ["design_vision"]}}, "viewer browser", id="deny-list"),
    pytest.param(
        {"agent": {"disabled_toolsets": '["design_vision"]'}}, "viewer browser", id="deny-list-as-text"),
    pytest.param({"agent": {"disabled_toolsets": " raphael_sandbox "}}, "machine", id="one-denied-name"),
    pytest.param(DENY_ALL, "machine viewer browser", id="all-denied"),
    pytest.param({"agent": {"disabled_toolsets": []}}, "", id="empty-deny-list"),
    pytest.param({"agent": {"disabled_toolsets": 0}}, "", id="zero-for-the-deny-list"),
    pytest.param({"agent": {"disabled_toolsets": [-1, "d\u00e9sign", "design_vision\0"]}}, "",
                 id="deny-list-of-other-names"),
    pytest.param({"agent": None}, "", id="empty-agent-section"),
    pytest.param({"platform_toolsets": {"cli": ["all"]}}, "", id="wildcard"),
    pytest.param({"platform_toolsets": {"cli": ["*"]}, "agent": {"disabled_toolsets": ["design_vision"]}},
                 "viewer browser", id="denial-beats-wildcard"),
    # The machine's tool comes from a plugin, whose tools are on until the role's tools were saved.
    pytest.param({"platform_toolsets": {"cli": []}, "known_plugin_toolsets": {"cli": []}},
                 "viewer browser", id="empty-lists"),
    pytest.param({"platform_toolsets": None}, "viewer browser", id="missing-list"),
    pytest.param({"platform_toolsets": {"cli": "design_vision"}}, "viewer browser", id="text-for-a-list"),
    pytest.param({"platform_toolsets": {"cli": "${TOOLS}"}}, "viewer browser", id="reference-for-a-list"),
    pytest.param({
        "platform_toolsets": {"cli": [0, -1, "design_vision"]},
        "known_plugin_toolsets": {"cli": [0, -1, "caf\u00e9"]},
        "plugins": {"disabled": [0, -1, "raphael_workspace\0"]},
    }, "", id="lists-with-other-entries"),
    pytest.param({"platform_toolsets": {"cli": ["design_vision"]},
                  "known_plugin_toolsets": {"cli": ["raphael_sandbox"]}}, "machine", id="saved-without-it"),
    pytest.param({"known_plugin_toolsets": {"cli": ["raphael_sandbox"]}}, "", id="saved-with-it"),
    pytest.param({"plugins": {"disabled": ["raphael_workspace"]}}, "machine", id="plugin-off-by-name"),
    pytest.param({"platform_toolsets": {"cli": ["all"]},
                  "plugins": {"disabled": ["dashboard_auth/raphael_workspace"]}},
                 "machine", id="plugin-off-by-key-beats-wildcard"),
    pytest.param({"plugins": {"disabled": "raphael_workspace"}}, "", id="text-for-the-plugin-list"),
    # Such an entry makes the platform drop the whole list, so the plugin stays on.
    pytest.param({"plugins": {"disabled": ["raphael_workspace", {}]}}, "", id="plugin-list-with-a-section"),
    # A run whose list cannot be made out gets every tool, apart from the denied ones.
    pytest.param({"platform_toolsets": 7, **DENY_ALL}, "machine viewer browser",
                 id="denial-beats-a-section-of-another-type"),
    pytest.param({"platform_toolsets": {"cli": []}, "known_plugin_toolsets": "text"}, "",
                 id="empty-list-beside-a-section-of-another-type"),
])
def test_a_tool_that_a_run_of_the_role_does_not_get_is_no(home, settings, denied):
    """The report reads the tool sets itself, so it is held to the platform's own resolver."""
    role_home = _save(home, "raphael-designer", settings).parent
    start = _report()["raphael-designer"]
    assert [entry for entry in TOOL_OF_ENTRY if start[entry] == "no"] == denied.split()
    assert "yes" not in start.values()

    given = _tools_of_a_run(role_home)
    assert [entry for entry, tool in TOOL_OF_ENTRY.items() if tool not in given] == denied.split()


@pytest.mark.parametrize("settings", [
    {"platform_toolsets": {"cli": ["${TOOLS}"]}},
    {"agent": {"disabled_toolsets": ["${TOOLS}"]}},
    {"plugins": {"disabled": ["${TOOLS}"]}},
], ids=["given", "denied", "plugins-off"])
def test_a_setting_that_refers_to_the_environment_is_not_looked_up(home, monkeypatch, settings):
    """Sign-in data is kept there too. A setting that the report cannot see rules nothing out."""
    monkeypatch.setenv("TOOLS", "design_vision")
    _save(home, "raphael-designer", settings)
    assert _report() == TEAM_STARTS


def _refuse_reads(monkeypatch, *paths: Path) -> None:
    """Reading ``paths`` raises, as it would for a process without the right to read them."""
    real_open = builtins.open
    refused = {str(path) for path in paths}

    def guarded(file, *args, **kwargs):
        if str(file) in refused:
            raise PermissionError(errno.EACCES, "Permission denied", str(file))
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", guarded)


@pytest.mark.parametrize("broken", [
    pytest.param(b"platform_toolsets: [unclosed", id="broken-text"),
    pytest.param(b"- design_vision\n", id="a-list"),
    pytest.param(b"null\n", id="null"),
    pytest.param(b"agent: \xff\xfe\n", id="not-text"),
    pytest.param(b"agent: {}\0\n", id="nul-byte"),
    pytest.param({"agent": "text", "platform_toolsets": 7}, id="sections-of-another-type"),
    pytest.param({"known_plugin_toolsets": "text"}, id="plugin-section-of-another-type"),
    pytest.param("folder", id="a-folder-in-its-place"),
    pytest.param("refused", id="a-read-that-raises"),
])
def test_settings_that_cannot_be_read_leave_the_list_whole_and_prove_nothing(home, monkeypatch, broken):
    paths = {role: _save(home, role, DENY_ALL) for role in TEAM_STARTS}
    assert _report() == {role: _without_tools(role) for role in TEAM_STARTS}

    for role, path in paths.items():
        if broken == "folder":
            path.unlink()
            path.mkdir()
        elif broken != "refused":
            _save(home, role, broken)
    if broken == "refused":
        _refuse_reads(monkeypatch, *paths.values())
    # Neither the last good copy nor the defaults stand in: only the fixed rules still say no.
    assert _report() == TEAM_STARTS


@pytest.mark.parametrize("settings", [None, b"", b"# nothing set yet\n"], ids=["missing", "empty", "comment"])
def test_a_role_that_never_had_settings_has_no_picture_tools(home, settings):
    """That is not an unreadable file: the platform's defaults hold, and they leave the tools out."""
    path = _save(home, "raphael-designer", settings or b"")
    if settings is None:
        path.unlink()
    assert _report()["raphael-designer"] == {
        **TEAM_STARTS["raphael-designer"], "viewer": "no", "browser": "no"}


def test_unreadable_settings_of_the_host_leave_only_the_machine_open(home, monkeypatch):
    shared = _save(home, "default", _machine(image="worker:latest"))
    before = _report()
    assert {start["machine"] for start in before.values()} == {"no"}

    _refuse_reads(monkeypatch, shared)
    assert _report() == {
        role: {**start, "machine": "unknown" if role in MACHINE_ROLES else "no"}
        for role, start in before.items()
    }


def test_the_administrators_layer_counts_for_every_role(home, tmp_path, monkeypatch):
    from hermes_cli import managed_scope
    from tools import design_browser_tool

    layer = tmp_path / "administrator" / "config.yaml"
    layer.parent.mkdir()
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(layer.parent))
    managed_scope.invalidate_managed_cache()
    assert _report() == TEAM_STARTS
    layer.write_bytes(b"")
    assert _report() == TEAM_STARTS

    role_home = home / "profiles" / "raphael-designer"
    layer.write_text(yaml.safe_dump(DENY_ALL), encoding="utf-8")
    assert _report() == {role: _without_tools(role) for role in TEAM_STARTS}
    assert _tools_of_a_run(role_home).isdisjoint(TOOL_OF_ENTRY.values())
    # Its list takes the place of the role's own, and entries that name no tool set deny nothing.
    _save(home, "raphael-designer", DENY_ALL)
    others = {"agent": {"disabled_toolsets": [0, -1, "caf\u00e9", "all\0"]}}
    layer.write_text(yaml.safe_dump(others, allow_unicode=True), encoding="utf-8")
    assert _report() == TEAM_STARTS
    assert _tools_of_a_run(role_home) >= set(TOOL_OF_ENTRY.values())
    _save(home, "raphael-designer", {})
    layer.write_text(yaml.safe_dump(_machine(image="worker:latest")), encoding="utf-8")
    assert {start["machine"] for start in _report().values()} == {"no"}

    # The design tools read their section from the role's own file, so the layer does not reach it.
    layer.write_text(yaml.safe_dump({"design_browser": {"boards": []}}), encoding="utf-8")
    assert _report() == TEAM_STARTS
    assert design_browser_tool._design_config()["boards"] == [BOARD]

    # A run goes on with an older copy of a file that cannot be read. The copy holds what the
    # administrator set at that time, so what they set now is not certain there.
    assert _refused(role_home) == set()
    layer.write_text(yaml.safe_dump({**DENY_ALL, **_machine(protocol="ftp")}), encoding="utf-8")
    _save(home, "raphael-designer", b"agent: [unclosed")
    host_file = home / "config.yaml"
    readable = host_file.read_bytes()
    host_file.write_bytes(b"raphael: [unclosed")
    assert _report()["raphael-designer"] == TEAM_STARTS["raphael-designer"]
    assert _refused(role_home).isdisjoint({"machine"})
    assert _tools_of_a_run(role_home) >= set(TOOL_OF_ENTRY.values())
    # With the file of the host alone it is certain for the machine.
    host_file.write_bytes(readable)
    assert _report()["raphael-designer"] == {**TEAM_STARTS["raphael-designer"], "machine": "no"}
    assert "machine" in _refused(role_home)


@pytest.mark.parametrize("broken", [
    pytest.param(b"agent: [unclosed", id="broken-text"),
    pytest.param(b"- all\n", id="a-list"),
    pytest.param(b"agent: \xff\xfe\n", id="not-text"),
    pytest.param(b"agent: {}\0\n", id="nul-byte"),
    pytest.param("refused", id="a-read-that-raises"),
])
def test_an_unreadable_administrators_layer_proves_nothing(home, tmp_path, monkeypatch, broken):
    """The layer may take a denial back or add one, so a role's own denial is not enough either."""
    from hermes_cli import managed_scope

    layer = tmp_path / "administrator" / "config.yaml"
    layer.parent.mkdir()
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(layer.parent))
    managed_scope.invalidate_managed_cache()
    _save(home, "raphael-designer", DENY_ALL)
    assert _report() == {**TEAM_STARTS, "raphael-designer": _without_tools("raphael-designer")}

    layer.write_bytes(b"agent: {}\n" if broken == "refused" else broken)
    if broken == "refused":
        _refuse_reads(monkeypatch, layer)
    assert _report() == TEAM_STARTS
    # The design tools never read the layer, so what the role's own file says about them counts.
    _save(home, "raphael-designer", {"design_browser": _design(boards=[])})
    designer = {**TEAM_STARTS["raphael-designer"], "viewer": "no", "browser": "no"}
    assert _report() == {**TEAM_STARTS, "raphael-designer": designer}


def test_the_next_answer_follows_changed_settings(team):
    home, role = team["home"], "raphael-designer"
    open_start = TEAM_STARTS[role]
    assert _report(_ask(team))[role] == open_start

    path = _save(home, role, {"platform_toolsets": {"cli": ["raphael_sandbox", "design_audio_"]}})
    stamp = path.stat()
    assert _report(_ask(team))[role] == {**open_start, "viewer": "no", "browser": "no"}
    # The same length and the same time stamp: a copy kept in memory would not notice.
    _save(home, role, {"platform_toolsets": {"cli": ["raphael_sandbox", "design_vision"]}})
    os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    assert path.stat().st_size == stamp.st_size
    assert _report(_ask(team))[role] == open_start

    _save(home, "default", _machine(image="worker:latest"))
    assert _report(_ask(team))[role] == {**open_start, "machine": "no"}
    _save(home, "default", {})
    assert _report(_ask(team))[role] == open_start


@pytest.mark.parametrize("role", TEAM_STARTS)
def test_the_settings_of_one_role_never_change_the_report_of_another(home, role):
    _save(home, role, DENY_ALL)
    assert _report() == {**TEAM_STARTS, role: _without_tools(role)}
    _save(home, role, b"platform_toolsets: [unclosed")
    assert _report() == TEAM_STARTS

    for name in TEAM_STARTS:
        _save(home, name, {} if name == role else DENY_ALL)
    assert _report() == {**{name: _without_tools(name) for name in TEAM_STARTS}, role: TEAM_STARTS[role]}


@pytest.mark.parametrize(("image", "machine"), [
    pytest.param(PINNED_IMAGE, "unknown", id="pinned"),
    pytest.param(f" {PINNED_IMAGE}\n", "unknown", id="pinned-with-space-around"),
    pytest.param("${BUILD_IMAGE}", "unknown", id="a-reference"),
    pytest.param("registry.private.example/build/worker:latest", "no", id="a-tag"),
    pytest.param(PINNED_IMAGE[:-1], "no", id="a-short-fingerprint"),
    pytest.param("", "no", id="empty"),
    pytest.param(None, "no", id="null"),
    pytest.param(0, "no", id="zero"),
    pytest.param(-1, "no", id="negative"),
    pytest.param(PINNED_IMAGE.replace("build", "b\u00fcild"), "no", id="multibyte"),
    pytest.param(PINNED_IMAGE + "\0", "no", id="nul"),
])
def test_the_machine_follows_the_rule_for_the_approved_image(home, monkeypatch, image, machine):
    """A pinned image is no proof of a working machine, so the best answer stays unknown."""
    from plugins.dashboard_auth.raphael_workspace import sandbox_dispatch

    monkeypatch.setenv("BUILD_IMAGE", PINNED_IMAGE)
    monkeypatch.delenv("OPEN_SANDBOX_API_KEY", raising=False)
    _save(home, "default", _machine(image=image))
    report = _report()
    assert {role: report[role]["machine"] for role in MACHINE_ROLES} == dict.fromkeys(MACHINE_ROLES, machine)

    # The platform's own rule refuses the same images; past it, only the key is missing.
    with pytest.raises(sandbox_dispatch.SandboxDispatchError) as refusal:
        sandbox_dispatch._resolve_connection()
    assert (refusal.value.code in {"image_unconfigured", "image_not_pinned"}) == (machine == "no")


@pytest.mark.parametrize(("settings", "machine"), [
    pytest.param(_machine(), "unknown", id="an-address-and-no-protocol"),
    pytest.param({"raphael": {"sandbox": {"image": PINNED_IMAGE}}}, "no", id="address-missing"),
    pytest.param(_machine(domain=""), "no", id="address-empty"),
    pytest.param(_machine(domain=" \t"), "no", id="address-blank"),
    pytest.param(_machine(domain=None), "no", id="address-null"),
    pytest.param(_machine(domain=0), "no", id="address-zero"),
    # The platform's check takes any other text and goes on with it.
    pytest.param(_machine(domain=-1), "unknown", id="address-negative"),
    pytest.param(_machine(domain="b\u00fcro.example"), "unknown", id="address-multibyte"),
    pytest.param(_machine(domain="machines.example\0"), "unknown", id="address-nul"),
    pytest.param(_machine(domain="${MACHINE_HOST}"), "unknown", id="address-by-reference"),
    pytest.param(_machine(protocol=""), "unknown", id="protocol-empty"),
    pytest.param(_machine(protocol=None), "unknown", id="protocol-null"),
    pytest.param(_machine(protocol=0), "unknown", id="protocol-zero"),
    pytest.param(_machine(protocol="http"), "unknown", id="protocol-http"),
    pytest.param(_machine(protocol=" HTTPS\n"), "unknown", id="protocol-in-capitals-with-blanks"),
    pytest.param(_machine(protocol="${MACHINE_PROTOCOL}"), "unknown", id="protocol-by-reference"),
    pytest.param(_machine(protocol=" "), "no", id="protocol-blank"),
    pytest.param(_machine(protocol="ftp"), "no", id="protocol-wrong-word"),
    pytest.param(_machine(protocol=-1), "no", id="protocol-negative"),
    pytest.param(_machine(protocol="http\u00e9"), "no", id="protocol-multibyte"),
    pytest.param(_machine(protocol="https\0"), "no", id="protocol-nul"),
])
def test_the_machine_follows_the_rules_for_its_address_and_protocol(home, monkeypatch, settings, machine):
    """The platform refuses the same settings before any contact. One that it takes proves nothing."""
    monkeypatch.setenv("MACHINE_HOST", "machines.private.example")
    monkeypatch.setenv("MACHINE_PROTOCOL", "https")
    _save(home, "default", settings)
    report = _report()
    assert {role: report[role]["machine"] for role in MACHINE_ROLES} == dict.fromkeys(MACHINE_ROLES, machine)
    assert ("machine" in _refused(home / "profiles" / "raphael-designer")) == (machine == "no")


def test_the_image_of_the_host_comes_before_the_image_of_a_role(home):
    def machine(shared: dict | bytes | None, own: dict) -> str:
        settings = {"raphael": None, **shared} if isinstance(shared, dict) else shared or b""
        path = _save(home, "default", settings)
        if shared is None:
            path.unlink()
        role_home = _save(home, "raphael-builder", own).parent
        answer = _report()["raphael-builder"]["machine"]
        # The platform finds the same section for a run of the role.
        assert ("machine" in _refused(role_home)) == (answer == "no")
        return answer

    tag = _machine(image="worker:latest")
    assert machine(_machine(), tag) == "unknown"
    assert machine(tag, _machine()) == "no"
    # The section counts as a whole: a role's own address does not fill the gap.
    assert machine({"raphael": {"sandbox": {"image": PINNED_IMAGE}}}, _machine()) == "no"
    for section in ({}, None, "text"):
        assert machine({"raphael": {"sandbox": section}}, _machine()) == "no"
    # Settings from before the host had one image: the role's own section still counts.
    for shared in ({}, b"", None):
        assert machine(shared, _machine()) == "unknown"
        assert machine(shared, tag) == "no"
        assert machine(shared, {}) == "no"


@pytest.mark.parametrize(("design", "viewer", "browser"), [
    pytest.param(None, "no", "no", id="no-section"),
    pytest.param("text", "no", "no", id="text-for-the-section"),
    pytest.param(_design(boards=[]), "no", "no", id="no-boards"),
    pytest.param(_design(boards=BOARD), "no", "no", id="text-for-the-boards"),
    pytest.param(_design(boards=["", " ", 0, -1, None, "b\u00f6ard", "a\0b"]), "no", "no",
                 id="boards-without-a-valid-name"),
    pytest.param(_design(boards=[0, f" {BOARD.upper()} "]), "unknown", "unknown", id="one-valid-board"),
    pytest.param(_design(cdp_url=" "), "unknown", "no", id="no-browser-address"),
    pytest.param(_design(cdp_url=0), "unknown", "no", id="number-for-the-address"),
    pytest.param({key: value for key, value in _design().items() if key != "cdp_url"}, "unknown", "no",
                 id="address-missing"),
    pytest.param(_design(cdp_url=""), "unknown", "no", id="address-empty"),
    pytest.param(_design(cdp_url=-1), "unknown", "no", id="address-negative"),
    # Before it connects, the tool wants a scheme that it knows and a host.
    pytest.param(_design(cdp_url="b\u00fccher\0"), "unknown", "no", id="odd-text-for-the-address"),
    pytest.param(_design(cdp_url="127.0.0.1:9222"), "unknown", "no", id="number-without-a-scheme"),
    pytest.param(_design(cdp_url="localhost:9222"), "unknown", "no", id="name-without-a-scheme"),
    pytest.param(_design(cdp_url="ftp://browser.private.example"), "unknown", "no", id="another-scheme"),
    pytest.param(_design(cdp_url="http://"), "unknown", "no", id="scheme-without-a-host"),
    pytest.param(_design(cdp_url="http://[::1"), "unknown", "no", id="address-that-cannot-be-parsed"),
    # The tool reads its section as it stands, so a reference is text without a scheme.
    pytest.param(_design(cdp_url="${BROWSER_ADDRESS}"), "unknown", "no", id="address-by-reference"),
    # Python's HTTP client refuses these while it builds the request.
    pytest.param(_design(cdp_url="http://browser.example:port"), "unknown", "no", id="port-of-letters"),
    pytest.param(_design(cdp_url="http://user:word@browser.example"), "unknown", "no",
                 id="sign-in-read-as-a-port"),
    pytest.param(_design(cdp_url="http://my browser.example"), "unknown", "no", id="blank-in-the-host"),
    pytest.param(_design(cdp_url="http://browser\0.example"), "unknown", "no", id="nul-in-the-host"),
    pytest.param(_design(cdp_url="http://\u6d4f\u89c8\u5668.example"), "unknown", "no",
                 id="host-that-no-header-can-hold"),
    pytest.param(_design(cdp_url="http://browser.example/a b"), "unknown", "no", id="blank-in-the-path"),
    pytest.param(_design(cdp_url="http://browser.example/?q=\u00fc"), "unknown", "no",
                 id="multibyte-query"),
    # It tries to connect with these, so only a live check would tell.
    pytest.param(_design(cdp_url="https://browser.example"), "unknown", "unknown", id="https"),
    pytest.param(_design(cdp_url="ws://browser.example:9222"), "unknown", "unknown", id="ws"),
    pytest.param(_design(cdp_url="wss://browser.example/a/"), "unknown", "unknown", id="wss-with-a-path"),
    pytest.param(_design(cdp_url="HTTP://browser.example:9222"), "unknown", "unknown",
                 id="scheme-in-capitals"),
    pytest.param(_design(cdp_url=" http://browser.example:9222 \n"), "unknown", "unknown",
                 id="blanks-around-the-address"),
    pytest.param(_design(cdp_url="http://b\u00fccher.example:9222"), "unknown", "unknown",
                 id="multibyte-host"),
    pytest.param(_design(cdp_url="http://:9222"), "unknown", "unknown", id="port-without-a-host"),
    pytest.param(_design(cdp_url="http://browser.example:99999"), "unknown", "unknown",
                 id="port-out-of-range"),
    pytest.param({key: value for key, value in _design().items() if key != "allowed_hosts"}, "unknown",
                 "no", id="pages-missing"),
    pytest.param(_design(allowed_hosts="site.example"), "unknown", "no", id="text-for-the-pages"),
    pytest.param(_design(allowed_hosts=[]), "unknown", "no", id="no-allowed-pages"),
    pytest.param(_design(allowed_hosts=["", "*.", 0, -1, "a\0b.example"]), "unknown", "no",
                 id="allowed-pages-without-a-valid-name"),
    pytest.param(_design(allowed_hosts=["b\u00fccher.example"]), "unknown", "unknown",
                 id="multibyte-page-name"),
    # The address policy blocks some hosts always, whatever the list says.
    pytest.param(_design(allowed_hosts=["cloudflareinsights.com", "*.static.cloudflareinsights.com"]),
                 "unknown", "no", id="only-hosts-of-the-visitor-counter"),
    pytest.param(_design(allowed_hosts=["metadata.goog", "metadata.google.internal"]), "unknown", "no",
                 id="only-hosts-of-machine-data"),
    pytest.param(_design(allowed_hosts=["cloudflareinsights.com", "metadata.goog", "site.example"]),
                 "unknown", "unknown", id="blocked-hosts-beside-a-page"),
    pytest.param(_design(allowed_hosts=["notcloudflareinsights.com"]), "unknown", "unknown",
                 id="page-name-that-ends-like-a-blocked-one"),
    pytest.param(_design(allowed_hosts=["*.google.internal"]), "unknown", "unknown",
                 id="pages-beside-a-blocked-host"),
    pytest.param(_design(allowed_hosts=["*.metadata.goog"]), "unknown", "unknown",
                 id="pages-below-a-blocked-host"),
])
def test_viewer_and_browser_follow_the_design_settings_of_the_role(home, monkeypatch, design, viewer, browser):
    """The tools refuse the same settings themselves, before any contact."""
    monkeypatch.setenv("BROWSER_ADDRESS", "http://browser.private.example:9222")
    role_home = _save(home, "raphael-designer", {"design_browser": design}).parent
    start = _report()["raphael-designer"]
    assert (start["viewer"], start["browser"]) == (viewer, browser)
    assert _refused(role_home) == {entry for entry in TOOL_OF_ENTRY if start[entry] == "no"}


@pytest.mark.parametrize(("hosts", "viewer", "browser", "others"), [
    pytest.param(["*.preview.example"], "unknown", "unknown", "unknown", id="one-preview-address"),
    pytest.param(["*.preview.example", "site.example"], "unknown", "unknown", "unknown",
                 id="one-beside-a-plain-page"),
    pytest.param([0, -1, "*.b\u00fccher.example"], "unknown", "unknown", "unknown",
                 id="multibyte-preview-address"),
    pytest.param([], "no", "no", "no", id="no-pages"),
    pytest.param(["site.example"], "no", "no", "unknown", id="no-preview-address"),
    pytest.param(["*.preview.example", "*.other.example"], "no", "no", "unknown",
                 id="two-preview-addresses"),
    # The access check takes these as the one address, but no page below them can be opened.
    pytest.param(["*.pages.example/", "site.example"], "unknown", "no", "unknown",
                 id="preview-address-with-a-path"),
    pytest.param(["*.pages.example:443"], "unknown", "no", "no", id="preview-address-with-a-port"),
    pytest.param(["*.pages\0.example"], "unknown", "no", "no", id="nul-in-the-preview-address"),
    pytest.param(["*.cloudflareinsights.com", "site.example"], "unknown", "no", "unknown",
                 id="previews-below-the-visitor-counter"),
])
def test_the_coding_worker_sees_only_its_own_preview(home, hosts, viewer, browser, others):
    """Without one address for previews the design access rules leave the coding worker no page,
    while the designer and the verifier may still see the pages of the list."""
    expected = dict(TEAM_STARTS)
    for role, entries in {
        "raphael-claude-worker": {"viewer": viewer, "browser": browser},
        "raphael-designer": {"browser": others},
        "raphael-verifier": {"browser": others},
    }.items():
        _save(home, role, {"design_browser": _design(allowed_hosts=hosts)})
        expected[role] = {**TEAM_STARTS[role], **entries}
    assert _report() == expected
    for role in ("raphael-claude-worker", "raphael-designer"):
        refused = {entry for entry in TOOL_OF_ENTRY if expected[role][entry] == "no"}
        assert _refused(home / "profiles" / role) == refused


@pytest.mark.parametrize(("shared", "own", "ruled_out"), [
    pytest.param(_machine(image="${HIDDEN}", domain=""), {}, "machine", id="image-and-no-address"),
    pytest.param(_machine(image="${HIDDEN}", domain="${HIDDEN}", protocol="ftp"), {}, "machine",
                 id="image-and-address-and-a-wrong-protocol"),
    pytest.param(_machine(domain="${HIDDEN}", image="worker:latest"), {}, "machine",
                 id="address-and-an-image-not-pinned"),
    pytest.param({}, {"agent": {"disabled_toolsets": ["${HIDDEN}"]}, "design_browser": _design(boards=[])},
                 "viewer browser", id="denied-tools-and-no-board"),
    pytest.param({}, {"agent": {"disabled_toolsets": ["${HIDDEN}"]}, "design_browser": _design(cdp_url="")},
                 "browser", id="denied-tools-and-no-browser-address"),
    pytest.param({}, {"agent": {"disabled_toolsets": "${HIDDEN}"}, "platform_toolsets": {"cli": []}},
                 "viewer browser", id="denied-tools-and-tools-not-given"),
    pytest.param({}, {"agent": {"disabled_toolsets": ["${HIDDEN}", "design_vision"]}}, "viewer browser",
                 id="one-denied-tool-and-another"),
    pytest.param({}, {"platform_toolsets": {"cli": ["${HIDDEN}"]}, **DENY_ALL}, "machine viewer browser",
                 id="given-tools-and-all-denied"),
    pytest.param({}, {"plugins": {"disabled": ["${HIDDEN}", "raphael_workspace"]}}, "machine",
                 id="one-plugin-off-and-another"),
    pytest.param(_machine(image="worker:latest"), b"agent: [unclosed", "machine",
                 id="file-of-the-role-and-an-image-not-pinned"),
    pytest.param(_machine(domain=None), b"agent: [unclosed", "machine",
                 id="file-of-the-role-and-no-address"),
])
def test_a_rule_that_cannot_be_decided_hides_no_other(home, monkeypatch, shared, own, ruled_out):
    """The first part of each case is out of the report's sight. The second already says no."""
    # It would do as an image and as an address, and it names no tool.
    monkeypatch.setenv("HIDDEN", PINNED_IMAGE)
    _save(home, "default", shared)
    role_home = _save(home, "raphael-designer", own).parent
    ruled_out = set(ruled_out.split())
    assert _report()["raphael-designer"] == {
        **TEAM_STARTS["raphael-designer"], **dict.fromkeys(ruled_out, "no")}
    assert ruled_out <= _refused(role_home)


def test_a_text_of_denied_tools_with_a_reference_in_it_is_hidden_as_a_whole(home, monkeypatch):
    """The platform fills the reference in before it reads the text as a list, so the value can turn
    the list into one name that denies nothing."""
    monkeypatch.setenv("HIDDEN", "it's")
    denied = {"agent": {"disabled_toolsets": "['design_vision', '${HIDDEN}']"}}
    role_home = _save(home, "raphael-designer", denied).parent
    assert _report() == TEAM_STARTS
    assert _refused(role_home) == set()


def test_a_failed_check_leaves_one_line_for_each_entry_and_no_detail_in_the_log(home, caplog):
    """The error of the read names the file and quotes it."""
    _save(home, "raphael-designer", b"model: private-model-9\nplatform_toolsets: [private")
    assert _report() == TEAM_STARTS
    lines = [record.getMessage() for record in caplog.records if "raphael-designer" in record.getMessage()]
    assert len(lines) == len(TOOL_OF_ENTRY), lines
    details = ("private", "platform_toolsets", "config", str(home))
    assert [detail for detail in details if detail in caplog.text] == []


def test_the_answer_shows_no_private_detail(team, monkeypatch):
    monkeypatch.setenv("BUILD_IMAGE", "registry.private.example/hidden/image:7")
    private = {
        "model": {"default": "private-model-9", "provider": "private-provider", "api_key": "sk-private-1"},
        **_machine(image="${BUILD_IMAGE}", domain="machines.private.example",
                   api_key_file="/etc/private/machine-key"),
    }
    details = {
        "private", "sk-", "image", "sandbox", "design_vision", "9222", BOARD, "BUILD_IMAGE", "config",
        str(team["home"]), team["home"].name, "/",
    }
    # The error of a failed read names the file and quotes it, and the list still arrives.
    for settings in (private, b"model: private-model-9\nplatform_toolsets: [private"):
        for role in TEAM_STARTS:
            _save(team["home"], role, settings)
        answer = _ask(team)
        assert set(_report(answer)) == {*TEAM_STARTS, "coder"}
        assert sorted(detail for detail in details if detail in json.dumps(answer)) == []


def test_the_answer_for_the_operator_dashboard_stays_as_it_was(team):
    from hermes_cli import profiles as profiles_mod

    _save(team["home"], "raphael-planner", {"model": {"default": "model-9", "provider": "provider-9"}})
    _report(_ask(team))  # The owner app's answer carries the report.
    answer = team["client"].get(PROFILES_PATH, headers={})
    assert answer.status_code == 200
    rows = answer.json()["profiles"]
    assert rows == [
        {
            "name": p.name, "is_default": p.is_default, "model": p.model or "",
            "provider": p.provider or "", "description": p.description or "",
            "description_auto": p.description_auto, "skill_count": p.skill_count,
        }
        for p in profiles_mod.list_profiles()
    ]
    assert [row["model"] for row in rows if row["name"] == "raphael-planner"] == ["model-9"]


_WATCHED: list[list] = []  # The list that takes the events now; an audit hook cannot be removed.
_HOOKED: list[bool] = []


@contextlib.contextmanager
def _audited():
    """Every file, network and process step of the block, as the interpreter reports it."""
    if not _HOOKED:
        sys.addaudithook(lambda event, args: _WATCHED and _WATCHED[-1].append((event, args)))
        _HOOKED.append(True)
    events: list = []
    _WATCHED.append(events)
    try:
        yield events
    finally:
        _WATCHED.clear()


def test_reading_the_report_changes_nothing_and_asks_nobody(home, monkeypatch):
    from hermes_cli import tools_config
    from plugins.dashboard_auth.raphael_workspace import sandbox_dispatch

    key_file = home / "machine-key"
    _save(home, "default", _machine(domain="machines.private.example", api_key_file=str(key_file)))
    sign_in = [key_file]
    for role in TEAM_STARTS:
        role_home = home if role == "default" else home / "profiles" / role
        sign_in += [role_home / ".env", role_home / "auth.json"]
    for path in sign_in:
        path.write_text("OPEN_SANDBOX_API_KEY=private\n", encoding="utf-8")
        path.chmod(0o600)
    asked: list[str] = []
    for module, name in (
        (sandbox_dispatch, "_resolve_connection"), (sandbox_dispatch, "_load_connection_secret"),
        (tools_config, "_xai_credentials_present"), (tools_config, "_homeassistant_credentials_present"),
    ):
        monkeypatch.setattr(module, name, lambda *_args, _name=name, **_kwargs: asked.append(_name))

    def tree() -> dict:
        return {
            str(path.relative_to(home)): (path.stat().st_mtime_ns, path.read_bytes() if path.is_file() else None)
            for path in sorted(home.rglob("*"))
        }

    before = tree()
    with _audited() as events:
        report = _report()
    assert report == TEAM_STARTS
    assert asked == []
    assert tree() == before
    opened = {str(args[0]) for event, args in events if event == "open"}
    assert str(home / "profiles" / "raphael-designer" / "config.yaml") in opened  # The hook works.
    assert opened.isdisjoint(map(str, sign_in))
    outside = ("socket.", "http.client.", "urllib.", "subprocess.", "os.exec", "os.fork",
               "os.posix_spawn", "os.system")
    assert [event for event, _args in events if event.startswith(outside)] == []
