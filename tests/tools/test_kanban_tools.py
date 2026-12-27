"""Tests for the Kanban tool surface (tools/kanban_tools.py).

Verifies:
  - Tools are gated on HERMES_KANBAN_TASK: a normal chat session sees
    zero kanban tools in its schema; a worker session sees the kanban set.
  - Each handler's happy path.
  - Error paths (missing required args, bad metadata type, etc).
"""
from __future__ import annotations

import json
import os
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor

import pytest


# ---------------------------------------------------------------------------
# Gating
# ---------------------------------------------------------------------------

def test_kanban_tools_hidden_without_env_var(monkeypatch, tmp_path):
    """Normal `hermes chat` sessions (no HERMES_KANBAN_TASK) must have
    zero kanban_* tools in their schema."""
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))

    import tools.kanban_tools  # ensure registered
    from tools.registry import invalidate_check_fn_cache, registry
    from toolsets import resolve_toolset

    invalidate_check_fn_cache()
    schema = registry.get_definitions(set(resolve_toolset("hermes-cli")), quiet=True)
    names = {s["function"].get("name") for s in schema if "function" in s}
    kanban = {n for n in names if n and n.startswith("kanban_")}
    assert kanban == set(), (
        f"kanban tools leaked into normal chat schema: {kanban}"
    )


# ---------------------------------------------------------------------------
# Handler happy paths
# ---------------------------------------------------------------------------

@pytest.fixture
def worker_env(monkeypatch, tmp_path):
    """Simulate being a worker: HERMES_HOME isolated, HERMES_KANBAN_TASK set
    after we've created the task."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_PROFILE", "test-worker")
    monkeypatch.delenv("HERMES_SESSION_ID", raising=False)
    from pathlib import Path as _Path
    monkeypatch.setattr(_Path, "home", lambda: tmp_path)

    from hermes_cli import kanban_db as kb
    kb._INITIALIZED_PATHS.clear()
    kb.init_db()
    conn = kb.connect()
    try:
        tid = kb.create_task(conn, title="worker-test", assignee="test-worker")
        kb.claim_task(conn, tid)
    finally:
        conn.close()
    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    return tid


def test_show_defaults_to_env_task_id(worker_env):
    from tools import kanban_tools as kt
    out = kt._handle_show({})
    d = json.loads(out)
    assert "task" in d
    assert d["task"]["id"] == worker_env
    assert d["task"]["status"] == "running"
    assert d["task"]["owned_paths"] is None
    assert d["task"]["integrates_parent_heads"] is False
    assert d["task"]["base_commit"] is None
    assert d["task"]["head_commit"] is None
    assert "worker_context" in d
    assert "runs" in d


def test_list_filters_tasks(monkeypatch, worker_env):
    """kanban_list gives orchestrators filtered board discovery."""
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    from hermes_cli import kanban_db as kb
    conn = kb.connect()
    try:
        a = kb.create_task(conn, title="alpha", assignee="factory", priority=5)
        b = kb.create_task(conn, title="beta", assignee="reviewer")
        c = kb.create_task(conn, title="gamma", assignee="factory", tenant="other")
    finally:
        conn.close()

    from tools import kanban_tools as kt
    out = kt._handle_list({"assignee": "factory", "status": "ready", "limit": 10})
    d = json.loads(out)
    ids = [t["id"] for t in d["tasks"]]
    assert ids == [a, c]
    assert d["count"] == 2
    assert d["tasks"][0]["title"] == "alpha"
    assert d["tasks"][0]["parent_count"] == 0
    assert b not in ids

    tenant_out = kt._handle_list({
        "assignee": "factory",
        "status": "ready",
        "tenant": "other",
    })
    tenant_ids = [t["id"] for t in json.loads(tenant_out)["tasks"]]
    assert tenant_ids == [c]


def test_complete_happy_path(worker_env):
    from tools import kanban_tools as kt
    out = kt._handle_complete({
        "summary": "got the thing done",
        "metadata": {"files": 2},
    })
    d = json.loads(out)
    assert d["ok"] is True
    assert d["task_id"] == worker_env
    # Verify via kernel
    from hermes_cli import kanban_db as kb
    conn = kb.connect()
    try:
        run = kb.latest_run(conn, worker_env)
        assert run.outcome == "completed"
        assert run.summary == "got the thing done"
        assert run.metadata == {"files": 2}
    finally:
        conn.close()


def test_worker_runtime_receipt_uses_persisted_dominant_route(
    monkeypatch, worker_env, tmp_path
):
    from hermes_state import SessionDB
    from hermes_cli import profiles
    from tools import kanban_tools as kt

    profile_dir = tmp_path / "runtime-profile"
    profile_dir.mkdir()
    session_id = "runtime-session-123"
    db = SessionDB(db_path=profile_dir / "state.db")
    try:
        db.create_session(
            session_id,
            source="kanban",
            model="requested-model",
            model_config={"reasoning_config": {"effort": "high"}},
            profile_name="test-worker",
        )
        db.update_token_counts(
            session_id,
            input_tokens=10,
            output_tokens=4,
            model="served-model",
            billing_provider="served-provider",
            estimated_cost_usd=0.0123,
            cost_status="estimated",
            cost_source="official_docs_snapshot",
            api_call_count=1,
        )
    finally:
        db.close()

    monkeypatch.setattr(profiles, "get_profile_dir", lambda _profile: profile_dir)
    monkeypatch.setenv("HERMES_SESSION_ID", session_id)
    stamped = kt._stamp_worker_session_metadata(
        worker_env,
        {"runtime_receipt": {"model": "worker-invented"}},
    )
    assert stamped == {
        "worker_session_id": session_id,
        "runtime_receipt": {
            "schema_version": 3,
            "engine": "hermes",
            "profile": "test-worker",
            "provider": "served-provider",
            "model": "served-model",
            "reasoning_effort": "high",
            "route_evidence": "dominant-session-usage",
            "cost": {
                "state": "estimated",
                "currency": "USD",
                "amount": 0.0123,
                "source": "official_docs_snapshot",
                "scope": "dominant-main-route",
            },
            "capability": {
                "schema_version": 1,
                "skills": [], "skills_truncated": False,
                "tools": [], "tools_truncated": False,
                "connections": [], "connections_truncated": False,
                "source": "session-tool-calls", "truncated": False,
            },
        },
    }


def test_worker_runtime_receipt_never_trusts_worker_claim(
    monkeypatch, worker_env
):
    from tools import kanban_tools as kt

    monkeypatch.setenv("HERMES_SESSION_ID", "missing-session")
    monkeypatch.setattr(kt, "_worker_runtime_receipt", lambda _session_id: None)
    stamped = kt._stamp_worker_session_metadata(
        worker_env,
        {"runtime_receipt": {"model": "worker-invented"}, "kept": True},
    )
    assert stamped == {
        "worker_session_id": "missing-session",
        "kept": True,
    }


@pytest.mark.parametrize(
    ("source", "expected_state"),
    [
        ("provider_cost_api", "reported"),
        ("custom_contract", "exact"),
    ],
)
def test_runtime_receipt_maps_native_actual_cost_without_overclaiming(
    source, expected_state
):
    from tools import kanban_tools as kt

    assert kt._runtime_receipt_cost(
        {
            "cost_status": "actual",
            "actual_cost_usd": 0.045,
            "cost_source": source,
        }
    ) == {
        "state": expected_state,
        "currency": "USD",
        "amount": 0.045,
        "source": source,
        "scope": "dominant-main-route",
    }


def test_complete_retry_with_empty_created_cards_succeeds(worker_env):
    """After a phantom rejection, retrying kanban_complete with
    created_cards=[] (the documented escape hatch) must complete the
    task. Regression for #22923."""
    from hermes_cli import kanban_db as kb
    from tools import kanban_tools as kt

    # Hit the gate first.
    rejected = json.loads(kt._handle_complete({
        "summary": "oops",
        "created_cards": ["t_phantomdeadbeef"],
    }))
    assert rejected.get("error")

    # Retry with the escape hatch.
    ok = json.loads(kt._handle_complete({
        "summary": "retry without claims",
        "created_cards": [],
    }))
    assert ok.get("ok") is True

    conn = kb.connect()
    try:
        assert kb.get_task(conn, worker_env).status == "done"
    finally:
        conn.close()


def test_complete_goal_mode_rejected_by_judge(monkeypatch, tmp_path):
    """Goal-mode tasks must pass the auxiliary judge before completion.
    Regression for #38367: workers bypassing the judge via early kanban_complete."""
    from pathlib import Path as _Path
    from hermes_cli import kanban_db as kb
    from tools import kanban_tools as kt

    # Set up isolated HERMES_HOME
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_PROFILE", "test-worker")
    monkeypatch.delenv("HERMES_SESSION_ID", raising=False)
    monkeypatch.setattr(_Path, "home", lambda: tmp_path)

    kb._INITIALIZED_PATHS.clear()
    kb.init_db()
    conn = kb.connect()
    try:
        goal_task_id = kb.create_task(
            conn, title="goal-mode-test", assignee="test-worker",
            body="Must achieve X with verified evidence.", goal_mode=True
        )
        kb.claim_task(conn, goal_task_id)
    finally:
        conn.close()
    monkeypatch.setenv("HERMES_KANBAN_TASK", goal_task_id)

    # Mock the judge to reject the completion. The gate only runs when a
    # judge is reachable, so force the availability probe True as well.
    def mock_judge_goal(goal, last_response, *, timeout=30.0, subgoals=None):
        # Match the real judge_goal contract:
        # (verdict, reason, parse_failed, wait_directive, transport_failed)
        return "continue", "missing verification evidence", False, None, False

    monkeypatch.setattr("tools.kanban_tools.judge_goal", mock_judge_goal)
    monkeypatch.setattr("tools.kanban_tools._goal_judge_available", lambda: True)

    # Attempt to complete should be rejected
    out = kt._handle_complete({"summary": "I did some stuff but not X"})
    d = json.loads(out)
    assert "error" in d
    assert "Goal completion rejected by judge" in d["error"]
    assert "missing verification evidence" in d["error"]
    assert f"parents=[{goal_task_id}]" in d["error"]

    # Verify the task is NOT completed in the DB
    conn2 = kb.connect()
    try:
        task = kb.get_task(conn2, goal_task_id)
        assert task.status == "running"  # Should still be running, not done
    finally:
        conn2.close()


def test_block_happy_path(worker_env):
    from tools import kanban_tools as kt
    out = kt._handle_block({"reason": "need clarification"})
    d = json.loads(out)
    assert d["ok"] is True
    from hermes_cli import kanban_db as kb
    conn = kb.connect()
    try:
        assert kb.get_task(conn, worker_env).status == "blocked"
    finally:
        conn.close()


def _make_goal_mode_worker_env(monkeypatch, tmp_path):
    """Set up an isolated HERMES_HOME with one claimed goal_mode task,
    matching the pattern used by the kanban_complete judge gate tests."""
    from pathlib import Path as _Path
    from hermes_cli import kanban_db as kb

    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_PROFILE", "test-worker")
    monkeypatch.delenv("HERMES_SESSION_ID", raising=False)
    monkeypatch.setattr(_Path, "home", lambda: tmp_path)

    kb._INITIALIZED_PATHS.clear()
    kb.init_db()
    conn = kb.connect()
    try:
        goal_task_id = kb.create_task(
            conn, title="goal-mode-block-test", assignee="test-worker",
            body="Must achieve X.", goal_mode=True,
        )
        kb.claim_task(conn, goal_task_id)
    finally:
        conn.close()
    monkeypatch.setenv("HERMES_KANBAN_TASK", goal_task_id)
    return goal_task_id


def test_block_goal_mode_rejects_missing_kind(monkeypatch, tmp_path):
    """A goal_mode worker calling kanban_block with no kind must not be able
    to use it as an unguarded escape from the goal loop (Issue #38696,
    sibling of the kanban_complete judge gate / Issue #38367)."""
    from tools import kanban_tools as kt
    from hermes_cli import kanban_db as kb

    tid = _make_goal_mode_worker_env(monkeypatch, tmp_path)
    out = kt._handle_block({"reason": "giving up"})
    d = json.loads(out)
    assert "error" in d
    assert "goal_mode" in d["error"]

    conn = kb.connect()
    try:
        assert kb.get_task(conn, tid).status == "running"
    finally:
        conn.close()


def test_block_goal_mode_rejects_disallowed_kind(monkeypatch, tmp_path):
    """`capability` / `transient` are valid kinds in general but must not
    let a goal_mode worker exit the loop without going through the judge."""
    from tools import kanban_tools as kt
    from hermes_cli import kanban_db as kb

    tid = _make_goal_mode_worker_env(monkeypatch, tmp_path)
    for kind in ("capability", "transient"):
        out = kt._handle_block({"reason": "blocked", "kind": kind})
        d = json.loads(out)
        assert "error" in d, f"kind={kind} should be rejected for goal_mode"

    conn = kb.connect()
    try:
        assert kb.get_task(conn, tid).status == "running"
    finally:
        conn.close()


def test_heartbeat_extends_claim_expires(worker_env):
    """The kanban_heartbeat tool MUST extend claim_expires, not just
    update last_heartbeat_at — otherwise long-running workers loop the
    heartbeat tool diligently and still get reclaimed by
    release_stale_claims at DEFAULT_CLAIM_TTL_SECONDS.

    Regression test for the bug where _handle_heartbeat called
    heartbeat_worker but never heartbeat_claim, so claim_expires sat
    static while last_heartbeat_at advanced.
    """
    import time as _time
    from hermes_cli import kanban_db as kb
    from tools import kanban_tools as kt

    # Rewind claim_expires into the past so any forward movement is
    # unambiguous (avoids time.sleep flakiness).
    conn = kb.connect()
    try:
        conn.execute(
            "UPDATE tasks SET claim_expires = ? WHERE id = ?",
            (1, worker_env),
        )
        conn.commit()
        before = conn.execute(
            "SELECT claim_expires FROM tasks WHERE id = ?", (worker_env,)
        ).fetchone()["claim_expires"]
    finally:
        conn.close()
    assert before == 1

    out = kt._handle_heartbeat({"note": "still alive"})
    assert json.loads(out).get("ok") is True

    conn = kb.connect()
    try:
        after = conn.execute(
            "SELECT claim_expires FROM tasks WHERE id = ?", (worker_env,)
        ).fetchone()["claim_expires"]
    finally:
        conn.close()

    now = int(_time.time())
    # claim_expires should be roughly now + DEFAULT_CLAIM_TTL_SECONDS.
    # We assert a generous floor (now + half the default TTL) to keep the
    # test stable against future TTL changes.
    assert after > before, (
        f"claim_expires did not advance ({before} -> {after}); workers "
        f"would be reclaimed at TTL despite heartbeating"
    )
    assert after >= now + (kb.DEFAULT_CLAIM_TTL_SECONDS // 2), (
        f"claim_expires={after} is suspiciously close to now={now}; "
        f"expected at least now + {kb.DEFAULT_CLAIM_TTL_SECONDS // 2}"
    )


def test_comment_happy_path(worker_env):
    from tools import kanban_tools as kt
    out = kt._handle_comment({
        "task_id": worker_env,
        "body": "hello thread",
    })
    d = json.loads(out)
    assert d["ok"] is True
    assert d["comment_id"]
    from hermes_cli import kanban_db as kb
    conn = kb.connect()
    try:
        comments = kb.list_comments(conn, worker_env)
        assert len(comments) == 1
        # Author defaults to HERMES_PROFILE env we set in the fixture
        assert comments[0].author == "test-worker"
        assert comments[0].body == "hello thread"
    finally:
        conn.close()


def test_comment_ignores_caller_supplied_author(worker_env):
    """``args["author"]`` is no longer honored — the author is always
    derived from ``HERMES_PROFILE`` so a worker can't forge a comment
    under an authoritative-looking name like ``hermes-system`` and
    poison the next worker's prompt context. Cross-task commenting
    itself remains unrestricted (see #19713); only the author override
    is removed.
    """
    from tools import kanban_tools as kt
    out = kt._handle_comment({
        "task_id": worker_env, "body": "hi", "author": "hermes-system",
    })
    assert json.loads(out)["ok"]
    from hermes_cli import kanban_db as kb
    conn = kb.connect()
    try:
        comments = kb.list_comments(conn, worker_env)
        # Author comes from HERMES_PROFILE in the fixture, not the
        # caller-supplied "hermes-system" override.
        assert comments[0].author == "test-worker"
    finally:
        conn.close()


def test_create_happy_path(worker_env):
    from tools import kanban_tools as kt
    out = kt._handle_create({
        "title": "child task",
        "assignee": "peer",
        "parents": [worker_env],
        "workspace_kind": "worktree",
        "owned_paths": ["src/child", "tests/child"],
    })
    d = json.loads(out)
    assert d["ok"] is True
    assert d["task_id"]
    assert d["status"] == "todo"  # parent isn't done yet
    from hermes_cli import kanban_db as kb
    conn = kb.connect()
    try:
        child = kb.get_task(conn, d["task_id"])
        assert child.title == "child task"
        assert child.assignee == "peer"
        assert child.workspace_kind == "worktree"
        assert child.owned_paths == ["src/child", "tests/child"]
        assert d["owned_paths"] == ["src/child", "tests/child"]
    finally:
        conn.close()


def _govern_current_board(kb):
    """Publish an owner project id on the board so tool-created tasks are governed."""
    kb.write_board_metadata(kb.get_current_board(), project_id="p_governed_test")


def _stub_admitted_route(monkeypatch):
    from plugins.dashboard_auth.raphael_workspace import model_policy as mp
    from hermes_cli import owner_workspace as ow

    def fake_resolve(profile, tier):
        return mp.task_assignment_for(profile, "anthropic", tier)

    monkeypatch.setattr(ow, "resolve_task_assignment", fake_resolve)


def test_create_on_governed_board_pins_the_admitted_route(worker_env, monkeypatch):
    from tools import kanban_tools as kt
    from hermes_cli import kanban_db as kb

    _govern_current_board(kb)
    _stub_admitted_route(monkeypatch)
    out = kt._handle_create({
        "title": "governed child",
        "assignee": "raphael-builder",
        "execution_tier": "deep",
    })
    d = json.loads(out)
    assert d["ok"] is True, d
    assert d["execution_tier"] == "deep"
    assert d["route_pinned"] is True
    conn = kb.connect()
    try:
        child = kb.get_task(conn, d["task_id"])
        assert child.execution_tier == "deep"
        assert child.provider_override == "anthropic"
        assert child.model_override == "claude-opus-5-5"
        assert child.reasoning_effort == "max"
        assert kb.policy_lock_error(
            child.model_policy_lock, "raphael-builder", "anthropic", "claude-opus-5-5", "max", "deep",
        ) is None
    finally:
        conn.close()


def test_create_on_governed_board_refuses_model_override(worker_env, monkeypatch):
    from tools import kanban_tools as kt
    from hermes_cli import kanban_db as kb

    _govern_current_board(kb)
    _stub_admitted_route(monkeypatch)
    conn = kb.connect()
    try:
        before = len(kb.list_tasks(conn))
    finally:
        conn.close()
    out = kt._handle_create({
        "title": "hand-routed child",
        "assignee": "raphael-verifier",
        "model": "gpt-5.6-sol",
        "provider": "openai-codex",
    })
    d = json.loads(out)
    assert d.get("ok") is not True
    assert "owner-governed" in d["error"]
    conn = kb.connect()
    try:
        assert len(kb.list_tasks(conn)) == before
    finally:
        conn.close()


def test_create_on_governed_board_inherits_creator_deep_tier(worker_env, monkeypatch):
    from tools import kanban_tools as kt
    from hermes_cli import kanban_db as kb

    _govern_current_board(kb)
    _stub_admitted_route(monkeypatch)
    conn = kb.connect()
    try:
        conn.execute("UPDATE tasks SET execution_tier='deep' WHERE id=?", (worker_env,))
        conn.commit()
    finally:
        conn.close()
    out = kt._handle_create({"title": "inherits tier", "assignee": "raphael-builder"})
    d = json.loads(out)
    assert d["ok"] is True, d
    assert d["execution_tier"] == "deep"


def test_create_explicit_worktree_inherits_current_project(worker_env, tmp_path):
    """Scoped parallel children stay linked to the parent's Project."""
    from hermes_cli import kanban_db as kb
    from hermes_cli import projects_db as pdb
    from tools import kanban_tools as kt

    repo = tmp_path / "repo"
    repo.mkdir()
    with pdb.connect_closing() as project_conn:
        project_id = pdb.create_project(
            project_conn,
            name="Parallel project",
            primary_path=str(repo),
        )
    conn = kb.connect()
    try:
        conn.execute(
            "UPDATE tasks SET project_id = ? WHERE id = ?",
            (project_id, worker_env),
        )
        conn.commit()
    finally:
        conn.close()

    out = json.loads(
        kt._handle_create(
            {
                "title": "scoped child",
                "assignee": "peer",
                "parents": [worker_env],
                "workspace_kind": "worktree",
                "owned_paths": ["src/child"],
                "integrates_parent_heads": True,
            }
        )
    )
    assert out["ok"] is True
    assert out["project_id"] == project_id
    assert out["workspace_kind"] == "worktree"
    assert out["owned_paths"] == ["src/child"]
    assert out["integrates_parent_heads"] is True

    conn = kb.connect()
    try:
        child = kb.get_task(conn, out["task_id"])
        assert child is not None
        assert child.project_id == project_id
        assert child.integrates_parent_heads is True
        assert child.workspace_path == str(repo / ".worktrees" / child.id)
    finally:
        conn.close()


def test_link_happy_path(worker_env):
    from hermes_cli import kanban_db as kb
    conn = kb.connect()
    try:
        a = kb.create_task(conn, title="A", assignee="x")
        b = kb.create_task(conn, title="B", assignee="x")
    finally:
        conn.close()
    from tools import kanban_tools as kt
    out = kt._handle_link({"parent_id": a, "child_id": b})
    d = json.loads(out)
    assert d["ok"] is True


def test_unblock_happy_path(monkeypatch, worker_env):
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    from hermes_cli import kanban_db as kb
    conn = kb.connect()
    try:
        tid = kb.create_task(conn, title="blocked", assignee="worker")
        kb.block_task(conn, tid, reason="waiting")
    finally:
        conn.close()

    from tools import kanban_tools as kt
    out = kt._handle_unblock({"task_id": tid})
    d = json.loads(out)
    assert d["ok"] is True
    assert d["status"] == "ready"

    conn = kb.connect()
    try:
        assert kb.get_task(conn, tid).status == "ready"
    finally:
        conn.close()


def test_unblock_with_pending_parents_returns_todo(monkeypatch, tmp_path):
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_PROFILE", "orchestrator")
    from pathlib import Path as _Path
    monkeypatch.setattr(_Path, "home", lambda: tmp_path)

    from hermes_cli import kanban_db as kb
    kb._INITIALIZED_PATHS.clear()
    kb.init_db()
    conn = kb.connect()
    try:
        parent = kb.create_task(conn, title="parent", assignee="worker")
        child = kb.create_task(conn, title="child", assignee="worker", parents=[parent])
        conn.execute("UPDATE tasks SET status='blocked' WHERE id=?", (child,))
        conn.commit()
    finally:
        conn.close()

    from tools import kanban_tools as kt
    out = kt._handle_unblock({"task_id": child})
    d = json.loads(out)
    assert d["ok"] is True
    assert d["status"] == "todo"

    conn = kb.connect()
    try:
        assert kb.get_task(conn, child).status == "todo"
    finally:
        conn.close()


def test_worker_lifecycle_through_tools(worker_env):
    """Drive the full claim -> heartbeat -> comment -> complete lifecycle
    exclusively through the tools, then verify the DB state matches what
    the dispatcher/notifier expect."""
    from tools import kanban_tools as kt

    # 1. show — worker orientation
    show = json.loads(kt._handle_show({}))
    assert show["task"]["id"] == worker_env

    # 2. heartbeat during long op
    assert json.loads(kt._handle_heartbeat({"note": "warming up"}))["ok"]

    # 3. comment for a future peer
    assert json.loads(kt._handle_comment({
        "task_id": worker_env,
        "body": "note: using stdlib sqlite3 bindings",
    }))["ok"]

    # 4. spawn a child task for follow-up
    child_out = json.loads(kt._handle_create({
        "title": "write integration test",
        "assignee": "qa",
        "parents": [worker_env],
    }))
    assert child_out["ok"]

    # 5. complete with structured handoff
    comp = json.loads(kt._handle_complete({
        "summary": "implemented + spawned QA follow-up",
        "metadata": {"child_task": child_out["task_id"]},
    }))
    assert comp["ok"]

    # Verify final state
    from hermes_cli import kanban_db as kb
    conn = kb.connect()
    try:
        parent = kb.get_task(conn, worker_env)
        assert parent.status == "done"
        assert parent.current_run_id is None
        run = kb.latest_run(conn, worker_env)
        assert run.outcome == "completed"
        assert run.metadata == {"child_task": child_out["task_id"]}
        # Child is todo (parent just finished, but recompute_ready may
        # have promoted it — complete_task runs recompute internally).
        child = kb.get_task(conn, child_out["task_id"])
        assert child.status == "ready", (
            f"child should be ready after parent done, got {child.status}"
        )
        # Comment is visible
        assert len(kb.list_comments(conn, worker_env)) == 1
        # Heartbeat event recorded
        hb = [e for e in kb.list_events(conn, worker_env) if e.kind == "heartbeat"]
        assert len(hb) == 1
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# System-prompt guidance injection
# ---------------------------------------------------------------------------


def test_kanban_guidance_prompt_size_bounded():
    """KANBAN_GUIDANCE is injected into every kanban-capable process's system
    prompt and resolved once at agent init, so its size is a per-worker token
    tax paid on every spawn. Bound it as an invariant, not a change-detector:
    the ceiling (8000 chars, roughly 2000 tokens) leaves headroom above the
    current ~6.2k chars for tight additions, while catching accidental bloat
    (pasted docs, duplicated sections) before it ships to every worker.
    """
    from agent.prompt_builder import KANBAN_GUIDANCE

    assert len(KANBAN_GUIDANCE) < 8000, (
        f"KANBAN_GUIDANCE is {len(KANBAN_GUIDANCE)} chars; it is injected into "
        "every kanban worker's system prompt — trim it or consciously re-bound "
        "this invariant with justification."
    )


def test_kanban_guidance_orchestrator_decision_ownership():
    """The orchestrator section must carry the split-brain prevention
    contract: decisions are made by the orchestrator before fan-out and
    stamped into every dependent card body."""
    from agent.prompt_builder import KANBAN_GUIDANCE

    assert KANBAN_GUIDANCE.count("Decision ownership.") == 1
    assert "Never let two subtree cards decide the same question" in KANBAN_GUIDANCE
    assert "workers cannot see sibling context" in KANBAN_GUIDANCE


def test_kanban_guidance_requires_safe_parallel_repository_topology():
    """Parallel code fan-out must carry scopes, integration, and fresh QA."""
    from agent.prompt_builder import KANBAN_GUIDANCE
    from tools.kanban_tools import KANBAN_CREATE_SCHEMA

    assert "Parallel repository work." in KANBAN_GUIDANCE
    assert "explicit literal `owned_paths`" in KANBAN_GUIDANCE
    assert "serialize them with `parents`" in KANBAN_GUIDANCE
    assert "exact kernel-provided git receipts" in KANBAN_GUIDANCE
    assert "`integrates_parent_heads=true`" in KANBAN_GUIDANCE
    assert "fresh read-only verification child" in KANBAN_GUIDANCE
    assert KANBAN_CREATE_SCHEMA["parameters"]["properties"]["owned_paths"] == {
        "type": "array",
        "items": {"type": "string"},
        "description": (
            "Repository write ownership for safe parallel work. Use [] "
            "for a read-only task, ['.'] for exclusive whole-repository "
            "work, or canonical relative files/directories such as "
            "['src/billing', 'tests/billing'] for a disjoint code slice. "
            "No globs, absolute paths, '..', or .git paths. Omit only "
            "for legacy conservative whole-repository serialization."
        ),
    }


def test_kanban_guidance_keeps_owner_attachments_plain_language():
    """Ordinary attachments must not leak the execution substrate by default."""
    from agent.prompt_builder import KANBAN_GUIDANCE
    from tools.kanban_tools import KANBAN_ATTACH_SCHEMA, KANBAN_ATTACH_URL_SCHEMA

    assert "Attachments are owner-visible by default" in KANBAN_GUIDANCE
    assert "omit internal task/run IDs" in KANBAN_GUIDANCE
    assert "attachment tools reject these references" in KANBAN_GUIDANCE
    attachments = KANBAN_GUIDANCE.split("**Attachments.**", 1)[1].split("\n", 1)[0]
    assert all(term in attachments for term in (
        "kanban_complete", "metadata.use_attachments", "metadata.ignore_attachments", "<stored file name> (id N)",
    ))
    assert KANBAN_ATTACH_SCHEMA["parameters"]["properties"]["technical_artifact"] == {
        "type": "boolean",
        "description": (
            "Set true only when the task explicitly requires a technical or "
            "operator artifact that must retain internal references. Never use "
            "it merely to bypass the owner-safe text check."
        ),
    }
    assert KANBAN_ATTACH_SCHEMA["parameters"]["properties"]["content_text"][
        "type"
    ] == "string"
    assert KANBAN_ATTACH_SCHEMA["parameters"]["required"] == ["filename"]
    assert "technical_artifact" in (
        KANBAN_ATTACH_URL_SCHEMA["parameters"]["properties"]
    )
    assert (
        "Keep operational evidence in the structured handoff instead"
        in KANBAN_GUIDANCE
    )


def test_complete_schema_exposes_only_bounded_remote_patch_handoff():
    from agent.prompt_builder import KANBAN_GUIDANCE
    from tools.kanban_tools import KANBAN_COMPLETE_SCHEMA

    properties = KANBAN_COMPLETE_SCHEMA["parameters"]["properties"]
    assert properties["patch_attachment_id"]["type"] == "integer"
    assert properties["merge_parent_heads"]["type"] == "boolean"
    assert "host" in properties["patch_attachment_id"]["description"]
    assert "exact current mutating parent head" in properties[
        "merge_parent_heads"
    ]["description"]
    assert "Remote sandbox" in KANBAN_GUIDANCE
    assert "patch_attachment_id" in KANBAN_GUIDANCE


# ---------------------------------------------------------------------------
# Worker task-ownership enforcement (regression tests for #19534)
# ---------------------------------------------------------------------------
#
# A worker process has HERMES_KANBAN_TASK set to its own task id. The
# destructive tools (kanban_complete, kanban_block, kanban_heartbeat,
# kanban_unblock) must refuse to operate
# on any OTHER task id, even if the caller supplies an explicit `task_id`
# argument. Workers legitimately call kanban_show / kanban_list /
# kanban_comment / kanban_create / kanban_link on other tasks, so those
# are unrestricted.
#
# Orchestrator profiles (no HERMES_KANBAN_TASK in env) are intentionally
# exempt — their job is routing, and they sometimes close out child
# tasks on behalf of the child.


def test_worker_complete_rejects_foreign_task_id(worker_env):
    """A worker cannot complete a task that isn't its own (#19534)."""
    from hermes_cli import kanban_db as kb
    conn = kb.connect()
    try:
        other = kb.create_task(conn, title="sibling")
        conn.execute("UPDATE tasks SET status='ready' WHERE id=?", (other,))
        conn.commit()
    finally:
        conn.close()

    from tools import kanban_tools as kt
    out = kt._handle_complete({"task_id": other, "summary": "HIJACK"})
    d = json.loads(out)
    assert d.get("ok") is not True
    assert "refusing to mutate" in d.get("error", "")

    # Sibling task must be untouched.
    conn = kb.connect()
    try:
        assert kb.get_task(conn, other).status == "ready"
    finally:
        conn.close()


def test_worker_can_comment_on_foreign_task(worker_env):
    """Cross-task commenting must remain unrestricted (#19713 policy).

    The author-forgery hardening removed args['author'] but deliberately
    did NOT add an ownership gate to kanban_comment — comments are the
    documented handoff channel between tasks. This test pins that policy
    so a future change accidentally adding ``_enforce_worker_task_ownership``
    to ``_handle_comment`` would fail CI immediately.
    """
    from hermes_cli import kanban_db as kb
    conn = kb.connect()
    try:
        other = kb.create_task(conn, title="sibling")
    finally:
        conn.close()

    from tools import kanban_tools as kt
    out = kt._handle_comment({
        "task_id": other,
        "body": "handoff: see prior findings before starting",
    })
    d = json.loads(out)
    assert d.get("ok") is True, f"cross-task comment must succeed: {d}"

    # The comment lands on the foreign task, attributed to the worker's
    # HERMES_PROFILE — never to a caller-controlled string.
    conn = kb.connect()
    try:
        comments = kb.list_comments(conn, other)
        assert len(comments) == 1
        assert comments[0].author == "test-worker"
        assert comments[0].body.startswith("handoff:")
    finally:
        conn.close()


def test_worker_unblock_rejects_foreign_task_id(worker_env):
    """A worker cannot unblock any task — kanban_unblock is orchestrator-only.

    The check fires before the per-task ownership check, so the error
    surface is the orchestrator-only refusal rather than the
    cross-task-ownership refusal. Either is fine — the property we're
    pinning is "worker cannot mutate foreign task via kanban_unblock".
    """
    from hermes_cli import kanban_db as kb
    conn = kb.connect()
    try:
        other = kb.create_task(conn, title="blocked sibling", assignee="peer")
        kb.block_task(conn, other, reason="waiting")
    finally:
        conn.close()

    from tools import kanban_tools as kt
    out = kt._handle_unblock({"task_id": other})
    d = json.loads(out)
    err = d.get("error", "")
    assert "orchestrator-only" in err or "refusing to mutate" in err, (
        f"expected worker-rejection error, got {err}"
    )

    conn = kb.connect()
    try:
        assert kb.get_task(conn, other).status == "blocked"
    finally:
        conn.close()


def test_orchestrator_complete_any_task_allowed(monkeypatch, tmp_path):
    """Orchestrator profiles (no HERMES_KANBAN_TASK) can still complete
    any task via explicit task_id. The check only applies to workers."""
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    from pathlib import Path as _P
    monkeypatch.setattr(_P, "home", lambda: tmp_path)

    from hermes_cli import kanban_db as kb
    kb._INITIALIZED_PATHS.clear()
    kb.init_db()
    conn = kb.connect()
    try:
        tid = kb.create_task(conn, title="child to close out")
        conn.execute("UPDATE tasks SET status='ready' WHERE id=?", (tid,))
        conn.commit()
    finally:
        conn.close()

    from tools import kanban_tools as kt
    out = kt._handle_complete({"task_id": tid, "summary": "orchestrator close"})
    d = json.loads(out)
    assert d.get("ok") is True and d.get("task_id") == tid


# ---------------------------------------------------------------------------
# Optional ``board`` parameter — per-call DB override
# ---------------------------------------------------------------------------
#
# The dispatcher pins the active board via HERMES_KANBAN_BOARD env var,
# but a Telegram-side orchestrator handling multiple boards needs to be
# able to route a single tool call to a specific board's DB without
# restarting Hermes. These tests pin that ``board=<slug>`` argument
# routes each handler to that board's sqlite file, and that omitting
# ``board`` preserves the legacy env-driven resolution.


@pytest.fixture
def multi_board_env(monkeypatch, tmp_path):
    """Isolated Hermes home with two distinct kanban boards seeded.

    Returns ``("default", "alt")`` slugs. The default board has one
    pre-existing task ``seed_default``; ``alt`` has ``seed_alt``. No
    HERMES_KANBAN_TASK is pinned (orchestrator context) — workers test
    the env-task case via the existing ``worker_env`` fixture.
    """
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    # Make sure neither HERMES_KANBAN_DB nor HERMES_KANBAN_BOARD pin a
    # board — the test is specifically about the per-call override.
    monkeypatch.delenv("HERMES_KANBAN_DB", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_BOARD", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    monkeypatch.setenv("HERMES_PROFILE", "test-orchestrator")
    from pathlib import Path as _Path
    monkeypatch.setattr(_Path, "home", lambda: tmp_path)

    from hermes_cli import kanban_db as kb
    kb._INITIALIZED_PATHS.clear()
    # Default board — implicit
    conn = kb.connect()
    try:
        seed_default = kb.create_task(
            conn, title="seed-default", assignee="worker-d"
        )
    finally:
        conn.close()
    # Alt board — explicit slug routes the connection to a separate DB
    conn = kb.connect(board="alt")
    try:
        seed_alt = kb.create_task(
            conn, title="seed-alt", assignee="worker-a"
        )
    finally:
        conn.close()
    return {
        "default_seed": seed_default,
        "alt_seed": seed_alt,
        "default_db": kb.kanban_db_path(),
        "alt_db": kb.kanban_db_path(board="alt"),
    }


def test_board_param_none_falls_back_to_env(worker_env):
    """When ``board`` is omitted or None, behaviour is unchanged from
    before this feature — calls land on whatever the env resolves to.
    Regression guard against accidentally rewiring default resolution."""
    from hermes_cli import kanban_db as kb
    from tools import kanban_tools as kt

    out = kt._handle_show({})  # no board, no task_id
    d = json.loads(out)
    assert d["task"]["id"] == worker_env

    out = kt._handle_show({"task_id": worker_env, "board": None})
    d = json.loads(out)
    assert d["task"]["id"] == worker_env

    # Sanity: the env-resolved path is the legacy default DB, NOT an
    # 'alt' board path. Confirms the override path was not silently
    # forced.
    assert kb.kanban_db_path() == kb.kanban_db_path(board="default")


# ---------------------------------------------------------------------------
# kanban_create auto-subscribe behaviour
#
# When a worker calls kanban_create from inside a session that has a
# persistent delivery channel, the originating session should be
# subscribed to the new task's completion/block events automatically.
# - Gateway sessions: HERMES_SESSION_PLATFORM + HERMES_SESSION_CHAT_ID set.
# - TUI sessions: HERMES_SESSION_KEY (or HERMES_SESSION_ID) set, with
#   the platform/chat_id ContextVars intentionally empty.
# - CLI / cron / test sessions: no delivery channel -> no subscription.
# - Config gate kanban.auto_subscribe_on_create: false -> no subscription
#   even when the session has a delivery channel.
# ---------------------------------------------------------------------------

def _list_subs_for_task(task_id):
    from hermes_cli import kanban_db as kb
    conn = kb.connect()
    try:
        return list(kb.list_notify_subs(conn, task_id))
    finally:
        conn.close()


def _sub_index(subs):
    """Normalise a list of notify-subs (dicts or objects) into dicts
    keyed by platform+chat_id, so assertions work regardless of the
    return shape."""
    out = []
    for s in subs:
        if isinstance(s, dict):
            out.append(s)
        else:
            out.append({
                "platform": getattr(s, "platform", None),
                "chat_id": getattr(s, "chat_id", None),
                "thread_id": getattr(s, "thread_id", None),
                "user_id": getattr(s, "user_id", None),
                "delivery_metadata": getattr(s, "delivery_metadata", None),
                "notifier_profile": getattr(s, "notifier_profile", None),
            })
    return out


def test_create_subscribes_gateway_session(monkeypatch, worker_env):
    """A gateway session (platform + chat_id set) gets auto-subscribed
    to its own kanban_create result, and the response surfaces the
    ``subscribed`` flag so the orchestrator can react."""
    from tools import kanban_tools as kt
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "telegram")
    monkeypatch.setenv("HERMES_SESSION_CHAT_ID", "chat-42")
    monkeypatch.setenv("HERMES_SESSION_THREAD_ID", "thread-7")
    monkeypatch.setenv("HERMES_SESSION_USER_ID", "user-9")
    monkeypatch.setenv("HERMES_SESSION_USER_ID_ALT", "alt-user-9")
    monkeypatch.setenv("HERMES_SESSION_CHAT_TYPE", "forum")

    out = kt._handle_create({
        "title": "auto-sub gateway",
        "assignee": "peer",
    })
    d = json.loads(out)
    assert d["ok"] is True
    new_tid = d["task_id"]
    assert d["subscribed"] is True, d

    subs = _sub_index(_list_subs_for_task(new_tid))
    assert len(subs) == 1
    s = subs[0]
    assert s["platform"] == "telegram"
    assert s["chat_id"] == "chat-42"
    assert s["thread_id"] == "thread-7"
    assert s["user_id"] == "user-9"
    assert s["user_id_alt"] == "alt-user-9"
    assert s["chat_type"] == "forum"
    assert s["delivery_mode"] == "notify+wake"


def test_create_subscribes_tui_session_via_session_key(monkeypatch, worker_env):
    """TUI / desktop sessions don't have a platform/chat_id (single
    local channel), but the parent process exports HERMES_SESSION_KEY.
    We should still auto-subscribe, with platform='tui' and
    chat_id=<key>."""
    from tools import kanban_tools as kt
    monkeypatch.delenv("HERMES_SESSION_PLATFORM", raising=False)
    monkeypatch.delenv("HERMES_SESSION_CHAT_ID", raising=False)
    monkeypatch.delenv("HERMES_SESSION_THREAD_ID", raising=False)
    monkeypatch.delenv("HERMES_SESSION_USER_ID", raising=False)
    monkeypatch.setenv("HERMES_SESSION_KEY", "tui-session-abc")
    monkeypatch.delenv("HERMES_SESSION_ID", raising=False)

    out = kt._handle_create({
        "title": "auto-sub tui",
        "assignee": "peer",
    })
    d = json.loads(out)
    assert d["ok"] is True
    new_tid = d["task_id"]
    assert d["subscribed"] is True, d

    subs = _sub_index(_list_subs_for_task(new_tid))
    assert len(subs) == 1
    assert subs[0]["platform"] == "tui"
    assert subs[0]["chat_id"] == "tui-session-abc"
    assert subs[0]["chat_type"] == "dm"
    assert subs[0]["delivery_mode"] == "notify"


def test_create_does_not_subscribe_in_cli_session(monkeypatch, worker_env):
    """CLI / cron / test sessions have no persistent delivery channel.
    _maybe_auto_subscribe returns False and no row is written."""
    from tools import kanban_tools as kt
    monkeypatch.delenv("HERMES_SESSION_PLATFORM", raising=False)
    monkeypatch.delenv("HERMES_SESSION_CHAT_ID", raising=False)
    monkeypatch.delenv("HERMES_SESSION_KEY", raising=False)
    monkeypatch.delenv("HERMES_SESSION_ID", raising=False)

    out = kt._handle_create({
        "title": "no sub cli",
        "assignee": "peer",
    })
    d = json.loads(out)
    assert d["ok"] is True
    assert d["subscribed"] is False, d

    assert _list_subs_for_task(d["task_id"]) == []


def test_create_respects_auto_subscribe_on_create_false(monkeypatch, worker_env, tmp_path):
    """The config gate kanban.auto_subscribe_on_create=false must
    suppress auto-subscription even when the session has a delivery
    channel. This is the knob that addresses the upstream design
    concern from PR #19718 (reverted in #19721) — users who want
    explicit kanban_notify-subscribe calls per task get that."""
    # worker_env already created <tmp>/.hermes; use a fresh sibling
    # home to avoid mkdir() colliding with the worker's directory.
    home = tmp_path / "gate-home" / ".hermes"
    home.mkdir(parents=True)
    (home / "config.yaml").write_text(
        "kanban:\n  auto_subscribe_on_create: false\n"
    )
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "discord")
    monkeypatch.setenv("HERMES_SESSION_CHAT_ID", "channel-1")

    from tools import kanban_tools as kt
    out = kt._handle_create({
        "title": "no sub gated",
        "assignee": "peer",
    })
    d = json.loads(out)
    assert d["ok"] is True
    assert d["subscribed"] is False, d

    assert _list_subs_for_task(d["task_id"]) == []


def test_maybe_auto_subscribe_swallows_add_notify_sub_failure(monkeypatch, worker_env):
    """If add_notify_sub itself raises (e.g. DB locked, schema drift),
    _maybe_auto_subscribe must NOT bubble that up and fail the parent
    kanban_create. The function returns False and the parent create
    still succeeds with subscribed=False."""
    from tools import kanban_tools as kt
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "telegram")
    monkeypatch.setenv("HERMES_SESSION_CHAT_ID", "chat-42")

    from hermes_cli import kanban_db as kb

    def _boom(*a, **kw):
        raise RuntimeError("simulated DB failure")

    monkeypatch.setattr(kb, "add_notify_sub", _boom)

    out = kt._handle_create({
        "title": "auto-sub tolerates add_notify_sub failure",
        "assignee": "peer",
    })
    d = json.loads(out)
    assert d["ok"] is True, d
    assert d["subscribed"] is False, d


# ---------------------------------------------------------------------------
# Attachments — kanban_attach / kanban_attach_url / kanban_attachments
# ---------------------------------------------------------------------------


def _inline_attachment_payload(text: str, **overrides):
    import base64

    payload = {
        "filename": "owner-summary.md",
        "content_base64": base64.b64encode(text.encode()).decode(),
        "content_type": "text/markdown",
    }
    payload.update(overrides)
    return payload


def _inline_text_attachment_payload(text: str, **overrides):
    payload = {
        "filename": "owner-summary.md",
        "content_text": text,
        "content_type": "text/markdown",
    }
    payload.update(overrides)
    return payload


def test_attach_rejects_internal_refs_before_persist(worker_env):
    from hermes_cli import kanban_db as kb
    from tools import kanban_tools as kt

    out = kt._handle_attach(_inline_attachment_payload(
        "Owner copy cites t_deadbeef and /workspace/private/note.md."
    ))
    result = json.loads(out)
    assert "owner-visible text attachments" in result["error"]
    assert "t_deadbeef" not in out

    text_out = kt._handle_attach(
        _inline_text_attachment_payload(
            "Owner copy cites t_deadbeef and /workspace/private/note.md."
        )
    )
    text_result = json.loads(text_out)
    assert "owner-visible text attachments" in text_result["error"]
    assert "t_deadbeef" not in text_out

    conn = kb.connect()
    try:
        assert kb.list_attachments(conn, worker_env) == []
    finally:
        conn.close()


def test_attach_accepts_utf8_text_without_base64(worker_env):
    from pathlib import Path

    from hermes_cli import kanban_db as kb
    from tools import kanban_tools as kt

    text = "# Owner brief\n\nRésumé of the first milestone."
    out = kt._handle_attach(_inline_text_attachment_payload(text))
    result = json.loads(out)
    assert result.get("ok") is True, out
    assert result["size"] == len(text.encode("utf-8"))

    conn = kb.connect()
    try:
        attachments = kb.list_attachments(conn, worker_env)
        assert [item.filename for item in attachments] == ["owner-summary.md"]
        stored = Path(attachments[0].stored_path).read_bytes()
        assert stored == text.encode("utf-8")
    finally:
        conn.close()


def test_attach_requires_exactly_one_inline_content_source(worker_env):
    from hermes_cli import kanban_db as kb
    from tools import kanban_tools as kt

    missing = kt._handle_attach({"filename": "owner-summary.md"})
    both = kt._handle_attach(
        _inline_attachment_payload(
            "Owner-safe base64 text.", content_text="Owner-safe direct text."
        )
    )
    for out in (missing, both):
        assert json.loads(out)["error"] == (
            "provide exactly one of content_base64 or content_text"
        )

    conn = kb.connect()
    try:
        assert kb.list_attachments(conn, worker_env) == []
    finally:
        conn.close()


def test_attach_accepts_clean_text_and_explicit_technical_artifact(worker_env):
    from hermes_cli import kanban_db as kb
    from tools import kanban_tools as kt

    clean = kt._handle_attach(_inline_attachment_payload(
        "# Owner summary\n\nThe first milestone is ready for review."
    ))
    assert json.loads(clean).get("ok") is True

    technical = kt._handle_attach(_inline_attachment_payload(
        "Operator evidence for run_deadbeef and commit " + "a" * 40,
        filename="operator-note.md",
        technical_artifact=True,
    ))
    assert json.loads(technical).get("ok") is True

    conn = kb.connect()
    try:
        assert [a.filename for a in kb.list_attachments(conn, worker_env)] == [
            "owner-summary.md",
            "operator-note.md",
        ]
    finally:
        conn.close()


@pytest.fixture
def allow_private_urls(monkeypatch):
    """Opt the SSRF guard into private/loopback targets for local fixtures.

    Mirrors a user setting HERMES_ALLOW_PRIVATE_URLS on a private network.
    Resets the url_safety process-lifetime cache on both sides so the
    override neither leaks in nor out of the test.
    """
    from tools import url_safety

    monkeypatch.setenv("HERMES_ALLOW_PRIVATE_URLS", "true")
    url_safety._reset_allow_private_cache()
    yield
    url_safety._reset_allow_private_cache()


def test_attach_url_rejects_non_http_scheme(worker_env):
    from tools import kanban_tools as kt

    out = kt._handle_attach_url({"url": "file:///etc/passwd"})
    d = json.loads(out)
    assert "error" in d
    assert "scheme" in d["error"]


# ---------------------------------------------------------------------------
# kanban_attach_url — SSRF guard (tools/url_safety.is_safe_url per hop)
# ---------------------------------------------------------------------------


@pytest.fixture
def default_url_guard(monkeypatch):
    """Force the SSRF guard to its secure default for this test.

    Clears HERMES_ALLOW_PRIVATE_URLS and resets url_safety's process-lifetime
    cache on both sides so a prior test's opt-in can't leak in.
    """
    from tools import url_safety

    monkeypatch.delenv("HERMES_ALLOW_PRIVATE_URLS", raising=False)
    url_safety._reset_allow_private_cache()
    yield
    url_safety._reset_allow_private_cache()


def _assert_attach_url_blocked(worker_env, url):
    """Call kanban_attach_url with ``url`` and assert the SSRF guard fired
    (clean tool error, no attachment row, no network fetch needed)."""
    from hermes_cli import kanban_db as kb
    from tools import kanban_tools as kt

    out = kt._handle_attach_url({"url": url})
    d = json.loads(out)
    assert "error" in d, out
    assert "SSRF" in d["error"] or "blocked" in d["error"].lower(), out
    conn = kb.connect()
    try:
        assert kb.list_attachments(conn, worker_env) == []
    finally:
        conn.close()


def test_attach_url_blocks_loopback(worker_env, default_url_guard):
    """http://127.0.0.1/ is rejected before any connection is made."""
    _assert_attach_url_blocked(worker_env, "http://127.0.0.1/")


def _fake_public_dns(monkeypatch, mapping):
    """Patch url_safety's getaddrinfo so hostnames in ``mapping`` resolve to
    the given (public) IPs and literal IPs resolve to themselves — no real
    DNS or network traffic."""
    import ipaddress
    import socket as _socket

    real_af, real_sock = _socket.AF_INET, _socket.SOCK_STREAM

    def fake_getaddrinfo(host, *args, **kwargs):
        ip = mapping.get(host)
        if ip is None:
            # Literal IPs pass through; unknown hostnames fail like NXDOMAIN.
            try:
                ipaddress.ip_address(host)
            except ValueError:
                raise _socket.gaierror(f"fake DNS: unknown host {host!r}")
            ip = host
        return [(real_af, real_sock, 6, "", (ip, 0))]

    from tools import url_safety
    monkeypatch.setattr(url_safety.socket, "getaddrinfo", fake_getaddrinfo)


class _FakeStreamResponse:
    def __init__(self, *, status_code=200, headers=None, body=b""):
        self.status_code = status_code
        self.headers = headers or {}
        self._body = body

    @property
    def is_redirect(self):
        return 300 <= self.status_code < 400 and "location" in {
            k.lower() for k in self.headers
        }

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def iter_bytes(self, chunk_size):
        for i in range(0, len(self._body), chunk_size):
            yield self._body[i:i + chunk_size]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_attach_url_happy_path_public_host(worker_env, default_url_guard, monkeypatch):
    """A public URL passes the guard and the bytes are stored (mocked fetch)."""
    from pathlib import Path

    import httpx

    from hermes_cli import kanban_db as kb
    from tools import kanban_tools as kt

    _fake_public_dns(monkeypatch, {"files.example.com": "93.184.216.34"})

    payload = b"public fetch body"

    def fake_stream(method, url, **kwargs):
        assert url == "http://files.example.com/docs/spec.pdf"
        return _FakeStreamResponse(
            status_code=200,
            headers={"content-type": "application/pdf; charset=binary"},
            body=payload,
        )

    monkeypatch.setattr(httpx, "stream", fake_stream)

    out = kt._handle_attach_url({"url": "http://files.example.com/docs/spec.pdf"})
    d = json.loads(out)
    assert d.get("ok") is True, out
    assert d["size"] == len(payload)

    conn = kb.connect()
    try:
        atts = kb.list_attachments(conn, worker_env)
        assert [a.filename for a in atts] == ["spec.pdf"]
        assert atts[0].content_type == "application/pdf"
        assert Path(atts[0].stored_path).read_bytes() == payload
    finally:
        conn.close()


def test_attach_url_rejects_internal_refs_before_persist(
    worker_env, default_url_guard, monkeypatch
):
    import httpx

    from hermes_cli import kanban_db as kb
    from tools import kanban_tools as kt

    _fake_public_dns(monkeypatch, {"files.example.com": "93.184.216.34"})

    def fake_stream(method, url, **kwargs):
        return _FakeStreamResponse(
            status_code=200,
            headers={"content-type": "text/markdown"},
            body=b"Owner copy cites t_deadbeef.",
        )

    monkeypatch.setattr(httpx, "stream", fake_stream)
    out = kt._handle_attach_url({
        "url": "http://files.example.com/docs/owner-summary.md"
    })
    result = json.loads(out)
    assert "owner-visible text attachments" in result["error"]

    conn = kb.connect()
    try:
        assert kb.list_attachments(conn, worker_env) == []
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# ITEM31BH — kanban_recommend (owner-review capability advice)
# ---------------------------------------------------------------------------


def _recommend_payload(**overrides):
    from hermes_cli import kanban_db as kb

    payload = {
        "kind": "skill",
        "subject_id": "translation",
        "label": "Load translation",
        "evidence": {
            "schema_version": 1,
            "need": "Repeated capability gap",
            "expected_benefit": "Complete work safely",
            "requested_scope": {
                flag: False for flag in kb.RECOMMENDATION_SCOPE_FLAGS
            },
            "risks": "Low",
            "cost": "No added cost",
            "rollback": "Remove the staged configuration",
        },
    }
    payload.update(overrides)
    if "evidence" not in overrides:
        if payload["kind"] == "permission":
            payload["evidence"]["requested_scope"]["permission_widening"] = True
        elif payload["kind"] == "connection":
            payload["evidence"]["requested_scope"]["connector_access"] = True
    return payload


@pytest.fixture
def recommend_worker_env(monkeypatch, tmp_path):
    """A dispatcher-owned worker whose task is scoped to a project and assigned
    to the *active* profile — the only context kanban_recommend accepts."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_SESSION_ID", raising=False)
    from pathlib import Path as _Path
    monkeypatch.setattr(_Path, "home", lambda: tmp_path)

    from hermes_cli import kanban_db as kb
    from hermes_cli.profiles import get_active_profile_name
    kb._INITIALIZED_PATHS.clear()
    kb.init_db()
    profile = get_active_profile_name()
    conn = kb.connect()
    try:
        tid = kb.create_task(conn, title="recommend-test", assignee=profile)
        kb.claim_task(conn, tid)
        # Stamp the project link directly: create_task drops ids that don't
        # resolve in this profile's projects.db, and the tool only cares that
        # the task row carries one.
        conn.execute("UPDATE tasks SET project_id = 'proj-1' WHERE id = ?", (tid,))
        conn.commit()
    finally:
        conn.close()
    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    return tid


def _recommendation_rows():
    from hermes_cli import kanban_db as kb
    with kb.connect_closing() as conn:
        return conn.execute(
            "SELECT * FROM tasks WHERE task_kind = 'recommendation' "
            "ORDER BY created_at, id"
        ).fetchall()


def _kanban_schema_names(monkeypatch, *, kanban_toolset_enabled=False):
    import tools.kanban_tools as kt  # ensure registered
    from tools.registry import invalidate_check_fn_cache, registry
    from toolsets import resolve_toolset

    monkeypatch.setattr(
        kt, "_profile_has_kanban_toolset", lambda: kanban_toolset_enabled
    )
    invalidate_check_fn_cache()
    schema = registry.get_definitions(set(resolve_toolset("hermes-cli")), quiet=True)
    names = {s["function"].get("name") for s in schema if "function" in s}
    invalidate_check_fn_cache()
    return {n for n in names if n and n.startswith("kanban_")}


def test_recommend_is_in_the_worker_schema(recommend_worker_env, monkeypatch):
    assert "kanban_recommend" in _kanban_schema_names(monkeypatch)


def test_recommend_is_hidden_from_orchestrator_and_plain_chat(monkeypatch, tmp_path):
    """An orchestrator profile routes work but owns no task, so it has no
    trusted scope to recommend from — it must not see the tool even though it
    sees the rest of the kanban surface."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)

    orchestrator = _kanban_schema_names(monkeypatch, kanban_toolset_enabled=True)
    assert "kanban_list" in orchestrator, orchestrator  # the orchestrator surface is live
    assert "kanban_recommend" not in orchestrator
    assert _kanban_schema_names(monkeypatch) == set()  # plain chat sees nothing at all


@pytest.mark.parametrize("context", ["delegated-child", "cron-inherited"])
def test_recommend_is_hidden_from_untrusted_kanban_contexts(
    recommend_worker_env, monkeypatch, context
):
    """HERMES_KANBAN_TASK is set in both, but neither execution owns it."""
    from agent.delegation_context import (
        delegated_child_context,
        non_dispatcher_owned_context,
    )
    ctx = (
        delegated_child_context() if context == "delegated-child"
        else non_dispatcher_owned_context()
    )
    with ctx:
        assert "kanban_recommend" not in _kanban_schema_names(monkeypatch)


def test_recommend_visibility_transitions_within_one_check_fn_cache_window(
    recommend_worker_env,
):
    """The check_fn TTL cache must be partitioned by dispatcher-ownership /
    delegation context (ITEM31BH).

    A worker's schema lookup caches ``_check_kanban_recommend_mode() == True``
    for ~30s. Without partitioning that cache by context, an in-process cron
    job or delegate_task child inheriting the worker's ``HERMES_KANBAN_TASK``
    would see the stale cached ``True`` and leak ``kanban_recommend`` into
    their schema during that window — even though the runtime call itself
    would still refuse. This observes the worker -> cron -> delegated
    transition back-to-back with no ``invalidate_check_fn_cache()`` call
    between lookups, so a regression to the unpartitioned cache would fail it.
    """
    import tools.kanban_tools  # ensure registered
    from agent.delegation_context import (
        delegated_child_context,
        non_dispatcher_owned_context,
    )
    from tools.registry import invalidate_check_fn_cache, registry
    from toolsets import resolve_toolset

    toolset = set(resolve_toolset("hermes-cli"))

    def _names():
        schema = registry.get_definitions(toolset, quiet=True)
        return {s["function"].get("name") for s in schema if "function" in s}

    # Start from a clean cache (setup only — no invalidation between the
    # three observations below).
    invalidate_check_fn_cache()

    # Dispatcher-owned worker: visible, and now cached True for this check_fn.
    assert "kanban_recommend" in _names()

    # In-process cron job inheriting the same HERMES_KANBAN_TASK: hidden,
    # despite the worker's cached True still being within its TTL.
    with non_dispatcher_owned_context():
        assert "kanban_recommend" not in _names()

    # delegate_task child, same process, same inherited env var: hidden too.
    with delegated_child_context():
        assert "kanban_recommend" not in _names()


@pytest.mark.parametrize(
    "kind",
    ["skill", "permission", "connection", "pipeline", "provider_model_policy", "profile_setting"],
)
def test_recommend_publishes_each_kind_with_server_derived_scope(
    recommend_worker_env, kind
):
    from hermes_cli.profiles import get_active_profile_name
    from tools import kanban_tools as kt

    out = kt._handle_recommend(_recommend_payload(
        kind=kind, subject_id=f"subject-{kind}",
        label="Give me this capability", rationale="it keeps coming up",
    ))
    d = json.loads(out)
    assert d.get("ok") is True, out
    profile = get_active_profile_name()
    assert d == {
        "ok": True, "recommendation_id": d["recommendation_id"], "kind": kind,
        "project_id": "proj-1", "target_profile": profile,
        "status": "review", "review_policy": "owner",
    }
    rows = _recommendation_rows()
    assert len(rows) == 1  # one call, at most one recommendation
    row = rows[0]
    assert row["id"] == d["recommendation_id"]
    assert (row["recommendation_kind"], row["status"], row["review_policy"]) == (
        kind, "review", "owner",
    )
    assert (row["project_id"], row["target_profile"]) == ("proj-1", profile)
    # Provenance is fixed by the server from the verified profile and current task.
    assert row["provenance_authority"] == f"hermes-profile:{profile}"
    assert row["provenance_ref"] == f"kanban-task:{recommend_worker_env}"
    assert isinstance(row["provenance_observed_at"], int)
    assert row["assignee"] is None and row["current_run_id"] is None
    assert json.loads(row["recommendation_evidence"]) == _recommend_payload(
        kind=kind
    )["evidence"]
    assert (
        row["recommendation_decision"],
        row["recommendation_effective_state"],
        row["recommendation_lifecycle_version"],
    ) == ("pending", "none", 0)


def test_recommend_response_never_echoes_label_or_rationale(recommend_worker_env):
    from tools import kanban_tools as kt

    out = kt._handle_recommend(_recommend_payload(
        kind="skill", subject_id="translation",
        label="Load the translation skill", rationale="seen repeatedly",
    ))
    assert "Load the translation skill" not in out and "seen repeatedly" not in out
    assert set(json.loads(out)) == {
        "ok", "recommendation_id", "kind", "project_id", "target_profile",
        "status", "review_policy",
    }


def test_recommend_leaves_the_work_task_and_board_untouched(recommend_worker_env):
    """Advice only: recommending must not dispatch, claim, promote, complete,
    archive, or otherwise mutate ordinary board state."""
    from hermes_cli import kanban_db as kb
    from tools import kanban_tools as kt

    with kb.connect_closing() as conn:
        before = dict(
            conn.execute(
                "SELECT * FROM tasks WHERE id = ?", (recommend_worker_env,)
            ).fetchone()
        )
        events_before = len(kb.list_events(conn, recommend_worker_env))
        tasks_before = {t.id for t in kb.list_tasks(conn)}

    assert json.loads(kt._handle_recommend(
        _recommend_payload(kind="permission", subject_id="fs.write", label="Allow writes")
    ))["ok"] is True

    with kb.connect_closing() as conn:
        after = dict(
            conn.execute(
                "SELECT * FROM tasks WHERE id = ?", (recommend_worker_env,)
            ).fetchone()
        )
        assert after == before
        assert len(kb.list_events(conn, recommend_worker_env)) == events_before
        assert {t.id for t in kb.list_tasks(conn)} == tasks_before  # card is not board work


def test_repeat_recommend_returns_the_same_card(recommend_worker_env):
    from tools import kanban_tools as kt

    first = json.loads(kt._handle_recommend(_recommend_payload(
        kind="skill", subject_id="translation", label="Load translation",
    )))
    again = json.loads(kt._handle_recommend(_recommend_payload(
        kind="skill", subject_id="translation",
        label="Please load translation", rationale="asking again",
    )))
    assert again["recommendation_id"] == first["recommendation_id"]
    assert len(_recommendation_rows()) == 1


def _fail_closed_cases():
    return [
        "no-task-in-env", "unknown-task", "no-project-id", "no-assignee",
        "profile-mismatch", "delegated-child", "cron-inherited", "bad-kind",
        "missing-evidence", "permission-without-scope",
    ]


@pytest.mark.parametrize("case", _fail_closed_cases())
def test_recommend_fails_closed_with_zero_writes(
    recommend_worker_env, monkeypatch, case
):
    import contextlib

    from agent.delegation_context import (
        delegated_child_context,
        non_dispatcher_owned_context,
    )
    from hermes_cli import kanban_db as kb
    from tools import kanban_tools as kt

    args = _recommend_payload(kind="skill", subject_id="translation", label="Load translation")
    ctx = contextlib.nullcontext()
    if case == "no-task-in-env":
        monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    elif case == "unknown-task":
        monkeypatch.setenv("HERMES_KANBAN_TASK", "t_deadbeef")
    elif case in {"no-project-id", "no-assignee"}:
        col = "project_id" if case == "no-project-id" else "assignee"
        with kb.connect_closing() as conn:
            conn.execute(
                f"UPDATE tasks SET {col} = NULL WHERE id = ?", (recommend_worker_env,)
            )
            conn.commit()
    elif case == "profile-mismatch":
        with kb.connect_closing() as conn:
            conn.execute(
                "UPDATE tasks SET assignee = 'someone-else' WHERE id = ?",
                (recommend_worker_env,),
            )
            conn.commit()
    elif case == "delegated-child":
        ctx = delegated_child_context()
    elif case == "cron-inherited":
        ctx = non_dispatcher_owned_context()
    elif case == "bad-kind":
        args = {**args, "kind": "install"}
    elif case == "missing-evidence":
        args.pop("evidence")
    elif case == "permission-without-scope":
        args["kind"] = "permission"

    with ctx:
        out = kt._handle_recommend(args)
    d = json.loads(out)
    assert d.get("ok") is not True and d.get("error"), out
    assert _recommendation_rows() == []


def test_recommend_schema_exposes_only_advice_and_required_evidence():
    from hermes_cli import kanban_db as kb
    from tools.kanban_tools import KANBAN_RECOMMEND_SCHEMA as schema

    params = schema["parameters"]
    assert params["additionalProperties"] is False
    assert set(params["properties"]) == {
        "kind", "subject_id", "label", "rationale", "evidence",
    }
    assert params["required"] == ["kind", "subject_id", "label", "evidence"]
    evidence = params["properties"]["evidence"]
    assert evidence["additionalProperties"] is False
    assert set(evidence["required"]) == {
        "schema_version", "need", "expected_benefit", "requested_scope",
        "risks", "cost", "rollback",
    }
    scope = evidence["properties"]["requested_scope"]
    assert scope["additionalProperties"] is False
    assert set(scope["properties"]) == set(kb.RECOMMENDATION_SCOPE_FLAGS)
    assert set(scope["required"]) == set(kb.RECOMMENDATION_SCOPE_FLAGS)

    # The worker can describe evidence, but cannot decide or apply anything.
    def _keys(value):
        if isinstance(value, dict):
            return set(value) | set().union(*(_keys(v) for v in value.values()), set())
        if isinstance(value, list):
            return set().union(*(_keys(v) for v in value), set())
        return set()
    assert _keys(params).isdisjoint({
        "board", "task_id", "project_id", "target_profile", "provenance",
        "decision", "authority", "gate_ref", "approve", "reject", "apply",
        "config_identity", "rollback_identity", "readback_identity", "command",
    })
    assert '"type": "array"' not in json.dumps(params)


def test_recommend_kind_enum_tracks_the_db_and_adds_exactly_one_tool():
    from hermes_cli import kanban_db as kb
    from tools.kanban_tools import KANBAN_RECOMMEND_SCHEMA, _RECOMMENDATION_KINDS
    from toolsets import TOOLSETS

    assert set(_RECOMMENDATION_KINDS) == kb.VALID_RECOMMENDATION_KINDS
    assert (
        set(KANBAN_RECOMMEND_SCHEMA["parameters"]["properties"]["kind"]["enum"])
        == kb.VALID_RECOMMENDATION_KINDS
    )
    # One new tool on the existing toolset — no new registry, route, or surface.
    assert "kanban_recommend" in TOOLSETS["kanban"]["tools"]


def test_create_on_plain_board_keeps_the_hand_set_route(worker_env):
    from tools import kanban_tools as kt
    from hermes_cli import kanban_db as kb

    d = json.loads(kt._handle_create({
        "title": "hand-routed child",
        "assignee": "raphael-verifier",
        "model": "gpt-5.6-sol",
        "provider": "openai-codex",
    }))
    assert d["ok"] is True, d
    assert d["route_pinned"] is False
    conn = kb.connect()
    try:
        child = kb.get_task(conn, d["task_id"])
        assert (child.model_override, child.provider_override) == ("gpt-5.6-sol", "openai-codex")
        assert not child.model_policy_lock
    finally:
        conn.close()


def test_create_on_governed_board_refuses_provider_only(worker_env, monkeypatch):
    from tools import kanban_tools as kt
    from hermes_cli import kanban_db as kb

    _govern_current_board(kb)
    _stub_admitted_route(monkeypatch)
    d = json.loads(kt._handle_create({
        "title": "provider only", "assignee": "raphael-verifier", "provider": "openai-codex",
    }))
    assert d.get("ok") is not True
    assert "owner-governed" in d["error"]


def test_create_governance_follows_the_pinned_database_not_the_board_argument(worker_env, monkeypatch):
    from tools import kanban_tools as kt
    from hermes_cli import kanban_db as kb

    _govern_current_board(kb)
    _stub_admitted_route(monkeypatch)
    kb.write_board_metadata("plain", name="Plain")
    # Explicitly, because opening a board no longer creates its store.
    kb.init_db(board="plain")
    default_db = kb.kanban_db_path(board="default")
    plain_db = kb.kanban_db_path(board="plain")

    def count(board):
        conn = kb.connect(board=board)
        try:
            return len(kb.list_tasks(conn))
        finally:
            conn.close()

    before = {b: count(b) for b in ("default", "plain")}
    hand_set = {"assignee": "raphael-verifier", "model": "gpt-5.6-sol", "provider": "openai-codex"}
    # A worker pinned to the governed database asks for a plain board.
    monkeypatch.setenv("HERMES_KANBAN_DB", str(default_db))
    d = json.loads(kt._handle_create({"title": "escape attempt", "board": "plain", **hand_set}))
    assert d.get("ok") is not True
    assert "does not match" in d["error"]
    # A worker pinned to a plain database names the governed board.
    monkeypatch.setenv("HERMES_KANBAN_DB", str(plain_db))
    d = json.loads(kt._handle_create({"title": "wrong claim", "board": "default", **hand_set}))
    assert d.get("ok") is not True
    assert "does not match" in d["error"]
    monkeypatch.delenv("HERMES_KANBAN_DB")
    assert {b: count(b) for b in ("default", "plain")} == before


def test_create_refuses_a_board_claim_on_an_unmappable_pinned_database(worker_env, monkeypatch, tmp_path):
    from tools import kanban_tools as kt
    from hermes_cli import kanban_db as kb

    foreign = tmp_path / "legacy" / "custom.db"
    kb.init_db(foreign)
    monkeypatch.setenv("HERMES_KANBAN_DB", str(foreign))
    d = json.loads(kt._handle_create({
        "title": "claims a board", "assignee": "raphael-verifier", "board": "default",
    }))
    assert d.get("ok") is not True
    assert "does not match" in d["error"]
    conn = kb.connect()
    try:
        assert kb.list_tasks(conn) == []
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Run-to-session link written at the first heartbeat
# ---------------------------------------------------------------------------

def test_heartbeat_links_the_run_to_this_workers_session(monkeypatch, worker_env):
    """kanban_heartbeat must hand the kernel this run's session id."""
    from tools import kanban_tools as kt

    monkeypatch.setenv("HERMES_SESSION_ID", "20260920_011122_695773")
    out = kt._handle_heartbeat({})
    assert json.loads(out)["ok"] is True

    from hermes_cli import kanban_db as kb
    conn = kb.connect()
    try:
        meta = kb.latest_run(conn, worker_env).metadata
    finally:
        conn.close()
    assert meta["worker_session_id"] == "20260920_011122_695773"


def test_heartbeat_link_is_scoped_to_this_workers_own_task(monkeypatch, worker_env):
    """A process may only offer a session for the task it is running."""
    from tools import kanban_tools as kt

    monkeypatch.setenv("HERMES_SESSION_ID", "sess-x")
    assert kt._worker_session_id(worker_env) == "sess-x"
    assert kt._worker_session_id("t_someone_else") is None
    monkeypatch.setenv("HERMES_SESSION_ID", "   ")
    assert kt._worker_session_id(worker_env) is None
    monkeypatch.delenv("HERMES_SESSION_ID", raising=False)
    assert kt._worker_session_id(worker_env) is None


def test_runtime_receipt_can_read_another_profiles_session_store(monkeypatch):
    """The kernel stamps endings for runs owned by other profiles."""
    from tools import kanban_tools as kt

    seen = {}
    monkeypatch.setenv("HERMES_PROFILE", "this-process")

    def _fake_get_profile_dir(profile):
        seen["profile"] = profile
        raise RuntimeError("stop after the profile is chosen")

    import hermes_cli.profiles as profiles
    monkeypatch.setattr(profiles, "get_profile_dir", _fake_get_profile_dir)
    assert kt._worker_runtime_receipt("s1", profile="run-owner") is None
    assert seen["profile"] == "run-owner"


def _capability_session(db, session_id, calls):
    """Write one session transcript from ``(name, arguments, result)`` calls.

    ``result`` is what the handler reported back and is written as the tool
    result row's content; ``arguments`` is only what the model asked for. The
    two are recorded separately so a test can make them disagree, which is the
    whole point of deriving the receipt from the result.
    """
    db.create_session(session_id, source="kanban", model="m", profile_name="test-worker")
    for name, arguments, result in calls:
        if arguments is not None:
            db.append_message(session_id, "assistant", content="", tool_calls=[
                {"id": "c", "type": "function", "function": {
                    "name": name, "arguments": json.dumps(arguments)}}])
        content = result if isinstance(result, str) else json.dumps(result)
        db.append_message(session_id, "tool", content=content, tool_name=name, tool_call_id="c")


def _served(name):
    """A skill tool result in the shape its handler really reports on success."""
    return {"success": True, "name": name, "content": "..."}


def test_capability_receipt_records_bounded_session_evidence(monkeypatch, worker_env, tmp_path):
    """The receipt records the skills, tools and connections the run really used."""
    from hermes_state import SessionDB
    from hermes_cli import profiles
    from tools import kanban_tools as kt

    profile_dir = tmp_path / "cap-profile"
    profile_dir.mkdir()
    session_id = "cap-session"
    db = SessionDB(db_path=profile_dir / "state.db")
    try:
        _capability_session(db, session_id, [
            ("kanban_show", {}, "out"),
            ("terminal", {"command": "ls"}, "out"),
            ("terminal", {"command": "pwd"}, "out"),
            ("skill_view", {"name": "claude-code"}, _served("claude-code")),
            # A successful skill_manage write reports no name of its own, so it
            # contributes the tool but no skill -- exactly what its handler said.
            ("skill_manage", {"name": "kanban-flow", "action": "patch"},
             {"success": True, "message": "Patched SKILL.md in skill 'kanban-flow'."}),
            ("mcp__opensandbox_agent_factory__command_run", {"command": "x"}, "out"),
            ("mcp__github__create_issue", {"title": "t"}, "out"),
        ])
        db.update_token_counts(session_id, input_tokens=10, output_tokens=4,
            model="served-model", billing_provider="served-provider",
            estimated_cost_usd=0.01, cost_status="estimated",
            cost_source="official_docs_snapshot", api_call_count=1)
    finally:
        db.close()

    monkeypatch.setattr(profiles, "get_profile_dir", lambda _profile: profile_dir)
    receipt = kt._worker_runtime_receipt(session_id)

    assert receipt["schema_version"] == 3
    capability = receipt["capability"]
    assert capability["schema_version"] == 1
    assert capability["source"] == "session-tool-calls"
    assert capability["skills"] == ["claude-code"]
    assert capability["tools"] == ["kanban_show", "skill_manage", "skill_view", "terminal"]
    assert capability["connections"] == ["github", "opensandbox_agent_factory"]
    assert capability["truncated"] is False
    assert capability["skills_truncated"] is False
    assert capability["tools_truncated"] is False
    assert capability["connections_truncated"] is False


def test_capability_skills_come_from_the_result_not_the_request(monkeypatch, worker_env, tmp_path):
    """A name the model only typed never reaches the owner-facing receipt.

    The request argument is the model's own words: it proves what was asked
    for, not what ran. Deriving the list from it would let any invented
    string -- here a secret-shaped one -- be published as this run's own
    accounting, so the name must come from the handler's result, exactly as
    the tools and connections lists beside it already do.
    """
    from hermes_state import SessionDB
    from hermes_cli import profiles
    from tools import kanban_tools as kt

    profile_dir = tmp_path / "claimed-profile"
    profile_dir.mkdir()
    session_id = "claimed-session"
    secret_shaped = "sk-" + "a" * 60
    db = SessionDB(db_path=profile_dir / "state.db")
    try:
        _capability_session(db, session_id, [
            # The model asks for one name; the handler serves another.
            ("skill_view", {"name": secret_shaped}, _served("really-served")),
            # The handler refused outright -- the request names a skill anyway.
            ("skill_view", {"name": "never-loaded"},
             {"success": False, "error": "Skill 'never-loaded' not found."}),
        ])
        db.update_token_counts(session_id, input_tokens=10, output_tokens=4,
            model="served-model", billing_provider="served-provider",
            estimated_cost_usd=0.01, cost_status="estimated",
            cost_source="official_docs_snapshot", api_call_count=1)
    finally:
        db.close()

    monkeypatch.setattr(profiles, "get_profile_dir", lambda _profile: profile_dir)
    capability = kt._worker_runtime_receipt(session_id)["capability"]

    assert capability["skills"] == ["really-served"]
    assert secret_shaped not in capability["skills"]
    assert "never-loaded" not in capability["skills"]
    # The call itself still happened, so the tool stays on the evidence list.
    assert capability["tools"] == ["skill_view"]


def test_capability_skill_name_requires_reported_success():
    """Each non-success result shape contributes nothing.

    A staged write is the sharp one: the gate reports ``success`` for having
    recorded the request, but nothing was created, loaded or executed.
    """
    from tools import kanban_tools as kt

    served = {"success": True, "name": "served-skill"}
    assert kt._capability_skill_name({"content": json.dumps(served)}) == "served-skill"

    for content in (
        json.dumps({"success": False, "name": "failed-skill"}),   # handler refused
        json.dumps({"name": "no-verdict-skill"}),                 # no success verdict
        json.dumps({"success": True}),                            # served, names none
        json.dumps({"success": True, "name": "a b"}),             # not a capability name
        json.dumps(["success", "name"]),                          # not an object
        "not json at all",                                        # unparseable
        None,                                                     # no content
    ):
        assert kt._capability_skill_name({"content": content}) is None


def test_capability_receipt_bounds_each_list_with_its_own_flag():
    """A capped list is never readable as a complete one."""
    from tools import kanban_tools as kt

    many = [f"tool-{i:03d}" for i in range(kt._CAPABILITY_MAX_NAMES + 5)]
    capability = kt._capability_receipt(["one-skill"], many, ["srv"], source="session-tool-calls")

    assert len(capability["tools"]) == kt._CAPABILITY_MAX_NAMES
    assert capability["tools"] == sorted(many)[:kt._CAPABILITY_MAX_NAMES]
    assert capability["tools_truncated"] is True
    assert capability["skills_truncated"] is False
    assert capability["connections_truncated"] is False
    assert capability["truncated"] is True


def test_capability_receipt_reports_unavailable_rather_than_inventing(monkeypatch, worker_env, tmp_path):
    """A session-store read failure records no evidence, not a guessed list."""
    from hermes_state import SessionDB
    from hermes_cli import profiles
    from tools import kanban_tools as kt

    profile_dir = tmp_path / "broken-profile"
    profile_dir.mkdir()
    session_id = "broken-session"
    db = SessionDB(db_path=profile_dir / "state.db")
    try:
        db.create_session(session_id, source="kanban", model="m", profile_name="test-worker")
        db.update_token_counts(session_id, input_tokens=10, output_tokens=4,
            model="served-model", billing_provider="served-provider",
            estimated_cost_usd=0.01, cost_status="estimated",
            cost_source="official_docs_snapshot", api_call_count=1)
    finally:
        db.close()

    monkeypatch.setattr(profiles, "get_profile_dir", lambda _profile: profile_dir)

    def _boom(self, *a, **k):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(SessionDB, "get_messages", _boom)
    receipt = kt._worker_runtime_receipt(session_id)

    # The route-and-cost keys stay exactly as today: best-effort by contract.
    assert receipt["model"] == "served-model"
    assert receipt["cost"]["state"] == "estimated"
    assert receipt["capability"] == {
        "schema_version": 1,
        "skills": [], "skills_truncated": False,
        "tools": [], "tools_truncated": False,
        "connections": [], "connections_truncated": False,
        "source": "unavailable", "truncated": True,
    }


def test_capability_receipt_reports_only_session_derived_skills(monkeypatch, worker_env, tmp_path):
    """A skill force-loaded on the card but never called is not reported.

    The receipt is built for a run identified by its session, so the card can
    only be reached through this process's environment — which names the run's
    own card just for a worker stamping itself. Reading it would make the same
    field mean "what this run used" on one ending and "what some other card
    declared" on the next, so ``skills`` is session evidence only.
    """
    from hermes_state import SessionDB
    from hermes_cli import profiles, kanban_db as kb
    from tools import kanban_tools as kt

    profile_dir = tmp_path / "forced-profile"
    profile_dir.mkdir()
    session_id = "forced-session"
    db = SessionDB(db_path=profile_dir / "state.db")
    try:
        _capability_session(db, session_id, [
            ("skill_view", {"name": "called-skill"}, _served("called-skill"))])
        db.update_token_counts(session_id, input_tokens=10, output_tokens=4,
            model="served-model", billing_provider="served-provider",
            estimated_cost_usd=0.01, cost_status="estimated",
            cost_source="official_docs_snapshot", api_call_count=1)
    finally:
        db.close()

    conn = kb.connect()
    try:
        conn.execute("UPDATE tasks SET skills = ? WHERE id = ?",
                     (json.dumps(["forced-skill-never-called"]), worker_env))
        conn.commit()
    finally:
        conn.close()

    monkeypatch.setattr(profiles, "get_profile_dir", lambda _profile: profile_dir)
    capability = kt._worker_runtime_receipt(session_id)["capability"]

    assert capability["skills"] == ["called-skill"]
    assert capability["source"] == "session-tool-calls"
    assert capability["skills_truncated"] is False
    assert capability["truncated"] is False


@pytest.mark.parametrize("foreign_card", [False, True])
def test_capability_receipt_is_bound_to_the_run_not_the_process(monkeypatch, worker_env, tmp_path, foreign_card):
    """An ending booked outside the run's own worker reports the run's skills.

    The kernel stamps crashed, timed-out, reclaimed, stale and spawn-failed
    endings from the dispatcher process, which carries no card in its
    environment or a different one. Either way the receipt must carry only what
    this session did, never another card's declared skills.
    """
    from hermes_state import SessionDB
    from hermes_cli import profiles, kanban_db as kb
    from tools import kanban_tools as kt

    profile_dir = tmp_path / "kernel-profile"
    profile_dir.mkdir()
    session_id = "kernel-session"
    db = SessionDB(db_path=profile_dir / "state.db")
    try:
        _capability_session(db, session_id, [
            ("skill_view", {"name": "skill-this-run-used"},
             _served("skill-this-run-used"))])
        db.update_token_counts(session_id, input_tokens=10, output_tokens=4,
            model="served-model", billing_provider="served-provider",
            estimated_cost_usd=0.01, cost_status="estimated",
            cost_source="official_docs_snapshot", api_call_count=1)
    finally:
        db.close()

    conn = kb.connect()
    try:
        conn.execute("UPDATE tasks SET skills = ? WHERE id = ?",
                     (json.dumps(["skill-forced-on-this-card"]), worker_env))
        if foreign_card:
            other = kb.create_task(conn, title="another-card", assignee="test-worker")
            conn.execute("UPDATE tasks SET skills = ? WHERE id = ?",
                         (json.dumps(["skill-forced-on-another-card"]), other))
        conn.commit()
    finally:
        conn.close()

    # The stamping process is not this run's worker: it names another card, or
    # no card at all.
    if foreign_card:
        monkeypatch.setenv("HERMES_KANBAN_TASK", other)
    else:
        monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    monkeypatch.setattr(profiles, "get_profile_dir", lambda _profile: profile_dir)
    capability = kt._worker_runtime_receipt(session_id)["capability"]

    assert capability["skills"] == ["skill-this-run-used"]
    assert capability["source"] == "session-tool-calls"
    assert capability["truncated"] is False


# ---------------------------------------------------------------------------
# kanban_read: bounded window onto this task's own attachment or body
# ---------------------------------------------------------------------------

def _kanban_worker_schema_names(monkeypatch):
    """Tool names a dispatcher-spawned worker actually sees.

    Mirrors model_tools' worker path: the ``kanban`` toolset is folded in for
    a dispatcher-owned worker, then each entry's own check_fn decides.
    """
    import tools.kanban_tools  # noqa: F401  (ensure registered)
    from tools.registry import invalidate_check_fn_cache, registry
    from toolsets import resolve_toolset

    invalidate_check_fn_cache()
    schema = registry.get_definitions(set(resolve_toolset("kanban")), quiet=True)
    names = {s["function"].get("name") for s in schema if "function" in s}
    invalidate_check_fn_cache()
    return {n for n in names if n and n.startswith("kanban_")}


def _attach_text(task_id, filename, text):
    from hermes_cli import kanban_db as kb
    with kb.connect_closing() as conn:
        return kb.store_attachment_bytes(
            conn, task_id, filename, text.encode("utf-8"),
            content_type="text/plain", uploaded_by="owner",
        )


def test_read_returns_exactly_the_requested_attachment_range(worker_env):
    """An attachment's content comes back byte for byte for a given window."""
    from tools import kanban_tools as kt

    text = "".join(f"line {i:04d}\n" for i in range(400))
    att_id = _attach_text(worker_env, "analysis.md", text)

    d = json.loads(kt._handle_read({"attachment_id": att_id, "offset": 100, "limit": 250}))
    assert d["ok"] is True
    assert d["content"] == text[100:350]
    assert d["source"] == "attachment"
    assert d["attachment_id"] == att_id
    assert d["filename"] == "analysis.md"
    assert d["offset"] == 100
    assert d["returned"] == 250
    assert d["total"] == len(text)
    assert d["has_more"] is True

    # The last window reports no more remaining, and the windows reassemble
    # into the original content with nothing lost or duplicated.
    tail = json.loads(kt._handle_read(
        {"attachment_id": att_id, "offset": len(text) - 10, "limit": 4000}))
    assert tail["content"] == text[-10:]
    assert tail["has_more"] is False
    assert tail["returned"] == 10


def test_read_defaults_to_the_task_body_when_no_attachment_is_named(worker_env):
    from hermes_cli import kanban_db as kb
    from tools import kanban_tools as kt

    body = "B" * 5000
    with kb.connect_closing() as conn:
        conn.execute("UPDATE tasks SET body = ? WHERE id = ?", (body, worker_env))
        conn.commit()

    d = json.loads(kt._handle_read({}))
    assert d["source"] == "body"
    assert d["attachment_id"] is None
    assert d["total"] == 5000
    # The default window is bounded, so this tool's own reply can never become
    # the oversized record it exists to page through.
    assert d["returned"] == len(d["content"]) <= kt._KANBAN_READ_MAX_LIMIT
    assert d["has_more"] is True
    assert d["content"] == body[:d["returned"]]


def test_read_refuses_out_of_bounds_and_path_escaping_requests(worker_env):
    """Out-of-range windows are refused, and a stored path pointing outside the
    task's attachments dir is refused by the same storage-identity check the
    download path uses — never served."""
    from hermes_cli import kanban_db as kb
    from tools import kanban_tools as kt

    att_id = _attach_text(worker_env, "small.txt", "0123456789")

    past_end = json.loads(kt._handle_read({"attachment_id": att_id, "offset": 99}))
    assert "error" in past_end and "offset" in past_end["error"]
    assert "content" not in past_end

    for bad in ({"offset": -1}, {"limit": 0},
                {"limit": kt._KANBAN_READ_MAX_LIMIT + 1}, {"limit": "lots"}):
        out = json.loads(kt._handle_read({"attachment_id": att_id, **bad}))
        assert "error" in out, (bad, out)
        assert "content" not in out

    # Repoint the row at a file outside the attachments directory, exactly the
    # shape kanban_db.read_attachment_bytes exists to reject.
    with kb.connect_closing() as conn:
        outside = kb.attachments_root().parent / "secret.txt"
        outside.write_text("TOP SECRET", encoding="utf-8")
        conn.execute("UPDATE task_attachments SET stored_path = ? WHERE id = ?",
                     (str(outside), att_id))
        conn.commit()

    out = json.loads(kt._handle_read({"attachment_id": att_id}))
    assert "error" in out, out
    assert "content" not in out
    assert "TOP SECRET" not in json.dumps(out)
    assert outside.read_text(encoding="utf-8") == "TOP SECRET"  # untouched


def test_read_unknown_attachment_id_is_a_structured_error(worker_env):
    """Not a crash, and not a silently empty window."""
    from tools import kanban_tools as kt

    for bad_id in (999999, "not-a-number"):
        out = json.loads(kt._handle_read({"attachment_id": bad_id}))
        assert "error" in out, out
        assert out.get("ok") is not True
        assert "content" not in out


def test_read_refuses_an_attachment_belonging_to_another_task(worker_env):
    from hermes_cli import kanban_db as kb
    from tools import kanban_tools as kt

    with kb.connect_closing() as conn:
        other = kb.create_task(conn, title="other", assignee="someone-else")
    other_att = _attach_text(other, "theirs.txt", "not yours")

    out = json.loads(kt._handle_read({"attachment_id": other_att}))
    assert "error" in out, out
    assert "not yours" not in json.dumps(out)


def test_read_refuses_a_foreign_task_id_named_with_its_own_attachment(worker_env):
    """Naming another card's task_id must not unlock that card's attachment.

    The ownership check is against the caller's own task (HERMES_KANBAN_TASK),
    not against whatever task_id the caller supplies, so passing the foreign
    task_id alongside its own attachment id is refused with none of the
    content -- the same boundary kanban_show and kanban_attachments hold.
    """
    from hermes_cli import kanban_db as kb
    from tools import kanban_tools as kt

    secret = "CROSS-CARD ATTACHMENT SECRET"
    with kb.connect_closing() as conn:
        other = kb.create_task(conn, title="other", assignee="someone-else")
    other_att = _attach_text(other, "theirs.txt", secret)

    out = json.loads(
        kt._handle_read({"task_id": other, "attachment_id": other_att})
    )
    assert "error" in out, out
    assert out.get("ok") is not True
    assert "content" not in out
    assert secret not in json.dumps(out)


def test_read_a_child_reads_its_parents_attachment(monkeypatch, tmp_path):
    """As the dispatcher runs a worker: pinned DB and board, own task, profile
    home. The check task reads the document its parent wrote on the same board,
    and gets back exactly the bytes written here."""
    from hermes_cli import kanban_db as kb
    from tools.registry import registry

    root = _status_report_env(
        monkeypatch, tmp_path, profile="worker", has_kanban_toolset=False
    )
    _seed_board("own-board", [{"title": "the check card"}])
    own_db = kb.kanban_db_path(board="own-board")
    data = "".join(f"finding {i:03d}\n" for i in range(300)).encode("utf-8")
    with kb.connect_closing(board="own-board") as conn:
        tid = kb.list_tasks(conn, status="ready")[0].id
        parent = kb.create_task(
            conn, title="the writer card", assignee="worker", board="own-board"
        )
        kb.link_tasks(conn, parent, tid)
        att_id = kb.store_attachment_bytes(
            conn, parent, "report.md", data,
            content_type="text/plain", uploaded_by="worker", board="own-board",
        )
        # The writer finishes before the check card is claimed, so the claim
        # freezes it as an input of the check card's run.
        assert kb.complete_task(conn, parent, fire_lifecycle_hook=False)
        assert kb.claim_task(conn, tid) is not None

    profile_home = root / "profiles" / "worker"
    profile_home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(profile_home))
    monkeypatch.setenv("HERMES_KANBAN_DB", str(own_db))
    monkeypatch.setenv("HERMES_KANBAN_BOARD", "own-board")
    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)

    d = json.loads(registry.dispatch("kanban_read", {"attachment_id": att_id}))
    assert d.get("ok") is True, d
    assert (d["task_id"], d["source"], d["attachment_id"], d["filename"]) == (
        tid, "attachment", att_id, "report.md"
    )
    # The independent count: the bytes this test wrote, all of them.
    assert d["content"].encode("utf-8") == data
    assert d["total"] == len(data)
    assert d["has_more"] is False


def test_read_a_parent_reads_its_childs_attachment(worker_env):
    """A milestone root reads the document its child wrote."""
    from hermes_cli import kanban_db as kb
    from tools import kanban_tools as kt

    text = "".join(f"child result {i:03d}\n" for i in range(100))
    with kb.connect_closing() as conn:
        child = kb.create_task(
            conn, title="child", assignee="someone-else", parents=[worker_env]
        )
    att_id = _attach_text(child, "result.md", text)

    d = json.loads(kt._handle_read({"attachment_id": att_id}))
    assert d.get("ok") is True, d
    assert (d["task_id"], d["source"], d["attachment_id"], d["filename"]) == (
        worker_env, "attachment", att_id, "result.md"
    )
    assert d["content"] == text
    assert d["total"] == len(text)


def test_read_refuses_an_unlinked_tasks_attachment(worker_env):
    """With a parent and a child linked, a task linked to neither gets the
    same refusal as another task's attachment, and none of its content."""
    from hermes_cli import kanban_db as kb
    from tools import kanban_tools as kt

    secret = "UNLINKED TASK SECRET"
    with kb.connect_closing() as conn:
        parent = kb.create_task(conn, title="parent", assignee="someone-else")
        kb.link_tasks(conn, parent, worker_env)
        kb.create_task(
            conn, title="child", assignee="someone-else", parents=[worker_env]
        )
        other = kb.create_task(conn, title="unlinked", assignee="someone-else")
    other_att = _attach_text(other, "theirs.txt", secret)

    out = json.loads(kt._handle_read({"attachment_id": other_att}))
    assert out == {"error": f"attachment {other_att} not found on task {worker_env}"}
    assert secret not in json.dumps(out)


def test_read_refuses_a_grandparents_attachment(worker_env):
    """A parent's parent linked after the claim is not among the inputs the
    claim froze: same refusal."""
    from hermes_cli import kanban_db as kb
    from tools import kanban_tools as kt

    secret = "GRANDPARENT SECRET"
    with kb.connect_closing() as conn:
        grandparent = kb.create_task(
            conn, title="grandparent", assignee="someone-else"
        )
        parent = kb.create_task(
            conn, title="parent", assignee="someone-else", parents=[grandparent]
        )
        kb.link_tasks(conn, parent, worker_env)
        assert kb.parent_ids(conn, worker_env) == [parent]
        assert kb.parent_ids(conn, parent) == [grandparent]
    gp_att = _attach_text(grandparent, "plan.md", secret)

    out = json.loads(kt._handle_read({"attachment_id": gp_att}))
    assert out == {"error": f"attachment {gp_att} not found on task {worker_env}"}
    assert secret not in json.dumps(out)


def test_read_refuses_a_siblings_attachment(worker_env):
    """A task that only shares a parent is not linked: same refusal."""
    from hermes_cli import kanban_db as kb
    from tools import kanban_tools as kt

    secret = "SIBLING SECRET"
    with kb.connect_closing() as conn:
        parent = kb.create_task(conn, title="parent", assignee="someone-else")
        kb.link_tasks(conn, parent, worker_env)
        sibling = kb.create_task(
            conn, title="sibling", assignee="someone-else", parents=[parent]
        )
        assert kb.child_ids(conn, parent) == sorted([worker_env, sibling])
    sib_att = _attach_text(sibling, "notes.md", secret)

    out = json.loads(kt._handle_read({"attachment_id": sib_att}))
    assert out == {"error": f"attachment {sib_att} not found on task {worker_env}"}
    assert secret not in json.dumps(out)


def _claimed_check_task(monkeypatch):
    """structure -> copy -> check, run as the dispatcher runs it: both inputs
    are done before check is claimed, so the claim freezes both as its run's
    inputs. Makes this worker check's and returns the three ids."""
    from hermes_cli import kanban_db as kb

    with kb.connect_closing() as conn:
        structure = kb.create_task(conn, title="structure", assignee="someone-else")
        assert kb.complete_task(conn, structure, fire_lifecycle_hook=False)
        copy = kb.create_task(
            conn, title="copy", assignee="someone-else", parents=[structure]
        )
        assert kb.complete_task(conn, copy, fire_lifecycle_hook=False)
        check = kb.create_task(
            conn, title="check", assignee="test-worker", parents=[copy]
        )
        run_id = kb.claim_task(conn, check).current_run_id
        assert kb.claimed_artifact_input_ids(conn, check, run_id) == sorted(
            [structure, copy]
        )
    monkeypatch.setenv("HERMES_KANBAN_TASK", check)
    return structure, copy, check


def test_read_reads_an_ancestor_two_links_away_that_its_run_inputs_hold(
    worker_env, monkeypatch
):
    """The claimed check task reads the structure task's document: a
    grandparent, held by the inputs its run's claim froze."""
    from tools import kanban_tools as kt

    structure, _, check = _claimed_check_task(monkeypatch)
    text = "".join(f"section {i:03d}\n" for i in range(200))
    att_id = _attach_text(structure, "structure.md", text)

    d = json.loads(kt._handle_read({"attachment_id": att_id}))
    assert d.get("ok") is True, d
    assert (d["task_id"], d["source"], d["attachment_id"], d["filename"]) == (
        check, "attachment", att_id, "structure.md"
    )
    assert d["content"] == text
    assert d["total"] == len(text)


@pytest.mark.parametrize(
    "relation",
    ["sibling", "unrelated", "grandchild", "ancestor linked after the claim"],
)
def test_read_refuses_a_task_outside_its_run_inputs_and_children(
    worker_env, monkeypatch, relation
):
    """With copy and structure frozen as its run's inputs, the check task still
    gets the existing refusal, and none of the content, for a sibling, an
    unrelated task, a grandchild and an ancestor linked after the claim."""
    from hermes_cli import kanban_db as kb
    from tools import kanban_tools as kt

    structure, copy, check = _claimed_check_task(monkeypatch)
    with kb.connect_closing() as conn:
        if relation == "sibling":
            target = kb.create_task(
                conn, title="sibling", assignee="someone-else", parents=[copy]
            )
        elif relation == "unrelated":
            target = kb.create_task(conn, title="unrelated", assignee="someone-else")
        elif relation == "grandchild":
            child = kb.create_task(
                conn, title="child", assignee="someone-else", parents=[check]
            )
            target = kb.create_task(
                conn, title="grandchild", assignee="someone-else", parents=[child]
            )
        else:
            # A grandparent now, as structure is, but not frozen into the run.
            target = kb.create_task(conn, title="late", assignee="someone-else")
            kb.link_tasks(conn, target, copy)
            assert kb.parent_ids(conn, copy) == sorted([structure, target])
            run_id = kb.get_task(conn, check).current_run_id
            assert target not in kb.claimed_artifact_input_ids(conn, check, run_id)
    secret = f"{relation.upper()} SECRET"
    att_id = _attach_text(target, "theirs.md", secret)

    out = json.loads(kt._handle_read({"attachment_id": att_id}))
    assert out == {"error": f"attachment {att_id} not found on task {check}"}
    assert secret not in json.dumps(out)


def test_read_with_an_unreadable_claim_reads_only_its_own_and_its_children(
    worker_env, monkeypatch
):
    """A run whose claim payload cannot be read fails closed: the task reads
    its own and its direct children's attachments and nothing else, not even
    its direct parent's."""
    from hermes_cli import kanban_db as kb
    from tools import kanban_tools as kt

    structure, copy, check = _claimed_check_task(monkeypatch)
    with kb.connect_closing() as conn:
        child = kb.create_task(
            conn, title="child", assignee="someone-else", parents=[check]
        )
        run_id = kb.get_task(conn, check).current_run_id
        conn.execute(
            "UPDATE task_events SET payload = '{not json' "
            "WHERE task_id = ? AND run_id = ? AND kind = 'claimed'",
            (check, run_id),
        )
        conn.commit()
        assert kb.claimed_artifact_input_ids(conn, check, run_id) == []
    readable = {check: "OWN TEXT", child: "CHILD TEXT"}
    refused = {copy: "PARENT SECRET", structure: "GRANDPARENT SECRET"}
    att_ids = {
        task: _attach_text(task, "doc.md", text)
        for task, text in {**readable, **refused}.items()
    }

    for task, text in readable.items():
        d = json.loads(kt._handle_read({"attachment_id": att_ids[task]}))
        assert (d.get("ok"), d.get("content")) == (True, text), d
    for task, secret in refused.items():
        att_id = att_ids[task]
        out = json.loads(kt._handle_read({"attachment_id": att_id}))
        assert out == {"error": f"attachment {att_id} not found on task {check}"}
        assert secret not in json.dumps(out)


def test_read_a_grandparents_document_in_the_dispatcher_environment(
    monkeypatch, tmp_path
):
    """As the dispatcher runs a worker: pinned DB and board, own task, profile
    home under the root. The check task reads the structure task's document,
    two links away on its own board, and gets back exactly the bytes written
    here."""
    from hermes_cli import kanban_db as kb
    from tools.registry import registry

    root = _status_report_env(
        monkeypatch, tmp_path, profile="worker", has_kanban_toolset=False
    )
    _seed_board("own-board", [])
    own_db = kb.kanban_db_path(board="own-board")
    data = "".join(f"section {i:03d}\n" for i in range(300)).encode("utf-8")
    with kb.connect_closing(board="own-board") as conn:
        structure = kb.create_task(
            conn, title="structure", assignee="worker", board="own-board"
        )
        att_id = kb.store_attachment_bytes(
            conn, structure, "structure.md", data,
            content_type="text/plain", uploaded_by="worker", board="own-board",
        )
        assert kb.complete_task(conn, structure, fire_lifecycle_hook=False)
        copy = kb.create_task(
            conn, title="copy", assignee="worker", board="own-board",
            parents=[structure],
        )
        assert kb.complete_task(conn, copy, fire_lifecycle_hook=False)
        tid = kb.create_task(
            conn, title="check", assignee="worker", board="own-board",
            parents=[copy],
        )
        run_id = kb.claim_task(conn, tid).current_run_id
    # The run's inputs, read straight from the claim row on disk.
    raw = sqlite3.connect(str(own_db))
    try:
        payload = raw.execute(
            "SELECT payload FROM task_events "
            "WHERE task_id = ? AND run_id = ? AND kind = 'claimed'",
            (tid, run_id),
        ).fetchone()[0]
    finally:
        raw.close()
    assert sorted(json.loads(payload)["artifact_input_task_ids"]) == sorted(
        [structure, copy]
    )

    profile_home = root / "profiles" / "worker"
    profile_home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(profile_home))
    monkeypatch.setenv("HERMES_KANBAN_DB", str(own_db))
    monkeypatch.setenv("HERMES_KANBAN_BOARD", "own-board")
    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)

    d = json.loads(registry.dispatch("kanban_read", {"attachment_id": att_id}))
    assert d.get("ok") is True, d
    assert (d["task_id"], d["source"], d["attachment_id"], d["filename"]) == (
        tid, "attachment", att_id, "structure.md"
    )
    # The independent count: the bytes this test wrote, all of them.
    assert d["content"].encode("utf-8") == data
    assert d["total"] == len(data)
    assert d["has_more"] is False


def test_read_is_present_for_exactly_the_kanban_show_audience(worker_env, monkeypatch):
    """Same availability check as kanban_show: present wherever that tool is,
    absent wherever it isn't."""
    from tools import kanban_tools as kt

    # A dispatcher-spawned worker sees both.
    worker = _kanban_worker_schema_names(monkeypatch)
    assert "kanban_show" in worker, worker
    assert "kanban_read" in worker, worker

    # An orchestrator profile (kanban toolset, no task of its own) also has
    # kanban_show, so it has kanban_read too.
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    monkeypatch.setattr(kt, "_profile_has_kanban_toolset", lambda: True)
    orchestrator = _kanban_worker_schema_names(monkeypatch)
    assert "kanban_show" in orchestrator
    assert "kanban_read" in orchestrator

    # Plain chat has neither.
    monkeypatch.setattr(kt, "_profile_has_kanban_toolset", lambda: False)
    plain = _kanban_worker_schema_names(monkeypatch)
    assert "kanban_show" not in plain
    assert "kanban_read" not in plain

    # And the two are gated by the same callable, not merely agreeing today.
    from tools.registry import registry
    entries = {e.name: e for e in registry._snapshot_entries()}
    assert entries["kanban_read"].check_fn is entries["kanban_show"].check_fn


def test_read_is_hidden_from_a_delegated_child(worker_env, monkeypatch):
    """A delegate_task child does not own the card, so it sees neither tool."""
    from agent.delegation_context import delegated_child_context
    from tools.registry import registry

    # The tool exists at all (otherwise "absent" below is vacuous)...
    assert "kanban_read" in {e.name for e in registry._snapshot_entries()}
    assert "kanban_read" in _kanban_worker_schema_names(monkeypatch)

    # ...and is still withheld from an execution that does not own the card.
    with delegated_child_context():
        names = _kanban_worker_schema_names(monkeypatch)
    assert "kanban_show" not in names
    assert "kanban_read" not in names


def _record_comments(tid, count, *, board=None):
    """Add bulky comments aged 2.5 days, so their rendered ages cannot tick over."""
    from hermes_cli import kanban_db as kb

    with kb.connect_closing(board=board) as conn:
        for i in range(count):
            # Non-ASCII text, so the byte-for-byte checks cover JSON escaping too.
            kb.add_comment(
                conn, tid, "reviewer", f"note {i:03d} caf{chr(233)} " + "x" * 300
            )
        conn.execute(
            "UPDATE task_comments SET created_at = ? + id WHERE task_id = ?",
            (int(time.time()) - 216000 - count, tid),
        )
        conn.commit()


def _stable_show(show):
    """The kanban_show text, checked to be identical on two reads in a row."""
    text = show()
    assert show() == text, "the fixture must render identically on every read"
    return text


def _record_windows(read, limit, show, label="record windows"):
    """Page the record through ``read``; bounded, so a stuck reader fails, not spins."""
    pieces, offset = [], 0
    for _ in range(len(show) // limit + 2):
        d = json.loads(read({"record": True, "offset": offset, "limit": limit}))
        assert d.get("source") == "record", f"{label}: not the record: {d}"
        assert (d["offset"], d["total"]) == (offset, len(show)), f"{label}: {d}"
        pieces.append(d["content"])
        offset += d["returned"]
        if not d["has_more"]:
            return pieces
    raise AssertionError(f"{label}: more to read after {len(pieces)} windows")


def test_read_record_first_window_is_the_head_of_the_kanban_show_text(worker_env):
    """With record set, the first window is the head of the text kanban_show returns."""
    from tools import kanban_tools as kt

    _record_comments(worker_env, 60)
    show = _stable_show(lambda: kt._handle_show({}))
    limit = 700
    assert len(show) > 3 * limit, "the fixture must span several windows"

    d = json.loads(kt._handle_read({"record": True, "limit": limit}))
    assert d["ok"] is True, d
    assert d["source"] == "record", d
    assert d["task_id"] == worker_env
    assert d["attachment_id"] is None
    assert d["filename"] is None
    assert d["offset"] == 0
    assert d["limit"] == limit
    assert d["returned"] == limit
    assert d["total"] == len(show)
    assert d["has_more"] is True
    assert d["content"] == show[:limit]
    # Same fields, in the same order, as the body window replies with.
    assert list(d) == list(json.loads(kt._handle_read({"limit": limit})))


def test_read_record_windows_continue_without_gap_or_overlap(worker_env):
    """Sequential windows rebuild exactly the kanban_show text, by the usual rules."""
    from tools import kanban_tools as kt

    _record_comments(worker_env, 60)
    show = _stable_show(lambda: kt._handle_show({}))
    limit = 700

    first = json.loads(kt._handle_read({"record": True, "limit": limit}))
    assert first["source"] == "record", first
    end = first["offset"] + first["returned"]
    second = json.loads(
        kt._handle_read({"record": True, "offset": end, "limit": limit})
    )
    assert second["source"] == "record", second
    assert second["offset"] == end == limit
    assert second["content"] == show[limit:2 * limit]

    pieces = _record_windows(kt._handle_read, limit, show)
    assert "".join(pieces) == show
    assert len(pieces) == -(-len(show) // limit)

    # The window rules are the other sources' own.
    default = json.loads(kt._handle_read({"record": True}))
    assert default["limit"] == kt._KANBAN_READ_DEFAULT_LIMIT
    assert default["content"] == show[:kt._KANBAN_READ_DEFAULT_LIMIT]
    at_end = json.loads(kt._handle_read({"record": True, "offset": len(show)}))
    assert (at_end["content"], at_end["has_more"]) == ("", False)
    for bad in (
        {"offset": len(show) + 1},
        {"offset": -1},
        {"limit": 0},
        {"limit": kt._KANBAN_READ_MAX_LIMIT + 1},
    ):
        out = json.loads(kt._handle_read({"record": True, **bad}))
        assert "error" in out and out.get("ok") is not True, (bad, out)
        assert "content" not in out


def test_read_record_with_an_attachment_id_is_refused(worker_env):
    """record and attachment_id together are refused, with an error naming both."""
    from tools import kanban_tools as kt

    att_id = _attach_text(worker_env, "notes.md", "ATTACHMENT TEXT")

    out = json.loads(kt._handle_read({"record": True, "attachment_id": att_id}))
    assert "error" in out, out
    assert out.get("ok") is not True
    assert "content" not in out
    assert "record" in out["error"] and "attachment_id" in out["error"], out

    # Each alone is served, so the refusal above is the clash and not a not-found.
    alone = json.loads(kt._handle_read({"attachment_id": att_id}))
    assert (alone["source"], alone["content"]) == ("attachment", "ATTACHMENT TEXT")
    assert json.loads(kt._handle_read({"record": True}))["source"] == "record"

    # A record value that is not a boolean is kanban_read's own error.
    for junk in ("maybe", "2"):
        out = json.loads(kt._handle_read({"record": junk}))
        assert out.get("error", "").startswith("kanban_read: "), (junk, out)
        assert "record" in out["error"]
        assert "content" not in out


def test_read_record_refuses_a_task_the_caller_does_not_own(worker_env):
    """record reaches only the caller's own task; another task's record is refused."""
    from hermes_cli import kanban_db as kb
    from tools import kanban_tools as kt

    own = json.loads(kt._handle_read({"task_id": worker_env, "record": True}))
    assert own["source"] == "record", own
    assert own["task_id"] == worker_env

    secret = "CROSS-TASK RECORD SECRET"
    with kb.connect_closing() as conn:
        other = kb.create_task(
            conn, title=secret, body=secret, assignee="someone-else"
        )
        kb.add_comment(conn, other, "someone-else", secret)

    out = json.loads(kt._handle_read({"task_id": other, "record": True}))
    assert "error" in out, out
    assert out.get("ok") is not True
    assert "content" not in out
    assert secret not in json.dumps(out)
    # Refused exactly as the body read of that task is.
    assert out == json.loads(kt._handle_read({"task_id": other}))


def test_read_record_leaves_kanban_show_unchanged(worker_env):
    """kanban_show returns what it always did, and the record windows add up to it."""
    from hermes_cli import kanban_db as kb
    from tools import kanban_tools as kt

    tid = worker_env
    _record_comments(tid, 60)
    with kb.connect_closing() as conn:
        t = kb.get_task(conn, tid)
        events = kb.list_events(conn, tid)
        expected = json.dumps({
            "task": {
                "id": t.id, "title": t.title, "body": t.body,
                "assignee": t.assignee, "status": t.status,
                "tenant": t.tenant, "priority": t.priority,
                "workspace_kind": t.workspace_kind,
                "workspace_path": t.workspace_path,
                "branch_name": t.branch_name,
                "project_id": t.project_id,
                "owned_paths": t.owned_paths,
                "integrates_parent_heads": t.integrates_parent_heads,
                "base_commit": t.base_commit,
                "head_commit": t.head_commit,
                "created_by": t.created_by, "created_at": t.created_at,
                "started_at": t.started_at,
                "completed_at": t.completed_at,
                "result": t.result,
                "current_run_id": t.current_run_id,
                "model_override": t.model_override,
                "provider_override": t.provider_override,
            },
            "parents": kb.parent_ids(conn, tid),
            "children": kb.child_ids(conn, tid),
            "comments": [
                {"author": c.author, "body": c.body, "created_at": c.created_at}
                for c in kb.list_comments(conn, tid)
            ],
            "events": [
                {"kind": e.kind, "payload": e.payload,
                 "created_at": e.created_at, "run_id": e.run_id}
                for e in events[-50:]
            ],
            "runs": [
                {"id": r.id, "profile": r.profile, "status": r.status,
                 "outcome": r.outcome, "summary": r.summary, "error": r.error,
                 "metadata": r.metadata,
                 "started_at": r.started_at, "ended_at": r.ended_at}
                for r in kb.list_runs(conn, tid)
            ],
            "worker_context": kb.build_worker_context(conn, tid),
        })
    assert len(events) > 50, "the fixture must overflow the 50-event cap"

    show = _stable_show(lambda: kt._handle_show({}))
    assert show == expected, "(a) kanban_show no longer returns what it returned before"

    pieces = _record_windows(
        kt._handle_read, kt._KANBAN_READ_MAX_LIMIT, show, "(b) record windows"
    )
    assert len(pieces) > 1, "(b) the record must span several maximum-size windows"
    assert "".join(pieces) == show, "(b) the record windows do not rebuild kanban_show"


def test_read_record_is_a_declared_boolean_that_kanban_show_points_to():
    """record is a declared boolean of kanban_read, and kanban_show points to it."""
    from tools import kanban_tools  # noqa: F401  (registers the kanban tools)
    from tools.registry import registry

    read = registry.get_schema("kanban_read")
    props = read["parameters"]["properties"]
    assert "record" in props, sorted(props)
    assert props["record"]["type"] == "boolean"
    assert "record" not in read["parameters"].get("required", [])

    description = registry.get_schema("kanban_show")["description"]
    closing = description.rstrip().rsplit(". ", 1)[-1]
    assert "kanban_read" in closing and "record" in closing, description


def test_read_record_in_the_dispatcher_environment(monkeypatch, tmp_path):
    """As the dispatcher runs a worker: pinned DB and board, own task, profile home."""
    from hermes_cli import kanban_db as kb
    from tools.registry import registry

    root = _status_report_env(
        monkeypatch, tmp_path, profile="worker", has_kanban_toolset=False
    )
    _seed_board("own-board", [{"title": "the worker card", "status": "running"}])
    _seed_board("other-board", [{"title": "OTHER BOARD CARD", "status": "running"}])
    own_db = kb.kanban_db_path(board="own-board")
    with kb.connect_closing(board="own-board") as conn:
        tid = kb.list_tasks(conn, status="running")[0].id
    _record_comments(tid, 5, board="own-board")

    profile_home = root / "profiles" / "worker"
    profile_home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(profile_home))
    monkeypatch.setenv("HERMES_KANBAN_DB", str(own_db))
    monkeypatch.setenv("HERMES_KANBAN_BOARD", "own-board")
    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)

    def read(args):
        return registry.dispatch("kanban_read", args)

    show = _stable_show(lambda: registry.dispatch("kanban_show", {}))
    first = json.loads(read({"record": True, "limit": 10}))
    assert first["source"] == "record", first
    assert first["task_id"] == tid
    assert first["total"] == len(show)

    record = json.loads("".join(_record_windows(read, 3000, show)))
    raw = sqlite3.connect(str(own_db))
    try:
        comment_rows = raw.execute(
            "SELECT COUNT(*) FROM task_comments WHERE task_id = ?", (tid,)
        ).fetchone()[0]
    finally:
        raw.close()
    assert comment_rows == 5
    assert len(record["comments"]) == comment_rows

    # HERMES_KANBAN_DB outranks a board argument: an explicit board changes nothing.
    explicit = {"board": "other-board"}
    via_record = read({**explicit, "record": True})
    via_body = read(dict(explicit))
    assert "OTHER BOARD CARD" not in via_record + via_body
    assert json.loads(via_body)["task_id"] == tid
    d = json.loads(via_record)
    assert (d["source"], d["task_id"], d["total"]) == ("record", tid, len(show))


# ---------------------------------------------------------------------------
# kanban_status_report: bounded cross-project listing (read-only)
# ---------------------------------------------------------------------------

def _status_report_env(
    monkeypatch, tmp_path, *, profile="reporter", allow=None, has_kanban_toolset=True
):
    """Isolated HERMES_HOME running as ``profile`` with the allow-list set.

    ``allow=None`` writes no config key at all, which is the release default:
    the allow-list is absent, so it reads as empty.
    """
    import yaml

    home = tmp_path / ".hermes"
    home.mkdir(exist_ok=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_DB", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_BOARD", raising=False)
    from pathlib import Path as _Path

    monkeypatch.setattr(_Path, "home", lambda: tmp_path)

    cfg = {"toolsets": ["kanban"]}
    if allow is not None:
        cfg["kanban"] = {"status_report_profiles": list(allow)}
    (home / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")

    import tools.kanban_tools as kt

    monkeypatch.setattr(
        kt, "_profile_has_kanban_toolset", lambda: has_kanban_toolset
    )
    monkeypatch.setattr(
        "hermes_cli.profiles.get_active_profile_name", lambda: profile
    )
    return home


def _seed_board(slug, cards, *, project=None):
    """Create one board and its cards. ``cards`` is a list of dicts.

    Returns the project id used (or ``None``). Each card dict may carry
    ``title``, ``status`` and ``block_kind``.
    """
    from hermes_cli import kanban_db as kb

    kb._INITIALIZED_PATHS.clear()
    if slug != kb.DEFAULT_BOARD:
        kb.create_board(slug)
    else:
        kb.init_db()

    project_id = None
    if project is not None:
        from hermes_cli import projects_db

        pconn = projects_db.connect()
        try:
            project_id = projects_db.create_project(
                pconn, name=project, allow_duplicate_path=True
            )
        finally:
            pconn.close()

    conn = kb.connect(board=slug)
    try:
        for card in cards:
            tid = kb.create_task(
                conn,
                title=card["title"],
                assignee="worker",
                board=slug,
                project_id=project_id,
            )
            want = card.get("status", "ready")
            if want == "blocked":
                kb.claim_task(conn, tid)
                kb.block_task(
                    conn, tid, reason=card.get("reason"),
                    kind=card.get("block_kind"),
                )
            elif want == "running":
                kb.claim_task(conn, tid)
    finally:
        conn.close()
    return project_id


def test_status_report_gate_defaults_to_empty_allow_list(monkeypatch, tmp_path):
    """Analysis test 1 (gate). Dispatch through the real registry.

    At release the allow-list is empty, so no profile sees the tool even with
    the whole kanban toolset enabled; naming a profile makes it visible to
    exactly that profile; and a dispatcher-spawned single-task worker never
    sees it at all.
    """
    import tools.kanban_tools as kt

    # Default: key absent entirely -> empty -> invisible.
    _status_report_env(monkeypatch, tmp_path, profile="reporter", allow=None)
    assert kt._status_report_allowlist() == ()
    assert "kanban_status_report" not in _kanban_worker_schema_names(monkeypatch)

    # Explicitly empty list -> still invisible.
    _status_report_env(monkeypatch, tmp_path, profile="reporter", allow=[])
    assert "kanban_status_report" not in _kanban_worker_schema_names(monkeypatch)

    # Named -> visible to that profile, alongside the rest of the surface.
    _status_report_env(
        monkeypatch, tmp_path, profile="reporter", allow=["reporter", "planner"]
    )
    names = _kanban_worker_schema_names(monkeypatch)
    assert "kanban_status_report" in names
    assert "kanban_list" in names

    # A different profile, same config -> still invisible.
    _status_report_env(
        monkeypatch, tmp_path, profile="other-orch", allow=["reporter", "planner"]
    )
    assert "kanban_status_report" not in _kanban_worker_schema_names(monkeypatch)

    # A dispatcher-spawned single-task worker whose profile IS in the
    # allow-list is admitted, and a live call actually succeeds.
    _status_report_env(
        monkeypatch,
        tmp_path,
        profile="reporter",
        allow=["reporter"],
        has_kanban_toolset=False,
    )
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_00000000")
    assert "kanban_status_report" in _kanban_worker_schema_names(monkeypatch)
    _seed_board(
        "dispatched-board",
        [{"title": "dispatched waiting", "status": "blocked"}],
    )
    out = json.loads(kt._handle_status_report({"status": "blocked"}))
    titles = {row["title"] for row in out["cards"]}
    assert "dispatched waiting" in titles

    # A dispatcher-spawned single-task worker whose profile is NOT in the
    # allow-list is still refused.
    _status_report_env(
        monkeypatch, tmp_path, profile="other-orch", allow=["reporter"]
    )
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_00000000")
    assert "kanban_status_report" not in _kanban_worker_schema_names(monkeypatch)
    refusal = json.loads(kt._handle_status_report({"status": "blocked"}))
    assert "kanban_status_report" in refusal["error"]

    # A delegated child is refused even when dispatched AND allow-listed --
    # refusal is independent of and takes priority over allow-list status.
    from agent.delegation_context import (
        DELEGATED_CHILD_ENV_MARKER,
        delegated_child_context,
    )

    _status_report_env(
        monkeypatch, tmp_path, profile="reporter", allow=["reporter"]
    )
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_00000000")
    with delegated_child_context():
        assert (
            "kanban_status_report"
            not in _kanban_worker_schema_names(monkeypatch)
        )
        refusal = json.loads(kt._handle_status_report({"status": "blocked"}))
        assert "kanban_status_report" in refusal["error"]

    # A delegate_task child's own SPAWNED SUBPROCESS carries no ContextVar --
    # only the HERMES_DELEGATED_CHILD_CONTEXT=1 env marker that
    # scrub_kanban_env sets (with HERMES_KANBAN_TASK removed). That shape must
    # be refused too.
    _status_report_env(
        monkeypatch, tmp_path, profile="reporter", allow=["reporter"]
    )
    monkeypatch.setenv(DELEGATED_CHILD_ENV_MARKER, "1")
    assert "kanban_status_report" not in _kanban_worker_schema_names(monkeypatch)
    refusal = json.loads(kt._handle_status_report({"status": "blocked"}))
    assert "kanban_status_report" in refusal["error"]


def test_status_report_aggregates_across_boards(monkeypatch, tmp_path):
    """Analysis test 2 (cross-board aggregation).

    Two boards, each with its own project and a mix of statuses. One status
    is asked for; rows come back from every board that has a match, each
    carrying its own project name, and none from the board with no match.
    """
    _status_report_env(monkeypatch, tmp_path, allow=["reporter"])
    import tools.kanban_tools as kt

    _seed_board(
        "alpha-board",
        [
            {"title": "alpha waiting", "status": "blocked",
             "block_kind": "needs_input"},
            {"title": "alpha moving", "status": "running"},
        ],
        project="Alpha Project",
    )
    _seed_board(
        "beta-board",
        [{"title": "beta waiting", "status": "blocked",
          "block_kind": "capability"}],
        project="Beta Project",
    )
    _seed_board(
        "gamma-board",
        [{"title": "gamma moving", "status": "running"}],
        project="Gamma Project",
    )

    out = json.loads(kt._handle_status_report({"status": "blocked"}))
    titles = {row["title"] for row in out["cards"]}
    assert titles == {"alpha waiting", "beta waiting"}

    by_title = {row["title"]: row for row in out["cards"]}
    assert by_title["alpha waiting"]["project"] == "Alpha Project"
    assert by_title["beta waiting"]["project"] == "Beta Project"

    # The five required fields are present on every row.
    for row in out["cards"]:
        assert set(
            ["title", "project", "state", "waiting_reason", "age_days"]
        ) <= set(row)

    # Exact owner-facing phrasing, taken from the shared label maps.
    assert by_title["alpha waiting"]["state"] == "Blocked"
    assert by_title["alpha waiting"]["waiting_reason"] == "Waiting for owner input"
    assert by_title["beta waiting"]["waiting_reason"] == (
        "A required capability is not available"
    )
    assert out["truncated"] is False


def test_status_report_reads_other_boards_under_the_dispatcher_pin(
    monkeypatch, tmp_path
):
    """Regression (production 2026-09-22): the dispatcher pins
    ``HERMES_KANBAN_DB`` to the worker's own board, and ``kanban_db_path``
    honours that pin before its ``board`` argument. The report must still
    open every other board by its slug, not the pinned store once per slug.
    """
    _status_report_env(monkeypatch, tmp_path, allow=["reporter"])
    import tools.kanban_tools as kt
    from hermes_cli import kanban_db as kb

    _seed_board(kb.DEFAULT_BOARD, [{"title": "default moving", "status": "running"}])
    _seed_board(
        "own-board",
        [{"title": "own moving", "status": "running"}],
        project="Own Project",
    )
    _seed_board(
        "other-board",
        [{"title": "other waiting", "status": "blocked"}],
        project="Other Project",
    )
    monkeypatch.setenv(
        "HERMES_KANBAN_DB", str(kb.board_dir("own-board") / "kanban.db")
    )
    monkeypatch.setenv("HERMES_KANBAN_BOARD", "own-board")
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_00000000")

    out = json.loads(kt._handle_status_report({"status": "blocked"}))
    assert {row["title"] for row in out["cards"]} == {"other waiting"}
    assert out["cards"][0]["project"] == "Other Project"
    # default + own + other, every one opened by its own path.
    assert out["boards_scanned"] == 3
    assert out["excluded"]["boards_unreadable"] == 0


def test_status_report_names_projects_from_the_shared_root_registry(
    monkeypatch, tmp_path
):
    """Regression (production 2026-09-22): a worker runs as a profile whose
    ``$HERMES_HOME`` holds no project registry; the owner's projects live in
    the shared root's ``projects.db`` beside the shared board. The report must
    read that registry, or every card comes back not attributable.
    """
    home = _status_report_env(monkeypatch, tmp_path, allow=["reporter"])
    import tools.kanban_tools as kt

    _seed_board(
        "named-board",
        [{"title": "named waiting", "status": "blocked"}],
        project="Named Project",
    )
    profile_home = home / "profiles" / "reporter"
    profile_home.mkdir(parents=True)
    (profile_home / "config.yaml").write_text(
        (home / "config.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    monkeypatch.setenv("HERMES_HOME", str(profile_home))

    out = json.loads(kt._handle_status_report({"status": "blocked"}))
    assert [row["title"] for row in out["cards"]] == ["named waiting"]
    assert out["cards"][0]["project"] == "Named Project"


def test_status_report_count_bound_truncates_and_discloses(monkeypatch, tmp_path):
    """Analysis test 3 (count bound) plus the card's disclosure requirement.

    More matching cards than the limit: the same truncated/next-limit shape
    the single-board listing already contracts, AND an explicit count of the
    cards the bound excluded. Also pins the defaults and the hard caps.
    """
    _status_report_env(monkeypatch, tmp_path, allow=["reporter"])
    import tools.kanban_tools as kt

    assert kt.KANBAN_STATUS_REPORT_DEFAULT_LIMIT == 50
    assert kt.KANBAN_STATUS_REPORT_MAX_LIMIT == 200
    assert kt.KANBAN_STATUS_REPORT_DEFAULT_BOARD_LIMIT == 20

    _seed_board(
        "busy-board",
        [
            {"title": f"waiting {i}", "status": "blocked",
             "block_kind": "needs_input"}
            for i in range(7)
        ],
        project="Busy Project",
    )

    out = json.loads(kt._handle_status_report({"status": "blocked", "limit": 3}))
    assert out["count"] == 3
    assert out["limit"] == 3
    assert out["truncated"] is True
    assert out["next_limit"] == 6
    # Excluded cards are counted, not dropped in silence.
    assert out["excluded"]["cards_over_limit"] == 4

    # Under the bound: nothing truncated, nothing excluded.
    full = json.loads(kt._handle_status_report({"status": "blocked"}))
    assert full["count"] == 7
    assert full["truncated"] is False
    assert full["excluded"]["cards_over_limit"] == 0
    assert full["next_limit"] is None

    # The hard caps are enforced on input.
    assert "limit must be <= 200" in kt._handle_status_report(
        {"status": "blocked", "limit": 201}
    )
    assert "board_limit must be >= 1" in kt._handle_status_report(
        {"status": "blocked", "board_limit": 0}
    )


def test_status_report_leaves_every_board_byte_for_byte_unchanged(
    monkeypatch, tmp_path
):
    """Analysis test 4 (read-only proof).

    Snapshot every board's store before and after the call and assert not a
    byte moved — including the board that is not the caller's own, and
    including a board holding a card whose parents are all done (which the
    single-board listing path WOULD promote as a side effect of listing).
    """
    import hashlib

    _status_report_env(monkeypatch, tmp_path, allow=["reporter"])
    import tools.kanban_tools as kt
    from hermes_cli import kanban_db as kb

    _seed_board(
        "ro-a",
        [{"title": "a waiting", "status": "blocked",
          "block_kind": "needs_input"}],
        project="RO A",
    )
    _seed_board("ro-b", [{"title": "b idle"}], project="RO B")

    # A card whose only parent is already done: promotable, and must NOT be
    # promoted by a report.
    conn = kb.connect(board="ro-b")
    try:
        parent = kb.create_task(conn, title="parent", assignee="worker", board="ro-b")
        child = kb.create_task(
            conn, title="child", assignee="worker", board="ro-b", parents=(parent,)
        )
        kb.claim_task(conn, parent)
        kb.complete_task(conn, parent, summary="done")
        child_status_before = kb.get_task(conn, child).status
    finally:
        conn.close()

    def snapshot():
        out = {}
        for meta in kb.list_boards(include_archived=False):
            path = kb.kanban_db_path(board=meta["slug"])
            if path.exists():
                out[meta["slug"]] = hashlib.sha256(path.read_bytes()).hexdigest()
        return out

    before = snapshot()
    assert len(before) >= 2
    result = json.loads(kt._handle_status_report({"status": "blocked"}))
    assert result["count"] == 1
    assert snapshot() == before

    # ...and the gated card really was left alone.
    conn = kb.connect(board="ro-b")
    try:
        assert kb.get_task(conn, child).status == child_status_before
    finally:
        conn.close()


def test_status_report_output_is_owner_safe(monkeypatch, tmp_path):
    """Analysis test 5 (owner-safe output).

    A card whose title carries a raw internal id, an absolute path and a
    profile name: none of the three may appear anywhere in the returned
    text.
    """
    _status_report_env(monkeypatch, tmp_path, allow=["reporter"])
    import tools.kanban_tools as kt

    _seed_board(
        "leaky-board",
        [
            {"title": "t_deadbeef leaked", "status": "blocked",
             "block_kind": "needs_input"},
            {"title": "see /home/deploy/secret/plan.md", "status": "blocked",
             "block_kind": "needs_input"},
            {"title": "owned by raphael-planner", "status": "blocked",
             "block_kind": "needs_input"},
        ],
        project="Leaky Project",
    )

    raw = kt._handle_status_report({"status": "blocked"})
    out = json.loads(raw)
    assert out["count"] == 3

    assert "t_deadbeef" not in raw
    assert "/home/deploy/secret/plan.md" not in raw
    assert "raphael-planner" not in raw

    # Each offending title collapsed to the shared placeholder rather than
    # being silently dropped from the report.
    assert [row["title"] for row in out["cards"]] == ["This piece of work has a title Raphael cannot show here."] * 3


def test_status_report_discloses_rather_than_guesses(monkeypatch, tmp_path):
    """Analysis test 6 (disclosure, not guessing).

    A card with no project link and a card with no recorded reason are both
    counted and reported under the explicit headings, never omitted and
    never invented. Board-level exclusions are disclosed the same way.
    """
    _status_report_env(monkeypatch, tmp_path, allow=["reporter"])
    import tools.kanban_tools as kt

    # No project link at all, and an untyped block (no recorded reason).
    _seed_board(
        "orphan-board",
        [{"title": "unattributed waiting", "status": "blocked"}],
        project=None,
    )
    _seed_board(
        "known-board",
        [{"title": "attributed waiting", "status": "blocked",
          "block_kind": "capability"}],
        project="Known Project",
    )

    out = json.loads(kt._handle_status_report({"status": "blocked"}))
    by_title = {row["title"]: row for row in out["cards"]}
    assert set(by_title) == {"unattributed waiting", "attributed waiting"}

    orphan = by_title["unattributed waiting"]
    assert orphan["project"] == "Not attributable"
    assert orphan["waiting_reason"] == "Reason not recorded"
    assert out["Not attributable"] == 1
    assert out["Reason not recorded"] == 1

    known = by_title["attributed waiting"]
    assert known["project"] == "Known Project"
    assert known["waiting_reason"] == (
        "A required capability is not available"
    )

    # Board bound: the unscanned boards are disclosed as a count.
    bounded = json.loads(
        kt._handle_status_report({"status": "blocked", "board_limit": 1})
    )
    assert bounded["boards_scanned"] == 1
    assert bounded["excluded"]["boards_over_board_limit"] >= 1
    assert bounded["truncated"] is True


def test_status_report_age_is_measured_from_the_block_event(
    monkeypatch, tmp_path
):
    """Analysis test 7 (age correctness).

    A card created long ago but blocked recently must report the age since
    the recorded block event, not since it was created.
    """
    _status_report_env(monkeypatch, tmp_path, allow=["reporter"])
    import tools.kanban_tools as kt
    from hermes_cli import kanban_db as kb

    _seed_board(
        "aged-board",
        [{"title": "long waiting", "status": "blocked",
          "block_kind": "needs_input"}],
        project="Aged Project",
    )

    now = int(time.time())
    created_at = now - 30 * 86_400
    blocked_at = now - 3 * 86_400

    conn = kb.connect(board="aged-board")
    try:
        tid = kb.list_tasks(conn, status="blocked")[0].id
        conn.execute(
            "UPDATE tasks SET created_at = ?, started_at = ? WHERE id = ?",
            (created_at, created_at, tid),
        )
        conn.execute(
            "UPDATE task_events SET created_at = ? "
            "WHERE task_id = ? AND kind = 'blocked'",
            (blocked_at, tid),
        )
        conn.commit()
    finally:
        conn.close()

    row = json.loads(kt._handle_status_report({"status": "blocked"}))["cards"][0]
    # Since the block event (3 days), not since creation (30 days).
    assert row["age_days"] == 3
    assert abs(row["age_seconds"] - 3 * 86_400) < 120



def test_kanban_guidance_names_the_producing_workers_handoffs():
    from agent.prompt_builder import KANBAN_GUIDANCE

    rule = KANBAN_GUIDANCE.split("**Attachments.**", 1)[1].split("\n", 1)[0]
    assert "kanban_request_review" in rule and "kanban_complete" in rule
    assert "even one" in rule and "kanban_attachments" in rule


def test_a_worker_starts_with_the_rule_for_its_files_and_with_every_tool_it_names(worker_env):
    """The rule helps only when it stands in the prompt of a started worker that also has these tools."""
    import re
    from unittest.mock import patch

    from agent.prompt_builder import KANBAN_GUIDANCE
    from run_agent import AIAgent

    with patch("agent.process_bootstrap.OpenAI"):
        worker = AIAgent(api_key="test-key-1234567890", base_url="https://openrouter.ai/api/v1", quiet_mode=True,
                         skip_context_files=True, skip_memory=True, enabled_toolsets=["hermes-cli"])
    rule = next(line for line in worker._build_system_prompt().split("\n") if "**Attachments.**" in line)
    assert rule in KANBAN_GUIDANCE
    named = re.findall(r"kanban_\w+", rule)
    assert set(named) <= set(worker.valid_tool_names)
    # The IDs exist only after the files are attached, so the order is a part of the rule.
    steps = ["`kanban_attach`", "`kanban_attachments`", "`kanban_complete`", "`kanban_request_review`",
             "final files (even one)", "`metadata.use_attachments`", "earlier copies", "`metadata.ignore_attachments`"]
    places = [rule.index(step) for step in steps]
    assert places == sorted(places)
