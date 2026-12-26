"""A reviewer may raise a card's risk tier through ``kanban_review_findings``.

Tier plan section d, P3-1 to P3-4 (section j, decision 1). Every call is
dispatched through the REAL tool registry, as in
``test_kanban_tools_review_findings.py``, on real boards and a real git
worktree, under the environment the dispatcher injects into the reviewer:
``HERMES_KANBAN_DB``/``HERMES_KANBAN_BOARD`` pinned to the worker's own
board, ``HERMES_KANBAN_TASK``/``HERMES_KANBAN_RUN_ID`` set, and
``HERMES_HOME`` at a profile home under the root.
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from plugins.dashboard_auth.raphael_workspace import model_policy as mp

WORKER_BOARD = "worker-board"
OTHER_BOARD = "other-board"
IMPLEMENTER = "raphael-business"


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        [
            "git", "-C", str(cwd),
            "-c", "user.name=Test User",
            "-c", "user.email=test@example.com",
            "-c", "commit.gpgsign=false",
            *args,
        ],
        check=True, capture_output=True, text=True,
    ).stdout.strip()


def _finding(head: str) -> dict:
    return {
        "severity": "major",
        "file": "src/app.py",
        "lines": "1",
        "problem": "the change touches the payment path",
        "impact": "a wrong total reaches the customer",
        "smallest_fix": "check the total before it is sent",
        "candidate_digest": head,
    }


def _count(db: Path, table: str, where: str, params: tuple = ()) -> int:
    """An independent read: a plain sqlite connection, no Hermes code."""
    if not db.exists():
        return 0
    with closing(sqlite3.connect(db)) as raw:
        return raw.execute(
            f"SELECT COUNT(*) FROM {table} WHERE {where}", params,
        ).fetchone()[0]


def _events(conn, tid: str, kind: str) -> list:
    return [
        json.loads(row["payload"])
        for row in conn.execute(
            "SELECT payload FROM task_events WHERE task_id = ? AND kind = ? ORDER BY id",
            (tid, kind),
        )
    ]


def _snapshot(conn, tid: str) -> tuple:
    """Everything a refused call must leave as it was."""
    row = conn.execute(
        "SELECT status, assignee, risk_tier, reasoning_effort, model_policy_lock, "
        "current_run_id FROM tasks WHERE id = ?", (tid,),
    ).fetchone()
    events = conn.execute(
        "SELECT id, kind FROM task_events WHERE task_id = ? ORDER BY id", (tid,),
    ).fetchall()
    attachments = conn.execute(
        "SELECT COUNT(*) FROM task_attachments WHERE task_id = ?", (tid,),
    ).fetchone()[0]
    return tuple(row), [tuple(event) for event in events], attachments


def _dispatch(args: dict) -> dict:
    from tools.registry import registry
    import tools.kanban_tools  # noqa: F401 - ensure registered

    entry = registry.get_entry("kanban_review_findings")
    assert entry is not None and entry.toolset == "kanban"
    return json.loads(entry.handler(args))


@pytest.fixture
def reviewing(tmp_path, monkeypatch):
    """Park a tier-``n`` card in review and pin the reviewer's own environment."""
    root = tmp_path / "hermes_home"
    root.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    for var in (
        "HERMES_KANBAN_DB", "HERMES_KANBAN_WORKSPACES_ROOT", "HERMES_KANBAN_HOME",
        "HERMES_KANBAN_BOARD", "HERMES_KANBAN_TASK", "HERMES_KANBAN_RUN_ID",
        "HERMES_SESSION_ID", "HERMES_PROFILE",
    ):
        monkeypatch.delenv(var, raising=False)
    kb._INITIALIZED_PATHS.clear()
    kb._REGISTER_INITIALIZED = False
    kb._REGISTER_INITIALIZED_PATHS.clear()
    kb._ARCHIVE_INITIALIZED_PATHS.clear()
    import hermes_constants

    hermes_constants._cached_default_hermes_root = None
    # Stand in for each role's on-disk config only, as test_owner_workspace
    # does; the policy, the pins and the seals run as production code.
    monkeypatch.setattr(
        mp, "configured_assignment_for",
        lambda profile: mp.assignment_for(profile, "anthropic"),
    )
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    (repo / "README.md").write_text("base\n", encoding="utf-8")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-m", "init")
    kb.create_board(WORKER_BOARD)
    kb.create_board(OTHER_BOARD)
    with closing(kb.connect(board=OTHER_BOARD)) as other:
        kb.create_task(other, title="Someone else's card", assignee="default")
    monkeypatch.setenv("HERMES_KANBAN_BOARD", WORKER_BOARD)
    host = kb._claimer_id().split(":", 1)[0]
    conns = []

    def park(tier: int, *, pinned: bool = True):
        conn = kb.connect(board=WORKER_BOARD)
        conns.append(conn)
        route = mp.task_assignment_for(IMPLEMENTER, "anthropic", "routine")
        tid = kb.create_task(
            conn, title=f"Payment change at tier {tier}", assignee=IMPLEMENTER,
            execution_tier="routine", provider_override=route.provider,
            model_override=route.model, reasoning_effort=route.reasoning_effort,
            model_policy_lock=kb.mint_policy_lock(
                IMPLEMENTER, route.provider, route.model, route.reasoning_effort,
                "routine",
            ),
            owned_paths=["src"], workspace_kind="worktree",
            workspace_path=str(repo), requires_review=True, risk_tier=tier,
        )
        if not pinned:
            # A card written before the creation pins: no pinned_effort.
            conn.execute("UPDATE tasks SET pinned_effort = NULL WHERE id = ?", (tid,))
        run = kb.claim_task(conn, tid, claimer=f"{host}:w0")
        assert run is not None
        workspace, branch = kb._resolve_worktree_workspace(run)
        kb.set_workspace_path(conn, tid, workspace)
        kb.set_branch_name(conn, tid, branch)
        kb.record_worktree_base(conn, tid, workspace)
        (workspace / "src").mkdir(parents=True, exist_ok=True)
        (workspace / "src" / "app.py").write_text("total = 1\n", encoding="utf-8")
        _git(workspace, "add", "src/app.py")
        _git(workspace, "commit", "-m", "feat: payment change")
        head = _git(workspace, "rev-parse", "HEAD")
        assert kb.request_review(
            conn, tid, summary="ready", reviewer=kb.policy_resolved_reviewer(),
            expected_run_id=run.current_run_id,
        )
        review = kb.claim_review_task(conn, tid, claimer=f"{host}:r0")
        assert review is not None
        # Exactly what the dispatcher injects into the reviewer it spawns.
        worker_db = kb.kanban_db_path(board=WORKER_BOARD)
        workspaces = kb.workspaces_root(board=WORKER_BOARD)
        profile_home = root / "profiles" / review.assignee
        profile_home.mkdir(parents=True, exist_ok=True)
        monkeypatch.setenv("HERMES_HOME", str(profile_home))
        monkeypatch.setenv("HERMES_PROFILE", review.assignee)
        monkeypatch.setenv("HERMES_KANBAN_DB", str(worker_db))
        monkeypatch.setenv("HERMES_KANBAN_WORKSPACES_ROOT", str(workspaces))
        monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
        monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(review.current_run_id))
        return conn, tid, head, review

    park.root = root
    park.host = host
    park.register = kb.register_db_path()
    yield park
    for conn in conns:
        conn.close()


# ---------------------------------------------------------------------------
# P3-1: a raise is accepted, once
# ---------------------------------------------------------------------------


def test_a_reviewer_raise_is_accepted(reviewing):
    conn, tid, head, review = reviewing(1)
    root = reviewing.root
    worker_db = root / "kanban" / "boards" / WORKER_BOARD / "kanban.db"
    other_db = root / "kanban" / "boards" / OTHER_BOARD / "kanban.db"
    default_db = root / "kanban.db"
    profile_home = root / "profiles" / review.assignee
    # From the profile home the reviewer still reaches the root: its board
    # registry and every other board.
    assert kb.kanban_home().resolve() == root.resolve()
    assert kb.register_db_path() == reviewing.register
    assert kb.board_dir(OTHER_BOARD).resolve() == other_db.parent.resolve()
    before_other = _count(other_db, "tasks", "1 = 1")
    before_default = _count(default_db, "tasks", "1 = 1")

    out = _dispatch({"findings": [_finding(head)], "risk_tier": 2})

    raised = {"from": 1, "to": 2, "reviewer": review.assignee, "run_id": review.current_run_id}
    # The tool's own proof ...
    assert out.get("ok") is True, out
    assert out["outcome"] == "handed_back"
    assert out["risk_tier_raised"] == raised
    assert kb.get_task(conn, tid).risk_tier == 2
    assert _events(conn, tid, "risk_tier_raised") == [raised]
    # ... against an independent count of what each database holds.
    assert _count(worker_db, "tasks", "id = ? AND risk_tier = 2", (tid,)) == 1
    assert _count(
        worker_db, "task_events", "task_id = ? AND kind = 'risk_tier_raised' AND run_id = ?",
        (tid, review.current_run_id),
    ) == 1
    assert _count(worker_db, "task_events", "kind = 'risk_tier_raised'") == 1
    assert _count(other_db, "tasks", "1 = 1") == before_other
    assert _count(other_db, "task_events", "kind = 'risk_tier_raised'") == 0
    assert _count(default_db, "tasks", "1 = 1") == before_default
    assert not (profile_home / "kanban.db").exists()
    assert not (profile_home / "kanban").exists()


# ---------------------------------------------------------------------------
# P3-2: a lowering is refused by the kernel, with no write
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("tier", "lower"), [(2, 1), (1, 0)], ids=["2-to-1", "1-to-0"])
def test_a_reviewer_lowering_is_refused_with_no_write(reviewing, tier, lower):
    conn, tid, head, review = reviewing(tier)
    before = _snapshot(conn, tid)

    out = _dispatch({"findings": [_finding(head)], "risk_tier": lower})

    assert out.get("ok") is not True, out
    assert "risk_tier" in out["error"]
    assert _snapshot(conn, tid) == before
    assert before[0][:3] == ("running", review.assignee, tier)
    assert _events(conn, tid, "risk_tier_raised") == []
    assert _events(conn, tid, "review_findings_delivered") == []
    assert kb.list_attachments(conn, tid) == []
    # The kernel itself refuses it, whatever the caller.
    refused = kb.submit_review_findings(
        conn, tid, findings=[_finding(head)], candidate_digest=head,
        expected_run_id=review.current_run_id, risk_tier=lower,
    )
    assert refused["outcome"] == "error" and "risk_tier" in refused["reason"]
    assert _snapshot(conn, tid) == before


# ---------------------------------------------------------------------------
# P3-3: only the active review run can raise
# ---------------------------------------------------------------------------


def test_only_the_active_review_run_can_raise(reviewing, monkeypatch):
    from agent.delegation_context import delegated_child_context

    conn, tid, head, review = reviewing(0)
    raise_to_1 = {"findings": [_finding(head)], "risk_tier": 1}

    before = _snapshot(conn, tid)
    monkeypatch.delenv("HERMES_KANBAN_RUN_ID")
    missing = _dispatch(raise_to_1)
    assert missing.get("ok") is not True and "active reviewer run" in missing["error"]
    assert _snapshot(conn, tid) == before
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(review.current_run_id))
    with delegated_child_context():
        child = _dispatch(raise_to_1)
    assert child.get("ok") is not True and "delegate_task child" in child["error"]
    assert _snapshot(conn, tid) == before

    # The active review run can.
    handed_back = _dispatch(raise_to_1)
    assert handed_back.get("ok") is True, handed_back
    assert kb.get_task(conn, tid).risk_tier == 1

    # The implementer's next run cannot.
    run = kb.claim_task(conn, tid, claimer=f"{reviewing.host}:w1")
    assert run is not None
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(run.current_run_id))
    before = _snapshot(conn, tid)
    implementer = _dispatch({"findings": [_finding(head)], "risk_tier": 2})
    assert implementer.get("ok") is not True, implementer
    assert _snapshot(conn, tid) == before
    assert [e["to"] for e in _events(conn, tid, "risk_tier_raised")] == [1]
    assert kb.get_task(conn, tid).risk_tier == 1


# ---------------------------------------------------------------------------
# P3-4: a raise to tier 2 re-pins effort to max at the handback
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("pinned", "effort"), [(True, "max"), (False, "high")],
    ids=["pinned-card", "card-from-before-the-pins"],
)
def test_a_raise_to_tier_2_repins_effort_at_handback(reviewing, pinned, effort):
    """Decision 1; a card without pinned_effort keeps the role's base effort."""
    conn, tid, head, review = reviewing(1, pinned=pinned)

    out =_dispatch({"findings": [_finding(head)], "risk_tier": 2})

    assert out.get("ok") is True, out
    assert (out["outcome"], out["implementer"]) == ("handed_back", IMPLEMENTER)
    row = conn.execute("SELECT * FROM tasks WHERE id = ?", (tid,)).fetchone()
    assert (row["status"], row["assignee"], row["risk_tier"]) == ("ready", IMPLEMENTER, 2)
    assert (row["model_override"], row["reasoning_effort"]) == ("claude-sonnet-5-5", effort)
    assert kb.task_policy_lock_error(row) is None
    # The implementer's next run starts on that seal.
    run = kb.claim_task(conn, tid, claimer=f"{reviewing.host}:w1")
    assert run is not None
    row = conn.execute("SELECT * FROM tasks WHERE id = ?", (tid,)).fetchone()
    assert (row["status"], row["reasoning_effort"]) == ("running", effort)
    assert kb.task_policy_lock_error(row) is None


# ---------------------------------------------------------------------------
# Decision 1 without a handback: the raise re-pins the role holding the card
# ---------------------------------------------------------------------------

PINNED_OR_LEGACY = pytest.mark.parametrize(
    "pinned", [True, False], ids=["pinned-card", "card-from-before-the-pins"],
)

_ABORT_DELIVERED = (
    "CREATE TRIGGER abort_delivered BEFORE INSERT ON task_events "
    "WHEN NEW.kind = 'review_findings_delivered' "
    "BEGIN SELECT RAISE(ABORT, 'simulated storage fault'); END"
)


def _row(conn, tid: str):
    return conn.execute("SELECT * FROM tasks WHERE id = ?", (tid,)).fetchone()


def _review_again(reviewing, monkeypatch, conn, tid: str, n: int) -> None:
    review = kb.claim_review_task(conn, tid, claimer=f"{reviewing.host}:r{n}")
    assert review is not None
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(review.current_run_id))


def _assert_next_review_holds_the_raise(conn, tid: str, before, pinned: bool) -> None:
    """Tier 2 at max on a card pinned at creation, the role's own effort on a
    card from before the pins; sealed either way, on the same time box."""
    row = _row(conn, tid)
    assert (row["status"], row["assignee"], row["risk_tier"]) == (
        "running", before["assignee"], 2,
    )
    assert (row["model_override"], row["max_runtime_seconds"]) == (
        before["model_override"], before["max_runtime_seconds"],
    )
    if pinned:
        assert before["reasoning_effort"] == "high"
        assert (row["reasoning_effort"], row["pinned_effort"]) == ("max", "max")
    else:
        assert (row["reasoning_effort"], row["pinned_effort"]) == (
            before["reasoning_effort"], None,
        )
        assert row["model_policy_lock"] == before["model_policy_lock"]
    assert kb.task_policy_lock_error(row) is None


def test_astra_review_keeps_its_lock_when_a_raise_survives_a_failed_verdict(reviewing, monkeypatch):
    monkeypatch.setattr(
        mp, "configured_assignment_for",
        lambda role: mp.assignment_for(role, "openai-codex" if role == "raphael-verifier" else "anthropic"),
    )
    conn, tid, head, review = reviewing(1)
    before = _row(conn, tid)
    assert (before["model_override"], before["reasoning_effort"]) == ("gpt-6.3-astra", "xhigh")
    assert before["pinned_effort"] == "high"
    monkeypatch.setattr(kb, "KANBAN_ATTACHMENT_MAX_BYTES", 64)
    out = _dispatch({"findings": [_finding(head)], "risk_tier": 2})
    assert "attachment exceeds" in out["error"]
    after = _row(conn, tid)
    assert (after["risk_tier"], after["pinned_effort"], after["reasoning_effort"]) == (2, "max", "xhigh")
    assert after["model_policy_lock"] == before["model_policy_lock"]
    assert kb.task_policy_lock_error(after) is None


@pytest.mark.parametrize("model", ["gpt-6.1-sol", "gpt-6.2-sol"])
def test_a_review_started_before_astra_keeps_its_route_when_it_raises(reviewing, model):
    """The row as the previous version stored it for a running tier-1 review."""
    from tests.hermes_cli.test_kanban_risk_tier_pins import _sealed

    conn, tid, head, review = reviewing(1)
    old = ("openai-codex", model, "high", _sealed("raphael-verifier", "openai-codex", model, "high", "routine"))
    conn.execute(
        "UPDATE tasks SET provider_override = ?, model_override = ?, reasoning_effort = ?, "
        "model_policy_lock = ? WHERE id = ?", (*old, tid),
    )
    conn.execute(_ABORT_DELIVERED)
    conn.commit()

    out = _dispatch({"findings": [_finding(head)], "risk_tier": 2})

    assert "simulated storage fault" in out["error"]
    row = _row(conn, tid)
    assert (row["status"], row["risk_tier"], row["pinned_effort"]) == ("running", 2, "max")
    assert (
        row["provider_override"], row["model_override"], row["reasoning_effort"], row["model_policy_lock"],
    ) == old
    assert kb.task_policy_lock_error(row) is None


@pytest.mark.parametrize("tier", ["routine", "deep"])
@pytest.mark.parametrize("states", [["active"], ["active", "rolled_back"]], ids=["active", "undone"])
def test_a_review_running_on_a_later_approved_sol_version_raises_and_returns_the_change(
    reviewing, states, tier,
):
    """Only the owner's record names this version. The raise leaves the running
    review on its route, and the findings then take the change back to the
    builder on the builder's own route, at the effort of the raised risk."""
    from tests.hermes_cli.test_kanban_risk_tier_pins import _sealed

    conn, tid, head, review = reviewing(1)
    model = "gpt-6.2.1-sol"
    for previous, current, marks in (
        ("gpt-6.1-sol", "gpt-6.2-sol", ["active"]), ("gpt-6.2-sol", model, states),
    ):
        for state in marks:
            mp.apply_model_update_record({
                "provider": "openai-codex", "from_model": previous, "to_model": current,
                "decision_ref": current, "approved_at": "2026-12-01T00:00:00Z", "state": state,
            })
    old = ("openai-codex", model, "high", _sealed("raphael-verifier", "openai-codex", model, "high", tier))
    conn.execute(
        "UPDATE tasks SET provider_override = ?, model_override = ?, reasoning_effort = ?, "
        "model_policy_lock = ?, execution_tier = ? WHERE id = ?", (*old, tier, tid),
    )
    conn.execute(_ABORT_DELIVERED)
    conn.commit()

    out = _dispatch({"findings": [_finding(head)], "risk_tier": 2})

    assert "simulated storage fault" in out["error"]
    row = _row(conn, tid)
    assert (row["status"], row["risk_tier"], row["pinned_effort"]) == ("running", 2, "max")
    assert (
        row["provider_override"], row["model_override"], row["reasoning_effort"], row["model_policy_lock"],
    ) == old
    assert kb.task_policy_lock_error(row) is None

    conn.execute("DROP TRIGGER abort_delivered")
    conn.commit()
    out = _dispatch({"findings": [_finding(head)]})

    assert out.get("outcome") == "handed_back", out
    row = _row(conn, tid)
    own = mp.task_assignment_for(IMPLEMENTER, "anthropic", tier)
    assert (row["assignee"], row["provider_override"], row["model_override"]) == (
        IMPLEMENTER, own.provider, own.model,
    )
    assert row["reasoning_effort"] == row["pinned_effort"] == "max"
    assert kb.task_policy_lock_error(row) is None


@pytest.mark.parametrize("record", [
    None, b"", b'{"version": 1, "updates": []}\x00', '{"version": 1, "updates": ["höchst"]}'.encode(),
    "directory", "previous-version",
], ids=["missing", "empty", "nul", "multibyte", "read-raises", "previous-version"])
def test_an_astra_raise_does_not_depend_on_the_model_update_record(reviewing, monkeypatch, record):
    """The raise reads the approved route, and that reads the update record."""
    monkeypatch.setattr(
        mp, "configured_assignment_for",
        lambda role: mp.assignment_for(role, "openai-codex" if role == "raphael-verifier" else "anthropic"),
    )
    conn, tid, head, review = reviewing(1)
    before = _row(conn, tid)
    path = reviewing.root / "raphael" / "model_policy_updates.json"
    path.parent.mkdir(exist_ok=True)
    if record == "directory":
        path.mkdir()
    elif record == "previous-version":
        path.write_text(json.dumps({"version": 1, "updates": [{
            "provider": "openai-codex", "from_model": "gpt-6.1-sol", "to_model": "gpt-6.2-sol",
            "decision_ref": "card-1", "approved_at": "2026-12-01T00:00:00Z", "state": "active",
        }]}), encoding="utf-8")
    elif record is not None:
        path.write_bytes(record)
    conn.execute(_ABORT_DELIVERED)
    conn.commit()

    out = _dispatch({"findings": [_finding(head)], "risk_tier": 2})

    assert "simulated storage fault" in out["error"]
    row = _row(conn, tid)
    assert (row["risk_tier"], row["pinned_effort"]) == (2, "max")
    assert (row["model_override"], row["reasoning_effort"]) == ("gpt-6.3-astra", "xhigh")
    assert row["model_policy_lock"] == before["model_policy_lock"]
    assert kb.task_policy_lock_error(row) is None


def test_an_astra_raise_that_cannot_be_recorded_changes_nothing(reviewing, monkeypatch):
    monkeypatch.setattr(
        mp, "configured_assignment_for",
        lambda role: mp.assignment_for(role, "openai-codex" if role == "raphael-verifier" else "anthropic"),
    )
    conn, tid, head, review = reviewing(1)
    before = _snapshot(conn, tid), _row(conn, tid)["pinned_effort"]
    conn.execute(_ABORT_DELIVERED.replace("'review_findings_delivered'", "'risk_tier_raised'"))
    conn.commit()

    out = _dispatch({"findings": [_finding(head)], "risk_tier": 2})

    assert "simulated storage fault" in out["error"]
    assert (_snapshot(conn, tid), _row(conn, tid)["pinned_effort"]) == before
    assert before[1] == "high"


@PINNED_OR_LEGACY
def test_a_raise_on_a_repeat_block_holds_for_the_next_review(reviewing, monkeypatch, pinned):
    conn, tid, head, review = reviewing(1, pinned=pinned)
    findings = [_finding(head)]
    assert _dispatch({"findings": findings})["outcome"] == "handed_back"
    run = kb.claim_task(conn, tid, claimer=f"{reviewing.host}:w1")
    assert run is not None
    # The implementer resubmits the unchanged candidate.
    assert kb.request_review(
        conn, tid, summary="unchanged", reviewer=kb.policy_resolved_reviewer(),
        expected_run_id=run.current_run_id,
    )
    _review_again(reviewing, monkeypatch, conn, tid, 1)
    before = _row(conn, tid)

    out = _dispatch({"findings": findings, "risk_tier": 2})

    assert out.get("ok") is True, out
    assert out["outcome"] == "owner_decision_blocked"
    assert out["risk_tier_raised"]["to"] == 2
    assert kb.unblock_task(conn, tid)
    _review_again(reviewing, monkeypatch, conn, tid, 2)
    _assert_next_review_holds_the_raise(conn, tid, before, pinned)


@PINNED_OR_LEGACY
def test_a_raise_on_a_failed_verdict_holds_for_the_next_review(reviewing, monkeypatch, pinned):
    conn, tid, head, review = reviewing(1, pinned=pinned)
    before = _row(conn, tid)
    conn.execute(_ABORT_DELIVERED)
    conn.commit()

    out = _dispatch({"findings": [_finding(head)], "risk_tier": 2})

    assert out.get("ok") is not True, out
    assert "simulated storage fault" in out["error"]
    conn.execute("DROP TRIGGER abort_delivered")
    conn.commit()
    assert _events(conn, tid, "changes_requested") == []
    assert kb.reclaim_task(conn, tid, reason="operator retry")
    _review_again(reviewing, monkeypatch, conn, tid, 1)
    _assert_next_review_holds_the_raise(conn, tid, before, pinned)


@PINNED_OR_LEGACY
def test_a_raise_on_a_refused_document_holds_for_the_next_review(reviewing, monkeypatch, pinned):
    conn, tid, head, review = reviewing(1, pinned=pinned)
    before = _row(conn, tid)
    monkeypatch.setattr(kb, "KANBAN_ATTACHMENT_MAX_BYTES", 64)

    out = _dispatch({"findings": [_finding(head)], "risk_tier": 2})

    assert out.get("ok") is not True, out
    assert "attachment exceeds" in out["error"]
    assert _events(conn, tid, "changes_requested") == []
    assert kb.reclaim_task(conn, tid, reason="operator retry")
    _review_again(reviewing, monkeypatch, conn, tid, 1)
    _assert_next_review_holds_the_raise(conn, tid, before, pinned)
