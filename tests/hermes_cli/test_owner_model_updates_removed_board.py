"""An undo of a model update finishes when the board of a committed Project was removed.

``_rolled_back_event`` opens the board of each committed Project to find the
suggestion of the undone decision. A board with no store raises
``BoardFenceClosedError``; that Project holds no suggestion, so it is skipped.
Every other error from the open keeps failing the undo as ``Unavailable``.
"""

from __future__ import annotations

import contextlib
import logging
import sqlite3

import pytest

from hermes_cli import kanban_db, owner_workspace as ow, projects_db
from hermes_cli import owner_model_updates as omu
from hermes_constants import get_default_hermes_root
from tests.gateway.test_api_server_owner_model_updates import (  # noqa: F401  (fixtures)
    _CURRENT,
    _NEWER,
    _PROVIDER,
    _SUBJECT,
    _events,
    _project,
    _suggestion,
    live_models,
    owner,
    roles,
)

MOVED = ["raphael-builder", "raphael-business"]


def _undo_state_path():
    return get_default_hermes_root() / "raphael" / "model_policy_updates.undo.json"


def _audit(roles, provider, model):
    return [
        {
            "provider": "test", "principal": "test", "credential_id": "test", "grant": "models",
            "source": "raphael-models", "method": "POST", "route_template": "/api/model-updates/undo",
            "action": "model_update_undo", "profile": role, "model_provider": provider, "model": model,
            "decision": "allow", "status": 200, "ip": "127.0.0.1",
        }
        for role in roles
    ]


def _fail_open(patch, boards, error):
    """Make the open of each of ``boards`` raise ``error`` inside ``_rolled_back_event`` only.

    Every other open, the route write's own reads among them, runs as deployed.
    """
    boards = {boards} if isinstance(boards, str) else set(boards)
    real_connect, real_event, inside = kanban_db.connect, omu._rolled_back_event, []

    def connect(*args, **kwargs):
        if inside and kwargs.get("board") in boards:
            raise error(kwargs["board"]) if callable(error) else error
        return real_connect(*args, **kwargs)

    def rolled_back_event(entry):
        inside.append(True)
        try:
            return real_event(entry)
        finally:
            inside.pop()

    patch.setattr(kanban_db, "connect", connect)
    patch.setattr(omu, "_rolled_back_event", rolled_back_event)


def _fenced(board):
    return kanban_db.BoardFenceClosedError(
        kanban_db.FenceRefusal(
            outcome=kanban_db.FenceOutcome.REFUSED_CLOSED,
            rule=kanban_db.FenceRefusalRule.GA_4,
            board=board,
            message=f"board {board!r} has no store",
        )
    )


class _Team:
    def __init__(self, removed, live, suggestion_id):
        self.removed, self.live, self.suggestion_id = removed, live, suggestion_id

    def receipts(self):
        return _events(self.live, self.suggestion_id, "model_update_rolled_back")


def _make_team(owner, removed_first: bool) -> _Team:
    """Two committed Projects: one whose board is removed later, one that holds the update's suggestion."""
    removed = _project(owner, "Removed board")
    live = _project(owner, "Team settings")
    # The Projects list in the order of their committed receipts' ``updated_at``, whatever the clock said.
    first, second = (removed, live) if removed_first else (live, removed)
    with contextlib.closing(sqlite3.connect(projects_db.projects_db_path())) as conn, conn:
        for stamp, project in ((1_000, first), (2_000, second)):
            moved = conn.execute(
                "UPDATE owner_workspace_receipts SET updated_at = ? "
                "WHERE operation = 'owner_workspace_bootstrap' AND status = 'committed' "
                "AND CASE WHEN json_valid(result_json) THEN json_extract(result_json, '$.project_id') END = ?",
                (stamp, project["project_id"]),
            )
            assert moved.rowcount == 1
    boards = [p["board"] for p in ow.list_committed_projects(owner)]
    assert boards == ([removed["board"], live["board"]] if removed_first else [live["board"], removed["board"]])
    suggestion_id = _suggestion(live, _SUBJECT)
    ref = ow._owner_decision_ref(owner, authority="recommendation", native_id=suggestion_id)
    omu.apply_model_update(owner, decision_ref=ref, reason="Update")
    return _Team(removed, live, suggestion_id)


@pytest.fixture(params=[True, False], ids=["removed first", "removed last"])
def team(request, owner, roles, live_models):
    return _make_team(owner, request.param)


@pytest.fixture
def first_team(owner, roles, live_models):
    """The removed board is read before the suggestion's board, so an error from its open is reached."""
    return _make_team(owner, True)


def test_an_undo_finishes_when_a_committed_board_was_removed(team, monkeypatch, caplog):
    with monkeypatch.context() as patch:
        _fail_open(patch, team.removed["board"], _fenced)
        result = omu.undo_last_model_update(audit=_audit)

    assert result == {"state": "undone", "roles": MOVED, "from_model": _CURRENT, "to_model": _NEWER}
    assert not _undo_state_path().exists()


def test_the_suggestion_on_the_other_board_still_gets_its_receipt(team, monkeypatch):
    with monkeypatch.context() as patch:
        _fail_open(patch, team.removed["board"], _fenced)
        omu.undo_last_model_update(audit=_audit)

    [receipt] = team.receipts()
    assert receipt["roles"] == MOVED
    assert (receipt["from_model"], receipt["to_model"]) == (_CURRENT, _NEWER)


def test_a_settled_undo_is_not_written_twice(team, monkeypatch):
    with monkeypatch.context() as patch:
        _fail_open(patch, team.removed["board"], _fenced)
        omu.undo_last_model_update(audit=_audit)
        assert omu.undo_last_model_update(audit=_audit)["state"] == "already_undone"
        omu._settle_pending()

    assert len(team.receipts()) == 1


@pytest.mark.parametrize(
    "error",
    [
        sqlite3.OperationalError("database is locked"),
        RuntimeError("not the fence"),
        OSError("board store cannot be read"),
    ],
    ids=lambda error: type(error).__name__,
)
def test_another_error_from_the_open_is_not_swallowed(first_team, monkeypatch, error):
    with monkeypatch.context() as patch:
        _fail_open(patch, first_team.removed["board"], error)
        with pytest.raises(omu.Unavailable) as raised:
            omu.undo_last_model_update(audit=_audit)

    assert raised.value.__cause__ is error
    assert _undo_state_path().exists()
    assert first_team.receipts() == []


def test_an_undo_pending_from_another_error_finishes_once_the_board_is_removed(first_team, monkeypatch):
    with monkeypatch.context() as patch:
        _fail_open(patch, first_team.removed["board"], sqlite3.OperationalError("database is locked"))
        with pytest.raises(omu.Unavailable):
            omu.undo_last_model_update(audit=_audit)
    assert _undo_state_path().exists()

    with monkeypatch.context() as patch:
        _fail_open(patch, first_team.removed["board"], _fenced)
        omu._settle_pending()

    assert not _undo_state_path().exists()
    assert len(first_team.receipts()) == 1


def test_an_undo_finishes_without_a_receipt_when_every_board_was_removed(team, monkeypatch, caplog):
    with monkeypatch.context() as patch, caplog.at_level(logging.WARNING):
        _fail_open(patch, [team.removed["board"], team.live["board"]], _fenced)
        result = omu.undo_last_model_update(audit=_audit)

    assert result["state"] == "undone"
    assert not _undo_state_path().exists()
    assert team.receipts() == []
    assert "no suggestion for its receipt" in caplog.text


def test_a_receipt_write_that_fails_after_the_open_still_keeps_the_undo_pending(team, monkeypatch):
    def locked(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    with monkeypatch.context() as patch:
        _fail_open(patch, team.removed["board"], _fenced)
        patch.setattr(omu, "_append_receipt", locked)
        with pytest.raises(omu.Unavailable):
            omu.undo_last_model_update(audit=_audit)

    assert _undo_state_path().exists()
    assert team.receipts() == []
