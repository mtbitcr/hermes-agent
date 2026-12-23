"""The Project snapshot cleans only the titles it returns, however many tasks are finished."""

from __future__ import annotations

import contextlib

import pytest

from hermes_cli import kanban_db, owner_workspace as ow
from hermes_cli.owner_text import check_owner_text

_NOW = 2_000_000_000
_DAY = 86_400
_LISTS = ("progress", "needs_attention", "decisions_needed", "active_work", "stale_candidates")


@pytest.fixture
def owner(monkeypatch) -> ow.OwnerContext:
    monkeypatch.setattr(ow, "_now", lambda: _NOW)
    return ow.resolve_owner_context()


def _project(owner: ow.OwnerContext) -> dict:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ow, "_confirm", lambda *_args, **_kwargs: {"approved": True})
        project = ow.bootstrap(owner, idempotency_key="title-work", name="Title Work")
    assert project["ok"] is True
    kanban_db.write_board_dispatch_state(project["board"], dispatch_enabled=True)
    project["slug"] = ow.list_committed_projects(owner)[0]["slug"]
    return project


def _cards(project: dict, count: int, *, status: str, age_days: int, title: str, block_kind=None) -> list[str]:
    with contextlib.closing(kanban_db.connect(board=project["board"])) as conn:
        ids = [
            kanban_db.create_task(conn, title=f"{title} {index}", project_id=project["project_id"])
            for index in range(count)
        ]
        with kanban_db.write_txn(conn):
            for index, task_id in enumerate(ids):
                at = _NOW - age_days * _DAY + index
                # A card in triage needs attention only when its work began and came back: an idea is no problem.
                conn.execute(
                    "UPDATE tasks SET status = ?, block_kind = ?, created_at = ?, started_at = ?, completed_at = ? "
                    "WHERE id = ?",
                    (
                        status, block_kind, at, at if status == "triage" else None, at if status == "done" else None,
                        task_id,
                    ),
                )
    return ids


def _board_with_every_list(project: dict, title: str = "Plan the workshop") -> None:
    _cards(project, 14, status="done", age_days=1, title=title)
    _cards(project, 14, status="triage", age_days=20, title=title)
    _cards(project, 14, status="blocked", age_days=2, title=title, block_kind="needs_input")
    _cards(project, 14, status="ready", age_days=2, title=title)


def _cleaned(monkeypatch, read) -> tuple[dict, int]:
    """``read()``'s answer and how many titles it cleaned."""
    real, calls = ow.owner_title, []
    with monkeypatch.context() as patch:
        patch.setattr(ow, "owner_title", lambda value: calls.append(value) or real(value))
        return read(), len(calls)


def _listed(steward: dict) -> int:
    return sum(len(steward[name]) for name in _LISTS)


@pytest.mark.parametrize("owner_waiting", [False, True])
def test_the_steward_cleans_only_the_titles_it_lists(owner, monkeypatch, owner_waiting):
    project = _project(owner)
    _board_with_every_list(project)

    def read():
        return ow.project_steward_snapshot(project_id=project["project_id"], owner_waiting=owner_waiting)

    before, cleaned_before = _cleaned(monkeypatch, read)
    _cards(project, 150, status="done", age_days=60, title="Finished long ago")
    after, cleaned_after = _cleaned(monkeypatch, read)

    assert all(before[name] for name in _LISTS)
    assert cleaned_before == _listed(before)
    assert cleaned_after == cleaned_before
    assert after == before


def test_the_project_snapshot_cleans_no_title_outside_its_windows(owner, monkeypatch):
    project = _project(owner)
    _cards(project, 260, status="done", age_days=60, title="Finished long ago")
    _cards(project, 3, status="ready", age_days=1, title="Book the room")

    snapshot, cleaned = _cleaned(monkeypatch, lambda: ow.read_project_snapshot(owner, project["slug"]))

    cards = sum(len(column["tasks"]) for column in snapshot["columns"])
    assert cards == 200 and snapshot["board"]["counts"]["done"] == 260
    assert cleaned == cards + len(snapshot["runs"]) + len(snapshot["workers"]) + _listed(snapshot["steward"])


def test_every_listed_title_is_still_cleaned(owner):
    project = _project(owner)
    private = "Read /home/deploy/private/notes.txt"
    _board_with_every_list(project, title=private)

    steward = ow.project_steward_snapshot(project_id=project["project_id"])

    for name in _LISTS:
        assert steward[name]
        assert {item["title"] for item in steward[name]} == {check_owner_text(None, "title")}
    assert "/home/deploy" not in str(steward)


def test_the_lists_and_counts_are_what_they_were(owner):
    """Fixed values: order, bounds, counts and truncation of a board that overflows every list."""
    project = _project(owner)
    _cards(project, 14, status="done", age_days=1, title="B03 \u2014 Send the report")
    _cards(project, 14, status="triage", age_days=20, title="Check the venue")
    _cards(project, 14, status="blocked", age_days=2, title="Choose the date", block_kind="needs_input")
    _cards(project, 14, status="ready", age_days=2, title="Book the room")
    _cards(project, 30, status="done", age_days=60, title="Finished long ago")

    steward = ow.project_steward_snapshot(project_id=project["project_id"], owner_waiting=True)

    titles = {name: [item["title"] for item in steward[name]] for name in _LISTS}
    assert titles == {
        "progress": [f"Send the report {index}" for index in range(13, 1, -1)],
        "needs_attention": [f"Check the venue {index}" for index in range(12)],
        "decisions_needed": [f"Choose the date {index}" for index in range(12)],
        "active_work": [f"Book the room {index}" for index in range(13, 1, -1)],
        "stale_candidates": [f"Check the venue {index}" for index in range(12)],
    }
    assert steward["counts"] == {
        "open": 42, "completed_in_window": 14, "needs_attention": 14, "awaiting_review": 0,
    }
    assert all(steward["truncated"][name] is True for name in _LISTS)


def test_the_snapshot_keeps_its_cards_order_counts_and_relations(owner):
    """Fixed values: an old finished parent stays in the window, with the links both ways."""
    project = _project(owner)
    done = _cards(project, 210, status="done", age_days=60, title="Finished long ago")
    ready = _cards(project, 2, status="ready", age_days=1, title="Book the room")
    with contextlib.closing(kanban_db.connect(board=project["board"])) as conn, kanban_db.write_txn(conn):
        conn.execute("UPDATE task_events SET created_at = (SELECT created_at FROM tasks WHERE id = task_id)")
        conn.executemany(
            "INSERT INTO task_links(parent_id, child_id) VALUES (?, ?)",
            [(done[0], ready[0]), (ready[0], ready[1])],
        )

    snapshot = ow.read_project_snapshot(owner, project["slug"])

    columns = {column["name"]: column["tasks"] for column in snapshot["columns"]}
    links = {task["id"]: (task["parent_ids"], task["child_ids"]) for tasks in columns.values() for task in tasks}
    assert [task["id"] for task in columns["ready"]] == ready
    # The linked parent, then the 197 newest finished cards, oldest first.
    assert [task["id"] for task in columns["done"]] == [done[0], *done[-197:]]
    assert links[done[0]] == ([], [ready[0]])
    assert links[ready[0]] == ([done[0]], [ready[1]])
    assert links[ready[1]] == ([ready[0]], [])
    assert snapshot["board"]["counts"]["done"] == 210 and snapshot["board"]["counts"]["ready"] == 2
    assert snapshot["board"]["total"] == 212 and snapshot["truncated"]["tasks"] is True
