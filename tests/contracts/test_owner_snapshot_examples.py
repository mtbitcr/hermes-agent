"""Owner snapshot examples (contract map section 5, test 1).

Every example comes from the adapter's real ``GET
/v1/owner-workspace/projects/{slug}/snapshot`` route over
``read_project_snapshot``, on real boards in the per-test home, except the run
receipts, which come from ``_owner_project_run_projection``, the helper the
snapshot builds each run with. What is asserted is described in
tests/contracts/conftest.py; each closed vocabulary is checked wherever it
occurs, in the live answers and in every saved example alike, and the values
each takes must agree.
"""

from __future__ import annotations

import contextlib
import json
import os
from unittest.mock import patch

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter
from hermes_cli import (
    journeys_hold, kanban_db, owner_results, owner_workspace as ow, projects_db,
)
from hermes_constants import get_hermes_home
from tests.contracts import conftest as contract
from tests.gateway.test_api_server_owner_suggestion_decisions import (  # noqa: F401  (owner is a fixture)
    _project,
    _write_owner_workspace_config,
    owner,
)
from tests.gateway.test_api_server_runs import _capability_stopped_task
from tests.hermes_cli.test_kanban_delivery_outcome import _delivery, _red_check_returned
from tests.hermes_cli.test_kanban_work_items import _continued_by
from tests.hermes_cli.test_owner_project_removal import (
    _call,
    _n,
    _real_board,
    _start_and_join,
)
from tests.hermes_cli.test_owner_provider_wait import (  # noqa: F401  (root and clock are fixtures)
    STEWARD,
    _waiting_and_refused,
    clock,
    root,
)
from tests.hermes_cli.test_owner_workspace import (
    _capability_receipt_metadata,
    _capability_run,
    _ended_run,
    _gave_up_task,
)

FAMILY = "owner_snapshot"
V1 = ",".join((
    ow.OWNER_PROJECT_RUN_CONTEXT_CAPABILITY,
    ow.OWNER_PROJECT_PLANNING_CONTEXT_CAPABILITY,
    ow.OWNER_WAITING_CAPABILITY,
    ow.PROVIDER_WAIT_CAPABILITY,
))
V2 = f"{V1},{ow.OWNER_PROJECT_PLANNING_CONTEXT_V2_CAPABILITY}"


def _app() -> web.Application:
    """The adapter's own Project snapshot route, registered as ``connect()`` does."""
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    app = web.Application()
    for method, path, handler in adapter._http_route_table():
        if path.endswith("/snapshot"):
            app.router.add_route(method, path, handler)
    return app


async def _snapshot(client: TestClient, slug: str, capabilities: str = "") -> dict:
    params = {"capabilities": capabilities} if capabilities else None
    resp = await client.get(
        f"/v1/owner-workspace/projects/{slug}/snapshot", params=params,
    )
    return {"status": resp.status, "body": await resp.json()}


def _slug(owner: ow.OwnerContext, project: dict) -> str:
    return next(
        item["slug"] for item in ow.list_committed_projects(owner)
        if str(item["project_id"]) == project["project_id"]
    )


def _task(board: str, project: dict, title: str, **fields) -> str:
    with contextlib.closing(kanban_db.connect(board=board)) as conn:
        return kanban_db.create_task(
            conn, title=title, assignee="default", project_id=project["project_id"],
            **fields,
        )


def _transient_stopped_task(board: str, project: dict, title: str) -> None:
    """Work that a passing fault stopped: a problem that Raphael handles, no question to the owner."""
    task_id = _task(board, project, title)
    with contextlib.closing(kanban_db.connect(board=board)) as conn:
        assert kanban_db.claim_task(conn, task_id) is not None
        assert kanban_db.block_task(
            conn, task_id, reason="the print service does not answer", kind="transient",
            expected_run_id=kanban_db.get_task(conn, task_id).current_run_id,
        )


def _tasks(example: dict) -> list[dict]:
    return [
        task for column in example["body"]["data"]["columns"] for task in column["tasks"]
    ]


@pytest.mark.asyncio
async def test_the_snapshot_examples_carry_every_task_state_and_capability(
    owner, owner_payload_example,
):
    project = _project(owner, "Workshop Pilot")
    board, slug = project["board"], _slug(owner, project)
    approved = _task(board, project, "Review the approved outline")
    archived = _task(board, project, "Draft the old agenda")
    with contextlib.closing(kanban_db.connect(board=board)) as conn:
        assert kanban_db.request_review(conn, approved, summary="Ready.")
        # A completion or an archive promotes a given-up card back to ready, so
        # they go first; an archived card stays in the planning context.
        assert kanban_db.complete_task(conn, approved, result="Approved.")
        assert kanban_db.archive_task(conn, archived)
    # The breaker trips on every ready or review card, so this comes next.
    _gave_up_task(board, project["project_id"], "Print the workshop handouts")
    _capability_stopped_task(board, project["project_id"], "Connect the payment provider")
    _transient_stopped_task(board, project, "Order the name tags")
    drafted = _task(board, project, "Draft the workshop agenda", risk_tier=0)
    with contextlib.closing(kanban_db.connect(board=board)) as conn:
        with kanban_db.write_txn(conn):
            conn.execute("UPDATE tasks SET risk_tier = 1 WHERE id = ?", (drafted,))
            kanban_db._append_event(
                conn, drafted, "risk_tier_raised",
                {"from": 0, "to": 1, "reviewer": "default", "run_id": 1},
            )
    reviews = {
        state: _task(board, project, f"Review the {state} outline")
        for state in ("awaiting", "changes")
    }
    working = _task(board, project, "Rehearse the workshop")
    with contextlib.closing(kanban_db.connect(board=board)) as conn:
        for task_id in reviews.values():
            assert kanban_db.request_review(conn, task_id, summary="Ready.")
        assert kanban_db.claim_review_task(conn, reviews["changes"]) is not None
        assert kanban_db.request_changes(
            conn, reviews["changes"], reason="Name the date first.",
        )[0]
        # A live claim held by this process is a verified worker, and the file
        # its run attaches is bound to that run by the attachment receipt.
        assert kanban_db.claim_task(conn, working) is not None
        kanban_db._set_worker_pid(conn, working, os.getpid())
        run_id = int(kanban_db.get_task(conn, working).current_run_id)
        kanban_db.store_attachment_bytes(
            conn, working, "plan.md", b"# Plan\n", content_type="text/markdown",
            board=board, expected_run_id=run_id,
        )
    # A card after unfinished work is planned, and one put off is scheduled.
    _task(board, project, "Book the workshop room", parents=(working,))
    scheduled = _task(board, project, "Send the invitations")
    with contextlib.closing(kanban_db.connect(board=board)) as conn:
        assert kanban_db.schedule_task(conn, scheduled, reason="After the venue answers.")

    async with TestClient(TestServer(_app())) as client:
        live = {
            "project_snapshot": await _snapshot(client, slug, V1),
            "project_snapshot_planning_context_v2": await _snapshot(client, slug, V2),
            "project_snapshot_without_capabilities": await _snapshot(client, slug),
            "project_not_found": await _snapshot(client, "no-such-project"),
        }
        unavailable = ow.OwnerWorkspaceError("snapshot_unavailable", "unreadable")
        with patch.object(ow, "read_project_snapshot", side_effect=unavailable):
            live["owner_workspace_unavailable"] = await _snapshot(client, slug)
        with patch.object(ow, "read_project_snapshot", side_effect=RuntimeError("x")):
            live["owner_workspace_unavailable_unexpected"] = await _snapshot(client, slug)
        _write_owner_workspace_config(enabled=False)
        live["owner_workspace_not_enabled"] = await _snapshot(client, slug)

    saved = {kind: owner_payload_example(FAMILY, kind, body) for kind, body in live.items()}

    for answers in (live, saved):
        tasks = _tasks(answers["project_snapshot"])
        assert any("owner_wait" in task for task in tasks)
        assert all(type(task["risk_tier_raised"]) is bool for task in tasks)
        assert {task["risk_tier"] for task in tasks} == {1, None}
        assert [task["risk_tier_raised"] for task in tasks].count(True) == 1
        assert not any("owner_wait" in task for task in _tasks(
            answers["project_snapshot_without_capabilities"]))
        data = answers["project_snapshot"]["body"]["data"]
        assert data["workers"] and data["attachments"]
        for kind in ("project_snapshot", "project_snapshot_planning_context_v2"):
            assert "planning_context" in answers[kind]["body"]["data"]
        assert "planning_context" not in (
            answers["project_snapshot_without_capabilities"]["body"]["data"])
        assert set(data["truncated"]) == {"tasks", "workers", "attachments", "runs"}
        errors = [answer for answer in answers.values() if "error" in answer["body"]]
        assert {answer["body"]["error"]["code"] for answer in errors} == {
            "project_not_found", "owner_workspace_unavailable", "owner_workspace_not_enabled",
        }
        assert all(answer["status"] >= 400 for answer in errors)


@pytest.mark.asyncio
async def test_the_steward_examples_carry_every_steward_state(
    owner, owner_payload_example, monkeypatch,
):
    projects = {name: _project(owner, f"{name.title()} Pilot") for name in (
        "fresh", "working", "complete", "paused", "finishing", "attention", "waiting",
        "waiting for checks",
    )}
    for name in ("working", "attention", "waiting", "waiting for checks"):
        kanban_db.write_board_dispatch_state(projects[name]["board"], dispatch_enabled=True)
    _transient_stopped_task(projects["attention"]["board"], projects["attention"], "Print the handouts")
    for name in ("working", "complete", "paused", "finishing", "waiting for checks"):
        _task(projects[name]["board"], projects[name], "Draft the agenda")
    with contextlib.closing(kanban_db.connect(board=projects["complete"]["board"])) as conn:
        [done] = [task.id for task in kanban_db.list_tasks(conn)
                  if task.project_id == projects["complete"]["project_id"]]
        assert kanban_db.complete_task(conn, done, result="Done.")
    # A pause leaves the work already underway to finish.
    with contextlib.closing(kanban_db.connect(board=projects["finishing"]["board"])) as conn:
        [underway] = [task.id for task in kanban_db.list_tasks(conn)
                      if task.project_id == projects["finishing"]["project_id"]]
        assert kanban_db.claim_task(conn, underway) is not None
        kanban_db._set_worker_pid(conn, underway, os.getpid())
    for name in ("paused", "finishing"):
        kanban_db.write_board_metadata(
            projects[name]["board"], dispatch_enabled=False, dispatch_paused_by_owner=True,
        )
    _capability_stopped_task(projects["waiting"]["board"],
                             projects["waiting"]["project_id"], "Connect the provider")
    project_id, deleted_slug = _real_board(monkeypatch)
    _start_and_join(project_id, "contract")
    # A recoverable removal confirmed as permanent leaves no copy to restore.
    project_id, permanent_slug = _real_board(monkeypatch)
    _start_and_join(project_id, "contract")
    with projects_db.connect_closing() as conn:
        served = ow._project_removal_state(conn, project_id, permanent_slug)
    assert _call(project_id, f"permanent{_n[0]}", "confirm_permanent",
                 consequences_digest=served["consequences_digest"])["ok"]
    for thread in list(ow._removal_background_threads):
        thread.join(timeout=60)

    async with TestClient(TestServer(_app())) as client:
        live = []
        for name, project in projects.items():
            # Only the eighth Project is read while the journeys hold is active.
            held = {"active": True, "reason": "running", "latest_end": 4_000_000_000}
            with (patch.object(journeys_hold, "state", return_value=held)
                  if name == "waiting for checks" else contextlib.nullcontext()):
                live.append(
                    (await _snapshot(client, _slug(owner, project), V1))["body"]["data"]["steward"]
                )
        deleted = await _snapshot(client, deleted_slug, V1)
        permanent = await _snapshot(client, permanent_slug, V1)

    saved = owner_payload_example(FAMILY, "steward_states", live)
    saved_deleted = owner_payload_example(FAMILY, "deleted_project", deleted)
    saved_permanent = owner_payload_example(FAMILY, "permanently_deleted_project", permanent)
    for removed in (deleted, saved_deleted, permanent, saved_permanent):
        data = removed["body"]["data"]
        assert data["steward"]["removal_state"] == data["removal_state"]
    for stewards in (live, saved):
        summaries = [steward["execution"]["summary"] for steward in stewards]
        assert len(set(summaries)) == len(stewards)
    for removed in (permanent, saved_permanent):
        assert removed["body"]["data"]["removal_state"]["restorable"] is False
    for removed in (deleted, saved_deleted):
        assert removed["body"]["data"]["removal_state"]["restorable"] is True


@pytest.mark.asyncio
async def test_the_provider_wait_example_carries_the_held_card_and_its_waiting_run(
    root, clock, monkeypatch, owner_payload_example,
):
    monkeypatch.setenv("HERMES_HOME", str(root / "profiles" / STEWARD))
    scene = _waiting_and_refused(root, ow.resolve_owner_context())
    clock["t"] = scene["held"].ended_at + 60
    monkeypatch.setattr("gateway.run._hermes_home", get_hermes_home())
    _write_owner_workspace_config(enabled=True)

    async with TestClient(TestServer(_app())) as client:
        live = await _snapshot(client, scene["project"]["slug"], V1)

    saved = owner_payload_example(FAMILY, "provider_wait", live)
    for answer in (live, saved):
        assert ow._OWNER_STOPPED_WORK_PROVIDER_WAIT in contract.closed_values(
            _tasks(answer), ("stopped_work",))
        assert "waiting" in contract.closed_values(
            answer["body"]["data"]["runs"], ("receipt", "outcome"))


@pytest.mark.asyncio
async def test_the_delivery_outcome_example_carries_every_outcome_state(
    owner, owner_payload_example,
):
    project = _project(owner, "Website Pilot")
    board, slug = project["board"], _slug(owner, project)
    rows = {"merged": "merged", "returned": "replaced", "open": "auto_merge_armed",
            "closed": "closed_outside"}
    cards = {state: _task(board, project, f"Publish the {state} page") for state in rows}
    _task(board, project, "Plan the follow-up")  # a card with no delivery row
    # Done work whose delivery is unfinished is listed as "Being delivered", a
    # label the active_work vocabulary does not hold, so the open card stays ready.
    with contextlib.closing(kanban_db.connect(board=board)) as conn:
        for state in ("merged", "returned", "closed"):
            assert kanban_db.complete_task(conn, cards[state], result="Done.")
    for number, (state, row_state) in enumerate(rows.items(), start=41):
        row_id = _delivery(project, cards[state], row_state, number=number)
        if state == "returned":
            _red_check_returned(project, cards[state], row_id, number=number)

    async with TestClient(TestServer(_app())) as client:
        live = await _snapshot(client, slug, f"{V1},{ow.DELIVERY_OUTCOME_CAPABILITY}")

    saved = owner_payload_example(FAMILY, "delivery_outcome", live)
    for answer in (live, saved):
        outcomes = [task["delivery_outcome"] for task in _tasks(answer)]
        assert None in outcomes
        assert contract.closed_values(_tasks(answer), ("delivery_outcome", "state")) == set(rows)
        for outcome in filter(None, outcomes):
            assert outcome["url"] == (
                f"https://github.com/{outcome['repository']}/pull/{outcome['pull_request']}")
        # Each run carries the outcome of its own task, which is its card's outcome.
        card_outcome = {task["title"]: task["delivery_outcome"] for task in _tasks(answer)}
        runs = answer["body"]["data"]["runs"]
        assert {run["task_title"] for run in runs} == {f"Publish the {state} page" for state in cards if state != "open"}
        for run in runs:
            assert run["delivery_outcome"] == card_outcome[run["task_title"]] is not None
        assert contract.closed_values(runs, ("delivery_outcome", "state")) == set(rows) - {"open"}
        for run in runs:
            assert set(run) == {
                "task_title", "has_newer_run", "retry_origin", "started_at", "finished_at", "receipt",
                "delivery_outcome"}
        assert not any(task_id in json.dumps(runs) for task_id in cards.values())


@pytest.mark.asyncio
async def test_the_work_item_example_carries_current_and_earlier_attempts(
    owner, owner_payload_example,
):
    project = _project(owner, "Signup Pilot")
    board, slug = project["board"], _slug(owner, project)
    source = _task(board, project, "Build the signup form")
    rework = _task(board, project, "Rework the signup form")
    alone = _task(board, project, "Book the photographer")
    # The source's run finished and the source recorded its rework, as
    # _continuation does; the rework was tried again and its newest run goes on.
    with contextlib.closing(kanban_db.connect(board=board)) as conn:
        assert kanban_db.claim_task(conn, source) is not None
        assert kanban_db.complete_task(conn, source, result="Returned for rework.")
        _continued_by(conn, source, rework)
        assert kanban_db.claim_task(conn, rework) is not None
        assert kanban_db.reclaim_task(conn, rework, reason="try again")
        assert kanban_db.claim_task(conn, rework) is not None

    async with TestClient(TestServer(_app())) as client:
        live = await _snapshot(client, slug, f"{V1},{ow.WORK_ITEM_CAPABILITY}")

    def items(answer):
        """Each work item as its rows' kind, title and current flag; the keys themselves left out."""
        found = {}
        for kind, rows in (("card", _tasks(answer)), ("run", answer["body"]["data"]["runs"])):
            for row in rows:
                found.setdefault(row["work_item"]["key"], []).append(
                    (kind, row.get("title", row.get("task_title")), row["work_item"]["current"]))
        return sorted(sorted(rows) for rows in found.values())

    saved = owner_payload_example(FAMILY, "work_item", live)
    assert items(live) == [[("card", "Book the photographer", True)], [
        ("card", "Build the signup form", False), ("card", "Rework the signup form", True),
        ("run", "Build the signup form", False), ("run", "Rework the signup form", False),
        ("run", "Rework the signup form", True)]]
    assert items(saved) == items(live)
    for answer in (live, saved):
        cards, runs = _tasks(answer), answer["body"]["data"]["runs"]
        for row in (*cards, *runs):
            assert set(row["work_item"]) == {"key", "current"}
        assert {card["work_item"]["current"] for card in cards} == {True, False}
        assert {run["work_item"]["current"] for run in runs} == {True, False}
        ids = {source, rework, alone} | {card["id"] for card in cards}
        assert not any(task_id in json.dumps(runs) for task_id in ids)


@pytest.mark.asyncio
async def test_the_owner_results_example_carries_a_full_a_bare_and_a_partly_hidden_work(
    owner, owner_payload_example,
):
    project = _project(owner, "Breakfast Pilot")
    board, slug = project["board"], _slug(owner, project)
    finished = {
        "Write the breakfast flyer": {
            "summary": "Der Flyer ist da.\n\nMontag bis Samstag, 8 bis 11 Uhr.",
            "metadata": {
                "owner_to_check_before_printing": ["Is 4,90 the right price?"],
                "limits": ["Nobody has printed the flyer yet."],
                "use_attachments": ["breakfast.pdf (id 3)"],
            },
        },
        "Write the birthday note": {"result": "Alles Gute zum Geburtstag!"},
        "Write the invitation": {"summary": "Die Einladung ist da.\n\nSee invitation.pdf."},
    }
    cards = []
    for minute, (title, fields) in enumerate(finished.items()):
        cards.append(_task(board, project, title))
        with contextlib.closing(kanban_db.connect(board=board)) as conn, \
                patch("time.time", return_value=contract.FROZEN_TIME + 60 * minute):
            assert kanban_db.claim_task(conn, cards[-1]) is not None
            assert kanban_db.complete_task(conn, cards[-1], **fields)

    async with TestClient(TestServer(_app())) as client:
        live = await _snapshot(client, slug, owner_results.OWNER_RESULTS_CAPABILITY)

    saved = owner_payload_example(FAMILY, "owner_results", live)
    for answer in (live, saved):
        found = answer["body"]["data"]["owner_results"]
        assert set(found) == {"results", "omitted"} and found["omitted"] == 0
        invitation, birthday, flyer = found["results"]
        for work in found["results"]:
            assert set(work) == {
                "title", "work_key", "completed_at", "notes", "checks", "limits", "warnings"}
            assert owner_results.NO_TEST in work["warnings"]
        assert (flyer["notes"], flyer["checks"], flyer["limits"]) == (
            [finished[flyer["title"]]["summary"]], ["Is 4,90 the right price?"],
            ["Nobody has printed the flyer yet."])
        assert birthday["notes"] == ["Alles Gute zum Geburtstag!"]
        assert {owner_results.NO_CHECKS, owner_results.NO_LIMITS} <= set(birthday["warnings"])
        assert invitation["notes"] == ["Die Einladung ist da."]
        assert owner_results.HIDDEN_NOTE in invitation["warnings"]
        assert not any(private in json.dumps(found) for private in (*cards, ".pdf", "attachments"))


def test_the_run_receipt_examples_carry_every_outcome_and_summary(owner_payload_example):
    resume_at = 1_790_179_200
    cases = [
        (_ended_run("running", None, ended_at=None), {}),
        (_ended_run("completed", None), {"owner_retry_reason": "The key was added."}),
        (_ended_run("review_requested", None), {}),
        (_ended_run("scheduled", None), {}),
        (_ended_run("rate_limited", None),
         {"provider_wait": True, "provider_resume_at": resume_at}),
        (_ended_run("rate_limited", None), {}),
        (_ended_run("rate_limited", {"rate_limit_reset_at": resume_at}), {}),
        (_ended_run("provider_refused", None), {"provider_wait": True}),
        (_ended_run("crashed", None), {}),
        (_ended_run("changes_requested", None), {"owner_waiting": True}),
        (_ended_run("blocked", None), {"owner_waiting": True}),
        (_ended_run("cancelled", None), {}),
    ]
    origins = [
        kanban_db.RETRY_ORIGIN_NONE, kanban_db.RETRY_ORIGIN_AUTOMATIC,
        kanban_db.RETRY_ORIGIN_OWNER, kanban_db.RETRY_ORIGIN_UNATTRIBUTED,
    ]
    live = [
        ow._owner_project_run_projection(
            run, "Draft the workshop agenda", task_pin=None,
            has_newer_run=origins[index % 4] != kanban_db.RETRY_ORIGIN_NONE,
            retry_origin=origins[index % 4], run_context=True, **options,
        )
        for index, (run, options) in enumerate(cases)
    ]

    saved = owner_payload_example(FAMILY, "run_receipts", live)
    assert {run["receipt"]["summary"] for run in saved} == {
        run["receipt"]["summary"] for run in live
    }


def test_the_run_receipt_route_examples_carry_every_runtime_and_cost_state(
    owner_payload_example,
):
    """Native runtime receipts, projected as the snapshot projects each run.

    Version 4 is not a receipt version the owner reads, so its route is
    unknown; a receipt without a cost keeps its route; the capability object
    is read from version 3 receipts only.
    """
    receipts = [_capability_receipt_metadata(4), _capability_receipt_metadata(2)]
    del receipts[-1]["runtime_receipt"]["cost"]
    for state in ("estimated", "exact", "reported", "included"):
        receipts.append(_capability_receipt_metadata(2))
        receipts[-1]["runtime_receipt"]["cost"]["state"] = state
    for source in ("session-tool-calls", "unavailable"):
        receipts.append(_capability_receipt_metadata(3, {
            "schema_version": 1, "skills": [], "skills_truncated": False,
            "tools": ["read_file"], "tools_truncated": False, "connections": [],
            "connections_truncated": False, "source": source, "truncated": False,
        }))
    live = [
        ow._owner_project_run_projection(
            _capability_run(metadata), "Draft the workshop agenda", task_pin=None,
            has_newer_run=False, run_context=True,
        )
        for metadata in receipts
    ]

    saved = owner_payload_example(FAMILY, "run_receipt_routes", live)
    for runs in (live, saved):
        runtimes = [run["receipt"]["runtime"] for run in runs]
        assert [
            "capability" in runtime for runtime in runtimes
        ] == [metadata["runtime_receipt"]["schema_version"] == 3 for metadata in receipts]
    assert {run["receipt"]["cost"]["summary"] for run in saved} == {
        run["receipt"]["cost"]["summary"] for run in live
    }


def test_the_snapshot_examples_keep_to_every_closed_vocabulary():
    """The saved snapshot examples, read together, take every value of each
    row of the table; the fixture holds each one to its row."""
    contract.assert_closed_vocabularies_covered(FAMILY)


def _saved(record_kind: str):
    path = contract.OWNER_PAYLOADS / FAMILY / f"{record_kind}.json"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", ["live", "saved", "second_record"])
def test_a_value_outside_its_row_fails_the_closed_vocabulary_check(case):
    """One allowed value, changed in memory to one outside its row, fails the
    check, which names the payload, the concrete path and the value: in a live
    run receipt, in the saved snapshot and in the second steward of a list."""
    if case == "live":
        kind, payload = "run_receipts", [ow._owner_project_run_projection(
            _ended_run("completed", None), "Draft the workshop agenda", task_pin=None,
            has_newer_run=False, run_context=True,
        )]
        record, key, where = payload[0]["receipt"], "outcome", "[0].receipt.outcome"
    elif case == "saved":
        kind = "project_snapshot"
        payload = _saved(kind)
        record, key = payload["body"]["data"]["runs"][0], "retry_origin"
        where = "body.data.runs[0].retry_origin"
    else:
        kind = "steward_states"
        payload = _saved(kind)
        record, key, where = payload[1]["execution"], "state", "[1].execution.state"
    label = "live" if case == "live" else "saved"
    value = f"not_a_{key}"
    record[key] = value
    with pytest.raises(AssertionError) as failure:
        contract.check_closed_vocabularies(label, FAMILY, kind, payload)
    assert f"{label} {FAMILY}/{kind}: {where} = {value!r}" in str(failure.value)


@pytest.mark.asyncio
async def test_result_files_example_keeps_the_two_flyers_separate(owner, owner_payload_example):
    from tests.hermes_cli.test_owner_results import _flyers

    project = _project(owner, "Breakfast Pilot")
    slug = _slug(owner, project)
    _flyers({"id": project["project_id"], "board": project["board"]})
    async with TestClient(TestServer(_app())) as client:
        live = await _snapshot(client, slug, "work_item_v1,owner_results_v1,result_files_v1")
    saved = owner_payload_example(FAMILY, "result_files", live)
    for answer in (live, saved):
        data = answer["body"]["data"]
        files = data["result_files"]
        assert set(files) == {"project_id", "groups", "separate", "truncated"}
        assert files["project_id"] == data["project"]["id"]
        assert files["separate"] == [] and files["truncated"] is False
        tasks = {t["work_item"]["key"]: t for t in _tasks(answer)}
        originals = {a["id"]: a for a in data["attachments"] if a["source_attachment_id"] is None}
        assert len(files["groups"]) == len(data["owner_results"]["results"]) == 2
        for group, result, ids, earlier in zip(files["groups"], data["owner_results"]["results"],
                                                ("19 20 17 18", "16 14 13 15"), ("earlier", "may_not_open")):
            assert set(group) == {"work_key", "completed_at", "source_revision", "state", "files"}
            assert group["work_key"] == result["work_key"]
            assert group["completed_at"] == result["completed_at"]
            assert group["source_revision"] == tasks[group["work_key"]]["event_revision"]
            assert group["state"] == "recommended"
            for row, key, role in zip(group["files"], ids.split(),
                                      ("recommended", "recommended", earlier, earlier), strict=True):
                assert row == {"attachment_id": key, "created_at": originals[key]["created_at"], "role": role}


@pytest.mark.asyncio
async def test_result_files_tell_the_work_of_a_file_that_stands_apart(owner):
    """Unfinished work has no group. The app finds the work of such a file by the same two keys."""
    project = _project(owner, "Breakfast Pilot")
    with contextlib.closing(kanban_db.connect(board=project["board"])) as conn:
        card = kanban_db.create_task(conn, project_id=project["project_id"], title="Flyer", assignee="worker")
        kanban_db.store_attachment_bytes(
            conn, card, "draft.pdf", b"example", board=project["board"], uploaded_by="worker")
    async with TestClient(TestServer(_app())) as client:
        live = await _snapshot(client, _slug(owner, project), "work_item_v1,result_files_v1")
    data = live["body"]["data"]
    task, = _tasks(live)
    original, = data["attachments"]
    assert data["result_files"] == {"project_id": data["project"]["id"], "groups": [], "truncated": False, "separate": [{
        "attachment_id": original["id"], "created_at": original["created_at"], "role": "unknown",
        "work_key": task["work_item"]["key"], "source_revision": task["event_revision"]}]}
