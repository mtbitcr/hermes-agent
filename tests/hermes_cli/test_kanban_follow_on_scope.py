"""A follow-on card starts with exactly the files its source card was allowed, or read-only when nothing proves them.

A returned review on the card itself makes a rework item; a returned review of the pull request, a failed check and a
moved main make a follow-on card through ``_continuation``. Real boards and git; no network."""

from __future__ import annotations

import contextlib
import json
import sqlite3
import threading
import types

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_decompose
from hermes_cli.kanban_added_test_file import OWNED_PATH_ADDED_EVENT_KIND as KIND
from hermes_cli.kanban_owned_file_grant import granted_files
from hermes_cli.kanban_owned_path_addition import add_owned_paths
from tests.hermes_cli.test_kanban_delivery import _git, board  # noqa: F401  (board is a fixture)
from tests.hermes_cli.test_kanban_delivery_auto_merge import armed  # noqa: F401  (armed is a fixture)
from tests.hermes_cli.test_kanban_delivery_exact_base_arm import exact  # noqa: F401  (exact is a fixture)
from tests.hermes_cli.test_kanban_delivery_publish_step import _tick
from tests.hermes_cli.test_kanban_delivery_red_check import red  # noqa: F401  (red is a fixture)
from tests.hermes_cli.test_kanban_delivery_review_cards import _raw, world  # noqa: F401  (world is a fixture)
from tests.hermes_cli.test_kanban_follow_on_added_files import ADDED, ADDED_TWO, _follow, _go, _grant, _scene
from tests.hermes_cli.test_kanban_owned_file_grant import _deny_read

FOLDER, ONE, TWO = "src/impl", "tests/test_added_one.py", "tests/test_added_two.py"
ALLOWED = [FOLDER, ONE, TWO]
UNPROVEN = ["follow_on_scope_unproven"]
NO_LIST = pytest.mark.parametrize("stored", [None, "not a list"], ids=["missing", "unreadable"])
UNREADABLE = {
    "empty-text": "", "null": "null", "zero": "0", "negative": "-1", "an-object": "{}", "cut": '["src/impl"',
    "a-number-in-it": '["src/impl", 1]', "an-empty-name": '[""]', "a-way-out": '["../x"]', "a-pattern": '["src/*"]',
    "an-escaped-nul": '["src/a\\u0000b"]', "a-raw-nul": '["src/a\x00b"]', "a-nul-after-it": '["src/impl"]\x00',
    "cut-in-a-multibyte-name": '["src/größ', "a-blob": b'["src/impl"]',
}
# Records that do not name the card ID, however close they come to it.
NAMES_NO_CARD = {
    "missing": None, "empty-text": "", "null": "null", "zero": "0", "negative": "-1", "a-list": '["ID"]', "text": '"ID"',
    "an-empty-object": "{}", "cut": '{"followup_task_id": "ID"', "another-key": '{"rework": "ID"}',
    "a-number": '{"followup_task_id": -1}', "an-empty-id": '{"followup_task_id": ""}',
    "a-list-of-ids": '{"followup_task_id": ["ID"]}', "a-multibyte-id": '{"followup_task_id": "IDß"}',
    "an-escaped-nul": '{"followup_task_id": "ID\\u0000"}', "a-raw-nul": '{"followup_task_id": "ID\x00"}',
    "a-damaged-blob": b"\xff\x00",
}


@pytest.fixture
def card(tmp_path, monkeypatch):
    """A card with two owner-added files, handed over for review and claimed by its reviewer."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    kb._INITIALIZED_PATHS.clear()
    kb.init_db()
    repo, work = tmp_path / "repo", tmp_path / "repo" / ".worktrees" / "work"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "t")
    _git(repo, "config", "user.email", "t@localhost")
    _git(repo, "commit", "--allow-empty", "-m", "base")
    _git(repo, "worktree", "add", "-b", "work", str(work))
    with kb.connect_closing() as conn:
        tid = kb.create_task(conn, title="Ship it", assignee="worker", workspace_kind="worktree",
                             workspace_path=str(work), branch_name="work", owned_paths=[FOLDER])
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status = 'blocked', base_commit = ? WHERE id = ?",
                         (_git(repo, "rev-parse", "HEAD"), tid))
            assert add_owned_paths(conn, tid, [ONE, TWO], blobs=["b" * 40, "c" * 40], stop_ref="stop",
                                   actor="owner", added_at="2026-12-23T00:00:00Z")
            conn.execute("UPDATE tasks SET status = 'ready' WHERE id = ?", (tid,))
        run = kb.claim_task(conn, tid).current_run_id
        (work / FOLDER).mkdir(parents=True)
        (work / FOLDER / "feature.py").write_text("ok = True\n")
        _git(work, "add", ".")
        _git(work, "commit", "-m", "work")
        assert kb.request_review(conn, tid, summary="ready", reviewer="reviewer", expected_run_id=run) is True
        assert kb.get_task(conn, tid).owned_paths == []  # the review itself is read-only
        kb.claim_review_task(conn, tid)
        yield types.SimpleNamespace(conn=conn, tid=tid)


def _return(card) -> str:
    run = kb.get_task(card.conn, card.tid).current_run_id
    assert kb.request_changes(card.conn, card.tid, reason="fix it", expected_run_id=run) == (True, "worker")
    [payload] = card.conn.execute("SELECT payload FROM task_events WHERE task_id = ? "
                                  "AND kind = 'review_followup_recorded'", (card.tid,)).fetchall()
    return json.loads(payload[0])["followup_task_id"]


def _added(conn, tid):
    return [row[0] for row in conn.execute("SELECT payload FROM task_events WHERE task_id = ? AND kind = ? ORDER BY id",
                                           (tid, KIND)).fetchall()]


def _make_ready(conn, tid):
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET status = 'done' WHERE id IN (SELECT parent_id FROM task_links WHERE child_id = ?)",
                     (tid,))
        conn.execute("UPDATE tasks SET status = 'ready' WHERE id = ?", (tid,))


def _start(conn, tid):
    """The card made ready with its parents finished, then claimed as the dispatcher claims it."""
    _make_ready(conn, tid)
    return kb.claim_task(conn, tid)


def _ready_item(card, stored=None) -> str:
    """A rework item that is ready to start with the stored list ``stored``: none, as an earlier version made it."""
    item = _return(card)
    _make_ready(card.conn, item)
    with kb.write_txn(card.conn):
        card.conn.execute("UPDATE tasks SET owned_paths = ?, integrates_parent_heads = 1 WHERE id = ?", (stored, item))
    return item


def _held(conn, tid):
    """All that the board stores of one card: its row, its events and its runs."""
    return [[tuple(row) for row in conn.execute(f"SELECT * FROM {table} WHERE {key} = ? ORDER BY id", (tid,))]
            for table, key in (("tasks", "id"), ("task_events", "task_id"), ("task_runs", "task_id"))]


def _read_only_reasons(conn, tid):
    return [json.loads(row[0]).get("reason") for row in conn.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'read_only_scope_enforced'", (tid,)).fetchall()]


# ---------------------------------------------------------------------------
# A returned review: the card and its rework item
# ---------------------------------------------------------------------------


def test_a_returned_review_gives_the_card_its_files_and_records_back_and_a_read_only_rework_item(card):
    records = _added(card.conn, card.tid)
    item = _return(card)
    assert kb.get_task(card.conn, card.tid).owned_paths == ALLOWED
    assert granted_files(card.conn, card.tid) == {ONE, TWO}
    assert _added(card.conn, card.tid) == records and len(records) == 2
    assert kb.claim_task(card.conn, card.tid).owned_paths == ALLOWED
    assert (kb.get_task(card.conn, item).status, kb.get_task(card.conn, item).owned_paths) == ("triage", [])


def test_a_returned_card_whose_file_list_was_not_recorded_stays_read_only(card):
    with kb.write_txn(card.conn):
        card.conn.execute("UPDATE task_events SET payload = json_remove(payload, '$.implementer_owned_paths') "
                          "WHERE task_id = ? AND kind = 'review_requested'", (card.tid,))
    _return(card)
    assert kb.claim_task(card.conn, card.tid).owned_paths == []


def test_a_rework_item_that_a_person_starts_is_read_only(card):
    item = _return(card)
    assert kb.specify_triage_task(card.conn, item, body="Do the rework.", author="owner") is True
    run = _start(card.conn, item)
    assert run.owned_paths == []
    assert kb.run_requires_read_only_workspace(card.conn, item, run.current_run_id, owned_paths=run.owned_paths)
    assert _read_only_reasons(card.conn, item) == []


def test_a_rework_item_of_an_earlier_version_starts_read_only(card):
    item = _return(card)
    with kb.write_txn(card.conn):
        card.conn.execute("UPDATE tasks SET owned_paths = NULL WHERE id = ?", (item,))
    assert kb.specify_triage_task(card.conn, item, body="Do the rework.", author="owner") is True
    run = _start(card.conn, item)
    assert run.owned_paths == []
    assert kb.run_requires_read_only_workspace(card.conn, item, run.current_run_id, owned_paths=run.owned_paths)
    assert _read_only_reasons(card.conn, item) == UNPROVEN


# ---------------------------------------------------------------------------
# The automatic splitting
# ---------------------------------------------------------------------------


@pytest.fixture
def no_model(monkeypatch):
    monkeypatch.setattr(kanban_decompose, "_call_aux", lambda *_a, **_k: pytest.fail("the model was asked"))


def test_the_decomposer_never_splits_or_starts_a_rework_item(card, no_model):
    assert kanban_decompose.list_triage_ids() == []
    item = _return(card)
    assert kanban_decompose.list_triage_ids() == []
    with kb.write_txn(card.conn):  # an item an earlier version made, with no list
        card.conn.execute("UPDATE tasks SET owned_paths = NULL WHERE id = ?", (item,))
    other = kb.create_task(card.conn, title="An idea", triage=True)
    before = card.conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0]

    outcome = kanban_decompose.decompose_task(item, author="auto-decomposer")

    assert (outcome.ok, outcome.reason) == (False, "a rework item waits for a person and is never split")
    assert kanban_decompose.list_triage_ids() == [other]
    assert kb.get_task(card.conn, item).status == "triage"
    assert card.conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == before


def test_the_decomposer_does_nothing_when_the_record_of_a_rework_item_cannot_be_read(card, no_model, monkeypatch):
    item = _return(card)
    before, connect = _held(card.conn, item), kb.connect_closing

    @contextlib.contextmanager
    def damaged(*args, **kwargs):
        with connect(*args, **kwargs) as conn:
            _deny_read(conn, "task_events", "payload")
            yield conn

    monkeypatch.setattr(kb, "connect_closing", damaged)
    with pytest.raises(sqlite3.Error):
        kanban_decompose.decompose_task(item)
    with pytest.raises(sqlite3.Error):
        kanban_decompose.list_triage_ids()
    assert _held(card.conn, item) == before


# ---------------------------------------------------------------------------
# The follow-on card of a delivery
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["review_return", "red_check", "update_card", "update_returned"])
def test_a_delivery_follow_on_card_starts_with_its_sources_files(request, kind):
    scene = _scene(request, kind, lambda db, tid: _grant(db, tid, ADDED, ADDED_TWO))
    item = _go(scene)["id"]
    with kb.connect_closing(db_path=scene.db) as conn:
        assert _start(conn, item).owned_paths == kb.get_task(conn, scene.tid).owned_paths == [FOLDER, ADDED, ADDED_TWO]
        assert granted_files(conn, item) == {ADDED, ADDED_TWO}
        assert _read_only_reasons(conn, item) == []


@pytest.mark.parametrize("kind", ["review_return", "red_check", "update_returned"])
@NO_LIST
def test_a_delivery_follow_on_card_whose_source_has_no_readable_list_starts_read_only(request, kind, stored):
    scene = _scene(request, kind, lambda db, tid: _raw(db, "UPDATE tasks SET owned_paths = ? WHERE id = ?", stored, tid))
    item = _go(scene)["id"]
    with kb.connect_closing(db_path=scene.db) as conn:
        run = _start(conn, item)
        assert run.owned_paths == []
        assert _read_only_reasons(conn, item) == UNPROVEN
        assert kb.run_requires_read_only_workspace(conn, item, run.current_run_id, owned_paths=run.owned_paths)


@NO_LIST
def test_a_moved_main_gives_a_source_with_no_readable_list_no_update_card_and_its_return_starts_read_only(
        request, stored):
    """An update card needs every changed file inside its source's list, so without a list the work goes back."""
    scene = _scene(request, "update_card",
                   lambda db, tid: _raw(db, "UPDATE tasks SET owned_paths = ? WHERE id = ?", stored, tid))
    _tick(kb)
    follow = _follow(scene.db, scene.tid)
    assert follow["branch_name"].startswith("delivery-return/")
    with kb.connect_closing(db_path=scene.db) as conn:
        assert _start(conn, follow["id"]).owned_paths == []
        assert _read_only_reasons(conn, follow["id"]) == UNPROVEN


@NO_LIST
def test_an_update_card_whose_own_list_was_lost_starts_read_only(request, stored):
    scene = _scene(request, "update_card")
    item = _go(scene)["id"]
    _raw(scene.db, "UPDATE tasks SET owned_paths = ? WHERE id = ?", stored, item)
    with kb.connect_closing(db_path=scene.db) as conn:
        assert _start(conn, item).owned_paths == []
        assert _read_only_reasons(conn, item) == UNPROVEN


# ---------------------------------------------------------------------------
# The start of a card
# ---------------------------------------------------------------------------


def test_a_card_that_is_no_follow_on_card_keeps_its_missing_list(card):
    plain = kb.create_task(card.conn, title="Plain", assignee="worker")
    assert kb.claim_task(card.conn, plain).owned_paths is None
    assert _read_only_reasons(card.conn, plain) == []


@pytest.mark.parametrize("name", ["missing", *UNREADABLE])
def test_a_follow_on_card_whose_stored_list_cannot_be_read_starts_read_only(card, name):
    item = _ready_item(card, UNREADABLE.get(name))
    run = kb.claim_task(card.conn, item)
    assert (run.owned_paths, run.integrates_parent_heads) == ([], False)
    assert _read_only_reasons(card.conn, item) == UNPROVEN


@pytest.mark.parametrize("allowed", [[], [FOLDER], ["src/größe/日本.py"]], ids=["empty", "a-folder", "multibyte"])
def test_a_follow_on_card_whose_stored_list_can_be_read_starts_with_it(card, allowed):
    item = _ready_item(card, json.dumps(allowed, ensure_ascii=False))
    run = kb.claim_task(card.conn, item)
    assert (run.owned_paths, run.integrates_parent_heads) == (allowed, True)
    assert _read_only_reasons(card.conn, item) == []


def test_the_dispatcher_hands_its_worker_a_follow_on_card_with_no_list_as_read_only(card, all_assignees_spawnable):
    item, given = _ready_item(card), []
    kb.dispatch_once(card.conn, spawn_fn=lambda task, *_a, **_k: given.append((task.id, task.owned_paths)))
    assert given == [(item, [])]
    assert _read_only_reasons(card.conn, item) == UNPROVEN


def test_a_follow_on_card_of_a_read_only_role_gets_one_event_for_one_start(card):
    item = _ready_item(card)
    with kb.write_txn(card.conn):
        card.conn.execute("UPDATE tasks SET assignee = 'raphael-verifier' WHERE id = ?", (item,))
    assert kb.claim_task(card.conn, item).owned_paths == []
    assert _read_only_reasons(card.conn, item) == [None]  # the event of the role, which gives no reason


@pytest.mark.parametrize("change", [*(f"status = '{name}'" for name in sorted(kb.VALID_STATUSES - {"ready"})),
                                    "task_kind = 'control'"])
def test_a_follow_on_card_that_cannot_start_is_never_touched(card, change):
    from hermes_cli.kanban_follow_on_scope import bound_unproven_start

    item = _ready_item(card)
    with kb.write_txn(card.conn):
        card.conn.execute(f"UPDATE tasks SET {change} WHERE id = ?", (item,))
    before = _held(card.conn, item)
    assert kb.claim_task(card.conn, item) is None
    with kb.write_txn(card.conn):
        bound_unproven_start(card.conn, item)
    assert _held(card.conn, item) == before


def test_two_starts_at_once_give_one_read_only_run_and_one_event(card):
    item, runs, barrier = _ready_item(card), [], threading.Barrier(2, timeout=30)

    def start():
        with kb.connect_closing() as conn:
            barrier.wait()
            runs.append(kb.claim_task(conn, item))

    threads = [threading.Thread(target=start) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    assert len(runs) == 2 and [run.owned_paths for run in runs if run is not None] == [[]]
    assert _read_only_reasons(card.conn, item) == UNPROVEN


def test_a_start_whose_proof_cannot_be_read_does_not_happen(card):
    item = _ready_item(card)
    before = _held(card.conn, item)
    _deny_read(card.conn, "task_events", "payload")
    with pytest.raises(sqlite3.Error):
        kb.claim_task(card.conn, item)
    card.conn.set_authorizer(None)
    assert _held(card.conn, item) == before


@pytest.mark.parametrize("fault", ["BEFORE UPDATE OF owned_paths ON tasks",
                                   "BEFORE INSERT ON task_events WHEN NEW.kind = 'read_only_scope_enforced'"])
def test_a_start_whose_read_only_mark_cannot_be_written_does_not_happen(card, fault):
    item = _ready_item(card)
    before = _held(card.conn, item)
    card.conn.execute(f"CREATE TRIGGER disk_fault {fault} BEGIN SELECT RAISE(ABORT, 'disk fault'); END")
    with pytest.raises(sqlite3.Error, match="disk fault"):
        kb.claim_task(card.conn, item)
    assert _held(card.conn, item) == before
    card.conn.execute("DROP TRIGGER disk_fault")
    assert kb.claim_task(card.conn, item).owned_paths == []
    assert _read_only_reasons(card.conn, item) == UNPROVEN


def test_a_start_that_is_not_admitted_leaves_the_card_as_it_was(card):
    item = _ready_item(card)
    before = _held(card.conn, item)
    assert kb.claim_task(card.conn, item, admit=lambda *_a: False) is None
    assert _held(card.conn, item) == before
    assert kb.claim_task(card.conn, item, admit=lambda *_a: True).owned_paths == []
    assert _read_only_reasons(card.conn, item) == UNPROVEN


# ---------------------------------------------------------------------------
# The record that names a follow-on card
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(NAMES_NO_CARD))
def test_a_record_that_names_no_card_changes_no_start(card, name):
    plain, payload = kb.create_task(card.conn, title="Plain", assignee="worker"), NAMES_NO_CARD[name]
    with kb.write_txn(card.conn):
        card.conn.execute(
            "INSERT INTO task_events (task_id, kind, payload, created_at) VALUES (?, 'review_followup_recorded', ?, 1)",
            (card.tid, payload.replace("ID", plain) if isinstance(payload, str) else payload))
    assert kb.claim_task(card.conn, plain).owned_paths is None
    assert _read_only_reasons(card.conn, plain) == []


@pytest.mark.parametrize("escaped", [True, False], ids=["escaped", "utf-8"])
def test_a_record_with_multibyte_and_nul_text_beside_the_id_names_its_card(card, escaped):
    item = _ready_item(card)
    payload = json.dumps({"identity": "größe 日本 \x00", "followup_task_id": item}, ensure_ascii=escaped)
    with kb.write_txn(card.conn):
        card.conn.execute("UPDATE task_events SET payload = ? WHERE kind = 'review_followup_recorded'", (payload,))
    assert kb.claim_task(card.conn, item).owned_paths == []
    assert _read_only_reasons(card.conn, item) == UNPROVEN


@pytest.mark.parametrize("tid", [None, "", "0", "-1", "t_größe", "t_a\x00b"],
                         ids=["missing", "empty", "zero", "negative", "multibyte", "nul"])
def test_an_id_of_no_card_is_no_follow_on_card(card, tid):
    from hermes_cli.kanban_follow_on_scope import is_follow_on

    item = _return(card)
    assert (is_follow_on(card.conn, item), is_follow_on(card.conn, tid)) == (True, False)
