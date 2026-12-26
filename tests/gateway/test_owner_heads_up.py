"""One Telegram heads-up to the owner when a card starts waiting (gateway/owner_heads_up.py).

Each test builds a real temporary root Hermes home whose config.yaml names HOME_CHAT as the
Telegram home and turns the owner workspace on, one real owner Project through
``owner_workspace.bootstrap``, and real cards on its board through the real kernel calls. A fake
Telegram adapter keeps every message it is handed (one test runs the real Telegram adapter over a
stub bot instead, so nothing contacts Telegram); each tick runs through
``asyncio.run(owner_heads_up.tick(runner))``. The module is imported inside each test, so on a tree
without it each test fails on its own. Chat ids, names and texts are invented placeholders.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib
import json
import re
import shutil
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from gateway import owner_channel_pause
from gateway.config import Platform
from gateway.platforms.base import SendResult
from gateway.status import _release_file_lock, _try_acquire_file_lock
from hermes_cli import (
    kanban_db as kb, kanban_delivery_admission as admission, owner_design_choices as odc, owner_questions as oq,
    owner_workspace as ow, projects_db,
)

HOME_CHAT = "5550000000001"
PROJECT = "Garden journal"
TITLE = "Write the welcome text"
REASON = "Which colour should the buttons be?"
QUESTION = "Which home page should Raphael build?"
# The question of a stop that keeps no words of its own, with its two choices.
NEXT_STEP = (
    "Raphael cannot go on with this work in the way it was planned. What should it do?\n"
    "1. Find another way that needs nothing more from me.\n"
    "2. Leave out the part that does not work, and finish the rest."
)
SENTENCES = (
    "A calm layout with a large photo at the top.",
    "A bold layout with a big title and two buttons.",
)
ALTS = (
    "The home page with a wide photo above a short welcome.",
    "The home page with a large title and two buttons below it.",
)
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 24


def _configure(home, *, enabled=True, chat_id=HOME_CHAT):
    """Write the root config.yaml: ``chat_id`` as the Telegram home (none when None) and the owner
    workspace switch."""
    telegram = {"home_channel": {"platform": "telegram", "chat_id": chat_id, "name": "Home"}}
    config = {
        "platforms": {"telegram": telegram if chat_id is not None else {}},
        "gateway": {"api_server": {"owner_workspace": {"enabled": enabled}}},
    }
    (home / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")


@pytest.fixture
def root(tmp_path, monkeypatch):
    """A real temporary root Hermes home served as the default profile."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    for key in (
        "HERMES_KANBAN_TASK", "HERMES_KANBAN_RUN_ID", "HERMES_KANBAN_DB",
        "HERMES_KANBAN_BOARD", "HERMES_KANBAN_ATTACHMENTS_ROOT", "HERMES_KANBAN_HOME",
    ):
        monkeypatch.delenv(key, raising=False)
    kb._INITIALIZED_PATHS.clear()
    _configure(home)
    return home


@pytest.fixture
def heads_up(root):
    return importlib.import_module("gateway.owner_heads_up")


@pytest.fixture
def owner(root):
    return ow.resolve_owner_context()


def _project(owner, name=PROJECT):
    """Commit one real owner Project."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ow, "_confirm", lambda *_args, **_kwargs: {"approved": True})
        made = ow.bootstrap(owner, idempotency_key=f"setup-{name[:40]}", name=name)
    assert made["ok"] is True
    return made


@pytest.fixture
def project(owner):
    return _project(owner)


class _Telegram:
    """A Telegram adapter that keeps every message it is handed and returns ``result``, or raises ``error``."""

    def __init__(self, result=None, error=None):
        self.sent = []
        self.result = SendResult(success=True) if result is None else result
        self.error = error

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        self.sent.append((str(chat_id), content))
        if self.error is not None:
            raise self.error
        return self.result


@pytest.fixture
def telegram():
    return _Telegram()


def _runner(adapter):
    return SimpleNamespace(adapters={Platform.TELEGRAM: adapter}, _active_profile_name=lambda: "default")


@pytest.fixture
def runner(telegram):
    return _runner(telegram)


def _tick(heads_up, runner):
    return asyncio.run(heads_up.tick(runner))


def _board(project):
    return contextlib.closing(kb.connect(board=project["board"]))


def _block(conn, task_id, *, reason=REASON, kind="needs_input"):
    claimed = kb.claim_task(conn, task_id)
    assert claimed is not None
    assert kb.block_task(conn, task_id, reason=reason, kind=kind, expected_run_id=claimed.current_run_id)


def _waiting(project, title=TITLE, *, reason=REASON, kind="needs_input"):
    """A card of ``project`` that was claimed and then stopped with ``kind``."""
    with _board(project) as conn:
        task_id = kb.create_task(conn, title=title, assignee="writer", project_id=project["project_id"])
        _block(conn, task_id, reason=reason, kind=kind)
    return task_id


def _designer(project, title="Design the home page"):
    """A designer card of ``project`` that offered two real pictures as options, so it waits for a choice."""
    board = project["board"]
    with _board(project) as conn:
        task_id = kb.create_task(conn, title=title, assignee="designer", project_id=project["project_id"])
        claimed = kb.claim_task(conn, task_id)
        assert claimed is not None
        ids = [
            str(kb.store_attachment_bytes(
                conn, task_id, f"option-{n}.png", PNG, content_type="image/png", uploaded_by="agent", board=board,
            ))
            for n in (1, 2)
        ]
        options = [
            {"n": n, "sentence": SENTENCES[n - 1], "pictures": [{"attachment_id": ids[n - 1], "alt": ALTS[n - 1]}]}
            for n in (1, 2)
        ]
        assert odc.declare_design_options(
            conn, task_id, QUESTION, options, board=board, expected_run_id=claimed.current_run_id,
        )
    return task_id


def _key(project, task_id):
    """The record key of the card's current wait: Project id, card id and its newest blocked event id."""
    with _board(project) as conn:
        (event_id,) = conn.execute(
            "SELECT MAX(id) FROM task_events WHERE task_id = ? AND kind = 'blocked'", (task_id,),
        ).fetchone()
    return f"{project['project_id']}:{task_id}:{event_id}"


def _record(root):
    return root / "owner_heads_up.json"


def _told(root):
    return json.loads(_record(root).read_text(encoding="utf-8"))["told"]


def _states(root):
    return {key: entry["state"] for key, entry in _told(root).items()}


def _questions(telegram):
    return [text.split("\n")[1] for _chat, text in telegram.sent]


# --- what is told ----------------------------------------------------------------------------------

def test_a_design_choice_sends_one_heads_up(root, heads_up, project, telegram, runner):
    task = _designer(project)

    assert _tick(heads_up, runner) == 1

    assert telegram.sent == [(HOME_CHAT, (
        f"Raphael needs you to choose a design in {PROJECT}.\n"
        f"{QUESTION}\n"
        "The options are waiting for you on Decisions in the app."
    ))]
    assert _states(root) == {_key(project, task): "sent"}


def test_a_question_sends_one_heads_up(root, heads_up, project, telegram, runner):
    task = _waiting(project)

    assert _tick(heads_up, runner) == 1

    assert telegram.sent == [(HOME_CHAT, (
        f"Raphael needs your answer in {PROJECT}.\n"
        f"{REASON}\n"
        "Please answer on Decisions in the app."
    ))]
    entry = _told(root)[_key(project, task)]
    assert entry["state"] == "sent"
    assert abs(entry["at"] - time.time()) < 60


def test_every_stop_that_only_the_owner_ends_sends_one_and_a_loose_card_sends_nothing(
    root, heads_up, project, telegram, runner,
):
    _waiting(project, "Connect the shop", reason="Raphael needs access to the shop account.", kind="capability")
    with _board(project) as conn:
        loose = kb.create_task(conn, title="A card of no Project", assignee="writer")
        _block(conn, loose)
        brief = kb.create_task(conn, title="Retry the upload", assignee="writer", project_id=project["project_id"])
        _block(conn, brief, reason="The network dropped for a moment.", kind="transient")
        gone = kb.create_task(conn, title="Send the invite", assignee="writer", project_id=project["project_id"])
        assert kb.claim_task(conn, gone) is not None
        kb._record_spawn_failure(conn, gone, "spawn failed: /srv/x", failure_limit=1)
        (gave_up,) = conn.execute(
            "SELECT MAX(id) FROM task_events WHERE task_id = ? AND kind = 'gave_up'", (gone,),
        ).fetchone()

    assert _tick(heads_up, runner) == 3

    assert sorted(_questions(telegram)) == sorted([
        "Raphael cannot go on with this work in the way it was planned. What should it do?",
        "This work stopped for a short-lived reason. Should Raphael continue it?",
        kb.GAVE_UP_OWNER_REASON,
    ])
    assert _states(root)[f"{project['project_id']}:{gone}:{gave_up}"] == "sent"
    assert _tick(heads_up, runner) == 0


def test_a_brief_stop_alone_is_told_once(root, heads_up, project, telegram, runner):
    task = _waiting(project, reason="The network dropped for a moment.", kind="transient")

    assert _tick(heads_up, runner) == 1
    assert _questions(telegram) == ["This work stopped for a short-lived reason. Should Raphael continue it?"]
    assert _states(root) == {_key(project, task): "sent"}

    assert _tick(heads_up, runner) == 0


def test_every_wait_found_at_the_first_start_gets_its_own_heads_up_once(root, heads_up, project, telegram, runner):
    reasons = ["Which colour should the buttons be?", "Which font should the title use?", "Is the logo final?"]
    for n, reason in enumerate(reasons):
        _waiting(project, f"Card {n}", reason=reason)
    assert not _record(root).exists()

    assert _tick(heads_up, runner) == 3
    assert sorted(_questions(telegram)) == sorted(reasons)

    assert _tick(importlib.reload(heads_up), runner) == 0
    assert len(telegram.sent) == 3


# --- the pause -------------------------------------------------------------------------------------

def test_nothing_while_paused_not_even_after_the_resume_and_a_new_wait_after_it_is_told(
    root, heads_up, project, telegram, runner,
):
    owner_channel_pause.pause()
    first = _waiting(project)

    assert _tick(heads_up, runner) == 0
    assert telegram.sent == []
    assert _states(root) == {_key(project, first): "paused"}

    owner_channel_pause.resume()
    assert _tick(heads_up, runner) == 0
    assert telegram.sent == []

    second = _waiting(project, "Write the about page", reason="Which photo goes on the about page?")
    assert _tick(heads_up, runner) == 1
    assert _questions(telegram) == ["Which photo goes on the about page?"]
    assert _states(root) == {_key(project, first): "paused", _key(project, second): "sent"}


def test_a_wait_that_started_inside_a_pause_window_is_never_told(root, heads_up, project, telegram, runner):
    owner_channel_pause.pause()
    task = _waiting(project)
    owner_channel_pause.resume()

    assert _tick(heads_up, runner) == 0
    assert _tick(heads_up, runner) == 0

    assert telegram.sent == []
    assert _states(root) == {_key(project, task): "paused"}


def test_every_wait_found_while_paused_is_recorded_paused_however_many(
    root, heads_up, project, telegram, runner, monkeypatch,
):
    class _Clock:
        """The kernel's own clock, an hour behind, so every wait starts before the pause."""

        def time(self):
            return time.time() - 3_600

        def __getattr__(self, name):
            return getattr(time, name)

    with monkeypatch.context() as patch:
        patch.setattr(kb, "time", _Clock())
        tasks = [_waiting(project, f"Card {n}") for n in range(12)]
    assert len(tasks) > heads_up.MAX_PER_TICK
    owner_channel_pause.pause()

    assert _tick(heads_up, runner) == 0
    assert _states(root) == {_key(project, task): "paused" for task in tasks}

    owner_channel_pause.resume()
    assert _tick(heads_up, runner) == 0
    assert telegram.sent == []


# --- no repeat -------------------------------------------------------------------------------------

def test_no_repeat_across_ticks_or_a_reload_of_the_module(root, heads_up, project, telegram, runner):
    _waiting(project)

    assert _tick(heads_up, runner) == 1
    assert _tick(heads_up, runner) == 0
    assert _tick(importlib.reload(heads_up), runner) == 0

    assert len(telegram.sent) == 1


def test_a_new_wait_after_an_answer_is_told_once_and_the_answered_one_is_dropped(
    root, heads_up, project, telegram, runner,
):
    task = _waiting(project)
    assert _tick(heads_up, runner) == 1
    answered = _key(project, task)

    with _board(project) as conn:
        assert kb.unblock_task(conn, task)
        _block(conn, task, reason="Which font should the title use?")
    assert _tick(heads_up, runner) == 1
    assert _tick(heads_up, runner) == 0

    assert _key(project, task) != answered
    assert _states(root) == {_key(project, task): "sent"}
    assert _questions(telegram) == [REASON, "Which font should the title use?"]


def test_a_new_wait_after_a_design_choice_is_told_once(root, heads_up, owner, project, telegram, runner):
    task = _designer(project)
    assert _tick(heads_up, runner) == 1

    with _board(project) as conn:
        assert odc.accept_choice(conn, task, 1, actor=owner.actor) == "released"
        _block(conn, task, reason="Which photo goes on the home page?")
    assert _tick(heads_up, runner) == 1
    assert _tick(heads_up, runner) == 0

    assert _questions(telegram) == [QUESTION, "Which photo goes on the home page?"]
    assert _states(root) == {_key(project, task): "sent"}


def test_a_wait_found_sending_counts_as_told(root, heads_up, project, telegram, runner):
    task = _waiting(project)
    key = _key(project, task)
    _record(root).write_text(json.dumps({"told": {key: {"state": "sending", "attempts": 0, "at": 1}}}), encoding="utf-8")

    assert _tick(heads_up, runner) == 0

    assert telegram.sent == []
    assert _states(root) == {key: "sending"}


def test_another_sender_holding_the_lock_stops_the_tick(root, heads_up, project, telegram, runner):
    _waiting(project)

    with open(root / "owner_heads_up.lock", "a+", encoding="utf-8") as other:
        assert _try_acquire_file_lock(other)
        try:
            assert _tick(heads_up, runner) == 0
        finally:
            _release_file_lock(other)
    assert telegram.sent == []
    assert not _record(root).exists()

    assert _tick(heads_up, runner) == 1


def test_at_most_ten_a_tick_oldest_first(root, heads_up, project, telegram, runner, monkeypatch):
    class _Clock:
        """The kernel's own clock, pinned so each wait starts at a chosen second."""

        now = int(time.time()) - 3_600

        def time(self):
            return float(self.now)

        def __getattr__(self, name):
            return getattr(time, name)

    clock = _Clock()
    monkeypatch.setattr(kb, "time", clock)
    start = clock.now
    reasons = [f"Which picture goes on page {n}?" for n in range(12)]
    for n, reason in enumerate(reasons):
        clock.now = start + 100 - n  # each later card started waiting one second earlier
        _waiting(project, f"Card {n}", reason=reason)

    assert _tick(heads_up, runner) == heads_up.MAX_PER_TICK == 10
    assert _questions(telegram) == reasons[::-1][:10]

    assert _tick(heads_up, runner) == 2
    assert _questions(telegram) == reasons[::-1]


def test_an_archived_project_is_not_told(root, heads_up, project, telegram, runner):
    _waiting(project)
    with projects_db.connect_closing() as conn:
        assert projects_db.archive_project(conn, project["project_id"])

    assert _tick(heads_up, runner) == 0

    assert telegram.sent == []


def test_a_board_gone_with_a_completed_removal_is_not_read_and_keeps_its_keys(
    root, heads_up, owner, project, telegram, runner, monkeypatch,
):
    task = _waiting(project)
    assert _tick(heads_up, runner) == 1
    key = _key(project, task)
    shutil.rmtree(kb.board_dir(project["board"]))
    monkeypatch.setattr(
        ow, "_completed_removal_state",
        lambda project_id: {"phase": "done"} if project_id == project["project_id"] else None,
    )
    other = _project(owner, "Recipe book")
    _waiting(other, reason="Which recipe comes first?")
    opened = []
    real = ow._open_read_only_sqlite

    def watched(path, *, label):
        opened.append(Path(path))
        return real(path, label=label)

    monkeypatch.setattr(ow, "_open_read_only_sqlite", watched)

    assert _tick(heads_up, runner) == 1

    assert [path for path in opened if path.name == "kanban.db"] == [kb.board_dir(other["board"]) / "kanban.db"]
    assert _questions(telegram) == [REASON, "Which recipe comes first?"]
    assert _states(root)[key] == "sent"


def test_a_board_that_fails_to_read_keeps_its_keys_and_the_other_boards_are_still_told(
    root, heads_up, owner, project, telegram, runner, monkeypatch,
):
    task = _waiting(project)
    assert _tick(heads_up, runner) == 1
    key = _key(project, task)
    with _board(project) as conn:
        assert kb.unblock_task(conn, task)
    other = _project(owner, "Recipe book")
    _waiting(other, reason="Which recipe comes first?")

    real = ow._open_read_only_sqlite

    def first_board_unreadable(path, *, label):
        if Path(path).parent == kb.board_dir(project["board"]):
            raise sqlite3.OperationalError("unable to open database file")
        return real(path, label=label)

    monkeypatch.setattr(ow, "_open_read_only_sqlite", first_board_unreadable)
    assert _tick(heads_up, runner) == 1
    assert _questions(telegram) == [REASON, "Which recipe comes first?"]
    assert _states(root)[key] == "sent"

    monkeypatch.setattr(ow, "_open_read_only_sqlite", real)
    assert _tick(heads_up, runner) == 0
    assert key not in _told(root)
    assert len(telegram.sent) == 2


def test_a_failed_event_read_skips_the_board_and_keeps_its_told_keys(
    root, heads_up, project, telegram, runner, monkeypatch,
):
    task = _waiting(project)
    assert _tick(heads_up, runner) == 1
    key = _key(project, task)
    real = ow._open_read_only_sqlite
    denied = []

    def event_payloads_denied(path, *, label):
        """The real board connection, with SQLite itself refusing every read of task_events.payload."""
        conn = real(path, label=label)
        if Path(path).name == "kanban.db":
            def authorize(action, table, column, database, trigger):
                if action == sqlite3.SQLITE_READ and (table, column) == ("task_events", "payload"):
                    denied.append((table, column))
                    return sqlite3.SQLITE_DENY
                return sqlite3.SQLITE_OK

            conn.set_authorizer(authorize)
        return conn

    with monkeypatch.context() as patch:
        patch.setattr(ow, "_open_read_only_sqlite", event_payloads_denied)
        assert _tick(heads_up, runner) == 0
    assert denied
    assert _states(root) == {key: "sent"}

    assert _tick(heads_up, runner) == 0
    assert len(telegram.sent) == 1
    assert _states(root) == {key: "sent"}


@pytest.mark.parametrize("fails_in", ["execute", "fetch"])
def test_a_failed_nested_wait_read_skips_the_board_rather_than_telling_a_design_wait_as_a_question(
    root, heads_up, project, telegram, runner, monkeypatch, fails_in,
):
    task = _designer(project)
    real = ow._open_read_only_sqlite
    wait_reads = []

    class _Rows:
        """The real cursor, except that its rows cannot be fetched."""

        def __init__(self, cursor):
            self.cursor = cursor

        def __getattr__(self, name):
            return getattr(self.cursor, name)

        def fetchall(self):
            raise sqlite3.OperationalError("disk I/O error")

    class _Board:
        """The real board connection, except that the second read of the wait projection, the one
        decision_design_options makes inside, fails in ``execute`` or while its rows are fetched."""

        def __init__(self, conn):
            self.conn = conn

        def __getattr__(self, name):
            return getattr(self.conn, name)

        def execute(self, sql, *args):
            if sql.startswith("SELECT task_id, id, kind, created_at, payload FROM task_events"):
                wait_reads.append(sql)
                if len(wait_reads) == 2:
                    if fails_in == "execute":
                        raise sqlite3.OperationalError("disk I/O error")
                    return _Rows(self.conn.execute(sql, *args))
            return self.conn.execute(sql, *args)

    def second_wait_read_fails(path, *, label):
        conn = real(path, label=label)
        return _Board(conn) if Path(path).name == "kanban.db" else conn

    with monkeypatch.context() as patch:
        patch.setattr(ow, "_open_read_only_sqlite", second_wait_read_fails)
        _tick(heads_up, runner)
    assert len(wait_reads) == 2
    assert telegram.sent == []
    assert not _record(root).exists()

    assert _tick(heads_up, runner) == 1
    assert telegram.sent == [(HOME_CHAT, (
        f"Raphael needs you to choose a design in {PROJECT}.\n"
        f"{QUESTION}\n"
        "The options are waiting for you on Decisions in the app."
    ))]
    assert _states(root) == {_key(project, task): "sent"}


def test_a_projects_list_that_fails_stops_the_tick(root, heads_up, project, telegram, runner, monkeypatch):
    _waiting(project)
    real = ow.list_committed_projects

    def failing(ctx):
        raise ow.OwnerWorkspaceError("projects_unavailable", "The Projects list cannot be read.")

    monkeypatch.setattr(ow, "list_committed_projects", failing)
    assert _tick(heads_up, runner) == 0
    assert telegram.sent == []
    assert not _record(root).exists()

    monkeypatch.setattr(ow, "list_committed_projects", real)
    assert _tick(heads_up, runner) == 1


# --- content safety --------------------------------------------------------------------------------

def test_the_heads_up_is_short_and_carries_no_internal_detail(root, heads_up, owner, telegram, runner):
    name = "Garden journal " + "g" * 145
    assert len(name) == 160
    project = _project(owner, name)
    reason = ("Please choose the colour of the buttons on the welcome page. " * 90)[:5000]
    task = _waiting(project, reason=reason)

    assert _tick(heads_up, runner) == 1

    [(_chat, text)] = telegram.sent
    first, *question, last = text.split("\n")
    assert len(text) < 4000
    assert first == f"Raphael needs your answer in {name}."
    assert "\n".join(question) == NEXT_STEP
    assert last == "Please answer on Decisions in the app."
    with _board(project) as conn:
        runs = [str(row[0]) for row in conn.execute("SELECT id FROM task_runs WHERE task_id = ?", (task,))]
    assert runs
    for detail in (task, project["project_id"], project["board"], str(root), "hermes", *[f"run {r}" for r in runs]):
        assert detail not in text
    # The numbers of the two choices are the only digits.
    assert not re.search(r"\d|/|\\|https?:|www\.", text.replace(NEXT_STEP, ""))


def test_an_overlong_question_is_replaced_and_keeps_the_name_and_decisions(
    root, heads_up, project, telegram, runner, monkeypatch,
):
    monkeypatch.setattr(ow, "owner_wait_texts", lambda conn, waits: dict.fromkeys(waits, "word " * 1000))
    _waiting(project)

    assert _tick(heads_up, runner) == 1

    [(_chat, text)] = telegram.sent
    first, question, last = text.split("\n")
    assert len(text) <= heads_up.MAX_MESSAGE == 4000
    assert first == f"Raphael needs your answer in {PROJECT}."
    assert question == "Please open the question in Decisions."
    assert last == "Please answer on Decisions in the app."


# --- send failures ---------------------------------------------------------------------------------

def test_a_send_that_raises_changes_no_card_and_is_never_tried_again(root, heads_up, owner, project):
    telegram = _Telegram(error=ConnectionError("Telegram is unreachable"))
    runner = _runner(telegram)
    task = _waiting(project)
    with _board(project) as conn:
        (events,) = conn.execute("SELECT COUNT(*) FROM task_events").fetchone()

    assert _tick(heads_up, runner) == 0
    assert _tick(heads_up, runner) == 0
    assert _tick(heads_up, runner) == 0

    assert len(telegram.sent) == 1
    assert _states(root) == {_key(project, task): "unknown"}
    with _board(project) as conn:
        assert conn.execute("SELECT status FROM tasks WHERE id = ?", (task,)).fetchone()[0] == "blocked"
        assert conn.execute("SELECT COUNT(*) FROM task_events").fetchone()[0] == events
    assert TITLE in [item["title"] for item in ow.list_owner_decisions(owner)["data"]]


def test_the_record_says_sending_before_the_message_goes_out(root, heads_up, project):
    seen = []

    class _Watching(_Telegram):
        async def send(self, chat_id, content, reply_to=None, metadata=None):
            seen.append(_states(root))
            return await super().send(chat_id, content, reply_to, metadata)

    task = _waiting(project)

    assert _tick(heads_up, _runner(_Watching())) == 1

    assert seen == [{_key(project, task): "sending"}]
    assert _states(root) == {_key(project, task): "sent"}


def test_a_refused_send_is_tried_at_most_three_times(root, heads_up, project):
    telegram = _Telegram(result=SendResult(success=False, error="Bad Request: chat not found", retryable=True))
    runner = _runner(telegram)
    task = _waiting(project)

    assert [_tick(heads_up, runner) for _ in range(5)] == [0] * 5

    assert len(telegram.sent) == 3
    entry = _told(root)[_key(project, task)]
    assert (entry["state"], entry["attempts"]) == ("failed", 3)


def test_a_refused_send_that_then_goes_through_is_sent(root, heads_up, project):
    telegram = _Telegram(result=SendResult(success=False, error="Too Many Requests", retryable=True))
    runner = _runner(telegram)
    task = _waiting(project)
    assert _tick(heads_up, runner) == 0

    telegram.result = SendResult(success=True)
    assert _tick(heads_up, runner) == 1
    assert _tick(heads_up, runner) == 0

    assert len(telegram.sent) == 2
    assert _states(root) == {_key(project, task): "sent"}


def test_a_refused_send_that_is_not_retryable_is_never_tried_again(root, heads_up, project):
    telegram = _Telegram(result=SendResult(success=False, error="Timed out", retryable=False, error_kind="unknown"))
    runner = _runner(telegram)
    task = _waiting(project)

    assert [_tick(heads_up, runner) for _ in range(3)] == [0] * 3

    assert len(telegram.sent) == 1
    assert _states(root) == {_key(project, task): "unknown"}


def test_a_telegram_timeout_that_may_have_arrived_is_never_sent_again(root, heads_up, project):
    from unittest.mock import AsyncMock, MagicMock

    from telegram.error import TimedOut

    from gateway.config import PlatformConfig
    from plugins.platforms.telegram.adapter import TelegramAdapter

    task = _waiting(project)
    accepted = []

    async def accepted_then_the_answer_is_lost(**kwargs):
        accepted.append(kwargs)
        if len(accepted) == 1:
            raise TimedOut("timed out")
        return SimpleNamespace(message_id=42)

    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="placeholder-token"))
    adapter._rich_send_disabled = True
    adapter._retrigger_typing = AsyncMock()
    adapter._bot = MagicMock(send_message=AsyncMock(side_effect=accepted_then_the_answer_is_lost))
    results = []
    real_send = adapter.send

    async def send(*args, **kwargs):
        results.append(await real_send(*args, **kwargs))
        return results[-1]

    adapter.send = send
    runner = _runner(adapter)

    ticks = [_tick(heads_up, runner) for _ in range(3)]

    assert len(accepted) == 1
    assert [(result.success, result.retryable) for result in results] == [(False, False)]
    assert _states(root) == {_key(project, task): "unknown"}
    assert ticks == [0, 0, 0]


# --- gates and the record --------------------------------------------------------------------------

_GATES = {
    "profile not default": lambda root, runner: setattr(runner, "_active_profile_name", lambda: "coder"),
    "owner workspace off": lambda root, runner: _configure(root, enabled=False),
    "owner workspace the string true": lambda root, runner: _configure(root, enabled="true"),
    "no home chat": lambda root, runner: _configure(root, chat_id=None),
    "blank home chat": lambda root, runner: _configure(root, chat_id="   "),
    "no Telegram adapter": lambda root, runner: runner.adapters.clear(),
}


@pytest.mark.parametrize("close_gate", list(_GATES.values()), ids=list(_GATES))
def test_a_closed_gate_sends_nothing_and_writes_no_record(root, heads_up, project, telegram, runner, close_gate):
    _waiting(project)
    close_gate(root, runner)

    assert _tick(heads_up, runner) == 0

    assert telegram.sent == []
    assert not _record(root).exists()


@pytest.mark.parametrize("content", [
    '{"told": ',
    "[]",
    '{"told": []}',
    '{"told": {"a:b:1": "sent"}}',
    '{"told": {"a:b:1": {"state": "told", "attempts": 0, "at": 1}}}',
])
def test_a_malformed_record_sends_nothing_and_is_left_as_it_is(root, heads_up, project, telegram, runner, content):
    _waiting(project)
    _record(root).write_text(content, encoding="utf-8")

    assert _tick(heads_up, runner) == 0

    assert telegram.sent == []
    assert _record(root).read_text(encoding="utf-8") == content


def test_a_record_that_cannot_be_read_sends_nothing(root, heads_up, project, telegram, runner):
    _waiting(project)
    _record(root).mkdir()

    assert _tick(heads_up, runner) == 0

    assert telegram.sent == []
    assert _record(root).is_dir()


def test_a_missing_record_is_a_normal_first_send(root, heads_up, project, telegram, runner):
    _waiting(project)
    assert not _record(root).exists()

    assert _tick(heads_up, runner) == 1
    assert len(telegram.sent) == 1


# --- the watcher -----------------------------------------------------------------------------------

def test_the_watcher_calls_tick_again_after_it_raises(heads_up, monkeypatch):
    from gateway.run_watchers import GatewaySessionWatchersMixin

    runner = SimpleNamespace(_running=True)
    calls = []

    async def tick(passed):
        calls.append(passed)
        if len(calls) == 1:
            raise RuntimeError("placeholder failure")
        passed._running = False
        return 0

    monkeypatch.setattr(heads_up, "tick", tick)

    asyncio.run(asyncio.wait_for(GatewaySessionWatchersMixin._owner_heads_up_watcher(runner, interval=0), 10))

    assert calls == [runner, runner]


def test_the_gateway_starts_the_watcher_supervised():
    from gateway.run import GatewayRunner

    runner = GatewayRunner.__new__(GatewayRunner)
    spawned = {}
    runner._spawn_supervised = lambda factory, name, **_kwargs: spawned.setdefault(name, factory)
    runner._failed_platforms = {}
    runner._spawn_reconnect_watcher = lambda: None
    runner._scale_to_zero_should_arm = lambda: False
    runner._log_scale_to_zero_not_armed_reason = lambda: None

    runner._start_spawn_background_watchers()

    assert spawned["owner_heads_up_watcher"] == runner._owner_heads_up_watcher


def test_a_stop_answered_during_an_earlier_send_is_skipped(heads_up, owner, project, telegram, runner, monkeypatch):
    from gateway.platforms.api_server_owner_answers import _answer

    _waiting(project)
    with _board(project) as conn:
        task = kb.create_task(conn, title="Send the invite", assignee="writer", project_id=project["project_id"])
        for _ in range(2):
            assert kb.claim_task(conn, task) is not None
            kb._record_spawn_failure(conn, task, "No run", failure_limit=2)
    item = next(i for i in ow.list_owner_decisions(owner, owner_answer=True)["data"] if i["title"] == "Send the invite")
    send = telegram.send
    outcomes = []

    async def answer_during_send(*args):
        if not outcomes:
            outcomes.append(_answer(owner, item["decision_ref"], item["question"]["stop_ref"], 1, None))
        return await send(*args)

    monkeypatch.setattr(telegram, "send", answer_during_send)
    sent = _tick(heads_up, runner)
    assert outcomes == ["resumed"]
    assert sent == 1
    assert _questions(telegram) == [REASON]
    assert _tick(heads_up, runner) == 0


@pytest.mark.parametrize("slow", [False, True])
def test_one_unreadable_stop_does_not_hold_the_next(heads_up, project, telegram, runner, monkeypatch, slow):
    _waiting(project)
    _waiting(project, "Another task", reason="Which photo?")
    read = ow._open_read_only_sqlite
    calls = 0

    def unreliable(path, *, label):
        nonlocal calls
        if label == "projects.db":
            calls += 1
            if calls == 2:
                if slow:
                    import time
                    time.sleep(2)
                else:
                    raise OSError("board unavailable")
        return read(path, label=label)

    monkeypatch.setattr(ow, "_open_read_only_sqlite", unreliable)
    assert _tick(heads_up, runner) == 1
    assert _questions(telegram) == ["Which photo?"]
    assert _tick(heads_up, runner) == 1
    assert _questions(telegram) == ["Which photo?", REASON]


# --- a stop the owner has answered, and a review the merge queue holds --------------------------------

FINDING = "The sign up form loses the last entry of a list."
FINDING_TITLE = "Check the sign up form"
FINDING_PARTS = {
    "limit": "a list of one entry cannot be saved.",
    "repair": "count the last entry and add one test.",
    "scope": "the list page changes too.",
}
KEEPS_BLOCKED = {"stop": 3, "scope": 4}  # the choices of that finding that keep its card blocked, by their number
FILE_TITLE = "Add the sign up check"
REVIEW_TITLE = "Review the invite"
SHORT_REASON = "The mailbox does not answer."


def _finding(project):
    """A card whose reviewer asked the owner about a finding, through the real declaration."""
    with _board(project) as conn:
        task_id = kb.create_task(conn, title=FINDING_TITLE, assignee="writer", project_id=project["project_id"])
        built = kb.claim_task(conn, task_id)
        assert built is not None
        assert kb.request_review(
            conn, task_id, summary="ready", reviewer="reviewer", expected_run_id=built.current_run_id,
        )
        review = kb.claim_review_task(conn, task_id)
        assert review is not None
        oq.declare_review_finding(
            conn, task_id, FINDING, dict(FINDING_PARTS), board=project["board"], expected_run_id=review.current_run_id,
        )
    return task_id


def _asks_for_a_file(project, stop):
    """A card that asked the owner to add a file to its scope.

    A test file is declared by the real call, with its read of git answered here. A declaration of files needs a card
    that came back from review in a real repository, so that stop is written the way the call writes it.
    """
    from hermes_cli import kanban_added_test_file

    question, blob, base = "May this work also add one check of the sign up form?", "ab" * 20, "c0ffee" + "0" * 34
    with _board(project) as conn:
        task_id = kb.create_task(
            conn, title=FILE_TITLE, assignee="writer", project_id=project["project_id"],
            owned_paths=["hermes_cli/sign_up_form.py"], workspace_kind="worktree", workspace_path="/work/tree",
        )
        claimed = kb.claim_task(conn, task_id)
        assert claimed is not None
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET base_commit = ?, workspace_path = '/work/tree' WHERE id = ?", (base, task_id))
        if stop == "test_file":
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(kanban_added_test_file, "_git_read_base_entry", lambda *_args, **_kwargs: ("100644", blob))
                oq.declare_owner_question(
                    conn, task_id, stop, question, None, None, path="tests/hermes_cli/test_sign_up_form.py",
                    board=project["board"], expected_run_id=claimed.current_run_id,
                )
        else:
            with kb.write_txn(conn):
                kb._append_event(conn, task_id, oq.DECLARED_EVENT, oq._declaration(
                    stop, question, None, None, base=base, paths=["hermes_cli/sign_up_list.py"], blobs=[blob],
                ))
                assert kb._block_task_within_txn(
                    conn, task_id, reason=question, kind="needs_input", expected_run_id=claimed.current_run_id,
                )
    return task_id


def _held_review(project, why="the slot is parked"):
    """A review card that no run has started, put on hold by the merge queue's own call."""
    row = {"id": "delivery-1", "pull_request_head": "c0ffee" + "0" * 34}
    with _board(project) as conn:
        source = kb.create_task(conn, title="Build the invite", assignee="writer", project_id=project["project_id"])
        task_id = kb.create_task(conn, title=REVIEW_TITLE, assignee="reviewer", project_id=project["project_id"])
        with kb.write_txn(conn):
            kb._append_event(conn, source, "delivery_review_cards_created", {
                "delivery_id": row["id"], "head": row["pull_request_head"], "cards": [task_id],
            })
    admission._hold_reviews({"board": project["board"]}, {**row, "source_task_id": source}, why)
    with _board(project) as conn:
        assert admission._on_hold(conn, task_id)
        assert kb.get_task(conn, task_id).block_kind == "transient"
    return task_id


def _reply(owner, title, choice, words=None):
    """Answer the question that Decisions shows for the card ``title``, through the real answer route."""
    from gateway.platforms.api_server_owner_answers import _answer

    item = next(i for i in ow.list_owner_decisions(owner, owner_answer=True)["data"] if i["title"] == title)
    return _answer(owner, item["decision_ref"], item["question"]["stop_ref"], choice, words)


def _still_listed(project, task_id):
    """The card is blocked and the kernel still lists its stop, so nothing but the answer can keep it quiet."""
    with _board(project) as conn:
        return kb.get_task(conn, task_id).status == "blocked" and task_id in kb.task_owner_waits(conn, [task_id])


@pytest.mark.parametrize("words", [None, "Да, так и сделаем 🛑"])
@pytest.mark.parametrize("choice", KEEPS_BLOCKED.values(), ids=KEEPS_BLOCKED)
def test_a_finding_answered_with_a_choice_that_keeps_it_blocked_sends_nothing(
    heads_up, owner, project, telegram, runner, choice, words,
):
    task = _finding(project)
    assert _reply(owner, FINDING_TITLE, choice, words) == "recorded"
    assert _still_listed(project, task)

    assert _tick(heads_up, runner) == 0
    assert _tick(heads_up, runner) == 0
    assert telegram.sent == []


@pytest.mark.parametrize("choice", KEEPS_BLOCKED.values(), ids=KEEPS_BLOCKED)
def test_a_finding_answered_during_an_earlier_send_with_a_choice_that_keeps_it_blocked_is_skipped(
    root, heads_up, owner, project, telegram, runner, monkeypatch, choice,
):
    earlier = _waiting(project)
    task = _finding(project)
    send = telegram.send
    outcomes = []

    async def answer_during_send(*args):
        if not outcomes:
            outcomes.append(_reply(owner, FINDING_TITLE, choice))
        return await send(*args)

    monkeypatch.setattr(telegram, "send", answer_during_send)
    assert _tick(heads_up, runner) == 1
    assert outcomes == ["recorded"]
    assert _still_listed(project, task)
    assert _tick(heads_up, runner) == 0
    assert _questions(telegram) == [REASON]
    assert _states(root) == {_key(project, earlier): "sent"}


def test_a_finding_without_an_answer_is_told_once(root, heads_up, project, telegram, runner):
    task = _finding(project)

    assert _tick(heads_up, runner) == 1
    assert _tick(heads_up, runner) == 0
    assert _questions(telegram) == [FINDING]
    assert _states(root) == {_key(project, task): "sent"}


def test_a_pause_for_a_new_route_approval_after_an_answer_is_told(root, heads_up, owner, project, telegram, runner):
    task = _waiting(project)
    asked = _key(project, task)
    with _board(project) as conn, kb.write_txn(conn):
        conn.execute("UPDATE tasks SET model_policy_lock = 'not-a-real-lock' WHERE id = ?", (task,))
    assert _reply(owner, TITLE, None, "Blue, please.") == "recorded"
    paused = _key(project, task)
    assert paused != asked

    assert _tick(heads_up, runner) == 1
    assert _tick(heads_up, runner) == 0
    assert _questions(telegram) == [ow.owner_stop_reason(kb._UNPINNABLE_BLOCK_REASON)]
    assert _states(root) == {paused: "sent"}


@pytest.mark.parametrize("stop", ["test_file", "files"])
def test_a_yes_to_a_file_that_the_check_refuses_sends_nothing(
    root, heads_up, owner, project, telegram, runner, stop,
):
    task = _asks_for_a_file(project, stop)
    # The check refuses the test file because this open card, with no scope of its own, holds every file. It refuses
    # the added files because their card did not come back from review.
    other = _waiting(project)
    assert _reply(owner, FILE_TITLE, 1) == "recorded"
    assert _still_listed(project, task)

    assert _tick(heads_up, runner) == 1
    assert _tick(heads_up, runner) == 0
    assert _questions(telegram) == [REASON]
    assert _states(root) == {_key(project, other): "sent"}


@pytest.mark.parametrize("why", ["the slot is parked", "", "очередь ждёт 🚦\x00 дальше"])
def test_a_review_the_merge_queue_holds_sends_nothing_beside_a_short_stop_that_is_told(
    root, heads_up, project, telegram, runner, why,
):
    _held_review(project, why)
    short = _waiting(project, reason=SHORT_REASON, kind="transient")

    assert _tick(heads_up, runner) == 1
    assert _tick(heads_up, runner) == 0
    assert _questions(telegram) == [oq.BRIEF_TEXT]
    assert _states(root) == {_key(project, short): "sent"}


@pytest.mark.parametrize("reason", [
    None, "", "почта не отвечает 📪\x00 совсем", f"It is no {admission._HELD}",
])
def test_a_short_stop_is_told_whatever_its_own_reason_says(root, heads_up, project, telegram, runner, reason):
    task = _waiting(project, reason=reason, kind="transient")

    assert _tick(heads_up, runner) == 1
    assert _questions(telegram) == [oq.BRIEF_TEXT]
    assert _states(root) == {_key(project, task): "sent"}


def test_a_review_the_queue_released_that_stops_briefly_for_its_own_reason_is_told(
    root, heads_up, project, telegram, runner,
):
    task = _held_review(project)
    assert _tick(heads_up, runner) == 0
    with _board(project) as conn:
        assert kb.unblock_task(conn, task)  # what the queue's release does
        # The kernel moves a second short stop in a row to triage, so another stop comes between the two.
        _block(conn, task, kind="capability")
        assert kb.unblock_task(conn, task)
        _block(conn, task, reason=SHORT_REASON, kind="transient")
        assert kb.get_task(conn, task).status == "blocked"

    assert _tick(heads_up, runner) == 1
    assert _questions(telegram) == [oq.BRIEF_TEXT]
    assert _states(root) == {_key(project, task): "sent"}


def test_a_failed_read_of_the_answers_skips_the_board_and_keeps_its_told_keys(
    root, heads_up, project, telegram, runner, monkeypatch,
):
    told = _waiting(project)
    assert _tick(heads_up, runner) == 1
    later = _waiting(project, "Another task", reason="Which photo?")
    real = ow._open_read_only_sqlite
    failed = []

    class _Board:
        """The real board connection, except that the read of the owner's answers fails."""

        def __init__(self, conn):
            self.conn = conn

        def __getattr__(self, name):
            return getattr(self.conn, name)

        def execute(self, sql, *args):
            if args and oq.ANSWERED_EVENT in args[0]:
                failed.append(sql)
                raise sqlite3.OperationalError("disk I/O error")
            return self.conn.execute(sql, *args)

    def answers_fail(path, *, label):
        conn = real(path, label=label)
        return _Board(conn) if Path(path).name == "kanban.db" else conn

    with monkeypatch.context() as patch:
        patch.setattr(ow, "_open_read_only_sqlite", answers_fail)
        assert _tick(heads_up, runner) == 0
    assert len(failed) == 1
    assert _questions(telegram) == [REASON]
    assert _states(root) == {_key(project, told): "sent"}

    assert _tick(heads_up, runner) == 1
    assert _questions(telegram) == [REASON, "Which photo?"]
    assert _states(root) == {_key(project, told): "sent", _key(project, later): "sent"}


def test_a_failed_second_read_of_the_answers_leaves_the_stop_for_the_next_round(
    heads_up, project, telegram, runner, monkeypatch,
):
    _waiting(project)
    real = sqlite3.connect
    failed = []

    class _Board(sqlite3.Connection):
        def execute(self, sql, *args):
            if args and oq.ANSWERED_EVENT in args[0]:
                failed.append(sql)
                raise sqlite3.OperationalError("disk I/O error")
            return super().execute(sql, *args)

    def second_look_fails(*args, **kwargs):
        # Only the look right before a message opens the board without waiting for a writer.
        return real(*args, **kwargs, **({"factory": _Board} if kwargs.get("timeout") == 0 else {}))

    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", second_look_fails)
        assert _tick(heads_up, runner) == 0
    assert len(failed) == 1
    assert telegram.sent == []

    assert _tick(heads_up, runner) == 1
    assert _questions(telegram) == [REASON]


def test_a_failed_read_of_a_hold_skips_the_board_and_the_next_round_works(
    heads_up, project, telegram, runner, monkeypatch,
):
    _held_review(project)
    _waiting(project)

    def unreadable(_conn, _task_id):
        raise sqlite3.OperationalError("disk I/O error")

    with monkeypatch.context() as patch:
        patch.setattr(admission, "_on_hold", unreadable)
        assert _tick(heads_up, runner) == 0
    assert telegram.sent == []

    assert _tick(heads_up, runner) == 1
    assert _questions(telegram) == [REASON]


@pytest.mark.parametrize("payload", [None, {}])
def test_an_answer_record_that_names_no_stop_skips_the_board(heads_up, project, telegram, runner, payload):
    task = _waiting(project)
    with _board(project) as conn, kb.write_txn(conn):
        kb._append_event(conn, task, oq.ANSWERED_EVENT, payload)

    assert _tick(heads_up, runner) == 0
    assert telegram.sent == []


def test_an_answer_that_could_not_be_saved_leaves_the_finding_to_tell(
    root, heads_up, owner, project, telegram, runner, monkeypatch,
):
    task = _finding(project)

    def full(*_args, **_kwargs):
        raise sqlite3.OperationalError("database or disk is full")

    with monkeypatch.context() as patch:
        patch.setattr(kb, "add_comment", full)  # the last write of the answer, after its record
        with pytest.raises(sqlite3.OperationalError):
            _reply(owner, FINDING_TITLE, KEEPS_BLOCKED["stop"])

    assert _tick(heads_up, runner) == 1
    assert _questions(telegram) == [FINDING]
    assert _states(root) == {_key(project, task): "sent"}


@pytest.mark.parametrize("entry", [
    {"state": "failed", "attempts": 1, "at": 1}, {"state": "sent", "attempts": 1, "at": 1},
])
def test_a_record_of_the_previous_version_sends_nothing_for_an_answered_stop_or_a_held_review(
    root, heads_up, owner, project, telegram, runner, entry,
):
    answered, held = _finding(project), _held_review(project)
    assert _reply(owner, FINDING_TITLE, KEEPS_BLOCKED["stop"]) == "recorded"
    keys = [_key(project, answered), _key(project, held)]
    _record(root).write_text(json.dumps({"told": {key: entry for key in keys}}), encoding="utf-8")

    assert _tick(heads_up, runner) == 0
    assert telegram.sent == []
    assert _told(root) == {}


def test_telegram_replaces_the_whole_worker_message(heads_up, project, telegram, runner):
    _waiting(project, "Check the cake", kind="capability", reason="The browser has no working folder.")
    _waiting(project, "Check the picture", kind="needs_input", reason="Which picture? " * 36)
    assert _tick(heads_up, runner) == 2
    assert telegram.sent == [
        (HOME_CHAT, f"Raphael needs your answer in {PROJECT}.\n{NEXT_STEP}\nPlease answer on Decisions in the app."),
    ] * 2


def test_telegram_replaces_a_project_name_that_is_too_long_with_its_mask(heads_up, project, telegram, runner):
    """A Project name has room for 160 characters. The mask of a key of two characters has three."""
    name = "Garden journal ".ljust(149, "l") + ' TOKEN="ab"'
    assert len(name) == 160
    with projects_db.connect_closing() as conn:
        assert projects_db.update_project(conn, project["project_id"], name=name)
    _waiting(project)
    assert _tick(heads_up, runner) == 1
    [(_chat, text)] = telegram.sent
    assert text.startswith("Raphael needs your answer in This project has a name Raphael cannot show here.")


def test_telegram_adds_no_choices_to_any_other_question(heads_up, project, telegram, runner):
    _finding(project)
    _asks_for_a_file(project, "test_file")
    _waiting(project, "Ask the mailbox", reason=SHORT_REASON, kind="transient")
    with _board(project) as conn:
        asking = kb.create_task(conn, title="Pick a colour", assignee="writer", project_id=project["project_id"])
        claimed = kb.claim_task(conn, asking)
        assert claimed is not None
        oq.declare_owner_question(
            conn, asking, "question", REASON,
            [{"n": 1, "sentence": "Use the green buttons."}, {"n": 2, "sentence": "Use the blue buttons."}], "optional",
            board=project["board"], expected_run_id=claimed.current_run_id,
        )
        gone = kb.create_task(conn, title="Send the invite", assignee="writer", project_id=project["project_id"])
        assert kb.claim_task(conn, gone) is not None
        kb._record_spawn_failure(conn, gone, "spawn failed: /srv/x", failure_limit=1)
    assert _tick(heads_up, runner) == 5
    assert sorted(telegram.sent) == sorted(
        (HOME_CHAT, f"Raphael needs your answer in {PROJECT}.\n{text}\nPlease answer on Decisions in the app.")
        for text in (
            FINDING, "May this work also add one check of the sign up form?", oq.BRIEF_TEXT, REASON,
            kb.GAVE_UP_OWNER_REASON,
        )
    )


def test_telegram_keeps_question_lines_and_replaces_masked_text(heads_up, project, telegram, runner):
    reason = "How big?\nWhich  color?"
    _waiting(project, "Choose a cake", reason=reason)
    _waiting(project, "Check the picture", reason="Can I use " + "glpat-" + "z" * 20 + " for this?")
    assert _tick(heads_up, runner) == 2
    assert set(telegram.sent) == {
        (HOME_CHAT, f"Raphael needs your answer in {PROJECT}.\n{text}\nPlease answer on Decisions in the app.")
        for text in (reason, NEXT_STEP)
    }


@pytest.mark.parametrize("fails_at", [1, 2, 3])
def test_a_failed_read_of_the_wait_texts_skips_the_board(
    root, heads_up, project, telegram, runner, monkeypatch, fails_at,
):
    # The kernel answers a failed third read as no waits. The finding would then pass for a plain stop.
    task = _finding(project)
    real_open, real_texts = ow._open_read_only_sqlite, ow.owner_wait_texts
    inside, reads = [], []

    class _Board:
        """The real board connection, except that one read of the wait texts fails."""

        def __init__(self, conn):
            self.conn = conn

        def __getattr__(self, name):
            return getattr(self.conn, name)

        def execute(self, sql, *args):
            if inside:
                reads.append(sql)
                if len(reads) == fails_at:
                    raise sqlite3.OperationalError("disk I/O error")
            return self.conn.execute(sql, *args)

    def opened(path, *, label):
        conn = real_open(path, label=label)
        return _Board(conn) if Path(path).name == "kanban.db" else conn

    def texts(conn, waits):
        inside.append(True)
        try:
            return real_texts(conn, waits)
        finally:
            inside.clear()

    with monkeypatch.context() as patch:
        patch.setattr(ow, "_open_read_only_sqlite", opened)
        patch.setattr(ow, "owner_wait_texts", texts)
        assert _tick(heads_up, runner) == 0
    assert len(reads) >= fails_at
    assert telegram.sent == []
    assert not _record(root).exists()

    assert _tick(heads_up, runner) == 1
    assert _questions(telegram) == [FINDING]
    assert _states(root) == {_key(project, task): "sent"}
