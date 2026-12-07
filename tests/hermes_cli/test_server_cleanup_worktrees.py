"""Tests for ``hermes_cli.server_cleanup_worktrees`` (facts file points 6 to 17).

Everything here runs against temporary git repositories and temporary Hermes
homes. Nothing touches a real host, a real home or the real platform checkout.
Card rows, events and runs are written with plain sqlite statements into stores
made by the kernel's board functions; the kernel's own completion path (which
cleans worktrees itself) is never called. The one kernel function that changes a
card is ``archive_task``: the tests of the status change "done to archived" call it
on cards that have no workspace, so it has no worktree to clean.
"""

from __future__ import annotations

import collections
import dataclasses
import errno
import fcntl
import hashlib
import json
import os
import shutil
import socket
import sqlite3
import stat
import subprocess
import sys
import threading
import time
import urllib.parse
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_delivery
from hermes_cli import server_cleanup_worktrees as scw

REPO_ROOT = Path(__file__).resolve().parents[2]
NOW = 1_800_000_000
DAY = 86_400
BOARDS = ("alpha", "beta", "gamma")
_WORKER_VARS = (
    "HERMES_KANBAN_DB",
    "HERMES_KANBAN_BOARD",
    "HERMES_KANBAN_TASK",
    "HERMES_KANBAN_WORKSPACE",
    "HERMES_KANBAN_WORKSPACES_ROOT",
    "HERMES_KANBAN_HOME",
)
_DEFAULT = object()


# --------------------------------------------------------------------------
# git and sqlite helpers (independent of the module under test)
# --------------------------------------------------------------------------


def git(cwd, *args, check=True):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    proc = subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if check and proc.returncode != 0:
        raise AssertionError(f"git {args} failed: {proc.stderr}")
    return proc.stdout


def make_repo(path: Path) -> None:
    path.mkdir(parents=True)
    git(path, "init", "-q", "-b", "main")
    (path / ".gitignore").write_text(".worktrees/\n*.log\n", encoding="utf-8")
    (path / "README.md").write_text("platform checkout\n", encoding="utf-8")
    (path / "src").mkdir()
    (path / "src" / "app.txt").write_text("app\n", encoding="utf-8")
    (path / "ünï-日本.txt").write_text("multibyte name\n", encoding="utf-8")
    os.symlink("src", path / "src-link")
    os.symlink("README.md", path / "readme-link")
    git(path, "add", "-A")
    git(path, "commit", "-q", "-m", "initial")


def tree_bytes(path) -> int:
    """Sum of the sizes of every non-directory entry, without following links."""
    total = 0
    stack = [str(path)]
    while stack:
        with os.scandir(stack.pop()) as entries:
            for entry in entries:
                if entry.is_dir(follow_symlinks=False):
                    stack.append(entry.path)
                else:
                    total += entry.stat(follow_symlinks=False).st_size
    return total


Call = collections.namedtuple("Call", "args cwd sub folder")


def parse_call(args, cwd) -> Call:
    toks = list(args)
    i, target = 1, None
    while i < len(toks) and toks[i] in ("--no-optional-locks", "-C"):
        if toks[i] == "-C":
            target = toks[i + 1]
            i += 2
        else:
            i += 1
    rest = toks[i:]
    sub = rest[0] if rest else ""
    folder = None
    if sub == "worktree" and len(rest) > 1:
        sub = "worktree " + rest[1]
        if rest[1] == "remove":
            folder = Path(rest[-1]).name
    elif sub in ("status", "ls-files") and target:
        folder = Path(target).name
    return Call(tuple(toks), cwd, sub, folder)


class GitRecorder:
    """Wraps the module's ``_git``: records every call, can hook and fail calls."""

    ALLOWED = {"status", "ls-files", "worktree list", "worktree remove"}
    FORBIDDEN = {"-f", "-ff", "-d", "-D", "--delete", "branch", "rm", "clean", "reset", "prune"}

    def __init__(self, original):
        self.original = original
        self.real = original
        self.calls: list[Call] = []
        self._hooks: list[dict] = []

    def __call__(self, args, cwd):
        call = parse_call(args, cwd)
        self.calls.append(call)
        self._fire("before", call)
        result = self.real(args, cwd)
        self._fire("after", call)
        return result

    def hook(self, when, sub, action, *, folder=None, nth=1):
        """Run ``action(call)`` at the ``nth`` matching call. ``sub`` is a git subcommand, or "tree read":
        the whole read of one folder's tree (status, ``ls-files`` and the read of the folder itself), fired
        when that read has ended. "after ls-files" is inside a tree read, before the folder read."""
        self._hooks.append(
            {"when": when, "sub": sub, "folder": folder, "nth": nth, "seen": 0, "done": False, "action": action}
        )

    def after_tree_read(self, checkout, name):
        self._fire("after", Call((), checkout, "tree read", name))

    def _fire(self, when, call):
        for hook in self._hooks:
            if hook["done"] or hook["when"] != when or hook["sub"] != call.sub:
                continue
            if hook["folder"] is not None and hook["folder"] != call.folder:
                continue
            hook["seen"] += 1
            if hook["seen"] == hook["nth"]:
                hook["done"] = True
                hook["action"](call)

    def fail(self, sub, *, folder=None, exc=None, proc=None):
        original = self.original

        def real(args, cwd):
            call = parse_call(args, cwd)
            if call.sub == sub and (folder is None or call.folder == folder):
                if exc is not None:
                    raise exc
                return proc
            return original(args, cwd)

        self.real = real

    def removals(self):
        return [c.folder for c in self.calls if c.sub == "worktree remove"]

    def subs(self):
        return [c.sub for c in self.calls]

    def assert_safe(self):
        for call in self.calls:
            assert call.args[0] == "git", call.args
            assert call.sub in self.ALLOWED, call.args
            for token in call.args[1:]:
                assert token not in self.FORBIDDEN and not token.startswith("--force"), call.args


class World:
    """A temporary Hermes root: board stores plus the platform checkout."""

    def __init__(self, root: Path):
        self.root = root
        self.checkout = root / "hermes-agent"
        self.worktrees = self.checkout / ".worktrees"

    def store(self, board: str) -> Path:
        if board == "default":
            return self.root / "kanban.db"
        return self.root / "kanban" / "boards" / board / "kanban.db"

    def sql(self, board, statement, params=()):
        con = sqlite3.connect(str(self.store(board)))
        try:
            with con:
                con.execute(statement, params)
        finally:
            con.close()

    def card(self, board, card_id, status="done", completed_at=_DEFAULT, events=(), open_run=False, ended_runs=0):
        if completed_at is _DEFAULT:
            completed_at = NOW - 3 * DAY if status in ("done", "archived") else None
        self.sql(
            board,
            "INSERT INTO tasks (id, title, status, created_at, completed_at) VALUES (?, ?, ?, ?, ?)",
            (card_id, "card " + card_id, status, 1, completed_at),
        )
        for kind in events:
            self.event(board, card_id, kind)
        for _ in range(ended_runs):
            self.run_row(board, card_id, NOW - DAY)
        if open_run:
            self.run_row(board, card_id, None)

    def event(self, board, card_id, kind):
        self.sql(
            board,
            "INSERT INTO task_events (task_id, kind, created_at) VALUES (?, ?, ?)",
            (card_id, kind, NOW - DAY),
        )

    def run_row(self, board, card_id, ended_at):
        self.sql(
            board,
            "INSERT INTO task_runs (task_id, status, started_at, ended_at) VALUES (?, ?, ?, ?)",
            (card_id, "running" if ended_at is None else "done", NOW - 2 * DAY, ended_at),
        )

    def set_status(self, board, card_id, status):
        self.sql(board, "UPDATE tasks SET status = ? WHERE id = ?", (status, card_id))

    def worktree(self, card_id) -> Path:
        path = self.worktrees / card_id
        git(self.checkout, "worktree", "add", "-q", "-b", "kanban/" + card_id, str(path))
        return path

    def finished(self, card_id, board="alpha", events=("delivery_merged",), **card_kw) -> Path:
        self.card(board, card_id, events=events, **card_kw)
        return self.worktree(card_id)

    def call(self, **kw):
        kw.setdefault("now", NOW)
        return scw.remove_finished_worktrees(self.checkout, **kw)

    def folder_names(self):
        if not self.worktrees.is_dir():
            return []
        return sorted(e.name for e in os.scandir(self.worktrees) if e.is_dir())

    def branches(self):
        return sorted(git(self.checkout, "branch", "--list", "--format=%(refname:short)").split())

    def listing(self):
        return git(self.checkout, "worktree", "list", "--porcelain")


def removed_names(result):
    return [x.folder for x in result.removed]


def kept_map(result):
    return {x.folder: x.reason for x in result.kept}


def refused_map(result):
    return {x.folder: x.reason for x in result.refused}


# --------------------------------------------------------------------------
# fixtures
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def template_root(tmp_path_factory):
    """One Hermes root (default + three boards + a git checkout), built once."""
    base = tmp_path_factory.mktemp("scw-template")
    root = base / "hermes-root"
    root.mkdir()
    (base / "home").mkdir()
    (base / "hermes-home").mkdir()
    with pytest.MonkeyPatch.context() as mp:
        for var in _WORKER_VARS:
            mp.delenv(var, raising=False)
        mp.setenv("HOME", str(base / "home"))
        mp.setenv("HERMES_HOME", str(base / "hermes-home"))
        mp.setenv("HERMES_KANBAN_HOME", str(root))
        kb.init_db()
        for slug in BOARDS:
            kb.create_board(slug)
    make_repo(root / "hermes-agent")
    return root


@pytest.fixture
def world(template_root, tmp_path, monkeypatch):
    root = tmp_path / "root"
    shutil.copytree(template_root, root, symlinks=True)
    for var in _WORKER_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(root))
    return World(root)


@pytest.fixture(autouse=True)
def _no_git_variables(monkeypatch):
    for name in [n for n in os.environ if n.startswith("GIT_")]:
        monkeypatch.delenv(name)


@pytest.fixture(autouse=True)
def rec(monkeypatch):
    recorder = GitRecorder(scw._git)
    monkeypatch.setattr(scw, "_git", recorder)
    read_tree = scw._unsaved_changes

    def tree_read(checkout, name):
        kept = read_tree(checkout, name)
        recorder.after_tree_read(checkout, name)
        return kept

    monkeypatch.setattr(scw, "_unsaved_changes", tree_read)
    yield recorder
    recorder.assert_safe()


# --------------------------------------------------------------------------
# point 6: one function, one result
# --------------------------------------------------------------------------


def test_point6_result_lists_removed_kept_and_refused_sorted_by_folder(world):
    world.finished("t_cccc3333", board="beta")
    world.finished("t_aaaa1111")
    world.finished("t_bbbb2222", board="default")
    world.card("alpha", "t_dddd4444", status="running")
    world.worktree("t_dddd4444")
    world.card("alpha", "t_eeee5555", events=["delivery_merged"])
    (world.worktrees / "t_eeee5555").mkdir()
    (world.worktrees / "notes").mkdir()
    sizes = {n: tree_bytes(world.worktrees / n) for n in ("t_aaaa1111", "t_bbbb2222", "t_cccc3333")}

    result = world.call()

    assert isinstance(result, scw.CleanupResult)
    assert result.refusal is None
    assert result.removed == tuple(scw.Removed(n, sizes[n]) for n in sorted(sizes))
    assert result.kept == (
        scw.Kept("notes", "name is not a card id"),
        scw.Kept("t_dddd4444", "not finished"),
    )
    assert result.refused == (scw.Refused("t_eeee5555", "not a linked worktree of the platform checkout"),)
    assert all(isinstance(g, tuple) for g in (result.removed, result.kept, result.refused))
    assert all(isinstance(r.freed_bytes, int) and r.freed_bytes > 0 for r in result.removed)
    assert world.folder_names() == ["notes", "t_dddd4444", "t_eeee5555"]


def test_point6_unknown_constant_is_the_word_unknown():
    assert scw.UNKNOWN == "unknown"


def test_point6_result_records_are_frozen():
    records = (
        scw.Removed("t_aaaa1111", 1),
        scw.Kept("t_aaaa1111", "r"),
        scw.Refused("t_aaaa1111", "r"),
        scw.CleanupResult((), (), (), None),
    )
    for record in records:
        with pytest.raises(dataclasses.FrozenInstanceError):
            record.folder = "other"


def test_point6_no_parameter_other_than_checkout_and_now(world):
    with pytest.raises(TypeError):
        scw.remove_finished_worktrees(world.checkout, NOW)
    with pytest.raises(TypeError):
        scw.remove_finished_worktrees(world.checkout, now=NOW, force=True)


def test_point6_checkout_default_is_the_platform_checkout_under_the_kanban_home(world):
    world.finished("t_aaaa1111")
    result = scw.remove_finished_worktrees(now=NOW)
    assert removed_names(result) == ["t_aaaa1111"]
    assert world.folder_names() == []


def test_point6_defaults_are_resolved_when_the_function_runs(world, template_root, tmp_path, monkeypatch):
    other_root = tmp_path / "second-root"
    shutil.copytree(template_root, other_root, symlinks=True)
    other = World(other_root)
    other.finished("t_bbbb2222")
    world.finished("t_aaaa1111")
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(other.root))

    result = scw.remove_finished_worktrees(now=NOW)

    assert removed_names(result) == ["t_bbbb2222"]
    assert other.folder_names() == []
    assert world.folder_names() == ["t_aaaa1111"]


def test_point6_a_relative_checkout_path_is_resolved_against_the_current_directory(world, monkeypatch):
    world.finished("t_aaaa1111")
    monkeypatch.chdir(world.root)

    result = scw.remove_finished_worktrees("hermes-agent", now=NOW)

    assert removed_names(result) == ["t_aaaa1111"]
    assert world.folder_names() == []


def test_point6_entries_decided_in_the_first_read_the_guarded_read_and_the_removal_are_sorted_together(world, rec):
    opened = world.finished("t_aaaa1111")
    world.finished("t_bbbb2222")
    gone = world.finished("t_cccc3333")
    world.card("alpha", "t_dddd4444", status="todo")
    world.worktree("t_dddd4444")
    world.card("alpha", "t_eeee5555", events=["delivery_merged"])
    (world.worktrees / "t_eeee5555").mkdir()
    size = tree_bytes(world.worktrees / "t_bbbb2222")
    rec.hook("after", "status", lambda call: world.run_row("alpha", "t_aaaa1111", None), folder="t_aaaa1111")
    # the first removal has started when t_cccc3333 disappears: the call goes on (point 13: per folder)
    rec.hook("before", "worktree remove", lambda call: vanish(world, gone), folder="t_bbbb2222")

    result = world.call()

    assert result.removed == (scw.Removed("t_bbbb2222", size),)
    assert result.kept == (scw.Kept("t_aaaa1111", "run open"), scw.Kept("t_dddd4444", "not finished"))
    not_linked = "not a linked worktree of the platform checkout"
    assert result.refused == (scw.Refused("t_cccc3333", not_linked), scw.Refused("t_eeee5555", not_linked))
    assert result.refusal is None
    assert opened.is_dir() and not gone.exists()


def test_point6_now_defaults_to_the_clock_at_call_time(world, monkeypatch):
    world.card("alpha", "t_aaaa1111", completed_at=10_000)
    world.worktree("t_aaaa1111")
    monkeypatch.setattr("time.time", lambda: 10_000 + 3_600)
    assert kept_map(scw.remove_finished_worktrees(world.checkout)) == {"t_aaaa1111": "not delivered"}
    monkeypatch.setattr("time.time", lambda: 10_000 + DAY + 1)
    assert removed_names(scw.remove_finished_worktrees(world.checkout)) == ["t_aaaa1111"]


def test_point6_now_of_zero_is_used_and_not_replaced_by_the_clock(world):
    world.card("alpha", "t_aaaa1111", completed_at=-100)
    world.worktree("t_aaaa1111")
    assert kept_map(world.call(now=0)) == {"t_aaaa1111": "not delivered"}


def test_point6_only_directory_entries_directly_inside_worktrees_are_folders(world):
    world.worktrees.mkdir()
    (world.worktrees / "plain.txt").write_text("x", encoding="utf-8")
    os.symlink("plain.txt", world.worktrees / "link-to-file")
    os.symlink("missing-target", world.worktrees / "t_dead0000")
    (world.worktrees / "nested" / "t_aaaa1111").mkdir(parents=True)
    os.symlink(world.root, world.worktrees / "link-to-dir")

    result = world.call()

    assert result.kept == (
        scw.Kept("link-to-dir", "name is not a card id"),
        scw.Kept("nested", "name is not a card id"),
    )
    assert result.removed == () and result.refused == ()


def test_point6_missing_worktrees_folder_gives_an_empty_result_and_creates_nothing(world, rec):
    assert not world.worktrees.exists()
    result = world.call()
    assert result == scw.CleanupResult((), (), (), None)
    assert not world.worktrees.exists()
    assert rec.calls == []


def test_point6_missing_checkout_gives_an_empty_result_and_creates_nothing(tmp_path):
    missing = tmp_path / "no-such-checkout"
    result = scw.remove_finished_worktrees(missing, now=NOW)
    assert result == scw.CleanupResult((), (), (), None)
    assert not missing.exists()


def test_point6_empty_worktrees_folder_gives_an_empty_result(world, rec):
    world.worktrees.mkdir()
    assert world.call() == scw.CleanupResult((), (), (), None)
    assert rec.calls == []


# --------------------------------------------------------------------------
# point 7a: the name is a card id, and the card is found on exactly one board
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    [
        "notes",
        "T_AAAA1111",
        "t_AAAA1111",
        "t_aaa",
        "t_zzzz1111",
        "t_aaaa1111-copy",
        "aaaa1111",
        "日本語",
        "t_aaaaé",
        "t_aaaa1111\n",
        " t_aaaa1111",
    ],
)
def test_point7a_name_that_is_not_a_card_id_is_kept(world, rec, name):
    world.card("alpha", name, events=["delivery_merged"])
    (world.worktrees / name).mkdir(parents=True)

    result = world.call()

    assert result.kept == (scw.Kept(name, "name is not a card id"),)
    assert result.removed == () and result.refused == ()
    assert (world.worktrees / name).is_dir()
    assert rec.removals() == []


def test_point7a_four_digit_card_id_of_an_older_version_is_a_card_id(world):
    world.finished("t_ab12")
    assert removed_names(world.call()) == ["t_ab12"]


def test_point7a_card_on_no_board_is_kept_as_unknown(world):
    world.worktree("t_aaaa1111")
    result = world.call()
    assert kept_map(result) == {"t_aaaa1111": "unknown card"}
    assert (world.worktrees / "t_aaaa1111").is_dir()


@pytest.mark.parametrize(("first", "second"), [("alpha", "beta"), ("default", "gamma"), ("beta", "default")])
def test_point7a_card_on_two_boards_is_kept_as_unknown(world, first, second):
    world.finished("t_aaaa1111", board=first)
    world.card(second, "t_aaaa1111", events=["delivery_merged"])
    result = world.call()
    assert kept_map(result) == {"t_aaaa1111": "unknown card"}
    assert result.removed == ()
    assert (world.worktrees / "t_aaaa1111").is_dir()


@pytest.mark.parametrize("board", ["default", "alpha", "beta", "gamma"])
def test_point7a_card_on_exactly_one_board_is_found(world, board):
    world.finished("t_aaaa1111", board=board)
    assert removed_names(world.call()) == ["t_aaaa1111"]


# --------------------------------------------------------------------------
# point 7b: archived, or done and delivered, or done and old without delivery
# --------------------------------------------------------------------------


@pytest.mark.parametrize("events", [(), ("delivery_closed_outside",)])
def test_point7b_archived_card_is_removed(world, events):
    world.finished("t_aaaa1111", status="archived", completed_at=None, events=events)
    result = world.call()
    assert removed_names(result) == ["t_aaaa1111"]
    assert not (world.worktrees / "t_aaaa1111").exists()


@pytest.mark.parametrize("kind", ["delivery_merged", "delivery_replaced"])
@pytest.mark.parametrize("completed_at", [NOW - 60, None])
def test_point7b_done_card_whose_last_delivery_event_is_merged_or_replaced_is_removed(world, kind, completed_at):
    world.finished("t_aaaa1111", events=[kind], completed_at=completed_at)
    assert removed_names(world.call()) == ["t_aaaa1111"]


@pytest.mark.parametrize(
    ("completed_at", "now", "is_removed"),
    [
        (NOW - DAY - 1, NOW, True),
        (NOW - DAY, NOW, False),
        (NOW - DAY + 1, NOW, False),
        (NOW - DAY - 0.5, NOW, True),
        (NOW - DAY + 0.5, NOW, False),
        (NOW + 60, NOW, False),
        (NOW + DAY + 1, NOW, False),
        (NOW + 30 * DAY, NOW, False),
        (None, NOW, False),
        ("yesterday", NOW, False),
        (0, DAY + 1, True),
        (0, DAY, False),
        (-1, DAY - 1, False),
        (-2, DAY - 1, True),
        (-100_000, -5, True),
    ],
)
def test_point7b_done_card_without_delivery_event_needs_more_than_24_hours(world, completed_at, now, is_removed):
    world.card("alpha", "t_aaaa1111", completed_at=completed_at)
    world.worktree("t_aaaa1111")

    result = world.call(now=now)

    if is_removed:
        assert removed_names(result) == ["t_aaaa1111"]
        assert not (world.worktrees / "t_aaaa1111").exists()
    else:
        assert kept_map(result) == {"t_aaaa1111": "not delivered"}
        assert (world.worktrees / "t_aaaa1111").is_dir()


def test_point7b_closed_outside_as_last_event_is_kept_even_when_old(world):
    world.finished("t_aaaa1111", events=["delivery_closed_outside"], completed_at=NOW - 30 * DAY)
    result = world.call()
    assert kept_map(result) == {"t_aaaa1111": "not delivered"}
    assert (world.worktrees / "t_aaaa1111").is_dir()


@pytest.mark.parametrize("first", ["delivery_merged", "delivery_replaced"])
def test_point7b_closed_outside_followed_by_merged_or_replaced_is_removed(world, first):
    world.finished("t_aaaa1111", events=["delivery_closed_outside", first])
    assert removed_names(world.call()) == ["t_aaaa1111"]


@pytest.mark.parametrize("first", ["delivery_merged", "delivery_replaced"])
@pytest.mark.parametrize(
    "later",
    ["delivery_closed_outside", "delivery_conflict", "delivery_ünï_日本", "delivery_merged\x00", "delivery_"],
)
def test_point7b_a_later_delivery_event_of_another_kind_keeps_the_card(world, first, later):
    world.finished("t_aaaa1111", events=[first, later])
    result = world.call()
    assert kept_map(result) == {"t_aaaa1111": "not delivered"}
    assert (world.worktrees / "t_aaaa1111").is_dir()


def test_point7b_event_kinds_are_compared_exactly(world):
    # A case-insensitive LIKE would read these look-alikes as delivery events.
    look_alikes = ["DELIVERY_CLOSED_OUTSIDE", "deliveryXclosed_outside", "Delivery_closed_outside", "delivery"]
    world.finished("t_aaaa1111", events=["delivery_merged", "completed", *look_alikes])
    world.finished("t_bbbb2222", events=look_alikes[:2], completed_at=NOW - 3 * DAY)
    world.finished("t_cccc3333", events=["delivery_merged", "DELIVERY_MERGED2"])
    world.finished("t_dddd4444", events=["DELIVERY_MERGED"], completed_at=NOW - 60)

    result = world.call()

    assert removed_names(result) == ["t_aaaa1111", "t_bbbb2222", "t_cccc3333"]
    assert kept_map(result) == {"t_dddd4444": "not delivered"}


def test_point7b_events_of_other_cards_do_not_count(world):
    world.finished("t_aaaa1111", events=["delivery_closed_outside"])
    world.finished("t_bbbb2222", events=(), completed_at=NOW - 3 * DAY)
    result = world.call()
    assert removed_names(result) == ["t_bbbb2222"]
    assert kept_map(result) == {"t_aaaa1111": "not delivered"}


# --------------------------------------------------------------------------
# point 7c: no open run
# --------------------------------------------------------------------------


@pytest.mark.parametrize("status", ["done", "archived"])
def test_point7c_card_with_an_open_run_is_kept(world, status):
    world.finished("t_aaaa1111", status=status, open_run=True)
    result = world.call()
    assert kept_map(result) == {"t_aaaa1111": "run open"}
    assert (world.worktrees / "t_aaaa1111").is_dir()


def test_point7c_one_open_run_among_ended_runs_keeps_the_card(world):
    world.finished("t_aaaa1111", ended_runs=2, open_run=True)
    assert kept_map(world.call()) == {"t_aaaa1111": "run open"}


def test_point7c_ended_runs_do_not_keep_the_card(world):
    world.finished("t_aaaa1111", ended_runs=3)
    assert removed_names(world.call()) == ["t_aaaa1111"]


def test_point7c_open_run_of_another_card_does_not_keep_this_card(world):
    world.finished("t_aaaa1111")
    world.finished("t_bbbb2222", open_run=True)
    result = world.call()
    assert removed_names(result) == ["t_aaaa1111"]
    assert kept_map(result) == {"t_bbbb2222": "run open"}


# --------------------------------------------------------------------------
# point 7d: a linked worktree of the platform checkout, not the checkout itself
# --------------------------------------------------------------------------


def test_point7d_plain_folder_that_is_no_worktree_is_refused(world, rec):
    world.card("alpha", "t_aaaa1111", events=["delivery_merged"])
    folder = world.worktrees / "t_aaaa1111"
    folder.mkdir(parents=True)
    (folder / "file.txt").write_text("x", encoding="utf-8")

    result = world.call()

    assert refused_map(result) == {"t_aaaa1111": "not a linked worktree of the platform checkout"}
    assert result.removed == () and result.kept == ()
    assert (folder / "file.txt").exists()
    assert rec.removals() == []


def test_point7d_symlink_to_a_linked_worktree_is_refused(world, rec):
    elsewhere = world.root / "elsewhere"
    elsewhere.mkdir()
    git(world.checkout, "worktree", "add", "-q", "-b", "elsewhere", str(elsewhere / "wt"))
    world.card("alpha", "t_aaaa1111", events=["delivery_merged"])
    world.worktrees.mkdir(exist_ok=True)
    os.symlink(elsewhere / "wt", world.worktrees / "t_aaaa1111")
    listing = world.listing()

    result = world.call()

    assert refused_map(result) == {"t_aaaa1111": "is a symbolic link"}
    assert result.removed == () and result.kept == ()
    assert (elsewhere / "wt").is_dir()
    assert (world.worktrees / "t_aaaa1111").is_symlink()
    assert world.listing() == listing
    assert rec.removals() == []


def test_point7d_symlink_to_the_checkout_is_refused_as_the_checkout_itself(world, rec):
    world.card("alpha", "t_aaaa1111", events=["delivery_merged"])
    world.worktrees.mkdir()
    os.symlink(world.checkout, world.worktrees / "t_aaaa1111")

    result = world.call()

    assert refused_map(result) == {"t_aaaa1111": "is the checkout itself"}
    assert result.removed == () and result.kept == ()
    assert (world.checkout / ".git").exists()
    assert rec.removals() == []


def test_point7d_worktree_of_another_repository_is_refused(world, rec):
    other = world.root / "other-repo"
    make_repo(other)
    world.card("alpha", "t_aaaa1111", events=["delivery_merged"])
    git(other, "worktree", "add", "-q", "-b", "kanban/t_aaaa1111", str(world.worktrees / "t_aaaa1111"))

    result = world.call()

    assert refused_map(result) == {"t_aaaa1111": "not a linked worktree of the platform checkout"}
    assert result.removed == () and result.kept == ()
    assert (world.worktrees / "t_aaaa1111").is_dir()
    assert "t_aaaa1111" in git(other, "worktree", "list")
    assert rec.removals() == []


@pytest.mark.parametrize("base", ["日本語-ünï", "with space", "quote'and\"double"])
def test_point7d_checkout_under_a_path_with_unusual_text_is_recognised(template_root, tmp_path, monkeypatch, base):
    root = tmp_path / base / "root"
    shutil.copytree(template_root, root, symlinks=True)
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(root))
    odd = World(root)
    odd.finished("t_aaaa1111")
    dirty = odd.finished("t_bbbb2222")
    (dirty / "日本.txt").write_text("x\n", encoding="utf-8")

    result = odd.call()

    assert removed_names(result) == ["t_aaaa1111"]
    assert kept_map(result) == {"t_bbbb2222": "unsaved changes"}


READ_FAILURES = {
    "exit": {"proc": subprocess.CompletedProcess([], 128, "", "fatal: boom\nsecond line")},
    "timeout": {"exc": subprocess.TimeoutExpired("git", 1)},
    "oserror": {"exc": FileNotFoundError(errno.ENOENT, "git is gone")},
}


@pytest.mark.parametrize("failure", sorted(READ_FAILURES))
def test_point7d_worktree_list_that_cannot_be_read_refuses_the_folders(world, rec, failure):
    world.finished("t_aaaa1111")
    world.finished("t_bbbb2222")
    rec.fail("worktree list", **READ_FAILURES[failure])

    result = world.call()

    assert sorted(refused_map(result)) == ["t_aaaa1111", "t_bbbb2222"]
    assert all(r.startswith("worktree list cannot be read") for r in refused_map(result).values())
    assert result.removed == () and result.kept == ()
    assert world.folder_names() == ["t_aaaa1111", "t_bbbb2222"]
    assert rec.removals() == []


def test_point7d_a_worktree_list_that_names_no_worktree_refuses_the_folders(world, rec):
    world.finished("t_aaaa1111")
    rec.fail("worktree list", proc=subprocess.CompletedProcess([], 0, "", ""))

    result = world.call()

    assert refused_map(result) == {"t_aaaa1111": "not a linked worktree of the platform checkout"}
    assert result.removed == () and result.kept == ()
    assert world.folder_names() == ["t_aaaa1111"] and rec.removals() == []


def test_point7d_checkout_that_is_no_git_repository_refuses_the_folders(world, rec):
    plain = world.root / "plain-checkout"
    (plain / ".worktrees" / "t_aaaa1111").mkdir(parents=True)
    world.card("alpha", "t_aaaa1111", events=["delivery_merged"])

    result = scw.remove_finished_worktrees(plain, now=NOW)

    assert sorted(refused_map(result)) == ["t_aaaa1111"]
    assert result.removed == () and result.kept == ()
    assert (plain / ".worktrees" / "t_aaaa1111").is_dir()
    assert rec.removals() == []


# --------------------------------------------------------------------------
# point 7e: no uncommitted change and no untracked file
# --------------------------------------------------------------------------


def make_dirty(path: Path, how: str) -> None:
    if how == "modified":
        (path / "README.md").write_text("edited\n", encoding="utf-8")
    elif how == "staged":
        (path / "README.md").write_text("edited and staged\n", encoding="utf-8")
        git(path, "add", "README.md")
    elif how == "staged-new-file":
        (path / "new.txt").write_text("new\n", encoding="utf-8")
        git(path, "add", "new.txt")
    elif how == "untracked":
        (path / "scratch.txt").write_text("scratch\n", encoding="utf-8")
    elif how == "untracked-multibyte":
        (path / "日本ノート.txt").write_text("scratch\n", encoding="utf-8")
    elif how == "deleted":
        (path / "README.md").unlink()
    else:
        raise AssertionError(how)


DIRTY_KINDS = ["modified", "staged", "staged-new-file", "untracked", "untracked-multibyte", "deleted"]


@pytest.mark.parametrize("how", DIRTY_KINDS)
def test_point7e_tree_with_a_change_or_an_untracked_file_is_kept_as_unsaved_changes(world, rec, how):
    path = world.finished("t_aaaa1111")
    make_dirty(path, how)

    result = world.call()

    assert kept_map(result) == {"t_aaaa1111": "unsaved changes"}
    assert result.removed == () and result.refused == ()
    assert path.is_dir() and rec.removals() == []


def test_point7e_clean_tree_with_an_unpushed_commit_is_still_removed(world):
    path = world.finished("t_aaaa1111")
    (path / "work.txt").write_text("unpushed work\n", encoding="utf-8")
    git(path, "add", "work.txt")
    git(path, "commit", "-q", "-m", "unpushed work")
    assert git(path, "status", "--porcelain") == ""

    result = world.call()

    assert removed_names(result) == ["t_aaaa1111"]
    assert not path.exists()
    assert "kanban/t_aaaa1111" in world.branches()
    assert git(world.checkout, "log", "-1", "--format=%s", "kanban/t_aaaa1111").strip() == "unpushed work"


@pytest.mark.parametrize("failure", sorted(READ_FAILURES))
def test_point7e_status_that_cannot_be_read_keeps_the_folder(world, rec, failure):
    path = world.finished("t_aaaa1111")
    rec.fail("status", **READ_FAILURES[failure])

    result = world.call()

    assert kept_map(result) == {"t_aaaa1111": "tree state cannot be read"}
    assert result.removed == () and result.refused == ()
    assert path.is_dir() and rec.removals() == []


# --------------------------------------------------------------------------
# finding 1 (point 7e): the tree check does not depend on status display
# settings, ignore rules or index flags, and fails closed
# --------------------------------------------------------------------------


def hidden_change(path: Path, how: str) -> Path:
    """Make a change that a plain ``git status --porcelain`` does not show; return the file that holds it."""
    if how == "ignored-file":
        target = path / "debug.log"
        target.write_text("exists only here\n", encoding="utf-8")
    elif how == "untracked-file-with-showuntrackedfiles-no":
        git(path, "config", "status.showUntrackedFiles", "no")
        target = path / "scratch.txt"
        target.write_text("exists only here\n", encoding="utf-8")
    elif how in ("assume-unchanged", "skip-worktree"):
        git(path, "update-index", "--" + how, "README.md")
        target = path / "README.md"
        target.write_text("edited after the flag\n", encoding="utf-8")
    else:
        raise AssertionError(how)
    assert git(path, "status", "--porcelain") == ""
    return target


HIDDEN_CHANGES = ["ignored-file", "untracked-file-with-showuntrackedfiles-no", "assume-unchanged", "skip-worktree"]


@pytest.mark.parametrize("how", HIDDEN_CHANGES)
def test_finding1_a_change_that_plain_status_does_not_show_keeps_the_folder_as_unsaved_changes(world, rec, how):
    path = world.finished("t_aaaa1111")
    target = hidden_change(path, how)

    result = world.call()

    assert kept_map(result) == {"t_aaaa1111": "unsaved changes"}
    assert result.removed == () and result.refused == () and result.refusal is None
    assert path.is_dir() and target.is_file()
    assert rec.removals() == []


@pytest.mark.parametrize("flag", ["assume-unchanged", "skip-worktree"])
def test_finding1_a_flagged_tracked_file_that_is_not_modified_keeps_the_folder(world, rec, flag):
    path = world.finished("t_aaaa1111")
    git(path, "update-index", "--" + flag, "README.md")
    assert git(path, "status", "--porcelain") == ""

    result = world.call()

    assert kept_map(result) == {"t_aaaa1111": "unsaved changes"}
    assert result.removed == () and result.refused == ()
    assert (path / "README.md").is_file() and rec.removals() == []


@pytest.mark.parametrize("flag", ["assume-unchanged", "skip-worktree"])
def test_finding1_a_flagged_tracked_file_with_a_multibyte_name_keeps_the_folder(world, rec, flag):
    path = world.finished("t_aaaa1111")
    git(path, "update-index", "--" + flag, "ünï-日本.txt")
    (path / "ünï-日本.txt").write_text("edited after the flag\n", encoding="utf-8")
    assert git(path, "status", "--porcelain") == ""

    result = world.call()

    assert kept_map(result) == {"t_aaaa1111": "unsaved changes"}
    assert result.removed == () and result.refused == ()
    assert (path / "ünï-日本.txt").read_text(encoding="utf-8") == "edited after the flag\n"
    assert rec.removals() == []


@pytest.mark.parametrize("failure", sorted(READ_FAILURES))
def test_finding1_ls_files_that_cannot_be_read_keeps_the_folder(world, rec, failure):
    path = world.finished("t_aaaa1111")
    rec.fail("ls-files", **READ_FAILURES[failure])

    result = world.call()

    assert kept_map(result) == {"t_aaaa1111": "tree state cannot be read"}
    assert result.removed == () and result.refused == ()
    assert path.is_dir() and rec.removals() == []


ALL_TRACKED = "H .gitignore\0H README.md\0H readme-link\0H src-link\0H src/app.txt\0H ünï-日本.txt\0"


def empty_tree_worktree(world, card_id, board="alpha"):
    """A finished card whose worktree holds no tracked file: its branch starts from the empty tree."""
    world.card(board, card_id, events=("delivery_merged",))
    tree = git(world.checkout, "hash-object", "-t", "tree", "/dev/null").strip()
    commit = git(world.checkout, "commit-tree", tree, "-m", "nothing").strip()
    path = world.worktrees / card_id
    git(world.checkout, "worktree", "add", "-q", "-b", "kanban/" + card_id, str(path), commit)
    return path


LS_FILES_OUTPUTS = [
    pytest.param(ALL_TRACKED, True, id="plain-records"),
    pytest.param(ALL_TRACKED[:-1], True, id="last-record-without-nul"),
    pytest.param("", True, id="empty-no-tracked-file"),
    pytest.param(ALL_TRACKED + "H a b\nc.txt\0", True, id="multibyte-and-newline-in-a-name"),
    pytest.param("h README.md\0", False, id="assume-unchanged"),
    pytest.param("H README.md\0S src/app.txt\0", False, id="skip-worktree"),
    pytest.param("M README.md\0", False, id="unmerged"),
    pytest.param("H README.md\0h ünï-日本.txt\0", False, id="multibyte-name-assume-unchanged"),
    pytest.param("H README.md\0\0H src/app.txt\0", False, id="empty-record-in-the-middle"),
    pytest.param("README.md\0", False, id="record-without-a-tag"),
]


@pytest.mark.parametrize(("output", "clean"), LS_FILES_OUTPUTS)
def test_finding1_ls_files_records_split_on_nul_and_each_must_start_with_h_and_a_space(world, rec, output, clean):
    if output == "":
        path = empty_tree_worktree(world, "t_aaaa1111")
    else:
        path = world.finished("t_aaaa1111")
        if "c.txt" in output:
            (path / "a b\nc.txt").write_text("a newline in the name\n", encoding="utf-8")
            git(path, "add", "-A")
            git(path, "commit", "-q", "-m", "a name with a newline")
    rec.fail("ls-files", proc=subprocess.CompletedProcess([], 0, output, ""))

    result = world.call()

    if clean:
        assert removed_names(result) == ["t_aaaa1111"] and not path.exists()
    else:
        assert kept_map(result) == {"t_aaaa1111": "unsaved changes"}
        assert result.removed == () and result.refused == ()
        assert path.is_dir() and rec.removals() == []


@pytest.mark.parametrize(
    ("output", "clean"),
    [
        pytest.param("", True, id="empty"),
        pytest.param("?? scratch.txt\0", False, id="untracked"),
        pytest.param("!! debug.log\0", False, id="ignored"),
        pytest.param("?? 日本ノート.txt\0", False, id="multibyte-untracked"),
        pytest.param(" M README.md\0 M src/app.txt\0", False, id="two-modified"),
        pytest.param("\0", False, id="only-a-separator"),
    ],
)
def test_finding1_any_status_output_keeps_the_folder_and_empty_output_does_not(world, rec, output, clean):
    path = world.finished("t_aaaa1111")
    rec.fail("status", proc=subprocess.CompletedProcess([], 0, output, ""))

    result = world.call()

    if clean:
        assert removed_names(result) == ["t_aaaa1111"] and not path.exists()
    else:
        assert kept_map(result) == {"t_aaaa1111": "unsaved changes"}
        assert path.is_dir() and rec.removals() == []


def test_finding1_the_tree_is_read_with_the_specified_flags_and_ls_files_only_after_a_clean_status(world, rec):
    clean = world.finished("t_aaaa1111")
    dirty = world.finished("t_bbbb2222")
    make_dirty(dirty, "untracked")
    status = "--porcelain=v1 -z --untracked-files=all --ignored --ignore-submodules=none".split()

    world.call()

    for path, expected_subs in ((clean, {"status", "ls-files"}), (dirty, {"status"})):
        reads = [c for c in rec.calls if c.folder == path.name and c.sub in ("status", "ls-files")]
        assert {c.sub for c in reads} == expected_subs
        for call in reads:
            prefix = ("git", "--no-optional-locks", "-C", str(path))
            tail = ("status", *status) if call.sub == "status" else ("ls-files", "-v", "-z")
            assert call.args == prefix + tail


# --------------------------------------------------------------------------
# point 9: each other folder is kept, and the first failing check decides
# --------------------------------------------------------------------------


@pytest.mark.parametrize("status", ["todo", "ready", "running", "blocked", "review", "triage", "DONE"])
def test_point9_card_that_is_not_finished_is_kept(world, rec, status):
    world.finished("t_aaaa1111", status=status, completed_at=NOW - 30 * DAY, open_run=(status == "running"))

    result = world.call()

    assert kept_map(result) == {"t_aaaa1111": "not finished"}
    assert (world.worktrees / "t_aaaa1111").is_dir() and rec.removals() == []


def test_point9_the_first_failing_check_decides(world):
    world.finished("t_aaaa1111", events=["delivery_closed_outside"], open_run=True)
    dirty_and_running = world.finished("t_bbbb2222", open_run=True)
    make_dirty(dirty_and_running, "modified")
    world.card("alpha", "t_cccc3333", events=["delivery_merged"], open_run=True)
    (world.worktrees / "t_cccc3333").mkdir()
    world.card("alpha", "t_dddd4444", events=["delivery_merged"])
    (world.worktrees / "t_dddd4444").mkdir()
    world.worktree("t_eeee5555")

    result = world.call()

    assert kept_map(result) == {
        "t_aaaa1111": "not delivered",
        "t_bbbb2222": "run open",
        "t_cccc3333": "run open",
        "t_eeee5555": "unknown card",
    }
    assert refused_map(result) == {"t_dddd4444": "not a linked worktree of the platform checkout"}
    assert result.removed == ()


def test_point9_reports_every_kept_folder_with_its_own_reason_next_to_the_removed_ones(world):
    world.finished("t_aaaa1111")
    world.finished("t_bbbb2222", status="todo")
    path = world.finished("t_cccc3333")
    make_dirty(path, "untracked")
    world.finished("t_dddd4444")

    result = world.call()

    assert removed_names(result) == ["t_aaaa1111", "t_dddd4444"]
    assert result.kept == (
        scw.Kept("t_bbbb2222", "not finished"),
        scw.Kept("t_cccc3333", "unsaved changes"),
    )
    assert world.folder_names() == ["t_bbbb2222", "t_cccc3333"]


# --------------------------------------------------------------------------
# point 8: git worktree remove without force, no branch deletion, no other delete
# --------------------------------------------------------------------------


def test_point8_removal_is_git_worktree_remove_without_force(world, rec):
    path = world.finished("t_aaaa1111")

    result = world.call()

    assert removed_names(result) == ["t_aaaa1111"]
    removals = [c.args for c in rec.calls if c.sub == "worktree remove"]
    assert removals == [("git", "-C", str(world.checkout), "worktree", "remove", str(path))]
    assert not path.exists()


def test_point8_a_folder_costs_exactly_the_specified_git_reads_three_times_and_one_removal(world, rec):
    path = world.finished("t_aaaa1111")
    listing = ("git", "-C", str(world.checkout), "worktree", "list", "--porcelain")
    status = (
        "git",
        "--no-optional-locks",
        "-C",
        str(path),
        "status",
        "--porcelain=v1",
        "-z",
        "--untracked-files=all",
        "--ignored",
        "--ignore-submodules=none",
    )
    flags = ("git", "--no-optional-locks", "-C", str(path), "ls-files", "-v", "-z")
    read = [listing, status, flags]

    world.call()

    assert [call.args for call in rec.calls] == [
        *read,  # the first read, before any guard
        *read,  # the final validation, under the guard and before any removal
        *read,  # the re-check, right before the removal
        ("git", "-C", str(world.checkout), "worktree", "remove", str(path)),
    ]


def test_point8_no_branch_is_deleted(world):
    world.finished("t_aaaa1111")
    world.finished("t_bbbb2222")
    world.card("alpha", "t_cccc3333", status="running")
    world.worktree("t_cccc3333")
    before = world.branches()

    result = world.call()

    assert removed_names(result) == ["t_aaaa1111", "t_bbbb2222"]
    assert world.branches() == before
    assert {"main", "kanban/t_aaaa1111", "kanban/t_bbbb2222", "kanban/t_cccc3333"} <= set(world.branches())


def test_point8_no_call_holds_force_and_every_call_is_an_allowed_git_command(world, rec):
    world.finished("t_aaaa1111")
    locked = world.finished("t_bbbb2222")
    git(world.checkout, "worktree", "lock", str(locked))
    make_dirty(world.finished("t_cccc3333"), "modified")
    world.card("alpha", "t_dddd4444", events=["delivery_merged"])
    (world.worktrees / "t_dddd4444").mkdir()

    world.call()

    assert set(rec.subs()) == {"worktree list", "status", "ls-files", "worktree remove"}
    for call in rec.calls:
        assert call.args[0] == "git"
        assert all(isinstance(token, str) for token in call.args)
        assert "--force" not in call.args and "-f" not in call.args
    rec.assert_safe()


def test_point8_every_process_started_is_one_git_command_without_shell_and_with_a_time_limit(world, rec, monkeypatch):
    world.finished("t_aaaa1111")
    git(world.checkout, "worktree", "lock", str(world.finished("t_bbbb2222")))
    make_dirty(world.finished("t_cccc3333"), "modified")
    started = []
    real_run = subprocess.run

    def run(args, **kwargs):
        started.append((args, kwargs))
        return real_run(args, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(subprocess, "run", run)
        result = world.call()

    assert removed_names(result) == ["t_aaaa1111"]
    assert len(started) == len(rec.calls) > 0
    for args, kwargs in started:
        assert isinstance(args, list) and args[0] == "git" and all(isinstance(token, str) for token in args)
        assert not kwargs.get("shell")
        assert isinstance(kwargs.get("timeout"), (int, float)) and kwargs["timeout"] > 0


def test_point8_no_delete_function_is_called_during_a_call(world, monkeypatch):
    world.finished("t_aaaa1111")
    world.finished("t_bbbb2222")
    make_dirty(world.finished("t_cccc3333"), "untracked")
    world.card("alpha", "t_dddd4444", events=["delivery_merged"])
    (world.worktrees / "t_dddd4444").mkdir()

    def forbidden(name):
        def refuse(*args, **kwargs):
            raise AssertionError(f"{name} called")

        return refuse

    with monkeypatch.context() as patched:
        for target in (
            "shutil.rmtree",
            "os.remove",
            "os.unlink",
            "os.rmdir",
            "os.removedirs",
            "pathlib.Path.unlink",
            "pathlib.Path.rmdir",
        ):
            patched.setattr(target, forbidden(target))
        result = world.call()

    assert removed_names(result) == ["t_aaaa1111", "t_bbbb2222"]
    assert world.folder_names() == ["t_cccc3333", "t_dddd4444"]


# --------------------------------------------------------------------------
# point 10: every import at load, no command at load
# --------------------------------------------------------------------------

CHILD_IMPORT = """
import os, subprocess
import hermes_cli.kanban_db  # the kernel is not under test: load it before the guards


def boom(*args, **kwargs):
    raise RuntimeError("a command ran while importing")


subprocess.Popen = boom
subprocess.run = boom
os.system = boom
os.fork = boom
os.posix_spawn = boom
import hermes_cli.server_cleanup_worktrees
print("imported")
"""

CHILD_CALL = """
import json, os, sys
import hermes_cli.server_cleanup_worktrees as module

repo = os.path.realpath(sys.argv[1])
loaded = set(sys.modules)
result = module.remove_finished_worktrees(sys.argv[2], now=int(sys.argv[3]))
new = []
for name in sorted(set(sys.modules) - loaded):
    path = getattr(sys.modules[name], "__file__", None)
    if path and os.path.realpath(path).startswith(repo + os.sep):
        new.append(name)
print(json.dumps({"removed": [r.folder for r in result.removed], "new": new}))
"""


def run_child(script, *args):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    return subprocess.run(
        [sys.executable, "-c", script, *args],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        timeout=300,
    )


def test_point10_importing_the_module_runs_no_command():
    proc = run_child(CHILD_IMPORT)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip().splitlines()[-1] == "imported"


def test_point10_a_call_loads_no_first_party_module_that_the_import_did_not_load(world):
    world.finished("t_aaaa1111")
    world.finished("t_bbbb2222", board="default")
    proc = run_child(CHILD_CALL, str(REPO_ROOT), str(world.checkout), str(NOW))
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout.strip().splitlines()[-1])
    assert report == {"removed": ["t_aaaa1111", "t_bbbb2222"], "new": []}


# --------------------------------------------------------------------------
# point 11a: a board cannot be read -> nothing is removed, the reason is in the result
# --------------------------------------------------------------------------


def break_store(world, board, how):
    store = world.store(board)
    if how == "corrupt":
        store.write_bytes(b"this is not a database " * 100)
    elif how == "no-runs-table":
        world.sql(board, "DROP TABLE task_runs")
    elif how == "no-events-table":
        world.sql(board, "DROP TABLE task_events")
    elif how == "no-tasks-table":
        world.sql(board, "DROP TABLE tasks")
    elif how == "missing-column":
        world.sql(board, "ALTER TABLE task_runs RENAME COLUMN ended_at TO finished_at")
    elif how == "missing-store":
        store.unlink()
    else:
        raise AssertionError(how)


BREAKAGES = ["corrupt", "no-runs-table", "no-events-table", "no-tasks-table", "missing-column", "missing-store"]


@pytest.mark.parametrize("board", ["default", "alpha", "gamma"])
@pytest.mark.parametrize("how", BREAKAGES)
def test_point11a_board_that_cannot_be_read_removes_nothing_and_names_the_board(world, rec, board, how):
    world.finished("t_aaaa1111", board="beta")
    world.finished("t_bbbb2222", board="default" if board != "default" else "beta")
    (world.worktrees / "notes").mkdir()
    break_store(world, board, how)

    result = world.call()

    assert result.refusal is not None
    assert result.refusal.startswith(f"board cannot be read: {board}: ")
    assert result.removed == () and result.kept == ()
    assert refused_map(result) == {n: result.refusal for n in ("notes", "t_aaaa1111", "t_bbbb2222")}
    assert world.folder_names() == ["notes", "t_aaaa1111", "t_bbbb2222"]
    assert rec.removals() == []
    assert world.store(board).exists() == (how != "missing-store")


@pytest.mark.parametrize(
    "error",
    [
        sqlite3.OperationalError("database is locked"),
        sqlite3.DatabaseError("disk image is malformed"),
        OSError(errno.EIO, "input/output failure"),
    ],
)
def test_point11a_a_read_that_raises_refuses_the_call(world, rec, monkeypatch, error):
    world.finished("t_aaaa1111")

    def connect(*args, **kwargs):
        raise error

    with monkeypatch.context() as patched:
        patched.setattr(scw.sqlite3, "connect", connect)
        result = world.call()

    assert result.refusal.startswith("board cannot be read: default: ")
    assert str(error) in result.refusal
    assert result.removed == () and result.kept == ()
    assert refused_map(result) == {"t_aaaa1111": result.refusal}
    assert world.folder_names() == ["t_aaaa1111"]


def test_point11a_a_board_list_that_cannot_be_read_refuses_the_call(world, rec, monkeypatch):
    world.finished("t_aaaa1111")

    def list_boards(*args, **kwargs):
        raise OSError(errno.EIO, "input/output failure")

    monkeypatch.setattr(kb, "list_boards", list_boards)

    result = world.call()

    assert result.refusal.startswith("board cannot be read: ")
    assert "input/output failure" in result.refusal
    assert result.removed == () and result.kept == ()
    assert rec.removals() == []


def test_point11a_board_that_becomes_unreadable_between_the_reads_refuses_the_whole_call(world, rec):
    world.finished("t_aaaa1111")
    world.finished("t_bbbb2222")
    rec.hook("after", "ls-files", lambda call: break_store(world, "alpha", "corrupt"), folder="t_bbbb2222")

    result = world.call()

    assert result.refusal is not None and result.refusal.startswith("board cannot be read: alpha: ")
    assert result.removed == () and result.kept == ()
    assert refused_map(result) == {n: result.refusal for n in ("t_aaaa1111", "t_bbbb2222")}
    assert rec.removals() == []
    assert world.folder_names() == ["t_aaaa1111", "t_bbbb2222"]


# --------------------------------------------------------------------------
# point 11b: git worktree remove fails for one folder -> kept, the others go on
# --------------------------------------------------------------------------

REMOVE_FAILURES = {
    "exit": {"proc": subprocess.CompletedProcess([], 1, "", "fatal: refused by git\nsecond line")},
    "exit-without-message": {"proc": subprocess.CompletedProcess([], 1, "", "")},
    "timeout": {"exc": subprocess.TimeoutExpired("git", 1)},
    "oserror": {"exc": FileNotFoundError(errno.ENOENT, "git is gone")},
}


@pytest.mark.parametrize("which", ["t_aaaa1111", "t_bbbb2222", "t_cccc3333"])
def test_point11b_locked_worktree_is_kept_with_the_reason_and_the_others_are_removed(world, rec, which):
    names = ["t_aaaa1111", "t_bbbb2222", "t_cccc3333"]
    for name in names:
        world.finished(name)
    sizes = {n: tree_bytes(world.worktrees / n) for n in names}
    git(world.checkout, "worktree", "lock", "--reason", "held by the test", str(world.worktrees / which))

    result = world.call()

    others = [n for n in names if n != which]
    assert result.refusal is None and result.refused == ()
    assert result.removed == tuple(scw.Removed(n, sizes[n]) for n in others)
    kept = kept_map(result)
    assert list(kept) == [which]
    assert kept[which].startswith("git worktree remove failed:")
    assert "locked" in kept[which]
    assert "\n" not in kept[which]
    assert rec.removals() == names
    assert world.folder_names() == [which]


@pytest.mark.parametrize("failure", sorted(REMOVE_FAILURES))
def test_point11b_git_that_cannot_remove_one_folder_keeps_it_and_the_others_go_on(world, rec, failure):
    for name in ("t_aaaa1111", "t_bbbb2222", "t_cccc3333"):
        world.finished(name)
    rec.fail("worktree remove", folder="t_bbbb2222", **REMOVE_FAILURES[failure])

    result = world.call()

    assert removed_names(result) == ["t_aaaa1111", "t_cccc3333"]
    kept = kept_map(result)
    assert list(kept) == ["t_bbbb2222"]
    assert kept["t_bbbb2222"].startswith("git worktree remove failed:")
    assert len(kept["t_bbbb2222"]) > len("git worktree remove failed:")
    assert "second line" not in kept["t_bbbb2222"]
    assert world.folder_names() == ["t_bbbb2222"]


def test_point11b_reason_keeps_multibyte_and_nul_text_of_the_first_line_only(world, rec):
    world.finished("t_aaaa1111")
    stderr = "fatal: 日本語 ünï \x00 text\nsecond line"
    rec.fail("worktree remove", proc=subprocess.CompletedProcess([], 1, "", stderr))

    result = world.call()

    reason = kept_map(result)["t_aaaa1111"]
    assert reason == "git worktree remove failed: fatal: 日本語 ünï \x00 text"


def test_point11b_failure_does_not_change_the_result_of_other_folders(world):
    names = ["t_aaaa1111", "t_bbbb2222", "t_cccc3333"]
    for name in names:
        world.finished(name)
    make_dirty(world.worktrees / "t_cccc3333", "modified")
    git(world.checkout, "worktree", "lock", str(world.worktrees / "t_aaaa1111"))
    sizes = {n: tree_bytes(world.worktrees / n) for n in names}

    result = world.call()

    assert result.removed == (scw.Removed("t_bbbb2222", sizes["t_bbbb2222"]),)
    kept = kept_map(result)
    assert kept["t_cccc3333"] == "unsaved changes"
    assert kept["t_aaaa1111"].startswith("git worktree remove failed:")


# --------------------------------------------------------------------------
# point 11c: the size cannot be read -> removed, freed bytes "unknown"
# --------------------------------------------------------------------------


def test_point11c_unreadable_size_removes_the_folder_with_unknown_bytes(world, monkeypatch):
    world.finished("t_aaaa1111")
    world.finished("t_bbbb2222")
    expected = tree_bytes(world.worktrees / "t_aaaa1111")
    real = scw._folder_bytes

    def folder_bytes(path):
        if Path(path).name == "t_bbbb2222":
            raise OSError(errno.EIO, "unreadable")
        return real(path)

    monkeypatch.setattr(scw, "_folder_bytes", folder_bytes)

    result = world.call()

    assert result.removed == (scw.Removed("t_aaaa1111", expected), scw.Removed("t_bbbb2222", scw.UNKNOWN))
    assert result.removed[1].freed_bytes == "unknown"
    assert world.folder_names() == []


def test_point11c_a_size_of_zero_is_a_size_and_not_unknown(world, monkeypatch):
    world.finished("t_aaaa1111")
    monkeypatch.setattr(scw, "_folder_bytes", lambda path: 0)
    result = world.call()
    assert result.removed == (scw.Removed("t_aaaa1111", 0),)
    assert result.removed[0].freed_bytes == 0 and result.removed[0].freed_bytes != scw.UNKNOWN


def test_point11c_the_size_is_read_before_the_removal(world, monkeypatch, rec):
    world.finished("t_aaaa1111")
    seen = {}

    def folder_bytes(path):
        seen["existed"] = Path(path).is_dir()
        seen["removals"] = list(rec.removals())
        return 7

    monkeypatch.setattr(scw, "_folder_bytes", folder_bytes)
    world.call()
    assert seen == {"existed": True, "removals": []}


def test_point11c_folder_bytes_sums_sizes_of_non_directories_without_following_links(tmp_path):
    tree = tmp_path / "tree"
    (tree / "a" / "b").mkdir(parents=True)
    (tree / "f1").write_bytes(b"123")
    (tree / "a" / "f2").write_bytes(b"45678")
    (tree / "a" / "b" / "f3").write_bytes(b"")
    (tree / "a" / "日本語\nnote.txt").write_bytes(b"ab")
    big = tmp_path / "big"
    big.mkdir()
    (big / "huge").write_bytes(b"x" * 10_000)
    os.symlink(big, tree / "link-to-dir")
    os.symlink("f1", tree / "link-to-file")

    assert scw._folder_bytes(tree) == 3 + 5 + 0 + 2 + len(str(big)) + len("f1")


def test_point11c_folder_bytes_raises_when_the_folder_cannot_be_listed(tmp_path):
    with pytest.raises(OSError):
        scw._folder_bytes(tmp_path / "missing")


# --------------------------------------------------------------------------
# point 11: any failure outside the closed list propagates
# --------------------------------------------------------------------------


def test_point11_a_failure_outside_the_closed_list_propagates_before_any_removal(world, rec, monkeypatch):
    world.finished("t_aaaa1111")
    world.finished("t_bbbb2222")

    def broken(path):
        raise RuntimeError("not on the closed list")

    monkeypatch.setattr(scw, "_folder_bytes", broken)

    with pytest.raises(RuntimeError, match="not on the closed list"):
        world.call()
    assert rec.removals() == []
    assert world.folder_names() == ["t_aaaa1111", "t_bbbb2222"]


def test_point11_a_listing_of_the_worktrees_folder_that_fails_propagates_and_changes_nothing(world, rec, monkeypatch):
    world.finished("t_aaaa1111")
    real = os.scandir
    failures = []

    def scandir(path="."):
        if os.fspath(path) == str(world.worktrees) and not failures:
            failures.append(path)
            raise OSError(errno.EIO, "cannot list the folders")
        return real(path)

    monkeypatch.setattr(os, "scandir", scandir)

    with pytest.raises(OSError, match="cannot list the folders"):
        world.call()
    assert rec.calls == []
    assert world.folder_names() == ["t_aaaa1111"]
    assert removed_names(world.call()) == ["t_aaaa1111"]


@pytest.mark.parametrize("sub", ["worktree list", "status", "ls-files", "worktree remove"])
def test_point11_an_unexpected_error_from_git_propagates(world, rec, sub):
    world.finished("t_aaaa1111")
    rec.fail(sub, exc=ValueError("not on the closed list"))
    with pytest.raises(ValueError, match="not on the closed list"):
        world.call()


# --------------------------------------------------------------------------
# point 13: supported orders of actors
# --------------------------------------------------------------------------

NAMES3 = ["t_aaaa1111", "t_bbbb2222", "t_cccc3333"]


def test_point13_a_run_alone_removes_everything_that_passes(world, rec):
    for name in NAMES3:
        world.finished(name)

    result = world.call()

    assert removed_names(result) == NAMES3
    assert result.kept == () and result.refused == () and result.refusal is None
    assert world.folder_names() == []
    assert rec.removals() == NAMES3


def test_point13_every_removal_follows_a_second_and_a_last_read_of_its_folder(world, rec):
    for name in NAMES3:
        world.finished(name)

    world.call()

    calls = rec.calls
    first_removal = min(i for i, c in enumerate(calls) if c.sub == "worktree remove")

    def reads(name):
        return [i for i, c in enumerate(calls) if c.sub == "status" and c.folder == name]

    # every folder is read twice before the first removal of any folder (the first read and the final
    # validation); the first folder's third read is its re-check, taken right before that removal
    before = {n: len([i for i in reads(n) if i < first_removal]) for n in NAMES3}
    assert before == {"t_aaaa1111": 3, "t_bbbb2222": 2, "t_cccc3333": 2}
    for name in NAMES3:
        index = next(i for i, c in enumerate(calls) if c.sub == "worktree remove" and c.folder == name)
        assert [(c.sub, c.folder) for c in calls[index - 3 : index]] == [
            ("worktree list", None),
            ("status", name),
            ("ls-files", name),
        ]
        assert len([i for i in reads(name) if i < index]) == 3


def test_point13_the_last_read_is_the_last_thing_before_a_removal(world, rec, monkeypatch):
    for name in NAMES3:
        world.finished(name)
    real = scw._folder_bytes
    taken = []

    def folder_bytes(path):
        taken.append((Path(path).name, len(rec.calls)))
        return real(path)

    monkeypatch.setattr(scw, "_folder_bytes", folder_bytes)

    result = world.call()

    assert removed_names(result) == NAMES3
    assert [name for name, _ in taken] == NAMES3
    for name, seen in taken:
        assert [(c.sub, c.folder) for c in rec.calls[seen : seen + 4]] == [
            ("worktree list", None),
            ("status", name),
            ("ls-files", name),
            ("worktree remove", name),
        ]


@pytest.mark.parametrize("which", NAMES3)
def test_point13_a_run_that_opens_between_the_first_read_and_the_removal_keeps_the_card(world, rec, which):
    for name in NAMES3:
        world.finished(name)
    rec.hook("after", "status", lambda call: world.run_row("alpha", which, None), folder=which)

    result = world.call()

    others = [n for n in NAMES3 if n != which]
    assert removed_names(result) == others
    assert kept_map(result) == {which: "run open"}
    assert rec.removals() == others
    assert world.folder_names() == [which]


@pytest.mark.parametrize("new_status", ["todo", "ready", "running", "blocked"])
def test_point13_a_status_change_between_the_first_read_and_the_removal_keeps_the_card(world, rec, new_status):
    for name in NAMES3:
        world.finished(name)
    rec.hook("after", "status", lambda call: world.set_status("alpha", "t_bbbb2222", new_status), folder="t_bbbb2222")

    result = world.call()

    assert removed_names(result) == ["t_aaaa1111", "t_cccc3333"]
    assert kept_map(result) == {"t_bbbb2222": "not finished"}
    assert rec.removals() == ["t_aaaa1111", "t_cccc3333"]


def test_point13_a_delivery_event_between_the_reads_refuses_the_whole_call(world, rec):
    for name in NAMES3:
        world.finished(name)
    rec.hook(
        "after",
        "status",
        lambda call: world.event("alpha", "t_bbbb2222", "delivery_closed_outside"),
        folder="t_bbbb2222",
    )

    result = world.call()

    assert_changed_during_the_call(
        world, rec, result, NAMES3, "t_bbbb2222", "card changed during the call", "last delivery event changed"
    )


def test_point13_the_same_card_appearing_on_a_second_board_between_the_reads_refuses_the_whole_call(world, rec):
    for name in NAMES3:
        world.finished(name)
    rec.hook(
        "after",
        "status",
        lambda call: world.card("beta", "t_bbbb2222", events=["delivery_merged"]),
        folder="t_bbbb2222",
    )

    result = world.call()

    assert_changed_during_the_call(
        world, rec, result, NAMES3, "t_bbbb2222", "card changed during the call", "found on 2 boards"
    )


def test_point13_a_tree_that_changes_between_the_reads_refuses_the_whole_call(world, rec):
    paths = {name: world.finished(name) for name in NAMES3}
    rec.hook("after", "tree read", lambda call: make_dirty(paths["t_bbbb2222"], "untracked"), folder="t_bbbb2222")

    result = world.call()

    assert_changed_during_the_call(
        world, rec, result, NAMES3, "t_bbbb2222", "tree changed during the call", "unsaved changes"
    )
    assert all(path.is_dir() for path in paths.values())


def test_point13_a_folder_removed_by_someone_else_before_the_first_removal_refuses_the_whole_call(world, rec):
    paths = {name: world.finished(name) for name in NAMES3}
    rec.hook(
        "after",
        "tree read",
        lambda call: git(world.checkout, "worktree", "remove", str(paths["t_bbbb2222"])),
        folder="t_bbbb2222",
    )

    result = world.call()

    reason = "worktree list changed during the call: t_bbbb2222: not a linked worktree of the platform checkout"
    assert result.refusal == reason
    assert result.removed == () and result.kept == ()
    assert refused_map(result) == {n: reason for n in NAMES3}
    assert rec.removals() == []
    assert world.folder_names() == ["t_aaaa1111", "t_cccc3333"]


def test_point13_a_second_call_while_the_first_holds_the_lock_is_refused_and_changes_nothing(world, rec):
    world.finished("t_aaaa1111")
    world.finished("t_bbbb2222")
    (world.worktrees / "notes").mkdir()
    seen = {}

    def second_call(call):
        snapshot = (world.folder_names(), world.listing(), world.branches())
        before = len(rec.calls)
        seen["result"] = world.call()
        seen["new_calls"] = len(rec.calls) - before
        seen["unchanged"] = snapshot == (world.folder_names(), world.listing(), world.branches())

    rec.hook("before", "worktree remove", second_call, folder="t_aaaa1111")

    first = world.call()

    second = seen["result"]
    assert second.refusal == "cleanup lock held"
    assert second.removed == () and second.kept == ()
    assert refused_map(second) == {n: "cleanup lock held" for n in ("notes", "t_aaaa1111", "t_bbbb2222")}
    assert seen["new_calls"] == 0 and seen["unchanged"] is True
    assert first.refusal is None
    assert removed_names(first) == ["t_aaaa1111", "t_bbbb2222"]
    assert first.kept == (scw.Kept("notes", "name is not a card id"),)
    assert rec.removals() == ["t_aaaa1111", "t_bbbb2222"]


def test_point13_a_lock_held_by_another_open_file_refuses_the_call_before_any_change(world, rec):
    world.finished("t_aaaa1111")
    world.finished("t_bbbb2222")
    world.sql("alpha", "DROP TABLE task_runs")
    lock = world.worktrees / ".cleanup.lock"
    listing = world.listing()

    with open(lock, "ab") as holder:
        fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = world.call()

    assert result.refusal == "cleanup lock held"
    assert result.removed == () and result.kept == ()
    assert refused_map(result) == {"t_aaaa1111": "cleanup lock held", "t_bbbb2222": "cleanup lock held"}
    assert rec.calls == []
    assert world.folder_names() == ["t_aaaa1111", "t_bbbb2222"]
    assert world.listing() == listing


def test_point13_the_lock_is_free_again_after_the_holder_lets_go(world):
    world.finished("t_aaaa1111")
    lock = world.worktrees / ".cleanup.lock"
    with open(lock, "ab") as holder:
        fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert world.call().refusal == "cleanup lock held"
    assert removed_names(world.call()) == ["t_aaaa1111"]


def lock_is_free(lock: Path) -> bool:
    with open(lock, "ab") as probe:
        try:
            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        return True


def test_point13_the_lock_is_released_after_a_call_and_after_a_failure(world, rec):
    lock = world.worktrees / ".cleanup.lock"
    world.finished("t_aaaa1111")
    world.call()
    assert lock_is_free(lock)

    world.finished("t_bbbb2222")
    rec.fail("status", exc=RuntimeError("not on the closed list"))
    with pytest.raises(RuntimeError):
        world.call()
    assert lock_is_free(lock)


def test_point13_the_lock_file_is_created_when_absent_and_never_deleted(world):
    world.worktrees.mkdir()
    lock = world.worktrees / ".cleanup.lock"
    assert not lock.exists()

    world.call()
    assert lock.is_file()
    inode = lock.stat().st_ino

    world.finished("t_aaaa1111")
    world.call()
    assert lock.is_file() and lock.stat().st_ino == inode


def test_point13_a_lock_that_fails_for_another_reason_propagates_before_any_read(world, rec, monkeypatch):
    world.finished("t_aaaa1111")

    def flock(handle, operation):
        raise OSError(errno.ENOLCK, "no locks available")

    monkeypatch.setattr(scw.fcntl, "flock", flock)

    with pytest.raises(OSError) as raised:
        world.call()

    assert raised.value.errno == errno.ENOLCK
    assert rec.calls == []
    assert world.folder_names() == ["t_aaaa1111"]


# --------------------------------------------------------------------------
# findings 2, 3 and 4: three phases, and a guard that the board writers honor
# --------------------------------------------------------------------------

STORES = ("default", *BOARDS)
ALL_FREE = {board: True for board in STORES}
ALL_LOCKED = {board: False for board in STORES}


def can_write(world, board):
    """True when another writer can take the write lock of the store right now."""
    con = sqlite3.connect(str(world.store(board)), timeout=0.05, isolation_level=None)
    try:
        con.execute("BEGIN IMMEDIATE")
        con.execute("ROLLBACK")
        return True
    except sqlite3.OperationalError as error:
        assert "locked" in str(error), error
        return False
    finally:
        con.close()


def write_access(world):
    return {board: can_write(world, board) for board in STORES}


def fail_once(monkeypatch, error):
    """After ``state['armed']`` is set, the next ``sqlite3.connect`` raises ``error`` once."""
    real = sqlite3.connect
    state = {"armed": False, "fired": 0}

    def connect(*args, **kwargs):
        if state["armed"]:
            state["armed"] = False
            state["fired"] += 1
            raise error
        return real(*args, **kwargs)

    monkeypatch.setattr(scw.sqlite3, "connect", connect)
    return state


def arm(state):
    return lambda call: state.update(armed=True)


class Faults:
    """Wraps ``sqlite3.connect`` for the ``file:`` URIs of the module: records, and can fail opens and statements.

    ``rules`` are called as ``rule(connection, statement)`` before a statement runs (``connection.params`` holds
    its parameters); ``open_rules`` as ``rule(board, mode)`` before a store is opened. A rule that returns an
    exception makes the call raise it. Every attempt to open a store is recorded, also one that fails.
    """

    def __init__(self, monkeypatch, world):
        self.world = world
        self.timeline = []
        self.connections = []
        self.rules = []
        self.open_rules = []
        faults = self
        real = sqlite3.connect

        class Connection(sqlite3.Connection):
            def execute(self, sql, *args):
                statement = " ".join(sql.split())
                self.params = args[0] if args else ()
                faults.timeline.append(("sql", self.board, self.mode, statement))
                for rule in faults.rules:
                    error = rule(self, statement)
                    if error is not None:
                        raise error
                return super().execute(sql, *args)

            def close(self):
                faults.timeline.append(("close", self.board, self.mode))
                super().close()

        def connect(database, *args, **kwargs):
            if not str(database).startswith("file:"):
                return real(database, *args, **kwargs)
            board = faults.board_of(database)
            mode = "rw" if "mode=rw" in database else "ro"
            faults.timeline.append(("open", board, mode))
            for rule in faults.open_rules:
                error = rule(board, mode)
                if error is not None:
                    raise error
            kwargs["factory"] = Connection
            connection = real(database, *args, **kwargs)
            connection.board = board
            connection.mode = mode
            faults.connections.append(connection)
            return connection

        monkeypatch.setattr(scw.sqlite3, "connect", connect)

    def board_of(self, database):
        path = urllib.parse.unquote(database)
        for board in STORES:
            if str(self.world.store(board)) in path:
                return board
        store = Path(path.split("?", 1)[0].removeprefix("file://"))
        if store.name == "kanban.db" and store.parent.parent == self.world.store("alpha").parent.parent:
            return store.parent.name  # a board that a test creates while the call runs
        raise AssertionError(database)

    def rw(self):
        return [c for c in self.connections if c.mode == "rw"]

    def at_guarded_read(self, action, *, card=None, board=None, nth=1):
        """Run ``action`` once, as the ``nth`` matching read of a card through a guard connection begins."""
        seen = []

        def rule(connection, statement):
            if connection.mode == "rw" and "FROM tasks" in statement:
                if (card is None or connection.params == (card,)) and (board is None or connection.board == board):
                    seen.append(statement)
                    if len(seen) == nth:
                        action()
            return None

        self.rules.append(rule)


def guarded_failure(card, table, *, board=None, error=None):
    """A rule that fails the query on ``table`` for ``card`` when it runs through a guard connection."""
    error = error or sqlite3.OperationalError(f"injected: {table} cannot be read")

    def rule(connection, statement):
        if connection.mode == "rw" and f"FROM {table}" in statement and connection.params == (card,):
            return error if board is None or connection.board == board else None
        return None

    return rule


def vanish(world, path):
    """A foreign git actor removes a registered worktree (run by the test, not by the function)."""
    git(world.checkout, "worktree", "remove", "--force", str(path))


def archive_through_the_kernel(board, card_id):
    """Done to archived by the real kernel function; the cards of the tests have no workspace to clean."""
    connection = kb.connect(board=board)
    try:
        assert kb.archive_task(connection, card_id) is True
    finally:
        connection.close()


def card_state(world, board, card_id):
    con = sqlite3.connect(str(world.store(board)))
    try:
        return con.execute("SELECT status, completed_at FROM tasks WHERE id = ?", (card_id,)).fetchone()
    finally:
        con.close()


def trace_calls(monkeypatch, faults):
    """Add the git calls, the size reads and the listings of the boards to the timeline of ``faults``."""
    through, real_size, real_list = scw._git, scw._folder_bytes, kb.list_boards

    def logged(args, cwd):
        faults.timeline.append(("git", parse_call(args, cwd).sub))
        return through(args, cwd)

    def sized(path):
        faults.timeline.append(("size", Path(path).name))
        return real_size(path)

    def listed(*args, **kwargs):
        faults.timeline.append(("boards",))
        return real_list(*args, **kwargs)

    monkeypatch.setattr(scw, "_git", logged)
    monkeypatch.setattr(scw, "_folder_bytes", sized)
    monkeypatch.setattr(kb, "list_boards", listed)


def story(timeline):
    """One word per event of a timeline: git calls, size reads and board listings by name, sqlite events by mode and kind."""
    words = []
    for event in timeline:
        if event[0] == "git":
            words.append("git " + event[1])
        elif event[0] == "size":
            words.append("size")
        elif event[0] == "boards":
            words.append("board list")
        elif event[0] == "sql":
            words.append(f"{event[2]}:" + {"BEGIN": "begin", "BEGIN IMMEDIATE": "begin-immediate"}.get(event[3], "query"))
        else:
            words.append(f"{event[2]}:{event[0]}")
    return words


def is_closed(connection):
    try:
        sqlite3.Connection.execute(connection, "SELECT 1")
    except sqlite3.ProgrammingError:
        return True
    return False


def assert_whole_call_refused(world, rec, result, names, prefix="board cannot be read: "):
    assert result.refusal is not None and result.refusal.startswith(prefix)
    assert result.removed == () and result.kept == ()
    assert refused_map(result) == {n: result.refusal for n in names}
    assert rec.removals() == []
    assert world.folder_names() == sorted(names)


def assert_changed_during_the_call(world, rec, result, names, victim, prefix, detail, gone=()):
    """The whole call is refused for an unsupported change: nothing removed, every folder refused, the victim named."""
    reason = result.refusal
    assert reason == f"{prefix}: {victim}: {detail}", reason
    assert result.removed == () and result.kept == ()
    assert refused_map(result) == {n: reason for n in names}
    assert rec.removals() == []
    assert world.folder_names() == sorted(set(names) - set(gone))
    assert write_access(world) == ALL_FREE


def test_finding3_a_single_failed_recheck_before_either_of_two_removals_refuses_the_whole_call(world, rec, monkeypatch):
    world.finished("t_aaaa1111")
    world.finished("t_bbbb2222")
    state = fail_once(monkeypatch, sqlite3.OperationalError("database is locked"))
    rec.hook("after", "ls-files", arm(state), folder="t_bbbb2222")

    result = world.call()

    assert state["fired"] == 1
    assert_whole_call_refused(world, rec, result, ["t_aaaa1111", "t_bbbb2222"])
    assert result.refusal.startswith("board cannot be read: default: ")
    assert "database is locked" in result.refusal


def test_round3_finding1_a_board_read_that_fails_after_the_first_removal_started_never_happens(world, rec, monkeypatch):
    for name in NAMES3:
        world.finished(name)
    state = fail_once(monkeypatch, sqlite3.OperationalError("database is locked"))
    rec.hook("after", "worktree remove", arm(state), folder="t_aaaa1111")

    result = world.call()
    state["armed"] = False

    assert state["fired"] == 0, "no store is opened after the first removal"
    assert removed_names(result) == NAMES3
    assert result.kept == () and result.refused == () and result.refusal is None
    assert rec.removals() == NAMES3
    assert world.folder_names() == []
    assert write_access(world) == ALL_FREE


def test_round3_finding2_a_folder_that_disappears_while_the_first_removal_runs_is_refused_alone(world, rec):
    paths = {name: world.finished(name) for name in NAMES3}
    rec.hook("before", "worktree remove", lambda call: vanish(world, paths["t_cccc3333"]), folder="t_aaaa1111")

    result = world.call()

    assert result.refusal is None and result.kept == ()
    assert removed_names(result) == ["t_aaaa1111", "t_bbbb2222"]
    assert refused_map(result) == {"t_cccc3333": "not a linked worktree of the platform checkout"}
    assert rec.removals() == ["t_aaaa1111", "t_bbbb2222"]
    assert world.folder_names() == []


def test_point11b_a_git_removal_that_fails_keeps_one_folder_and_the_others_go_on_under_the_same_guard(world, rec):
    for name in NAMES3:
        world.finished(name)
    rec.fail("worktree remove", folder="t_aaaa1111", proc=subprocess.CompletedProcess([], 1, "", "fatal: refused by git"))
    seen = {}
    rec.hook("after", "worktree remove", lambda call: seen.update(held=write_access(world)), folder="t_aaaa1111")
    rec.hook("after", "ls-files", lambda call: seen.update(recheck=write_access(world)), folder="t_bbbb2222", nth=3)

    result = world.call()

    assert result.refusal is None and result.refused == ()
    assert kept_map(result) == {"t_aaaa1111": "git worktree remove failed: fatal: refused by git"}
    assert removed_names(result) == ["t_bbbb2222", "t_cccc3333"]
    assert seen == {"held": ALL_LOCKED, "recheck": ALL_LOCKED}, "the guard of the batch stays held after a failed removal"
    assert write_access(world) == ALL_FREE


@pytest.mark.parametrize("folder", ["t_bbbb2222", "t_cccc3333"], ids=["after-its-first-read", "before-the-guard"])
@pytest.mark.parametrize("change", ["status", "run"])
def test_finding2_a_status_or_run_change_before_the_guard_keeps_the_card(world, rec, folder, change):
    for name in NAMES3:
        world.finished(name)

    def alter(call):
        if change == "status":
            world.set_status("alpha", "t_bbbb2222", "blocked")
        else:
            world.run_row("alpha", "t_bbbb2222", None)

    rec.hook("after", "ls-files", alter, folder=folder)

    result = world.call()

    assert kept_map(result) == {"t_bbbb2222": "not finished" if change == "status" else "run open"}
    assert removed_names(result) == ["t_aaaa1111", "t_cccc3333"]
    assert rec.removals() == ["t_aaaa1111", "t_cccc3333"]
    assert world.folder_names() == ["t_bbbb2222"]


def test_finding2_the_guard_is_held_from_the_validation_until_the_last_removal(world, rec):
    for name in NAMES3:
        world.finished(name)
    seen = {}
    rec.hook("after", "ls-files", lambda call: seen.update({"first reads": write_access(world)}), folder="t_cccc3333")
    for name in NAMES3:
        rec.hook("after", "ls-files", lambda call, n=name: seen.update({("validation", n): write_access(world)}), folder=name, nth=2)
        rec.hook("after", "ls-files", lambda call, n=name: seen.update({("re-check", n): write_access(world)}), folder=name, nth=3)
        rec.hook("before", "worktree remove", lambda call, n=name: seen.update({("before", n): write_access(world)}), folder=name)
        rec.hook("after", "worktree remove", lambda call, n=name: seen.update({("after", n): write_access(world)}), folder=name)

    result = world.call()

    assert removed_names(result) == NAMES3
    assert seen["first reads"] == ALL_FREE, "the first read of every folder runs before the guard is taken"
    for name in NAMES3:
        assert seen[("validation", name)] == ALL_LOCKED, "board and git validation run under the guard"
        assert seen[("re-check", name)] == ALL_LOCKED
        assert seen[("before", name)] == ALL_LOCKED, "every board is locked when a removal starts"
        assert seen[("after", name)] == ALL_LOCKED, "and stays locked after it, until the last removal has returned"
    assert write_access(world) == ALL_FREE


def test_finding2_a_kernel_board_writer_cannot_change_the_card_while_the_worktree_is_removed(world, rec, monkeypatch):
    world.finished("t_aaaa1111")
    monkeypatch.setattr(kb, "_fence_consultation_timeout_seconds", lambda: 0.3)
    writer = kb.connect(board="alpha")
    attempts = []

    def rename(title):
        with kb.write_txn(writer):
            writer.execute("UPDATE tasks SET title = ? WHERE id = 't_aaaa1111'", (title,))

    def block(call):
        try:
            with kb.write_txn(writer):
                writer.execute("UPDATE tasks SET status = 'blocked' WHERE id = 't_aaaa1111'")
        except Exception as error:  # the writer must not get through
            attempts.append(error)
        else:
            attempts.append(None)

    try:
        rename("before the call")
        rec.hook("before", "worktree remove", block, folder="t_aaaa1111")

        result = world.call()

        rename("after the call")
        title, status = writer.execute("SELECT title, status FROM tasks WHERE id = 't_aaaa1111'").fetchone()
    finally:
        writer.close()

    assert removed_names(result) == ["t_aaaa1111"]
    assert len(attempts) == 1 and isinstance(attempts[0], (kb.BoardFenceClosedError, sqlite3.OperationalError)), attempts
    assert (title, status) == ("after the call", "done")


def test_finding2_a_kernel_writer_that_commits_before_the_guard_keeps_the_card(world, rec):
    for name in NAMES3:
        world.finished(name)
    writer = kb.connect(board="alpha")

    def block(call):
        with kb.write_txn(writer):
            writer.execute("UPDATE tasks SET status = 'blocked' WHERE id = 't_bbbb2222'")

    rec.hook("after", "ls-files", block, folder="t_cccc3333")
    try:
        result = world.call()
    finally:
        writer.close()

    assert kept_map(result) == {"t_bbbb2222": "not finished"}
    assert removed_names(result) == ["t_aaaa1111", "t_cccc3333"]
    assert rec.removals() == ["t_aaaa1111", "t_cccc3333"]
    assert world.folder_names() == ["t_bbbb2222"]


def test_finding2_the_guard_locks_every_board_under_the_worker_environment(world, rec, monkeypatch):
    world.finished("t_a0000001", board="alpha")
    world.finished("t_b0000002", board="beta")
    world.finished("t_d0000003", board="default")
    profile_home = world.root / "profiles" / "worker"
    profile_home.mkdir(parents=True)
    monkeypatch.delenv("HERMES_KANBAN_HOME", raising=False)
    monkeypatch.setenv("HERMES_HOME", str(profile_home))
    monkeypatch.setenv("HERMES_PROFILE", "worker")
    monkeypatch.setenv("HERMES_KANBAN_DB", str(world.store("alpha")))
    monkeypatch.setenv("HERMES_KANBAN_BOARD", "alpha")
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_a0000001")
    monkeypatch.setenv("HERMES_KANBAN_WORKSPACE", str(world.worktrees / "t_a0000001"))
    monkeypatch.setenv("HERMES_KANBAN_WORKSPACES_ROOT", str(world.root / "kanban" / "boards" / "alpha" / "workspaces"))
    assert kb.kanban_home() == world.root
    seen = []
    rec.hook("before", "worktree remove", lambda call: seen.append(write_access(world)), folder="t_a0000001")

    result = scw.remove_finished_worktrees(now=NOW)

    assert removed_names(result) == ["t_a0000001", "t_b0000002", "t_d0000003"]
    assert seen == [ALL_LOCKED]
    assert write_access(world) == ALL_FREE


@pytest.mark.parametrize("count", [1, 3])
def test_round3_the_order_of_calls_for_one_folder_is_size_roster_status_flags_remove(world, rec, monkeypatch, count):
    names = NAMES3[:count]
    for name in names:
        world.finished(name)
    faults = Faults(monkeypatch, world)
    trace_calls(monkeypatch, faults)

    result = world.call()

    assert removed_names(result) == names
    words = story(faults.timeline)
    first_size = words.index("size")
    removal = ["size", "git worktree list", "git status", "git ls-files", "board list", "git worktree remove"]
    assert words[first_size : first_size + 6 * count] == removal * count, "the gate sits between a last read and its removal"
    assert words[first_size + 6 * count :] == ["rw:close"] * len(STORES), "the guard is let go after the last removal"
    assert words.count("board list") == 2 + count, "one list for the first read, one for the guard, one per removal"
    before = words[:first_size]
    guard = before.index("rw:open")
    assert not any(w.startswith("rw:") or w == "size" for w in before[:guard]), "the first read takes no guard"
    assert before[:guard].count("git status") == count, "each folder is read once before the guard"
    assert before.count("board list") == 2 and before[0] == "board list", "one list for the whole first read"
    assert before[guard - 1] == "board list", "the guard is taken on a fresh list"
    validation = before[len(before) - 3 * count :]
    assert validation == ["git worktree list", "git status", "git ls-files"] * count, "validation: every folder, once"
    held = before[guard : len(before) - 3 * count]
    assert held and all(w.startswith("rw:") for w in held), "board validation is finished before any git read of it"
    assert held.count("rw:open") == held.count("rw:begin-immediate") == len(STORES)
    assert held.count("rw:query") == 3 * len(STORES) * count, "three card queries per store for every candidate"
    assert "rw:close" not in before and not any(w.startswith("ro:") for w in before[guard:])
    assert not any(event[0] == "sql" and event[3].startswith(("COMMIT", "END")) for event in faults.timeline)


def test_round3_finding4_the_second_read_before_the_guard_is_gone(world, rec, monkeypatch):
    for name in NAMES3:
        world.finished(name)
    faults = Faults(monkeypatch, world)
    trace_calls(monkeypatch, faults)

    world.call()

    words = story(faults.timeline)
    before_guard = words[: words.index("rw:open")]
    assert [w for w in before_guard if w.startswith("git")] == ["git worktree list", "git status", "git ls-files"] * 3
    assert collections.Counter(c.folder for c in rec.calls if c.sub == "status") == {n: 3 for n in NAMES3}
    assert collections.Counter(c.folder for c in rec.calls if c.sub == "worktree remove") == {n: 1 for n in NAMES3}


def test_finding2_one_query_helper_serves_the_read_only_reads_and_the_guarded_read(world, rec, monkeypatch):
    world.finished("t_aaaa1111")
    faults = Faults(monkeypatch, world)
    real = scw._query_card
    seen = []

    def spy(connection, card_id):
        seen.append((connection.board, connection.mode, card_id))
        return real(connection, card_id)

    monkeypatch.setattr(scw, "_query_card", spy)

    result = world.call()

    assert removed_names(result) == ["t_aaaa1111"]
    assert seen == [(b, "ro", "t_aaaa1111") for b in STORES] + [(b, "rw", "t_aaaa1111") for b in STORES]
    assert all(is_closed(connection) for connection in faults.connections)


@pytest.mark.parametrize("board", STORES)
@pytest.mark.parametrize("statement", ["BEGIN IMMEDIATE", "SELECT"])
def test_finding2_a_guard_connection_that_raises_refuses_the_call_and_releases_every_store(
    world, rec, monkeypatch, board, statement
):
    world.finished("t_aaaa1111")
    world.finished("t_bbbb2222", board="beta")
    faults = Faults(monkeypatch, world)
    faults.rules.append(
        lambda c, s: sqlite3.OperationalError("injected: database is locked")
        if (c.mode, c.board) == ("rw", board) and s.startswith(statement)
        else None
    )

    result = world.call()

    assert_whole_call_refused(world, rec, result, ["t_aaaa1111", "t_bbbb2222"])
    assert result.refusal.startswith(f"board cannot be read: {board}: ") and "injected" in result.refusal
    assert faults.rw() and all(is_closed(connection) for connection in faults.rw())
    assert not any(event[0] == "sql" and event[3].startswith(("COMMIT", "END")) for event in faults.timeline)
    assert write_access(world) == ALL_FREE


def test_finding2_the_guard_is_taken_once_for_the_batch_and_never_again(world, rec, monkeypatch):
    for name in NAMES3:
        world.finished(name)
    faults = Faults(monkeypatch, world)

    result = world.call()

    assert removed_names(result) == NAMES3
    assert [c.board for c in faults.rw()] == list(STORES), "one read-write connection per store, opened once"
    assert sum(1 for e in faults.timeline if e[0] == "sql" and e[3] == "BEGIN IMMEDIATE") == len(STORES)
    assert all(is_closed(connection) for connection in faults.rw())
    assert write_access(world) == ALL_FREE


def test_finding2_a_board_locked_by_another_writer_refuses_the_call_and_the_next_call_goes_through(
    world, rec, monkeypatch
):
    world.finished("t_aaaa1111")
    world.finished("t_bbbb2222", board="beta")
    monkeypatch.setattr(scw, "_GUARD_TIMEOUT", 0.2)
    holder = sqlite3.connect(str(world.store("beta")), isolation_level=None)
    rec.hook("after", "ls-files", lambda call: holder.execute("BEGIN IMMEDIATE"), folder="t_bbbb2222")
    try:
        result = world.call()
        held = write_access(world)
    finally:
        holder.close()

    assert_whole_call_refused(world, rec, result, ["t_aaaa1111", "t_bbbb2222"])
    assert result.refusal.startswith("board cannot be read: beta: ") and "locked" in result.refusal
    assert held == {"default": True, "alpha": True, "beta": False, "gamma": True}

    again = world.call()

    assert removed_names(again) == ["t_aaaa1111", "t_bbbb2222"]


@pytest.mark.parametrize("board", ["default", "alpha", "gamma"])
@pytest.mark.parametrize("how", BREAKAGES)
def test_finding2_a_board_that_breaks_after_the_first_read_refuses_before_any_removal(world, rec, board, how):
    world.finished("t_aaaa1111", board="beta")
    world.finished("t_bbbb2222", board="default" if board != "default" else "beta")
    rec.hook("after", "ls-files", lambda call: break_store(world, board, how), folder="t_bbbb2222")

    result = world.call()

    assert_whole_call_refused(world, rec, result, ["t_aaaa1111", "t_bbbb2222"])
    assert result.refusal.startswith(f"board cannot be read: {board}: ")


@pytest.mark.parametrize("board", STORES)
def test_round4_a_store_that_goes_missing_after_the_first_removal_stops_the_batch(world, rec, board):
    for name in NAMES3:
        world.finished(name, board="beta" if board != "beta" else "gamma")
    branches = world.branches()
    rec.hook("after", "worktree remove", lambda call: break_store(world, board, "missing-store"), folder="t_aaaa1111")

    result = world.call()

    reason = f"{BOARDS_CHANGED}: board replaced: {board}"
    assert removed_names(result) == ["t_aaaa1111"]
    assert result.kept == () and result.refusal is None
    assert refused_map(result) == {"t_bbbb2222": reason, "t_cccc3333": reason}
    assert rec.removals() == ["t_aaaa1111"]
    assert world.folder_names() == ["t_bbbb2222", "t_cccc3333"]
    assert world.branches() == branches, "no branch is deleted"


def test_finding2_a_board_list_that_fails_when_the_guard_is_taken_refuses(world, rec, monkeypatch):
    for name in NAMES3:
        world.finished(name)

    def break_list(call):
        def list_boards(*args, **kwargs):
            raise OSError(errno.EIO, "input/output failure")

        monkeypatch.setattr(kb, "list_boards", list_boards)

    rec.hook("after", "ls-files", break_list, folder="t_cccc3333")

    result = world.call()

    assert result.refusal is not None and "input/output failure" in result.refusal
    assert_whole_call_refused(world, rec, result, NAMES3)


def test_round4_the_board_list_is_read_before_every_removal(world, rec, monkeypatch):
    for name in NAMES3:
        world.finished(name)
    real = kb.list_boards
    listed = []

    def counting(*args, **kwargs):
        listed.append(len(rec.removals()))
        return real(*args, **kwargs)

    monkeypatch.setattr(kb, "list_boards", counting)

    result = world.call()

    assert removed_names(result) == NAMES3
    assert result.kept == () and result.refused == () and result.refusal is None
    assert listed == [0, 0, 0, 1, 2], "the first read, the guard, and the gate before each of the three removals"


def test_round4_a_board_list_that_fails_after_the_first_removal_stops_the_batch(world, rec, monkeypatch):
    for name in NAMES3:
        world.finished(name)
    listed = []

    def break_list(call):
        def list_boards(*args, **kwargs):
            listed.append(1)
            raise OSError(errno.EIO, "input/output failure")

        monkeypatch.setattr(kb, "list_boards", list_boards)

    rec.hook("after", "worktree remove", break_list, folder="t_aaaa1111")

    result = world.call()

    reason = "board cannot be read: (board list): OSError: [Errno 5] input/output failure"
    assert listed == [1], "the gate reads the list once, and the batch stops there"
    assert removed_names(result) == ["t_aaaa1111"]
    assert result.kept == () and result.refusal is None
    assert refused_map(result) == {"t_bbbb2222": reason, "t_cccc3333": reason}
    assert rec.removals() == ["t_aaaa1111"]
    assert world.folder_names() == ["t_bbbb2222", "t_cccc3333"]


def test_finding2_the_guard_is_released_when_an_unexpected_error_propagates_from_the_removal(world, rec):
    world.finished("t_aaaa1111")
    rec.fail("worktree remove", exc=ValueError("not on the closed list"))

    with pytest.raises(ValueError, match="not on the closed list"):
        world.call()

    assert write_access(world) == ALL_FREE
    assert world.folder_names() == ["t_aaaa1111"]


# --------------------------------------------------------------------------
# point 17: event names, worker environment
# --------------------------------------------------------------------------


def test_event_names_match_delivery_code():
    assert scw._EVENT_MERGED == f"delivery_{kanban_delivery._MERGED}"
    assert scw._EVENT_REPLACED == f"delivery_{kanban_delivery._REPLACED}"
    closed_outside = f"delivery_{kanban_delivery._CLOSED_OUTSIDE}"
    assert closed_outside not in (scw._EVENT_MERGED, scw._EVENT_REPLACED)


def test_point7b_events_written_by_the_delivery_code_decide(world):
    merged = f"delivery_{kanban_delivery._MERGED}"
    replaced = f"delivery_{kanban_delivery._REPLACED}"
    closed_outside = f"delivery_{kanban_delivery._CLOSED_OUTSIDE}"
    world.finished("t_aaaa1111", events=[merged])
    world.finished("t_bbbb2222", events=[replaced])
    world.finished("t_cccc3333", events=[closed_outside])
    world.finished("t_dddd4444", events=[closed_outside, merged])

    result = world.call()

    assert removed_names(result) == ["t_aaaa1111", "t_bbbb2222", "t_dddd4444"]
    assert kept_map(result) == {"t_cccc3333": "not delivered"}


def independent_removal_expectation(world) -> list[str]:
    """Folders that name a finished card found on exactly one store (raw sqlite, raw listing)."""
    stores = [world.root / "kanban.db", *sorted(world.root.glob("kanban/boards/*/kanban.db"))]
    seen = collections.Counter()
    finished = set()
    for store in stores:
        con = sqlite3.connect(f"file:{store}?mode=ro", uri=True)
        try:
            for card_id, status in con.execute("SELECT id, status FROM tasks"):
                seen[card_id] += 1
                if status in ("done", "archived"):
                    finished.add(card_id)
        finally:
            con.close()
    on_disk = sorted(e.name for e in os.scandir(world.worktrees) if e.is_dir())
    return [name for name in on_disk if seen[name] == 1 and name in finished]


def test_point17_reads_every_board_under_the_worker_environment(world, monkeypatch):
    world.finished("t_a0000001", board="alpha")
    world.finished("t_b0000002", board="beta")
    world.finished("t_d0000003", board="default")
    world.finished("t_e0000004", board="beta")
    world.card("gamma", "t_e0000004", events=["delivery_merged"])
    expected = independent_removal_expectation(world)

    profile_home = world.root / "profiles" / "worker"
    profile_home.mkdir(parents=True)
    monkeypatch.delenv("HERMES_KANBAN_HOME", raising=False)
    monkeypatch.setenv("HERMES_HOME", str(profile_home))
    monkeypatch.setenv("HERMES_PROFILE", "worker")
    monkeypatch.setenv("HERMES_KANBAN_DB", str(world.store("alpha")))
    monkeypatch.setenv("HERMES_KANBAN_BOARD", "alpha")
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_a0000001")
    monkeypatch.setenv("HERMES_KANBAN_WORKSPACE", str(world.worktrees / "t_a0000001"))
    monkeypatch.setenv("HERMES_KANBAN_WORKSPACES_ROOT", str(world.root / "kanban" / "boards" / "alpha" / "workspaces"))
    assert kb.kanban_home() == world.root
    assert expected == ["t_a0000001", "t_b0000002", "t_d0000003"]

    result = scw.remove_finished_worktrees(now=NOW)

    assert len(result.removed) == len(expected) == 3
    assert removed_names(result) == expected
    assert kept_map(result) == {"t_e0000004": "unknown card"}
    assert result.refused == () and result.refusal is None
    assert world.folder_names() == ["t_e0000004"]


def test_point5_boards_are_read_without_the_kernel_openers_and_are_never_written(world, monkeypatch):
    world.finished("t_aaaa1111", board="alpha")
    world.finished("t_bbbb2222", board="default")
    world.finished("t_cccc3333", board="gamma", status="running")
    stores = [world.store(b) for b in ("default", *BOARDS)]

    def state():
        return {
            str(s): (hashlib.sha256(s.read_bytes()).hexdigest(), sorted(os.listdir(s.parent))) for s in stores
        }

    before = state()

    def refuse(*args, **kwargs):
        raise AssertionError("a kernel store opener was called")

    with monkeypatch.context() as patched:
        patched.setattr(kb, "connect", refuse)
        patched.setattr(kb, "init_db", refuse)
        result = world.call()

    assert removed_names(result) == ["t_aaaa1111", "t_bbbb2222"]
    assert kept_map(result) == {"t_cccc3333": "not finished"}
    assert state() == before


def test_point5_a_hermes_home_with_special_characters_in_its_path_is_read(world, template_root, tmp_path, monkeypatch):
    root = tmp_path / "ho me #1 ?x=%41 日本"
    shutil.copytree(template_root, root, symlinks=True)
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(root))
    odd = World(root)
    odd.finished("t_aaaa1111", board="alpha")
    odd.finished("t_bbbb2222", board="default")

    result = odd.call()

    assert removed_names(result) == ["t_aaaa1111", "t_bbbb2222"]
    assert odd.folder_names() == []


# --------------------------------------------------------------------------
# round 3: one guard for the batch, every board read before the first removal,
# the changes between the first read and the first removal judged by point 13
# --------------------------------------------------------------------------

VICTIMS = [pytest.param("t_aaaa1111", id="first"), pytest.param("t_cccc3333", id="later")]
POINTS = ["after-its-first-read", "before-the-guard", "guarded-read", "validation", "size-read"]
GATE_POINTS = [*POINTS, "gate"]
BEFORE_THE_GUARD = POINTS[:2]


def at_point(world, rec, monkeypatch, point, action, victim, names=NAMES3):
    """Run ``action`` once at one point of the stretch between the first read and the first removal.

    A board write can only commit at the two points before the guard is taken; a file or git change can
    happen at every point. The point "gate" is right after the last read of the tree of the first folder,
    the board gate being the very next step. The git points are the ends of a whole tree read (the status,
    the lists of Git and the read of the folder itself), so a change made there is met by the next read.
    """
    if point == "after-its-first-read":
        rec.hook("after", "tree read", lambda call: action(), folder=victim)
    elif point == "before-the-guard":
        rec.hook("after", "tree read", lambda call: action(), folder=names[-1])
    elif point == "guarded-read":
        Faults(monkeypatch, world).at_guarded_read(action, card=names[0])
    elif point == "validation":
        rec.hook("after", "tree read", lambda call: action(), folder=names[0], nth=2)
    elif point == "gate":
        rec.hook("after", "tree read", lambda call: action(), folder=names[0], nth=3)
    elif point == "size-read":
        real = scw._folder_bytes
        pending = [action]

        def sized(path):
            while pending:
                pending.pop()()
            return real(path)

        monkeypatch.setattr(scw, "_folder_bytes", sized)
    else:
        raise AssertionError(point)


def fail_next(rec, sub, failure):
    """The next call of ``sub`` fails as ``failure`` says (a ``READ_FAILURES`` value); the calls after it go on."""
    inner = rec.real

    def real(args, cwd):
        if parse_call(args, cwd).sub == sub:
            rec.real = inner
            if "exc" in failure:
                raise failure["exc"]
            return failure["proc"]
        return inner(args, cwd)

    rec.real = real


def holders_on(world, boards):
    """Foreign writers that hold the write lock of the given stores (kernel style: BEGIN IMMEDIATE)."""
    holders = []
    for board in boards:
        holder = sqlite3.connect(str(world.store(board)), isolation_level=None)
        holder.execute("BEGIN IMMEDIATE")
        holders.append(holder)
    return holders


# ---- finding 1: a board that cannot be read at any guarded read refuses the whole call ----

GUARDED_ERRORS = [
    pytest.param(sqlite3.OperationalError("database is locked"), id="locked"),
    pytest.param(sqlite3.DatabaseError("disk image is malformed"), id="malformed"),
    pytest.param(OSError(errno.EIO, "input/output failure"), id="oserror"),
]


@pytest.mark.parametrize("table", ["tasks", "task_events", "task_runs"])
@pytest.mark.parametrize("board", STORES)
@pytest.mark.parametrize("victim", ["t_aaaa1111", "t_bbbb2222"], ids=["first", "second"])
def test_round3_finding1_a_query_that_fails_on_the_guarded_read_of_a_candidate_refuses_the_whole_call(
    world, rec, monkeypatch, victim, board, table
):
    names = ["t_aaaa1111", "t_bbbb2222"]
    for name in names:
        world.finished(name)
    faults = Faults(monkeypatch, world)
    faults.rules.append(
        guarded_failure(victim, table, board=board, error=sqlite3.OperationalError(f"injected: {table} unreadable"))
    )

    result = world.call()

    assert_whole_call_refused(world, rec, result, names)
    assert result.refusal == f"board cannot be read: {board}: OperationalError: injected: {table} unreadable"
    assert faults.rw() and all(is_closed(connection) for connection in faults.rw())
    assert write_access(world) == ALL_FREE


@pytest.mark.parametrize("victim", NAMES3, ids=["first", "second", "third"])
def test_round3_finding1_a_failure_on_the_guarded_read_of_any_of_three_candidates_removes_nothing(
    world, rec, monkeypatch, victim
):
    for name in NAMES3:
        world.finished(name)
    Faults(monkeypatch, world).rules.append(guarded_failure(victim, "task_runs", board="gamma"))

    result = world.call()

    assert_whole_call_refused(world, rec, result, NAMES3)
    assert result.refusal == "board cannot be read: gamma: OperationalError: injected: task_runs cannot be read"


@pytest.mark.parametrize("error", GUARDED_ERRORS)
def test_round3_finding1_every_kind_of_failure_on_the_guarded_read_is_a_board_that_cannot_be_read(
    world, rec, monkeypatch, error
):
    names = ["t_aaaa1111", "t_bbbb2222"]
    for name in names:
        world.finished(name)
    Faults(monkeypatch, world).rules.append(guarded_failure("t_bbbb2222", "tasks", board="beta", error=error))

    result = world.call()

    assert_whole_call_refused(world, rec, result, names)
    assert result.refusal == f"board cannot be read: beta: {type(error).__name__}: {error}"


def test_round3_finding1_the_text_of_a_failing_read_is_kept_whole_with_multibyte_and_nul_characters(
    world, rec, monkeypatch
):
    names = ["t_aaaa1111", "t_bbbb2222"]
    for name in names:
        world.finished(name)
    error = sqlite3.OperationalError("injected 日本語 \x00 after the nul\nsecond line")
    Faults(monkeypatch, world).rules.append(guarded_failure("t_bbbb2222", "task_events", board="alpha", error=error))

    result = world.call()

    assert_whole_call_refused(world, rec, result, names)
    assert result.refusal == "board cannot be read: alpha: OperationalError: injected 日本語 \x00 after the nul\nsecond line"


def test_round3_finding1_a_whole_call_refusal_names_every_folder_also_the_ones_decided_in_the_first_read(
    world, rec, monkeypatch
):
    world.finished("t_aaaa1111")
    world.finished("t_bbbb2222")
    world.finished("t_cccc3333", status="blocked")
    (world.worktrees / "notes").mkdir()
    (world.worktrees / "t_dddd4444").mkdir()
    Faults(monkeypatch, world).rules.append(guarded_failure("t_bbbb2222", "task_runs", board="default"))

    result = world.call()

    assert_whole_call_refused(world, rec, result, ["notes", "t_aaaa1111", "t_bbbb2222", "t_cccc3333", "t_dddd4444"])


OPEN_ERRORS = [
    pytest.param(sqlite3.OperationalError("unable to open database file"), id="cannot-open"),
    pytest.param(OSError(errno.EMFILE, "too many open files"), id="too-many-files"),
    pytest.param(PermissionError(errno.EACCES, "permission denied"), id="permission"),
]


@pytest.mark.parametrize("error", OPEN_ERRORS)
@pytest.mark.parametrize("board", STORES)
def test_round3_finding1_a_store_that_cannot_be_opened_for_the_guard_refuses_the_whole_call(
    world, rec, monkeypatch, board, error
):
    names = ["t_aaaa1111", "t_bbbb2222"]
    for name in names:
        world.finished(name)
    faults = Faults(monkeypatch, world)
    faults.open_rules.append(lambda b, mode: error if (b, mode) == (board, "rw") else None)

    result = world.call()

    assert_whole_call_refused(world, rec, result, names)
    assert result.refusal == f"board cannot be read: {board}: {type(error).__name__}: {error}"
    assert [c.board for c in faults.rw()] == list(STORES[: STORES.index(board)])
    assert all(is_closed(connection) for connection in faults.rw())
    assert write_access(world) == ALL_FREE


@pytest.mark.parametrize("board", STORES)
def test_round3_finding1_a_store_that_is_locked_by_another_writer_for_the_whole_call_refuses_the_whole_call(
    world, rec, monkeypatch, board
):
    names = ["t_aaaa1111", "t_bbbb2222"]
    for name in names:
        world.finished(name)
    monkeypatch.setattr(scw, "_GUARD_TIMEOUT", 0.2)
    (holder,) = holders_on(world, [board])
    try:
        result = world.call()
    finally:
        holder.close()

    assert_whole_call_refused(world, rec, result, names)
    assert result.refusal.startswith(f"board cannot be read: {board}: OperationalError: ") and "locked" in result.refusal
    assert write_access(world) == ALL_FREE
    assert removed_names(world.call()) == names


@pytest.mark.parametrize("board", STORES)
def test_round3_finding1_a_store_that_goes_missing_after_the_first_read_refuses_the_whole_call(world, rec, board):
    names = ["t_aaaa1111", "t_bbbb2222"]
    for name in names:
        world.finished(name, board="beta" if board != "beta" else "gamma")
    rec.hook("after", "ls-files", lambda call: break_store(world, board, "missing-store"), folder="t_bbbb2222")

    result = world.call()

    assert_whole_call_refused(world, rec, result, names)
    assert result.refusal.startswith(f"board cannot be read: {board}: ")
    assert not world.store(board).exists()


def test_round3_finding1_a_read_that_raises_something_outside_the_closed_list_propagates_and_lets_go_of_the_guard(
    world, rec, monkeypatch
):
    for name in ("t_aaaa1111", "t_bbbb2222"):
        world.finished(name)
    faults = Faults(monkeypatch, world)
    faults.rules.append(guarded_failure("t_bbbb2222", "tasks", error=ValueError("not on the closed list")))

    with pytest.raises(ValueError, match="not on the closed list"):
        world.call()

    assert rec.removals() == [] and world.folder_names() == ["t_aaaa1111", "t_bbbb2222"]
    assert all(is_closed(connection) for connection in faults.rw())
    assert write_access(world) == ALL_FREE


# ---- finding 1: when the guard is taken, what it covers, and what a call without a candidate does ----


def test_round3_finding1_every_board_is_locked_before_the_first_card_is_read_through_the_guard(
    world, rec, monkeypatch
):
    for name in NAMES3:
        world.finished(name)
    seen = {}
    faults = Faults(monkeypatch, world)
    faults.at_guarded_read(lambda: seen.update(first=write_access(world)), card="t_aaaa1111")
    faults.at_guarded_read(lambda: seen.update(last=write_access(world)), card="t_cccc3333")

    result = world.call()

    assert removed_names(result) == NAMES3
    assert seen == {"first": ALL_LOCKED, "last": ALL_LOCKED}


def test_round3_finding1_a_call_without_a_candidate_takes_no_guard(world, rec, monkeypatch):
    world.finished("t_aaaa1111", status="running", open_run=True)
    world.finished("t_bbbb2222", events=("delivery_closed_outside",))
    world.card("alpha", "t_cccc3333", events=["delivery_merged"])
    (world.worktrees / "t_cccc3333").mkdir()
    (world.worktrees / "notes").mkdir()
    faults = Faults(monkeypatch, world)

    result = world.call()

    assert kept_map(result) == {"notes": "name is not a card id", "t_aaaa1111": "not finished", "t_bbbb2222": "not delivered"}
    assert refused_map(result) == {"t_cccc3333": "not a linked worktree of the platform checkout"}
    assert result.removed == () and result.refusal is None
    assert faults.connections and {c.mode for c in faults.connections} == {"ro"}
    assert not any(e[0] == "open" and e[2] == "rw" for e in faults.timeline)
    assert not any(e[0] == "sql" and e[3] == "BEGIN IMMEDIATE" for e in faults.timeline)


def test_round3_finding1_a_call_without_a_candidate_does_not_wait_for_a_writer_that_holds_every_board(
    world, rec, monkeypatch
):
    world.finished("t_aaaa1111", status="blocked")
    monkeypatch.setattr(scw, "_GUARD_TIMEOUT", 0.2)
    holders = holders_on(world, STORES)
    try:
        result = world.call()
    finally:
        for holder in holders:
            holder.close()

    assert kept_map(result) == {"t_aaaa1111": "not finished"}
    assert result.removed == () and result.refused == () and result.refusal is None


# ---- finding 2: a candidate that a foreign git actor removes or replaces ----

WHOLE = "worktree list changed during the call"
CARD_CHANGED = "card changed during the call"
TREE_CHANGED = "tree changed during the call"
BOARDS_CHANGED = "board list changed during the call"
NOT_LINKED = "not a linked worktree of the platform checkout"


@pytest.mark.parametrize("point", POINTS)
@pytest.mark.parametrize("victim", VICTIMS)
def test_round3_finding2_a_candidate_that_a_foreign_git_actor_removes_refuses_the_whole_call(
    world, rec, monkeypatch, victim, point
):
    paths = {name: world.finished(name) for name in NAMES3}
    at_point(world, rec, monkeypatch, point, lambda: vanish(world, paths[victim]), victim)

    result = world.call()

    assert_changed_during_the_call(world, rec, result, NAMES3, victim, WHOLE, NOT_LINKED, gone=[victim])
    assert all(paths[name].is_dir() for name in NAMES3 if name != victim)
    assert world.branches() == sorted("kanban/" + name for name in NAMES3) + ["main"]


def deleted_from_disk(world, paths, victim):
    shutil.rmtree(paths[victim])


def replaced_by_a_plain_folder(world, paths, victim):
    vanish(world, paths[victim])
    paths[victim].mkdir()


def replaced_by_a_link_to_the_checkout(world, paths, victim):
    vanish(world, paths[victim])
    os.symlink(world.checkout, paths[victim])


def replaced_by_a_link_to_another_candidate(world, paths, victim):
    other = "t_bbbb2222"
    vanish(world, paths[victim])
    os.symlink(paths[other], paths[victim])


REPLACEMENTS = [
    pytest.param(deleted_from_disk, "folder no longer exists", True, id="deleted-from-disk-but-still-registered"),
    pytest.param(replaced_by_a_plain_folder, NOT_LINKED, False, id="replaced-by-a-plain-folder"),
    pytest.param(replaced_by_a_link_to_the_checkout, "is the checkout itself", False, id="replaced-by-a-link-to-the-checkout"),
    pytest.param(
        replaced_by_a_link_to_another_candidate, "is a symbolic link", False, id="replaced-by-a-link-to-another-candidate"
    ),
]


@pytest.mark.parametrize(("replace", "detail", "is_gone"), REPLACEMENTS)
@pytest.mark.parametrize("point", POINTS)
@pytest.mark.parametrize("victim", VICTIMS)
def test_round3_finding2_a_candidate_that_is_replaced_after_the_first_read_refuses_the_whole_call(
    world, rec, monkeypatch, victim, point, replace, detail, is_gone
):
    paths = {name: world.finished(name) for name in NAMES3}
    at_point(world, rec, monkeypatch, point, lambda: replace(world, paths, victim), victim)

    result = world.call()

    assert_changed_during_the_call(world, rec, result, NAMES3, victim, WHOLE, detail, gone=[victim] if is_gone else [])
    assert all(paths[name].exists() or paths[name].is_symlink() for name in NAMES3 if name != victim or not is_gone)


def test_round3_finding2_a_candidate_that_is_removed_after_the_first_removal_started_is_refused_alone(world, rec):
    paths = {name: world.finished(name) for name in NAMES3}
    rec.hook("after", "worktree remove", lambda call: vanish(world, paths["t_bbbb2222"]), folder="t_aaaa1111")

    result = world.call()

    assert removed_names(result) == ["t_aaaa1111", "t_cccc3333"]
    assert refused_map(result) == {"t_bbbb2222": NOT_LINKED}
    assert result.kept == () and result.refusal is None
    assert rec.removals() == ["t_aaaa1111", "t_cccc3333"]


def test_round3_finding2_the_first_removal_has_started_when_its_command_fails_too(world, rec):
    paths = {name: world.finished(name) for name in NAMES3}
    rec.fail("worktree remove", folder="t_aaaa1111", proc=subprocess.CompletedProcess([], 1, "", "fatal: refused by git"))
    rec.hook("after", "worktree remove", lambda call: vanish(world, paths["t_bbbb2222"]), folder="t_aaaa1111")

    result = world.call()

    assert kept_map(result) == {"t_aaaa1111": "git worktree remove failed: fatal: refused by git"}
    assert refused_map(result) == {"t_bbbb2222": NOT_LINKED}
    assert removed_names(result) == ["t_cccc3333"]
    assert result.refusal is None
    assert world.folder_names() == ["t_aaaa1111"]


@pytest.mark.parametrize("change", ["removed-by-a-foreign-actor", "made-dirty", "card-became-eligible"])
def test_round3_finding2_a_folder_that_the_first_read_kept_is_not_read_again(world, rec, monkeypatch, change):
    paths = {
        "t_aaaa1111": world.finished("t_aaaa1111"),
        "t_bbbb2222": world.finished("t_bbbb2222", status="blocked"),
        "t_cccc3333": world.finished("t_cccc3333"),
    }
    actions = {
        "removed-by-a-foreign-actor": lambda: vanish(world, paths["t_bbbb2222"]),
        "made-dirty": lambda: make_dirty(paths["t_bbbb2222"], "untracked"),
        "card-became-eligible": lambda: world.set_status("alpha", "t_bbbb2222", "done"),
    }
    at_point(world, rec, monkeypatch, "before-the-guard", actions[change], "t_bbbb2222")

    result = world.call()

    assert removed_names(result) == ["t_aaaa1111", "t_cccc3333"]
    assert kept_map(result) == {"t_bbbb2222": "not finished"}
    assert result.refused == () and result.refusal is None
    assert rec.removals() == ["t_aaaa1111", "t_cccc3333"]
    assert paths["t_bbbb2222"].exists() == (change != "removed-by-a-foreign-actor")


# ---- finding 2: the card of a candidate changes after the first read (point 13: unsupported orders) ----

DELIVERY_EVENTS = [
    pytest.param("delivery_closed_outside", id="closed-outside"),
    pytest.param("delivery_merged", id="the-same-kind-again"),
    pytest.param("delivery_日本語", id="multibyte-kind"),
    pytest.param("delivery_\0nul", id="kind-with-a-nul"),
]


@pytest.mark.parametrize("point", BEFORE_THE_GUARD)
@pytest.mark.parametrize("victim", VICTIMS)
@pytest.mark.parametrize("kind", DELIVERY_EVENTS)
def test_round3_finding2_a_delivery_event_written_after_the_first_read_refuses_the_whole_call(
    world, rec, monkeypatch, kind, victim, point
):
    for name in NAMES3:
        world.finished(name)
    at_point(world, rec, monkeypatch, point, lambda: world.event("alpha", victim, kind), victim)

    result = world.call()

    assert_changed_during_the_call(world, rec, result, NAMES3, victim, CARD_CHANGED, "last delivery event changed")


@pytest.mark.parametrize("kind", ["commented", "Delivery_merged", "deliver_merged", " delivery_merged", ""])
def test_round3_finding2_an_event_that_is_no_delivery_event_is_no_change(world, rec, monkeypatch, kind):
    for name in NAMES3:
        world.finished(name)
    at_point(world, rec, monkeypatch, "before-the-guard", lambda: world.event("alpha", "t_bbbb2222", kind), "t_bbbb2222")

    result = world.call()

    assert removed_names(result) == NAMES3
    assert result.kept == () and result.refused == () and result.refusal is None


def test_round3_finding2_a_first_delivery_event_on_a_card_that_had_none_refuses_the_whole_call(world, rec, monkeypatch):
    for name in NAMES3:
        world.finished(name, events=())
    at_point(
        world, rec, monkeypatch, "before-the-guard", lambda: world.event("alpha", "t_bbbb2222", "delivery_merged"), "t_bbbb2222"
    )

    result = world.call()

    assert_changed_during_the_call(world, rec, result, NAMES3, "t_bbbb2222", CARD_CHANGED, "last delivery event changed")


@pytest.mark.parametrize("point", BEFORE_THE_GUARD)
@pytest.mark.parametrize("victim", VICTIMS)
@pytest.mark.parametrize(("board", "copy_status"), [("default", "done"), ("beta", "done"), ("gamma", "todo"), ("beta", "archived")])
def test_round3_finding2_the_same_card_on_a_second_board_after_the_first_read_refuses_the_whole_call(
    world, rec, monkeypatch, board, copy_status, victim, point
):
    for name in NAMES3:
        world.finished(name)
    at_point(
        world,
        rec,
        monkeypatch,
        point,
        lambda: world.card(board, victim, status=copy_status, events=["delivery_merged"]),
        victim,
    )

    result = world.call()

    assert_changed_during_the_call(world, rec, result, NAMES3, victim, CARD_CHANGED, "found on 2 boards")


def test_round3_finding2_the_same_card_on_every_other_board_after_the_first_read_refuses_the_whole_call(
    world, rec, monkeypatch
):
    for name in NAMES3:
        world.finished(name)

    def copy_everywhere():
        for board in ("default", "beta", "gamma"):
            world.card(board, "t_bbbb2222", events=["delivery_merged"])

    at_point(world, rec, monkeypatch, "before-the-guard", copy_everywhere, "t_bbbb2222")

    result = world.call()

    assert_changed_during_the_call(world, rec, result, NAMES3, "t_bbbb2222", CARD_CHANGED, "found on 4 boards")


@pytest.mark.parametrize("point", BEFORE_THE_GUARD)
@pytest.mark.parametrize("victim", VICTIMS)
def test_round3_finding2_a_card_that_is_on_no_board_any_more_refuses_the_whole_call(
    world, rec, monkeypatch, victim, point
):
    for name in NAMES3:
        world.finished(name)
    at_point(world, rec, monkeypatch, point, lambda: world.sql("alpha", "DELETE FROM tasks WHERE id = ?", (victim,)), victim)

    result = world.call()

    assert_changed_during_the_call(world, rec, result, NAMES3, victim, CARD_CHANGED, "found on no board")


# ---- finding 2: a tree made dirty after the first read ----

WHOLE_PAIRS = [
    pytest.param(victim, point, id=f"{label}-{point}")
    for victim, label in (("t_aaaa1111", "first"), ("t_cccc3333", "later"))
    for point in POINTS
    if (victim, point) != ("t_cccc3333", "size-read")
]


@pytest.mark.parametrize("how", DIRTY_KINDS)
@pytest.mark.parametrize("victim", VICTIMS)
def test_round3_finding2_a_tree_made_dirty_after_the_first_read_refuses_the_whole_call(
    world, rec, monkeypatch, victim, how
):
    paths = {name: world.finished(name) for name in NAMES3}
    at_point(world, rec, monkeypatch, "before-the-guard", lambda: make_dirty(paths[victim], how), victim)

    result = world.call()

    assert_changed_during_the_call(world, rec, result, NAMES3, victim, TREE_CHANGED, "unsaved changes")
    assert all(path.is_dir() for path in paths.values())


@pytest.mark.parametrize(("victim", "point"), WHOLE_PAIRS)
def test_round3_finding2_an_untracked_file_at_every_point_before_the_first_removal_refuses_the_whole_call(
    world, rec, monkeypatch, victim, point
):
    paths = {name: world.finished(name) for name in NAMES3}
    at_point(world, rec, monkeypatch, point, lambda: make_dirty(paths[victim], "untracked"), victim)

    result = world.call()

    assert_changed_during_the_call(world, rec, result, NAMES3, victim, TREE_CHANGED, "unsaved changes")
    assert (paths[victim] / "scratch.txt").is_file()


def test_round3_finding2_a_later_candidate_that_changes_after_its_validation_is_kept_alone_when_a_removal_started(
    world, rec, monkeypatch
):
    paths = {name: world.finished(name) for name in NAMES3}
    at_point(world, rec, monkeypatch, "size-read", lambda: make_dirty(paths["t_cccc3333"], "untracked"), "t_cccc3333")

    result = world.call()

    assert removed_names(result) == ["t_aaaa1111", "t_bbbb2222"]
    assert kept_map(result) == {"t_cccc3333": "unsaved changes"}
    assert result.refused == () and result.refusal is None
    assert rec.removals() == ["t_aaaa1111", "t_bbbb2222"]
    assert (paths["t_cccc3333"] / "scratch.txt").is_file()


# ---- finding 2: a supported change never hides an unsupported one ----


def run_and_delivery(world, paths, victim):
    world.run_row("alpha", victim, None)
    world.event("alpha", victim, "delivery_closed_outside")


def status_and_delivery(world, paths, victim):
    world.set_status("alpha", victim, "blocked")
    world.event("alpha", victim, "delivery_replaced")


def archived_and_second_board(world, paths, victim):
    world.set_status("alpha", victim, "archived")
    world.card("beta", victim, events=["delivery_merged"])


def run_and_dirty_tree(world, paths, victim):
    world.run_row("alpha", victim, None)
    make_dirty(paths[victim], "modified")


def status_and_dirty_tree(world, paths, victim):
    world.set_status("alpha", victim, "blocked")
    make_dirty(paths[victim], "untracked")


def archived_and_vanished(world, paths, victim):
    world.set_status("alpha", victim, "archived")
    vanish(world, paths[victim])


def run_and_replaced_by_a_link(world, paths, victim):
    world.run_row("alpha", victim, None)
    replaced_by_a_link_to_the_checkout(world, paths, victim)


COMBINATIONS = [
    pytest.param(run_and_delivery, CARD_CHANGED, "last delivery event changed", id="run-and-delivery-event"),
    pytest.param(status_and_delivery, CARD_CHANGED, "last delivery event changed", id="status-and-delivery-event"),
    pytest.param(archived_and_second_board, CARD_CHANGED, "found on 2 boards", id="archived-and-second-board"),
    pytest.param(run_and_dirty_tree, TREE_CHANGED, "unsaved changes", id="run-and-dirty-tree"),
    pytest.param(status_and_dirty_tree, TREE_CHANGED, "unsaved changes", id="status-and-dirty-tree"),
    pytest.param(archived_and_vanished, WHOLE, NOT_LINKED, id="archived-and-vanished"),
    pytest.param(run_and_replaced_by_a_link, WHOLE, "is the checkout itself", id="run-and-replaced-by-a-link"),
]


@pytest.mark.parametrize(("change", "prefix", "detail"), COMBINATIONS)
@pytest.mark.parametrize("victim", VICTIMS)
def test_round3_finding2_a_supported_and_an_unsupported_change_on_the_same_card_refuse_the_whole_call(
    world, rec, monkeypatch, victim, change, prefix, detail
):
    paths = {name: world.finished(name) for name in NAMES3}
    at_point(world, rec, monkeypatch, "before-the-guard", lambda: change(world, paths, victim), victim)

    result = world.call()

    assert_changed_during_the_call(world, rec, result, NAMES3, victim, prefix, detail, gone=[victim] if detail == NOT_LINKED else [])


def test_round3_finding2_a_supported_change_on_one_card_and_an_unsupported_change_on_another_refuse_the_whole_call(
    world, rec, monkeypatch
):
    for name in NAMES3:
        world.finished(name)

    def both():
        world.run_row("alpha", "t_aaaa1111", None)
        world.event("alpha", "t_cccc3333", "delivery_closed_outside")

    at_point(world, rec, monkeypatch, "before-the-guard", both, "t_cccc3333")

    result = world.call()

    assert_changed_during_the_call(world, rec, result, NAMES3, "t_cccc3333", CARD_CHANGED, "last delivery event changed")


def test_round3_finding2_supported_changes_on_several_cards_keep_those_cards_and_the_rest_goes_on(world, rec, monkeypatch):
    names = NAMES3 + ["t_dddd4444"]
    for name in names:
        world.finished(name)

    def changes():
        archive_through_the_kernel("alpha", "t_aaaa1111")
        world.run_row("alpha", "t_bbbb2222", None)
        world.set_status("alpha", "t_dddd4444", "blocked")

    at_point(world, rec, monkeypatch, "before-the-guard", changes, "t_dddd4444", names=names)

    result = world.call()

    assert kept_map(result) == {"t_aaaa1111": "card status changed", "t_bbbb2222": "run open", "t_dddd4444": "not finished"}
    assert removed_names(result) == ["t_cccc3333"]
    assert result.refused == () and result.refusal is None
    assert rec.removals() == ["t_cccc3333"]
    assert world.folder_names() == ["t_aaaa1111", "t_bbbb2222", "t_dddd4444"]


@pytest.mark.parametrize("how", ["deleted", "rewritten-to-another-delivery-kind", "rewritten-to-a-plain-kind"])
@pytest.mark.parametrize("victim", VICTIMS)
def test_round3_finding2_a_delivery_event_that_is_deleted_or_rewritten_after_the_first_read_refuses_the_whole_call(
    world, rec, monkeypatch, victim, how
):
    for name in NAMES3:
        world.finished(name)
    statements = {
        "deleted": "DELETE FROM task_events WHERE task_id = ?",
        "rewritten-to-another-delivery-kind": "UPDATE task_events SET kind = 'delivery_replaced' WHERE task_id = ?",
        "rewritten-to-a-plain-kind": "UPDATE task_events SET kind = 'commented' WHERE task_id = ?",
    }
    at_point(world, rec, monkeypatch, "before-the-guard", lambda: world.sql("alpha", statements[how], (victim,)), victim)

    result = world.call()

    assert_changed_during_the_call(world, rec, result, NAMES3, victim, CARD_CHANGED, "last delivery event changed")


def test_round3_finding2_a_board_that_is_created_after_the_first_read_is_read_when_the_guard_is_taken(world, rec, monkeypatch):
    for name in NAMES3:
        world.finished(name)

    def a_fourth_board_with_a_copy():
        kb.create_board("delta")
        world.card("delta", "t_bbbb2222", events=["delivery_merged"])

    at_point(world, rec, monkeypatch, "before-the-guard", a_fourth_board_with_a_copy, "t_bbbb2222")

    result = world.call()

    reason = result.refusal
    assert reason == f"{CARD_CHANGED}: t_bbbb2222: found on 2 boards"
    assert refused_map(result) == {name: reason for name in NAMES3}
    assert result.removed == () and result.kept == () and rec.removals() == []
    assert can_write(world, "delta"), "the store of the new board was locked by the guard, and is free again"


def test_round4_an_empty_board_that_is_created_after_the_first_read_refuses_the_whole_call(world, rec, monkeypatch):
    for name in NAMES3:
        world.finished(name)
    at_point(world, rec, monkeypatch, "before-the-guard", lambda: kb.create_board("delta"), "t_cccc3333")

    result = world.call()

    assert result.refusal == f"{BOARDS_CHANGED}: board added: delta"
    assert_whole_call_refused(world, rec, result, NAMES3, prefix=BOARDS_CHANGED)
    assert can_write(world, "delta"), "the store of the new board was locked by the guard, and is free again"


def test_round3_finding2_a_whole_call_refusal_names_every_folder_also_the_ones_the_first_read_kept(world, rec, monkeypatch):
    world.finished("t_aaaa1111")
    world.finished("t_bbbb2222", status="blocked")
    world.finished("t_cccc3333")
    (world.worktrees / "notes").mkdir()
    at_point(
        world, rec, monkeypatch, "before-the-guard", lambda: world.event("alpha", "t_cccc3333", "delivery_closed_outside"), "t_cccc3333"
    )

    result = world.call()

    reason = result.refusal
    assert reason == f"{CARD_CHANGED}: t_cccc3333: last delivery event changed"
    assert refused_map(result) == {name: reason for name in ["notes", "t_aaaa1111", "t_bbbb2222", "t_cccc3333"]}
    assert result.removed == () and result.kept == ()
    assert rec.removals() == []
    assert world.folder_names() == ["notes", "t_aaaa1111", "t_bbbb2222", "t_cccc3333"]


# ---- finding 4: a change of status keeps the card, also to a status that still meets point 7b ----


def commit_in(path):
    (path / "work.txt").write_text("local work\n", encoding="utf-8")
    git(path, "add", "work.txt")
    git(path, "commit", "-q", "-m", "local work")


@pytest.mark.parametrize("point", BEFORE_THE_GUARD)
@pytest.mark.parametrize("victim", VICTIMS)
def test_round3_finding4_done_to_archived_by_the_real_kernel_keeps_the_worktree_and_the_others_go_on(
    world, rec, monkeypatch, victim, point
):
    paths = {name: world.finished(name) for name in NAMES3}
    commit_in(paths[victim])
    at_point(world, rec, monkeypatch, point, lambda: archive_through_the_kernel("alpha", victim), victim)

    result = world.call()

    others = sorted(set(NAMES3) - {victim})
    assert card_state(world, "alpha", victim)[0] == "archived"
    assert kept_map(result) == {victim: "card status changed"}
    assert removed_names(result) == others
    assert result.refused == () and result.refusal is None
    assert rec.removals() == others
    assert world.folder_names() == [victim]
    assert git(paths[victim], "log", "-1", "--format=%s").strip() == "local work"
    assert "kanban/" + victim in world.branches()


STATUS_CHANGES = [
    pytest.param("done", "archived", "card status changed", id="done-to-archived"),
    pytest.param("archived", "done", "card status changed", id="archived-to-done"),
    pytest.param("done", "blocked", "not finished", id="done-to-blocked"),
    pytest.param("done", "todo", "not finished", id="done-to-todo"),
    pytest.param("archived", "running", "not finished", id="archived-to-running"),
    pytest.param("done", "", "not finished", id="done-to-empty"),
    pytest.param("done", "完了", "not finished", id="done-to-multibyte"),
    pytest.param("done", "done\0", "not finished", id="done-to-a-text-with-a-nul"),
    pytest.param("done", "Done", "not finished", id="done-to-another-case"),
    pytest.param("archived", "archived ", "not finished", id="archived-to-a-text-with-a-space"),
]


@pytest.mark.parametrize(("first", "second", "reason"), STATUS_CHANGES)
@pytest.mark.parametrize("victim", VICTIMS)
def test_round3_finding4_a_status_that_changes_after_the_first_read_keeps_the_card(
    world, rec, monkeypatch, victim, first, second, reason
):
    for name in NAMES3:
        world.finished(name, status=first)
    at_point(world, rec, monkeypatch, "before-the-guard", lambda: world.set_status("alpha", victim, second), victim)

    result = world.call()

    others = sorted(set(NAMES3) - {victim})
    assert card_state(world, "alpha", victim)[0] == second
    assert kept_map(result) == {victim: reason}
    assert removed_names(result) == others
    assert result.refused == () and result.refusal is None
    assert rec.removals() == others
    assert world.folder_names() == [victim]


@pytest.mark.parametrize("victim", VICTIMS)
@pytest.mark.parametrize("point", BEFORE_THE_GUARD)
def test_round3_finding4_a_run_opened_after_the_first_read_keeps_that_card(world, rec, monkeypatch, victim, point):
    for name in NAMES3:
        world.finished(name)
    at_point(world, rec, monkeypatch, point, lambda: world.run_row("alpha", victim, None), victim)

    result = world.call()

    others = sorted(set(NAMES3) - {victim})
    assert kept_map(result) == {victim: "run open"}
    assert removed_names(result) == others
    assert result.refused == () and result.refusal is None
    assert world.folder_names() == [victim]


@pytest.mark.parametrize("ended_at", [0, -1, NOW, NOW * 10], ids=["zero", "negative", "now", "far-future"])
def test_round3_finding4_a_run_that_was_opened_and_ended_after_the_first_read_is_no_open_run(world, rec, monkeypatch, ended_at):
    for name in NAMES3:
        world.finished(name)
    at_point(world, rec, monkeypatch, "before-the-guard", lambda: world.run_row("alpha", "t_bbbb2222", ended_at), "t_bbbb2222")

    result = world.call()

    assert removed_names(result) == NAMES3
    assert result.kept == () and result.refused == () and result.refusal is None


COMPLETED_AT_VALUES = [
    pytest.param(NOW - 4 * DAY, id="earlier"),
    pytest.param(NOW - 2 * DAY, id="later"),
    pytest.param(0, id="zero"),
    pytest.param(-5, id="negative"),
    pytest.param(None, id="null"),
    pytest.param(NOW * 100, id="far-future"),
    pytest.param(float(NOW - 3 * DAY) + 0.5, id="fraction"),
    pytest.param("yesterday", id="text"),
    pytest.param("昨日\0", id="multibyte-text-with-a-nul"),
]


@pytest.mark.parametrize("value", COMPLETED_AT_VALUES)
@pytest.mark.parametrize("victim", VICTIMS)
def test_round3_finding4_a_change_of_completed_at_keeps_the_card_as_a_status_change(world, rec, monkeypatch, victim, value):
    for name in NAMES3:
        world.finished(name)
    at_point(
        world,
        rec,
        monkeypatch,
        "before-the-guard",
        lambda: world.sql("alpha", "UPDATE tasks SET completed_at = ? WHERE id = ?", (value, victim)),
        victim,
    )

    result = world.call()

    others = sorted(set(NAMES3) - {victim})
    assert kept_map(result) == {victim: "card status changed"}, "the merge event still delivers the card"
    assert removed_names(result) == others
    assert result.refused == () and result.refusal is None
    assert world.folder_names() == [victim]


@pytest.mark.parametrize(
    ("value", "reason"),
    [
        pytest.param(NOW - 3600, "not delivered", id="an-hour-ago"),
        pytest.param(NOW, "not delivered", id="now"),
        pytest.param(None, "not delivered", id="null"),
        pytest.param("yesterday", "not delivered", id="text"),
        pytest.param(NOW - 9 * DAY, "card status changed", id="earlier"),
        pytest.param(0, "card status changed", id="zero"),
        pytest.param(-1, "card status changed", id="negative"),
    ],
)
def test_round3_finding4_a_completed_at_that_changes_on_a_card_without_a_delivery_event_gives_the_reason_of_the_new_state(
    world, rec, monkeypatch, value, reason
):
    for name in NAMES3:
        world.finished(name, events=())
    at_point(
        world,
        rec,
        monkeypatch,
        "before-the-guard",
        lambda: world.sql("alpha", "UPDATE tasks SET completed_at = ? WHERE id = ?", (value, "t_bbbb2222")),
        "t_bbbb2222",
    )

    result = world.call()

    assert kept_map(result) == {"t_bbbb2222": reason}
    assert removed_names(result) == ["t_aaaa1111", "t_cccc3333"]
    assert result.refused == () and result.refusal is None


def test_round3_finding4_a_write_that_leaves_status_and_completed_at_as_they_were_is_no_change(world, rec, monkeypatch):
    for name in NAMES3:
        world.finished(name)
    at_point(
        world,
        rec,
        monkeypatch,
        "before-the-guard",
        lambda: world.sql("alpha", "UPDATE tasks SET status = status, completed_at = completed_at, title = 'renamed'"),
        "t_cccc3333",
    )

    result = world.call()

    assert removed_names(result) == NAMES3
    assert result.kept == () and result.refused == () and result.refusal is None


def test_round3_finding4_a_card_kept_by_the_first_read_is_not_compared_with_anything(world, rec, monkeypatch):
    world.finished("t_aaaa1111")
    world.finished("t_bbbb2222", status="done", events=(), completed_at=NOW - 60)
    world.finished("t_cccc3333")
    at_point(
        world,
        rec,
        monkeypatch,
        "before-the-guard",
        lambda: world.sql("alpha", "UPDATE tasks SET completed_at = ? WHERE id = ?", (NOW - 9 * DAY, "t_bbbb2222")),
        "t_cccc3333",
    )

    result = world.call()

    assert kept_map(result) == {"t_bbbb2222": "not delivered"}
    assert removed_names(result) == ["t_aaaa1111", "t_cccc3333"]


# ---- finding 3: a file that appears before the last read of its folder is never deleted ----

UNSAVED = [*HIDDEN_CHANGES, "untracked"]


def unsaved(path, how):
    """Create what point 7e keeps a folder for, which a plain status or the removal itself may not stop; return its file."""
    if how == "untracked":
        target = path / "scratch.txt"
        target.write_text("exists only here\n", encoding="utf-8")
        return target
    return hidden_change(path, how)


@pytest.mark.parametrize("how", UNSAVED)
@pytest.mark.parametrize("victim", VICTIMS)
def test_round3_finding3_a_change_made_while_the_boards_are_validated_survives_and_refuses_the_whole_call(
    world, rec, monkeypatch, victim, how
):
    paths = {name: world.finished(name) for name in NAMES3}
    made = []
    at_point(world, rec, monkeypatch, "guarded-read", lambda: made.append(unsaved(paths[victim], how)), victim)

    result = world.call()

    assert len(made) == 1 and made[0].is_file()
    assert_changed_during_the_call(world, rec, result, NAMES3, victim, TREE_CHANGED, "unsaved changes")
    assert victim not in rec.removals()
    assert paths[victim].is_dir()


@pytest.mark.parametrize(("victim", "point"), WHOLE_PAIRS)
def test_round3_finding3_an_ignored_file_that_appears_before_the_first_removal_is_never_deleted(
    world, rec, monkeypatch, victim, point
):
    paths = {name: world.finished(name) for name in NAMES3}
    made = []
    at_point(world, rec, monkeypatch, point, lambda: made.append(unsaved(paths[victim], "ignored-file")), victim)

    result = world.call()

    assert len(made) == 1 and made[0].read_text(encoding="utf-8") == "exists only here\n"
    assert_changed_during_the_call(world, rec, result, NAMES3, victim, TREE_CHANGED, "unsaved changes")
    assert paths[victim].is_dir()


@pytest.mark.parametrize("how", [*UNSAVED, "modified", "staged", "untracked-multibyte"])
@pytest.mark.parametrize(
    ("earlier", "later"),
    [("t_aaaa1111", "t_bbbb2222"), ("t_bbbb2222", "t_cccc3333"), ("t_aaaa1111", "t_cccc3333")],
    ids=["first-then-second", "second-then-third", "first-then-third"],
)
def test_round3_finding3_a_file_that_appears_in_a_later_candidate_after_an_earlier_removal_keeps_that_folder_alone(
    world, rec, earlier, later, how
):
    paths = {name: world.finished(name) for name in NAMES3}
    made = []

    def create(call):
        if how in UNSAVED:
            made.append(unsaved(paths[later], how))
        else:
            make_dirty(paths[later], how)

    rec.hook("after", "worktree remove", create, folder=earlier)

    result = world.call()

    others = [name for name in NAMES3 if name != later]
    assert kept_map(result) == {later: "unsaved changes"}
    assert removed_names(result) == others
    assert result.refused == () and result.refusal is None
    assert rec.removals() == others
    assert paths[later].is_dir() and all(m.exists() for m in made)


# ---- finding 1 and 3: nothing reads a board after the first removal, and the guard outlasts the batch ----


def test_round3_finding1_after_the_first_removal_no_store_is_opened_and_no_query_runs(world, rec, monkeypatch):
    for name in NAMES3:
        world.finished(name)
    faults = Faults(monkeypatch, world)
    marks = []
    rec.hook("before", "worktree remove", lambda call: marks.append(len(faults.timeline)), folder="t_aaaa1111")

    result = world.call()

    assert removed_names(result) == NAMES3 and len(marks) == 1
    before, after = faults.timeline[: marks[0]], faults.timeline[marks[0] :]
    assert [event[:3] for event in before if event[:3] == ("open", "alpha", "rw")] == [("open", "alpha", "rw")]
    assert sum(1 for event in before if event[0] == "open" and event[2] == "rw") == len(STORES)
    assert any(event[0] == "sql" and event[2] == "rw" for event in before), "the cards were read through the guard before"
    assert [event[0] for event in after] == ["close"] * len(STORES), "after the first removal there are only the closes"
    assert [event[2] for event in after] == ["rw"] * len(STORES)


@pytest.mark.parametrize("board", STORES)
def test_round3_finding1_a_kernel_style_writer_waits_for_the_whole_batch_on_any_board(world, rec, board):
    for name in NAMES3:
        world.finished(name)
    events = []

    def writer():
        connection = sqlite3.connect(str(world.store(board)), timeout=60, isolation_level=None)
        try:
            connection.execute("BEGIN IMMEDIATE")
            events.append("the writer has the lock")
            connection.execute("ROLLBACK")
        finally:
            connection.close()

    thread = threading.Thread(target=writer)

    def start_the_writer(call):
        thread.start()
        time.sleep(0.3)
        events.append("the writer is still waiting" if not events else "the writer got through early")

    rec.hook("before", "worktree remove", start_the_writer, folder="t_aaaa1111")
    rec.hook("after", "worktree remove", lambda call: events.append("the last removal has returned"), folder="t_cccc3333")

    result = world.call()
    thread.join(60)

    assert not thread.is_alive()
    assert removed_names(result) == NAMES3
    assert events == ["the writer is still waiting", "the last removal has returned", "the writer has the lock"]
    assert write_access(world) == ALL_FREE


# ---- the worker environment: the batch reaches every board and the root registry ----


def enter_the_worker_environment(world, monkeypatch, task):
    """What the dispatcher injects into a worker: its own board pinned, its task set, a profile home under the root."""
    profile_home = world.root / "profiles" / "worker"
    profile_home.mkdir(parents=True, exist_ok=True)
    monkeypatch.delenv("HERMES_KANBAN_HOME", raising=False)
    monkeypatch.setenv("HERMES_HOME", str(profile_home))
    monkeypatch.setenv("HERMES_PROFILE", "worker")
    monkeypatch.setenv("HERMES_KANBAN_DB", str(world.store("alpha")))
    monkeypatch.setenv("HERMES_KANBAN_BOARD", "alpha")
    monkeypatch.setenv("HERMES_KANBAN_TASK", task)
    monkeypatch.setenv("HERMES_KANBAN_WORKSPACE", str(world.worktrees / task))
    monkeypatch.setenv("HERMES_KANBAN_WORKSPACES_ROOT", str(world.root / "kanban" / "boards" / "alpha" / "workspaces"))
    assert kb.kanban_home() == world.root


def test_round3_the_batch_under_the_worker_environment_reaches_every_other_board_and_the_root_registry(
    world, rec, monkeypatch
):
    world.finished("t_a0000001", board="alpha")
    world.finished("t_b0000002", board="beta")
    world.finished("t_d0000003", board="default")
    world.finished("t_c0000004", board="gamma")
    world.finished("t_e0000005", board="beta")
    world.card("gamma", "t_e0000005", events=["delivery_merged"])
    world.finished("t_f0000006", board="gamma", status="running")
    expected = independent_removal_expectation(world)
    assert expected == ["t_a0000001", "t_b0000002", "t_c0000004", "t_d0000003"]
    enter_the_worker_environment(world, monkeypatch, "t_a0000001")
    faults = Faults(monkeypatch, world)

    result = scw.remove_finished_worktrees(now=NOW)

    assert len(result.removed) == len(expected) == 4
    assert removed_names(result) == expected
    assert kept_map(result) == {"t_e0000005": "unknown card", "t_f0000006": "not finished"}
    assert result.refused == () and result.refusal is None
    assert world.folder_names() == ["t_e0000005", "t_f0000006"]
    assert sorted(c.board for c in faults.rw()) == sorted(STORES), "the guard holds every board of the root registry"
    reads = collections.Counter((e[2], e[1]) for e in faults.timeline if e[0] == "sql" and "FROM tasks" in e[3])
    assert reads == {("ro", board): 6 for board in STORES} | {("rw", board): 4 for board in STORES}
    assert independent_removal_expectation(world) == []


@pytest.mark.parametrize("board", STORES)
def test_round3_a_board_that_cannot_be_read_under_the_worker_environment_refuses_the_whole_call(
    world, rec, monkeypatch, board
):
    names = ["t_a0000001", "t_b0000002"]
    world.finished("t_a0000001", board="alpha")
    world.finished("t_b0000002", board="beta")
    enter_the_worker_environment(world, monkeypatch, "t_a0000001")
    Faults(monkeypatch, world).rules.append(guarded_failure("t_b0000002", "tasks", board=board))

    result = scw.remove_finished_worktrees(now=NOW)

    assert_whole_call_refused(world, rec, result, names)
    assert result.refusal == f"board cannot be read: {board}: OperationalError: injected: tasks cannot be read"


# ---- git reads that fail in the validation or in the re-check are the failures of point 11, not changes ----


@pytest.mark.parametrize("failure", sorted(READ_FAILURES))
@pytest.mark.parametrize("sub", ["status", "ls-files"])
@pytest.mark.parametrize(("nth", "stage"), [(2, "validation"), (3, "re-check")])
@pytest.mark.parametrize("victim", NAMES3, ids=["first", "second", "third"])
def test_round3_finding2_a_tree_read_that_fails_in_the_validation_or_the_re_check_keeps_that_folder_alone(
    world, rec, victim, sub, nth, stage, failure
):
    paths = {name: world.finished(name) for name in NAMES3}
    rec.hook("before", sub, lambda call: fail_next(rec, sub, READ_FAILURES[failure]), folder=victim, nth=nth)

    result = world.call()

    others = [name for name in NAMES3 if name != victim]
    assert kept_map(result) == {victim: "tree state cannot be read"}
    assert removed_names(result) == others
    assert result.refused == () and result.refusal is None
    assert rec.removals() == others
    assert paths[victim].is_dir()
    assert [c.folder for c in rec.calls if c.sub == "status"].count(victim) == (2 if stage == "validation" else 3)


@pytest.mark.parametrize("sub", ["status", "ls-files"])
@pytest.mark.parametrize(
    ("nth", "victim", "whole"),
    [
        pytest.param(2, "t_aaaa1111", True, id="validation-of-the-first"),
        pytest.param(2, "t_cccc3333", True, id="validation-of-the-third"),
        pytest.param(3, "t_aaaa1111", True, id="re-check-of-the-first"),
        pytest.param(3, "t_bbbb2222", False, id="re-check-of-the-second-after-a-removal"),
        pytest.param(3, "t_cccc3333", False, id="re-check-of-the-third-after-two-removals"),
    ],
)
def test_round3_finding2_a_folder_that_vanishes_between_two_reads_of_its_own_check_is_a_vanished_folder(
    world, rec, sub, nth, victim, whole
):
    paths = {name: world.finished(name) for name in NAMES3}
    rec.hook("before", sub, lambda call: vanish(world, paths[victim]), folder=victim, nth=nth)

    result = world.call()

    others = [name for name in NAMES3 if name != victim]
    if whole:
        assert result.refusal == f"{WHOLE}: {victim}: folder no longer exists"
        assert refused_map(result) == {name: result.refusal for name in NAMES3}
        assert result.removed == () and result.kept == () and rec.removals() == []
        assert world.folder_names() == others
    else:
        assert result.refusal is None and result.kept == ()
        assert refused_map(result) == {victim: "folder no longer exists"}
        assert removed_names(result) == others and rec.removals() == others
        assert world.folder_names() == []
    assert write_access(world) == ALL_FREE


def test_round3_r4_the_docstrings_state_the_order_of_the_batch_and_the_wait_of_a_kernel_writer():
    texts = {
        "module": " ".join(scw.__doc__.split()),
        "result": " ".join(scw.CleanupResult.__doc__.split()),
        "function": " ".join(scw.remove_finished_worktrees.__doc__.split()),
    }
    for phrase in (
        "first read",
        "final validation",
        "re-check",
        "held until the last removal",
        "from the card reads to the last removal",
        "120 seconds",
        "board gate",
        "archiving, deleting, replacing or creating a board",
        "plain directory rename",
        "fenced board removal",
        "git's own start",
        "the batch stops",
    ):
        assert phrase in texts["module"], phrase
    for phrase in (
        "first read",
        "final validation",
        "re-check",
        "guard",
        "board gate",
        "archiving, deleting, replacing or creating a board",
        "plain directory rename",
        "fenced board removal",
        "git's own start",
        "from the card reads to the last removal",
    ):
        assert phrase in texts["function"], phrase
    assert "whole call" in texts["result"] and "refusal" in texts["result"] and "the batch stops" in texts["result"]
    assert not any("second read" in text for text in texts.values())


@pytest.mark.parametrize("failure", sorted(READ_FAILURES))
@pytest.mark.parametrize(
    ("nth", "named", "whole"),
    [
        pytest.param(4, "t_aaaa1111", True, id="validation-of-the-first"),
        pytest.param(5, "t_bbbb2222", True, id="validation-of-the-second"),
        pytest.param(6, "t_cccc3333", True, id="validation-of-the-third"),
        pytest.param(7, "t_aaaa1111", True, id="re-check-of-the-first"),
        pytest.param(8, "t_bbbb2222", False, id="re-check-of-the-second-after-a-removal"),
        pytest.param(9, "t_cccc3333", False, id="re-check-of-the-third-after-two-removals"),
    ],
)
def test_round3_finding2_a_worktree_list_that_cannot_be_read_in_the_validation_or_the_re_check(
    world, rec, nth, named, whole, failure
):
    for name in NAMES3:
        world.finished(name)
    rec.hook("before", "worktree list", lambda call: fail_next(rec, "worktree list", READ_FAILURES[failure]), nth=nth)

    result = world.call()

    if whole:
        assert result.refusal.startswith(f"{WHOLE}: {named}: worktree list cannot be read: ")
        assert refused_map(result) == {name: result.refusal for name in NAMES3}
        assert result.removed == () and result.kept == () and rec.removals() == []
        assert world.folder_names() == NAMES3
    else:
        assert result.refusal is None and result.kept == ()
        assert list(refused_map(result)) == [named]
        assert refused_map(result)[named].startswith("worktree list cannot be read: ")
        assert removed_names(result) == [name for name in NAMES3 if name != named]
        assert world.folder_names() == [named]
    assert write_access(world) == ALL_FREE


# --------------------------------------------------------------------------
# round 4: one list of the boards for the whole first read, the same list compared
# under the guard and again before every removal (the board gate)
# --------------------------------------------------------------------------

LIST_FAILS = "board cannot be read: (board list): OSError: [Errno 5] input/output failure"
CARD_BOARDS = {"alpha": "t_aaaa1111", "gamma": "t_cccc3333"}
CASES = [
    *[pytest.param("archive", board, id=f"archive-{board}") for board in ("alpha", "gamma", "beta")],
    *[
        pytest.param(kind, board, id=f"{kind}-{board}")
        for kind in ("store-deleted", "store-replaced", "archived-flag")
        for board in ("alpha", "gamma", "beta", "default")
    ],
    pytest.param("board-created", "delta", id="board-created"),
    pytest.param("list-fails", "(board list)", id="list-fails"),
]


class StatSpy:
    """Stands in for the ``os`` name of the module: records every ``stat``, fails the nth one that asks for a store.

    The kernel's own ``os.stat`` calls (``Path.exists``) are not seen, since only the name in the module is replaced.
    """

    def __init__(self, real, fail_at=None, error=None):
        self._real = real
        self.stats = []
        self.fail_at = fail_at
        self.error = error

    def stat(self, path, *args, **kwargs):
        self.stats.append(str(path))
        if self.fail_at is not None and str(path).endswith("kanban.db") and len(self.stores()) == self.fail_at:
            raise self.error
        return self._real.stat(path, *args, **kwargs)

    def stores(self):
        return [path for path in self.stats if path.endswith("kanban.db")]

    def __getattr__(self, name):
        return getattr(self._real, name)


def place_cards(world):
    """alpha holds the cards of the first two folders, gamma the card of the third; beta and default hold none."""
    world.finished("t_aaaa1111", board="alpha")
    world.finished("t_bbbb2222", board="alpha")
    world.finished("t_cccc3333", board="gamma")


def make_the_change(world, monkeypatch, kind, board):
    """One change of the boards, done the way it really happens: the kernel's own functions where there are some."""
    store = world.store(board)
    if kind == "archive":
        kb.remove_board(board)
    elif kind == "store-deleted":
        break_store(world, board, "missing-store")
    elif kind == "store-replaced":
        copy = store.with_name("kanban.db.copy")
        shutil.copy2(store, copy)
        os.replace(copy, store)
    elif kind == "archived-flag":
        kb.write_board_metadata(board, archived=True)
    elif kind == "board-created":
        kb.create_board(board)
    elif kind == "list-fails":

        def list_boards(*args, **kwargs):
            raise OSError(errno.EIO, "input/output failure")

        monkeypatch.setattr(kb, "list_boards", list_boards)
    else:
        raise AssertionError(kind)


def the_gate_reason(kind, board):
    return {
        "archive": f"{BOARDS_CHANGED}: board missing: {board}",
        "store-deleted": f"{BOARDS_CHANGED}: board replaced: {board}",
        "store-replaced": f"{BOARDS_CHANGED}: board replaced: {board}",
        "archived-flag": f"{BOARDS_CHANGED}: board archived flag changed: {board}",
        "board-created": f"{BOARDS_CHANGED}: board added: {board}",
        "list-fails": LIST_FAILS,
    }[kind]


def whole_call_refusal(kind, board, point):
    """(text, exact): how the refusal of a change at ``point`` reads, and whether ``text`` is the whole of it.

    From the guarded read on, the guard has been taken on the boards as they were, so the first gate sees the
    change. Before that, the later folders of the first read still use the first list of stores (a store that has
    moved cannot be read), the guard cannot open a store that is gone, and the card-level reason of the guarded
    read wins over the board-list reason when the board that holds a candidate card has been archived.
    """
    if point not in ("after-its-first-read", "before-the-guard"):
        return the_gate_reason(kind, board), True
    if kind in ("archive", "store-deleted"):
        if point == "after-its-first-read" or kind == "store-deleted":
            return f"board cannot be read: {board}: ", False
        if board in CARD_BOARDS:
            return f"{CARD_CHANGED}: {CARD_BOARDS[board]}: found on no board", True
    return the_gate_reason(kind, board), True


def every_store_is_free(world):
    """No store file under the root is locked: another writer can take the write lock of each one."""
    stores = sorted(world.root.rglob("kanban.db"))
    for store in stores:
        con = sqlite3.connect(str(store), timeout=0.05, isolation_level=None)
        try:
            con.execute("BEGIN IMMEDIATE")
            con.execute("ROLLBACK")
        except sqlite3.OperationalError as error:
            assert "locked" in str(error), error
            return False
        finally:
            con.close()
    return bool(stores)


# ---- T1: after the first removal has started, each change of the boards stops the batch ----


@pytest.mark.parametrize(("kind", "board"), CASES)
def test_round4_a_board_change_after_the_first_removal_stops_the_batch(world, rec, monkeypatch, kind, board):
    place_cards(world)
    branches = world.branches()
    rec.hook("after", "worktree remove", lambda call: make_the_change(world, monkeypatch, kind, board), folder="t_aaaa1111")

    result = world.call()

    reason = the_gate_reason(kind, board)
    assert removed_names(result) == ["t_aaaa1111"]
    assert result.kept == () and result.refusal is None
    assert refused_map(result) == {"t_bbbb2222": reason, "t_cccc3333": reason}
    assert rec.removals() == ["t_aaaa1111"]
    assert world.folder_names() == ["t_bbbb2222", "t_cccc3333"]
    assert world.branches() == branches, "no branch is deleted"
    status_reads = collections.Counter(c.folder for c in rec.calls if c.sub == "status")
    assert status_reads == {"t_aaaa1111": 3, "t_bbbb2222": 3, "t_cccc3333": 2}, "the folders after the stop are not examined"
    assert every_store_is_free(world)
    rec.assert_safe()


def test_round4_after_the_first_removal_no_store_is_opened_and_no_card_is_queried(world, rec, monkeypatch):
    for name in NAMES3:
        world.finished(name)
    faults = Faults(monkeypatch, world)
    after_the_first = []
    rec.hook("after", "worktree remove", lambda call: after_the_first.append(len(faults.timeline)), folder="t_aaaa1111")

    result = world.call()

    assert removed_names(result) == NAMES3
    assert [event[0] for event in faults.timeline[after_the_first[0] :]] == ["close"] * len(STORES)


# ---- T2: before the first removal, each change of the boards, at each point, refuses the whole call ----


@pytest.mark.parametrize("point", GATE_POINTS)
@pytest.mark.parametrize(("kind", "board"), CASES)
def test_round4_a_board_change_before_the_first_removal_refuses_the_whole_call(
    world, rec, monkeypatch, kind, board, point
):
    place_cards(world)
    branches = world.branches()
    at_point(world, rec, monkeypatch, point, lambda: make_the_change(world, monkeypatch, kind, board), "t_aaaa1111")

    result = world.call()

    text, exact = whole_call_refusal(kind, board, point)
    assert_whole_call_refused(world, rec, result, NAMES3, prefix=text)
    if exact:
        assert result.refusal == text
    assert world.branches() == branches
    assert every_store_is_free(world)
    rec.assert_safe()


# ---- D1 to D3: the snapshot and the comparison ----


def test_round4_the_snapshot_lists_every_board_with_its_store_flag_and_identity(world):
    snapshot = scw._board_snapshot()

    assert [board.slug for board in snapshot] == ["default", "alpha", "beta", "gamma"]
    assert [board.store for board in snapshot] == [world.store(board) for board in STORES]
    assert [board.archived for board in snapshot] == [False] * 4
    for board in snapshot:
        info = os.stat(world.store(board.slug))
        assert board.identity == (info.st_dev, info.st_ino)
    with pytest.raises(dataclasses.FrozenInstanceError):
        snapshot[0].slug = "other"


def test_round4_the_snapshot_keeps_an_archived_board_and_flags_it(world):
    kb.write_board_metadata("beta", archived=True)

    snapshot = scw._board_snapshot()

    assert [(board.slug, board.archived) for board in snapshot] == [
        ("default", False),
        ("alpha", False),
        ("beta", True),
        ("gamma", False),
    ]


def test_round4_a_store_file_that_is_missing_has_no_identity_and_is_not_an_error(world):
    world.store("beta").unlink()

    snapshot = {board.slug: board for board in scw._board_snapshot()}

    assert snapshot["beta"].identity is None and snapshot["beta"].store == world.store("beta")
    assert all(snapshot[slug].identity is not None for slug in ("default", "alpha", "gamma"))


def test_round4_a_board_directory_that_is_gone_is_not_in_the_snapshot(world):
    kb.remove_board("beta", archive=False)

    assert [board.slug for board in scw._board_snapshot()] == ["default", "alpha", "gamma"]


def test_round4_an_empty_store_file_has_an_identity_of_its_own(world):
    store = world.store("beta")
    store.write_bytes(b"")
    first = scw._board_snapshot()
    assert first[2].slug == "beta" and first[2].identity is not None, "an empty file is a file"
    assert scw._boards_changed(first, scw._board_snapshot()) is None
    reason = f"{BOARDS_CHANGED}: board replaced: beta"

    newer = store.with_name("kanban.db.new")
    newer.write_bytes(b"")
    os.replace(newer, store)
    assert scw._boards_changed(first, scw._board_snapshot()) == reason, "another empty file"

    store.unlink()
    gone = scw._board_snapshot()
    assert scw._boards_changed(first, gone) == reason, "the empty file is gone"
    assert gone[2].identity is None

    store.write_bytes(b"")
    assert scw._boards_changed(gone, scw._board_snapshot()) == reason, "an empty file that appears"


@pytest.mark.parametrize(
    "error", [OSError(errno.EIO, "input/output failure"), PermissionError(errno.EACCES, "permission denied")], ids=["oserror", "permission"]
)
def test_round4_a_board_list_that_raises_is_an_unreadable_board_list(world, monkeypatch, error):
    def list_boards(*args, **kwargs):
        raise error

    monkeypatch.setattr(kb, "list_boards", list_boards)

    with pytest.raises(scw._BoardUnreadable) as caught:
        scw._board_snapshot()

    assert str(caught.value) == f"board cannot be read: (board list): {type(error).__name__}: {error}"


@pytest.mark.parametrize(
    "error", [OSError(errno.EIO, "input/output failure"), PermissionError(errno.EACCES, "permission denied")], ids=["oserror", "permission"]
)
def test_round4_a_stat_that_raises_other_than_not_found_is_an_unreadable_board(world, monkeypatch, error):
    monkeypatch.setattr(scw, "os", StatSpy(os, fail_at=3, error=error))

    with pytest.raises(scw._BoardUnreadable) as caught:
        scw._board_snapshot()

    assert str(caught.value) == f"board cannot be read: beta: {type(error).__name__}: {error}"


def test_round4_the_same_boards_are_no_change(world):
    first = scw._board_snapshot()

    assert scw._boards_changed(first, scw._board_snapshot()) is None
    assert scw._boards_changed((), ()) is None


def moved(board):
    return dataclasses.replace(board, identity=(board.identity[0], board.identity[1] + 1))


@pytest.mark.parametrize(
    ("reason", "make_now"),
    [
        pytest.param("board missing: beta", lambda b: (b[0], b[1], b[3]), id="a-board-in-the-middle-is-gone"),
        pytest.param("board missing: default", lambda b: b[1:], id="the-first-board-is-gone"),
        pytest.param("board missing: gamma", lambda b: b[:3], id="the-last-board-is-gone"),
        pytest.param("board added: delta", lambda b: (*b, dataclasses.replace(b[3], slug="delta")), id="a-board-at-the-end"),
        pytest.param(
            "board added: aleph", lambda b: (b[0], dataclasses.replace(b[1], slug="aleph"), *b[1:]), id="a-board-in-the-middle"
        ),
        pytest.param("board missing: alpha", lambda b: (b[0], b[2], b[1], b[3]), id="the-same-boards-in-another-order"),
        pytest.param(
            "board archived flag changed: beta",
            lambda b: (b[0], b[1], dataclasses.replace(b[2], archived=True), b[3]),
            id="the-flag-is-set",
        ),
        pytest.param("board replaced: gamma", lambda b: (*b[:3], moved(b[3])), id="another-file"),
        pytest.param("board replaced: alpha", lambda b: (b[0], dataclasses.replace(b[1], identity=None), *b[2:]), id="the-file-is-gone"),
    ],
)
def test_round4_each_difference_of_two_snapshots_has_its_reason(world, reason, make_now):
    first = scw._board_snapshot()

    assert scw._boards_changed(first, make_now(first)) == f"{BOARDS_CHANGED}: {reason}"


def test_round4_a_store_that_appears_where_none_was_is_a_replaced_board(world):
    world.store("beta").unlink()
    first = scw._board_snapshot()
    assert first[2].slug == "beta" and first[2].identity is None
    world.sql("alpha", "SELECT 1")
    shutil.copy2(world.store("alpha"), world.store("beta"))

    assert scw._boards_changed(first, scw._board_snapshot()) == f"{BOARDS_CHANGED}: board replaced: beta"


def test_round4_the_constant_of_the_reason_is_the_one_the_owner_reads():
    assert scw._BOARDS_CHANGED == BOARDS_CHANGED


# ---- T4: the worker environment ----


def test_round4_under_the_worker_environment_the_gate_stats_every_store_the_root_holds(world, rec, monkeypatch):
    world.finished("t_a0000001", board="alpha")
    world.finished("t_b0000002", board="beta")
    world.finished("t_d0000003", board="default")
    world.finished("t_c0000004", board="gamma")
    enter_the_worker_environment(world, monkeypatch, "t_a0000001")
    on_disk = sum(files.count("kanban.db") for _, _, files in os.walk(kb.kanban_home()))
    assert on_disk == 4, "the independent count: the default store and three boards"
    spy = StatSpy(os)
    monkeypatch.setattr(scw, "os", spy)
    at_each_removal = []
    for nth in (1, 2, 3, 4):
        rec.hook("before", "worktree remove", lambda call: at_each_removal.append(len(spy.stores())), nth=nth)
    listed = []
    real = kb.list_boards
    monkeypatch.setattr(kb, "list_boards", lambda *a, **k: listed.append(len(spy.stores())) or real(*a, **k))

    result = scw.remove_finished_worktrees(now=NOW)

    assert removed_names(result) == ["t_a0000001", "t_b0000002", "t_c0000004", "t_d0000003"]
    assert result.kept == () and result.refused == () and result.refusal is None
    assert listed == [on_disk * rounds for rounds in range(6)], "six lists: the first read, the guard, four gates"
    assert at_each_removal == [on_disk * rounds for rounds in (3, 4, 5, 6)], "every gate stats every store of the root"
    assert len(spy.stores()) == 6 * on_disk


def test_round4_under_the_worker_environment_an_archive_of_another_board_stops_the_batch(world, rec, monkeypatch):
    names = ["t_a0000001", "t_b0000002", "t_c0000004", "t_d0000003"]
    world.finished("t_a0000001", board="alpha")
    world.finished("t_b0000002", board="beta")
    world.finished("t_d0000003", board="default")
    world.finished("t_c0000004", board="gamma")
    enter_the_worker_environment(world, monkeypatch, "t_a0000001")
    rec.hook("after", "worktree remove", lambda call: kb.remove_board("beta"), folder="t_a0000001")

    result = scw.remove_finished_worktrees(now=NOW)

    reason = f"{BOARDS_CHANGED}: board missing: beta"
    assert removed_names(result) == ["t_a0000001"]
    assert result.kept == () and result.refusal is None
    assert refused_map(result) == {name: reason for name in names[1:]}
    assert world.folder_names() == sorted(names[1:])
    assert every_store_is_free(world)


# ---- T5: the cases of the new reads ----


def test_round4_zero_a_call_without_a_card_id_folder_takes_no_snapshot_and_no_guard(world, rec, monkeypatch):
    world.worktrees.mkdir(parents=True, exist_ok=True)
    (world.worktrees / "notes").mkdir()
    (world.worktrees / "scratch").mkdir()
    spy = StatSpy(os)
    monkeypatch.setattr(scw, "os", spy)
    listed = []
    real = kb.list_boards
    monkeypatch.setattr(kb, "list_boards", lambda *a, **k: listed.append(1) or real(*a, **k))
    faults = Faults(monkeypatch, world)

    result = world.call()

    assert sorted(kept_map(result)) == ["notes", "scratch"]
    assert result.removed == () and result.refused == () and result.refusal is None
    assert listed == [] and spy.stores() == [] and faults.connections == []


def test_round4_zero_a_call_without_a_candidate_takes_one_snapshot_and_no_guard(world, rec, monkeypatch):
    world.finished("t_aaaa1111", status="running", events=())
    world.finished("t_bbbb2222", board="beta", status="blocked", events=())
    listed = []
    real = kb.list_boards
    monkeypatch.setattr(kb, "list_boards", lambda *a, **k: listed.append(1) or real(*a, **k))
    faults = Faults(monkeypatch, world)

    result = world.call()

    assert kept_map(result) == {"t_aaaa1111": "not finished", "t_bbbb2222": "not finished"}
    assert result.removed == () and result.refused == () and result.refusal is None
    assert listed == [1], "one list for the whole first read"
    assert faults.rw() == [] and rec.removals() == []


def test_round4_zero_a_call_with_one_card_id_folder_reads_the_list_once_for_every_folder(world, rec, monkeypatch):
    for name in NAMES3:
        world.finished(name, status="blocked", events=())
    listed = []
    real = kb.list_boards
    monkeypatch.setattr(kb, "list_boards", lambda *a, **k: listed.append(1) or real(*a, **k))

    result = world.call()

    assert sorted(kept_map(result)) == NAMES3
    assert listed == [1], "the list is not read again for each folder"


READ_ERRORS = [
    pytest.param(OSError(errno.EIO, "input/output failure"), id="oserror"),
    pytest.param(PermissionError(errno.EACCES, "permission denied"), id="permission"),
]
SNAPSHOT_POINTS = [
    pytest.param(1, id="first-read"),
    pytest.param(2, id="guard"),
    pytest.param(3, id="gate-of-the-first-removal"),
    pytest.param(4, id="gate-after-the-first-removal"),
]


def assert_stopped_by(world, rec, result, reason, nth):
    if nth <= 3:
        assert result.refusal == reason
        assert_whole_call_refused(world, rec, result, NAMES3, prefix=reason)
    else:
        assert result.refusal is None and result.kept == ()
        assert removed_names(result) == ["t_aaaa1111"]
        assert refused_map(result) == {"t_bbbb2222": reason, "t_cccc3333": reason}
        assert rec.removals() == ["t_aaaa1111"]
        assert world.folder_names() == ["t_bbbb2222", "t_cccc3333"]
    assert every_store_is_free(world)


@pytest.mark.parametrize("error", READ_ERRORS)
@pytest.mark.parametrize("nth", SNAPSHOT_POINTS)
def test_round4_a_board_list_that_raises_at_each_snapshot_stops_the_call_or_the_batch(world, rec, monkeypatch, nth, error):
    for name in NAMES3:
        world.finished(name)
    real = kb.list_boards
    seen = []

    def list_boards(*args, **kwargs):
        seen.append(1)
        if len(seen) == nth:
            raise error
        return real(*args, **kwargs)

    monkeypatch.setattr(kb, "list_boards", list_boards)

    result = world.call()

    assert_stopped_by(world, rec, result, f"board cannot be read: (board list): {type(error).__name__}: {error}", nth)


@pytest.mark.parametrize("error", READ_ERRORS)
@pytest.mark.parametrize("nth", SNAPSHOT_POINTS)
def test_round4_a_stat_that_raises_at_each_snapshot_stops_the_call_or_the_batch(world, rec, monkeypatch, nth, error):
    for name in NAMES3:
        world.finished(name)
    monkeypatch.setattr(scw, "os", StatSpy(os, fail_at=4 * (nth - 1) + 2, error=error))

    result = world.call()

    assert_stopped_by(world, rec, result, f"board cannot be read: alpha: {type(error).__name__}: {error}", nth)


@pytest.mark.parametrize("nth", [1, 3, 4], ids=["first-read", "gate-of-the-first-removal", "gate-after-the-first-removal"])
def test_round4_the_text_of_a_failing_board_list_is_kept_whole_with_multibyte_and_nul_characters(world, rec, monkeypatch, nth):
    for name in NAMES3:
        world.finished(name)
    error = OSError(errno.EIO, "disque 日本語 \x00 after the nul\nsecond line")
    real = kb.list_boards
    seen = []

    def list_boards(*args, **kwargs):
        seen.append(1)
        if len(seen) == nth:
            raise error
        return real(*args, **kwargs)

    monkeypatch.setattr(kb, "list_boards", list_boards)

    result = world.call()

    assert_stopped_by(world, rec, result, "board cannot be read: (board list): OSError: [Errno 5] disque 日本語 \x00 after the nul\nsecond line", nth)


def test_round4_a_board_that_is_missing_at_the_snapshot_is_read_as_a_board_that_cannot_be_read(world, rec):
    world.finished("t_aaaa1111", board="alpha")
    world.store("beta").unlink()

    result = world.call()

    assert_whole_call_refused(world, rec, result, ["t_aaaa1111"])
    assert result.refusal.startswith("board cannot be read: beta: ")


def test_round4_the_one_window_that_remains_is_a_board_changed_between_the_gate_and_the_start_of_git(world, rec):
    place_cards(world)
    rec.hook("before", "worktree remove", lambda call: kb.remove_board("alpha"), folder="t_aaaa1111")

    result = world.call()

    reason = f"{BOARDS_CHANGED}: board missing: alpha"
    assert removed_names(result) == ["t_aaaa1111"], "this removal had passed its gate; the next gate stops the batch"
    assert result.kept == () and result.refusal is None
    assert refused_map(result) == {"t_bbbb2222": reason, "t_cccc3333": reason}
    assert rec.removals() == ["t_aaaa1111"]
    assert world.folder_names() == ["t_bbbb2222", "t_cccc3333"]
    assert every_store_is_free(world)


# --------------------------------------------------------------------------
# item 227 (a): right before each removal the cleanup reads the folder itself and keeps it
# ("kept: unsaved changes") when it holds an entry that no list of Git names
# --------------------------------------------------------------------------

KEPT_UNSAVED = {"t_aaaa1111": "unsaved changes"}
UNREADABLE = "tree state cannot be read"
WHAT_GIT_SHOWS = ("status", "--porcelain=v1", "-z", "--untracked-files=all", "--ignored", "--ignore-submodules=none")


def nested_repository(path, monkeypatch):
    """A repository with its own local commit inside the tracked directory ``src``: git shows nothing of it."""
    inner = path / "src"
    git(inner, "init", "-q", "-b", "main")
    git(inner, "add", "app.txt")
    git(inner, "commit", "-q", "-m", "local commit of the nested repository")
    return inner / ".git"


def named_pipe(path, monkeypatch):
    os.mkfifo(path / "src" / "pipe")
    return path / "src" / "pipe"


def unix_socket(path, monkeypatch):
    """A bound Unix socket; the socket file stays when the socket is closed. A short relative name keeps the address short."""
    monkeypatch.chdir(path / "src")
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.bind("s.sock")
    finally:
        sock.close()
        monkeypatch.chdir(path.parents[2])
    return path / "src" / "s.sock"


ENTRIES = {"nested-repository": nested_repository, "named-pipe": named_pipe, "unix-socket": unix_socket}


def assert_the_entry_keeps_only_its_folder(world, rec, monkeypatch, make):
    path = world.finished("t_aaaa1111")
    other = world.finished("t_bbbb2222")
    entry = make(path, monkeypatch)
    assert git(path, *WHAT_GIT_SHOWS) == ""

    result = world.call()

    assert kept_map(result) == KEPT_UNSAVED
    assert removed_names(result) == ["t_bbbb2222"]
    assert result.refused == () and result.refusal is None
    assert rec.removals() == ["t_bbbb2222"]
    assert path.is_dir() and os.path.lexists(entry) and not other.exists()


def test_item227a_a_nested_repository_with_its_own_commit_in_a_tracked_directory_keeps_the_folder(
    world, rec, monkeypatch
):
    assert_the_entry_keeps_only_its_folder(world, rec, monkeypatch, nested_repository)


def test_item227a_a_named_pipe_keeps_the_folder(world, rec, monkeypatch):
    assert_the_entry_keeps_only_its_folder(world, rec, monkeypatch, named_pipe)


def test_item227a_a_unix_socket_keeps_the_folder(world, rec, monkeypatch):
    assert_the_entry_keeps_only_its_folder(world, rec, monkeypatch, unix_socket)


READ_ERRORS = {
    "denied": lambda: PermissionError(errno.EACCES, "Permission denied"),
    "input-output": lambda: OSError(errno.EIO, "Input/output error"),
}


class BrokenListing:
    """A listing that opens and then fails when its first entry is read."""

    def __init__(self, inner, error):
        self.inner, self.error = inner, error

    def __enter__(self):
        self.inner.__enter__()
        return self

    def __exit__(self, *exc):
        return self.inner.__exit__(*exc)

    def __iter__(self):
        return self

    def __next__(self):
        raise self.error


def fail_listing(monkeypatch, name, error, below=None, after_open=False):
    """The listing of ``.worktrees/<name>`` (or of its directory ``below``, a path of one or more parts) fails once
    with ``error``, from the moment ``state["armed"]`` is set: when it is opened, or with ``after_open`` when its
    first entry is read. The machine runs as root, so the failure is injected through ``os.scandir``; only that one
    listing fails."""
    real = os.scandir
    tail = (".worktrees", name, *Path(below).parts) if below else (".worktrees", name)
    state = {"armed": False, "failed": 0}

    def scandir(path="."):
        if state["armed"] and not state["failed"] and Path(os.fsdecode(path)).parts[-len(tail):] == tail:
            state["failed"] += 1
            if after_open:
                return BrokenListing(real(path), error)
            raise error
        return real(path)

    monkeypatch.setattr(os, "scandir", scandir)
    return state


def test_item227a_a_read_of_the_folder_that_fails_keeps_the_folder_with_its_reason(world, rec, monkeypatch):
    path = world.finished("t_aaaa1111")
    other = world.finished("t_bbbb2222")
    state = fail_listing(monkeypatch, "t_aaaa1111", READ_ERRORS["denied"]())
    rec.hook("after", "ls-files", lambda call: state.update(armed=True), folder="t_aaaa1111")

    result = world.call()

    assert state["failed"] == 1
    assert kept_map(result) == {"t_aaaa1111": UNREADABLE}
    assert removed_names(result) == ["t_bbbb2222"]
    assert result.refused == () and result.refusal is None
    assert rec.removals() == ["t_bbbb2222"]
    assert path.is_dir() and not other.exists()


@pytest.mark.parametrize("failure", READ_ERRORS)
@pytest.mark.parametrize("below", [None, "src"], ids=["top", "below"])
@pytest.mark.parametrize("nth", [1, 2, 3], ids=["first-read", "validation", "re-check"])
@pytest.mark.parametrize("victim", VICTIMS)
def test_item227a_a_read_of_the_folder_that_fails_at_any_of_its_reads_keeps_that_folder_alone(
    world, rec, monkeypatch, victim, nth, below, failure
):
    paths = {name: world.finished(name) for name in NAMES3}
    state = fail_listing(monkeypatch, victim, READ_ERRORS[failure](), below=below)
    rec.hook("after", "ls-files", lambda call: state.update(armed=True), folder=victim, nth=nth)

    result = world.call()

    others = [name for name in NAMES3 if name != victim]
    assert state["failed"] == 1
    assert kept_map(result) == {victim: UNREADABLE}
    assert removed_names(result) == others
    assert result.refused == () and result.refusal is None
    assert rec.removals() == others
    assert paths[victim].is_dir() and not any(paths[name].exists() for name in others)
    assert [c.folder for c in rec.calls if c.sub == "status"].count(victim) == nth


def test_item227a_a_folder_that_vanishes_during_its_validation_read_refuses_the_whole_call(world, rec):
    paths = {name: world.finished(name) for name in NAMES3}
    rec.hook("after", "ls-files", lambda call: vanish(world, paths["t_aaaa1111"]), folder="t_aaaa1111", nth=2)

    result = world.call()

    assert_changed_during_the_call(
        world, rec, result, NAMES3, "t_aaaa1111", WHOLE, "folder no longer exists", gone=("t_aaaa1111",)
    )


def test_item227a_a_folder_that_vanishes_during_its_first_read_is_kept_with_the_reason_of_the_failed_read(world, rec):
    paths = {name: world.finished(name) for name in NAMES3}
    rec.hook("after", "ls-files", lambda call: vanish(world, paths["t_aaaa1111"]), folder="t_aaaa1111")

    result = world.call()

    assert kept_map(result) == {"t_aaaa1111": UNREADABLE}
    assert removed_names(result) == ["t_bbbb2222", "t_cccc3333"]
    assert result.refused == () and result.refusal is None


def test_item227a_a_folder_that_vanishes_during_its_re_check_after_a_removal_is_refused_alone(world, rec):
    paths = {name: world.finished(name) for name in NAMES3}
    rec.hook("after", "ls-files", lambda call: vanish(world, paths["t_cccc3333"]), folder="t_cccc3333", nth=3)

    result = world.call()

    assert removed_names(result) == ["t_aaaa1111", "t_bbbb2222"]
    assert refused_map(result) == {"t_cccc3333": "folder no longer exists"}
    assert result.kept == () and result.refusal is None
    assert rec.removals() == ["t_aaaa1111", "t_bbbb2222"]


@pytest.mark.parametrize("kind", ENTRIES)
@pytest.mark.parametrize(("victim", "point"), WHOLE_PAIRS)
def test_item227a_an_entry_that_appears_before_the_first_removal_refuses_the_whole_call(
    world, rec, monkeypatch, victim, point, kind
):
    paths = {name: world.finished(name) for name in NAMES3}
    at_point(world, rec, monkeypatch, point, lambda: ENTRIES[kind](paths[victim], monkeypatch), victim)

    result = world.call()

    assert_changed_during_the_call(world, rec, result, NAMES3, victim, TREE_CHANGED, "unsaved changes")
    assert all(path.is_dir() for path in paths.values())


@pytest.mark.parametrize("kind", ENTRIES)
def test_item227a_an_entry_that_appears_after_a_removal_started_keeps_that_folder_alone(world, rec, monkeypatch, kind):
    paths = {name: world.finished(name) for name in NAMES3}
    at_point(world, rec, monkeypatch, "size-read", lambda: ENTRIES[kind](paths["t_cccc3333"], monkeypatch), "t_cccc3333")

    result = world.call()

    assert removed_names(result) == ["t_aaaa1111", "t_bbbb2222"]
    assert kept_map(result) == {"t_cccc3333": "unsaved changes"}
    assert result.refused == () and result.refusal is None
    assert rec.removals() == ["t_aaaa1111", "t_bbbb2222"]
    assert paths["t_cccc3333"].is_dir()


@pytest.mark.parametrize("kind", ["nested-repository", "named-pipe"])
def test_item227a_an_entry_made_between_the_lists_of_git_and_the_read_of_the_folder_is_met_in_that_read(
    world, rec, monkeypatch, kind
):
    paths = {name: world.finished(name) for name in NAMES3}
    rec.hook(
        "after", "ls-files", lambda call: ENTRIES[kind](paths["t_bbbb2222"], monkeypatch), folder="t_bbbb2222", nth=1
    )

    result = world.call()

    assert kept_map(result) == {"t_bbbb2222": "unsaved changes"}
    assert removed_names(result) == ["t_aaaa1111", "t_cccc3333"]
    assert result.refused == () and result.refusal is None
    assert paths["t_bbbb2222"].is_dir()


@pytest.mark.parametrize("kind", ["nested-repository", "named-pipe"])
def test_item227a_an_entry_made_between_the_lists_of_git_and_the_read_of_the_folder_refuses_the_whole_call_at_a_re_read(
    world, rec, monkeypatch, kind
):
    paths = {name: world.finished(name) for name in NAMES3}
    rec.hook(
        "after", "ls-files", lambda call: ENTRIES[kind](paths["t_aaaa1111"], monkeypatch), folder="t_aaaa1111", nth=2
    )

    result = world.call()

    assert_changed_during_the_call(world, rec, result, NAMES3, "t_aaaa1111", TREE_CHANGED, "unsaved changes")


@pytest.mark.parametrize("tracked", ["README.md", "readme-link"])
def test_item227a_a_tracked_path_that_became_a_named_pipe_after_the_status_keeps_the_folder(world, rec, tracked):
    path = world.finished("t_aaaa1111")

    def swap(call):
        os.remove(path / tracked)
        os.mkfifo(path / tracked)

    rec.hook("after", "status", swap, folder="t_aaaa1111")

    result = world.call()

    assert kept_map(result) == KEPT_UNSAVED
    assert result.removed == () and result.refused == () and rec.removals() == []
    assert path.is_dir()


class FakeDevice:
    """A directory entry of a character device, as ``os.scandir`` gives it."""

    def __init__(self, parent, name):
        self.name = name
        self.path = os.path.join(parent, name)

    def is_dir(self, *, follow_symlinks=True):
        return False

    def is_file(self, *, follow_symlinks=True):
        return False

    def is_symlink(self):
        return False

    def stat(self, *, follow_symlinks=True):
        return os.stat_result((stat.S_IFCHR | 0o600, 0, 0, 1, 0, 0, 0, 0, 0, 0))


def list_a_device_in(monkeypatch, name, below):
    """The listing of ``.worktrees/<name>/<below>`` yields one more entry: a character device (faked)."""
    real = os.scandir
    tail = (".worktrees", name, below)

    class Listing:
        def __init__(self, inner, path):
            self.inner, self.more = inner, [FakeDevice(path, "null")]

        def __enter__(self):
            self.inner.__enter__()
            return self

        def __exit__(self, *exc):
            return self.inner.__exit__(*exc)

        def __iter__(self):
            return self

        def __next__(self):
            try:
                return next(self.inner)
            except StopIteration:
                if self.more:
                    return self.more.pop()
                raise

    def scandir(path="."):
        listing = real(path)
        if Path(os.fsdecode(path)).parts[-len(tail):] == tail:
            return Listing(listing, os.fsdecode(path))
        return listing

    monkeypatch.setattr(os, "scandir", scandir)


def test_item227a_a_device_file_keeps_the_folder_real_one_when_the_machine_allows_it(world, rec):
    path = world.finished("t_aaaa1111")
    try:
        os.mknod(path / "src" / "null", stat.S_IFCHR | 0o600, os.makedev(1, 3))
    except OSError as exc:
        pytest.skip(f"this machine does not allow a device file: {exc}")

    result = world.call()

    assert kept_map(result) == KEPT_UNSAVED
    assert result.removed == () and result.refused == () and rec.removals() == []
    assert path.is_dir()


def test_item227a_a_device_file_keeps_the_folder_faked_directory_entry(world, rec, monkeypatch):
    path = world.finished("t_aaaa1111")
    other = world.finished("t_bbbb2222")
    list_a_device_in(monkeypatch, "t_aaaa1111", "src")

    result = world.call()

    assert kept_map(result) == KEPT_UNSAVED
    assert removed_names(result) == ["t_bbbb2222"]
    assert result.refused == () and result.refusal is None
    assert rec.removals() == ["t_bbbb2222"]
    assert path.is_dir() and not other.exists()


def test_item227a_an_empty_directory_keeps_the_folder(world, rec):
    path = world.finished("t_aaaa1111")
    (path / "src" / "cache").mkdir()
    assert git(path, *WHAT_GIT_SHOWS) == ""

    result = world.call()

    assert kept_map(result) == KEPT_UNSAVED
    assert result.removed == () and result.refused == () and rec.removals() == []
    assert (path / "src" / "cache").is_dir()


def test_item227a_a_git_pointer_file_below_the_top_of_the_folder_keeps_the_folder(world, rec):
    path = world.finished("t_aaaa1111")
    (path / "src" / ".git").write_text("gitdir: /nonexistent\n", encoding="utf-8")

    result = world.call()

    assert kept_map(result) == KEPT_UNSAVED
    assert result.removed == () and result.refused == () and rec.removals() == []
    assert (path / "src" / ".git").is_file()


def commit_everything(path):
    git(path, "add", "-A")
    git(path, "commit", "-q", "-m", "everything")


def test_item227a_a_tree_that_git_names_in_full_is_removed_as_before(world, rec, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    os.mkfifo(outside / "pipe")
    path = world.finished("t_aaaa1111")
    (path / "deep" / "a" / "b" / "c").mkdir(parents=True)
    (path / "deep" / "a" / "b" / "c" / "d.txt").write_text("deep\n", encoding="utf-8")
    (path / "日本").mkdir()
    (path / "日本" / "ünï.txt").write_text("multibyte\n", encoding="utf-8")
    (path / "a b\nc.txt").write_text("newline\n", encoding="utf-8")
    os.symlink(outside / "pipe", path / "to-a-pipe-outside")
    os.symlink(outside, path / "to-a-folder-with-a-pipe")
    os.symlink(".", path / "to-itself")
    os.symlink("nowhere", path / "dangling")
    commit_everything(path)
    assert git(path, *WHAT_GIT_SHOWS) == ""

    result = world.call()

    assert removed_names(result) == ["t_aaaa1111"] and result.kept == () and result.refused == ()
    assert not path.exists()
    assert stat.S_ISFIFO(os.lstat(outside / "pipe").st_mode)


def test_item227a_a_worktree_without_any_tracked_file_is_removed_as_before(world, rec):
    path = empty_tree_worktree(world, "t_aaaa1111")
    assert sorted(os.listdir(path)) == [".git"]

    result = world.call()

    assert removed_names(result) == ["t_aaaa1111"] and result.kept == () and not path.exists()


def test_item227a_a_file_whose_name_is_not_utf8_and_that_git_names_is_removed_as_before(world, rec):
    path = world.finished("t_aaaa1111")
    name = os.fsdecode(b"caf\xe9-\xff.txt")
    try:
        (path / name).write_text("not utf-8\n", encoding="utf-8")
    except OSError as exc:
        pytest.skip(f"this file system refuses the name: {exc}")
    commit_everything(path)

    result = world.call()

    assert removed_names(result) == ["t_aaaa1111"] and result.kept == () and not path.exists()


def test_item227a_a_submodule_path_that_is_not_populated_is_named_by_git_and_the_folder_is_removed(world, rec):
    head = git(world.checkout, "rev-parse", "HEAD").strip()
    git(world.checkout, "update-index", "--add", "--cacheinfo", f"160000,{head},vendor/sub")
    git(world.checkout, "commit", "-q", "-m", "a submodule path")
    path = world.finished("t_aaaa1111")
    assert (path / "vendor" / "sub").is_dir() and os.listdir(path / "vendor" / "sub") == []

    result = world.call()

    assert removed_names(result) == ["t_aaaa1111"] and result.kept == () and not path.exists()


def test_item227a_the_folder_read_goes_deeper_than_the_python_limit_allows_a_recursion(tmp_path):
    depth = 400
    bottom = tmp_path / "folder"
    for _ in range(depth):
        bottom = bottom / "d"
    bottom.mkdir(parents=True)
    (bottom / "leaf.txt").write_text("leaf\n", encoding="utf-8")
    named = {"/".join(["d"] * depth + ["leaf.txt"])}
    frames, frame = 0, sys._getframe()
    while frame is not None:
        frames, frame = frames + 1, frame.f_back
    limit = sys.getrecursionlimit()
    sys.setrecursionlimit(frames + 60)
    try:
        assert scw._holds_unnamed_entry(str(tmp_path / "folder"), named) is False
        (bottom / "pipe").touch()
        assert scw._holds_unnamed_entry(str(tmp_path / "folder"), named) is True
    finally:
        sys.setrecursionlimit(limit)


def test_item227a_the_folder_is_read_right_after_the_lists_of_git_and_right_before_the_board_gate_and_the_removal(
    world, rec, monkeypatch
):
    world.finished("t_aaaa1111")
    events, sizing = [], []
    through, real_size, real_scandir, real_list = scw._git, scw._folder_bytes, os.scandir, kb.list_boards

    def logged(args, cwd):
        events.append(parse_call(args, cwd).sub)
        return through(args, cwd)

    def sized(path):
        events.append("size")
        sizing.append(path)
        try:
            return real_size(path)
        finally:
            sizing.pop()

    def scandir(path="."):
        if not sizing and Path(os.fsdecode(path)).parent.name == ".worktrees":
            events.append("folder read")
        return real_scandir(path)

    def listed(*args, **kwargs):
        events.append("board list")
        return real_list(*args, **kwargs)

    monkeypatch.setattr(scw, "_git", logged)
    monkeypatch.setattr(scw, "_folder_bytes", sized)
    monkeypatch.setattr(os, "scandir", scandir)
    monkeypatch.setattr(kb, "list_boards", listed)

    result = world.call()

    assert removed_names(result) == ["t_aaaa1111"]
    assert [events[i + 1] for i, event in enumerate(events) if event == "ls-files"] == ["folder read"] * 3
    assert events.count("folder read") == 3
    assert events[-7:] == ["size", "worktree list", "status", "ls-files", "folder read", "board list", "worktree remove"]


# --------------------------------------------------------------------------
# item 230 (a): a folder that Git names is read too, and no name is decoded with loss
# --------------------------------------------------------------------------

SUBMODULE = "vendor/sub"
SUBMODULE_PATHS = [
    pytest.param(SUBMODULE, id="ascii"),
    pytest.param("vendor/日本-ünï", id="multibyte"),
    pytest.param(b"vendor/s\xffb", id="not-utf8"),
]


def with_a_submodule_path(world, tmp_path, where=SUBMODULE):
    """The platform checkout names ``where`` as a gitlink that no worktree populates, as a submodule that is not
    initialized is: each worktree made after this holds an empty folder there. Returns the path as text. Skips when
    the file system refuses a name that is not UTF-8."""
    if isinstance(where, bytes):
        try:
            (tmp_path / os.fsdecode(b"probe-\xff")).mkdir()
        except OSError as exc:
            pytest.skip(f"this file system refuses a name that is not UTF-8: {exc}")
    where = os.fsdecode(where)
    head = git(world.checkout, "rev-parse", "HEAD").strip()
    git(world.checkout, "update-index", "--add", "--cacheinfo", f"160000,{head},{where}")
    git(world.checkout, "commit", "-q", "-m", "a submodule path")
    return where


def a_draft_file(folder, monkeypatch):
    (folder / "draft.txt").write_text("a draft that exists only here\n", encoding="utf-8")
    return folder / "draft.txt"


def a_nested_repository_with_its_own_commit(folder, monkeypatch):
    """One level below the top of the folder: Git's own removal refuses a submodule folder only when ``.git`` is in it."""
    inner = folder / "inner"
    inner.mkdir()
    git(inner, "init", "-q", "-b", "main")
    (inner / "work.txt").write_text("work that exists only here\n", encoding="utf-8")
    git(inner, "add", "work.txt")
    git(inner, "commit", "-q", "-m", "local commit of the nested repository")
    return inner


def a_named_pipe_in(folder, monkeypatch):
    os.mkfifo(folder / "pipe")
    return folder / "pipe"


def a_unix_socket_in(folder, monkeypatch):
    """A bound Unix socket; the socket file stays when the socket is closed. A short relative name keeps the address short."""
    before = os.getcwd()
    monkeypatch.chdir(folder)
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.bind("s.sock")
    finally:
        sock.close()
        monkeypatch.chdir(before)
    return folder / "s.sock"


SUBMODULE_ENTRIES = {
    "draft-file": a_draft_file,
    "nested-repository": a_nested_repository_with_its_own_commit,
    "named-pipe": a_named_pipe_in,
    "unix-socket": a_unix_socket_in,
}
SUBMODULE_READ_ERRORS = {
    **READ_ERRORS,
    "missing": lambda: FileNotFoundError(errno.ENOENT, "No such file or directory"),
}


@pytest.mark.parametrize("where", SUBMODULE_PATHS)
@pytest.mark.parametrize("kind", SUBMODULE_ENTRIES)
def test_item230a_a_populated_submodule_folder_keeps_the_folder(world, rec, monkeypatch, tmp_path, kind, where):
    where = with_a_submodule_path(world, tmp_path, where)
    path = world.finished("t_aaaa1111")
    folder = path / where
    assert folder.is_dir() and os.listdir(folder) == []
    entry = SUBMODULE_ENTRIES[kind](folder, monkeypatch)
    assert git(path, *WHAT_GIT_SHOWS) == "", "Git shows nothing of an entry in a submodule that is not initialized"

    result = world.call()

    assert kept_map(result) == KEPT_UNSAVED
    assert result.removed == () and result.refused == () and result.refusal is None
    assert rec.removals() == []
    assert path.is_dir() and os.path.lexists(entry)


def test_item230a_an_initialized_submodule_keeps_the_folder_before_git_is_asked_to_remove_it(world, rec, tmp_path):
    with_a_submodule_path(world, tmp_path)
    recorded = git(world.checkout, "rev-parse", "HEAD~1").strip()
    path = world.finished("t_aaaa1111")
    other = world.finished("t_bbbb2222")
    git(path, "clone", "-q", str(world.checkout), str(path / SUBMODULE))
    git(path / SUBMODULE, "checkout", "-q", "--detach", recorded)
    assert git(path, *WHAT_GIT_SHOWS) == "", "a submodule at its recorded commit shows nothing"
    assert (path / SUBMODULE / ".git").is_dir()

    result = world.call()

    assert kept_map(result) == KEPT_UNSAVED
    assert removed_names(result) == ["t_bbbb2222"]
    assert result.refused == () and result.refusal is None
    assert rec.removals() == ["t_bbbb2222"]
    assert path.is_dir() and not other.exists()


@pytest.mark.parametrize("where", SUBMODULE_PATHS)
def test_item230a_an_empty_submodule_folder_is_removed_with_the_worktree(world, rec, tmp_path, where):
    where = with_a_submodule_path(world, tmp_path, where)
    path = world.finished("t_aaaa1111")
    assert (path / where).is_dir() and os.listdir(path / where) == []

    result = world.call()

    assert removed_names(result) == ["t_aaaa1111"] and result.kept == () and result.refused == ()
    assert rec.removals() == ["t_aaaa1111"] and not path.exists()


def test_item230a_a_submodule_folder_that_is_missing_is_a_deleted_path_and_keeps_the_folder(world, rec, tmp_path):
    with_a_submodule_path(world, tmp_path)
    path = world.finished("t_aaaa1111")
    os.rmdir(path / SUBMODULE)
    assert git(path, *WHAT_GIT_SHOWS) == f" D {SUBMODULE}\0"

    result = world.call()

    assert kept_map(result) == KEPT_UNSAVED
    assert result.removed == () and result.refused == () and result.refusal is None
    assert rec.removals() == [] and path.is_dir()


@pytest.mark.parametrize("after_open", [False, True], ids=["at-open", "after-open"])
@pytest.mark.parametrize("failure", SUBMODULE_READ_ERRORS)
def test_item230a_a_read_of_the_submodule_folder_that_fails_keeps_the_folder_with_its_reason(
    world, rec, monkeypatch, tmp_path, failure, after_open
):
    with_a_submodule_path(world, tmp_path)
    path = world.finished("t_aaaa1111")
    other = world.finished("t_bbbb2222")
    state = fail_listing(
        monkeypatch, "t_aaaa1111", SUBMODULE_READ_ERRORS[failure](), below=SUBMODULE, after_open=after_open
    )
    rec.hook("after", "ls-files", lambda call: state.update(armed=True), folder="t_aaaa1111")

    result = world.call()

    assert state["failed"] == 1
    assert kept_map(result) == {"t_aaaa1111": UNREADABLE}
    assert removed_names(result) == ["t_bbbb2222"]
    assert result.refused == () and result.refusal is None
    assert rec.removals() == ["t_bbbb2222"]
    assert path.is_dir() and not other.exists()


@pytest.mark.parametrize("failure", SUBMODULE_READ_ERRORS)
@pytest.mark.parametrize("nth", [1, 2, 3], ids=["first-read", "validation", "re-check"])
@pytest.mark.parametrize("victim", VICTIMS)
def test_item230a_a_read_of_the_submodule_folder_that_fails_at_any_of_its_reads_keeps_that_folder_alone(
    world, rec, monkeypatch, tmp_path, victim, nth, failure
):
    with_a_submodule_path(world, tmp_path)
    paths = {name: world.finished(name) for name in NAMES3}
    state = fail_listing(monkeypatch, victim, SUBMODULE_READ_ERRORS[failure](), below=SUBMODULE)
    rec.hook("after", "ls-files", lambda call: state.update(armed=True), folder=victim, nth=nth)

    result = world.call()

    others = [name for name in NAMES3 if name != victim]
    assert state["failed"] == 1
    assert kept_map(result) == {victim: UNREADABLE}
    assert removed_names(result) == others
    assert result.refused == () and result.refusal is None
    assert rec.removals() == others
    assert paths[victim].is_dir() and not any(paths[name].exists() for name in others)
    assert [c.folder for c in rec.calls if c.sub == "status"].count(victim) == nth


@pytest.mark.parametrize("kind", SUBMODULE_ENTRIES)
@pytest.mark.parametrize("point", ["after-its-first-read", "validation"])
def test_item230a_an_entry_that_appears_in_a_submodule_folder_before_the_first_removal_refuses_the_whole_call(
    world, rec, monkeypatch, tmp_path, kind, point
):
    with_a_submodule_path(world, tmp_path)
    paths = {name: world.finished(name) for name in NAMES3}
    make = SUBMODULE_ENTRIES[kind]
    at_point(world, rec, monkeypatch, point, lambda: make(paths["t_aaaa1111"] / SUBMODULE, monkeypatch), "t_aaaa1111")

    result = world.call()

    assert_changed_during_the_call(world, rec, result, NAMES3, "t_aaaa1111", TREE_CHANGED, "unsaved changes")
    assert all(path.is_dir() for path in paths.values())


@pytest.mark.parametrize("kind", SUBMODULE_ENTRIES)
def test_item230a_an_entry_that_appears_in_a_submodule_folder_after_a_removal_started_keeps_that_folder_alone(
    world, rec, monkeypatch, tmp_path, kind
):
    with_a_submodule_path(world, tmp_path)
    paths = {name: world.finished(name) for name in NAMES3}
    make = SUBMODULE_ENTRIES[kind]
    at_point(
        world, rec, monkeypatch, "size-read", lambda: make(paths["t_cccc3333"] / SUBMODULE, monkeypatch), "t_cccc3333"
    )

    result = world.call()

    assert removed_names(result) == ["t_aaaa1111", "t_bbbb2222"]
    assert kept_map(result) == {"t_cccc3333": "unsaved changes"}
    assert result.refused == () and result.refusal is None
    assert rec.removals() == ["t_aaaa1111", "t_bbbb2222"]
    assert paths["t_cccc3333"].is_dir()


LOSSY_PAIRS = [
    pytest.param(b"n-\xfe", b"n-\xff", id="two-invalid-bytes"),
    pytest.param("n-\ufffd".encode(), b"n-\xff", id="the-replacement-character-is-tracked"),
    pytest.param(b"n-\xff", "n-\ufffd".encode(), id="the-replacement-character-is-not-listed"),
]


@pytest.mark.parametrize("inside", ["a-named-pipe", "nothing"])
@pytest.mark.parametrize(("tracked_name", "other_name"), LOSSY_PAIRS)
def test_item230a_two_names_that_a_lossy_decoder_maps_to_one_text_are_two_names(
    world, rec, tracked_name, other_name, inside
):
    assert tracked_name != other_name
    assert tracked_name.decode("utf-8", "replace") == other_name.decode("utf-8", "replace")
    path = world.finished("t_aaaa1111")
    tracked, other = os.fsdecode(tracked_name), os.fsdecode(other_name)
    try:
        (path / tracked).write_text("tracked\n", encoding="utf-8")
    except OSError as exc:
        pytest.skip(f"this file system refuses the name: {exc}")
    commit_everything(path)
    folder = path / other
    try:
        folder.mkdir()
    except OSError as exc:
        pytest.skip(f"this file system refuses the name: {exc}")
    if inside == "a-named-pipe":
        os.mkfifo(folder / "pipe")
    assert git(path, *WHAT_GIT_SHOWS) == "", "Git shows neither a named pipe nor an empty folder"

    result = world.call()

    assert kept_map(result) == KEPT_UNSAVED
    assert result.removed == () and result.refused == () and result.refusal is None
    assert rec.removals() == []
    assert path.is_dir() and (path / tracked).is_file() and folder.is_dir()
    if inside == "a-named-pipe":
        assert stat.S_ISFIFO(os.lstat(folder / "pipe").st_mode)


def test_item230a_a_tracked_name_with_a_carriage_return_is_named_by_git_and_the_folder_is_removed(world, rec):
    path = world.finished("t_aaaa1111")
    (path / "n\rn.txt").write_text("a carriage return in the name\n", encoding="utf-8")
    (path / "日本\r\nünï.txt").write_text("a carriage return and a line feed in a multibyte name\n", encoding="utf-8")
    commit_everything(path)

    result = world.call()

    assert removed_names(result) == ["t_aaaa1111"] and result.kept == () and result.refused == ()
    assert not path.exists()


def test_item230a_git_output_keeps_every_byte_of_a_name(world, rec):
    names = [b"caf\xe9-\xff.txt", b"n\rn.txt", b"n\r\nn.txt", "日本-ünï.txt".encode()]
    try:
        for raw in names:
            (world.checkout / os.fsdecode(raw)).write_text("x\n", encoding="utf-8")
    except OSError as exc:
        pytest.skip(f"this file system refuses the name: {exc}")
    commit_everything(world.checkout)

    proc = scw._git(["git", "ls-files", "-z"], str(world.checkout))

    listed = {record.encode("utf-8", "surrogateescape") for record in proc.stdout.split("\0") if record}
    assert set(names) <= listed
    assert "ünï-日本.txt".encode() in listed and b"src/app.txt" in listed


def test_item230a_git_error_text_is_decoded_with_replacement_and_holds_no_lone_surrogate(world, rec):
    missing = str(world.root / os.fsdecode(b"no-such-\xff-folder"))

    proc = scw._git(["git", "-C", missing, "status"], str(world.checkout))

    assert proc.returncode != 0
    assert "no-such-\ufffd-folder" in proc.stderr
    proc.stderr.encode("utf-8")


def test_item230a_git_text_keeps_every_byte_of_the_output_and_reads_the_error_text_as_before(rec, tmp_path):
    script = (
        "import sys;"
        "sys.stdout.buffer.write(b'a\\r\\nb\\rc \\xe6\\x97\\xa5 \\x00 \\xff');"
        "sys.stderr.buffer.write(b'fatal: \\xe6\\x97\\xa5 \\x00 \\xff\\r\\nsecond\\rthird');"
        "sys.exit(3)"
    )

    proc = rec.original([sys.executable, "-c", script], str(tmp_path))

    assert proc.returncode == 3
    assert proc.stdout == "a\r\nb\rc \u65e5 \x00 \udcff"
    assert proc.stderr == "fatal: \u65e5 \x00 \ufffd\nsecond\nthird"
