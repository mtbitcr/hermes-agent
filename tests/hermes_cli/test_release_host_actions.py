"""Card 3: the acting half of the release host, run against stand-ins in temporary directories.

Each test drives ReleaseHostActions over things the test owns: a stand-in systemctl and a stand-in
docker on PATH, temporary git repositories, temporary homes and databases, and a local HTTP
server. Nothing here touches the real host, its units, its containers, its checkout or its homes.
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import http.server
import json
import os
import re
import secrets
import shutil
import signal
import socket
import sqlite3
import stat
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli import backup, build_info, release_host_actions, release_routes
from hermes_cli.release_host import LiveHostReader
from hermes_cli.release_host_actions import ReleaseHostActions
from hermes_cli.release_routes import (
    ALREADY_ADMITTED, RouteChange, RouteNote, RoutePlan, RoutePlanError, apply_routes,
)
from hermes_cli.release_runner import EnvironmentUnreadable
from hermes_constants import mark_named_profile_deleted

# Stand-in unit names, so no call could reach a real unit even by mistake.
UNITS = {
    "gateway": "stand-in-gateway",
    "serve": "stand-in-serve",
    "sandbox-tunnel": "stand-in-tunnel",
}


def make_actions(tmp_path: Path, **values) -> ReleaseHostActions:
    settings = {
        "checkout": tmp_path / "checkout",
        "root_home": tmp_path / "root",
        "units": UNITS,
        "snapshot_root": tmp_path / "snapshots",
        "health_url": "",
        "workspace_container": "stand-in-workspace",
    }
    return ReleaseHostActions(**{**settings, **values})


# The stand-in user manager records every call. Only the unit named in STAND_IN_ACTIVE is active,
# so by default every unit is stopped. "reloading" exits 0 like the real is-active, but it is not
# the answer active.
STAND_IN_SYSTEMCTL = """#!/bin/sh
printf '%s\\n' "$*" >> "$STAND_IN_CALLS"
case "$*" in
  "--user is-active $STAND_IN_ACTIVE") echo active ;;
  "--user is-active $STAND_IN_RELOADING") echo reloading ;;
  "--user is-active "*) echo inactive; exit 3 ;;
  "--user start stand-in-tunnel") echo "Job for stand-in-tunnel.service failed." >&2; exit 1 ;;
esac
"""

# The stand-in docker records its arguments, each ended by a NUL, and runs the read as
# STAND_IN_READ says. All it writes, the access file's content and response content among it, must
# stay out of the journal: ok reads the projects list and the board, refused is the platform
# turning the access file away, fails is a board read that breaks after the projects list, and
# late answers only after five seconds.
STAND_IN_DOCKER = """#!/bin/sh
printf '%s\\0' "$@" >> "$STAND_IN_DOCKER_ARGS"
echo 'stand-in access file content' >&2
case "$STAND_IN_READ" in
  ok) echo '{"projects": [{"slug": "stand-in-board"}]}'; echo '{"columns": []}' ;;
  refused) echo '401 {"detail": "Unauthorized"}'; exit 1 ;;
  fails) echo '{"projects": [{"slug": "stand-in-board"}]}'; echo 'board: 500' >&2; exit 1 ;;
  late) echo '{"projects": [{"slug": "stand-in-board"}]}'; exec sleep 5 ;;
esac
"""


@pytest.fixture(autouse=True)
def calls(tmp_path, monkeypatch) -> Path:
    """Every test runs with the stand-in user manager and the stand-in docker first on PATH, so
    none can reach a real manager, unit or container: a state snapshot asks the manager first.
    Returns the file of the manager's recorded calls."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "systemctl").write_text(STAND_IN_SYSTEMCTL)
    (bin_dir / "systemctl").chmod(0o755)
    (bin_dir / "docker").write_text(STAND_IN_DOCKER)
    (bin_dir / "docker").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("STAND_IN_CALLS", str(tmp_path / "calls"))
    monkeypatch.setenv("STAND_IN_DOCKER_ARGS", str(tmp_path / "docker-args"))
    return tmp_path / "calls"


def test_units_are_driven_only_through_the_user_manager(tmp_path, monkeypatch, calls):
    monkeypatch.setenv("STAND_IN_ACTIVE", "stand-in-gateway")
    monkeypatch.setenv("STAND_IN_RELOADING", "stand-in-serve")

    def recorded() -> list[str]:
        return calls.read_text().splitlines() if calls.exists() else []

    actions = make_actions(tmp_path)
    actions.stop_units(["gateway", "serve"])
    actions.start_units(["serve", "gateway"])
    assert recorded() == [
        "--user stop stand-in-gateway",
        "--user stop stand-in-serve",
        "--user start stand-in-serve",
        "--user start stand-in-gateway",
    ]

    with pytest.raises(RuntimeError):
        actions.start_units(["sandbox-tunnel"])

    calls.unlink()
    assert [actions.unit_active(role) for role in UNITS] == [True, False, False]
    assert recorded() == [f"--user is-active {name}" for name in UNITS.values()]

    # A role without a unit name never reaches the manager, and nothing else is driven first.
    calls.unlink()
    unset = make_actions(tmp_path, units={**UNITS, "serve": ""})
    with pytest.raises(ValueError):
        unset.stop_units(["gateway", "serve"])
    assert unset.unit_active("serve") is False
    assert recorded() == []


def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def git_succeeds(repo: Path, *args: str) -> bool:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True).returncode == 0


def commit_text(repo: Path, text: str) -> str:
    (repo / "app.txt").write_text(text)
    git(repo, "add", "app.txt")
    git(repo, "commit", "-q", "-m", text.strip())
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repos(tmp_path, monkeypatch):
    """An origin with two commits on main, and a clean checkout cloned when it had only the first."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for who in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{who}_NAME", "Release Test")
        monkeypatch.setenv(f"GIT_{who}_EMAIL", "release-test@example.invalid")
    work, origin, checkout = tmp_path / "work", tmp_path / "origin.git", tmp_path / "checkout"
    work.mkdir()
    git(work, "init", "-q", "-b", "main")
    first = commit_text(work, "first\n")
    git(tmp_path, "clone", "-q", "--bare", str(work), str(origin))
    git(tmp_path, "clone", "-q", str(origin), str(checkout))
    second = commit_text(work, "second\n")
    git(work, "push", "-q", str(origin), "main")
    return SimpleNamespace(checkout=checkout, first=first, second=second)


def test_fetch_brings_the_commit_without_touching_the_working_tree(repos, tmp_path):
    actions = make_actions(tmp_path, checkout=repos.checkout)

    def head() -> tuple[str, str]:
        return git(repos.checkout, "symbolic-ref", "HEAD"), git(repos.checkout, "rev-parse", "HEAD")

    before = head()
    assert not git_succeeds(repos.checkout, "cat-file", "-e", repos.second)

    actions.fetch(repos.second)

    assert git(repos.checkout, "show", f"{repos.second}:app.txt") == "second"
    assert head() == before
    assert git(repos.checkout, "status", "--porcelain") == ""
    assert (repos.checkout / "app.txt").read_text() == "first\n"


def test_checkout_moves_a_clean_checkout_to_the_exact_commit(repos, tmp_path):
    git(repos.checkout, "fetch", "-q", "origin")
    actions = make_actions(tmp_path, checkout=repos.checkout)

    actions.checkout(repos.second)

    assert git(repos.checkout, "rev-parse", "HEAD") == repos.second
    assert not git_succeeds(repos.checkout, "symbolic-ref", "-q", "HEAD")  # detached
    assert git(repos.checkout, "status", "--porcelain") == ""
    assert (repos.checkout / "app.txt").read_text() == "second\n"

    # An unknown commit fails in git; a shortened name is refused before git runs. Neither moves.
    for commit, error in (("f" * 40, RuntimeError), (repos.first[:12], ValueError)):
        with pytest.raises(error):
            actions.checkout(commit)
        assert git(repos.checkout, "rev-parse", "HEAD") == repos.second


def test_checkout_refuses_to_overwrite_an_ignored_local_file(repos, tmp_path):
    # An ignored file is not in git status, so a clean checkout can still hold one. When the new
    # commit tracks that file, the move must refuse instead of replacing the file's bytes.
    work = tmp_path / "work"
    (work / ".gitignore").write_text("local.txt\n")
    git(work, "add", ".gitignore")
    git(work, "commit", "-q", "-m", "ignore local.txt")
    prev = git(work, "rev-parse", "HEAD")
    (work / "local.txt").write_text("release\n")
    git(work, "add", "-f", "local.txt")
    git(work, "commit", "-q", "-m", "track local.txt")
    new = git(work, "rev-parse", "HEAD")
    git(work, "push", "-q", str(tmp_path / "origin.git"), "main")
    git(repos.checkout, "fetch", "-q", "origin")
    git(repos.checkout, "checkout", "-q", "--detach", prev)
    (repos.checkout / "local.txt").write_text("local\n")
    assert git(repos.checkout, "status", "--porcelain") == ""
    actions = make_actions(tmp_path, checkout=repos.checkout)

    with pytest.raises(RuntimeError):
        actions.checkout(new)

    assert git(repos.checkout, "rev-parse", "HEAD") == prev
    assert (repos.checkout / "local.txt").read_text() == "local\n"


def test_state_snapshot_copies_every_database_consistently(tmp_path):
    root = tmp_path / "root"
    (root / "profiles" / "coder").mkdir(parents=True)
    configs = {
        "config.yaml": b"model: root\n",
        ".env": b"ROOT_KEY=kept\n",
        "profiles/coder/config.yaml": b"model: coder\n",
    }
    for rel, data in configs.items():
        (root / rel).write_bytes(data)
    wal_database(root / "state.db", 100)
    assert (root / "state.db-wal").stat().st_size > 0  # the rows are still in the log
    actions = make_actions(tmp_path)
    actions.take_snapshot("older")
    actions.take_snapshot("newer")

    state = tmp_path / "snapshots" / "state"
    with contextlib.closing(sqlite3.connect(state / "older" / "state.db")) as copy:
        assert copy.execute("SELECT count(*) FROM notes").fetchone() == (100,)
    assert {rel: (state / "older" / rel).read_bytes() for rel in configs} == configs

    with pytest.raises(FileExistsError):
        actions.take_snapshot("newer")
    actions.delete_snapshot("older")
    actions.delete_snapshot("older")  # already gone: nothing to do
    with pytest.raises(ValueError):
        actions.delete_snapshot("..")
    assert sorted(path.name for path in state.iterdir()) == ["newer"]
    assert (state / "newer" / "state.db").is_file()


# A writer of its own process that commits its rows and stops without closing, as a stopped unit
# leaves its store: no transaction is open anywhere, and the rows stay in the log beside it.
STOPPED_WRITER = """
import os, sqlite3, sys
from plugins.plugin_storage import plugin_db
path, rows, plugin = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
writer = plugin_db(*plugin) if plugin else sqlite3.connect(path)
writer.execute("PRAGMA journal_mode=WAL")
writer.execute("PRAGMA wal_autocheckpoint=0")
writer.execute("CREATE TABLE notes (body TEXT)")
writer.executemany("INSERT INTO notes VALUES (?)", [(f"note {n}",) for n in range(rows)])
writer.commit()
os._exit(0)
"""


def wal_database(path: Path, rows: int, *plugin: str, home: Path | None = None) -> None:
    """A database in write-ahead-log mode whose stopped writer left its rows in the log. The
    writer may be the store's own code, plugin storage, in the home that holds the store."""
    path.parent.mkdir(parents=True, exist_ok=True)
    env = None if home is None else {**os.environ, "HERMES_HOME": str(home)}
    writer = [sys.executable, "-c", STOPPED_WRITER, str(path), str(rows), *plugin]
    subprocess.run(writer, check=True, cwd=Path(__file__).resolve().parents[2], env=env)


def make_store(root: Path, rel: str, rows: int) -> None:
    """The store at rel with its rows still in its log. A plugin's store in its own directory is
    opened by plugin storage itself (plugins/plugin_storage.py), in the home that holds it."""
    home, _, plugin = rel.partition("plugin-data/")
    if plugin.count("/") != 1:
        return wal_database(root / rel, rows)
    return wal_database(root / rel, rows, *plugin.split("/"), home=root / home)


def published(snapshot: Path) -> dict[str, bytes]:
    """Every file of a snapshot with its bytes, by its path in it. Read it before a copy is
    opened: opening one makes the copy's own sidecars."""
    files = filter(Path.is_file, snapshot.rglob("*"))
    return {path.relative_to(snapshot).as_posix(): path.read_bytes() for path in files}


def walked(root: Path, snapshot: Path) -> list[str]:
    """The full backup's own list for the root (backup.py), the snapshot directory as out_path."""
    return sorted(rel.as_posix() for _, rel in backup._iter_backup_files(root, snapshot))


# Every application store of a root with two boards and one served profile, where the release
# record (release_ledger.py), the board registry, its removal archive and the boards (kanban_db.py),
# the cron queues (cron/), the hosted rooms (gateway/hosted_rooms.py), the metrics store
# (observability/shared_metrics.py), plugins' stores under any name, including plugins named like
# task payloads (plugins/plugin_storage.py), and the profile's own state keep them.
STORES = (
    "state.db",
    "shared-state.db",
    "cron/deliveries.db",
    "cron/notepad.db",
    "kanban/release_ledger.db",
    "kanban/board_register.db",
    "kanban/board_removal_archive.db",
    "kanban/boards/sample/kanban.db",
    "kanban/boards/other/kanban.db",
    "telemetry/shared_metrics/metrics.sqlite3",
    "plugin-data/ordinary/data.db",
    "plugin-data/ordinary/facts.sqlite",
    "plugin-data/attachments/data.db",
    "plugin-data/workspaces/data.db",
    "profiles/coder/state.db",
    "profiles/coder/cron/delivery_records.db",
    "profiles/coder/telemetry/shared_metrics/metrics.sqlite3",
)
# Plain files beside them: the configuration of the root and of the profile, and a log.
PLAIN_FILES = ("config.yaml", ".env", "profiles/coder/config.yaml", "logs/agent.log")


def test_state_snapshot_copies_the_walks_list_from_a_worker_environment(tmp_path, monkeypatch):
    root = tmp_path / "root"
    for rows, rel in enumerate(STORES, start=1):
        make_store(root, rel, rows)
    for rel in PLAIN_FILES:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(f"{rel}\n")
    # What the dispatcher gives a worker: its own board, task and workspaces, and a profile home.
    board = root / "kanban" / "boards" / "sample"
    monkeypatch.setenv("HERMES_KANBAN_DB", str(board / "kanban.db"))
    monkeypatch.setenv("HERMES_KANBAN_BOARD", "sample")
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_worker")
    monkeypatch.setenv("HERMES_KANBAN_WORKSPACES_ROOT", str(board / "workspaces"))
    monkeypatch.setenv("HERMES_HOME", str(root / "profiles" / "coder"))
    saved = tmp_path / "snapshots" / "state" / "NEW"
    expected = walked(root, saved)
    assert all((root / f"{rel}-wal").stat().st_size > 0 for rel in STORES)
    make_actions(tmp_path).take_snapshot("NEW")

    # Against the independent count: the walk's own list, which holds every store and file made.
    assert set(STORES) | set(PLAIN_FILES) <= set(expected)
    files = published(saved)
    assert sorted(files) == expected
    assert [files[rel] for rel in PLAIN_FILES] == [f"{rel}\n".encode() for rel in PLAIN_FILES]
    for rows, rel in enumerate(STORES, start=1):
        with contextlib.closing(sqlite3.connect(saved / rel)) as copy:
            assert copy.execute("SELECT count(*) FROM notes").fetchone() == (rows,), rel


# Names that start like backup.py's artifacts, in a plugin's directory of the root and of a profile:
# stores inside directories by such names and a store file by one, which the walk yields, and last
# the control, a file name the walk leaves out.
ARTIFACT_LIKE = (
    "state.db.retired-wal-1-2/data.db",
    "state.db.pre-update-emergency-1/data.db",
    "state.db.pre-update-emergency.db",
    "state.db.pre-update-emergency-1.bak",
)


@pytest.mark.parametrize(
    "place", ["plugin-data/ordinary/", "profiles/coder/plugin-data/ordinary/"]
)
def test_state_snapshot_holds_a_store_named_like_an_artifact_when_the_walk_yields_it(
    tmp_path, place
):
    root, rels = tmp_path / "root", [place + name for name in ARTIFACT_LIKE]
    for rows, rel in enumerate(rels, start=1):
        make_store(root, rel, rows)
    saved = tmp_path / "snapshots" / "state" / "NEW"
    expected = walked(root, saved)
    assert all((root / f"{rel}-wal").stat().st_size > 0 for rel in rels)
    make_actions(tmp_path).take_snapshot("NEW")

    assert sorted(published(saved)) == expected
    assert [rel in expected for rel in rels] == [True, True, True, False]
    for rows, rel in enumerate(rels[:-1], start=1):
        with contextlib.closing(sqlite3.connect(saved / rel)) as copy:
            assert copy.execute("SELECT count(*) FROM notes").fetchone() == (rows,), rel


# A plugin may take any name and give its store any file name (plugins/plugin_storage.py): names
# that backup.py gives its own directories and artifacts, and file names that end like a sidecar.
# The ordinary names, plugin-data/ordinary/data.db among them, are the controls.
PLUGIN_NAMES = (
    "backups", "state-snapshots", "checkpoints", "browser-profile", "browser-profiles",
    "node_modules", "site-packages", "venv", "state.db.retired-wal-capture",
    "ordinary", "attachments", "workspaces", "hermes-agent",
)
STORE_NAMES = ("audit-wal", "audit-shm", "audit-journal", "facts.sqlite", "facts.sqlite3", "store")


@pytest.mark.parametrize(
    "rel",
    [f"plugin-data/{name}/data.db" for name in PLUGIN_NAMES]
    + [f"plugin-data/ordinary/{name}" for name in STORE_NAMES],
)
def test_state_snapshot_holds_a_plugin_store_exactly_when_the_walk_yields_it(
    tmp_path, rel
):
    root = tmp_path / "root"
    make_store(root, rel, 3)
    saved = tmp_path / "snapshots" / "state" / "NEW"
    expected = walked(root, saved)
    assert (root / f"{rel}-wal").stat().st_size > 0
    make_actions(tmp_path).take_snapshot("NEW")

    files = published(saved)
    assert sorted(files) == expected  # a store not named .db with its own log and index
    if f"{rel}-wal" in expected:  # the log its stopped writer left, as it is beside its image
        assert files[f"{rel}-wal"] == (root / f"{rel}-wal").read_bytes()
    if rel in expected:
        with contextlib.closing(sqlite3.connect(saved / rel)) as copy:
            assert copy.execute("SELECT count(*) FROM notes").fetchone() == (3,)


# A store whose image is damaged: the metrics store of the root and of a profile
# (observability/shared_metrics.py) and a plugin's stores, under any name.
@pytest.mark.parametrize(
    "rel",
    [
        "telemetry/shared_metrics/metrics.sqlite3",
        "profiles/coder/telemetry/shared_metrics/metrics.sqlite3",
        "plugin-data/ordinary/facts.sqlite",
        "plugin-data/ordinary/data.db",
    ],
)
def test_state_snapshot_refuses_a_damaged_database_and_copies_a_file_without_the_header(
    tmp_path, rel
):
    root, snapshots = tmp_path / "root", tmp_path / "snapshots"
    (root / rel).parent.mkdir(parents=True)  # no log beside it, which could hold its pages
    header = backup._SQLITE_HEADER
    (root / rel).write_bytes(header + bytes(4096 - len(header)))  # the header, then no database
    wal_database(root / "state.db", 2)
    actions = make_actions(tmp_path)
    with pytest.raises(RuntimeError, match=f"could not copy {rel}$"):
        actions.take_snapshot("NEW")
    assert list(snapshots.rglob("*")) == [snapshots / "state"]  # nothing published or staged
    (root / rel).write_bytes(bytes(4096))  # the header overwritten too: a file like any other
    actions.take_snapshot("NEW")
    assert published(snapshots / "state" / "NEW")[rel] == bytes(4096)


def test_state_snapshot_inside_the_root_copies_the_walks_list_from_before_its_first_copy(tmp_path):
    root = tmp_path / "root"
    wal_database(root / "state.db", 2)
    (root / "config.yaml").write_bytes(b"model: root\n")
    assert "kept-snapshots" not in backup._EXCLUDED_DIRS  # else the walk never enters it
    actions = make_actions(tmp_path, snapshot_root=root / "kept-snapshots")
    state = actions.snapshot_root / "state"
    # An earlier release snapshot in the root, which the walk must skip.
    make_actions(tmp_path, snapshot_root=root / "release-snapshots").take_snapshot("EARLIER")
    actions.save_config_snapshot("CONFIG")
    actions.take_snapshot("OLD")
    expected = walked(root, state / "NEW")
    actions.take_snapshot("NEW")

    files = sorted(published(state / "NEW"))
    assert files == expected
    assert "state.db" in files
    assert [rel for rel in files if "release-snapshots" in Path(rel).parts] == []
    # Nothing of its own staging or copy: the walk's list was taken before its first copy.
    own = ("kept-snapshots/.state-NEW", "kept-snapshots/state/NEW/")
    assert [rel for rel in files if rel.startswith(own)] == []


def test_state_snapshot_is_not_published_when_a_file_is_not_copied(tmp_path, monkeypatch):
    root = tmp_path / "root"
    root.mkdir()
    (root / "config.yaml").write_bytes(b"model: root\n")
    wal_database(root / "state.db", 1)
    real_copy2 = shutil.copy2

    def refuse_config(src, dst, **options):
        if Path(src).name == "config.yaml":
            raise PermissionError(13, "Permission denied", str(src))
        return real_copy2(src, dst, **options)

    monkeypatch.setattr(shutil, "copy2", refuse_config)
    with pytest.raises(RuntimeError, match="config.yaml"):
        make_actions(tmp_path).take_snapshot("NEW")
    assert not (tmp_path / "snapshots" / "state" / "NEW").exists()


def test_state_snapshot_of_a_missing_root_home_raises_and_publishes_nothing(tmp_path):
    snapshots = tmp_path / "snapshots"
    wal_database(tmp_path / "root" / "state.db", 1)
    actions = make_actions(tmp_path)
    actions.take_snapshot("OLD")
    shutil.rmtree(tmp_path / "root")  # the walk would yield nothing: an empty snapshot
    with pytest.raises(OSError):
        actions.take_snapshot("NEW")
    assert [path.name for path in snapshots.iterdir()] == ["state"]  # nothing staged either
    assert [path.name for path in (snapshots / "state").iterdir()] == ["OLD"]


@pytest.mark.parametrize("role", ["gateway", "serve"])
def test_state_snapshot_refuses_while_a_platform_unit_is_active(tmp_path, monkeypatch, role):
    root, snapshots = tmp_path / "root", tmp_path / "snapshots"
    wal_database(root / "state.db", 2)
    (root / "config.yaml").write_bytes(b"model: root\n")
    actions = make_actions(tmp_path)
    monkeypatch.setenv("STAND_IN_ACTIVE", UNITS[role])
    with pytest.raises(RuntimeError, match=f"the {role} unit is active"):
        actions.take_snapshot("NEW")
    assert not snapshots.exists()  # nothing copied, staged or even made

    # The sandbox tunnel is no platform unit: the release keeps it up.
    monkeypatch.setenv("STAND_IN_ACTIVE", UNITS["sandbox-tunnel"])
    expected = walked(root, snapshots / "state" / "NEW")
    actions.take_snapshot("NEW")
    assert sorted(published(snapshots / "state" / "NEW")) == expected == ["config.yaml", "state.db"]


@contextlib.contextmanager
def umask(mask: int):
    previous = os.umask(mask)
    try:
        yield
    finally:
        os.umask(previous)


def snapshot_beside_a_public_file(public: Path) -> Path:
    """Under umask 022, snapshot a private home into an open snapshot root that also holds a
    public placeholder file. Returns the state snapshot directory."""
    root, snapshots = public / "root", public / "snapshots"
    with umask(0o022):
        root.mkdir(mode=0o700)
        wal_database(root / "state.db", 1)
        (root / "state.db").chmod(0o600)
        snapshots.mkdir()
        (snapshots / "placeholder.txt").write_text("public placeholder\n")
        make_actions(public).take_snapshot("NEW")
    return snapshots / "state"


def open_to_others(state: Path) -> dict[str, str]:
    """Each snapshot directory or copy that its group or other users may reach, with its mode."""
    return {
        path.relative_to(state.parent).as_posix(): oct(stat.S_IMODE(path.stat().st_mode))
        for path in [state, *state.rglob("*")]
        if path.stat().st_mode & 0o077
    }


def test_state_snapshot_stays_private_under_an_open_umask_and_root(tmp_path):
    state = snapshot_beside_a_public_file(tmp_path)

    assert (state / "NEW" / "state.db").is_file()
    assert open_to_others(state) == {}


def nobody() -> tuple[int, int] | None:
    """The unprivileged user nobody and its group, when this process may switch to them."""
    try:
        import pwd

        entry = pwd.getpwnam("nobody")
    except (ImportError, KeyError):
        return None
    return (entry.pw_uid, entry.pw_gid) if os.geteuid() == 0 else None


@pytest.mark.skipif(nobody() is None, reason="needs a process that may switch to the user nobody")
def test_another_user_cannot_read_a_state_snapshot():
    uid, gid = nobody()

    def reads(path: Path) -> bool:
        attempt = subprocess.run(
            ["cat", str(path)], user=uid, group=gid, extra_groups=[], cwd="/", capture_output=True
        )
        return attempt.returncode == 0

    # Pytest's own temporary root may be closed to other users, so the public parent is made here.
    with tempfile.TemporaryDirectory(prefix="release-snapshot-") as name:
        public = Path(name)
        public.chmod(0o755)
        state = snapshot_beside_a_public_file(public)
        assert reads(public / "snapshots" / "placeholder.txt")  # the control: nobody gets this far
        assert not reads(public / "root" / "state.db")
        copies = sorted(state.rglob("*.db"))
        assert [copy.name for copy in copies] == ["state.db"]
        assert [copy.name for copy in copies if reads(copy)] == []
        assert open_to_others(state) == {}


def test_config_snapshot_round_trip_restores_exact_bytes(tmp_path):
    root = tmp_path / "root"
    saved = {
        "config.yaml": b"model: root\n",
        ".env": b"ROOT_KEY=saved\n",
        "profiles/coder/config.yaml": b"model: coder\r\n\x00\xff",
        "profiles/coder/.env": b"CODER_KEY=saved\n",
    }
    for rel, data in saved.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(data)
    # A deleted profile is not served, so its configuration is not part of the set.
    gone = root / "profiles" / "gone"
    gone.mkdir()
    (gone / "config.yaml").write_bytes(b"model: gone\n")
    mark_named_profile_deleted(gone)
    actions = make_actions(tmp_path)
    with pytest.raises(RuntimeError):
        actions.restore_config()  # nothing saved yet

    actions.save_config_snapshot("release")
    for rel in [*saved, "profiles/gone/config.yaml"]:
        (root / rel).write_bytes(b"changed\n")
    actions.restore_config()

    assert {rel: (root / rel).read_bytes() for rel in saved} == saved
    assert (gone / "config.yaml").read_bytes() == b"changed\n"


def test_config_restore_removes_files_created_after_the_save(tmp_path):
    root = tmp_path / "root"
    reviewer = root / "profiles" / "reviewer"
    reviewer.mkdir(parents=True)
    (root / "config.yaml").write_bytes(b"model: root\n")
    (reviewer / "config.yaml").write_bytes(b"model: reviewer\n")
    actions = make_actions(tmp_path)
    actions.save_config_snapshot("release")
    (root / ".env").write_bytes(b"CREATED=after the save\n")
    # A profile deleted after the save is no longer served: its files stay as they are.
    mark_named_profile_deleted(reviewer)
    for name in ("config.yaml", ".env"):
        (reviewer / name).write_bytes(b"changed\n")
    actions.restore_config()

    assert not (root / ".env").exists()
    assert (root / "config.yaml").read_bytes() == b"model: root\n"
    assert [(reviewer / name).read_bytes() for name in ("config.yaml", ".env")] == [b"changed\n"] * 2


def test_config_restore_recreates_a_removed_profile_directory(tmp_path):
    root = tmp_path / "root"
    coder = root / "profiles" / "coder"
    coder.mkdir(parents=True)
    saved = {"config.yaml": b"model: root\n", "profiles/coder/config.yaml": b"model: coder\n"}
    for rel, data in saved.items():
        (root / rel).write_bytes(data)
    actions = make_actions(tmp_path)
    actions.save_config_snapshot("release")
    shutil.rmtree(coder)
    actions.restore_config()

    assert {rel: (root / rel).read_bytes() for rel in saved} == saved
    assert stat.S_IMODE(coder.stat().st_mode) == 0o700


def test_a_failed_config_save_keeps_the_earlier_save(tmp_path, monkeypatch):
    root = tmp_path / "root"
    root.mkdir()
    (root / "config.yaml").write_bytes(b"model: saved\n")
    actions = make_actions(tmp_path)
    actions.save_config_snapshot("NEW")
    (root / "config.yaml").write_bytes(b"model: changed\n")
    saved, real_replace, refused = tmp_path / "snapshots" / "config" / "NEW", os.replace, []

    def publication_fails(src, dst):
        if Path(dst) == saved and not refused:  # only the publication of the second save
            refused.append(src)
            raise PermissionError(13, "Permission denied", str(dst))
        real_replace(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", publication_fails)
        with pytest.raises(PermissionError):
            actions.save_config_snapshot("NEW")
    assert refused
    assert (saved / "config.yaml").is_file(), "the earlier save is gone"
    assert (saved / "config.yaml").read_bytes() == b"model: saved\n"
    assert sorted(path.name for path in saved.parent.iterdir()) == ["NEW"]
    actions.restore_config()
    assert (root / "config.yaml").read_bytes() == b"model: saved\n"


# The configuration set (S-D) of a root home with one profile home.
CONFIG_SET = ("config.yaml", ".env", "profiles/coder/config.yaml", "profiles/coder/.env")


def saved_then_changed(tmp_path: Path) -> tuple[ReleaseHostActions, Path, dict[str, bytes]]:
    """Save the configuration set, then change each of its files live, so that a restore shows in
    every one. Returns the actions, the save, and the live files with their changed bytes."""
    root = tmp_path / "root"
    for rel in CONFIG_SET:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(f"saved {rel}\n".encode())
    actions = make_actions(tmp_path)
    actions.save_config_snapshot("release")
    changed = {rel: f"changed {rel}\n".encode() for rel in CONFIG_SET}
    for rel, data in changed.items():
        (root / rel).write_bytes(data)
    return actions, tmp_path / "snapshots" / "config" / "release", changed


# A save that does not hold the whole configuration set would remove the live files it lacks, so
# the restore refuses it before any live file changes: each one keeps its exact bytes.
def test_config_restore_refuses_an_empty_save_and_keeps_every_live_file(tmp_path):
    actions, saved, changed = saved_then_changed(tmp_path)
    shutil.rmtree(saved)
    saved.mkdir()
    with pytest.raises(FileNotFoundError, match="config.yaml"):
        actions.restore_config()
    assert published(tmp_path / "root") == changed


def test_config_restore_refuses_a_save_of_unrelated_files_and_keeps_every_live_file(tmp_path):
    actions, saved, changed = saved_then_changed(tmp_path)
    shutil.rmtree(saved)
    for rel in ("notes.txt", "state.db", "profiles/coder/memories/MEMORY.md"):
        (saved / rel).parent.mkdir(parents=True, exist_ok=True)
        (saved / rel).write_bytes(b"not configuration\n")
    with pytest.raises(ValueError, match="no configuration file"):
        actions.restore_config()
    assert published(tmp_path / "root") == changed


def test_config_restore_refuses_a_save_with_an_unreadable_file_and_keeps_every_live_file(
    tmp_path, monkeypatch
):
    actions, saved, changed = saved_then_changed(tmp_path)
    unreadable, read_bytes = saved / "profiles" / "coder" / "config.yaml", Path.read_bytes
    unreadable.chmod(0)  # sorted last: a restore that read as it went would change the rest first

    def read_or_deny(path):  # root reads any file: the denial is injected here
        if path == unreadable:
            raise PermissionError(13, "Permission denied", str(path))
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", read_or_deny)
    with pytest.raises(PermissionError):
        actions.restore_config()
    assert published(tmp_path / "root") == changed


def test_config_restore_of_a_complete_save_puts_back_every_saved_file(tmp_path):
    actions, saved, changed = saved_then_changed(tmp_path)
    assert sorted(published(saved)) == sorted(changed)
    actions.restore_config()
    assert published(tmp_path / "root") == {rel: f"saved {rel}\n".encode() for rel in CONFIG_SET}


# Card 5: the route entries a release writes in its forward move. The plain form of a config.yaml
# with an API route list (release_routes.py), here with multibyte text before it.
ROUTE_TEXT = (
    "model: 模型é\ngateway:\n  api_server:\n    allowed_routes:\n      - GET /v1/models\n"
).encode()
CODER_TEXT = ROUTE_TEXT.replace("模型é".encode(), b"coder")
ADD_JOBS = RouteChange("default", ("GET /v1/jobs",), ())
ADD_RUNS = RouteChange("coder", ("POST /v1/runs",), ())
WITH_JOBS = ROUTE_TEXT + b"      - GET /v1/jobs\n"
WITH_RUNS = CODER_TEXT + b"      - POST /v1/runs\n"
SAVE_ROOT_AND_CODER = ("config.yaml", "profiles/coder/config.yaml")
# The write stages each file under a new random name in the folder of the live file, made by an
# exclusive create. OLD_NAME is the fixed name that the previous version used; STEM starts each
# name of the write now, and STAGING_NAME matches one whole name.
OLD_NAME = ".config.yaml.release-routes"
STEM = ".config.yaml.release-routes-"
STAGING_NAME = re.compile(r"\.config\.yaml\.release-routes-[0-9a-f]{16}")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def routes_saved(
    tmp_path: Path, plan: RoutePlan | None = None, *, coder: bytes = CODER_TEXT
) -> ReleaseHostActions:
    """Save the root home's config.yaml and the coder profile's, as ROUTE_TEXT and ``coder``, as
    the release does before its pause, and set the plan: by default one added entry for each."""
    root = tmp_path / "root"
    (root / "profiles" / "coder").mkdir(parents=True)
    (root / "config.yaml").write_bytes(ROUTE_TEXT)
    (root / "profiles" / "coder" / "config.yaml").write_bytes(coder)
    actions = make_actions(tmp_path)
    actions.save_config_snapshot("release")
    actions.planned_routes = RoutePlan((ADD_JOBS, ADD_RUNS), ()) if plan is None else plan
    return actions


@contextlib.contextmanager
def no_byte_can_be_written():
    """The kernel refuses each write that would make a file longer than zero bytes: a file can be
    made and opened for writing, never filled. Python ignores SIGXFSZ, so the write raises."""
    import resource  # Unix only: at module level it would stop this file loading on Windows

    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    ignored = signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, hard))
    try:
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
        signal.signal(signal.SIGXFSZ, ignored)


@contextlib.contextmanager
def spied(monkeypatch, tmp_path: Path, after_read=None):
    """Note, in order and below tmp_path, each Path.read_bytes ("read", with the bytes it gave),
    each os.open ("open": a file is made) and each os.replace ("replace" onto the path, with the
    bytes of the file moved) as (kind, path, bytes). The real calls are still made, and
    ``after_read(path)`` runs right after each read."""
    events, read_bytes, os_open, os_replace = [], Path.read_bytes, os.open, os.replace

    def read(path):
        data = read_bytes(path)
        if tmp_path in path.parents:
            events.append(("read", path, data))
        if after_read:
            after_read(path)
        return data

    def opened(path, *args, **kwargs):
        if tmp_path in Path(path).parents:
            events.append(("open", Path(path), None))
        return os_open(path, *args, **kwargs)

    def replaced(source, destination):
        if tmp_path in Path(destination).parents:
            events.append(("replace", Path(destination), read_bytes(Path(source))))
        os_replace(source, destination)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_bytes", read)
        patch.setattr(os, "open", opened)
        patch.setattr(os, "replace", replaced)
        yield events


def assert_changed_after_the_save(raised: pytest.ExceptionInfo, rel: str) -> None:
    """The message names the file by its path below the root home, and says that it changed, or
    is missing, after the configuration snapshot was saved."""
    message = str(raised.value)
    assert message.startswith(f"{rel} ")
    assert "changed or is missing after the configuration snapshot was saved" in message


def test_the_empty_plan_reads_and_writes_no_file(tmp_path):
    """Point 7 a and 8, and acceptance E: no root home, no snapshot root and no name, so a read
    would raise and a write would make a file; the same for a name whose save does not exist."""
    actions = make_actions(tmp_path)
    assert actions.planned_routes == RoutePlan((), ())
    before = sorted(tmp_path.rglob("*"))
    snapshot = {"config.yaml": "digest"}

    for plan in (RoutePlan((), ()), RoutePlan((), (RouteNote("default", "GET /v1/x", ALREADY_ADMITTED),))):
        actions.planned_routes = plan
        for name in ("", "gone"):
            actions.config_snapshot = name
            assert actions.write_route_entries() is None
            for version in ("gone", "another version"):
                expected = actions.expected_config(version, snapshot)
                assert expected == snapshot and expected is not snapshot
    assert sorted(tmp_path.rglob("*")) == before


def test_the_empty_plan_reads_no_file_that_exists_and_writes_none(tmp_path, monkeypatch):
    """Point 7 a, with every file in place: each live file differs from its save, so a check of it
    would raise, and the saves can be read, so a read would be seen. Without a planned change,
    whether the plan holds notes or not, nothing is read, made or moved."""
    actions = routes_saved(tmp_path)
    for rel in SAVE_ROOT_AND_CODER:
        (tmp_path / "root" / rel).write_bytes(b"another writer\n")
    before = published(tmp_path)
    snapshot = {"config.yaml": "digest"}
    noted = RoutePlan((), (RouteNote("default", "GET /v1/x", ALREADY_ADMITTED),))

    for plan in (RoutePlan((), ()), noted):
        actions.planned_routes = plan
        with spied(monkeypatch, tmp_path) as events:
            assert actions.write_route_entries() is None
            assert actions.expected_config("release", snapshot) == snapshot
        assert events == []
    assert published(tmp_path) == before


def test_the_actions_have_no_route_plan_so_the_hosts_route_plan_is_the_readers(tmp_path, monkeypatch):
    """The owner's reason for the name planned_routes: release_cmd._Host gives each name that the
    actions have to the actions, so an attribute route_plan on them would answer guard G13's
    host.route_plan(prev, new) in place of the reader's method, and before the cutover it would
    read the pause for it."""
    from hermes_cli import release_cmd

    reads = []
    monkeypatch.setattr(release_cmd, "_token", lambda: reads.append("pause") or "stand-in-token")
    actions = make_actions(tmp_path)
    reader = LiveHostReader(
        checkout=tmp_path / "checkout", root_home=tmp_path / "root", units=UNITS,
        snapshot_root=tmp_path / "snapshots", snapshot_name="NEW",
    )
    host = release_cmd._Host(reader, actions, "stand-in-token")

    assert not hasattr(actions, "route_plan")
    assert actions.planned_routes == RoutePlan((), ())
    assert callable(LiveHostReader.route_plan)
    assert host.route_plan == reader.route_plan  # the reader's method, found through the host
    assert reads == [] and (host.cut_over, host.refused) == (False, False)


@pytest.mark.linux_only
def test_route_entries_replace_each_live_file_by_the_rewritten_saved_copy(tmp_path, monkeypatch):
    """Point 7 b to d, in plan order (the coder file first): each live file equals its save when
    the write comes, and is replaced by the rewrite of its saved copy. A file the plan does not
    name stays as it is, no staging file is left, and each live file now has the digest
    expected_config gives."""
    actions = routes_saved(tmp_path, RoutePlan((ADD_RUNS, ADD_JOBS), ()))
    root = tmp_path / "root"
    (root / ".env").write_bytes(b"KEY=live\n")
    saved_digests = {rel: sha256(data) for rel, data in zip(SAVE_ROOT_AND_CODER, (ROUTE_TEXT, CODER_TEXT))}
    replaced, real_replace = [], os.replace

    def replace(src, dst):
        replaced.append((Path(src), Path(dst)))
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", replace)
    actions.write_route_entries()

    # One rename for each file, from a staging file beside it: its folder and the pattern of its
    # random name are fixed, its name is not.
    assert [(src.parent, bool(STAGING_NAME.fullmatch(src.name)), dst) for src, dst in replaced] == [
        (root / "profiles" / "coder", True, root / "profiles" / "coder" / "config.yaml"),
        (root, True, root / "config.yaml"),
    ]
    assert published(root) == {
        "config.yaml": WITH_JOBS, "profiles/coder/config.yaml": WITH_RUNS, ".env": b"KEY=live\n",
    }
    assert actions.expected_config("release", saved_digests) == {
        rel: sha256(data) for rel, data in zip(SAVE_ROOT_AND_CODER, (WITH_JOBS, WITH_RUNS))
    }


@pytest.mark.linux_only
def test_the_planned_live_files_are_read_for_their_digests_before_the_first_rename_only(
    tmp_path, monkeypatch
):
    """Point 7, the check and d: each planned live file is read once, the file the plan does not
    name is not read, and no live file is read once the first rename is asked for. What is written
    is the rewrite of the saved bytes, whatever the live file holds after its read: another writer
    changes each file right after it was read, and that change is neither found nor kept
    (accepted limit 26: one check before the first write, and no lock)."""
    actions = routes_saved(tmp_path, RoutePlan((ADD_RUNS, ADD_JOBS), ()))
    root = tmp_path / "root"
    (root / ".env").write_bytes(b"KEY=live\n")

    def another_writer(path):
        if root in path.parents:
            path.write_bytes(b"another writer after the check\n")

    with spied(monkeypatch, tmp_path, another_writer) as events:
        actions.write_route_entries()

    live_reads = [
        (at, path, data)
        for at, (kind, path, data) in enumerate(events)
        if kind == "read" and root in path.parents
    ]
    first_rename = next(at for at, (kind, _, _) in enumerate(events) if kind == "replace")
    renames = [(path, data) for kind, path, data in events if kind == "replace"]
    assert sorted((path, data) for _, path, data in live_reads) == [
        (root / "config.yaml", ROUTE_TEXT),
        (root / "profiles" / "coder" / "config.yaml", CODER_TEXT),
    ]
    assert all(at < first_rename for at, _, _ in live_reads)
    assert renames == [
        (root / "profiles" / "coder" / "config.yaml", apply_routes(CODER_TEXT, ADD_RUNS)),
        (root / "config.yaml", apply_routes(ROUTE_TEXT, ADD_JOBS)),
    ]
    assert published(root) == {
        "config.yaml": WITH_JOBS,
        "profiles/coder/config.yaml": WITH_RUNS,
        ".env": b"KEY=live\n",
    }


@pytest.mark.parametrize(
    ("changes", "edited"),
    [
        ((ADD_JOBS,), "config.yaml"),
        ((ADD_RUNS,), "profiles/coder/config.yaml"),
        ((ADD_JOBS, ADD_RUNS), "profiles/coder/config.yaml"),
        ((ADD_RUNS, ADD_JOBS), "config.yaml"),
    ],
    ids=["default role", "profile role", "second of two: a profile", "second of two: the default"],
)
def test_a_planned_file_that_differs_from_its_save_raises_before_any_file_is_made(
    tmp_path, monkeypatch, changes, edited
):
    """Point 7, the check, for the default role, for a profile role, and for two roles of which
    only the second in plan order was edited by another writer after the save: the first is not
    written either. No file is made, no rename is asked for, and no live file or saved copy
    changes."""
    actions = routes_saved(tmp_path, RoutePlan(changes, ()))
    live = tmp_path / "root" / edited
    live.write_bytes(live.read_bytes() + b"# another writer\n")
    before = published(tmp_path)

    with spied(monkeypatch, tmp_path) as events, pytest.raises(RuntimeError) as raised:
        actions.write_route_entries()

    assert_changed_after_the_save(raised, edited)
    assert {kind for kind, _, _ in events} == {"read"}
    assert published(tmp_path) == before


@pytest.mark.parametrize(
    "live",
    [
        b"",
        ROUTE_TEXT.replace("é".encode(), "è".encode()),
        ROUTE_TEXT.replace(b"model", b"mod\x00l"),
        ROUTE_TEXT + b"\x00",
        ROUTE_TEXT.replace(b"\n", b"\r\n"),
        ROUTE_TEXT.replace("é".encode(), b"\xc3\x28"),
        ROUTE_TEXT.removesuffix(b"\n"),
    ],
    ids=[
        "empty",
        "one multibyte character",
        "a NUL byte in a word",
        "a NUL byte at the end",
        "carriage returns",
        "not UTF-8",
        "no final newline",
    ],
)
def test_a_live_file_that_differs_from_its_save_in_any_byte_raises(tmp_path, monkeypatch, live):
    """Point 7, the check compares bytes and never decoded text: the empty file against a save
    with text, one multibyte character (the same length), a NUL byte, and three differences that
    a reader of text would not see or would not read (carriage returns, bytes that are no UTF-8,
    the last newline)."""
    actions = routes_saved(tmp_path, RoutePlan((ADD_JOBS,), ()))
    (tmp_path / "root" / "config.yaml").write_bytes(live)
    before = published(tmp_path)

    with spied(monkeypatch, tmp_path) as events, pytest.raises(RuntimeError) as raised:
        actions.write_route_entries()

    assert_changed_after_the_save(raised, "config.yaml")
    assert {kind for kind, _, _ in events} == {"read"}
    assert published(tmp_path) == before


@pytest.mark.linux_only
def test_a_live_file_with_the_bytes_of_its_multibyte_save_passes_whatever_its_mode_and_time(
    tmp_path,
):
    """Point 7, the control of the cases above: the live file holds the same multibyte bytes as
    its save, with another mode and another time, and is replaced by the rewrite of the save."""
    actions = routes_saved(tmp_path, RoutePlan((ADD_JOBS,), ()))
    live = tmp_path / "root" / "config.yaml"
    saved = tmp_path / "snapshots" / "config" / "release" / "config.yaml"
    saved.chmod(0o640)
    live.chmod(0o600)
    os.utime(live, (0, 0))
    assert "模型é".encode() in saved.read_bytes() and live.read_bytes() == saved.read_bytes()
    assert stat.S_IMODE(live.stat().st_mode) != stat.S_IMODE(saved.stat().st_mode)
    assert live.stat().st_mtime != saved.stat().st_mtime

    actions.write_route_entries()

    assert live.read_bytes() == WITH_JOBS


@pytest.mark.parametrize(
    "edited", ["config.yaml", "profiles/coder/config.yaml"], ids=["first in plan", "second in plan"]
)
@pytest.mark.parametrize(
    "instead",
    ["nothing", "a directory", pytest.param("a dangling link", marks=pytest.mark.linux_only)],
)
def test_a_planned_file_that_is_no_file_raises_before_any_file_is_made(
    tmp_path, monkeypatch, edited, instead
):
    """Point 7, the check: a live file that is missing, a directory, or a link to nothing counts
    as different from its save. In the plan (the root first, then the coder profile) it is the
    first file or the second, and the first is not written either."""
    actions = routes_saved(tmp_path)
    live = tmp_path / "root" / edited
    live.unlink()
    if instead == "a directory":
        live.mkdir()
    elif instead == "a dangling link":
        live.symlink_to(live.with_name("nowhere.yaml"))
    before = (sorted(tmp_path.rglob("*")), published(tmp_path))

    with spied(monkeypatch, tmp_path) as events, pytest.raises(RuntimeError) as raised:
        actions.write_route_entries()

    assert_changed_after_the_save(raised, edited)
    assert {kind for kind, _, _ in events} == {"read"}
    assert (sorted(tmp_path.rglob("*")), published(tmp_path)) == before


@pytest.mark.parametrize(
    "unreadable", ["config.yaml", "profiles/coder/config.yaml"], ids=["first in plan", "second in plan"]
)
def test_a_live_file_whose_read_raises_raises_its_own_error_before_any_file_is_made(
    tmp_path, monkeypatch, unreadable
):
    """Point 7, the check: the read of a live file that exists is not caught, so the error is the
    file system's own and not the one for a changed file. The fault is injected for that path
    alone, since root reads any file."""
    actions = routes_saved(tmp_path)
    path, read_bytes = tmp_path / "root" / unreadable, Path.read_bytes

    def read_or_fail(self):
        if self == path:
            raise OSError(errno.EIO, "Input/output error", str(self))
        return read_bytes(self)

    before = published(tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_bytes", read_or_fail)
        with spied(monkeypatch, tmp_path) as events, pytest.raises(OSError) as raised:
            actions.write_route_entries()

    assert (raised.value.errno, raised.value.filename) == (errno.EIO, str(path))
    assert {kind for kind, _, _ in events} == {"read"}
    assert published(tmp_path) == before


def coder_config_as(tmp_path: Path, kind: str) -> Path:
    """The coder profile's live config.yaml, which holds the bytes of its save, as a regular file or
    as a link to a file outside the root home. Returns the file that holds the bytes: the live
    file itself, or the link's target."""
    live = tmp_path / "root" / "profiles" / "coder" / "config.yaml"
    if kind == "a regular file":
        return live
    target = tmp_path / "elsewhere" / "config.yaml"
    target.parent.mkdir()
    target.write_bytes(CODER_TEXT)
    live.unlink()
    live.symlink_to(target)
    return target


@pytest.mark.parametrize(
    "kind",
    ["a regular file", pytest.param("a symbolic link", marks=pytest.mark.linux_only)],
)
def test_a_planned_profile_marked_deleted_after_the_save_raises_before_any_file_is_made(
    tmp_path, monkeypatch, kind
):
    """Point 7 c: the first change, for the root home, is fine; the second names the coder profile,
    marked deleted after the save, whose config.yaml still holds the saved bytes. The restore
    skips a deleted profile, so a write into it could not be taken back: nothing is written, for
    either change. The live file of the deleted profile is not even read, and its link and the
    link's target keep what they hold."""
    actions = routes_saved(tmp_path)
    coder = tmp_path / "root" / "profiles" / "coder"
    target = coder_config_as(tmp_path, kind)
    mark_named_profile_deleted(coder)
    before = (sorted(tmp_path.rglob("*")), published(tmp_path))

    with spied(monkeypatch, tmp_path) as events, pytest.raises(
        RuntimeError, match=r"^profiles/coder/config\.yaml .*marked deleted"
    ):
        actions.write_route_entries()

    assert {event for event, _, _ in events}.isdisjoint({"open", "replace"})
    assert [path for _, path, _ in events if coder in path.parents] == []
    assert (sorted(tmp_path.rglob("*")), published(tmp_path)) == before
    assert list(tmp_path.rglob(".config.yaml.release-routes*")) == []
    assert (tmp_path / "root" / "config.yaml").read_bytes() == ROUTE_TEXT
    assert target.read_bytes() == CODER_TEXT
    assert (coder / "config.yaml").is_symlink() == (kind == "a symbolic link")
    if kind == "a symbolic link":
        assert os.readlink(coder / "config.yaml") == str(target)


@pytest.mark.linux_only
@pytest.mark.parametrize("kind", ["a regular file", "a symbolic link"])
def test_the_same_plan_is_written_when_the_profile_is_not_marked_deleted(
    tmp_path, monkeypatch, kind
):
    """The control of the refusal above, with no tombstone: both files are written, and a link
    stays in place while its target is written. The question whether a profile is marked deleted
    is put for the planned profile's home alone: the role default lives in the root home and is
    never asked."""
    actions = routes_saved(tmp_path)
    coder = tmp_path / "root" / "profiles" / "coder"
    target = coder_config_as(tmp_path, kind)
    asked, really_asked = [], release_host_actions.named_profile_is_deleted

    def ask(home):
        asked.append(Path(home))
        return really_asked(home)

    monkeypatch.setattr(release_host_actions, "named_profile_is_deleted", ask)
    actions.write_route_entries()

    assert (tmp_path / "root" / "config.yaml").read_bytes() == WITH_JOBS
    assert target.read_bytes() == WITH_RUNS
    assert (coder / "config.yaml").is_symlink() == (kind == "a symbolic link")
    assert asked == [coder]
    assert list(tmp_path.rglob(".config.yaml.release-routes*")) == []


@pytest.mark.linux_only
def test_a_plan_for_the_root_home_alone_is_written_and_asks_about_no_profile(tmp_path, monkeypatch):
    """The refusal is for a planned profile alone: the plan names the root home only, so the coder
    profile, marked deleted, is not asked about and does not stop the write. Its file is left as
    it is, as the restore leaves it."""
    actions = routes_saved(tmp_path, RoutePlan((ADD_JOBS,), ()))
    coder = tmp_path / "root" / "profiles" / "coder"
    mark_named_profile_deleted(coder)
    asked, really_asked = [], release_host_actions.named_profile_is_deleted

    def ask(home):
        asked.append(Path(home))
        return really_asked(home)

    monkeypatch.setattr(release_host_actions, "named_profile_is_deleted", ask)
    actions.write_route_entries()

    assert asked == []
    assert (tmp_path / "root" / "config.yaml").read_bytes() == WITH_JOBS
    assert (coder / "config.yaml").read_bytes() == CODER_TEXT
    assert list(tmp_path.rglob(".config.yaml.release-routes*")) == []


def test_a_planned_profile_marked_deleted_and_removed_is_refused_for_its_deletion(tmp_path):
    """The usual end of a profile deletion: the tombstone stays and the directory is removed. The
    error names the deletion and not a missing file, and no directory is made again."""
    actions = routes_saved(tmp_path)
    coder = tmp_path / "root" / "profiles" / "coder"
    shutil.rmtree(coder)
    mark_named_profile_deleted(coder)
    before = (sorted(tmp_path.rglob("*")), published(tmp_path))

    with pytest.raises(RuntimeError, match=r"^profiles/coder/config\.yaml .*marked deleted"):
        actions.write_route_entries()

    assert (sorted(tmp_path.rglob("*")), published(tmp_path)) == before
    assert not coder.exists()


@pytest.mark.parametrize(
    "record", [b"", "删除é\x00\n".encode(), None], ids=["empty", "multibyte and NUL text", "a directory"]
)
def test_the_write_refuses_each_record_of_a_deletion_that_the_restore_skips(tmp_path, record):
    """The mark is the path of the record, and what it holds is never read: an empty record, one
    with multibyte and NUL text, and a directory, as another version of the tool could have left
    them, all mark the profile deleted. The write refuses the profile that the restore skips: the
    restore puts the root's file back and leaves the profile's file as it is."""
    actions = routes_saved(tmp_path)
    root, coder = tmp_path / "root", tmp_path / "root" / "profiles" / "coder"
    (coder.parent / ".deleted").mkdir()
    if record is None:
        (coder.parent / ".deleted" / "coder").mkdir()
    else:
        (coder.parent / ".deleted" / "coder").write_bytes(record)

    with pytest.raises(RuntimeError, match=r"^profiles/coder/config\.yaml .*marked deleted"):
        actions.write_route_entries()

    assert list(tmp_path.rglob(".config.yaml.release-routes*")) == []
    (root / "config.yaml").write_bytes(b"edited\n")
    (coder / "config.yaml").write_bytes(b"edited\n")
    actions.restore_config()
    assert (root / "config.yaml").read_bytes() == ROUTE_TEXT
    assert (coder / "config.yaml").read_bytes() == b"edited\n"


@pytest.mark.parametrize("code", [errno.EACCES, errno.EIO], ids=["permission denied", "input/output"])
def test_a_deleted_profile_test_that_raises_an_os_error_raises_it_before_any_file_is_made(
    tmp_path, monkeypatch, code
):
    """The new read of the check: the root's change, first in the plan, is fine, and the question
    about the coder profile fails. The file system's own error is not caught, so the release is
    taken back, and no file was made or moved. It was put for the coder's home."""
    actions = routes_saved(tmp_path)
    coder = tmp_path / "root" / "profiles" / "coder"
    before = (sorted(tmp_path.rglob("*")), published(tmp_path))

    def ask(home):
        raise OSError(code, os.strerror(code), str(home))

    monkeypatch.setattr(release_host_actions, "named_profile_is_deleted", ask)
    with spied(monkeypatch, tmp_path) as events, pytest.raises(OSError) as raised:
        actions.write_route_entries()

    assert (raised.value.errno, raised.value.filename) == (code, str(coder))
    assert {event for event, _, _ in events}.isdisjoint({"open", "replace"})
    assert (sorted(tmp_path.rglob("*")), published(tmp_path)) == before


def test_the_empty_plan_never_asks_whether_a_profile_is_marked_deleted(tmp_path, monkeypatch):
    """Point 7 a: without a planned change nothing is read, so that question is not put either,
    whether the plan holds notes or not. It is made to raise, and the coder profile is marked, so
    that asking would be seen."""
    actions = routes_saved(tmp_path)
    mark_named_profile_deleted(tmp_path / "root" / "profiles" / "coder")
    before = (sorted(tmp_path.rglob("*")), published(tmp_path))
    noted = RoutePlan((), (RouteNote("default", "GET /v1/x", ALREADY_ADMITTED),))
    asked = []

    def ask(home):
        asked.append(Path(home))
        raise OSError(errno.EIO, "Input/output error", str(home))

    monkeypatch.setattr(release_host_actions, "named_profile_is_deleted", ask)
    for plan in (RoutePlan((), ()), noted):
        actions.planned_routes = plan
        assert actions.write_route_entries() is None

    assert asked == []
    assert (sorted(tmp_path.rglob("*")), published(tmp_path)) == before


def test_the_expected_configuration_does_not_ask_whether_a_profile_is_marked_deleted(
    tmp_path, monkeypatch
):
    """Point 8: only the saved copies are read, so the digests that a readback expects stay what
    the plan gives, whether the coder profile is marked deleted or not. The refusal belongs to the
    write alone."""
    actions = routes_saved(tmp_path)
    mark_named_profile_deleted(tmp_path / "root" / "profiles" / "coder")
    snapshot = {"config.yaml": sha256(ROUTE_TEXT), "profiles/coder/config.yaml": sha256(CODER_TEXT)}

    def ask(home):
        raise AssertionError(f"asked about {home}")

    monkeypatch.setattr(release_host_actions, "named_profile_is_deleted", ask)

    assert actions.expected_config("release", snapshot) == {
        "config.yaml": sha256(WITH_JOBS), "profiles/coder/config.yaml": sha256(WITH_RUNS),
    }
    assert actions.expected_config("prev", snapshot) == snapshot


@pytest.mark.linux_only
def test_a_change_that_names_nothing_to_add_or_remove_still_writes_the_saved_copy(
    tmp_path, monkeypatch
):
    """Point 7 d: the rewrite is the saved copy itself, and the live file, equal to it, is still
    replaced by one rename."""
    actions = routes_saved(tmp_path, RoutePlan((RouteChange("default", (), ()),), ()))
    live = tmp_path / "root" / "config.yaml"

    with spied(monkeypatch, tmp_path) as events:
        actions.write_route_entries()

    assert [(path, data) for kind, path, data in events if kind == "replace"] == [
        (live, ROUTE_TEXT)
    ]
    assert live.read_bytes() == ROUTE_TEXT


@pytest.mark.linux_only
def test_the_live_file_keeps_the_mode_of_its_saved_copy(tmp_path):
    """Point 7 d: the saved copy is 0640 and the live file 0600 when the write comes; the
    process umask, which would take group access from a file made by name, is 077."""
    root = tmp_path / "root"
    root.mkdir()
    (root / "config.yaml").write_bytes(ROUTE_TEXT)
    (root / "config.yaml").chmod(0o640)
    actions = make_actions(tmp_path)
    actions.save_config_snapshot("release")
    saved = tmp_path / "snapshots" / "config" / "release" / "config.yaml"
    assert stat.S_IMODE(saved.stat().st_mode) == 0o640  # the control: the save kept the mode
    actions.planned_routes = RoutePlan((ADD_JOBS,), ())
    (root / "config.yaml").chmod(0o600)

    umask = os.umask(0o077)
    try:
        actions.write_route_entries()
    finally:
        os.umask(umask)

    assert (root / "config.yaml").read_bytes() == WITH_JOBS
    assert stat.S_IMODE((root / "config.yaml").stat().st_mode) == 0o640


@pytest.mark.linux_only
def test_the_staging_file_is_private_before_its_first_byte_and_a_stale_one_is_left_alone(tmp_path):
    """Point 7 d, with a write that fails after the file is open: the kernel refuses the first
    byte. Exactly one new file of the write's name pattern is then beside the live file, 0600 and
    empty although the umask would make a file by name 0666, and the live file is as it was. A
    file that an earlier version left at the old fixed name, 0644 with old bytes, is neither
    written into nor removed."""
    actions = routes_saved(tmp_path, RoutePlan((ADD_JOBS,), ()))
    root = tmp_path / "root"
    # The saved copy is not 0600, whatever the umask of the process that made it.
    (tmp_path / "snapshots" / "config" / "release" / "config.yaml").chmod(0o644)
    stale = root / OLD_NAME
    stale.write_bytes(b"left by an earlier attempt\n")
    stale.chmod(0o644)
    before = set(root.iterdir())

    with umask(0), no_byte_can_be_written(), pytest.raises(OSError) as refused:
        actions.write_route_entries()

    assert refused.value.errno == errno.EFBIG
    made = sorted(set(root.iterdir()) - before)
    assert len(made) == 1 and STAGING_NAME.fullmatch(made[0].name), made
    assert (made[0].read_bytes(), stat.S_IMODE(made[0].stat().st_mode)) == (b"", 0o600)
    assert (root / "config.yaml").read_bytes() == ROUTE_TEXT
    assert (stale.read_bytes(), stat.S_IMODE(stale.stat().st_mode)) == (
        b"left by an earlier attempt\n", 0o644,
    )
    assert set(root.iterdir()) == before | {made[0]}


@pytest.mark.linux_only
def test_a_refused_rename_leaves_the_staging_file_as_a_refused_restore_does(tmp_path, monkeypatch):
    """Point 22: atomic_replace acts as for restore_config. After each refusal the live file is
    as it was, and the staging file stays beside it: the restore's under its fixed name, the
    write's under a random one, here the whole planned text."""
    actions = routes_saved(tmp_path, RoutePlan((ADD_JOBS,), ()))
    root = tmp_path / "root"

    def refuse(src, dst):
        raise PermissionError(errno.EACCES, "Permission denied", str(dst))

    before = published(root)
    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", refuse)
        with pytest.raises(PermissionError):
            actions.restore_config()
        by_restore = set(published(root)) - set(before)
        with pytest.raises(PermissionError):
            actions.write_route_entries()
    by_write = set(published(root)) - set(before) - by_restore

    assert by_restore == {".config.yaml.release-restore"}
    assert len(by_write) == 1 and STAGING_NAME.fullmatch(next(iter(by_write))), by_write
    assert published(root)[next(iter(by_write))] == WITH_JOBS
    assert {rel: published(root)[rel] for rel in before} == before


@pytest.mark.linux_only
def test_a_symbolic_link_keeps_its_link_and_its_real_file_is_written(tmp_path):
    """Point 24: as for restore_config, atomic_replace writes the real file and keeps the link."""
    root, real = tmp_path / "root", tmp_path / "elsewhere" / "config.yaml"
    real.parent.mkdir()
    real.write_bytes(ROUTE_TEXT)
    root.mkdir()
    (root / "config.yaml").symlink_to(real)
    actions = make_actions(tmp_path)
    actions.save_config_snapshot("release")
    actions.planned_routes = RoutePlan((ADD_JOBS,), ())

    actions.write_route_entries()

    assert (root / "config.yaml").is_symlink() and os.readlink(root / "config.yaml") == str(real)
    assert real.read_bytes() == WITH_JOBS
    assert sorted(path.name for path in root.iterdir()) == ["config.yaml"]


def test_a_live_home_that_is_gone_raises_and_is_not_made_again(tmp_path):
    """The write makes no directory: the coder profile's home was removed after the save, so its
    file is missing, and the error is the release's to take back (restore_config makes the home
    again)."""
    actions = routes_saved(tmp_path, RoutePlan((ADD_RUNS,), ()))
    shutil.rmtree(tmp_path / "root" / "profiles" / "coder")
    before = published(tmp_path)

    with pytest.raises(RuntimeError) as raised:
        actions.write_route_entries()

    assert_changed_after_the_save(raised, "profiles/coder/config.yaml")
    assert published(tmp_path) == before
    assert not (tmp_path / "root" / "profiles" / "coder").exists()


@pytest.mark.parametrize(
    "role",
    [
        "", "Coder", "../escape", "a/b", "coder\n", "x" * 65, "-coder", "Default", "default ",
        "模型", "coder\x00",
    ],
)
def test_a_role_name_that_is_not_admitted_raises_before_the_first_write(tmp_path, role):
    """Point 7 c: the first change is for the root home and is fine; the second names a role
    that is no profile name, so nothing is written for either, in any home."""
    bad = RouteChange(role, ("GET /v1/runs",), ())
    actions = routes_saved(tmp_path, RoutePlan((ADD_JOBS, bad), ()))
    before = published(tmp_path)

    with pytest.raises(ValueError, match="role"):
        actions.write_route_entries()
    with pytest.raises(ValueError, match="role"):
        actions.expected_config("release", {})
    assert published(tmp_path) == before


def test_a_role_whose_file_the_save_does_not_hold_raises_before_the_first_write(tmp_path):
    """Point 7 c: the profile exists live, and its config.yaml was made after the save."""
    actions = routes_saved(tmp_path, RoutePlan((ADD_JOBS, RouteChange("writer", ("GET /v1/x",), ())), ()))
    (tmp_path / "root" / "profiles" / "writer").mkdir()
    (tmp_path / "root" / "profiles" / "writer" / "config.yaml").write_bytes(CODER_TEXT)
    before = published(tmp_path)

    with pytest.raises(FileNotFoundError, match="profiles/writer/config.yaml"):
        actions.write_route_entries()
    with pytest.raises(FileNotFoundError, match="profiles/writer/config.yaml"):
        actions.expected_config("release", {})
    assert published(tmp_path) == before


@pytest.mark.parametrize(
    "refused",
    [b"", b"model: coder\n", ROUTE_TEXT + b"\x00", b"\xff\xfe\n", ROUTE_TEXT.replace(b"\n", b"\r\n")],
    ids=["empty", "no route list", "NUL", "not UTF-8", "carriage returns"],
)
def test_a_text_that_apply_routes_refuses_stops_the_write_before_the_first_file(tmp_path, refused):
    """Point 7 e: the saved coder text is refused, the root's, first in the plan, is fine. Each
    error raises with no live file changed, and expected_config raises for the same plan."""
    actions = routes_saved(tmp_path, coder=refused)
    before = published(tmp_path)

    with pytest.raises(RoutePlanError):
        actions.write_route_entries()
    with pytest.raises(RoutePlanError):
        actions.expected_config("release", {})
    assert published(tmp_path) == before


@pytest.mark.parametrize(
    "entry",
    ["GET /café", "GET /v1/runs/١", "GET /v1/x\x00", "GET /v1/files:upload"],
    ids=["multibyte letter", "multibyte digit", "NUL", "colon"],
)
def test_an_added_entry_that_apply_routes_refuses_stops_the_write_before_the_first_file(tmp_path, entry):
    """Point 7 e, the plan's own text: the root's change, first in the plan, is fine; the coder's
    adds an entry outside condition f. No live file changes, and expected_config raises."""
    actions = routes_saved(tmp_path, RoutePlan((ADD_JOBS, RouteChange("coder", (entry,), ())), ()))
    before = published(tmp_path)

    with pytest.raises(RoutePlanError):
        actions.write_route_entries()
    with pytest.raises(RoutePlanError):
        actions.expected_config("release", {})
    assert published(tmp_path) == before


def test_route_entries_need_a_save_that_can_be_read(tmp_path, monkeypatch):
    """Point 7 b: no name, a name with no save, a name that is no snapshot name, and a save with
    an unreadable file (the denial is injected: root reads any file) each raise before a write."""
    actions = routes_saved(tmp_path)
    saved = tmp_path / "snapshots" / "config" / "release"
    before = published(tmp_path)
    unreadable, read_bytes = saved / "profiles" / "coder" / "config.yaml", Path.read_bytes

    def read_or_deny(path):
        if path == unreadable:
            raise PermissionError(errno.EACCES, "Permission denied", str(path))
        return read_bytes(path)

    names = (
        ("", RuntimeError), ("gone", FileNotFoundError), ("../escape", ValueError),
        ("模型", ValueError), ("release\x00", ValueError), ("release\n", ValueError),
    )
    for name, error in names:
        actions.config_snapshot = name
        with pytest.raises(error):
            actions.write_route_entries()
        if name:
            with pytest.raises(error):
                actions.expected_config(name, {})
    actions.config_snapshot = "release"
    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_bytes", read_or_deny)
        with pytest.raises(PermissionError):
            actions.write_route_entries()
        with pytest.raises(PermissionError):
            actions.expected_config("release", {})
    assert published(tmp_path) == before


@pytest.mark.parametrize(
    ("fault", "error", "message"),
    [
        ("unreadable copy", PermissionError, "Permission denied"),
        ("stray file", ValueError, "no configuration file"),
        pytest.param("pipe", OSError, "not a file", marks=pytest.mark.linux_only),
        ("no root config", FileNotFoundError, "holds no config.yaml"),
    ],
)
def test_route_entries_need_the_whole_save_to_be_readable(tmp_path, monkeypatch, fault, error, message):
    """Point 7 b, as restore_config reads the save: the plan names the root's config.yaml only, and
    the fault is in a file it does not name or in the save as a whole. The denial of the unreadable
    copy is injected (root reads any file); the pipe is a real one, which is never opened."""
    actions = routes_saved(tmp_path, RoutePlan((ADD_JOBS,), ()))
    saved = tmp_path / "snapshots" / "config" / "release"
    (saved / ".env").write_bytes(b"KEY=saved\n")
    if fault == "stray file":
        (saved / "notes.txt").write_bytes(b"stray")
    elif fault == "pipe":
        (saved / ".env").unlink()
        os.mkfifo(saved / ".env")
    elif fault == "no root config":
        (saved / "config.yaml").unlink()
    before, read_bytes = published(tmp_path), Path.read_bytes

    def read_or_deny(path):
        if fault == "unreadable copy" and path == saved / ".env":
            raise PermissionError(errno.EACCES, "Permission denied", str(path))
        return read_bytes(path)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_bytes", read_or_deny)
        with pytest.raises(error, match=message):
            actions.write_route_entries()
        with pytest.raises(error, match=message):
            actions.expected_config("release", {})
    assert published(tmp_path) == before


def test_expected_config_is_the_saved_snapshot_with_the_planned_entries_for_new_only(tmp_path):
    """Point 8: a copy of the snapshot; for the saved version alone, the digest of each changed
    role's rewritten saved copy. It reads no live file (none is left) and writes nothing."""
    actions = routes_saved(tmp_path)
    shutil.rmtree(tmp_path / "root")
    snapshot = {
        "config.yaml": sha256(ROUTE_TEXT),
        "profiles/coder/config.yaml": sha256(CODER_TEXT),
        ".env": sha256(b"KEY=saved\n"),
    }
    given, before = dict(snapshot), published(tmp_path)

    expected = actions.expected_config("release", snapshot)

    assert expected == {**snapshot, "config.yaml": sha256(WITH_JOBS), "profiles/coder/config.yaml": sha256(WITH_RUNS)}
    assert snapshot == given and expected is not snapshot
    for previous in ("prev", "release ", ""):
        assert actions.expected_config(previous, snapshot) == snapshot
    # An empty snapshot is copied empty for another version, and gets just the planned keys for NEW.
    assert actions.expected_config("prev", {}) == {}
    assert actions.expected_config("release", {}) == {
        "config.yaml": sha256(WITH_JOBS), "profiles/coder/config.yaml": sha256(WITH_RUNS),
    }
    actions.config_snapshot = ""  # no name saved: no version is the saved one, the plan set or not
    assert actions.expected_config("release", snapshot) == snapshot
    assert published(tmp_path) == before


# Round 4: where a planned write lands. A live path that is a link, or lies below one, can lead into
# the rollback snapshot, into another configuration file or onto a staging file, and the write
# would go through it. The whole plan is checked for that before the first file is made. Each test
# makes its links first and saves the configuration again after them: the saved copy then holds the
# bytes of the link's target, the digest check passes, and the collision alone refuses.
ROLLBACK, OTHER_CONFIG, STAGING, ANOTHER_CHANGE = (
    "rollback snapshot", "another configuration file", "staging file", "another planned change",
)


def tree_as_it_is(root: Path) -> dict[str, tuple[str | None, bytes | None]]:
    """Each path below ``root`` with the target it links to, if it is a link, and the bytes it
    holds, if it is a file. Read it outside spied(): it reads every file."""
    return {
        path.relative_to(root).as_posix(): (
            os.readlink(path) if path.is_symlink() else None,
            path.read_bytes() if path.is_file() else None,
        )
        for path in root.rglob("*")
    }


def link_and_save_again(actions: ReleaseHostActions, live: Path, target: Path) -> None:
    """Make ``live`` a link to ``target``, then save the configuration again, so that the saved
    copy of ``live`` holds the bytes of ``target``."""
    live.unlink()
    live.symlink_to(target)
    actions.save_config_snapshot("release")


def refused_before_any_file_is_made(
    monkeypatch, tmp_path: Path, actions: ReleaseHostActions,
    key: str | tuple[str, ...], kind: str | tuple[str, ...],
) -> str:
    """Run the write: it raises RuntimeError, and its message starts with the key (or one of the
    keys) and names the kind (or one of the kinds), with no absolute path in it. The run only read:
    each planned live file once, for its digest, and nothing else below the root home; no file was
    opened, made or moved, and the tree is as it was. Returns the message."""
    keys = (key,) if isinstance(key, str) else key
    kinds = (kind,) if isinstance(kind, str) else kind
    root, before = tmp_path / "root", tree_as_it_is(tmp_path)
    with spied(monkeypatch, tmp_path) as events, pytest.raises(RuntimeError) as raised:
        actions.write_route_entries()
    message = str(raised.value)
    assert message.startswith(tuple(f"{key} " for key in keys))
    assert any(kind in message for kind in kinds)
    assert str(tmp_path) not in message
    assert {event for event, _, _ in events} == {"read"}
    live_reads = [path for event, path, _ in events if root in path.parents]
    assert len(live_reads) == len(actions.planned_routes.changes)
    assert tree_as_it_is(tmp_path) == before
    return message


@pytest.mark.linux_only
@pytest.mark.parametrize(
    "target",
    ["config/release/config.yaml", "config/earlier/config.yaml", "kept.yaml"],
    ids=["its own saved copy", "the saved copy of an earlier name", "a file in the snapshot root"],
)
def test_a_destination_in_the_rollback_snapshot_is_refused_before_any_file_is_made(
    tmp_path, monkeypatch, target
):
    """The live root config.yaml is a link into the snapshot root, to its own saved copy or to
    another file below it: writing through the link would change bytes that the rollback puts
    back, or bytes of another save. Nothing is written, and the files keep their bytes."""
    actions = routes_saved(tmp_path, RoutePlan((ADD_JOBS,), ()))
    root, snapshots = tmp_path / "root", tmp_path / "snapshots"
    if target != "config/release/config.yaml":
        (snapshots / target).parent.mkdir(parents=True, exist_ok=True)
        (snapshots / target).write_bytes(ROUTE_TEXT)
    link_and_save_again(actions, root / "config.yaml", snapshots / target)

    refused_before_any_file_is_made(monkeypatch, tmp_path, actions, "config.yaml", ROLLBACK)

    assert (snapshots / target).read_bytes() == ROUTE_TEXT
    assert (snapshots / "config" / "release" / "config.yaml").read_bytes() == ROUTE_TEXT
    assert os.readlink(root / "config.yaml") == str(snapshots / target)


@pytest.mark.linux_only
def test_a_destination_in_a_snapshot_root_that_is_a_link_is_refused_by_its_real_path(
    tmp_path, monkeypatch
):
    """The snapshot root is a link to another directory, and the live root config.yaml links to
    its saved copy by the real path of that directory: the two paths share no prefix, so only their
    real paths show that the one lies in the other."""
    (tmp_path / "vault").mkdir()
    (tmp_path / "snapshots").symlink_to(tmp_path / "vault")
    actions = routes_saved(tmp_path, RoutePlan((ADD_JOBS,), ()))
    saved = tmp_path / "vault" / "config" / "release" / "config.yaml"
    link_and_save_again(actions, tmp_path / "root" / "config.yaml", saved)

    refused_before_any_file_is_made(monkeypatch, tmp_path, actions, "config.yaml", ROLLBACK)

    assert saved.read_bytes() == ROUTE_TEXT


@pytest.mark.linux_only
def test_a_profile_directory_that_links_into_the_rollback_snapshot_is_refused(
    tmp_path, monkeypatch
):
    """The coder home is a link to the saved copy of that home, so a directory of the path leads
    into the snapshot root, not the file: the write would change the saved bytes and make its
    temporary file there. Nothing is written, the link stays, and the saved copy keeps its bytes."""
    actions = routes_saved(tmp_path, RoutePlan((ADD_RUNS,), ()))
    coder = tmp_path / "root" / "profiles" / "coder"
    saved = tmp_path / "snapshots" / "config" / "release" / "profiles" / "coder"
    coder.rename(tmp_path / "moved-coder")
    coder.symlink_to(saved)
    actions.save_config_snapshot("release")

    refused_before_any_file_is_made(
        monkeypatch, tmp_path, actions, "profiles/coder/config.yaml", ROLLBACK
    )

    assert (saved / "config.yaml").read_bytes() == CODER_TEXT
    assert os.readlink(coder) == str(saved)


@pytest.mark.linux_only
@pytest.mark.parametrize(
    "changes",
    [(ADD_RUNS,), (ADD_JOBS, ADD_RUNS)],
    ids=["the coder role alone", "with the root role"],
)
def test_a_profile_config_that_links_to_the_root_config_is_refused_before_any_file_is_made(
    tmp_path, monkeypatch, changes
):
    """The live coder config.yaml links to the root home's config.yaml: writing through it would
    change the root role's configuration. Alone, the coder's destination is another key's
    configuration file. Planned with the root role, both destinations are that one file, and
    either rule names it."""
    actions = routes_saved(tmp_path, RoutePlan(changes, ()))
    root = tmp_path / "root"
    link_and_save_again(actions, root / "profiles" / "coder" / "config.yaml", root / "config.yaml")

    alone = changes == (ADD_RUNS,)
    message = refused_before_any_file_is_made(
        monkeypatch, tmp_path, actions,
        "profiles/coder/config.yaml" if alone else ("config.yaml", "profiles/coder/config.yaml"),
        OTHER_CONFIG if alone else (OTHER_CONFIG, ANOTHER_CHANGE),
    )

    assert "config.yaml" in message and "profiles/coder/config.yaml" in message
    assert (root / "config.yaml").read_bytes() == ROUTE_TEXT


@pytest.mark.linux_only
@pytest.mark.parametrize(
    "other",
    [
        ".env",
        "profiles/coder/.env",
        "profiles/writer/config.yaml",
        "profiles/writer/.env",
        "profiles/配置/config.yaml",
        "profiles/default/config.yaml",
    ],
    ids=[
        ".env of the root home",
        ".env of the coder home itself",
        "config.yaml of another role",
        ".env of another role",
        "config.yaml of a home that is no profile name, multibyte",
        "config.yaml of the home named default",
    ],
)
def test_a_config_that_links_to_another_configuration_file_is_refused_before_any_file_is_made(
    tmp_path, monkeypatch, other
):
    """The live coder config.yaml links to a configuration file of another key: the root home's
    .env, its own home's .env, or a file of another home, listed whatever its name is and whether
    the gateway serves it or not. The target holds route text, as a saved config.yaml does, so
    that the plan itself is sound."""
    actions = routes_saved(tmp_path, RoutePlan((ADD_RUNS,), ()))
    root = tmp_path / "root"
    (root / other).parent.mkdir(parents=True, exist_ok=True)
    (root / other).write_bytes(CODER_TEXT)
    link_and_save_again(actions, root / "profiles" / "coder" / "config.yaml", root / other)

    message = refused_before_any_file_is_made(
        monkeypatch, tmp_path, actions, "profiles/coder/config.yaml", OTHER_CONFIG
    )

    assert other in message
    assert (root / other).read_bytes() == CODER_TEXT


@pytest.mark.linux_only
def test_a_config_that_links_to_the_file_of_a_profile_marked_deleted_is_refused_and_asks_nothing(
    tmp_path, monkeypatch
):
    """The profile homes are listed whether they are marked deleted or not, and none is asked about:
    the live root config.yaml links to the file of the coder profile, marked deleted after the save.
    A write through the link would change that profile's file, which the restore does not put
    back."""
    actions = routes_saved(tmp_path, RoutePlan((ADD_JOBS,), ()))
    coder = tmp_path / "root" / "profiles" / "coder"
    link_and_save_again(actions, tmp_path / "root" / "config.yaml", coder / "config.yaml")
    mark_named_profile_deleted(coder)
    asked, really_asked = [], release_host_actions.named_profile_is_deleted

    def ask(home):
        asked.append(Path(home))
        return really_asked(home)

    monkeypatch.setattr(release_host_actions, "named_profile_is_deleted", ask)

    message = refused_before_any_file_is_made(
        monkeypatch, tmp_path, actions, "config.yaml", OTHER_CONFIG
    )

    assert "profiles/coder/config.yaml" in message
    assert asked == []


def test_a_role_planned_twice_is_refused_before_any_file_is_made(tmp_path, monkeypatch):
    """Both changes are made from the same saved copy, so the second would replace the first, and
    the live file is a regular one: the plan alone repeats the destination."""
    again = RouteChange("coder", ("GET /v1/runs",), ())
    actions = routes_saved(tmp_path, RoutePlan((ADD_RUNS, again), ()))

    message = refused_before_any_file_is_made(
        monkeypatch, tmp_path, actions, "profiles/coder/config.yaml", ANOTHER_CHANGE
    )

    assert message.count("profiles/coder/config.yaml") == 2


@pytest.mark.linux_only
@pytest.mark.parametrize("planned", ["the alias alone", "the alias and its target"])
def test_a_profile_directory_that_links_to_another_profile_directory_is_refused(
    tmp_path, monkeypatch, planned
):
    """profiles/alias is a link to profiles/coder, so two roles have one config.yaml. The alias
    alone would write the coder role's configuration. Planned with the coder, the second change
    would replace the first, and either rule names the file. The link stays, and so do the bytes."""
    through_alias = RouteChange("alias", ("GET /v1/runs",), ())
    alone = planned == "the alias alone"
    changes = (through_alias,) if alone else (ADD_RUNS, through_alias)
    actions = routes_saved(tmp_path, RoutePlan(changes, ()))
    profiles = tmp_path / "root" / "profiles"
    (profiles / "alias").symlink_to(profiles / "coder")
    actions.save_config_snapshot("release")

    coder_key, alias_key = "profiles/coder/config.yaml", "profiles/alias/config.yaml"
    message = refused_before_any_file_is_made(
        monkeypatch, tmp_path, actions,
        alias_key if alone else (coder_key, alias_key),
        OTHER_CONFIG if alone else (OTHER_CONFIG, ANOTHER_CHANGE),
    )

    assert coder_key in message and alias_key in message
    assert os.readlink(profiles / "alias") == str(profiles / "coder")
    assert (profiles / "coder" / "config.yaml").read_bytes() == CODER_TEXT


@pytest.mark.linux_only
@pytest.mark.parametrize(
    ("role", "staging"),
    [
        ("default", ".config.yaml.release-routes"),
        ("default", ".config.yaml.release-restore"),
        ("coder", "profiles/coder/.config.yaml.release-routes"),
        ("coder", "profiles/coder/.config.yaml.release-restore"),
        ("default", "profiles/coder/.config.yaml.release-routes"),
        ("coder", ".config.yaml.release-restore"),
        ("default", "..env.release-restore"),
        ("coder", "profiles/coder/..env.release-routes"),
    ],
    ids=[
        "root, the routes file beside it",
        "root, the restore file beside it",
        "coder, the routes file beside it",
        "coder, the restore file beside it",
        "root, the routes file of the coder home",
        "coder, the restore file of the root home",
        "root, the restore file of its .env",
        "coder, the routes file of the .env of its home",
    ],
)
def test_a_destination_that_is_a_staging_file_is_refused_before_any_file_is_made(
    tmp_path, monkeypatch, role, staging
):
    """The live file links to a staging file, beside it or in another home, for config.yaml or for
    .env. The check of round four stays: the planned destination would be a staging path, so it is
    refused before any file is made. The staging file holds the save's bytes, keeps them, and the
    link stays."""
    actions = routes_saved(tmp_path, RoutePlan((ADD_JOBS if role == "default" else ADD_RUNS,), ()))
    root = tmp_path / "root"
    live = root / ("config.yaml" if role == "default" else "profiles/coder/config.yaml")
    text = ROUTE_TEXT if role == "default" else CODER_TEXT
    (root / staging).write_bytes(text)
    link_and_save_again(actions, live, root / staging)

    refused_before_any_file_is_made(
        monkeypatch, tmp_path, actions, live.relative_to(root).as_posix(), STAGING
    )

    assert (root / staging).read_bytes() == text
    assert os.readlink(live) == str(root / staging)


@pytest.mark.linux_only
@pytest.mark.parametrize(
    ("role", "staging", "target"),
    [
        ("default", ".config.yaml.release-routes", "elsewhere/chain.yaml"),
        ("default", ".config.yaml.release-restore", "elsewhere/chain.yaml"),
        ("coder", "profiles/coder/.config.yaml.release-routes", "elsewhere/chain.yaml"),
        ("coder", "profiles/coder/.config.yaml.release-restore", "外部é/chain.yaml"),
        ("default", "profiles/coder/.config.yaml.release-restore", "elsewhere/chain.yaml"),
        ("default", "..env.release-routes", "elsewhere/chain.yaml"),
    ],
    ids=[
        "root, the routes name beside it",
        "root, the restore name beside it",
        "coder, the routes name beside it",
        "coder, the restore name beside it, the target in a multibyte directory",
        "root, the restore name of the coder home",
        "root, the routes name of its .env",
    ],
)
def test_a_staging_name_that_is_itself_a_link_to_an_independent_file_is_refused(
    tmp_path, monkeypatch, role, staging, target
):
    """The live file links to a staging name, and that name is a link to a file T outside the homes
    and the snapshot root. The live file's real path is T, no staging path, but the name it links
    to is a staging name: the check of round four stays and refuses it. Nothing is written; T, each
    link of the chain and every other file keep what they were."""
    actions = routes_saved(tmp_path, RoutePlan((ADD_JOBS if role == "default" else ADD_RUNS,), ()))
    root, independent = tmp_path / "root", tmp_path / target
    live = root / ("config.yaml" if role == "default" else "profiles/coder/config.yaml")
    text = ROUTE_TEXT if role == "default" else CODER_TEXT
    independent.parent.mkdir(parents=True)
    independent.write_bytes(text)
    (root / staging).symlink_to(independent)
    link_and_save_again(actions, live, root / staging)

    refused_before_any_file_is_made(
        monkeypatch, tmp_path, actions, live.relative_to(root).as_posix(), STAGING
    )

    assert independent.read_bytes() == text
    assert os.readlink(root / staging) == str(independent)
    assert os.readlink(live) == str(root / staging)


@pytest.mark.linux_only
def test_a_collision_in_the_second_change_is_refused_before_the_first_file_is_made(
    tmp_path, monkeypatch
):
    """The root role's change comes first and is sound; the coder role's config.yaml links to the
    .env of the root home. Nothing is written, for either change: the live root config.yaml holds
    its saved bytes, and no temporary file exists."""
    actions = routes_saved(tmp_path)
    root = tmp_path / "root"
    (root / ".env").write_bytes(CODER_TEXT)
    link_and_save_again(actions, root / "profiles" / "coder" / "config.yaml", root / ".env")

    refused_before_any_file_is_made(
        monkeypatch, tmp_path, actions, "profiles/coder/config.yaml", OTHER_CONFIG
    )

    assert (root / "config.yaml").read_bytes() == ROUTE_TEXT
    assert list(tmp_path.rglob(".config.yaml.release-routes*")) == []


@pytest.mark.linux_only
def test_a_changed_live_file_is_found_before_the_destinations_are_checked(tmp_path):
    """The checks that were there come first, in the order they had: the root role's config.yaml
    links to its own saved copy, which would be refused, and the coder role's file was edited after
    the save. The error is the one for the edited file."""
    actions = routes_saved(tmp_path)
    root = tmp_path / "root"
    saved = tmp_path / "snapshots" / "config" / "release" / "config.yaml"
    link_and_save_again(actions, root / "config.yaml", saved)
    coder = root / "profiles" / "coder" / "config.yaml"
    coder.write_bytes(coder.read_bytes() + b"# another writer\n")

    with pytest.raises(RuntimeError) as raised:
        actions.write_route_entries()

    assert_changed_after_the_save(raised, "profiles/coder/config.yaml")


@pytest.mark.linux_only
@pytest.mark.parametrize(
    "base",
    ["elsewhere/配置", "root/shared", "snapshots-old"],
    ids=["outside the homes", "inside the root home", "beside the snapshot root, a longer name"],
)
def test_links_to_independent_files_are_written_through_and_kept(tmp_path, base):
    """Point 24 for links whose real files are no configuration file of any home, no staging file
    and no file of the snapshot root: each real file is written, each link stays as it was, and no
    temporary file is left. The last base starts with the snapshot root's name and is no part of
    it, and the first one has a multibyte name."""
    actions = routes_saved(tmp_path)
    root = tmp_path / "root"
    root_target, coder_target = tmp_path / base / "root.yaml", tmp_path / base / "coder.yaml"
    root_target.parent.mkdir(parents=True)
    root_target.write_bytes(ROUTE_TEXT)
    coder_target.write_bytes(CODER_TEXT)
    link_and_save_again(actions, root / "config.yaml", root_target)
    link_and_save_again(actions, root / "profiles" / "coder" / "config.yaml", coder_target)

    actions.write_route_entries()

    assert (root_target.read_bytes(), coder_target.read_bytes()) == (WITH_JOBS, WITH_RUNS)
    assert os.readlink(root / "config.yaml") == str(root_target)
    assert os.readlink(root / "profiles" / "coder" / "config.yaml") == str(coder_target)
    assert list(tmp_path.rglob(".config.yaml.release-routes*")) == []


@pytest.mark.linux_only
def test_a_profile_directory_that_links_to_an_independent_directory_is_written_and_kept(tmp_path):
    """The coder home is a link to a directory of its own outside the root home: its config.yaml
    is that directory's file, no other key's, so it is written, and the link stays."""
    actions = routes_saved(tmp_path, RoutePlan((ADD_RUNS,), ()))
    coder, moved = tmp_path / "root" / "profiles" / "coder", tmp_path / "elsewhere" / "家"
    moved.parent.mkdir()
    coder.rename(moved)
    coder.symlink_to(moved)
    actions.save_config_snapshot("release")

    actions.write_route_entries()

    assert (moved / "config.yaml").read_bytes() == WITH_RUNS
    assert os.readlink(coder) == str(moved)
    assert sorted(path.name for path in moved.iterdir()) == ["config.yaml"]


def test_the_empty_plan_resolves_no_path(tmp_path, monkeypatch):
    """The destination check is for a plan with a change: with none, whether the plan holds notes
    or not, no path is resolved, though no root home exists."""

    def no_path_is_resolved(*args, **kwargs):
        raise AssertionError("a path was resolved")

    with monkeypatch.context() as patch:
        patch.setattr(os.path, "realpath", no_path_is_resolved)
        actions = make_actions(tmp_path)
        for plan in (
            RoutePlan((), ()),
            RoutePlan((), (RouteNote("default", "GET /v1/x", ALREADY_ADMITTED),)),
        ):
            actions.planned_routes = plan
            assert actions.write_route_entries() is None


@contextlib.contextmanager
def listing_refused(monkeypatch, directory: Path):
    """Each listing of ``directory`` alone raises EACCES, made by Path.iterdir, os.listdir or
    os.scandir; every other directory is listed as it is."""
    iterdir, listdir, scandir = Path.iterdir, os.listdir, os.scandir

    def refuse(path):
        raise PermissionError(errno.EACCES, "Permission denied", str(path))

    def is_it(path) -> bool:
        return isinstance(path, (str, os.PathLike)) and Path(path) == directory

    def iterating(path):
        return refuse(path) if is_it(path) else iterdir(path)

    def listing(path="."):
        return refuse(path) if is_it(path) else listdir(path)

    def scanning(path="."):
        return refuse(path) if is_it(path) else scandir(path)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "iterdir", iterating)
        patch.setattr(os, "listdir", listing)
        patch.setattr(os, "scandir", scanning)
        yield


def test_a_listing_of_the_profile_homes_that_raises_raises_its_own_error_before_any_file_is_made(
    tmp_path, monkeypatch
):
    """The other homes' files are found by listing the profile homes, whatever the plan names: the
    plan here is for the root home alone, and the listing of the profiles directory, which alone
    fails, raises its own OSError. The live file was read for its digest, and nothing was made."""
    actions = routes_saved(tmp_path, RoutePlan((ADD_JOBS,), ()))
    profiles, before = tmp_path / "root" / "profiles", tree_as_it_is(tmp_path)

    with listing_refused(monkeypatch, profiles), spied(monkeypatch, tmp_path) as events:
        with pytest.raises(OSError) as raised:
            actions.write_route_entries()

    assert (raised.value.errno, raised.value.filename) == (errno.EACCES, str(profiles))
    assert {event for event, _, _ in events} == {"read"}
    assert tree_as_it_is(tmp_path) == before


@pytest.mark.linux_only
def test_a_root_home_with_no_profiles_directory_is_written_and_lists_nothing(tmp_path, monkeypatch):
    """No directory of profiles, no listing: the listing of that path would raise, and a plan for
    the root home alone is written."""
    root = tmp_path / "root"
    root.mkdir()
    (root / "config.yaml").write_bytes(ROUTE_TEXT)
    actions = make_actions(tmp_path)
    actions.save_config_snapshot("release")
    actions.planned_routes = RoutePlan((ADD_JOBS,), ())

    with listing_refused(monkeypatch, root / "profiles"):
        actions.write_route_entries()

    assert (root / "config.yaml").read_bytes() == WITH_JOBS
    assert sorted(path.name for path in root.iterdir()) == ["config.yaml"]


@pytest.mark.linux_only
def test_an_empty_profiles_directory_lists_no_home_and_the_plan_is_written(tmp_path):
    """The directory of profiles exists and holds no home: the root home is the only home, and a
    plan for it alone is written."""
    root = tmp_path / "root"
    (root / "profiles").mkdir(parents=True)
    (root / "config.yaml").write_bytes(ROUTE_TEXT)
    actions = make_actions(tmp_path)
    actions.save_config_snapshot("release")
    actions.planned_routes = RoutePlan((ADD_JOBS,), ())

    actions.write_route_entries()

    assert (root / "config.yaml").read_bytes() == WITH_JOBS
    assert sorted(path.name for path in root.iterdir()) == ["config.yaml", "profiles"]
    assert list((root / "profiles").iterdir()) == []


@pytest.mark.linux_only
def test_a_snapshot_root_inside_the_root_home_refuses_no_regular_file(tmp_path):
    """The layout of a real host, the snapshot root being release-snapshots in the root home: no
    live file lies in it, so the plan for regular files is written."""
    root = tmp_path / "root"
    (root / "profiles" / "coder").mkdir(parents=True)
    (root / "config.yaml").write_bytes(ROUTE_TEXT)
    (root / "profiles" / "coder" / "config.yaml").write_bytes(CODER_TEXT)
    actions = make_actions(tmp_path, snapshot_root=root / "release-snapshots")
    actions.save_config_snapshot("release")
    actions.planned_routes = RoutePlan((ADD_JOBS, ADD_RUNS), ())

    actions.write_route_entries()

    assert (root / "config.yaml").read_bytes() == WITH_JOBS
    assert (root / "profiles" / "coder" / "config.yaml").read_bytes() == WITH_RUNS


@pytest.mark.linux_only
def test_a_snapshot_root_inside_the_root_home_still_refuses_a_link_to_its_saved_copy(tmp_path):
    """The same layout: the live root config.yaml links to its own saved copy, which lies in the
    root home, and the refusal holds. The saved copy and the live file keep what they hold."""
    root = tmp_path / "root"
    root.mkdir()
    (root / "config.yaml").write_bytes(ROUTE_TEXT)
    actions = make_actions(tmp_path, snapshot_root=root / "release-snapshots")
    actions.save_config_snapshot("release")
    actions.planned_routes = RoutePlan((ADD_JOBS,), ())
    saved = root / "release-snapshots" / "config" / "release" / "config.yaml"
    link_and_save_again(actions, root / "config.yaml", saved)
    before = tree_as_it_is(tmp_path)

    with pytest.raises(RuntimeError, match=r"^config\.yaml .*rollback snapshot"):
        actions.write_route_entries()

    assert tree_as_it_is(tmp_path) == before
    assert saved.read_bytes() == ROUTE_TEXT


@pytest.mark.linux_only
def test_a_root_home_that_is_itself_a_link_is_written_as_a_regular_one(tmp_path):
    """Each real path comes from the same real root: the link in the root home's own name collides
    with nothing, and both files are written in the directory it leads to."""
    (tmp_path / "real-root").mkdir()
    (tmp_path / "root").symlink_to(tmp_path / "real-root")
    actions = routes_saved(tmp_path)

    actions.write_route_entries()

    assert (tmp_path / "real-root" / "config.yaml").read_bytes() == WITH_JOBS
    assert (tmp_path / "real-root" / "profiles" / "coder" / "config.yaml").read_bytes() == WITH_RUNS
    assert os.readlink(tmp_path / "root") == str(tmp_path / "real-root")


@pytest.mark.linux_only
def test_a_staging_link_that_resolves_to_the_live_file_is_refused_and_nothing_is_made(
    tmp_path, monkeypatch
):
    """A staging name that is a link to the live file reaches the same file as the live path, even
    when the live path is no link: a release never makes that state, and refusing it is safe. The
    live file and the link keep what they were, and no file is made."""
    actions = routes_saved(tmp_path, RoutePlan((ADD_JOBS,), ()))
    root = tmp_path / "root"
    (root / ".config.yaml.release-routes").symlink_to(root / "config.yaml")

    refused_before_any_file_is_made(monkeypatch, tmp_path, actions, "config.yaml", STAGING)

    assert (root / "config.yaml").read_bytes() == ROUTE_TEXT
    assert not (root / "config.yaml").is_symlink()
    assert os.readlink(root / ".config.yaml.release-routes") == str(root / "config.yaml")
    assert sorted(path.name for path in root.iterdir()) == [
        ".config.yaml.release-routes", "config.yaml", "profiles",
    ]


@pytest.mark.linux_only
def test_a_stale_staging_link_to_an_unrelated_file_is_left_alone_and_that_file_is_kept(tmp_path):
    """A link at the old fixed staging name that reaches a file that is no destination collides
    with nothing: the write neither removes nor opens nor follows it, and the live files are
    written by their replaces. Both links keep their targets, the unrelated files keep their
    bytes, and no staging file is left in either home."""
    actions = routes_saved(tmp_path)
    root, elsewhere = tmp_path / "root", tmp_path / "elsewhere"
    coder = root / "profiles" / "coder"
    elsewhere.mkdir()
    (elsewhere / "unrelated.txt").write_bytes(b"unrelated\n")
    (elsewhere / "also-unrelated.txt").write_bytes("外部é\n".encode())
    (root / OLD_NAME).symlink_to(elsewhere / "unrelated.txt")
    (coder / OLD_NAME).symlink_to(elsewhere / "also-unrelated.txt")

    actions.write_route_entries()

    assert (root / "config.yaml").read_bytes() == WITH_JOBS
    assert (coder / "config.yaml").read_bytes() == WITH_RUNS
    assert (elsewhere / "unrelated.txt").read_bytes() == b"unrelated\n"
    assert (elsewhere / "also-unrelated.txt").read_bytes() == "外部é\n".encode()
    assert os.readlink(root / OLD_NAME) == str(elsewhere / "unrelated.txt")
    assert os.readlink(coder / OLD_NAME) == str(elsewhere / "also-unrelated.txt")
    assert sorted(path.name for path in root.iterdir()) == [OLD_NAME, "config.yaml", "profiles"]
    assert sorted(path.name for path in coder.iterdir()) == [OLD_NAME, "config.yaml"]


# Round 5: where the write stages. Each file is made under a new random name in the folder of the
# live file, by an exclusive create, and the write never unlinks, opens or follows a name that it
# did not create. So a link that leads to the old fixed name, and a record that the previous
# version left there, keep what they are, and a name that is taken is never used. The bytes of the
# other files are multibyte and hold a NUL, so that any copy or rewrite of them shows.
PLACEHOLDER = "占位 placeholder é\x00 end\n".encode()
FOREIGN = "foreign 外部é\x00 bytes\n".encode()
ROLES = {
    "the root role": (ADD_JOBS, "config.yaml", WITH_JOBS),
    "the coder role": (ADD_RUNS, "profiles/coder/config.yaml", WITH_RUNS),
}
# Where the finding's link X lies, as (the home below the root home, the name of X, whether the home
# is marked deleted): a home of None is the planned home itself. X links to the old staging name.
LINK_PLACES = {
    "config.yaml of an unplanned served profile": ("profiles/other", "config.yaml", False),
    "config.yaml of a profile marked deleted": ("profiles/gone", "config.yaml", True),
    ".env of the planned home": (None, ".env", False),
    ".env of another home": ("profiles/other", ".env", False),
    "config.yaml of a home that is no profile name": ("profiles/配置é", "config.yaml", False),
}
A_FILE, A_CONFIG_LINK, A_DANGLING_LINK, AN_INDEPENDENT_LINK, A_DIRECTORY = (
    "a regular file, mode 0644", "a link to the config.yaml of the other home", "a dangling link",
    "a link to an independent file", "a directory holding a file",
)
KINDS = (A_FILE, A_CONFIG_LINK, A_DANGLING_LINK, AN_INDEPENDENT_LINK, A_DIRECTORY)


def one_role_planned(
    tmp_path: Path, role: str, *homes: str
) -> tuple[ReleaseHostActions, Path, bytes]:
    """The save of the root and coder configuration with the plan for ``role`` alone, after the
    folders ``homes`` below the root home were made. Returns the actions, the planned live file and
    the text it is planned to hold."""
    change, key, text = ROLES[role]
    for home in homes:
        (tmp_path / "root" / home).mkdir(parents=True)
    return routes_saved(tmp_path, RoutePlan((change,), ())), tmp_path / "root" / key, text


def finding_layout(
    tmp_path: Path, role: str, place: str
) -> tuple[ReleaseHostActions, Path, Path, Path, bytes]:
    """The finding's layout: a link X at ``place`` leads to S, the old staging name beside the file
    planned for ``role``, and S is a regular file of placeholder bytes. The configuration is saved
    again after the links. Returns (actions, S, X, the planned live file, its planned text)."""
    home, name, deleted = LINK_PLACES[place]
    actions, live, text = one_role_planned(tmp_path, role, *([home] if home else []))
    staged = live.with_name(OLD_NAME)
    staged.write_bytes(PLACEHOLDER)
    link = (live.parent if home is None else tmp_path / "root" / home) / name
    link.symlink_to(staged)
    if deleted:
        mark_named_profile_deleted(link.parent)
    actions.save_config_snapshot("release")
    return actions, staged, link, live, text


def modes_as_they_are(root: Path) -> dict[str, tuple[int, str | None, bytes | None]]:
    """Each path below ``root`` as (its own mode with its file type, the target it links to if it is
    a link, the bytes it holds if it is a file or a link to one). Read it outside spied()."""
    seen = {}
    for path in root.rglob("*"):
        own = os.lstat(path).st_mode
        seen[path.relative_to(root).as_posix()] = (
            own,
            os.readlink(path) if stat.S_ISLNK(own) else None,
            path.read_bytes() if path.is_file() else None,
        )
    return seen


def changed_paths(before: dict, after: dict) -> set[str]:
    return {rel for rel in before.keys() | after.keys() if before.get(rel) != after.get(rel)}


def occupy(tmp_path: Path, taken: Path, kind: str) -> None:
    """Make the name ``taken`` as ``kind``. The links lead to the config.yaml of the other of the
    root home and the coder home, to a name that does not exist in a folder that does, or to an
    independent file, all below tmp_path."""
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir(exist_ok=True)
    root = tmp_path / "root"
    other = root / ("profiles/coder/config.yaml" if taken.parent == root else "config.yaml")
    if kind == A_FILE:
        taken.write_bytes(FOREIGN)
        taken.chmod(0o644)
    elif kind == A_CONFIG_LINK:
        taken.symlink_to(other)
    elif kind == A_DANGLING_LINK:
        taken.symlink_to(elsewhere / "missing.yaml")
    elif kind == AN_INDEPENDENT_LINK:
        (elsewhere / "independent.yaml").write_bytes(FOREIGN)
        taken.symlink_to(elsewhere / "independent.yaml")
    else:
        taken.mkdir()
        (taken / "inner.txt").write_bytes(FOREIGN)


@contextlib.contextmanager
def drawing(monkeypatch, *tokens: str):
    """Within the block secrets.token_hex gives ``tokens`` in turn, and the last one again when they
    are used up. Yields the list of the sizes it was asked for, one for each draw."""
    asked: list[int | None] = []

    def draw(nbytes=None):
        asked.append(nbytes)
        return tokens[min(len(asked), len(tokens)) - 1]

    with monkeypatch.context() as patch:
        patch.setattr(secrets, "token_hex", draw)
        yield asked


@contextlib.contextmanager
def contract_spied(monkeypatch, tmp_path: Path, *, cross_device: bool = False):
    """Note, below tmp_path, each os.open as (path, flags), each os.replace as (source, destination,
    the bytes of the source at that moment), and each call that removes or renames a name as (which
    call, its arguments as text): os.unlink, os.remove, os.rmdir, os.rename, Path.unlink,
    Path.rename and shutil.rmtree. The real calls are still made, except that each os.replace raises
    EXDEV first when ``cross_device`` is set."""
    calls = SimpleNamespace(opens=[], replaces=[], removals=[])
    os_open, os_replace = os.open, os.replace

    def opened(path, flags, *args, **kwargs):
        if tmp_path in Path(path).parents:
            calls.opens.append((Path(path), flags))
        return os_open(path, flags, *args, **kwargs)

    def replaced(source, destination, *args, **kwargs):
        if tmp_path in Path(destination).parents:
            calls.replaces.append((Path(source), Path(destination), Path(source).read_bytes()))
        if cross_device:
            raise OSError(errno.EXDEV, "Invalid cross-device link")
        return os_replace(source, destination, *args, **kwargs)

    def removing(name, function):
        def call(*args, **kwargs):
            calls.removals.append((name, tuple(str(arg) for arg in args)))
            return function(*args, **kwargs)

        return call

    with monkeypatch.context() as patch:
        patch.setattr(os, "open", opened)
        patch.setattr(os, "replace", replaced)
        for owner, name, label in (
            (os, "unlink", "os.unlink"), (os, "remove", "os.remove"), (os, "rmdir", "os.rmdir"),
            (os, "rename", "os.rename"), (Path, "unlink", "Path.unlink"),
            (Path, "rename", "Path.rename"), (shutil, "rmtree", "shutil.rmtree"),
        ):
            patch.setattr(owner, name, removing(label, getattr(owner, name)))
        yield calls


def assert_the_staging_contract(calls, lives: list[Path], texts: list[bytes]) -> None:
    """For each live file in plan order the write made one file by an exclusive create, in the folder
    of the live file and with the stem of its name, and moved it, holding exactly the planned text,
    onto the live file, or onto the real file that a link there leads to. Every create below the
    homes was exclusive, and no name was removed or renamed."""
    assert calls.removals == []
    assert all(flags & os.O_CREAT and flags & os.O_EXCL for _made, flags in calls.opens)
    assert len(calls.opens) == len(calls.replaces) == len(lives)
    for (made, _flags), (source, destination, moved), live, text in zip(
        calls.opens, calls.replaces, lives, texts
    ):
        assert source == made
        assert made.parent == live.parent and made.name.startswith(f".{live.name}.release-routes-")
        assert STAGING_NAME.fullmatch(made.name)
        assert destination == (Path(os.path.realpath(live)) if live.is_symlink() else live)
        assert moved == text


@pytest.mark.linux_only
@pytest.mark.parametrize("role", list(ROLES))
@pytest.mark.parametrize("place", list(LINK_PLACES))
def test_a_link_to_the_old_staging_name_is_not_followed_and_its_target_is_kept(
    tmp_path, role, place
):
    """The finding's layouts: a link X leads to S, the old fixed staging name beside the file
    planned for ``role``. Each place of X passes the checks of round four, as the planned
    destination resolves to itself. The write stages under a new name, so S is neither removed nor
    replaced: the planned file gets its text, S keeps its bytes, X still links to it, and no other
    path changes or is made."""
    actions, staged, link, live, text = finding_layout(tmp_path, role, place)
    before = modes_as_they_are(tmp_path)

    actions.write_route_entries()

    assert live.read_bytes() == text
    assert staged.is_file() and not staged.is_symlink() and staged.read_bytes() == PLACEHOLDER
    assert os.readlink(link) == str(staged)
    assert changed_paths(before, modes_as_they_are(tmp_path)) == {live.relative_to(tmp_path).as_posix()}
    assert list(tmp_path.rglob(STEM + "*")) == []


@pytest.mark.linux_only
@pytest.mark.parametrize("role", list(ROLES))
@pytest.mark.parametrize("kind", KINDS)
def test_a_record_at_the_old_staging_name_is_left_exactly_as_it_was(tmp_path, role, kind):
    """A record that the previous version left at the old fixed name beside the planned file is not
    removed, opened, followed or filled, whatever it is: its type, mode, link target and bytes stay,
    nothing is made behind a dangling link, and the planned file gets its text."""
    actions, live, text = one_role_planned(tmp_path, role)
    occupy(tmp_path, live.with_name(OLD_NAME), kind)
    before = modes_as_they_are(tmp_path)

    actions.write_route_entries()

    assert live.read_bytes() == text
    assert not (tmp_path / "elsewhere" / "missing.yaml").exists()
    assert changed_paths(before, modes_as_they_are(tmp_path)) == {live.relative_to(tmp_path).as_posix()}


@pytest.mark.linux_only
@pytest.mark.parametrize("role", list(ROLES))
@pytest.mark.parametrize("kind", KINDS)
def test_a_drawn_name_that_is_taken_is_never_used_and_the_next_draw_is_made(
    tmp_path, monkeypatch, role, kind
):
    """The first name drawn exists, as ``kind``: the exclusive create never uses it, whether it
    is a file, a directory or a link, and the second draw is made. The taken name keeps what it
    is, the planned file gets its text, and the second name is gone, moved onto the live file."""
    actions, live, text = one_role_planned(tmp_path, role)
    first, second = "0123456789abcdef", "fedcba9876543210"
    occupy(tmp_path, live.with_name(STEM + first), kind)
    before = modes_as_they_are(tmp_path)

    with drawing(monkeypatch, first, second) as asked:
        actions.write_route_entries()

    assert asked == [8, 8]
    assert live.read_bytes() == text
    assert not (tmp_path / "elsewhere" / "missing.yaml").exists()
    assert changed_paths(before, modes_as_they_are(tmp_path)) == {live.relative_to(tmp_path).as_posix()}


@pytest.mark.linux_only
def test_the_last_draw_that_is_allowed_is_used_when_every_one_before_it_is_taken(
    tmp_path, monkeypatch
):
    """All draws but the last name a file that exists: the last one is free, and it is used. The
    taken files keep what they are, and the planned file gets its text."""
    actions, live, text = one_role_planned(tmp_path, "the root role")
    attempts = release_host_actions.STAGING_ATTEMPTS
    taken = [f"{number:016x}" for number in range(attempts - 1)]
    for token in taken:
        occupy(tmp_path, live.with_name(STEM + token), A_FILE)
    before = modes_as_they_are(tmp_path)

    with drawing(monkeypatch, *taken, "f" * 16) as asked:
        actions.write_route_entries()

    assert asked == [8] * attempts
    assert live.read_bytes() == text
    assert changed_paths(before, modes_as_they_are(tmp_path)) == {live.relative_to(tmp_path).as_posix()}


@pytest.mark.linux_only
def test_when_every_draw_is_taken_the_write_raises_after_the_set_number_of_draws(
    tmp_path, monkeypatch
):
    """Every draw names the same file, which exists: after exactly STAGING_ATTEMPTS draws the write
    raises FileExistsError, with a message that names no path. The taken file, the live file and
    every other path are as they were, and nothing was made."""
    actions, live, _text = one_role_planned(tmp_path, "the root role")
    token = "0123456789abcdef"
    occupy(tmp_path, live.with_name(STEM + token), A_FILE)
    before = modes_as_they_are(tmp_path)

    with drawing(monkeypatch, token) as asked, pytest.raises(FileExistsError) as raised:
        actions.write_route_entries()

    assert asked == [8] * release_host_actions.STAGING_ATTEMPTS
    assert str(tmp_path) not in str(raised.value) and raised.value.filename is None
    assert modes_as_they_are(tmp_path) == before


@pytest.mark.parametrize(
    "error",
    [
        PermissionError(errno.EACCES, "Permission denied"),
        OSError(errno.ENOSPC, "No space left on device"),
        OSError(errno.EROFS, "Read-only file system"),
    ],
    ids=["EACCES", "ENOSPC", "EROFS"],
)
def test_an_error_of_the_create_that_is_no_taken_name_raises_at_the_first_draw(
    tmp_path, monkeypatch, error
):
    """Only a name that exists is drawn again. Any other error of the create raises as it is, at the
    first draw, and nothing is made."""
    actions, _live, _text = one_role_planned(tmp_path, "the root role")
    before = tree_as_it_is(tmp_path)

    def refuse(path, flags, mode=0o777, **kwargs):
        raise error

    with drawing(monkeypatch, "0123456789abcdef") as asked, monkeypatch.context() as patch:
        patch.setattr(os, "open", refuse)
        with pytest.raises(OSError) as raised:
            actions.write_route_entries()

    assert raised.value is error
    assert asked == [8]
    assert tree_as_it_is(tmp_path) == before


def test_a_draw_that_raises_makes_the_write_raise_before_any_file_is_made(tmp_path, monkeypatch):
    """The source of the random name fails: its error raises as it is, the live file is as it was,
    and no file is made."""
    actions, _live, _text = one_role_planned(tmp_path, "the root role")
    before = tree_as_it_is(tmp_path)

    def no_randomness(nbytes=None):
        raise OSError(errno.EIO, "no source of randomness")

    with monkeypatch.context() as patch:
        patch.setattr(secrets, "token_hex", no_randomness)
        with pytest.raises(OSError) as raised:
            actions.write_route_entries()

    assert raised.value.errno == errno.EIO
    assert tree_as_it_is(tmp_path) == before


@pytest.mark.linux_only
def test_two_writes_stage_under_different_names_and_the_second_leaves_the_first_ones_file(
    tmp_path, monkeypatch
):
    """The first write fails after its staging file was made, as the kernel refuses its first byte,
    and leaves that file. The second write draws another name: it neither removes nor fills the
    first file, and its own file is moved onto the live file."""
    actions, live, text = one_role_planned(tmp_path, "the root role")
    before = set(live.parent.iterdir())
    with no_byte_can_be_written(), pytest.raises(OSError):
        actions.write_route_entries()
    (first,) = set(live.parent.iterdir()) - before
    assert STAGING_NAME.fullmatch(first.name), first
    left = (first.read_bytes(), os.lstat(first).st_mode)

    with contract_spied(monkeypatch, tmp_path) as calls:
        actions.write_route_entries()

    ((second, _flags),) = calls.opens
    assert second != first and STAGING_NAME.fullmatch(second.name)
    assert live.read_bytes() == text
    assert (first.read_bytes(), os.lstat(first).st_mode) == left
    assert set(live.parent.iterdir()) == before | {first}


@pytest.mark.linux_only
def test_the_staging_helper_makes_a_private_empty_file_below_the_folder_with_the_stem(tmp_path):
    """The helper gives the descriptor of a new file and its path: below the folder, the stem and 16
    hexadecimal digits, mode 0600 whatever the umask, and empty until it is written."""
    folder = tmp_path / "folder"
    folder.mkdir()
    with umask(0):
        descriptor, path = release_host_actions._new_staging_file(folder, STEM)
    assert (path.parent, bool(STAGING_NAME.fullmatch(path.name))) == (folder, True)
    assert (path.read_bytes(), stat.S_IMODE(path.stat().st_mode)) == (b"", 0o600)
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(FOREIGN)
    assert path.read_bytes() == FOREIGN
    assert list(folder.iterdir()) == [path]


def test_the_staging_helper_takes_an_empty_stem_and_a_multibyte_folder(tmp_path):
    """An empty stem gives a name of the 16 digits alone, and a folder with a multibyte name holds
    the file."""
    folder = tmp_path / "配置é"
    folder.mkdir()

    descriptor, path = release_host_actions._new_staging_file(folder, "")
    os.close(descriptor)

    assert path.parent == folder and re.fullmatch(r"[0-9a-f]{16}", path.name)
    assert list(folder.iterdir()) == [path] and path.read_bytes() == b""


@pytest.mark.parametrize("attempts", [-3, 0, 1, 3])
def test_the_staging_helper_draws_as_often_as_the_constant_says_and_raises_when_all_are_taken(
    tmp_path, monkeypatch, attempts
):
    """The constant is read when the helper runs: a negative number and zero allow no draw at all,
    one and three allow that many, and each ends in FileExistsError when the name drawn is taken. The
    taken file keeps its bytes, nothing is made, and the message names no path."""
    token = "0123456789abcdef"
    folder = tmp_path / "folder"
    folder.mkdir()
    (folder / (STEM + token)).write_bytes(FOREIGN)
    monkeypatch.setattr(release_host_actions, "STAGING_ATTEMPTS", attempts)

    with drawing(monkeypatch, token) as asked, pytest.raises(FileExistsError) as raised:
        release_host_actions._new_staging_file(folder, STEM)

    assert asked == [8] * max(attempts, 0)
    assert str(tmp_path) not in str(raised.value) and raised.value.filename is None
    assert [path.name for path in folder.iterdir()] == [STEM + token]
    assert (folder / (STEM + token)).read_bytes() == FOREIGN


@pytest.mark.parametrize(
    ("kind", "error"),
    [
        ("missing", FileNotFoundError),
        pytest.param("a regular file", NotADirectoryError, marks=pytest.mark.linux_only),
    ],
)
def test_the_staging_helper_does_not_draw_again_for_an_error_that_is_no_taken_name(
    tmp_path, monkeypatch, kind, error
):
    """A folder that is missing, or is a file, raises its own error at the first draw, and nothing
    is made."""
    parent = tmp_path / "parent"
    parent.mkdir()
    folder = parent / "folder"
    if kind != "missing":
        folder.write_bytes(FOREIGN)

    with drawing(monkeypatch, "0123456789abcdef") as asked, pytest.raises(error):
        release_host_actions._new_staging_file(folder, STEM)

    assert asked == [8]
    assert [path.name for path in parent.iterdir()] == ([] if kind == "missing" else ["folder"])


@pytest.mark.linux_only
@pytest.mark.parametrize("role", list(ROLES))
@pytest.mark.parametrize("place", list(LINK_PLACES))
def test_the_write_keeps_its_contract_over_the_findings_layouts(
    tmp_path, monkeypatch, role, place
):
    """The contract of the write, seen by spying over the finding's layouts: one exclusive create of
    a new name in the folder of the live file, the moved file holding the planned text, and no name
    removed or renamed."""
    actions, _staged, _link, live, text = finding_layout(tmp_path, role, place)

    with contract_spied(monkeypatch, tmp_path) as calls:
        actions.write_route_entries()

    assert_the_staging_contract(calls, [live], [text])


@pytest.mark.linux_only
@pytest.mark.parametrize("role", list(ROLES))
@pytest.mark.parametrize("kind", KINDS)
def test_the_write_keeps_its_contract_beside_a_record_of_the_old_name(
    tmp_path, monkeypatch, role, kind
):
    """The same contract with a record of the old fixed name beside the planned file, of each kind."""
    actions, live, text = one_role_planned(tmp_path, role)
    occupy(tmp_path, live.with_name(OLD_NAME), kind)

    with contract_spied(monkeypatch, tmp_path) as calls:
        actions.write_route_entries()

    assert_the_staging_contract(calls, [live], [text])


@pytest.mark.linux_only
def test_the_write_keeps_its_contract_for_both_roles_in_plan_order(tmp_path, monkeypatch):
    """The same contract for a plan of two changes: one create and one replace for each, in plan
    order, and no name removed or renamed."""
    actions = routes_saved(tmp_path)
    root = tmp_path / "root"

    with contract_spied(monkeypatch, tmp_path) as calls:
        actions.write_route_entries()

    assert_the_staging_contract(
        calls, [root / "config.yaml", root / "profiles" / "coder" / "config.yaml"],
        [WITH_JOBS, WITH_RUNS],
    )


@pytest.mark.linux_only
@pytest.mark.parametrize("live_kind", ["a regular file", "a link to an independent file"])
def test_a_cross_device_replace_removes_only_the_staging_file_of_the_write(
    tmp_path, monkeypatch, live_kind
):
    """The rename is refused with EXDEV, so atomic_replace copies the staging file over the real
    file and unlinks the staging file. That unlink is the only call that removes a name, and its
    name is the write's own. The real file holds the planned text, a link at the live path stays,
    and no other path changes."""
    actions, live, text = one_role_planned(tmp_path, "the root role")
    real = live
    if live_kind != "a regular file":
        real = tmp_path / "elsewhere" / "independent.yaml"
        real.parent.mkdir()
        real.write_bytes(ROUTE_TEXT)
        link_and_save_again(actions, live, real)
    before = modes_as_they_are(tmp_path)

    with contract_spied(monkeypatch, tmp_path, cross_device=True) as calls:
        actions.write_route_entries()

    ((made, _flags),) = calls.opens
    assert STAGING_NAME.fullmatch(made.name) and made.parent == live.parent
    assert calls.removals == [("os.unlink", (str(made),))]
    assert real.read_bytes() == text
    assert live.is_symlink() == (real != live)
    assert not live.is_symlink() or os.readlink(live) == str(real)
    assert changed_paths(before, modes_as_they_are(tmp_path)) == {
        live.relative_to(tmp_path).as_posix(), real.relative_to(tmp_path).as_posix(),
    }


LINKED_HOMES = {
    "a folder inside the snapshot root": "snapshots/profile-home",
    "a folder among the saved copies of an earlier name": "snapshots/config/earlier/profiles/coder",
    "the snapshot root itself": "snapshots",
    "a multibyte folder inside the snapshot root": "snapshots/配置é-home",
}


@pytest.mark.linux_only
@pytest.mark.parametrize("place", list(LINKED_HOMES))
def test_a_planned_folder_that_leads_into_the_rollback_snapshot_is_refused_before_any_file_is_made(
    tmp_path, monkeypatch, place
):
    """The coder home is a link to a folder in the snapshot root, or to the root itself, and the
    config.yaml seen through it is a link to an independent file: the planned destination resolves
    outside the snapshot, so only the folder shows that the staging file would be made in the
    snapshot. Nothing is made, the links stay, and the independent file keeps its bytes."""
    actions = routes_saved(tmp_path, RoutePlan((ADD_RUNS,), ()))
    coder, folder = tmp_path / "root" / "profiles" / "coder", tmp_path / LINKED_HOMES[place]
    independent = tmp_path / "elsewhere" / "independent.yaml"
    independent.parent.mkdir()
    independent.write_bytes(CODER_TEXT)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.yaml").symlink_to(independent)
    coder.rename(tmp_path / "moved-coder")
    coder.symlink_to(folder)
    actions.save_config_snapshot("release")

    refused_before_any_file_is_made(
        monkeypatch, tmp_path, actions, "profiles/coder/config.yaml", "the rollback snapshot"
    )

    assert independent.read_bytes() == CODER_TEXT
    assert os.readlink(coder) == str(folder)
    assert os.readlink(folder / "config.yaml") == str(independent)


@pytest.mark.linux_only
def test_a_planned_folder_beside_the_snapshot_root_with_a_longer_name_is_written_through(tmp_path):
    """The folder check compares paths by their parts, not by their first characters: the coder
    home is a link to a folder of snapshots-old, which starts with the snapshot root's name and lies
    beside it, and its config.yaml is a link to an independent file. The file is written, both
    links stay, and the folder holds the link alone."""
    actions = routes_saved(tmp_path, RoutePlan((ADD_RUNS,), ()))
    coder, folder = tmp_path / "root" / "profiles" / "coder", tmp_path / "snapshots-old" / "家"
    independent = tmp_path / "elsewhere" / "independent.yaml"
    independent.parent.mkdir()
    independent.write_bytes(CODER_TEXT)
    folder.mkdir(parents=True)
    (folder / "config.yaml").symlink_to(independent)
    coder.rename(tmp_path / "moved-coder")
    coder.symlink_to(folder)
    actions.save_config_snapshot("release")

    actions.write_route_entries()

    assert independent.read_bytes() == WITH_RUNS
    assert os.readlink(coder) == str(folder)
    assert os.readlink(folder / "config.yaml") == str(independent)
    assert [path.name for path in folder.iterdir()] == ["config.yaml"]


# The child makes the actions and the save first, and notes the loaded modules only then, so what
# differs afterwards is what the two new methods import while they run.
ROUTE_CHILD = """\
import json, sys
from pathlib import Path
from hermes_cli.release_host_actions import ReleaseHostActions
from hermes_cli.release_routes import RouteChange, RoutePlan

base = Path(sys.argv[1])
units = {"gateway": "stand-in-gateway", "serve": "stand-in-serve", "sandbox-tunnel": "stand-in-tunnel"}
actions = ReleaseHostActions(
    checkout=base / "checkout", root_home=base / "root", units=units,
    snapshot_root=base / "snapshots", health_url="", workspace_container="stand-in-workspace",
)
actions.save_config_snapshot("release")
actions.planned_routes = RoutePlan((RouteChange("default", ("GET /v1/jobs",), ()),), ())
before = set(sys.modules)
actions.expected_config("release", {})
actions.write_route_entries()
print(json.dumps(sorted(set(sys.modules) - before)))
"""


@pytest.mark.linux_only
def test_the_route_methods_import_nothing_when_they_run(tmp_path):
    """Point 12, rule K6: once the units stop, the process imports nothing, as the module would
    come from the files of the other version. A fresh interpreter makes this a real check, since
    an earlier test here may have imported what a call would import. It cannot tell where the
    import of RoutePlan and apply_routes stands, as the runner loads release_routes as well."""
    (tmp_path / "root").mkdir()
    (tmp_path / "root" / "config.yaml").write_bytes(ROUTE_TEXT)

    child = subprocess.run(
        [sys.executable, "-c", ROUTE_CHILD, str(tmp_path)],
        capture_output=True, text=True, cwd=Path(__file__).resolve().parents[2], timeout=240,
    )

    assert child.returncode == 0, child.stderr
    assert json.loads(child.stdout) == []
    assert (tmp_path / "root" / "config.yaml").read_bytes() == WITH_JOBS


@pytest.mark.linux_only
def test_the_destination_check_imports_nothing_when_it_lists_homes_and_resolves_a_link(tmp_path):
    """Point 12, rule K6, for the branches of the test above that its root home does not reach: the
    same fresh child, over a root home with a profile directory, whose config.yaml is a link to a
    file outside it. The check lists the profile homes and resolves that link, and imports
    nothing."""
    root, real = tmp_path / "root", tmp_path / "elsewhere" / "config.yaml"
    (root / "profiles" / "coder").mkdir(parents=True)
    (root / "profiles" / "coder" / "config.yaml").write_bytes(CODER_TEXT)
    real.parent.mkdir()
    real.write_bytes(ROUTE_TEXT)
    (root / "config.yaml").symlink_to(real)

    child = subprocess.run(
        [sys.executable, "-c", ROUTE_CHILD, str(tmp_path)],
        capture_output=True, text=True, cwd=Path(__file__).resolve().parents[2], timeout=240,
    )

    assert child.returncode == 0, child.stderr
    assert json.loads(child.stdout) == []
    assert real.read_bytes() == WITH_JOBS
    assert os.readlink(root / "config.yaml") == str(real)


def test_the_loaded_module_holds_the_route_functions_of_the_routes_module():
    """Point 12, rule K6, from the loaded modules and no source file: RoutePlan and apply_routes
    are attributes of release_host_actions, and the very objects of release_routes."""
    assert release_host_actions.RoutePlan is release_routes.RoutePlan
    assert release_host_actions.apply_routes is release_routes.apply_routes


def test_the_module_text_of_the_routes_names_the_guard_that_reads_and_the_move_that_writes():
    """Point 13: the sentence that said nothing calls the module yet is gone, and one sentence names
    guard G13 through release_host.py as the reader and the forward move as the writer."""
    text = " ".join(release_routes.__doc__.split())

    assert "Nothing calls this module yet" not in text
    assert "belong to later cards" not in text
    assert (
        "Guard G13 reads the plan through release_host.py; the forward move of a release writes "
        "the planned entries through release_host_actions.py."
    ) in text


SLOW_SECONDS = 2.5


class Answers(http.server.BaseHTTPRequestHandler):
    """/ok and /login answer 200, /check redirects to /login, /slow answers 200 only after the
    readback gave up, anything else 503."""

    def do_GET(self) -> None:
        if self.path == "/slow":
            time.sleep(SLOW_SECONDS)
        with contextlib.suppress(OSError):  # the reader may be gone by now
            if self.path == "/check":
                self.send_response(302)
                self.send_header("Location", "/login")
            else:
                self.send_response(200 if self.path in ("/ok", "/slow", "/login") else 503)
            self.end_headers()

    def log_message(self, *args) -> None:
        pass


@pytest.fixture
def server():
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Answers)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def refused_url() -> str:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    return f"http://127.0.0.1:{port}/ok"


def test_health_readback_fails_closed(tmp_path, server, monkeypatch):
    monkeypatch.setattr(release_host_actions, "READBACK_TIMEOUT_SECONDS", SLOW_SECONDS / 5)

    def readback(url: str) -> bool | str:
        actions = make_actions(tmp_path, health_url=url)
        try:
            return actions.health_ok()
        except Exception as error:  # a readback never raises
            return repr(error)

    assert readback(f"{server}/ok") is True
    # So do a redirect to a login page that answers 200 and an address that is not HTTP.
    closed = (
        f"{server}/broken",
        f"{server}/slow",
        refused_url(),
        "",
        f"{server}/check",
        "data:text/plain,placeholder",
    )
    assert {url: readback(url) for url in closed} == dict.fromkeys(closed, False)


# R6 runs its two reads inside a container through the stand-in docker. The container's name holds
# a space and shell syntax, so it reaches docker intact only as one argument, never through a shell.
CONTAINER = "stand-in workspace; echo shell"


def read_in_container(tmp_path, monkeypatch, capfd, answer: str) -> tuple[bool | str, list, str]:
    """R6 with the stand-in docker's read answering ``answer``: what R6 read back, the arguments
    docker got, and all that reached this process's output, which is the release journal."""
    monkeypatch.setenv("STAND_IN_READ", answer)
    actions = make_actions(tmp_path, workspace_container=CONTAINER)
    try:
        held = actions.workspace_reads_ok()
    except Exception as error:  # a readback never raises
        held = repr(error)
    recorded = Path(os.environ["STAND_IN_DOCKER_ARGS"])
    args = recorded.read_text().split("\0")[:-1] if recorded.exists() else []
    out, err = capfd.readouterr()
    return held, args, out + err


def one_read() -> list[str]:
    """docker's arguments for R6's read: exec, the container's name, node and the fixed script."""
    return ["exec", CONTAINER, "node", "-e", release_host_actions._WORKSPACE_READS]


def test_r6_is_true_when_the_container_read_succeeds(tmp_path, monkeypatch, capfd):
    assert read_in_container(tmp_path, monkeypatch, capfd, "ok") == (True, one_read(), "")


def test_r6_is_false_when_the_container_read_is_refused(tmp_path, monkeypatch, capfd):
    assert read_in_container(tmp_path, monkeypatch, capfd, "refused") == (False, one_read(), "")


def test_r6_is_false_when_the_container_read_fails(tmp_path, monkeypatch, capfd):
    assert read_in_container(tmp_path, monkeypatch, capfd, "fails") == (False, one_read(), "")


def test_r6_is_false_when_the_container_read_is_late(tmp_path, monkeypatch, capfd):
    monkeypatch.setattr(release_host_actions, "READBACK_TIMEOUT_SECONDS", SLOW_SECONDS / 5)
    began = time.monotonic()
    assert read_in_container(tmp_path, monkeypatch, capfd, "late") == (False, one_read(), "")
    assert time.monotonic() - began < SLOW_SECONDS  # it gave up at the time limit


def test_fleet_version_is_one_version_or_none(tmp_path, monkeypatch):
    root = tmp_path / "root"
    coder = root / "profiles" / "coder"
    coder.mkdir(parents=True)
    ended = subprocess.Popen([sys.executable, "-c", ""])
    ended.wait()
    live, new, old = os.getpid(), "1" * 40, "2" * 40
    # collect_fleet_versions reads the gateways under this process's root and compares each stamp
    # with the checkout's own code identity, which is NEW here.
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setattr(build_info, "get_code_identity", lambda refresh=False: {"sha": new})
    cases = {
        "no gateway": [],
        "one live gateway stamped NEW": [(root, live, new)],
        "every gateway stamped NEW": [(root, live, new), (coder, live, new)],
        "mixed versions": [(root, live, new), (coder, live, old)],
        "a stale stamp": [(root, live, old)],
        "an unknown stamp": [(root, live, None)],
        "no live gateway": [(root, ended.pid, new)],
        "a number as the identity": [(root, live, 17)],
        "true as the identity": [(root, live, True)],
    }

    def answer(stamps, root_home: Path = root) -> str:
        for home in (root, coder):
            (home / "gateway_state.json").unlink(missing_ok=True)
        for home, pid, code_sha in stamps:
            record = {"pid": pid, "gateway_state": "running"}
            if code_sha is not None:
                record["code_sha"] = code_sha
            (home / "gateway_state.json").write_text(json.dumps(record))
        return make_actions(tmp_path, root_home=root_home).fleet_version()

    answers = {case: answer(stamps) for case, stamps in cases.items()}
    good = ("one live gateway stamped NEW", "every gateway stamped NEW")
    assert answers == {**dict.fromkeys(cases, ""), **dict.fromkeys(good, new)}
    # The gateways under this process's root are not another host root's answer.
    assert answer([(root, live, new)], root_home=tmp_path / "elsewhere") == ""


# The stand-in uv lives only in the Hermes home's bin folder, as on the release host, where uv is
# not on the release service's PATH. It records each call's arguments, one call to a line, and the
# environment it was told to sync. A sync exits STAND_IN_UV_SYNC_EXIT; the lock export and the
# installed list print the files their variables name, and fail when the file is missing.
STAND_IN_UV = """#!/bin/sh
printf '%s\\n' "$*" >> "$STAND_IN_UV_CALLS"
printf 'UV_PROJECT_ENVIRONMENT=%s\\n' "$UV_PROJECT_ENVIRONMENT" >> "$STAND_IN_UV_CALLS"
case "$1" in
  sync) exit "${STAND_IN_UV_SYNC_EXIT:-0}" ;;
  export) exec cat "$STAND_IN_UV_EXPORT" ;;
  pip) exec cat "$STAND_IN_UV_INSTALLED" ;;
esac
"""


@pytest.fixture
def platform_env(tmp_path, monkeypatch) -> SimpleNamespace:
    """A temporary Hermes home with the stand-in uv in its bin folder, and the platform environment
    as on the release host: venv in the checkout is a link to one real folder."""
    home = tmp_path / "home"
    (home / "bin").mkdir(parents=True)
    (home / "bin" / "uv").write_text(STAND_IN_UV)
    (home / "bin" / "uv").chmod(0o755)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("STAND_IN_UV_CALLS", str(tmp_path / "uv-calls"))
    real = tmp_path / "environments" / "hermes-env"
    (real / "bin").mkdir(parents=True)
    (real / "pyvenv.cfg").write_text("version_info = 3.11.15\n")
    os.symlink(sys.executable, real / "bin" / "python")
    site = real / "lib" / "python3.11" / "site-packages"
    site.mkdir(parents=True)
    (site / "pillow.py").write_text("__version__ = '12.3.0'\n")
    (site / "discord.py").write_text("__version__ = '2.7.1'\n")  # installed on demand
    (real / "bin" / "hermes").write_text("#!/bin/sh\n")
    (real / "bin" / "hermes").chmod(0o755)
    (tmp_path / "checkout").mkdir()
    link = tmp_path / "checkout" / "venv"
    os.symlink(real, link)
    return SimpleNamespace(home=home, real=real, link=link, site=site)


def uv_calls(tmp_path: Path) -> list[str]:
    path = tmp_path / "uv-calls"
    return path.read_text().splitlines() if path.exists() else []


def tree(root: Path) -> dict[str, tuple]:
    """Every entry under root: a link by its target, a file by its bytes and mode."""
    entries: dict[str, tuple] = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        if path.is_symlink():
            entries[rel] = ("link", os.readlink(path))
        elif path.is_file():
            entries[rel] = ("file", path.read_bytes(), stat.S_IMODE(path.stat().st_mode))
        else:
            entries[rel] = ("dir",)
    return entries


def test_sync_uses_frozen_and_never_resolves(tmp_path, monkeypatch, platform_env):
    # The real uv on PATH is never used: only the one in the Hermes home's bin folder records.
    actions = make_actions(tmp_path, venv_dir=platform_env.link, extras=("all",))
    real = platform_env.real

    actions.sync_environment()

    # Frozen and inexact, with the all extra and no default groups, the locked dependencies only:
    # the project itself is never built or installed, so its non-editable install stays as it is.
    # In place in the real folder the link names, through that environment's own interpreter.
    assert uv_calls(tmp_path) == [
        f"sync --frozen --inexact --no-default-groups --no-editable --no-install-project --extra all"
        f" --project {tmp_path / 'checkout'} --python {real / 'bin' / 'python'}",
        f"UV_PROJECT_ENVIRONMENT={real}",
    ]
    assert os.readlink(platform_env.link) == str(real)

    monkeypatch.setenv("STAND_IN_UV_SYNC_EXIT", "2")
    with pytest.raises(RuntimeError):
        actions.sync_environment()

    # Without uv in the Hermes home's bin folder the sync raises before any call, uv on PATH or not.
    (platform_env.home / "bin" / "uv").unlink()
    with pytest.raises(FileNotFoundError, match="uv"):
        actions.sync_environment()
    assert len(uv_calls(tmp_path)) == 4
    assert not any(call.split()[0] in ("lock", "add", "remove") for call in uv_calls(tmp_path))


LOCK_EXPORT = (
    "certifi==2026.5.20\n"
    "pillow==12.3.0\n"
    # Locked for another platform only: not installed here, and not missing either.
    "pywin32==311 ; sys_platform == 'win32'\n"
)
INSTALLED = [
    {"name": "certifi", "version": "2026.5.20"},
    {"name": "Pillow", "version": "12.3.0"},
    {"name": "discord-py", "version": "2.7.1"},  # installed on demand, outside the lock
]


@pytest.mark.parametrize(
    ("export", "installed", "matches"),
    [
        pytest.param(LOCK_EXPORT, json.dumps(INSTALLED), True, id="every-locked-package-installed"),
        pytest.param(
            LOCK_EXPORT,
            json.dumps([{**entry, "version": "12.2.0"} if entry["name"] == "Pillow" else entry
                        for entry in INSTALLED]),
            False,
            id="another-version-installed",
        ),
        pytest.param(LOCK_EXPORT, json.dumps(INSTALLED[1:]), False, id="locked-package-missing"),
        pytest.param(None, json.dumps(INSTALLED), False, id="lock-export-fails"),
        pytest.param(LOCK_EXPORT, None, False, id="installed-list-fails"),
        pytest.param(LOCK_EXPORT, "not json", False, id="installed-list-unreadable"),
    ],
)
def test_environment_matches_lock_reads_false_on_difference_or_error(
    tmp_path, monkeypatch, platform_env, export, installed, matches
):
    for variable, content in (("STAND_IN_UV_EXPORT", export), ("STAND_IN_UV_INSTALLED", installed)):
        path = tmp_path / variable.lower()
        if content is not None:
            path.write_text(content)
        monkeypatch.setenv(variable, str(path))
    actions = make_actions(tmp_path, venv_dir=platform_env.link, extras=("all",))

    assert actions.environment_matches_lock() is matches

    # Both lists are read through uv, so nothing is imported: the lock as exported for the all
    # extra and no default groups, and what the environment's interpreter has installed.
    reads = [call.split()[0] for call in uv_calls(tmp_path)[::2]]
    assert reads in (["export"], ["export", "pip"])
    assert uv_calls(tmp_path)[0] == (
        "export --frozen --format requirements.txt --no-hashes --no-header --no-annotate"
        f" --no-emit-project --no-default-groups --extra all --project {tmp_path / 'checkout'}"
    )
    if reads == ["export", "pip"]:
        assert uv_calls(tmp_path)[2] == (
            f"pip list --python {platform_env.real / 'bin' / 'python'} --format json"
        )


def _environment_lists(tmp_path, monkeypatch, export, installed):
    """The lock export and the installed list the stand-in uv prints; None makes that read fail."""
    for variable, content in (("STAND_IN_UV_EXPORT", export), ("STAND_IN_UV_INSTALLED", installed)):
        path = tmp_path / variable.lower()
        if content is not None:
            path.write_text(content)
        monkeypatch.setenv(variable, str(path))


def test_environment_differences_name_each_package_with_both_versions(
    tmp_path, monkeypatch, platform_env
):
    export = "Brotlicffi==1.2.0.2\n" + LOCK_EXPORT.replace("pillow==12.3.0", "pillow==12.0.0")
    installed = [{**entry, "version": "11.3.0"} if entry["name"] == "Pillow" else entry
                 for entry in INSTALLED]
    _environment_lists(tmp_path, monkeypatch, export, json.dumps(installed))
    actions = make_actions(tmp_path, venv_dir=platform_env.link, extras=("all",))

    # By normalised name, with only names and versions: a package installed at another version,
    # and a locked one that is missing. The package installed on demand is not a difference.
    assert actions.environment_differences() == (
        "brotlicffi expected 1.2.0.2, missing",
        "pillow expected 12.0.0, installed 11.3.0",
    )
    assert actions.environment_matches_lock() is False

    _environment_lists(tmp_path, monkeypatch, LOCK_EXPORT, json.dumps(INSTALLED))
    assert actions.environment_differences() == ()
    assert actions.environment_matches_lock() is True


@pytest.mark.parametrize(
    ("export", "installed", "reason"),
    [
        pytest.param(None, json.dumps(INSTALLED), "the lock export failed", id="lock-export-fails"),
        pytest.param(LOCK_EXPORT, None, "the installed list failed", id="installed-list-fails"),
        pytest.param(
            LOCK_EXPORT, "not json", "the installed list could not be read",
            id="installed-list-unreadable",
        ),
        pytest.param(
            "pillow>=12.0.0\n", json.dumps(INSTALLED),
            "the lock export does not pin pillow with one ==", id="lock-line-not-one-pin",
        ),
        pytest.param(
            "pillow @ https://user:secret@example.invalid/pillow.whl\n", json.dumps(INSTALLED),
            "the lock export does not pin pillow with one ==", id="lock-line-with-an-address",
        ),
    ],
)
def test_an_unreadable_environment_comparison_raises_a_short_reason(
    tmp_path, monkeypatch, platform_env, export, installed, reason
):
    from hermes_cli import release_runner

    _environment_lists(tmp_path, monkeypatch, export, installed)
    actions = make_actions(tmp_path, venv_dir=platform_env.link, extras=("all",))

    with pytest.raises(release_runner.EnvironmentUnreadable) as unreadable:
        actions.environment_differences()

    # The reason names no path, address or setting, so it can go into the release's error.
    assert str(unreadable.value) == reason
    assert actions.environment_matches_lock() is False


def test_an_environment_comparison_that_times_out_or_finds_no_uv_or_environment_is_unreadable(
    tmp_path, monkeypatch, platform_env
):
    from hermes_cli import release_runner

    _environment_lists(tmp_path, monkeypatch, None, json.dumps(INSTALLED))
    os.mkfifo(tmp_path / "stand_in_uv_export")  # with no writer, the export never ends
    monkeypatch.setattr(release_host_actions, "ENVIRONMENT_READ_TIMEOUT_SECONDS", 0.5)
    cases = [
        (make_actions(tmp_path, venv_dir=platform_env.link), "the lock export timed out"),
        (make_actions(tmp_path, venv_dir=tmp_path / "no-such-venv"), "the platform environment is not found"),
        (make_actions(tmp_path), "the platform environment is not found"),
    ]
    for actions, reason in cases:
        with pytest.raises(release_runner.EnvironmentUnreadable, match=f"^{reason}$"):
            actions.environment_differences()
        assert actions.environment_matches_lock() is False

    (platform_env.home / "bin" / "uv").unlink()
    actions = make_actions(tmp_path, venv_dir=platform_env.link)
    with pytest.raises(
        release_runner.EnvironmentUnreadable, match="^uv is not in the Hermes home's bin folder$"
    ):
        actions.environment_differences()
    assert actions.environment_matches_lock() is False


def test_environment_matches_lock_reads_false_without_uv_or_environment(
    tmp_path, monkeypatch, platform_env
):
    (tmp_path / "export").write_text(LOCK_EXPORT)
    (tmp_path / "installed").write_text(json.dumps(INSTALLED))
    monkeypatch.setenv("STAND_IN_UV_EXPORT", str(tmp_path / "export"))
    monkeypatch.setenv("STAND_IN_UV_INSTALLED", str(tmp_path / "installed"))
    assert make_actions(tmp_path, venv_dir=platform_env.link).environment_matches_lock() is True

    without_environment = make_actions(tmp_path, venv_dir=tmp_path / "no-such-venv")
    assert without_environment.environment_matches_lock() is False

    (platform_env.home / "bin" / "uv").unlink()
    assert make_actions(tmp_path, venv_dir=platform_env.link).environment_matches_lock() is False


@pytest.mark.parametrize("role", ["gateway", "serve"])
def test_environment_snapshot_refused_while_units_active(tmp_path, monkeypatch, platform_env, role):
    snapshots = tmp_path / "snapshots"
    actions = make_actions(tmp_path, venv_dir=platform_env.link)
    monkeypatch.setenv("STAND_IN_ACTIVE", UNITS[role])

    with pytest.raises(RuntimeError, match=f"the {role} unit is active"):
        actions.take_environment_snapshot("NEW")
    assert not snapshots.exists()  # nothing copied, staged or even made

    # The sandbox tunnel is no platform unit: the release keeps it up.
    monkeypatch.setenv("STAND_IN_ACTIVE", UNITS["sandbox-tunnel"])
    actions.take_environment_snapshot("NEW")
    assert tree(snapshots / "env" / "NEW") == tree(platform_env.real)


def test_environment_snapshot_and_restore_round_trip(tmp_path, platform_env):
    real, link, site = platform_env.real, platform_env.link, platform_env.site
    before = tree(real)
    actions = make_actions(tmp_path, venv_dir=link)
    # A release that took no environment snapshot never synced: its restore changes nothing.
    actions.restore_environment()
    assert tree(real) == before

    actions.take_environment_snapshot("NEW")
    # The sync changes the environment in place: a raised version, a new package, one removed.
    (site / "pillow.py").write_text("__version__ = '13.0.0'\n")
    (site / "brotlicffi.py").write_text("__version__ = '1.2.0.2'\n")
    (site / "discord.py").unlink()
    actions.restore_environment()

    # The same files come back into the same real folder, and the link is the same link.
    assert tree(real) == before
    assert link.is_symlink() and os.readlink(link) == str(real)
    assert sorted(path.name for path in real.parent.iterdir()) == ["hermes-env"]  # none set aside
    # The copy is kept for the next move: tier 2 goes back once, then forward again.
    assert tree(tmp_path / "snapshots" / "env" / "NEW") == before

    # A snapshot that is gone raises, and the live environment stays as it is.
    (site / "pillow.py").write_text("__version__ = '13.0.0'\n")
    changed = tree(real)
    actions.delete_environment_snapshot("NEW")
    with pytest.raises(FileNotFoundError):
        actions.restore_environment()
    assert tree(real) == changed
    assert os.readlink(link) == str(real)


# The bytecode Python writes beside the modules it imports, as a live environment holds it: at
# the top of site-packages, in a package and deep inside it, where batch 67's copy failed.
BYTECODE = (
    "__pycache__/pillow.cpython-311.pyc",
    "cryptography/__pycache__/__init__.cpython-311.pyc",
    "cryptography/hazmat/bindings/__pycache__/__init__.cpython-311.pyc",
)


def with_bytecode(site: Path) -> list[Path]:
    """Install a package laid out as cryptography's into site-packages, with the bytecode of
    BYTECODE beside its modules. Returns the __pycache__ folders, the deepest last."""
    for rel in ("cryptography/__init__.py", "cryptography/hazmat/bindings/__init__.py", *BYTECODE):
        (site / rel).parent.mkdir(parents=True, exist_ok=True)
        (site / rel).write_bytes(b"bytecode" if rel.endswith(".pyc") else b"")
    return [(site / rel).parent for rel in BYTECODE]


def without_bytecode(entries: dict[str, tuple]) -> dict[str, tuple]:
    """The entries of a tree that lie outside every __pycache__."""
    return {rel: entry for rel, entry in entries.items() if "__pycache__" not in rel.split("/")}


def test_environment_snapshot_holds_no_pycache_and_every_other_entry_exactly(
    tmp_path, platform_env
):
    # A snapshot needs no bytecode, which Python writes again. Everything else is copied as it is:
    # each file with its bytes and mode, each link as a link to the same target.
    real, site = platform_env.real, platform_env.site
    caches = with_bytecode(site)
    os.symlink("python", real / "bin" / "python3")  # a relative link, as venv makes them
    os.symlink("lib", real / "lib64")  # a link to a folder, as venv makes on Linux
    (real / "pyvenv.cfg").chmod(0o600)
    (site / "pillow.py").chmod(0o444)
    expected = without_bytecode(tree(real))

    make_actions(tmp_path, venv_dir=platform_env.link).take_environment_snapshot("NEW")

    snapshot = tmp_path / "snapshots" / "env" / "NEW"
    assert sorted(snapshot.rglob("__pycache__")) == []
    assert tree(snapshot) == expected
    assert all(cache.is_dir() for cache in caches)  # the live environment keeps its bytecode


def test_environment_snapshot_does_not_fail_when_a_pycache_is_removed_mid_copy(
    tmp_path, monkeypatch, platform_env
):
    # Batch 67: a hermes command started during the release swept the environment's bytecode while
    # the copy ran, and the copy failed on a __pycache__ that was gone. The sweep comes here at that
    # moment, with no timing: once the copy has listed a folder and seen the __pycache__ in it, and
    # before it reaches that __pycache__.
    cache = with_bytecode(platform_env.site)[-1]
    real_scandir, listed = os.scandir, []

    def list_then_sweep(path="."):
        if isinstance(path, int) or Path(path) != cache.parent or listed:
            return real_scandir(path)
        with real_scandir(path) as entries:
            listed.extend(entries)
        shutil.rmtree(cache)
        return contextlib.nullcontext(listed)  # the folder as the copy listed it

    with monkeypatch.context() as patch:
        patch.setattr(os, "scandir", list_then_sweep)
        make_actions(tmp_path, venv_dir=platform_env.link).take_environment_snapshot("NEW")

    assert "__pycache__" in [entry.name for entry in listed]  # the copy saw it before it went
    assert not cache.exists()
    assert tree(tmp_path / "snapshots" / "env" / "NEW") == without_bytecode(tree(platform_env.real))


def test_g12_reads_the_comparison_the_readback_makes(tmp_path, monkeypatch, platform_env):
    """G12 asks the reader, before the cutover, the very comparison the readback makes after the
    sync: the lock as exported for the sync extras, against what the environment has installed."""
    _environment_lists(tmp_path, monkeypatch, "Brotlicffi==1.2.0.2\n" + LOCK_EXPORT, json.dumps(INSTALLED))
    actions = make_actions(tmp_path, venv_dir=platform_env.link, extras=("all",))
    reader = LiveHostReader(
        checkout=tmp_path / "checkout", root_home=tmp_path / "root", units=UNITS,
        snapshot_root=tmp_path / "snapshots", snapshot_name="NEW", venv_dir=platform_env.link,
        extras=("all",),
    )

    assert reader.environment_lock_differences() == actions.environment_differences() == (
        "brotlicffi expected 1.2.0.2, missing",
    )
    reads = uv_calls(tmp_path)
    assert len(reads) == 8 and reads[:4] == reads[4:]  # the same two reads, made the same way

    (platform_env.home / "bin" / "uv").unlink()
    with pytest.raises(EnvironmentUnreadable, match="^uv is not in the Hermes home's bin folder$"):
        reader.environment_lock_differences()

